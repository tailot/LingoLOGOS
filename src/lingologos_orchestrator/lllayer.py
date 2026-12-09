"""CLI wrapper for isolated LingoLOGOS node instances (lllayer).

RFC identifier: LingoLOGOS-MULTI-ORCH-v1
Interface Layer: lllayer (CLI Wrapper)
Executes as an independent process and communicates strictly via standard I/O streams.
Node IDs are completely arbitrary and never hardcoded.
"""

import sys
import json
import argparse
from pathlib import Path
from typing import Dict, Any, Optional

from .schema import Envelope, VolatileState, Payload, SMTConstraints, OrchestratorError
from .topology_ctrl import TopologyCtrlRegister
from .lllayer_text import (
    GRAMMAR_AUTO,
    GRAMMAR_CHOICES,
    GRAMMAR_GENERIC,
    GRAMMAR_TOPOLOGY,
    load_topology_binding,
    render_report,
    route_text,
    route_topology_edge,
)
from .lllayer_repl import run_interactive_repl

#: Line protocol of the resident node mode enabled by --serve. The wrapper answers one request
#: per line of stdin with one line of stdout, so a single process serves many turns instead of
#: being started again for each of them. The version travels in the handshake line the node emits
#: as soon as it is up, which lets the orchestrator refuse a node that predates the protocol.
SERVE_PROTOCOL_VERSION = "lllayer-serve-v1"
SERVE_FLAG = "--serve"

#: z3Status reported when a node collected no assertions at all: there is nothing to certify,
#: so the node never claims a verdict it did not compute.
NO_ASSERTIONS_STATUS = "no_assertions"


def check_assertion_status(declarations, assertions) -> str:
    """Runs a real Z3 check on the collected assertions and returns the verdict.

    The node reports the status it actually computed, never a hardcoded one. An empty
    assertion set has nothing to certify and is reported as :data:`NO_ASSERTIONS_STATUS`,
    instead of the wrapper appending an "(assert true)" of its own and reporting the SAT
    verdict of an assertion it never received. A solver failure is reported as "error".

    The check runs without the sender ontology: the orchestrator verifies every output
    against the ontology of the node folder, and that verdict stays the authoritative one.
    """
    if not assertions:
        return NO_ASSERTIONS_STATUS
    # The verifier is imported here so that a node which never verifies anything (a pure
    # text query, for example) does not pay the start-up cost of the solver.
    from .verifier import Z3Verifier

    result = Z3Verifier(reuse_sessions=False).verify_constraints(
        SMTConstraints(declarations=list(declarations), assertions=list(assertions))
    )
    return result.status


def discover_board_topology(
    hardware_node_id: int,
    discovered_peers_count: int,
    dataset_id: int = 0,
    routing_mask: int = 0,
) -> TopologyCtrlRegister:
    """Executes topology negotiation and returns programmed TOPOLOGY_CTRL register.

    In standalone mode (probe timeout or 0 peers):
      TOPOLOGY_CTRL.STANDALONE = 1
      DATASET_ID = primary local dataset
    In interconnected multi-chip mode (peers > 0):
      TOPOLOGY_CTRL.STANDALONE = 0
      TOTAL_NODES = 1 + discovered_peers_count
      DATASET_ID = assigned shard index
    """
    return TopologyCtrlRegister.from_handshake(
        hardware_node_id=hardware_node_id,
        discovered_peers_count=discovered_peers_count,
        dataset_id=dataset_id,
        routing_mask=routing_mask,
    )


def load_seed_payload(node_dir: Path) -> Dict[str, Any]:
    """Loads Turn 0 seed payload from the node dataset directory."""
    seed_path = node_dir / "seed_payload.json"
    if not seed_path.is_file():
        raise FileNotFoundError(f"Missing seed_payload.json in {node_dir}")
    with open(seed_path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_file_if_exists(file_path: Path) -> Optional[str]:
    """Reads file text if it exists."""
    if file_path.is_file():
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    return None


def run_constrained_ast_decoding(incoming_ast: str) -> str:
    """Runs one constrained decoding session over an incoming AST string.

    The built-in AST alphabet lives in :mod:`lingologos_orchestrator.lllayer_text`,
    which is the same session ``--data`` reaches from the command line. The tree comes
    back normalized and validated by the generic grammar, so a structurally impossible
    token cannot survive the session.
    """
    return route_text(incoming_ast, grammar="generic").tree


def generate_node_response(
    node_id: str,
    role: str,
    node_dir: Path,
    incoming: Envelope,
    constrained_decoding: bool = False,
) -> Envelope:
    """Generates the next envelope from this node given the incoming message."""
    next_turn = incoming.turn
    current_tick = incoming.volatileState.internalTimeTick

    # Check if a custom script or pre-recorded turn payload exists in node_dir
    turn_file = node_dir / f"turn_{next_turn}_payload.json"
    if turn_file.is_file():
        with open(turn_file, "r", encoding="utf-8") as f:
            custom_data = json.load(f)
            # Ensure sender and volatile time tick are correctly aligned
            custom_data["sender"] = node_id
            if incoming.sender and "recipient" not in custom_data:
                custom_data["recipient"] = incoming.sender
            custom_data["turn"] = next_turn
            if "volatileState" not in custom_data:
                custom_data["volatileState"] = {"internalTimeTick": current_tick}
            return Envelope.from_dict(custom_data)

    # Deterministic generation based on role and incoming payload
    target_recipient = incoming.sender if incoming.sender != node_id else "broadcast"

    # Default declarations and assertions based on incoming constraints. The node forwards
    # what it received and never appends assertions of its own: the verdict it reports below
    # is computed on the assertions that actually reached the node.
    in_constraints = incoming.payload.smtConstraints
    decls = list(in_constraints.declarations)
    asserts = list(in_constraints.assertions)

    if constrained_decoding:
        natural_text = f"Node {node_id} constrained decoding response."
        decoded_ast = run_constrained_ast_decoding(incoming.payload.abstractSyntaxTree)
        ast = f"{decoded_ast} (Node {node_id})"
    elif role == "opponent":
        # Opponent might contest transitions or assert safety boundary
        natural_text = f"Node {node_id} evaluating safety constraints for proposed transition."
        ast = f"ChallengeConstraint (Transition StateA StateB) (Node {node_id})"
    elif role == "validator":
        # Logical arbiter validates satisfiability and formal consistency
        natural_text = f"Node {node_id} validating formal SMT consistency."
        ast = f"ValidateConsistency (SystemRoot) (Node {node_id})"
    else:
        # Proponent or general peer
        natural_text = f"Node {node_id} formal state update."
        ast = f"StateUpdate (Step {next_turn}) (Node {node_id})"

    # The status is the one the solver actually computed on the forwarded assertions: SAT when
    # they are satisfiable, UNSAT when they contradict, "error" when the solver failed, and
    # "no_assertions" when the node received nothing to certify. The node never reports a
    # hardcoded "sat" for assertions it never checked.
    out_constraints = SMTConstraints(
        declarations=decls,
        assertions=asserts,
        z3Status=check_assertion_status(decls, asserts),
    )

    out_payload = Payload(
        naturalLanguage=natural_text,
        abstractSyntaxTree=ast,
        smtConstraints=out_constraints,
    )

    return Envelope(
        sender=node_id,
        recipient=target_recipient,
        turn=next_turn,
        volatileState=VolatileState(internalTimeTick=current_tick),
        payload=out_payload,
    )


def text_query_envelope(
    node_id: str,
    topology_ctrl: TopologyCtrlRegister,
    result: Any,
    incoming: Optional[Envelope] = None,
) -> Envelope:
    """Wraps one --data routing result in the node envelope protocol."""
    tick = incoming.volatileState.internalTimeTick if incoming is not None else 0
    turn = incoming.turn if incoming is not None else 0
    recipient = incoming.sender if incoming is not None and incoming.sender != node_id else None
    extra = {"grammarSource": result.grammar, "grammarRoute": result.to_dict()}
    # A text query carries no SMT assertions: the envelope reports that honestly instead of
    # fabricating an "(assert true)" with a SAT verdict the node never computed.
    out_payload = Payload(
        naturalLanguage=str(result.evidence.get("text", "")),
        abstractSyntaxTree=result.tree,
        smtConstraints=SMTConstraints(
            declarations=[],
            assertions=[],
            z3Status=NO_ASSERTIONS_STATUS,
        ),
    )
    envelope = Envelope(
        sender=node_id,
        recipient=recipient,
        turn=turn,
        volatileState=VolatileState(internalTimeTick=tick, extra=extra),
        payload=out_payload,
    )
    envelope.topologyCtrl = topology_ctrl.to_dict()
    envelope.datasetId = topology_ctrl.dataset_id
    return envelope


def run_text_query(args, node_dir: Path, topology_ctrl: TopologyCtrlRegister, node_id: str) -> int:
    """Handles a --data query: one sentence in, one validated syntax tree out."""
    if args.data is not None and args.data_file:
        print("lllayer: use either --data or --data-file, not both", file=sys.stderr)
        return 2
    if args.data is not None:
        query_text = args.data
    elif args.data_file:
        data_path = Path(args.data_file)
        if not data_path.is_file():
            print("lllayer: text file not found: " + str(data_path), file=sys.stderr)
            return 2
        query_text = data_path.read_text(encoding="utf-8-sig")
    else:
        print("lllayer: --route needs --data or --data-file with the sentence to route", file=sys.stderr)
        return 2

    incoming_envelope: Optional[Envelope] = None
    if not sys.stdin.isatty():
        incoming_content = sys.stdin.read().strip()
        if incoming_content:
            incoming_envelope = Envelope.from_dict(json.loads(incoming_content))

    output_shape = args.format
    if output_shape == "auto":
        output_shape = "envelope" if incoming_envelope is not None else "report"

    try:
        if args.route is not None:
            # --route names the declared edge on the command line, so the sentence does not
            # have to mention the two nodes: the endpoints come from the caller.
            source, target = args.route
            if not args.topology_config:
                print("lllayer: --route needs --topology-config PATH with the declared topology", file=sys.stderr)
                return 2
            if args.grammar not in (GRAMMAR_AUTO, GRAMMAR_TOPOLOGY):
                print("lllayer: --route needs --grammar auto or topology, not " + args.grammar, file=sys.stderr)
                return 2
            result = route_topology_edge(
                query_text,
                load_topology_binding(Path(args.topology_config)),
                source,
                target,
            )
        else:
            result = route_text(
                query_text,
                grammar=args.grammar,
                topology_config=Path(args.topology_config) if args.topology_config else None,
                model_package=Path(args.model_package) if args.model_package else None,
                dataset_root=Path(args.dataset_root) if args.dataset_root else None,
                node_dir=node_dir,
                device=args.device,
                max_steps=args.max_decode_steps,
            )
    except (OrchestratorError, OSError) as error:
        print("lllayer: " + str(error), file=sys.stderr)
        return 2

    # The auto grammar silently falls back to the built-in alphabet when the given paths hold
    # nothing more specific. The fallback stays valid, but the user asked for something with
    # the paths, so the choice is reported on stderr instead of passing unnoticed.
    if (
        args.grammar == GRAMMAR_AUTO
        and result.grammar == GRAMMAR_GENERIC
        and (args.model_package or args.dataset_root or args.node_dir or args.topology_config)
    ):
        print(
            "lllayer: warning: no trained package or usable topology at the given paths; "
            "routed with the built-in generic grammar",
            file=sys.stderr,
        )

    # A decoded tree may hold non-ASCII payload tokens, so the console is set to UTF-8.
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):  # pragma: no cover - depends on the host stream
        pass

    if output_shape == "tree":
        print(result.tree)
    elif output_shape == "json":
        print(json.dumps(result.to_dict(), indent=2))
    elif output_shape == "envelope":
        envelope = text_query_envelope(node_id, topology_ctrl, result, incoming_envelope)
        print(json.dumps(envelope.to_dict(), indent=2))
    else:
        print(render_report(result))
    return 0


def build_turn_response(
    node_id: str,
    role: str,
    node_dir: Path,
    topology_ctrl: TopologyCtrlRegister,
    stdin_content: str,
    constrained_decoding: bool = False,
) -> Envelope:
    """Builds the answer envelope of one turn request given its raw stdin text.

    Shared by one-shot turn mode and by resident serve mode, so both shapes of execution answer
    exactly the same way. An empty stdin_content is the turn 0 seed request.
    """
    if not stdin_content:
        # Initial turn 0 request: emit seed payload
        seed_data = load_seed_payload(node_dir)
        # Ensure sender matches node_id
        seed_data["sender"] = node_id
        seed_data["topologyCtrl"] = topology_ctrl.to_dict()
        seed_data["datasetId"] = topology_ctrl.dataset_id
        return Envelope.from_dict(seed_data)

    incoming_envelope = Envelope.from_dict(json.loads(stdin_content))

    if incoming_envelope.turn == 0:
        # Emit seed payload
        seed_data = load_seed_payload(node_dir)
        seed_data["sender"] = node_id
        seed_data["topologyCtrl"] = topology_ctrl.to_dict()
        seed_data["datasetId"] = topology_ctrl.dataset_id
        return Envelope.from_dict(seed_data)

    envelope = generate_node_response(
        node_id=node_id,
        role=role,
        node_dir=node_dir,
        incoming=incoming_envelope,
        constrained_decoding=constrained_decoding,
    )
    # Propagate or preserve topologyCtrl and datasetId
    envelope.topologyCtrl = topology_ctrl.to_dict()
    envelope.datasetId = topology_ctrl.dataset_id
    return envelope


def write_serve_message(stream: Any, message: Dict[str, Any]) -> None:
    """Emits exactly one compact JSON line on the serve stream and flushes it.

    Framing is line delimited: the payload is dumped without indentation, so a reply never spans
    more than one line and the orchestrator can read it with a single readline.
    """
    stream.write(json.dumps(message) + "\n")
    stream.flush()


def serve_turn_mode(
    node_id: str,
    role: str,
    node_dir: Path,
    topology_ctrl: TopologyCtrlRegister,
    constrained_decoding: bool = False,
) -> int:
    """Resident node mode: one process answers many turn requests over standard I/O.

    The protocol is line delimited JSON in both directions. A request is either
    ``{"type": "turn", "envelope": {...}}`` or ``{"type": "turn"}`` for the turn 0 seed, and the
    node answers with ``{"type": "reply", "envelope": {...}}``. ``{"type": "shutdown"}`` ends the
    loop, and the end of stdin ends it too, so a parent that disappears never leaves a node behind.
    Specification files are re-read on every request through :func:`build_turn_response`, so a
    seed or turn payload edited between two turns is picked up without restarting the process.
    """
    # The envelope protocol is UTF-8 JSON regardless of the console code page of the host.
    for stream in (sys.stdin, sys.stdout):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):  # pragma: no cover - depends on the host stream
            pass

    write_serve_message(
        sys.stdout,
        {"type": "handshake", "protocol": SERVE_PROTOCOL_VERSION, "node_id": node_id},
    )

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError as exc:
            write_serve_message(sys.stdout, {"type": "error", "message": f"Invalid JSON request: {exc}"})
            continue

        if not isinstance(request, dict):
            write_serve_message(sys.stdout, {"type": "error", "message": "Serve request must be a JSON object."})
            continue

        request_type = request.get("type")
        if request_type == "shutdown":
            write_serve_message(sys.stdout, {"type": "bye", "node_id": node_id})
            return 0
        if request_type != "turn":
            write_serve_message(
                sys.stdout,
                {"type": "error", "message": f"Unknown serve request type: {request_type!r}."},
            )
            continue

        envelope_payload = request.get("envelope")
        incoming_text = "" if envelope_payload is None else json.dumps(envelope_payload)
        try:
            answer = build_turn_response(
                node_id=node_id,
                role=role,
                node_dir=node_dir,
                topology_ctrl=topology_ctrl,
                stdin_content=incoming_text,
                constrained_decoding=constrained_decoding,
            )
        except (OrchestratorError, OSError, ValueError, KeyError) as exc:
            # A broken specification is reported to the parent and the process keeps serving,
            # because the parent decides whether the node is worth restarting.
            write_serve_message(sys.stdout, {"type": "error", "message": str(exc)})
            continue

        write_serve_message(sys.stdout, {"type": "reply", "envelope": answer.to_dict()})

    # stdin reached EOF: the parent is gone, so the node exits instead of idling forever.
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="LingoLOGOS CLI Process Wrapper (lllayer) for isolated node execution.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  # interactive query REPL: the default on a terminal, one session, many sentences\n"
            "  lllayer --topology-config datasets/genesis/topology.json\n"
            "\n"
            "  # one-shot text query through the built-in alphabet (no node id needed)\n"
            "  lllayer --data \"riorganizza la sessione\" --format tree\n"
            "\n"
            "  # list the declared nodes and routes of a topology, then ride one of them\n"
            "  lllayer --topology-config datasets/genesis/topology.json --show-topology\n"
            "  lllayer --data \"quanto fa 1/2 + 1/3\" --grammar topology \\\n"
            "      --topology-config datasets/genesis/topology.json \\\n"
            "      --route domain_math reader_b\n"
            "\n"
            "  # node turn mode: the orchestrator pipes one envelope on stdin\n"
            "  lllayer --node-id agente_alfa --role proponent --node-dir datasets/agente_alfa\n"
        ),
    )
    parser.add_argument("--node-id", default=None, help="Arbitrary node identifier (required in turn mode; text queries default to \"query\").")
    parser.add_argument("--role", default="node", help="Role of the node (e.g. proponent, opponent, validator).")
    parser.add_argument("--node-dir", default=None, help="Path to the node dataset directory (required by turn mode).")
    parser.add_argument("--hardware-node-id", type=int, default=0, help="Physical node ID from strapping pins (0..15).")
    parser.add_argument("--probe-peers", type=int, default=0, help="Number of external peers discovered on board.")
    parser.add_argument("--dataset-id", type=int, default=0, help="Logical dataset ID assigned to this node.")
    parser.add_argument("--topology-ctrl-reg", type=str, default=None, help="Optional raw hex or JSON for TOPOLOGY_CTRL register.")
    parser.add_argument("--constrained-decoding", action="store_true", help="Enable in-memory AST-guided logits masker decoding.")
    parser.add_argument("--data", type=str, default=None, help="Text to route into a syntax tree (query mode, no envelope reply needed).")
    parser.add_argument("--data-file", type=str, default=None, help="Path of a UTF-8 text file holding the text to route.")
    parser.add_argument(
        "--route",
        nargs=2,
        metavar=("SOURCE", "TARGET"),
        default=None,
        help="Ride the declared topology edge SOURCE -> TARGET without requiring the sentence to name the nodes (needs --topology-config).",
    )
    parser.add_argument(
        "--grammar",
        choices=list(GRAMMAR_CHOICES),
        default=GRAMMAR_AUTO,
        help="Grammar source for --data: auto, generic, topology (declared topology) or dataset (trained package).",
    )
    parser.add_argument("--topology-config", type=str, default=None, help="Topology JSON declaring the nodes and routing matrix for --data.")
    parser.add_argument("--model-package", type=str, default=None, help="Release package folder with tokenizer.json, mask_spec.json and weights.")
    parser.add_argument("--dataset-root", type=str, default=None, help="Dataset folder whose checkpoints hold the release package.")
    parser.add_argument("--device", type=str, default="cpu", help="Torch device for the dataset grammar (cpu, cuda).")
    parser.add_argument("--max-decode-steps", type=int, default=None, help="Decode step cap for the dataset grammar.")
    parser.add_argument("--format", choices=["auto", "tree", "report", "json", "envelope"], default="auto", help="Output shape of a --data query.")
    parser.add_argument("--show-topology", action="store_true", help="Print the declared nodes and routing matrix of --topology-config and exit.")
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Start the interactive query REPL even when stdin is not a terminal (piped lines are read as sentences).",
    )
    parser.add_argument(
        "--one-shot",
        action="store_true",
        help="Never start the interactive REPL: keep the classic one-shot behaviour even on a terminal.",
    )
    parser.add_argument(
        SERVE_FLAG,
        action="store_true",
        help=(
            "Resident node mode: stay up and answer one turn per line of stdin with one line of "
            "stdout, instead of reading a single envelope and exiting. Used by the orchestrator to "
            "reuse one process across many turns."
        ),
    )
    args = parser.parse_args()

    query_mode = (
        args.data is not None
        or args.data_file is not None
        or args.route is not None
        or args.show_topology
    )
    # Interactive REPL gate: the session opens only when nothing else was asked for
    # explicitly and the user sits on a real terminal (or forces it with --interactive).
    # Piped stdin is the orchestrator, scripts and CI, so they never see the REPL;
    # --one-shot opts out explicitly, --data/--data-file/--route/--serve win over it.
    repl_mode = (
        not args.serve
        and not query_mode
        and not args.one_shot
        and (args.interactive or sys.stdin.isatty())
    )
    if not query_mode and not repl_mode and args.node_id is None:
        # Turn mode signs every envelope with the node id, so it stays mandatory there.
        parser.error("the following arguments are required: --node-id (turn mode)")
    node_id = args.node_id or "query"
    role = args.role
    if args.node_dir is None and not query_mode and not repl_mode:
        # Turn mode always reads seed_payload.json, so the folder stays mandatory there.
        parser.error("the following arguments are required: --node-dir")
    node_dir = Path(args.node_dir).resolve() if args.node_dir else None

    if repl_mode:
        # Interactive session: the topology (when given) is loaded once and every
        # sentence is routed through the same entry point as the one-shot query.
        return run_interactive_repl(args, node_dir)

    # Determine TOPOLOGY_CTRL configuration. A value that is neither an integer mask nor a
    # JSON object is a user error: it is reported as a clean message with exit code 2 instead
    # of letting int() or json.loads() raise a raw traceback out of the process.
    if args.topology_ctrl_reg:
        try:
            if args.topology_ctrl_reg.startswith("0x") or args.topology_ctrl_reg.isdigit():
                topology_ctrl = TopologyCtrlRegister.unpack(int(args.topology_ctrl_reg, 0))
            else:
                topology_ctrl = TopologyCtrlRegister.from_dict(json.loads(args.topology_ctrl_reg))
        except (ValueError, OrchestratorError) as error:
            print(
                "lllayer: --topology-ctrl-reg must be an integer mask (decimal or 0x...) "
                "or a JSON object: " + str(error),
                file=sys.stderr,
            )
            return 2
    else:
        topology_ctrl = discover_board_topology(
            hardware_node_id=args.hardware_node_id,
            discovered_peers_count=args.probe_peers,
            dataset_id=args.dataset_id,
        )

    # Query mode: the node answers one sentence and returns one validated tree.
    if args.show_topology:
        if not args.topology_config:
            print("lllayer: --show-topology needs --topology-config PATH", file=sys.stderr)
            return 2
        try:
            binding = load_topology_binding(Path(args.topology_config))
        except (OrchestratorError, OSError) as error:
            print("lllayer: " + str(error), file=sys.stderr)
            return 2
        declaration = binding.to_dict()
        declaration["topologyCtrl"] = topology_ctrl.to_dict()
        print(json.dumps(declaration, indent=2))
        return 0

    if args.data is not None or args.data_file is not None or args.route is not None:
        return run_text_query(args, node_dir, topology_ctrl, node_id)

    # Turn mode: --node-dir was validated above and is therefore present here.
    assert node_dir is not None

    if args.serve:
        # Resident mode: this process answers many turns and exits on shutdown or end of stdin.
        return serve_turn_mode(
            node_id=node_id,
            role=role,
            node_dir=node_dir,
            topology_ctrl=topology_ctrl,
            constrained_decoding=args.constrained_decoding,
        )

    # One-shot turn mode: read the incoming envelope from stdin, answer once, exit.
    stdin_content = sys.stdin.read().strip()
    envelope = build_turn_response(
        node_id=node_id,
        role=role,
        node_dir=node_dir,
        topology_ctrl=topology_ctrl,
        stdin_content=stdin_content,
        constrained_decoding=args.constrained_decoding,
    )

    # Print output envelope JSON to stdout
    print(json.dumps(envelope.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
