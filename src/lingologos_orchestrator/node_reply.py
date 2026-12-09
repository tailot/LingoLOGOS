"""Node response generation shared by the turn mode and the interactive REPL.

A node answers an incoming envelope with one of its own: a natural language line, an
abstract syntax tree, and the SMT verdict the solver actually computed on the assertions
that reached the node. This module holds that generation so the one-shot turn mode, the
resident serve mode and the REPL all answer through exactly the same code path.

It lives apart from :mod:`lingologos_orchestrator.lllayer` because that module imports
the REPL; keeping the response generator here breaks the cycle and lets both import it.
The verdict is never hardcoded: an empty assertion set is reported as
:data:`NO_ASSERTIONS_STATUS` instead of a SAT verdict the node never computed.
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional

from .schema import Envelope, Payload, SMTConstraints, VolatileState
from .lllayer_text import route_text

#: z3Status reported when a node collected no assertions at all: there is nothing to certify,
#: so the node never claims a verdict it did not compute.
NO_ASSERTIONS_STATUS = "no_assertions"


def check_assertion_status(declarations, assertions) -> str:
    """Runs a real Z3 check on the collected assertions and returns the verdict.

    The node reports the status it actually computed, never a hardcoded one. An empty
    assertion set has nothing to certify and is reported as :data:`NO_ASSERTIONS_STATUS`,
    instead of appending an "(assert true)" of its own and reporting the SAT verdict of an
    assertion it never received. A solver failure is reported as "error".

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


def load_seed_payload(node_dir: Path) -> Dict[str, Any]:
    """Loads Turn 0 seed payload from the node dataset directory."""
    seed_path = node_dir / "seed_payload.json"
    if not seed_path.is_file():
        raise FileNotFoundError(f"Missing seed_payload.json in {node_dir}")
    with open(seed_path, "r", encoding="utf-8") as f:
        return json.load(f)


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
    node_dir: Optional[Path],
    incoming: Envelope,
    constrained_decoding: bool = False,
) -> Envelope:
    """Generates the next envelope from this node given the incoming message.

    ``node_dir`` may be ``None`` for an abstract topology node that carries no dataset
    folder: the pre-recorded turn payload lookup is then skipped and the deterministic
    response below is produced. When a folder is given, a ``turn_<n>_payload.json`` file
    recorded there is answered verbatim, so a scripted node and a generated one share the
    same entry point.
    """
    next_turn = incoming.turn
    current_tick = incoming.volatileState.internalTimeTick

    # Check if a custom script or pre-recorded turn payload exists in node_dir
    turn_file = (node_dir / f"turn_{next_turn}_payload.json") if node_dir is not None else None
    if turn_file is not None and turn_file.is_file():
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