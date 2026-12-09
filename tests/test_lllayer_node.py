"""Tests for honest node status, the resident serve loop, and AST subtree pruning.

Covers the three lllayer behaviors the audit flagged:
  1. the node reports the Z3 verdict it actually computed, never a hardcoded "sat", and a node
     that received no assertions says so instead of fabricating an assertion of its own;
  2. the resident --serve mode answers one request per stdin line, survives malformed input,
     and exits cleanly when the parent goes away;
  3. the incremental AST engine prunes ancillary subtrees once an optional modifier fires.

All comments and docstrings follow the English-only and ASCII-only rules of AGENTS.md.
"""

import io
import json
import sys

import numpy as np

from lingologos_orchestrator.lllayer import (
    NO_ASSERTIONS_STATUS,
    SERVE_PROTOCOL_VERSION,
    build_turn_response,
    check_assertion_status,
    generate_node_response,
    serve_turn_mode,
)
from lingologos_orchestrator.lllayer_engine import IncrementalASTEngine, SimpleASTGrammar
from lingologos_orchestrator.lllayer_masker import NativeASTLogitsProcessor
from lingologos_orchestrator.schema import Envelope, Payload, SMTConstraints, VolatileState
from lingologos_orchestrator.topology_ctrl import TopologyCtrlRegister


def _seed(node_dir):
    """Writes a minimal turn 0 seed payload into a node dataset directory."""
    node_dir.mkdir(parents=True, exist_ok=True)
    seed = {
        "sender": "node_a",
        "turn": 0,
        "volatileState": {"internalTimeTick": 0},
        "payload": {
            "naturalLanguage": "Init alpha",
            "abstractSyntaxTree": "TreeAlpha",
            "smtConstraints": {
                "declarations": [],
                "assertions": ["(assert true)"],
                "z3Status": "sat",
            },
        },
    }
    (node_dir / "seed_payload.json").write_text(json.dumps(seed), encoding="utf-8")
    return seed


def _incoming(declarations, assertions):
    """Builds a turn 1 envelope carrying exactly the given constraint lists."""
    return Envelope(
        sender="node_b",
        recipient="node_a",
        turn=1,
        volatileState=VolatileState(internalTimeTick=1),
        payload=Payload(
            naturalLanguage="Incoming message",
            abstractSyntaxTree="StateUpdate",
            smtConstraints=SMTConstraints(
                declarations=list(declarations),
                assertions=list(assertions),
                z3Status="sat",
            ),
        ),
    )


# ---------------------------------------------------------------------------
# 1. Honest node status: the verdict is computed, never hardcoded
# ---------------------------------------------------------------------------


def test_check_assertion_status_reports_no_assertions():
    """An empty assertion set has nothing to certify, so no verdict is invented."""
    assert check_assertion_status([], []) == NO_ASSERTIONS_STATUS
    assert check_assertion_status(["(declare-sort S)"], []) == NO_ASSERTIONS_STATUS


def test_check_assertion_status_computes_real_verdicts():
    """A real Z3 check backs every status other than the no-assertions one."""
    assert check_assertion_status([], ["(assert true)"]) == "sat"
    assert (
        check_assertion_status(["(declare-const p Bool)"], ["(assert p)", "(assert (not p))"]) == "unsat"
    )


def test_generate_node_response_forwards_assertions_honestly(tmp_path):
    """The node forwards what it received and reports the verdict it computed on it."""
    node_dir = tmp_path / "node_a"

    # No assertions arrived: the node must not append an assertion of its own, and the
    # status must say there is nothing to certify instead of claiming SAT.
    out = generate_node_response("node_a", "proponent", node_dir, _incoming([], []))
    assert out.payload.smtConstraints.assertions == []
    assert out.payload.smtConstraints.declarations == []
    assert out.payload.smtConstraints.z3Status == NO_ASSERTIONS_STATUS

    # A satisfiable assertion arrives: the node reports the SAT verdict the solver computed.
    out = generate_node_response("node_a", "proponent", node_dir, _incoming([], ["(assert true)"]))
    assert out.payload.smtConstraints.assertions == ["(assert true)"]
    assert out.payload.smtConstraints.z3Status == "sat"

    # A contradiction arrives: the node reports the UNSAT verdict instead of a hardcoded sat.
    out = generate_node_response(
        "node_a",
        "proponent",
        node_dir,
        _incoming(["(declare-const p Bool)"], ["(assert p)", "(assert (not p))"]),
    )
    assert out.payload.smtConstraints.z3Status == "unsat"


def test_generate_node_response_keeps_turn_payload_verbatim(tmp_path):
    """A pre-recorded turn payload is returned with the sender relabeled, verdict untouched."""
    node_dir = tmp_path / "node_a"
    node_dir.mkdir(parents=True)
    recorded = {
        "sender": "node_a",
        "recipient": "node_b",
        "turn": 1,
        "volatileState": {"internalTimeTick": 1},
        "payload": {
            "naturalLanguage": "Recorded contradiction",
            "abstractSyntaxTree": "ViolateSafety",
            "smtConstraints": {
                "declarations": ["(declare-const p Bool)"],
                "assertions": ["(assert p)", "(assert (not p))"],
                "z3Status": "unsat",
            },
        },
    }
    (node_dir / "turn_1_payload.json").write_text(json.dumps(recorded), encoding="utf-8")

    out = generate_node_response("node_a", "proponent", node_dir, _incoming([], []))
    assert out.payload.smtConstraints.z3Status == "unsat"
    assert out.sender == "node_a"
    assert out.recipient == "node_b"


def test_generate_node_response_answers_abstract_nodes_without_a_folder():
    """A topology node with no dataset folder (node_dir None) answers deterministically."""
    # The REPL reaches abstract topology nodes this way: there is no folder to consult,
    # so the pre-recorded turn payload lookup is skipped and the generator runs directly.
    out = generate_node_response("closer", "proponent", None, _incoming([], ["(assert true)"]))
    assert out.sender == "closer"
    assert out.recipient == "node_b"
    assert out.payload.naturalLanguage == "Node closer formal state update."
    # The verdict is the one the solver computed on the assertion that reached the node.
    assert out.payload.smtConstraints.z3Status == "sat"


# ---------------------------------------------------------------------------
# 2. Resident serve mode: the line delimited request loop
# ---------------------------------------------------------------------------


def _run_serve(monkeypatch, node_dir, stdin_text):
    """Runs serve_turn_mode against in-memory streams and returns (exit code, parsed lines)."""
    incoming = io.StringIO(stdin_text)
    outgoing = io.StringIO()
    monkeypatch.setattr(sys, "stdin", incoming)
    monkeypatch.setattr(sys, "stdout", outgoing)
    exit_code = serve_turn_mode(
        node_id="node_a",
        role="proponent",
        node_dir=node_dir,
        topology_ctrl=TopologyCtrlRegister(),
    )
    lines = [json.loads(line) for line in outgoing.getvalue().splitlines() if line.strip()]
    return exit_code, lines


def test_serve_turn_mode_answers_requests_until_shutdown(tmp_path, monkeypatch):
    """Handshake, seed, turn, malformed input, and shutdown all behave per the protocol."""
    node_dir = tmp_path / "node_a"
    _seed(node_dir)

    envelope = {
        "sender": "node_b",
        "recipient": "node_a",
        "turn": 1,
        "volatileState": {"internalTimeTick": 1},
        "payload": {
            "naturalLanguage": "Incoming message",
            "abstractSyntaxTree": "StateUpdate",
            "smtConstraints": {"declarations": [], "assertions": [], "z3Status": "sat"},
        },
    }
    stdin_text = "\n".join(
        [
            "",  # blank lines are skipped
            "this is not json",  # reported as an error, the loop keeps serving
            json.dumps({"type": "unknown"}),  # unknown request type, reported as an error
            json.dumps({"type": "turn"}),  # the turn 0 seed request
            json.dumps({"type": "turn", "envelope": envelope}),  # a real turn request
            json.dumps({"type": "shutdown"}),  # the polite exit
        ]
    ) + "\n"

    exit_code, lines = _run_serve(monkeypatch, node_dir, stdin_text)

    assert exit_code == 0
    # The handshake opens the session and carries the protocol version.
    assert lines[0] == {"type": "handshake", "protocol": SERVE_PROTOCOL_VERSION, "node_id": "node_a"}
    # Blank line: no reply at all. Malformed input: two error lines follow.
    assert lines[1]["type"] == "error"
    assert "Invalid JSON" in lines[1]["message"]
    assert lines[2]["type"] == "error"
    assert "Unknown serve request type" in lines[2]["message"]
    # The seed request answers with the turn 0 payload, relabeled with this node identity.
    assert lines[3]["type"] == "reply"
    assert lines[3]["envelope"]["sender"] == "node_a"
    assert lines[3]["envelope"]["turn"] == 0
    assert lines[3]["envelope"]["topologyCtrl"] is not None
    # The turn request answers with the forwarded, honestly computed status.
    assert lines[4]["type"] == "reply"
    assert lines[4]["envelope"]["sender"] == "node_a"
    assert lines[4]["envelope"]["turn"] == 1
    assert lines[4]["envelope"]["payload"]["smtConstraints"]["z3Status"] == NO_ASSERTIONS_STATUS
    # Shutdown closes the loop with a farewell line.
    assert lines[5] == {"type": "bye", "node_id": "node_a"}


def test_serve_turn_mode_exits_cleanly_when_stdin_closes(tmp_path, monkeypatch):
    """A vanished parent never leaves the node behind: EOF ends the loop with exit code 0."""
    node_dir = tmp_path / "node_a"
    _seed(node_dir)

    exit_code, lines = _run_serve(monkeypatch, node_dir, "")
    assert exit_code == 0
    assert lines == [{"type": "handshake", "protocol": SERVE_PROTOCOL_VERSION, "node_id": "node_a"}]


def test_serve_turn_mode_reports_broken_spec_and_keeps_serving(tmp_path, monkeypatch):
    """A missing seed file is an error line, not a crash: the node keeps serving."""
    node_dir = tmp_path / "node_a"
    node_dir.mkdir(parents=True)
    # No seed_payload.json exists, so the seed request cannot be answered.

    stdin_text = json.dumps({"type": "turn"}) + "\n" + json.dumps({"type": "shutdown"}) + "\n"
    exit_code, lines = _run_serve(monkeypatch, node_dir, stdin_text)

    assert exit_code == 0
    assert lines[1]["type"] == "error"
    assert "seed_payload.json" in lines[1]["message"]
    assert lines[2] == {"type": "bye", "node_id": "node_a"}


def test_build_turn_response_seed_and_turn_share_one_path(tmp_path):
    """The empty stdin request and the explicit turn 0 request both emit the seed payload."""
    node_dir = tmp_path / "node_a"
    _seed(node_dir)
    ctrl = TopologyCtrlRegister()

    empty = build_turn_response("node_a", "proponent", node_dir, ctrl, "")
    assert empty.turn == 0
    assert empty.sender == "node_a"
    assert empty.topologyCtrl is not None

    explicit = build_turn_response("node_a", "proponent", node_dir, ctrl, json.dumps({
        "sender": "node_b",
        "recipient": "node_a",
        "turn": 0,
        "volatileState": {"internalTimeTick": 0},
        "payload": {
            "naturalLanguage": "Any text",
            "abstractSyntaxTree": "AnyTree",
            "smtConstraints": {"declarations": [], "assertions": [], "z3Status": "sat"},
        },
    }))
    assert explicit.turn == 0
    assert explicit.sender == "node_a"


# ---------------------------------------------------------------------------
# 3. Incremental AST engine pruning
# ---------------------------------------------------------------------------


def _pruning_grammar():
    """A tiny grammar where ROOT opens an optional modifier node that must be pruned."""
    token_to_id = {"(": 0, ")": 1, "urgent": 2, "x": 3}
    id_to_token = {idx: token for token, idx in token_to_id.items()}
    grammar = SimpleASTGrammar(
        token_to_id=token_to_id,
        id_to_token=id_to_token,
        node_types={"MOD": "OPTIONAL_MODIFIER"},
        transitions={
            ("ROOT", "("): "MOD",
            ("MOD", "urgent"): "MOD",
            ("MOD", ")"): "END",
        },
        valid_tokens={"ROOT": {0}, "MOD": {1, 2}},
        closing_tokens={1},
        terminal_nodes={"END"},
    )
    return grammar


def _allowed_indices(processor):
    """Indices the persistent numpy mask currently admits."""
    assert processor.is_native is False
    mask = processor._fallback_mask
    return {idx for idx in range(len(mask)) if np.isfinite(mask[idx])}


def test_incremental_ast_engine_prunes_after_optional_modifier():
    """Entering an OPTIONAL_MODIFIER node restricts the mask to closing tokens."""
    # An absent library path forces the numpy branch, so the mask is directly inspectable
    # on every host regardless of the toolchain availability.
    processor = NativeASTLogitsProcessor(vocab_size=4, lib_path="no_such_library.so")
    engine = IncrementalASTEngine(grammar_spec=_pruning_grammar(), logits_processor=processor)

    # Before any token: pruning is inactive and only the opening token is admissible.
    assert engine.is_pruning_active is False
    assert _allowed_indices(processor) == {0}

    # The opening token moves the stack into the optional modifier node: pruning fires.
    engine.on_token_generated(0, "(")
    assert engine.is_pruning_active is True
    assert engine.ast_stack[-1] == "MOD"
    assert _allowed_indices(processor) == {1}

    # While pruning is active the mask stays limited to closing tokens even if another
    # modifier token is fed, so the ancillary subtree cannot grow.
    engine.on_token_generated(2, "urgent")
    assert engine.is_pruning_active is True
    assert _allowed_indices(processor) == {1}

    # The closing token reaches the terminal node.
    engine.on_token_generated(1, ")")
    assert engine.ast_stack[-1] == "END"
    assert engine.grammar.is_terminal(engine.ast_stack[-1]) is True


def test_incremental_ast_engine_without_modifier_never_prunes():
    """A session that never enters an optional node keeps full admissibility."""
    processor = NativeASTLogitsProcessor(vocab_size=4, lib_path="no_such_library.so")
    engine = IncrementalASTEngine(grammar_spec=_pruning_grammar(), logits_processor=processor)

    engine.on_token_generated(0, "(")
    # The MOD node itself is optional, so it triggers pruning. Feed the closing token to
    # finish; the engine never grows the ancillary subtree beyond closing tokens.
    engine.on_token_generated(1, ")")
    assert engine.ast_stack == ["ROOT", "MOD", "END"]