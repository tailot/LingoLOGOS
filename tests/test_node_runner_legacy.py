"""Fallback tests for node scripts that predate the resident process protocol.

Every node folder shipped by the datasets answers exactly one request per process: the envelope
arrives as JSON on stdin, the script reads until end of input, prints the reply envelope on stdout
and exits. The runner must detect the missing handshake and serve such a node with one short
lived process per turn, while a node that announces a wrong protocol version stays a hard error.
"""

import sys
from pathlib import Path

import pytest

from lingologos_orchestrator import node_runner as node_runner_module
from lingologos_orchestrator.node_runner import NodeHandshakeError, NodeProcessRunner
from lingologos_orchestrator.schema import Envelope, Payload, SMTConstraints, VolatileState


SINGLE_SHOT_SCRIPT = """
import json, os, sys
incoming = json.loads(sys.stdin.read())
answer = {
    "sender": incoming["recipient"],
    "recipient": incoming["sender"],
    "turn": incoming["turn"],
    "volatileState": incoming["volatileState"],
    "payload": {
        "naturalLanguage": "single shot pid " + str(os.getpid()),
        "abstractSyntaxTree": "Echo (Root)",
        "smtConstraints": {
            "declarations": ["(declare-sort State)"],
            "assertions": ["(assert true)"],
            "z3Status": "sat",
        },
    },
}
sys.stdout.write(json.dumps(answer) + "\\n")
"""

WRONG_PROTOCOL_SCRIPT = """
import json, sys
sys.stdout.write(json.dumps({"type": "handshake", "protocol": "bogus-v0"}) + "\\n")
sys.stdout.flush()
for line in sys.stdin:
    pass
"""


def _spec_dir(tmp_path: Path, node_id: str) -> Path:
    """Writes the minimal specification folder of one node."""
    node_dir = tmp_path / "datasets" / node_id
    node_dir.mkdir(parents=True)
    (node_dir / "ontology.smt2").write_text("(declare-sort State)\n", encoding="utf-8")
    return node_dir


def _runner_with_script(tmp_path: Path, node_id: str, script_source: str) -> NodeProcessRunner:
    """Builds a runner whose executable is one stub script run by this interpreter."""
    _spec_dir(tmp_path, node_id)
    script = tmp_path / f"{node_id}_agent.py"
    script.write_text(script_source, encoding="utf-8")
    runner = NodeProcessRunner(
        node_id=node_id,
        executable="stub_agent",
        role="proponent",
        datasets_dir=tmp_path / "datasets",
        workspace_dir=tmp_path,
        timeout_seconds=10.0,
    )
    # The stub is a Python script, so the resolved command line is this interpreter and the file.
    runner.command_path = [sys.executable, str(script)]
    return runner


def _turn_envelope(node_id: str, turn: int) -> Envelope:
    """Builds one valid request envelope addressed to the node."""
    return Envelope(
        sender="peer_node",
        recipient=node_id,
        turn=turn,
        volatileState=VolatileState(internalTimeTick=turn),
        payload=Payload(
            naturalLanguage="propose transition",
            abstractSyntaxTree="Transition (s1 s2)",
            smtConstraints=SMTConstraints(
                declarations=["(declare-sort State)"],
                assertions=["(assert true)"],
            ),
        ),
    )


def test_single_shot_node_is_served_by_one_process_per_turn(tmp_path):
    """A node that never announces the protocol answers every turn from a fresh process."""
    node_id = "legacy_single_shot_agent"
    runner = _runner_with_script(tmp_path, node_id, SINGLE_SHOT_SCRIPT)
    try:
        first = runner.execute_turn(_turn_envelope(node_id, 1))
        assert first.sender == node_id
        assert first.recipient == "peer_node"
        assert first.turn == 1
        assert first.payload.naturalLanguage.startswith("single shot pid ")

        second = runner.execute_turn(_turn_envelope(node_id, 2))
        assert second.turn == 2
        # One process per turn: the two answers come from different interpreter processes.
        assert second.payload.naturalLanguage != first.payload.naturalLanguage
        assert runner.is_alive() is False
    finally:
        runner.close()


def test_wrong_protocol_announcement_stays_an_error(tmp_path):
    """A node that announces a protocol version the runner does not know is refused, not faked."""
    node_id = "wrong_protocol_agent"
    runner = _runner_with_script(tmp_path, node_id, WRONG_PROTOCOL_SCRIPT)
    try:
        with pytest.raises(NodeHandshakeError):
            runner.execute_turn(_turn_envelope(node_id, 1))
    finally:
        runner.close()


def test_no_child_survives_a_legacy_session(tmp_path):
    """Closing the legacy runner leaves no live process behind."""
    node_id = "legacy_cleanup_agent"
    runner = _runner_with_script(tmp_path, node_id, SINGLE_SHOT_SCRIPT)
    try:
        runner.execute_turn(_turn_envelope(node_id, 1))
    finally:
        runner.close()
    assert runner.process_pid() is None
    assert runner not in node_runner_module._live_runners
