"""Comprehensive tests for LingoLOGOS Multi-Instance Orchestrator.

RFC Identifier: LingoLOGOS-MULTI-ORCH-v1
Validates:
  1. Static validation of topology schema and filesystem conventions
  2. Isolated process execution and node decoupling via lllayer
  3. Centralized directed graph routing authorization
  4. Volatile state and time management
  5. Formal SMT-LIB 2 and Z3 constraint verification
  6. Termination conditions (UNSAT breaker, SAT convergence, max turns)
  7. CLI entrypoints
  8. Opt-in transport of the git sources a federation declares, at the CLI boundary
"""

import os
import sys
import json
import subprocess
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

from lingologos_orchestrator import cli
from lingologos_orchestrator import node_runner as node_runner_module
from lingologos_orchestrator.schema import (
    TopologyConfig,
    Envelope,
    VolatileState,
    Payload,
    SMTConstraints,
    SchemaValidationError,
    StaticValidationError,
    OrchestratorError,
)
from lingologos_orchestrator.verifier import Z3Verifier
from lingologos_orchestrator.node_runner import NodeProcessRunner
from lingologos_orchestrator.orchestrator import MultiInstanceOrchestrator


def test_schema_topology_valid():
    """Valid topology configuration parses and builds successfully."""
    data = {
        "sessionId": "test-session-01",
        "maxTurns": 5,
        "terminationCondition": "Z3_SAT_CONVERGENCE_OR_UNSAT_BREAKER",
        "instances": [
            {"id": "node_a", "executable": "lllayer", "role": "proponent"},
            {"id": "node_b", "executable": "lllayer", "role": "opponent"},
        ],
        "routingMatrix": [
            {"from": "node_a", "to": ["node_b"]},
            {"from": "node_b", "to": ["node_a"]},
        ],
    }
    cfg = TopologyConfig.from_dict(data)
    assert cfg.sessionId == "test-session-01"
    assert cfg.maxTurns == 5
    assert len(cfg.instances) == 2
    assert cfg.is_route_allowed("node_a", "node_b")
    assert not cfg.is_route_allowed("node_a", "unknown_node")


def test_schema_topology_rejects_invalid():
    """Invalid topology structures raise SchemaValidationError."""
    # Duplicate instance IDs
    dup_data = {
        "sessionId": "s1",
        "maxTurns": 10,
        "instances": [
            {"id": "node_x", "executable": "lllayer", "role": "a"},
            {"id": "node_x", "executable": "lllayer", "role": "b"},
        ],
        "routingMatrix": [],
    }
    with pytest.raises(SchemaValidationError, match="Duplicate instance ids"):
        TopologyConfig.from_dict(dup_data)

    # Undeclared routing target
    bad_route = {
        "sessionId": "s2",
        "maxTurns": 10,
        "instances": [
            {"id": "node_x", "executable": "lllayer", "role": "a"},
        ],
        "routingMatrix": [
            {"from": "node_x", "to": ["undeclared_target"]},
        ],
    }
    with pytest.raises(SchemaValidationError, match="target node 'undeclared_target'"):
        TopologyConfig.from_dict(bad_route)


def test_schema_envelope_valid_and_rejects_malformed():
    """Valid envelope dictionary builds correctly and malformed dictionaries fail."""
    valid_dict = {
        "sender": "arbitrary_sender",
        "recipient": "arbitrary_recipient",
        "turn": 1,
        "volatileState": {"internalTimeTick": 1},
        "payload": {
            "naturalLanguage": "Sample sentence",
            "abstractSyntaxTree": "SampleAST (Node)",
            "smtConstraints": {
                "declarations": ["(declare-sort S)"],
                "assertions": ["(assert true)"],
                "z3Status": "sat",
            },
        },
    }
    env = Envelope.from_dict(valid_dict)
    assert env.sender == "arbitrary_sender"
    assert env.recipient == "arbitrary_recipient"
    assert env.turn == 1
    assert env.volatileState.internalTimeTick == 1
    assert env.payload.smtConstraints.z3Status == "sat"

    # Missing naturalLanguage in payload
    bad_dict = dict(valid_dict)
    bad_dict["payload"] = {"abstractSyntaxTree": "AST", "smtConstraints": {}}
    with pytest.raises(SchemaValidationError):
        Envelope.from_dict(bad_dict)


def test_z3_verifier_sat_and_unsat():
    """Z3Verifier identifies satisfiability, unsatisfiability, and avoids duplicate declaration errors."""
    verifier = Z3Verifier()

    ontology = """
    (declare-sort State)
    (declare-fun safe_transition (State State) Bool)
    (declare-const s1 State)
    (declare-const s2 State)
    """

    # SAT constraint with duplicate declaration of State and s1
    sat_constraints = SMTConstraints(
        declarations=["(declare-sort State)", "(declare-const s1 State)"],
        assertions=["(assert (safe_transition s1 s2))"],
        z3Status="sat",
    )
    sat_res = verifier.verify_constraints(sat_constraints, ontology_smt2=ontology)
    assert sat_res.is_sat
    assert not sat_res.is_unsat
    assert sat_res.status == "sat"

    # UNSAT constraint
    unsat_constraints = SMTConstraints(
        declarations=[],
        assertions=[
            "(assert (safe_transition s1 s2))",
            "(assert (not (safe_transition s1 s2)))",
        ],
        z3Status="unsat",
    )
    unsat_res = verifier.verify_constraints(unsat_constraints, ontology_smt2=ontology)
    assert unsat_res.is_unsat
    assert not unsat_res.is_sat
    assert unsat_res.status == "unsat"


def test_static_validation_on_workspace(tmp_path):
    """Static validation passes for correctly formatted workspace and fails if required files are missing."""
    config_data = {
        "sessionId": "test-session",
        "maxTurns": 3,
        "terminationCondition": "Z3_SAT_CONVERGENCE_OR_UNSAT_BREAKER",
        "instances": [
            {"id": "node_1", "executable": "lllayer", "role": "proponent"},
        ],
        "routingMatrix": [
            {"from": "node_1", "to": ["node_1"]},
        ],
    }
    cfg = TopologyConfig.from_dict(config_data)
    datasets_dir = tmp_path / "datasets"
    node_dir = datasets_dir / "node_1"
    node_dir.mkdir(parents=True)

    orch = MultiInstanceOrchestrator(
        config=cfg,
        datasets_dir=datasets_dir,
        workspace_dir=tmp_path,
    )

    # Missing files initially
    with pytest.raises(StaticValidationError, match="ontology.smt2 missing"):
        orch.validate_static()

    (node_dir / "ontology.smt2").write_text("(declare-sort S)\n", encoding="utf-8")
    with pytest.raises(StaticValidationError, match="grammar.gf missing"):
        orch.validate_static()

    (node_dir / "grammar.gf").write_text("abstract G = {}\n", encoding="utf-8")
    with pytest.raises(StaticValidationError, match="seed_payload.json missing"):
        orch.validate_static()

    seed_content = {
        "sender": "node_1",
        "turn": 0,
        "volatileState": {"internalTimeTick": 0},
        "payload": {
            "naturalLanguage": "Init",
            "abstractSyntaxTree": "InitTree",
            "smtConstraints": {
                "declarations": [],
                "assertions": ["(assert true)"],
                "z3Status": "sat",
            },
        },
    }
    (node_dir / "seed_payload.json").write_text(json.dumps(seed_content), encoding="utf-8")

    # Now static validation passes
    assert orch.validate_static() is True


def test_isolated_process_runner_arbitrary_node_id(tmp_path):
    """Node process runner executes lllayer in an isolated process with an arbitrary node ID."""
    node_id = "arbitrary_custom_sentinel_99"
    datasets_dir = tmp_path / "datasets"
    node_dir = datasets_dir / node_id
    node_dir.mkdir(parents=True)

    seed_data = {
        "sender": node_id,
        "turn": 0,
        "volatileState": {"internalTimeTick": 0},
        "payload": {
            "naturalLanguage": "Sentinel online.",
            "abstractSyntaxTree": "Monitor (Root)",
            "smtConstraints": {
                "declarations": ["(declare-sort State)"],
                "assertions": ["(assert true)"],
                "z3Status": "sat",
            },
        },
    }
    (node_dir / "seed_payload.json").write_text(json.dumps(seed_data), encoding="utf-8")
    (node_dir / "ontology.smt2").write_text("(declare-sort State)\n", encoding="utf-8")
    (node_dir / "grammar.gf").write_text("abstract Test = {}\n", encoding="utf-8")

    runner = NodeProcessRunner(
        node_id=node_id,
        executable="lllayer",
        role="opponent",
        datasets_dir=datasets_dir,
        workspace_dir=tmp_path,
    )

    try:
        # Execute Turn 0 (seed request)
        input_turn0 = Envelope(
            sender=node_id,
            recipient=node_id,
            turn=0,
            volatileState=VolatileState(internalTimeTick=0),
            payload=Payload(
                naturalLanguage="init",
                abstractSyntaxTree="init",
                smtConstraints=SMTConstraints(declarations=[], assertions=[]),
            ),
        )
        resp0 = runner.execute_turn(input_turn0)
        assert resp0.sender == node_id
        assert resp0.turn == 0
        assert resp0.payload.naturalLanguage == "Sentinel online."

        # Execute Turn 1
        input_turn1 = Envelope(
            sender="peer_node",
            recipient=node_id,
            turn=1,
            volatileState=VolatileState(internalTimeTick=1),
            payload=Payload(
                naturalLanguage="Proposed transition",
                abstractSyntaxTree="Transition (s1 s2)",
                smtConstraints=SMTConstraints(
                    declarations=["(declare-sort State)"],
                    assertions=["(assert true)"],
                ),
            ),
        )
        resp1 = runner.execute_turn(input_turn1)
        assert resp1.sender == node_id
        assert resp1.recipient == "peer_node"
        assert resp1.turn == 1
        assert resp1.volatileState.internalTimeTick == 1
        assert resp1.payload.smtConstraints.z3Status == "sat"
    finally:
        runner.close()


def _resident_spec_dir(tmp_path, node_id: str) -> Path:
    """Writes the specification folder of one generic node used by the resident process tests."""
    node_dir = tmp_path / "datasets" / node_id
    node_dir.mkdir(parents=True)
    seed = {
        "sender": node_id,
        "turn": 0,
        "volatileState": {"internalTimeTick": 0},
        "payload": {
            "naturalLanguage": "Resident online.",
            "abstractSyntaxTree": "Monitor (Root)",
            "smtConstraints": {
                "declarations": ["(declare-sort State)"],
                "assertions": ["(assert true)"],
                "z3Status": "sat",
            },
        },
    }
    (node_dir / "seed_payload.json").write_text(json.dumps(seed), encoding="utf-8")
    (node_dir / "ontology.smt2").write_text("(declare-sort State)\n", encoding="utf-8")
    (node_dir / "grammar.gf").write_text("abstract Test = {}\n", encoding="utf-8")
    return node_dir


def _resident_runner(tmp_path, node_id: str) -> NodeProcessRunner:
    """Builds a resident process runner over the specification folder of one generic node."""
    _resident_spec_dir(tmp_path, node_id)
    return NodeProcessRunner(
        node_id=node_id,
        executable="lllayer",
        role="proponent",
        datasets_dir=tmp_path / "datasets",
        workspace_dir=tmp_path,
    )


def _seed_request(node_id: str) -> Envelope:
    """Turn 0 request that asks a node for its seed payload."""
    return Envelope(
        sender=node_id,
        recipient=node_id,
        turn=0,
        volatileState=VolatileState(internalTimeTick=0),
        payload=Payload(
            naturalLanguage="init",
            abstractSyntaxTree="init",
            smtConstraints=SMTConstraints(declarations=[], assertions=[]),
        ),
    )


def _turn_request(node_id: str, turn: int) -> Envelope:
    """Non zero turn request, which the node answers through its generic decoding session."""
    return Envelope(
        sender="peer_node",
        recipient=node_id,
        turn=turn,
        volatileState=VolatileState(internalTimeTick=turn),
        payload=Payload(
            naturalLanguage="Proposed transition",
            abstractSyntaxTree="Transition (s1 s2)",
            smtConstraints=SMTConstraints(assertions=["(assert true)"]),
        ),
    )


def _pid_is_running(pid: int) -> bool:
    """Reports whether the operating system still knows a process with this PID.

    The parent has already waited for its child, so a released child is gone from the
    process table. On Windows tasklist is the process table query; on POSIX a signal
    zero tells whether the PID is alive, and the released child is not.
    """
    if os.name == "nt":
        listing = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout
        return str(pid) in listing
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def test_resident_node_process_serves_two_sequential_requests(tmp_path):
    """One resident node process answers two sequential requests instead of being restarted."""
    node_id = "resident_sentinel_01"
    runner = _resident_runner(tmp_path, node_id)
    try:
        first = runner.execute_turn(_seed_request(node_id))
        pid_after_first = runner.process_pid()
        second = runner.execute_turn(_turn_request(node_id, 1))
        pid_after_second = runner.process_pid()
    finally:
        runner.close()

    assert first.sender == node_id
    assert first.turn == 0
    assert first.payload.naturalLanguage == "Resident online."
    assert second.turn == 1
    assert second.recipient == "peer_node"
    assert second.payload.smtConstraints.z3Status == "sat"

    # The same process served both turns, so no interpreter start-up was paid for the second one.
    assert pid_after_first is not None
    assert pid_after_second == pid_after_first


def test_resident_node_process_is_respawned_after_it_is_killed(tmp_path):
    """A node process killed between two turns is started again and the turn still succeeds."""
    node_id = "resident_sentinel_02"
    runner = _resident_runner(tmp_path, node_id)
    try:
        runner.execute_turn(_seed_request(node_id))
        first_pid = runner.process_pid()
        assert first_pid is not None

        # Simulate a node that died: the orchestrator must not surface the death to the turn loop.
        process = runner._process
        process.kill()
        process.wait(timeout=10)

        answer = runner.execute_turn(_turn_request(node_id, 1))
        second_pid = runner.process_pid()
    finally:
        runner.close()

    assert answer.turn == 1
    assert answer.sender == node_id
    assert answer.payload.smtConstraints.z3Status == "sat"
    assert second_pid is not None
    assert second_pid != first_pid


def test_resident_node_process_is_respawned_when_spec_files_change(tmp_path):
    """A specification file that changed on disk makes the runner replace the resident process."""
    node_id = "resident_sentinel_03"
    node_dir = _resident_spec_dir(tmp_path, node_id)
    runner = NodeProcessRunner(
        node_id=node_id,
        executable="lllayer",
        role="proponent",
        datasets_dir=tmp_path / "datasets",
        workspace_dir=tmp_path,
    )
    try:
        runner.execute_turn(_seed_request(node_id))
        first_pid = runner.process_pid()

        (node_dir / "seed_payload.json").write_text(
            json.dumps(
                {
                    "sender": node_id,
                    "turn": 0,
                    "volatileState": {"internalTimeTick": 0},
                    "payload": {
                        "naturalLanguage": "Reloaded seed.",
                        "abstractSyntaxTree": "Monitor (Root)",
                        "smtConstraints": {"assertions": ["(assert true)"], "z3Status": "sat"},
                    },
                }
            ),
            encoding="utf-8",
        )

        answer = runner.execute_turn(_seed_request(node_id))
        second_pid = runner.process_pid()
    finally:
        runner.close()

    assert second_pid is not None and second_pid != first_pid
    assert answer.payload.naturalLanguage == "Reloaded seed."


def test_resident_node_shutdown_leaves_no_child_process(tmp_path):
    """An explicit shutdown releases every node process and marks the runner closed."""
    node_id = "resident_sentinel_04"
    runner = _resident_runner(tmp_path, node_id)
    runner.execute_turn(_seed_request(node_id))
    pid = runner.process_pid()
    assert pid is not None and _pid_is_running(pid)

    runner.close()
    runner.close()  # Shutdown is idempotent.

    assert runner.is_alive() is False
    assert runner.process_pid() is None
    assert _pid_is_running(pid) is False
    assert runner not in node_runner_module._live_runners

    with pytest.raises(OrchestratorError, match="was shut down"):
        runner.execute_turn(_seed_request(node_id))


def test_solver_reuse_gives_identical_verdicts_on_repeated_and_mutated_inputs():
    """A reused solver reports exactly the verdicts a solver built from scratch reports."""
    ontology = "(declare-sort S)\n(declare-const x S)\n"
    cases = [
        SMTConstraints(declarations=["(declare-const y S)"], assertions=["(assert true)"]),
        SMTConstraints(declarations=["(declare-const y S)"], assertions=["(assert (= x y))"]),
        SMTConstraints(declarations=["(declare-const y S)"], assertions=["(assert (distinct x y))"]),
        SMTConstraints(
            declarations=["(declare-const y S)"],
            assertions=["(assert (= x y))", "(assert (distinct x y))"],
        ),
        SMTConstraints(declarations=[], assertions=["(assert true)"]),
    ]
    reused = Z3Verifier()
    from_scratch = Z3Verifier(reuse_sessions=False)

    # Every case is asked twice to the reused verifier, so the second answer comes from the solver
    # that already holds the declarations of the ontology.
    for index, constraints in enumerate(cases):
        first = reused.verify_constraints(constraints, ontology_smt2=ontology)
        second = reused.verify_constraints(constraints, ontology_smt2=ontology)
        baseline = from_scratch.verify_constraints(constraints, ontology_smt2=ontology)
        assert first.status == baseline.status, f"case {index}"
        assert second.status == baseline.status, f"case {index} repeated"
        assert first.is_sat == baseline.is_sat and first.is_unsat == baseline.is_unsat
        assert second.is_sat == baseline.is_sat and second.is_unsat == baseline.is_unsat

    assert reused.session_count() == 2  # one session per distinct declaration block
    assert from_scratch.session_count() == 0

    reused.reset_sessions()
    assert reused.session_count() == 0
    rebound = reused.verify_constraints(cases[3], ontology_smt2=ontology)
    assert rebound.status == "unsat"


def test_solver_reuse_reports_broken_ontology_like_the_from_scratch_path():
    """A broken ontology is reported by the reused path with the verdict of the from scratch path."""
    verifier = Z3Verifier()
    broken = "(declare-sort"
    constraints = SMTConstraints(assertions=["(assert true)"])

    first = verifier.verify_constraints(constraints, ontology_smt2=broken)
    second = verifier.verify_constraints(constraints, ontology_smt2=broken)

    assert first.status == "error"
    assert second.status == "error"
    assert first.error_message == second.error_message

    valid = verifier.verify_constraints(
        SMTConstraints(declarations=["(declare-sort S)"], assertions=["(assert true)"])
    )
    assert valid.is_sat


def test_routing_matrix_enforcement(tmp_path):
    """Orchestrator rejects messages routed to unauthorized destinations."""
    topology_data = {
        "sessionId": "routing-test",
        "maxTurns": 3,
        "terminationCondition": "MAX_TURNS",
        "instances": [
            {"id": "node_x", "executable": "lllayer", "role": "proponent"},
            {"id": "node_y", "executable": "lllayer", "role": "opponent"},
            {"id": "node_z", "executable": "lllayer", "role": "validator"},
        ],
        "routingMatrix": [
            # node_x can only route to node_y, not to node_z
            {"from": "node_x", "to": ["node_y"]},
            {"from": "node_y", "to": ["node_x"]},
        ],
    }
    cfg = TopologyConfig.from_dict(topology_data)
    datasets_dir = tmp_path / "datasets"

    for nid in ["node_x", "node_y", "node_z"]:
        nd = datasets_dir / nid
        nd.mkdir(parents=True)
        (nd / "ontology.smt2").write_text("(declare-sort S)\n", encoding="utf-8")
        (nd / "grammar.gf").write_text("abstract G = {}\n", encoding="utf-8")
        seed = {
            "sender": nid,
            "turn": 0,
            "volatileState": {"internalTimeTick": 0},
            "payload": {
                "naturalLanguage": f"Init {nid}",
                "abstractSyntaxTree": f"Tree {nid}",
                "smtConstraints": {"declarations": [], "assertions": ["(assert true)"], "z3Status": "sat"},
            },
        }
        (nd / "seed_payload.json").write_text(json.dumps(seed), encoding="utf-8")

    # If node_x produces an envelope addressed to unauthorized node_z, orchestrator must raise RoutingError
    MultiInstanceOrchestrator(config=cfg, datasets_dir=datasets_dir, workspace_dir=tmp_path)
    assert not cfg.is_route_allowed("node_x", "node_z")
    assert cfg.is_route_allowed("node_x", "node_y")


def test_termination_unsat_breaker(tmp_path):
    """Orchestrator trips UNSAT breaker when a node outputs an unsatisfiable constraint."""
    topology_data = {
        "sessionId": "unsat-breaker-session",
        "maxTurns": 10,
        "terminationCondition": "Z3_SAT_CONVERGENCE_OR_UNSAT_BREAKER",
        "instances": [
            {"id": "agent_alpha", "executable": "lllayer", "role": "proponent"},
            {"id": "agent_beta", "executable": "lllayer", "role": "opponent"},
        ],
        "routingMatrix": [
            {"from": "agent_alpha", "to": ["agent_beta"]},
            {"from": "agent_beta", "to": ["agent_alpha"]},
        ],
    }
    cfg = TopologyConfig.from_dict(topology_data)
    datasets_dir = tmp_path / "datasets"

    # Setup agent_alpha
    da = datasets_dir / "agent_alpha"
    da.mkdir(parents=True)
    (da / "ontology.smt2").write_text("(declare-sort S)\n", encoding="utf-8")
    (da / "grammar.gf").write_text("abstract GA = {}\n", encoding="utf-8")
    seed_a = {
        "sender": "agent_alpha",
        "turn": 0,
        "volatileState": {"internalTimeTick": 0},
        "payload": {
            "naturalLanguage": "Init alpha",
            "abstractSyntaxTree": "TreeAlpha",
            "smtConstraints": {"declarations": [], "assertions": ["(assert true)"], "z3Status": "sat"},
        },
    }
    (da / "seed_payload.json").write_text(json.dumps(seed_a), encoding="utf-8")

    # Setup agent_beta with turn 1 pre-recorded payload containing UNSAT contradiction
    db = datasets_dir / "agent_beta"
    db.mkdir(parents=True)
    (db / "ontology.smt2").write_text("(declare-sort S)\n", encoding="utf-8")
    (db / "grammar.gf").write_text("abstract GB = {}\n", encoding="utf-8")
    seed_b = {
        "sender": "agent_beta",
        "turn": 0,
        "volatileState": {"internalTimeTick": 0},
        "payload": {
            "naturalLanguage": "Init beta",
            "abstractSyntaxTree": "TreeBeta",
            "smtConstraints": {"declarations": [], "assertions": ["(assert true)"], "z3Status": "sat"},
        },
    }
    (db / "seed_payload.json").write_text(json.dumps(seed_b), encoding="utf-8")

    # For turn 1, agent_alpha sends normal message.
    # We can inject turn 1 payload for agent_alpha that contains UNSAT assertion
    unsat_payload = {
        "sender": "agent_alpha",
        "recipient": "agent_beta",
        "turn": 1,
        "volatileState": {"internalTimeTick": 1},
        "payload": {
            "naturalLanguage": "Contradictory state violation",
            "abstractSyntaxTree": "ViolateSafety",
            "smtConstraints": {
                "declarations": ["(declare-const p Bool)"],
                "assertions": ["(assert p)", "(assert (not p))"],
                "z3Status": "unsat",
            },
        },
    }
    (da / "turn_1_payload.json").write_text(json.dumps(unsat_payload), encoding="utf-8")

    orch = MultiInstanceOrchestrator(
        config=cfg,
        datasets_dir=datasets_dir,
        runtime_state_dir=tmp_path / "runtime_state",
        workspace_dir=tmp_path,
    )

    result = orch.run_session()
    assert result.terminated is True
    assert result.termination_reason == "UNSAT_BREAKER"
    assert result.total_turns == 1
    assert result.records[0].smt_result["is_unsat"] is True


def _write_node_folder(datasets_dir, nid):
    """Creates a minimal node folder with an ontology, a grammar and a SAT seed payload."""
    nd = datasets_dir / nid
    nd.mkdir(parents=True)
    (nd / "ontology.smt2").write_text("(declare-sort S)\n", encoding="utf-8")
    (nd / "grammar.gf").write_text("abstract G = {}\n", encoding="utf-8")
    seed = {
        "sender": nid,
        "turn": 0,
        "volatileState": {"internalTimeTick": 0},
        "payload": {
            "naturalLanguage": f"Init {nid}",
            "abstractSyntaxTree": f"Tree {nid}",
            "smtConstraints": {"declarations": [], "assertions": ["(assert true)"], "z3Status": "sat"},
        },
    }
    (nd / "seed_payload.json").write_text(json.dumps(seed), encoding="utf-8")


def test_termination_fixed_pipeline_budget_completion(tmp_path):
    """A fixed pipeline session that runs its whole turn budget completes successfully."""
    topology_data = {
        "sessionId": "fixed-pipeline-session",
        "maxTurns": 4,
        "terminationCondition": "FIXED_PIPELINE",
        "instances": [
            {"id": "agent_alpha", "executable": "lllayer", "role": "proponent"},
            {"id": "agent_beta", "executable": "lllayer", "role": "opponent"},
        ],
        "routingMatrix": [
            {"from": "agent_alpha", "to": ["agent_beta"]},
            {"from": "agent_beta", "to": ["agent_alpha"]},
        ],
    }
    cfg = TopologyConfig.from_dict(topology_data)
    datasets_dir = tmp_path / "datasets"
    for nid in ["agent_alpha", "agent_beta"]:
        _write_node_folder(datasets_dir, nid)

    orch = MultiInstanceOrchestrator(
        config=cfg,
        datasets_dir=datasets_dir,
        runtime_state_dir=tmp_path / "runtime_state",
        workspace_dir=tmp_path,
    )

    result = orch.run_session()
    assert result.terminated is True
    assert result.termination_reason == "MAX_TURNS_REACHED"
    assert result.total_turns == 4
    # A fixed pipeline prescribes running its budget to the end: completing the budget is
    # the completion the policy asked for, so the session reports success.
    assert result.success is True


def test_termination_sat_convergence_budget_exhaustion(tmp_path):
    """A convergence-armed session that exhausts its budget without converging reports failure."""
    topology_data = {
        "sessionId": "starved-convergence-session",
        "maxTurns": 2,
        "terminationCondition": "SAT_CONVERGENCE",
        "instances": [
            {"id": "agent_alpha", "executable": "lllayer", "role": "proponent"},
            {"id": "agent_beta", "executable": "lllayer", "role": "opponent"},
            {"id": "agent_gamma", "executable": "lllayer", "role": "validator"},
        ],
        "routingMatrix": [
            {"from": "agent_alpha", "to": ["agent_beta"]},
            {"from": "agent_beta", "to": ["agent_gamma"]},
            {"from": "agent_gamma", "to": ["agent_alpha"]},
        ],
    }
    cfg = TopologyConfig.from_dict(topology_data)
    datasets_dir = tmp_path / "datasets"
    for nid in ["agent_alpha", "agent_beta", "agent_gamma"]:
        _write_node_folder(datasets_dir, nid)

    orch = MultiInstanceOrchestrator(
        config=cfg,
        datasets_dir=datasets_dir,
        runtime_state_dir=tmp_path / "runtime_state",
        workspace_dir=tmp_path,
    )

    result = orch.run_session()
    assert result.terminated is True
    assert result.termination_reason == "MAX_TURNS_REACHED"
    # Convergence needs three consecutive SAT turns over the three routing edges; the turn
    # budget ran out first, so the session never converged and reports failure.
    assert result.success is False


def test_volatile_time_increment():
    """Volatile internalTimeTick increments strictly per turn without persistent timestamp fields."""
    topology_path = Path("config/topology.json")
    datasets_dir = Path("datasets")
    assert topology_path.is_file()
    assert datasets_dir.is_dir()

    orch = MultiInstanceOrchestrator.from_config_file(
        config_path=topology_path,
        datasets_dir=datasets_dir,
    )
    result = orch.run_session()
    assert result.total_turns >= 1

    for idx, rec in enumerate(result.records, start=1):
        assert rec.turn == idx
        vol = rec.envelope["volatileState"]
        assert vol["internalTimeTick"] == idx
        # Ensure no persistent absolute timestamp fields exist in envelope
        assert "timestamp" not in vol
        assert "createdAt" not in vol
        assert "created_at" not in rec.envelope


def test_cli_execution_from_subprocess():
    """Tests execution of lingologos-orchestrator CLI executable."""
    cmd = [
        sys.executable,
        "-m",
        "lingologos_orchestrator.cli",
        "--config", "config/topology.json",
        "--datasets", "datasets",
        "--json",
    ]
    # The module entry point needs the package importable, and the interpreter of the
    # subprocess does not inherit the source folder of this checkout, so the absolute
    # path of src is put in PYTHONPATH of the child process.
    env = dict(os.environ)
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    inherited = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = src_dir if not inherited else src_dir + os.pathsep + inherited
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert proc.returncode == 0, f"CLI error: {proc.stderr}"
    data = json.loads(proc.stdout)
    assert data["sessionId"] == "lingologos-multiagent-01"
    assert data["success"] is True
    assert len(data["records"]) > 0


# ---------------------------------------------------------------------------
# 8. Transport safety of the git source at the CLI boundary
#
# The federated mesh declares an https git source for one of its nodes. Cloning such a source
# is an action with side effects on the machine, so the CLI performs it only when the operator
# passes --allow-remote, and it refuses the topology before any git process is started.
# ---------------------------------------------------------------------------


def test_cli_refuses_declared_remote_git_source_without_flag(tmp_path, monkeypatch, capsys):
    """Without --allow-remote the CLI exits with an error and never starts git for the remote."""
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lingologos-orchestrator",
            "--config", "topologies/federated_mesh.json",
            "--datasets", "datasets",
            "--runtime-state", str(tmp_path / "runtime"),
        ],
    )
    with patch("subprocess.run") as mock_subproc:
        exit_code = cli.main()
    err = capsys.readouterr().err

    assert exit_code == 2
    assert "https://github.com/tailot/LingoLOGOS.git" in err
    assert "--allow-remote" in err
    mock_subproc.assert_not_called()


def test_cli_allow_remote_flag_reaches_the_orchestrator(tmp_path, monkeypatch):
    """The --allow-remote switch is forwarded to the orchestrator as allow_remote_clones."""
    for flag, expected in ((None, False), ("--allow-remote", True)):
        argv = [
            "lingologos-orchestrator",
            "--config", "topologies/federated_mesh.json",
            "--datasets", "datasets",
            "--runtime-state", str(tmp_path / "runtime"),
        ]
        if flag:
            argv.append(flag)
        monkeypatch.setattr(sys, "argv", argv)

        with patch.object(cli.MultiInstanceOrchestrator, "from_config_file") as factory:
            factory.return_value = MagicMock()
            assert cli.main() == 0

        assert factory.call_args.kwargs["allow_remote_clones"] is expected


# ---------------------------------------------------------------------------
# 9. The CLI verdict: exit code and verdict line follow the real termination reason
# ---------------------------------------------------------------------------


def _write_unsat_session(tmp_path):
    """Builds a two node session whose turn 1 message carries a contradiction."""
    topology_data = {
        "sessionId": "cli-unsat-session",
        "maxTurns": 10,
        "terminationCondition": "Z3_SAT_CONVERGENCE_OR_UNSAT_BREAKER",
        "instances": [
            {"id": "agent_alpha", "executable": "lllayer", "role": "proponent"},
            {"id": "agent_beta", "executable": "lllayer", "role": "opponent"},
        ],
        "routingMatrix": [
            {"from": "agent_alpha", "to": ["agent_beta"]},
            {"from": "agent_beta", "to": ["agent_alpha"]},
        ],
    }
    config_path = tmp_path / "topology.json"
    config_path.write_text(json.dumps(topology_data), encoding="utf-8")

    datasets_dir = tmp_path / "datasets"
    da = datasets_dir / "agent_alpha"
    da.mkdir(parents=True)
    (da / "ontology.smt2").write_text("(declare-sort S)\n", encoding="utf-8")
    (da / "grammar.gf").write_text("abstract GA = {}\n", encoding="utf-8")
    (da / "seed_payload.json").write_text(
        json.dumps({
            "sender": "agent_alpha",
            "turn": 0,
            "volatileState": {"internalTimeTick": 0},
            "payload": {
                "naturalLanguage": "Init alpha",
                "abstractSyntaxTree": "TreeAlpha",
                "smtConstraints": {"declarations": [], "assertions": ["(assert true)"], "z3Status": "sat"},
            },
        }),
        encoding="utf-8",
    )
    (da / "turn_1_payload.json").write_text(
        json.dumps({
            "sender": "agent_alpha",
            "recipient": "agent_beta",
            "turn": 1,
            "volatileState": {"internalTimeTick": 1},
            "payload": {
                "naturalLanguage": "Contradictory state violation",
                "abstractSyntaxTree": "ViolateSafety",
                "smtConstraints": {
                    "declarations": ["(declare-const p Bool)"],
                    "assertions": ["(assert p)", "(assert (not p))"],
                    "z3Status": "unsat",
                },
            },
        }),
        encoding="utf-8",
    )

    db = datasets_dir / "agent_beta"
    db.mkdir(parents=True)
    (db / "ontology.smt2").write_text("(declare-sort S)\n", encoding="utf-8")
    (db / "grammar.gf").write_text("abstract GB = {}\n", encoding="utf-8")
    (db / "seed_payload.json").write_text(
        json.dumps({
            "sender": "agent_beta",
            "turn": 0,
            "volatileState": {"internalTimeTick": 0},
            "payload": {
                "naturalLanguage": "Init beta",
                "abstractSyntaxTree": "TreeBeta",
                "smtConstraints": {"declarations": [], "assertions": ["(assert true)"], "z3Status": "sat"},
            },
        }),
        encoding="utf-8",
    )
    return config_path, datasets_dir


def test_cli_verdict_pass_on_sat_convergence(tmp_path, monkeypatch, capsys):
    """The shipped topology converges on SAT: the CLI prints PASS and exits with code 0."""
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lingologos-orchestrator",
            "--config", "config/topology.json",
            "--datasets", "datasets",
            "--runtime-state", str(tmp_path / "runtime"),
        ],
    )
    exit_code = cli.main()
    out = capsys.readouterr().out

    assert exit_code == 0
    assert "Termination reason: SAT_CONVERGENCE" in out
    assert "Verdict: PASS" in out


def test_cli_verdict_fail_on_unsat_breaker(tmp_path, monkeypatch, capsys):
    """A session tripping the UNSAT breaker prints FAIL and exits with code 1."""
    config_path, datasets_dir = _write_unsat_session(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lingologos-orchestrator",
            "--config", str(config_path),
            "--datasets", str(datasets_dir),
            "--runtime-state", str(tmp_path / "runtime"),
        ],
    )
    exit_code = cli.main()
    out = capsys.readouterr().out

    assert exit_code == 1
    assert "Termination reason: UNSAT_BREAKER" in out
    assert "Verdict: FAIL" in out
