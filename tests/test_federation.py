"""Unit and integration tests for LingoLOGOS federated infrastructure and scalability.

Tests:
  1. Federated schema parsing and roundtrip with topologies/federated_mesh.json.
  2. resolve_node_transport with local, git, and http.
  3. NodeResolver specs resolution.
  4. EventBus topic publish/subscribe, wildcards, and history.
  5. DynamicNodeSpawner generative sub-agent metadata generation.
  6. SMTSolverPool concurrent SMT verification.
  7. ModelConsolidator graph contraction to triad and unified models.
  8. Federated orchestrator execution and CLI --consolidate.
  9. Bearer token wiring of HTTP nodes and git clone performed by the orchestrator.
  10. Transport safety of the git source: the scheme allowlist, the refused git option
      shapes, and the opt-in switch that remote cloning needs.

Adheres to English-only, ASCII-only rules and avoids apostrophes.
"""

import sys
import json
import pathlib
import subprocess
import uuid
from typing import Any, Dict, Optional

import pytest
from unittest.mock import patch, MagicMock

from lingologos_orchestrator import cli
from lingologos_orchestrator import node_runner as node_runner_module
from lingologos_orchestrator.verifier import Z3Verifier
from lingologos_orchestrator.schema import (
    FederatedTopologyConfig,
    FederatedNodeConfig,
    Envelope,
    VolatileState,
    Payload,
    SMTConstraints,
    SchemaValidationError,
    StaticValidationError,
    GitTransportError,
)
from lingologos_orchestrator.resolver import resolve_node_transport, NodeResolver
from lingologos_orchestrator.node_runner import HttpNodeRunner
from lingologos_orchestrator.event_bus import EventBus
from lingologos_orchestrator.solver_pool import SMTSolverPool, SolverTask
from lingologos_orchestrator.consolidation import ModelConsolidator
from lingologos_orchestrator.orchestrator import MultiInstanceOrchestrator

REFERENCE_SPEC_DIR = pathlib.Path("datasets/agente_alfa")


def _write_spec_files(target_dir: pathlib.Path, node_id: str) -> None:
    """Copies the reference node specification and relabels the seed sender for node_id."""
    target_dir.mkdir(parents=True, exist_ok=True)
    for name in ("grammar.gf", "ontology.smt2"):
        (target_dir / name).write_text(
            (REFERENCE_SPEC_DIR / name).read_text(encoding="utf-8"), encoding="utf-8"
        )
    seed = json.loads((REFERENCE_SPEC_DIR / "seed_payload.json").read_text(encoding="utf-8"))
    seed["sender"] = node_id
    (target_dir / "seed_payload.json").write_text(json.dumps(seed), encoding="utf-8")


def _envelope(sender: str, recipient: str, turn: int, text: str) -> Envelope:
    """Builds a minimal envelope for transport tests."""
    return Envelope(
        sender=sender,
        recipient=recipient,
        turn=turn,
        volatileState=VolatileState(internalTimeTick=turn),
        payload=Payload(
            naturalLanguage=text,
            abstractSyntaxTree="QueryAST",
            smtConstraints=SMTConstraints(),
        ),
    )


def test_federated_mesh_schema():
    """Validates that topologies/federated_mesh.json matches FederatedTopologyConfig."""
    mesh_path = pathlib.Path("topologies/federated_mesh.json")
    assert mesh_path.is_file()

    with open(mesh_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    fed = FederatedTopologyConfig.from_dict(data)
    assert fed.federation_name == "lingologos_universal_federation"
    assert fed.version == "2.0.0"
    assert len(fed.nodes) == 3
    assert len(fed.routing_rules) == 4

    # The sample topology is runnable: every node id matches a dataset folder of the repository,
    # so the documented CLI commands execute it end to end without inventing data.
    node_ids = sorted(n.node_id for n in fed.nodes)
    assert node_ids == ["agente_alfa", "agente_beta", "arbitro_logico"]
    assert {n.role for n in fed.nodes} == {"proponent", "opponent", "validator"}
    assert [n.transport for n in fed.nodes] == ["local", "git", "local"]
    # The shipped federation declares an https git source, so remote cloning stays off in it:
    # the operator enables it with the --allow-remote switch or the allow_remote_clones key.
    assert fed.allow_remote_clones is False
    for node in fed.nodes:
        if node.transport != "git":
            specs_dir = pathlib.Path(node.local_cache_path)
            for spec in (node.specs.grammar, node.specs.ontology, node.specs.seed):
                assert (specs_dir / spec).is_file()

    # Test conversion to legacy TopologyConfig
    legacy_topo = fed.to_legacy_topology(max_turns=10)
    assert legacy_topo.sessionId == "lingologos_universal_federation"
    assert len(legacy_topo.instances) == 3
    assert legacy_topo.is_route_allowed("agente_alfa", "agente_beta")
    assert legacy_topo.is_route_allowed("arbitro_logico", "agente_alfa")


def test_resolve_node_transport_local(tmp_path):
    """Local transport resolves to local Path."""
    conf = {"transport": "local", "node_id": "test_local"}
    res = resolve_node_transport(conf)
    assert isinstance(res, pathlib.Path)


def test_resolve_node_transport_http():
    """HTTP transport resolves to endpoint URL string."""
    url = "http://127.0.0.1:8080/v1/evaluate"
    conf = {"transport": "http", "node_id": "test_http", "endpoint_url": url}
    res = resolve_node_transport(conf)
    assert res == url


@patch("subprocess.run")
def test_resolve_node_transport_git(mock_subproc, tmp_path):
    """Git transport clones repository if absent or pulls if present, with the opt-in switch on.

    The opt-in is required because an https source names a network host: without the switch the
    resolver refuses it, which the transport safety section of this file locks separately.
    """
    cache_dir = tmp_path / "cache" / "test_repo"
    conf = {
        "transport": "git",
        "node_id": "test_git",
        "remote_source": "https://127.0.0.1:9418/repo.git",
        "branch": "main",
        "local_cache_path": str(cache_dir),
    }

    def assert_git_invocation(argv):
        """Checks the git argv and the strict mode of the last invocation."""
        # The transport safety options (encoding, timeout) may evolve without rewriting this test
        call = mock_subproc.call_args
        assert call[0][0] == argv
        assert call[1]["check"] is True

    # Case 1: absent cache path -> clone
    res = resolve_node_transport(conf, allow_remote_clones=True)
    assert res == cache_dir
    assert_git_invocation(
        ["git", "clone", "--branch", "main", "--depth", "1", "https://127.0.0.1:9418/repo.git", str(cache_dir)]
    )

    # Case 2: present cache path -> pull
    cache_dir.mkdir(parents=True)
    res2 = resolve_node_transport(conf, allow_remote_clones=True)
    assert res2 == cache_dir
    assert_git_invocation(["git", "-C", str(cache_dir), "pull", "origin", "main"])


def test_node_resolver(tmp_path):
    """NodeResolver correctly structures specification paths."""
    resolver = NodeResolver(workspace_dir=tmp_path)
    conf = {
        "node_id": "core_node",
        "transport": "local",
        "specs": {
            "grammar": "grammars/g.gf",
            "ontology": "ontologies/o.smt2",
            "seed": "seeds/s.json",
        },
    }
    resolved = resolver.resolve(conf)
    assert resolved["transport"] == "local"
    assert resolved["root_path"] == tmp_path.resolve()
    # Compare Path objects: forward slashes in the assertion break on Windows separators.
    assert resolved["grammar_path"] == (tmp_path / "grammars" / "g.gf").resolve()
    assert resolved["ontology_path"] == (tmp_path / "ontologies" / "o.smt2").resolve()
    # node_dir is the folder holding the three specification files, handed to the node process.
    assert resolved["node_dir"] == (tmp_path / "ontologies").resolve()


def test_event_bus():
    """EventBus delivers messages to exact and wildcard topic subscribers."""
    bus = EventBus()
    received_a = []
    received_wildcard = []

    bus.subscribe("channel/a/b", lambda env: received_a.append(env))
    bus.subscribe("*", lambda env: received_wildcard.append(env))

    env1 = Envelope(
        sender="a",
        recipient="b",
        turn=1,
        volatileState=VolatileState(internalTimeTick=1),
        payload=Payload(
            naturalLanguage="Hello B",
            abstractSyntaxTree="AST (A B)",
            smtConstraints=SMTConstraints(),
        ),
    )
    bus.publish("channel/a/b", env1)

    assert len(received_a) == 1
    assert len(received_wildcard) == 1
    assert bus.get_history() == [env1]

    # Non-matching topic
    bus.publish("channel/other", env1)
    assert len(received_a) == 1
    assert len(received_wildcard) == 2


class DynamicNodeSpawner:
    """Generative factory for spawning sub-agents dynamically on demand.

    This factory moved here from the production event_bus module: the orchestrator never wired
    it into the session lifecycle, and the federation test suite is the only place that exercised
    it. Keeping the scaffolding next to its tests documents that dynamic spawning is a planned
    direction, not a shipped feature.
    """

    def __init__(self, base_role: str = "worker", parent_id: Optional[str] = None):
        self.base_role = base_role
        self.parent_id = parent_id
        self._spawned_count = 0

    def spawn_sub_node(self, task_descriptor: str) -> Dict[str, Any]:
        """Instantiates metadata for a new sub-agent node to handle task complexity."""
        self._spawned_count += 1
        node_id = f"sub_node_{self.parent_id or 'gen'}_{self._spawned_count}_{uuid.uuid4().hex[:6]}"
        return {
            "node_id": node_id,
            "role": f"{self.base_role}_subagent",
            "transport": "local",
            "parent_id": self.parent_id,
            "task": task_descriptor,
            "specs": {
                "grammar": "grammar.gf",
                "ontology": "ontology.smt2",
                "seed": "seed_payload.json",
            },
        }


def test_dynamic_node_spawner():
    """DynamicNodeSpawner generates valid sub-agent specifications."""
    spawner = DynamicNodeSpawner(base_role="analyzer", parent_id="root_agent")
    sub1 = spawner.spawn_sub_node("Evaluate complex sub-formula")
    sub2 = spawner.spawn_sub_node("Evaluate second sub-formula")

    assert sub1["role"] == "analyzer_subagent"
    assert sub1["parent_id"] == "root_agent"
    assert "sub_node_root_agent_1" in sub1["node_id"]
    assert "sub_node_root_agent_2" in sub2["node_id"]


def test_event_bus_isolates_failing_subscribers():
    """A handler that raises neither stops the other handlers nor the publisher."""
    bus = EventBus()
    received_good = []
    received_wildcard = []

    def broken_handler(env):
        raise RuntimeError("handler failure on purpose")

    bus.subscribe("channel/a/b", broken_handler)
    bus.subscribe("channel/a/b", lambda env: received_good.append(env))
    bus.subscribe("*", lambda env: received_wildcard.append(env))

    env = _envelope("a", "b", 1, "Isolation check")
    # The faulty handler is reported on stderr, but delivery continues: the exact topic handler
    # and the wildcard handler both run, and the envelope reaches the history.
    bus.publish("channel/a/b", env)

    assert received_good == [env]
    assert received_wildcard == [env]
    assert bus.get_history() == [env]


def test_smt_solver_pool():
    """SMTSolverPool evaluates multiple tasks concurrently."""
    pool = SMTSolverPool(max_workers=2)

    sat_task = SolverTask(
        task_id="t_sat",
        constraints=SMTConstraints(declarations=["(declare-const x Int)"], assertions=["(assert (> x 0))"]),
    )
    unsat_task = SolverTask(
        task_id="t_unsat",
        constraints=SMTConstraints(declarations=["(declare-const x Int)"], assertions=["(assert (> x 0))", "(assert (< x 0))"]),
    )

    results = pool.verify_batch([sat_task, unsat_task])
    pool.shutdown()

    assert "t_sat" in results
    assert "t_unsat" in results
    assert results["t_sat"].is_sat is True
    assert results["t_unsat"].is_unsat is True


def test_model_consolidator():
    """ModelConsolidator contracts N-node topology into triad and unified models."""
    consolidator = ModelConsolidator()
    nodes = [
        {"id": "agent_alpha", "role": "proponent"},
        {"id": "agent_alpha_helper", "role": "proponent"},
        {"id": "agent_beta", "role": "opponent"},
        {"id": "judge_1", "role": "validator"},
        {"id": "judge_2", "role": "validator"},
    ]
    edges = [
        ("agent_alpha", "agent_beta"),
        ("agent_alpha_helper", "agent_beta"),
        ("agent_beta", "judge_1"),
        ("judge_1", "agent_alpha"),
    ]

    # Consolidate to Triad
    triad = consolidator.consolidate_to_triad(nodes, edges)
    assert triad.mode == "triad"
    assert len(triad.macro_nodes) == 3
    assert triad.node_mapping["agent_alpha"] == "macro_proponent"
    assert triad.node_mapping["agent_alpha_helper"] == "macro_proponent"
    assert triad.node_mapping["agent_beta"] == "macro_opponent"
    assert triad.node_mapping["judge_1"] == "macro_validator"
    assert triad.node_mapping["judge_2"] == "macro_validator"

    # Consolidate to Unified
    unified = consolidator.consolidate_to_unified(nodes)
    assert unified.mode == "unified"
    assert len(unified.macro_nodes) == 1
    assert unified.node_mapping["agent_alpha"] == "unified_macro_engine"


def test_federated_orchestrator_initialization(tmp_path):
    """MultiInstanceOrchestrator initializes correctly from federated mesh configuration."""
    fed_path = tmp_path / "fed.json"
    fed_data = {
        "federation_name": "test_fed",
        "version": "2.0.0",
        "description": "Test federation",
        "nodes": [
            {
                "node_id": "node_http",
                "role": "Remote Validator",
                "transport": "http",
                "endpoint_url": "http://127.0.0.1:8080/eval",
                "outbound_channels": [],
            }
        ],
        "routing_rules": [],
    }
    with open(fed_path, "w", encoding="utf-8") as f:
        json.dump(fed_data, f)

    orch = MultiInstanceOrchestrator.from_config_file(
        config_path=fed_path,
        datasets_dir=tmp_path / "datasets",
        workspace_dir=tmp_path,
    )
    assert orch.federated_config is not None
    assert orch.validate_static() is True


@patch("httpx.Client.post")
def test_http_node_runner_local(mock_post):
    """HttpNodeRunner interacts strictly with local endpoint."""
    fake_response = MagicMock()
    fake_response.json.return_value = {
        "sender": "node_http",
        "recipient": "node_core",
        "turn": 1,
        "volatileState": {"internalTimeTick": 1},
        "payload": {
            "naturalLanguage": "Local HTTP response",
            "abstractSyntaxTree": "ResponseAST",
            "smtConstraints": {"declarations": [], "assertions": ["(assert true)"], "z3Status": "sat"},
        },
    }
    mock_post.return_value = fake_response

    runner = HttpNodeRunner(
        node_id="node_http",
        endpoint_url="http://127.0.0.1:8080/evaluate",
        role="validator",
    )
    in_env = Envelope(
        sender="node_core",
        recipient="node_http",
        turn=1,
        volatileState=VolatileState(internalTimeTick=1),
        payload=Payload(
            naturalLanguage="Local query",
            abstractSyntaxTree="QueryAST",
            smtConstraints=SMTConstraints(),
        ),
    )
    out_env = runner.execute_turn(in_env)
    assert out_env.sender == "node_http"
    assert out_env.payload.naturalLanguage == "Local HTTP response"
    mock_post.assert_called_once()
    assert mock_post.call_args[0][0] == "http://127.0.0.1:8080/evaluate"


# ---------------------------------------------------------------------------
# 9. Transport wiring executed by the orchestrator itself
# ---------------------------------------------------------------------------

def test_local_transport_resolves_cache_path_on_workspace(tmp_path):
    """A local node reads its specifications from local_cache_path anchored on the workspace."""
    res = resolve_node_transport(
        {"transport": "local", "node_id": "n", "local_cache_path": "datasets/n"},
        workspace_dir=tmp_path,
    )
    assert res == (tmp_path / "datasets" / "n").resolve()
    resolver = NodeResolver(workspace_dir=tmp_path)
    resolved = resolver.resolve({"node_id": "n", "transport": "local", "local_cache_path": "datasets/n"})
    assert resolved["node_dir"] == (tmp_path / "datasets" / "n").resolve()


@patch("subprocess.run")
def test_git_cache_path_is_anchored_on_workspace(mock_subproc, tmp_path):
    """The git cache of a node is a workspace path, not a path relative to the current folder."""
    res = resolve_node_transport(
        {
            "transport": "git",
            "node_id": "x",
            "remote_source": "https://127.0.0.1:9418/r.git",
            "local_cache_path": "cache/nodes/x",
        },
        workspace_dir=tmp_path,
        allow_remote_clones=True,
    )
    assert res == (tmp_path / "cache" / "nodes" / "x").resolve()
    clone_cmd = mock_subproc.call_args[0][0]
    assert clone_cmd[-1] == str(tmp_path / "cache" / "nodes" / "x")


# ---------------------------------------------------------------------------
# 10. Transport safety of the git source
#
# The git transport hands its argument to a subprocess, and git reads three shapes of
# argument as instructions rather than as the location of a repository: a "name::" transport
# prefix such as ext::, a value starting with '-', and a value starting with '!'. The
# resolver refuses all of them before any git process exists, and it clones a source naming a
# network host only when the operator opted in, so a topology file cannot pull code by itself.
# ---------------------------------------------------------------------------

MESH_GIT_SOURCE = "https://github.com/tailot/LingoLOGOS.git"


def _git_node_config(remote_source: str) -> dict:
    """Builds a minimal git node configuration for transport safety checks."""
    return {
        "transport": "git",
        "node_id": "n_guard",
        "remote_source": remote_source,
        "branch": "main",
        "local_cache_path": "cache/n_guard",
    }


@pytest.mark.parametrize(
    "remote_source",
    [
        "ext::sh -c touch pwned",
        "ext::/usr/lib/git-core/git-remote-ext%20--evil",
        "helper::https://127.0.0.1/r.git",
        "::ext::sh -c touch pwned",
    ],
)
@patch("subprocess.run")
def test_resolve_node_transport_rejects_transport_prefix(mock_subproc, remote_source, tmp_path):
    """An ext style or helper style transport prefix is refused and git is never invoked."""
    with pytest.raises(GitTransportError, match="transport prefix"):
        resolve_node_transport(_git_node_config(remote_source), workspace_dir=tmp_path)
    mock_subproc.assert_not_called()
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize("remote_source", ["--upload-pack=touch pwned", "-bmain"])
@patch("subprocess.run")
def test_resolve_node_transport_rejects_dash_prefixed_source(mock_subproc, remote_source, tmp_path):
    """A git source starting with a dash is refused because git would read it as an option."""
    with pytest.raises(GitTransportError, match="command line option"):
        resolve_node_transport(_git_node_config(remote_source), workspace_dir=tmp_path)
    mock_subproc.assert_not_called()
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize("remote_source", ["http://127.0.0.1:9418/r.git", "ftp://127.0.0.1/r.git"])
@patch("subprocess.run")
def test_resolve_node_transport_rejects_scheme_outside_allowlist(mock_subproc, remote_source, tmp_path):
    """Only the documented schemes are accepted, and the rejected one is named in the error."""
    with pytest.raises(GitTransportError, match="allowlist") as exc:
        resolve_node_transport(_git_node_config(remote_source), workspace_dir=tmp_path)
    assert "not in the git source allowlist" in str(exc.value)
    mock_subproc.assert_not_called()


@patch("subprocess.run")
def test_resolve_node_transport_rejects_scp_style_host_path(mock_subproc, tmp_path):
    """The ambiguous scp spelling of a host remote is refused in favour of an explicit ssh URL."""
    with pytest.raises(GitTransportError, match="ssh://"):
        resolve_node_transport(_git_node_config("git@127.0.0.1:specs.git"), workspace_dir=tmp_path)
    mock_subproc.assert_not_called()


@patch("subprocess.run")
def test_resolve_node_transport_refuses_network_source_without_opt_in(mock_subproc, tmp_path):
    """A git source naming a host is not cloned by default, and the error names the switch."""
    source = "https://git.example.invalid/specs.git"
    with pytest.raises(GitTransportError) as exc:
        resolve_node_transport(_git_node_config(source), workspace_dir=tmp_path)

    message = str(exc.value)
    assert source in message
    assert "--allow-remote" in message
    assert "allow_remote_clones" in message
    mock_subproc.assert_not_called()
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize(
    "remote_source",
    ["https://127.0.0.1:9418/r.git", "ssh://127.0.0.1/srv/git/r.git", "git://127.0.0.1/r.git"],
)
@patch("subprocess.run")
def test_allowlisted_remote_schemes_clone_only_with_opt_in(mock_subproc, remote_source, tmp_path):
    """The allowlisted host schemes reach git once the caller enables remote cloning."""
    conf = _git_node_config(remote_source)
    with pytest.raises(GitTransportError, match="--allow-remote"):
        resolve_node_transport(conf, workspace_dir=tmp_path)

    res = resolve_node_transport(conf, workspace_dir=tmp_path, allow_remote_clones=True)
    assert res == (tmp_path / "cache" / "n_guard").resolve()
    clone_cmd = mock_subproc.call_args[0][0]
    assert clone_cmd[:6] == ["git", "clone", "--branch", "main", "--depth", "1"]
    assert clone_cmd[6] == remote_source


def _make_local_git_repo(repo_dir: pathlib.Path) -> None:
    """Creates a committed local repository, so the git transport can be exercised offline."""
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "grammar.gf").write_text("abstract G = {}\n", encoding="utf-8")
    for cmd in (
        ["git", "init", "-q", "-b", "main", str(repo_dir)],
        ["git", "-C", str(repo_dir), "add", "-A"],
        [
            "git", "-C", str(repo_dir),
            "-c", "user.name=LingoLOGOS Tests", "-c", "user.email=tests@lingologos.invalid",
            "commit", "-q", "-m", "Add local git source",
        ],
    ):
        subprocess.run(cmd, check=True, capture_output=True, text=True)


@pytest.mark.parametrize("source_style", ["path", "file_url"])
def test_local_git_source_resolves_without_opt_in(source_style, tmp_path):
    """A git source that is a folder of this filesystem keeps working with no switch."""
    repo_dir = tmp_path / "local_repo"
    _make_local_git_repo(repo_dir)
    if source_style == "path":
        remote_source = str(repo_dir).replace("\\", "/")
    else:
        remote_source = repo_dir.as_uri()

    res = resolve_node_transport(
        {
            "transport": "git",
            "node_id": "n_local_git",
            "remote_source": remote_source,
            "branch": "main",
            "local_cache_path": "cache/n_local_git",
        },
        workspace_dir=tmp_path,
    )
    assert res == (tmp_path / "cache" / "n_local_git").resolve()
    assert (res / "grammar.gf").is_file()


def test_federated_schema_rejects_unsafe_git_source_at_parse_time():
    """Parsing a federation file refuses a git source that would instruct git."""
    for remote_source in ("ext::sh -c touch pwned", "--upload-pack=evil", "http://127.0.0.1:9418/r.git"):
        with pytest.raises(GitTransportError, match="Rejected git source"):
            FederatedNodeConfig.from_dict(
                {
                    "node_id": "n_guard",
                    "role": "validator",
                    "transport": "git",
                    "remote_source": remote_source,
                    "local_cache_path": "cache/n_guard",
                }
            )


def test_federated_schema_requires_boolean_opt_in_key():
    """The opt-in key is a boolean, so a value such as a string never silently enables cloning."""
    with pytest.raises(SchemaValidationError, match="allow_remote_clones must be a boolean"):
        FederatedTopologyConfig.from_dict(
            {
                "federation_name": "guard_federation",
                "version": "2.0.0",
                "description": "Opt-in key with the wrong type",
                "allow_remote_clones": "yes",
                "nodes": [
                    {
                        "node_id": "n_local",
                        "role": "proponent",
                        "transport": "local",
                        "local_cache_path": "datasets/n_local",
                    }
                ],
                "routing_rules": [],
            }
        )


@patch("subprocess.run")
def test_default_federated_mesh_does_not_clone_its_declared_remote(mock_subproc, tmp_path):
    """The shipped mesh keeps an https source uncloned until the operator opts in."""
    mesh_path = pathlib.Path("topologies/federated_mesh.json")
    data = json.loads(mesh_path.read_text(encoding="utf-8"))
    # The shipped file carries no opt-in key, so cloning stays off for a plain run.
    assert "allow_remote_clones" not in data
    assert FederatedTopologyConfig.from_dict(data).allow_remote_clones is False

    orch = MultiInstanceOrchestrator.from_config_file(
        config_path=mesh_path,
        datasets_dir=pathlib.Path("datasets"),
        runtime_state_dir=tmp_path / "runtime",
        workspace_dir=pathlib.Path("."),
    )
    with pytest.raises(GitTransportError, match="https://github.com/tailot/LingoLOGOS.git") as exc:
        orch.validate_static()

    # The refusal happens before the transport, so neither a clone nor a pull of the cache runs.
    assert "--allow-remote" in str(exc.value)
    mock_subproc.assert_not_called()


@patch("subprocess.run")
def test_topology_opt_in_key_enables_declared_remote_clone(mock_subproc, tmp_path):
    """Setting allow_remote_clones in the federation file enables the clone of the mesh source."""
    data = json.loads(pathlib.Path("topologies/federated_mesh.json").read_text(encoding="utf-8"))
    data["allow_remote_clones"] = True
    fed_path = tmp_path / "fed_mesh_opt_in.json"
    fed_path.write_text(json.dumps(data), encoding="utf-8")

    orch = MultiInstanceOrchestrator.from_config_file(
        config_path=fed_path,
        datasets_dir=tmp_path / "datasets",
        runtime_state_dir=tmp_path / "runtime",
        workspace_dir=tmp_path,
    )
    assert orch.allow_remote_clones is True

    beta = next(node for node in orch.federated_config.nodes if node.node_id == "agente_beta")
    resolved = orch.resolver.resolve(beta.to_dict())
    assert resolved["root_path"] == (tmp_path / "cache" / "nodes" / "agente_beta").resolve()
    clone_cmd = mock_subproc.call_args[0][0]
    assert clone_cmd[:2] == ["git", "clone"]
    assert MESH_GIT_SOURCE in clone_cmd


def test_federated_node_auth_token_env_roundtrip():
    """A node declares the environment variable carrying its bearer token, never the token."""
    node = FederatedNodeConfig.from_dict(
        {
            "node_id": "api_node",
            "role": "validator",
            "transport": "http",
            "endpoint_url": "http://127.0.0.1:8099/api",
            "auth_method": "bearer_token",
            "auth_token_env": "LINGOLOGOS_HTTP_TOKEN",
        }
    )
    assert node.auth_token_env == "LINGOLOGOS_HTTP_TOKEN"
    assert node.to_dict()["auth_token_env"] == "LINGOLOGOS_HTTP_TOKEN"


def test_federated_node_auth_token_env_rejects_invalid():
    """Empty token variables and token variables without bearer auth are rejected."""
    with pytest.raises(SchemaValidationError, match="auth_token_env"):
        FederatedNodeConfig.from_dict(
            {
                "node_id": "api_node",
                "role": "validator",
                "transport": "http",
                "endpoint_url": "http://127.0.0.1:8099/api",
                "auth_method": "bearer_token",
                "auth_token_env": "   ",
            }
        )
    with pytest.raises(SchemaValidationError, match="requires auth_method"):
        FederatedNodeConfig.from_dict(
            {
                "node_id": "api_node",
                "role": "validator",
                "transport": "http",
                "endpoint_url": "http://127.0.0.1:8099/api",
                "auth_token_env": "LINGOLOGOS_HTTP_TOKEN",
            }
        )


@patch("httpx.Client.post")
def test_http_node_runner_sends_bearer_token(mock_post):
    """The bearer token reaches the remote endpoint in the Authorization header."""
    fake_response = MagicMock()
    fake_response.json.return_value = {
        "sender": "node_http",
        "recipient": "node_core",
        "turn": 1,
        "volatileState": {"internalTimeTick": 1},
        "payload": {
            "naturalLanguage": "Authenticated response",
            "abstractSyntaxTree": "ResponseAST",
            "smtConstraints": {"declarations": [], "assertions": ["(assert true)"], "z3Status": "sat"},
        },
    }
    mock_post.return_value = fake_response

    runner = HttpNodeRunner(
        node_id="node_http",
        endpoint_url="http://127.0.0.1:8099/evaluate",
        role="validator",
        auth_method="bearer_token",
        auth_token="secret-token-42",
    )
    out_env = runner.execute_turn(_envelope("node_core", "node_http", 1, "Signed query"))

    assert out_env.payload.naturalLanguage == "Authenticated response"
    headers = mock_post.call_args.kwargs["headers"]
    assert headers["Authorization"] == "Bearer secret-token-42"


@patch("httpx.Client.post")
def test_http_node_runner_without_token_sends_no_authorization(mock_post):
    """A node without bearer authentication never emits an Authorization header."""
    fake_response = MagicMock()
    fake_response.json.return_value = {
        "sender": "node_http",
        "recipient": "node_core",
        "turn": 1,
        "volatileState": {"internalTimeTick": 1},
        "payload": {
            "naturalLanguage": "Anonymous response",
            "abstractSyntaxTree": "ResponseAST",
            "smtConstraints": {"declarations": [], "assertions": ["(assert true)"], "z3Status": "sat"},
        },
    }
    mock_post.return_value = fake_response

    runner = HttpNodeRunner(
        node_id="node_http",
        endpoint_url="http://127.0.0.1:8099/evaluate",
        role="validator",
    )
    runner.execute_turn(_envelope("node_core", "node_http", 1, "Unsigned query"))

    headers = mock_post.call_args.kwargs["headers"]
    assert "Authorization" not in headers


def test_orchestrator_reads_http_token_from_environment(tmp_path, monkeypatch):
    """Phase 02 injects into the HTTP runner the token named by auth_token_env."""
    fed_path = tmp_path / "fed_http.json"
    fed_path.write_text(
        json.dumps(
            {
                "federation_name": "http_federation",
                "version": "2.0.0",
                "description": "Bearer token wiring federation",
                "nodes": [
                    {
                        "node_id": "node_http",
                        "role": "validator",
                        "transport": "http",
                        "endpoint_url": "http://127.0.0.1:8099/evaluate",
                        "auth_method": "bearer_token",
                        "auth_token_env": "LINGOLOGOS_TEST_HTTP_TOKEN",
                    }
                ],
                "routing_rules": [],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("LINGOLOGOS_TEST_HTTP_TOKEN", "secret-token-42")

    orch = MultiInstanceOrchestrator.from_config_file(
        config_path=fed_path,
        datasets_dir=tmp_path / "datasets",
        runtime_state_dir=tmp_path / "runtime",
        workspace_dir=tmp_path,
    )
    orch.validate_static()
    orch.initialize_processes()

    runner = orch.runners["node_http"]
    assert isinstance(runner, HttpNodeRunner)
    assert runner.auth_method == "bearer_token"
    assert runner.auth_token == "secret-token-42"


def test_orchestrator_executes_git_node_after_cloning_source(tmp_path):
    """Phase 01 synchronizes the git source of a node and Phase 03 executes the cloned specs."""
    repo_dir = tmp_path / "spec_repo"
    _write_spec_files(repo_dir / "specs" / "n_git", "n_git")
    for cmd in (
        ["git", "init", "-q", "-b", "main", str(repo_dir)],
        ["git", "-C", str(repo_dir), "add", "-A"],
        [
            "git", "-C", str(repo_dir),
            "-c", "user.name=LingoLOGOS Tests", "-c", "user.email=tests@lingologos.invalid",
            "commit", "-q", "-m", "Add remote node specification",
        ],
    ):
        subprocess.run(cmd, check=True, capture_output=True, text=True)

    _write_spec_files(tmp_path / "local_specs", "n_local")

    fed_path = tmp_path / "fed_git.json"
    fed_path.write_text(
        json.dumps(
            {
                "federation_name": "git_federation",
                "version": "2.0.0",
                "description": "Git transport end to end",
                "nodes": [
                    {
                        "node_id": "n_local",
                        "role": "proponent",
                        "transport": "local",
                        "local_cache_path": "local_specs",
                        "outbound_channels": ["n_git"],
                    },
                    {
                        "node_id": "n_git",
                        "role": "validator",
                        "transport": "git",
                        "remote_source": str(repo_dir).replace("\\", "/"),
                        "branch": "main",
                        "local_cache_path": "cache_repo/n_git",
                        "specs": {
                            "grammar": "specs/n_git/grammar.gf",
                            "ontology": "specs/n_git/ontology.smt2",
                            "seed": "specs/n_git/seed_payload.json",
                        },
                        "outbound_channels": ["n_local"],
                    },
                ],
                "routing_rules": [
                    {"source": "n_local", "target": "n_git", "condition": "REQUEST_VALIDATION"},
                    {"source": "n_git", "target": "n_local", "condition": "VERDICT_RETURNED"},
                ],
            }
        ),
        encoding="utf-8",
    )

    orch = MultiInstanceOrchestrator.from_config_file(
        config_path=fed_path,
        datasets_dir=tmp_path / "datasets",
        runtime_state_dir=tmp_path / "runtime",
        workspace_dir=tmp_path,
    )
    assert orch.validate_static() is True

    cloned_spec = (tmp_path / "cache_repo" / "n_git" / "specs" / "n_git").resolve()
    assert (cloned_spec / "ontology.smt2").is_file()
    assert orch.node_dataset_dirs["n_git"] == cloned_spec

    result = orch.run_session()
    assert result.success is True
    assert result.total_turns >= 2
    assert result.termination_reason == "SAT_CONVERGENCE"
    assert orch.runners["n_git"].node_dir == cloned_spec
    assert orch.solver_pool.is_shutdown() is True


def test_orchestrator_rejects_invalid_ontology_through_solver_pool(tmp_path):
    """The pooled Z3 workers report the ontology syntax error during Phase 01."""
    node_dir = tmp_path / "broken_specs"
    _write_spec_files(node_dir, "n_broken")
    (node_dir / "ontology.smt2").write_text("(assert (= 1 2", encoding="utf-8")

    fed_path = tmp_path / "fed_broken.json"
    fed_path.write_text(
        json.dumps(
            {
                "federation_name": "broken_federation",
                "version": "2.0.0",
                "description": "Ontology with broken syntax",
                "nodes": [
                    {
                        "node_id": "n_broken",
                        "role": "proponent",
                        "transport": "local",
                        "local_cache_path": "broken_specs",
                    }
                ],
                "routing_rules": [],
            }
        ),
        encoding="utf-8",
    )
    orch = MultiInstanceOrchestrator.from_config_file(
        config_path=fed_path,
        datasets_dir=tmp_path / "datasets",
        runtime_state_dir=tmp_path / "runtime",
        workspace_dir=tmp_path,
    )
    with pytest.raises(StaticValidationError, match="Syntax error in ontology.smt2"):
        orch.validate_static()


def test_session_streams_to_event_bus_and_releases_solver_pool(tmp_path):
    """A session publishes one envelope per turn and releases the pooled Z3 workers."""
    orch = MultiInstanceOrchestrator.from_config_file(
        config_path=pathlib.Path("config/topology.json"),
        datasets_dir=pathlib.Path("datasets"),
        runtime_state_dir=tmp_path / "runtime",
        workspace_dir=pathlib.Path("."),
    )

    received: list = []
    orch.event_bus.subscribe("*", received.append)

    batch_sizes: list = []
    original_batch = orch.solver_pool.verify_batch

    def counting_batch(tasks):
        batch_sizes.append(len(tasks))
        return original_batch(tasks)

    orch.solver_pool.verify_batch = counting_batch

    result = orch.run_session()

    assert batch_sizes == [len(orch.config.instances)]
    assert result.total_turns > 0
    assert len(orch.event_bus.get_history()) == result.total_turns
    assert len(received) == result.total_turns
    assert orch.solver_pool.is_shutdown() is True


def test_session_starts_one_resident_process_per_node(tmp_path, monkeypatch):
    """A multi turn session reuses one resident node process instead of starting one per turn."""
    spawn_log: list = []
    original_start = node_runner_module.NodeProcessRunner._start_process

    def counting_start(runner_self):
        spawn_log.append(runner_self.node_id)
        return original_start(runner_self)

    monkeypatch.setattr(node_runner_module.NodeProcessRunner, "_start_process", counting_start)

    orch = MultiInstanceOrchestrator.from_config_file(
        config_path=pathlib.Path("config/topology.json"),
        datasets_dir=pathlib.Path("datasets"),
        runtime_state_dir=tmp_path / "runtime",
        workspace_dir=pathlib.Path("."),
    )
    result = orch.run_session()

    process_nodes = sorted(orch.runners)
    assert result.total_turns > len(process_nodes)
    # Exactly one resident process per declared node served all the turns that node took part in.
    assert sorted(spawn_log) == process_nodes


def test_session_shutdown_leaves_no_resident_node_process(tmp_path):
    """The end of a session releases every resident node process it started."""
    orch = MultiInstanceOrchestrator.from_config_file(
        config_path=pathlib.Path("config/topology.json"),
        datasets_dir=pathlib.Path("datasets"),
        runtime_state_dir=tmp_path / "runtime",
        workspace_dir=pathlib.Path("."),
    )
    result = orch.run_session()
    assert result.success is True

    for node_id, runner in orch.runners.items():
        assert runner.is_alive() is False, f"node '{node_id}' is still running"
        assert runner.process_pid() is None, f"node '{node_id}' still holds a process"
    assert not node_runner_module._live_runners


def test_solver_reuse_does_not_change_session_verdicts(tmp_path):
    """The reused Z3 sessions report the verdicts the from scratch path reports for a session."""
    def run_with_reuse(reuse: bool) -> list:
        orch = MultiInstanceOrchestrator.from_config_file(
            config_path=pathlib.Path("config/topology.json"),
            datasets_dir=pathlib.Path("datasets"),
            runtime_state_dir=tmp_path / f"runtime-{reuse}",
            workspace_dir=pathlib.Path("."),
        )
        orch.verifier = Z3Verifier(reuse_sessions=reuse)
        result = orch.run_session()
        return [record.smt_result["status"] for record in result.records]

    reused = run_with_reuse(True)
    from_scratch = run_with_reuse(False)

    assert reused == from_scratch
    assert len(reused) > 1


def test_consolidation_representatives_and_degenerate_triad():
    """Contraction records the representative node of each macro node and drops empty categories."""
    consolidator = ModelConsolidator()
    nodes = [
        {"id": "n1", "role": "proponent"},
        {"id": "n2", "role": "critic"},
        {"id": "n3", "role": "arbiter"},
    ]

    triad = consolidator.consolidate_to_triad(nodes, [])
    assert triad.representatives() == {
        "macro_proponent": "n1",
        "macro_opponent": "n2",
        "macro_validator": "n3",
    }
    topo = triad.to_topology_config(session_id="s-triad", max_turns=4)
    assert [i.executable for i in topo.instances] == ["lllayer"] * 3
    assert len(topo.routingMatrix) == 3

    dyad = consolidator.consolidate_to_triad(
        [{"id": "n1", "role": "proponent"}, {"id": "n2", "role": "validator"}], []
    )
    assert len(dyad.macro_nodes) == 2
    assert dyad.representatives() == {"macro_proponent": "n1", "macro_validator": "n2"}
    assert {(r["from"], tuple(r["to"])) for r in dyad.macro_routing} == {
        ("macro_proponent", ("macro_validator",)),
        ("macro_validator", ("macro_proponent",)),
    }

    unified = consolidator.consolidate_to_unified(nodes)
    assert unified.representatives() == {"unified_macro_engine": "n1"}
    assert unified.macro_routing == []
    unified_topo = unified.to_topology_config(session_id="s-unified", max_turns=4)
    assert len(unified_topo.instances) == 1
    assert unified_topo.routingMatrix == []


def test_consolidated_session_runs_on_representative_datasets(tmp_path):
    """Macro nodes of a consolidated topology run on the dataset of the node they represent."""
    orch = MultiInstanceOrchestrator.from_config_file(
        config_path=pathlib.Path("config/topology.json"),
        datasets_dir=pathlib.Path("datasets"),
        runtime_state_dir=tmp_path / "runtime",
        workspace_dir=pathlib.Path("."),
    )
    model = ModelConsolidator().consolidate_topology(orch.config, mode="triad")
    orch.set_representative_nodes(model.representatives())
    orch.config = model.to_topology_config(session_id="consolidated-session", max_turns=orch.config.maxTurns)

    assert orch.validate_static() is True
    expected = {
        "macro_proponent": "agente_alfa",
        "macro_opponent": "agente_beta",
        "macro_validator": "arbitro_logico",
    }
    for macro_id, physical_id in expected.items():
        assert orch.node_dataset_dirs[macro_id] == (pathlib.Path("datasets") / physical_id).resolve()
    orch.initialize_processes()
    assert orch.runners["macro_opponent"].node_dir == (pathlib.Path("datasets") / "agente_beta").resolve()


def test_cli_consolidate_triad_executes_session(tmp_path, monkeypatch, capsys):
    """The documented --consolidate triad command runs the consolidated session end to end."""
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lingologos-orchestrator",
            "--config", "config/topology.json",
            "--datasets", "datasets/",
            "--runtime-state", str(tmp_path / "runtime"),
            "--consolidate", "triad",
        ],
    )
    exit_code = cli.main()
    output = capsys.readouterr().out

    assert exit_code == 0
    assert "consolidated" in output
    assert "Termination reason: SAT_CONVERGENCE" in output
