"""Gateway bridge tests: discovery by capability, shape guards, honest fallback.

The bridge never names a bundle, so the fast tests build fake bundles in
temporary folders that carry the capability contract and nothing else, and one
slow golden test checks the real bundle of the repository: an in-process answer
and the bundled subprocess answer carry the same verdict for the same sentence.
The golden test skips itself when the real bundle is absent, because datasets/
stays out of git by policy and a fresh checkout carries no genesis topology.
"""

import json
import sys
from pathlib import Path

import pytest

from lingologos_orchestrator.gateway_bridge import GatewayBridge, GatewayBridgeError

REPO_ROOT = Path(__file__).resolve().parent.parent
GENESIS_TOPOLOGY_FILE = REPO_ROOT / "datasets" / "genesis" / "topology.json"


FAKE_BRIDGE = '''"""The fake gateway bridge: the capability contract, and a recording ask."""

from pathlib import Path

ADAPTERS = {
    "fakedomain": {
        "direct": {"cwd": "engine", "argv": ["engine_tool.py"]},
        "stratum": {"cwd": "engine", "argv": ["engine_tool.py"]},
    },
    "flagged": {
        "direct": {"cwd": "engine", "argv": ["engine_tool.py", "--in-process"]},
    },
    "shaped": {
        "direct": {"cwd": "engine_foreign", "argv": ["foreign_tool.py"]},
    },
}

#: Every ask the subprocess path served, so tests can assert the fallback happened.
SUBPROCESS_ASKS = []


def repository_root():
    """The folder that holds the engine folders of the fake adapters."""
    return str(Path(__file__).resolve().parents[1])


def adapter(domain, path):
    """The adapter entry of the fake table."""
    return ADAPTERS[domain][path]


def ask(domain, path, sentence, lang="it", timeout=None):
    """The bundled subprocess ask of the fake: it records, and answers with a verdict."""
    SUBPROCESS_ASKS.append((domain, path, sentence, lang))
    return {
        "domain": domain,
        "path": path,
        "status": "SUBPROCESS",
        "assurance": 1,
        "answer": "sub",
        "answer_text": "subprocess answer",
        "problem": sentence,
        "reasons": [],
        "states": {},
        "detected": False,
        "exit": 0,
        "seconds": 0.0,
        "note": "",
    }


def verdict_of(outcome, domain, path, code, seconds):
    """The direct verdict mapping of the fake: final.status becomes the verdict status."""
    final = outcome["final"]
    return {
        "domain": domain,
        "path": path,
        "status": final["status"],
        "assurance": final.get("assurance", 0),
        "answer": final.get("answer"),
        "answer_text": str(final.get("answer_text") or ""),
        "problem": str(final.get("problem") or ""),
        "reasons": [],
        "states": {},
        "detected": False,
        "exit": code,
        "seconds": seconds,
        "note": "",
    }
'''

FAKE_PIPELINE = '''"""The cheap path of the fake bundle: the boundary ask, then a small dossier."""

from . import agents


def run(question, lang="it", path="direct"):
    verdict = agents.boundary(question, lang, path)
    return {
        "question": question,
        "lang": lang,
        "path": path,
        "final": {
            "state": "ANSWERED",
            "engine_status": verdict["status"],
            "assurance": verdict["assurance"],
        },
        "reply": "fake reply: " + verdict["answer_text"],
        "dossier": {},
        "records": [],
        "turns": [],
        "referee": {"nodes": [], "mismatches": [], "detected": False},
        "detected": False,
    }
'''

FAKE_AGENTS = '''"""The agents of the fake bundle: the boundary asks the engine through the bridge."""

from . import bridge


def run_step(name, payload):
    """A step of the fake chain: it echoes its payload under its own name."""
    return {"node": name, "payload": payload}


def boundary(sentence, lang, path="direct"):
    """The boundary node: one ask to the engine of the domain, through the bridge."""
    return bridge.ask("fakedomain", path, sentence, lang)
'''

FAKE_ENGINE_TOOL = '''"""The fake engine tool: its solve callable is the in-process way of the adapter."""


def solve(problem, in_process=False, lang="it"):
    return {
        "final": {
            "status": "VERIFIED",
            "assurance": 3,
            "answer": "42",
            "answer_text": "fake in_process=%s lang=%s: %s" % (in_process, lang, problem),
            "problem": problem,
        },
        "records": [],
    }
'''

FAKE_FOREIGN_TOOL = '''"""The foreign engine tool: its outcome carries a decision, not a final.status."""


def solve(problem, in_process=False, lang="it"):
    return {"decision": {"status": "UNDECIDED", "problem": problem}}
'''


@pytest.fixture
def clean_imports():
    """Restores sys.modules and sys.path, so a fake bundle never leaks into another test."""
    saved_modules = dict(sys.modules)
    saved_path = list(sys.path)
    yield
    for name in set(sys.modules) - set(saved_modules):
        del sys.modules[name]
    sys.path[:] = saved_path


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _build_fake_bundle(root: Path, package_name: str) -> Path:
    """Builds a fake gateway bundle under root and returns the topology path of it."""
    package = root / package_name
    _write(package / "__init__.py", '"""The fake gateway package: capability contract only."""\n')
    _write(package / "pipeline.py", FAKE_PIPELINE)
    _write(package / "agents.py", FAKE_AGENTS)
    _write(package / "bridge.py", FAKE_BRIDGE)
    _write(root / "engine" / "engine_tool.py", FAKE_ENGINE_TOOL)
    _write(root / "engine_foreign" / "foreign_tool.py", FAKE_FOREIGN_TOOL)
    agents_dir = root / "topo" / "agents"
    agents_dir.mkdir(parents=True, exist_ok=True)
    (agents_dir / "fake_agent").write_text("", encoding="utf-8")
    topology = root / "topo" / "topology.json"
    topology.write_text(json.dumps({"instances": [{"executable": "agents/fake_agent"}]}),
                        encoding="utf-8")
    return topology


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------
def test_discovery_finds_the_fake_gateway_by_capability(tmp_path, clean_imports):
    topology = _build_fake_bundle(tmp_path, "fakegateway_discovery")
    bridge = GatewayBridge(topology)
    bridge.open()
    assert bridge.package_name == "fakegateway_discovery"
    assert any("carries the capability" in line for line in bridge.report)
    module = bridge._bridge
    patched = module.ask
    bridge.close()
    # close undoes the wrapper: the bundle answers the subprocess way again.
    assert module.ask is not patched
    verdict = module.ask("fakedomain", "direct", "after close")
    assert verdict["status"] == "SUBPROCESS"


def test_discovery_raises_when_no_package_carries_the_capability(tmp_path, clean_imports):
    agents_dir = tmp_path / "topo" / "agents"
    agents_dir.mkdir(parents=True)
    (agents_dir / "fake_agent").write_text("", encoding="utf-8")
    topology = tmp_path / "topo" / "topology.json"
    topology.write_text(json.dumps({"instances": [{"executable": "agents/fake_agent"}]}),
                        encoding="utf-8")
    with pytest.raises(GatewayBridgeError) as info:
        GatewayBridge(topology).open()
    assert "no package carrying the gateway capability" in str(info.value)


def test_discovery_starts_from_the_topology_folder_when_the_executable_does_not_resolve(
        tmp_path, clean_imports):
    """A published package keeps the topology of its repository folder, under another name:
    the executable resolves nowhere, and the walk must still find the gateway that lives
    next to the topology instead of anchoring at the working directory."""
    topology = _build_fake_bundle(tmp_path, "fakegateway_unresolved")
    data = json.loads(topology.read_text(encoding="utf-8"))
    data["instances"][0]["executable"] = "elsewhere/agents/fake_agent"
    topology.write_text(json.dumps(data), encoding="utf-8")
    bridge = GatewayBridge(topology)
    bridge.open()
    try:
        assert bridge.package_name == "fakegateway_unresolved"
        assert any("does not resolve" in line for line in bridge.report)
        assert any("carries the capability" in line for line in bridge.report)
    finally:
        bridge.close()


def test_discovery_raises_when_the_topology_declares_no_executable(tmp_path, clean_imports):
    topology = tmp_path / "topology.json"
    topology.write_text(json.dumps({"instances": []}), encoding="utf-8")
    with pytest.raises(GatewayBridgeError) as info:
        GatewayBridge(topology).open()
    assert "declares no executable" in str(info.value)


# ---------------------------------------------------------------------------
# The inline dispatcher
# ---------------------------------------------------------------------------
def test_direct_ask_is_answered_in_process(tmp_path, clean_imports):
    topology = _build_fake_bundle(tmp_path, "fakegateway_inline")
    bridge = GatewayBridge(topology)
    bridge.open()
    try:
        verdict = bridge._ask("fakedomain", "direct", "quanto fa 1 + 1")
        assert verdict["status"] == "VERIFIED"
        # The engine folder holds no package, so the tool candidate served it,
        # and the tool received the sentence with the in-process flag and the language.
        assert verdict["answer_text"] == "fake in_process=True lang=it: quanto fa 1 + 1"
        assert bridge.inlined == {("fakedomain", "direct"): "the tool solve() of engine"}
        assert bridge._bridge.SUBPROCESS_ASKS == []
        assert any("answered in-process" in line for line in bridge.report)
    finally:
        bridge.close()


def test_flagged_adapter_prefers_the_tool_and_passes_the_language(tmp_path, clean_imports):
    topology = _build_fake_bundle(tmp_path, "fakegateway_flagged")
    bridge = GatewayBridge(topology)
    bridge.open()
    try:
        verdict = bridge._ask("flagged", "direct", "due piu due", lang="en")
        assert verdict["status"] == "VERIFIED"
        assert verdict["answer_text"] == "fake in_process=True lang=en: due piu due"
        assert bridge._bridge.SUBPROCESS_ASKS == []
    finally:
        bridge.close()


def test_foreign_shape_falls_back_to_the_subprocess_ask(tmp_path, clean_imports):
    topology = _build_fake_bundle(tmp_path, "fakegateway_shaped")
    bridge = GatewayBridge(topology)
    bridge.open()
    try:
        verdict = bridge._ask("shaped", "direct", "una forma estranea")
        # The tool answered, but its outcome carries no final.status: the candidate
        # steps aside and the bundled subprocess ask serves the verdict instead.
        assert verdict["status"] == "SUBPROCESS"
        assert verdict["answer_text"] == "subprocess answer"
        assert ("shaped", "direct", "una forma estranea", "it") in bridge._bridge.SUBPROCESS_ASKS
        assert any("stays the subprocess ask" in line for line in bridge.report)
        assert bridge.inlined == {}
    finally:
        bridge.close()


def test_stratum_path_never_inlines(tmp_path, clean_imports):
    topology = _build_fake_bundle(tmp_path, "fakegateway_stratum")
    bridge = GatewayBridge(topology)
    bridge.open()
    try:
        verdict = bridge._ask("fakedomain", "stratum", "una lettura strato")
        assert verdict["status"] == "SUBPROCESS"
        assert bridge.inlined == {}
        assert bridge._bridge.SUBPROCESS_ASKS != []
    finally:
        bridge.close()


def test_inline_off_keeps_every_ask_the_subprocess(tmp_path, clean_imports):
    topology = _build_fake_bundle(tmp_path, "fakegateway_off")
    bridge = GatewayBridge(topology, inline=False)
    bridge.open()
    try:
        outcome = bridge.run("quanto fa 1 + 1")
        assert outcome["final"]["engine_status"] == "SUBPROCESS"
        assert bridge.inlined == {}
        assert any("inline is off" in line for line in bridge.report)
    finally:
        bridge.close()


def test_run_returns_the_pipeline_outcome_of_the_bundle(tmp_path, clean_imports):
    topology = _build_fake_bundle(tmp_path, "fakegateway_run")
    bridge = GatewayBridge(topology)
    bridge.open()
    try:
        outcome = bridge.run("quanto fa 1 + 1")
        assert outcome["question"] == "quanto fa 1 + 1"
        assert outcome["path"] == "direct"
        assert outcome["final"]["engine_status"] == "VERIFIED"
        assert outcome["reply"] == "fake reply: fake in_process=True lang=it: quanto fa 1 + 1"
    finally:
        bridge.close()


# ---------------------------------------------------------------------------
# The golden equivalence on the real bundle (slow: one subprocess ask)
# ---------------------------------------------------------------------------
@pytest.mark.slow
@pytest.mark.skipif(
    not GENESIS_TOPOLOGY_FILE.is_file(),
    reason="the genesis bundle is not committed: datasets/ stays out of git by policy",
)
def test_inline_and_subprocess_verdicts_agree_on_the_real_bundle():
    """The promise of the bridge on the real bundle: one sentence, one verdict."""
    bridge = GatewayBridge(GENESIS_TOPOLOGY_FILE)
    bridge.open()
    try:
        sentence = "evaluate 1 / 2 + 1 / 3"
        inline = bridge._ask("math", "direct", sentence)
        subprocess_verdict = bridge._original_ask("math", "direct", sentence)
        for key in ("status", "assurance", "answer_text", "problem"):
            assert inline[key] == subprocess_verdict[key], key
        assert inline["status"] == "VERIFIED"
        assert inline["assurance"] == 3
        assert inline["answer_text"].startswith("5/6")
        assert bridge.inlined.get(("math", "direct")) == "the package pipeline.run of math"
    finally:
        bridge.close()