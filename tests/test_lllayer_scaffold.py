"""Scaffold tests: ``lllayer new`` builds a bundle that ``lllayer verify`` accepts.

The tests build bundles under temporary folders with unique names, so the
generated packages never collide with each other or with anything in the
repository, and the ``clean_imports`` fixture keeps every generated package
out of ``sys.modules`` between tests, exactly as the gateway bridge tests do.
"""

import ast
import json
import sys
import uuid
from pathlib import Path

import pytest

from lingologos_orchestrator.lllayer_scaffold import (
    ScaffoldError,
    create_bundle,
    scaffold_main,
    validate_name,
    verify_bundle,
)
from lingologos_orchestrator.schema import TopologyConfig


@pytest.fixture
def clean_imports():
    """Restores sys.modules and sys.path, so a generated bundle never leaks into another test."""
    saved_modules = dict(sys.modules)
    saved_path = list(sys.path)
    yield
    for name in set(sys.modules) - set(saved_modules):
        del sys.modules[name]
    sys.path[:] = saved_path


def _unique_name(prefix: str) -> str:
    """A bundle name that no other test can have used."""
    return prefix + "_" + uuid.uuid4().hex[:8]


def _build(tmp_path: Path, kind: str = "engine"):
    name = _unique_name("scaffold_probe")
    folder = create_bundle(tmp_path / name, name, kind)
    return name, folder


# ---------------------------------------------------------------------------
# Name validation and refusal
# ---------------------------------------------------------------------------
def test_names_that_cannot_become_packages_are_refused():
    for bad in ("", "not an identifier", "9lives", "class", "json"):
        with pytest.raises(ScaffoldError):
            validate_name(bad)
    validate_name("my_dataset")  # a plain identifier passes


def test_create_refuses_a_non_empty_destination(tmp_path):
    name = _unique_name("scaffold_refuse")
    create_bundle(tmp_path / name, name)
    with pytest.raises(ScaffoldError):
        create_bundle(tmp_path / name, name)


# ---------------------------------------------------------------------------
# The generated layout
# ---------------------------------------------------------------------------
def test_engine_bundle_is_created_ready_and_schema_valid(tmp_path, clean_imports):
    name, folder = _build(tmp_path, "engine")
    for relative in ("topology.json", "lingologos-pkg.json", "README.md",
                     "agents/" + name + "_agent", name + "/pipeline.py",
                     name + "/agents.py", name + "/bridge.py", name + "/corpus.py",
                     "tools/" + name + "_tool.py", "problems/corpus.jsonl",
                     "tests/test_conformance.py"):
        assert (folder / relative).is_file(), relative
    config = TopologyConfig.from_dict(json.loads((folder / "topology.json").read_text(encoding="utf-8")))
    assert len(config.instances) == 1
    manifest = json.loads((folder / "lingologos-pkg.json").read_text(encoding="utf-8"))
    assert manifest["name"] == "lingologos-" + name
    assert manifest["kind"] == "engine"
    assert manifest["deps"] == []


def test_gateway_bundle_declares_three_instances_in_a_pipeline(tmp_path, clean_imports):
    name, folder = _build(tmp_path, "gateway")
    config = TopologyConfig.from_dict(json.loads((folder / "topology.json").read_text(encoding="utf-8")))
    assert [instance.id for instance in config.instances] == ["intake", "solver", "arbiter"]
    assert config.is_route_allowed("intake", "solver")
    assert config.is_route_allowed("solver", "arbiter")


def test_every_generated_source_is_ascii_and_parses(tmp_path, clean_imports):
    name, folder = _build(tmp_path, "engine")
    sources = sorted(folder.rglob("*.py"))
    sources.append(folder / "agents" / (name + "_agent"))
    assert len(sources) >= 8
    for path in sources:
        text = path.read_bytes().decode("ascii")
        ast.parse(text)


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------
def test_verify_passes_on_the_generated_bundle(tmp_path, clean_imports):
    _name, folder = _build(tmp_path, "engine")
    passed, lines = verify_bundle(folder)
    assert passed, "\n".join(lines)
    assert all(line.startswith("PASS") for line in lines)
    assert any("discovery" in line for line in lines)
    assert any("equivalence" in line for line in lines)


def test_verify_fails_when_the_topology_is_missing(tmp_path, clean_imports):
    _name, folder = _build(tmp_path, "engine")
    (folder / "topology.json").unlink()
    passed, lines = verify_bundle(folder)
    assert not passed
    assert any(line.startswith("FAIL") and "topology.json" in line for line in lines)


def test_verify_fails_on_non_ascii_sources(tmp_path, clean_imports):
    name, folder = _build(tmp_path, "engine")
    target = folder / name / "corpus.py"
    target.write_text(target.read_text(encoding="utf-8") + "\n# r\u00e9sum\u00e9\n", encoding="utf-8")
    passed, lines = verify_bundle(folder)
    assert not passed
    assert any(line.startswith("FAIL") and "ASCII" in line for line in lines)


# ---------------------------------------------------------------------------
# The generated bundle really works: discovery, inline, equivalence, honesty
# ---------------------------------------------------------------------------
def test_the_generated_bundle_is_discovered_by_capability(tmp_path, clean_imports):
    from lingologos_orchestrator.gateway_bridge import GatewayBridge

    name, folder = _build(tmp_path, "engine")
    session = GatewayBridge(folder / "topology.json")
    session.open()
    try:
        assert session.package_name == name
    finally:
        session.close()


def test_inline_and_subprocess_verdicts_agree_on_the_generated_bundle(tmp_path, clean_imports):
    from lingologos_orchestrator.gateway_bridge import GatewayBridge

    name, folder = _build(tmp_path, "engine")
    session = GatewayBridge(folder / "topology.json")
    session.open()
    try:
        inline = session._ask(name, "direct", "hello")
        assert inline["status"] == "VERIFIED"
        assert inline["answer_text"] == "hi there"
        assert session.inlined.get((name, "direct"))
        subprocess_verdict = session._original_ask(name, "direct", "hello")
        for key in ("status", "assurance", "answer_text", "problem"):
            assert inline[key] == subprocess_verdict[key], key
        miss = session._ask(name, "direct", "a sentence no corpus holds")
        assert miss["status"] == "UNKNOWN"
        assert miss["assurance"] == 0
        assert miss["reasons"]
    finally:
        session.close()


def test_pipeline_run_of_the_generated_bundle_carries_the_verdict(tmp_path, clean_imports):
    name, folder = _build(tmp_path, "engine")
    sys.path.insert(0, str(folder))
    try:
        pipeline = __import__(name + ".pipeline", fromlist=["run"])
        outcome = pipeline.run("what can you do")
        assert outcome["final"]["status"] == "VERIFIED"
        refused = pipeline.run("anything", path="stratum")
        assert refused["final"]["status"] == "UNKNOWN"
    finally:
        sys.path.remove(str(folder))


# ---------------------------------------------------------------------------
# The CLI surface
# ---------------------------------------------------------------------------
def test_scaffold_main_creates_and_verifies(tmp_path, clean_imports, capsys):
    name = _unique_name("scaffold_cli")
    dest = tmp_path / name
    assert scaffold_main(["new", name, "--dest", str(dest)]) == 0
    assert scaffold_main(["verify", str(dest)]) == 0
    out = capsys.readouterr().out
    assert "created the engine bundle" in out
    assert "checks passed" in out


def test_scaffold_main_refuses_a_bad_name(tmp_path, capsys):
    assert scaffold_main(["new", "class", "--dest", str(tmp_path / "x")]) == 2
    assert "keyword" in capsys.readouterr().err