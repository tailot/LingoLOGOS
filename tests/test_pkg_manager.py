"""Package manager tests: the fetcher obeys its rules without the hub.

Every hub call goes through one seam (:func:`pkg_manager._http_get`), so these
tests stand the hub up as a fake and drive the real command surface of the
fetcher: the naming rule, the manifest rules, the disabled rule, the dependency
resolution, the download, the smoke, the cache and the refusals. The REPL wiring
is checked at the process level too, with sessions that never need the network.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from lingologos_orchestrator import pkg_manager

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# The fake hub
# ---------------------------------------------------------------------------

class FakeResponse:
    """The only shape the fetcher reads from a response: status, content, json."""

    def __init__(self, status_code=200, content=b"", json_body=None, headers=None):
        self.status_code = status_code
        self.content = content
        self._json = json_body
        self.headers = headers or {}

    def json(self):
        if self._json is None:
            raise ValueError("no json body")
        return self._json


def make_manifest(name, kind="engine", version="1.0.0", deps=None, smoke=None, **extra):
    """A usable manifest document for the fake hub."""
    manifest = {"name": name, "version": version, "kind": kind}
    if deps is not None:
        manifest["deps"] = deps
    if smoke is not None:
        manifest["smoke"] = smoke
    manifest.update(extra)
    return manifest


class FakeHub:
    """A stand-in hub: catalog listing, manifests, file trees and file bytes."""

    def __init__(self, catalog=(), manifests=None, files=None):
        self.catalog = list(catalog)
        self.manifests = dict(manifests or {})
        self.files = dict(files or {})
        self.calls = []

    def count_calls(self, fragment):
        return sum(1 for url in self.calls if fragment in url)

    def __call__(self, url):
        self.calls.append(url)
        if "/api/datasets?" in url:
            body = [{"id": "tailot/" + name} for name in self.catalog]
            return FakeResponse(200, json_body=body)
        if "/tree/main" in url:
            tail = url.split("/api/datasets/", 1)[1]
            prefix = pkg_manager.namespace() + "/"
            if tail.startswith(prefix):
                tail = tail[len(prefix):]
            name = tail.split("/", 1)[0]
            body = [{"type": "file", "path": path}
                    for path in self.files.get(name, {})]
            return FakeResponse(200, json_body=body)
        if "/resolve/main/" in url:
            tail = url.split("/datasets/", 1)[1]
            prefix = pkg_manager.namespace() + "/"
            if tail.startswith(prefix):
                tail = tail[len(prefix):]
            name, _, path = tail.partition("/resolve/main/")
            if path == pkg_manager.MANIFEST_NAME:
                manifest = self.manifests.get(name)
                if manifest is None:
                    return FakeResponse(404)
                return FakeResponse(200, content=json.dumps(manifest).encode("utf-8"))
            content = self.files.get(name, {}).get(path)
            if content is None:
                return FakeResponse(404)
            return FakeResponse(200, content=content)
        raise AssertionError("unexpected hub call: " + url)


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Points the whole package home at a temporary folder, for every test."""
    monkeypatch.setenv(pkg_manager.HOME_ENV, str(tmp_path / "home"))
    monkeypatch.delenv(pkg_manager.NAMESPACE_ENV, raising=False)
    return tmp_path / "home"


def use_hub(monkeypatch, hub):
    """Wires the fake hub in place of the only HTTP seam of the module."""
    monkeypatch.setattr(pkg_manager, "_http_get", hub)


# ---------------------------------------------------------------------------
# The naming rule and the manifest rules
# ---------------------------------------------------------------------------

def test_catalog_keeps_only_the_naming_rule(home, monkeypatch):
    hub = FakeHub(
        catalog=["lingologos-math", "math-stratum", "random-thing", "lingologosx"],
        manifests={
            "lingologos-math": make_manifest("lingologos-math"),
            "math-stratum": make_manifest("math-stratum", kind="stratum"),
        },
    )
    use_hub(monkeypatch, hub)
    entries = pkg_manager.fetch_catalog()
    names = [entry.name for entry in entries]
    assert names == ["lingologos-math", "math-stratum"]
    assert entries[0].kind == "engine"
    assert entries[1].kind == "stratum"


def test_manifest_validation_refuses_the_unusable(home):
    good = make_manifest("x-pkg")
    manifest, error = pkg_manager.validate_manifest("x-pkg", good)
    assert manifest is not None and error is None

    cases = [
        ("x-pkg", {"version": "1.0", "kind": "engine"}, "misses a usable name"),
        ("x-pkg", {"name": "x-pkg", "kind": "engine"}, "misses a usable version"),
        ("x-pkg", {"name": "x-pkg", "version": "1.0"}, "misses a usable kind"),
        ("x-pkg", {"name": "y-pkg", "version": "1.0", "kind": "engine"}, "but the repository is"),
        ("x-pkg", {"name": "x-pkg", "version": "1.0", "kind": "widget"}, "unknown kind"),
        ("x-pkg", {"name": "x-pkg", "version": "1.0", "kind": "engine", "disabled": "yes"},
         "disabled must be a boolean"),
        ("x-pkg", {"name": "x-pkg", "version": "1.0", "kind": "engine", "deps": "a"},
         "deps must be a list"),
        ("x-pkg", ["not", "an", "object"], "not a JSON object"),
    ]
    for name, data, fragment in cases:
        manifest, error = pkg_manager.validate_manifest(name, data)
        assert manifest is None, fragment
        assert fragment in error, fragment


# ---------------------------------------------------------------------------
# The list, the search and the status
# ---------------------------------------------------------------------------

def test_list_hides_disabled_and_marks_installed(home, monkeypatch):
    hub = FakeHub(
        catalog=["lingologos-math", "lingologos-wip"],
        manifests={
            "lingologos-math": make_manifest("lingologos-math"),
            "lingologos-wip": make_manifest("lingologos-wip", disabled=True),
        },
        files={"lingologos-math": {"lingologos-pkg.json": b"{}"}},
    )
    use_hub(monkeypatch, hub)
    pkg_manager.main(["install", "lingologos-math"])
    out, err = capture(lambda: pkg_manager.main(["list"]))
    assert "lingologos-math" in out
    assert "[installed]" in out
    assert "lingologos-wip" not in out
    assert "1 hidden by their publishers" in out
    assert err == ""


def test_search_filters_by_name_and_kind(home, monkeypatch):
    hub = FakeHub(
        catalog=["lingologos-math", "math-stratum", "lingologos-codex"],
        manifests={
            "lingologos-math": make_manifest("lingologos-math"),
            "math-stratum": make_manifest("math-stratum", kind="stratum"),
            "lingologos-codex": make_manifest("lingologos-codex", kind="corpus"),
        },
    )
    use_hub(monkeypatch, hub)
    out, _ = capture(lambda: pkg_manager.main(["search", "stratum"]))
    assert "math-stratum" in out
    assert "lingologos-math" not in out
    out, err = capture(lambda: pkg_manager.main(["search", "nothing-here"]))
    assert err != ""


def test_status_reports_the_home(home, monkeypatch):
    hub = FakeHub(
        catalog=["lingologos-math"],
        manifests={"lingologos-math": make_manifest("lingologos-math")},
        files={"lingologos-math": {"lingologos-pkg.json": b"{}"}},
    )
    use_hub(monkeypatch, hub)
    out, _ = capture(lambda: pkg_manager.main(["status"]))
    assert "nothing yet" in out
    pkg_manager.main(["install", "lingologos-math"])
    out, _ = capture(lambda: pkg_manager.main(["status"]))
    assert "lingologos-math" in out
    assert "1.0.0" in out
    assert "1 package(s) installed" in out


# ---------------------------------------------------------------------------
# The install: dependencies first, refusals by name
# ---------------------------------------------------------------------------

def test_install_pulls_dependencies_first(home, monkeypatch):
    engine = "lingologos-engine-demo"
    stratum = "lingologos-stratum-demo"
    hub = FakeHub(
        catalog=[engine, stratum],
        manifests={
            engine: make_manifest(engine, kind="engine"),
            stratum: make_manifest(stratum, kind="stratum", deps=[engine]),
        },
        files={
            engine: {"lingologos-pkg.json": b"{}", "tools/solve.py": b"# engine\n"},
            stratum: {"lingologos-pkg.json": b"{}", "tools/ask.py": b"# stratum\n"},
        },
    )
    use_hub(monkeypatch, hub)
    order = []
    real_download = pkg_manager.download_repo

    def tracking_download(name, dest):
        order.append(name)
        return real_download(name, dest)

    monkeypatch.setattr(pkg_manager, "download_repo", tracking_download)
    assert pkg_manager.main(["install", stratum]) == 0
    assert order == [engine, stratum]
    root = pkg_manager.datasets_root()
    assert (root / engine / "tools" / "solve.py").read_bytes() == b"# engine\n"
    assert (root / stratum / "tools" / "ask.py").read_bytes() == b"# stratum\n"


def test_install_refuses_disabled_packages(home, monkeypatch):
    hub = FakeHub(
        catalog=["lingologos-wip"],
        manifests={"lingologos-wip": make_manifest("lingologos-wip", disabled=True)},
    )
    use_hub(monkeypatch, hub)
    _, err = capture(lambda: pkg_manager.main(["install", "lingologos-wip"]))
    assert "disabled" in err
    assert not (pkg_manager.datasets_root() / "lingologos-wip").exists()


def test_install_refuses_a_disabled_dependency(home, monkeypatch):
    hub = FakeHub(
        catalog=["lingologos-a", "lingologos-b"],
        manifests={
            "lingologos-a": make_manifest("lingologos-a", deps=["lingologos-b"]),
            "lingologos-b": make_manifest("lingologos-b", disabled=True),
        },
    )
    use_hub(monkeypatch, hub)
    _, err = capture(lambda: pkg_manager.main(["install", "lingologos-a"]))
    assert "lingologos-b" in err
    assert "disabled" in err


def test_install_refuses_unknown_and_manifestless_names(home, monkeypatch):
    hub = FakeHub(catalog=[], manifests={})
    use_hub(monkeypatch, hub)
    _, err = capture(lambda: pkg_manager.main(["install", "ghost"]))
    assert "ghost" in err
    assert "cannot be installed" in err


def test_install_refuses_cycles_by_naming_the_chain(home, monkeypatch):
    hub = FakeHub(
        catalog=["lingologos-a", "lingologos-b"],
        manifests={
            "lingologos-a": make_manifest("lingologos-a", deps=["lingologos-b"]),
            "lingologos-b": make_manifest("lingologos-b", deps=["lingologos-a"]),
        },
    )
    use_hub(monkeypatch, hub)
    _, err = capture(lambda: pkg_manager.main(["install", "lingologos-a"]))
    assert "circular dependency" in err
    assert "lingologos-a -> lingologos-b -> lingologos-a" in err


def test_install_accepts_exact_names_outside_the_catalog(home, monkeypatch):
    # A central dependency matches no naming rule: it is listed nowhere, yet
    # an install by its exact name resolves it.
    hub = FakeHub(
        catalog=["lingologos-main"],
        manifests={
            "lingologos-main": make_manifest("lingologos-main", deps=["codex-python"]),
            "codex-python": make_manifest("codex-python", kind="topology"),
        },
        files={
            "lingologos-main": {"lingologos-pkg.json": b"{}"},
            "codex-python": {"lingologos-pkg.json": b"{}", "README.md": b"# codex\n"},
        },
    )
    use_hub(monkeypatch, hub)
    assert pkg_manager.main(["install", "lingologos-main"]) == 0
    assert (pkg_manager.datasets_root() / "codex-python" / "README.md").is_file()


def test_install_keeps_the_same_version_and_refreshes_a_changed_one(home, monkeypatch):
    hub = FakeHub(
        catalog=["lingologos-math"],
        manifests={"lingologos-math": make_manifest("lingologos-math")},
        files={"lingologos-math": {"lingologos-pkg.json": b"{}", "a.txt": b"a"}},
    )
    use_hub(monkeypatch, hub)
    pkg_manager.main(["install", "lingologos-math"])
    before = hub.count_calls("/resolve/main/a.txt")
    out, err = capture(lambda: pkg_manager.main(["install", "lingologos-math"]))
    assert "already installed" in err
    assert hub.count_calls("/resolve/main/a.txt") == before
    # A new version rebuilds the folder from the hub; --refresh reads the
    # catalog past the cache, so the update is visible at once. The new
    # version ships without a.txt, so a rebuild must drop the stale file.
    hub.manifests["lingologos-math"] = make_manifest("lingologos-math", version="2.0.0")
    hub.files["lingologos-math"] = {"lingologos-pkg.json": b"{}", "b.txt": b"b"}
    out, _ = capture(lambda: pkg_manager.main(["install", "lingologos-math", "--refresh"]))
    assert "installing lingologos-math 2.0.0" in out
    root = pkg_manager.datasets_root() / "lingologos-math"
    assert (root / "b.txt").is_file()
    assert not (root / "a.txt").exists()


def test_install_runs_the_smoke_and_keeps_the_package_on_failure(home, monkeypatch):
    hub = FakeHub(
        catalog=["lingologos-smoke"],
        manifests={
            "lingologos-smoke": make_manifest("lingologos-smoke", smoke=["exit 3"]),
        },
        files={"lingologos-smoke": {"lingologos-pkg.json": b"{}"}},
    )
    use_hub(monkeypatch, hub)
    _, err = capture(lambda: pkg_manager.main(["install", "lingologos-smoke"]))
    assert "smoke" in err and "failed" in err
    assert (pkg_manager.datasets_root() / "lingologos-smoke").is_dir()


def test_smoke_expands_the_python_placeholder(home, monkeypatch):
    hub = FakeHub(
        catalog=["lingologos-smoke2"],
        manifests={
            "lingologos-smoke2": make_manifest(
                "lingologos-smoke2",
                smoke=['{python} -c "print(42)"', '{python} -c "import sys; sys.exit(7)"'],
            ),
        },
        files={"lingologos-smoke2": {"lingologos-pkg.json": b"{}"}},
    )
    use_hub(monkeypatch, hub)
    _, err = capture(lambda: pkg_manager.main(["install", "lingologos-smoke2"]))
    # The first command passing proves the placeholder reached a real
    # interpreter; the failure naming the second proves the order and the
    # honest reporting of a smoke that fails.
    assert "sys.exit(7)" in err
    assert (pkg_manager.datasets_root() / "lingologos-smoke2").is_dir()


def test_smoke_sees_the_declared_dependencies(home, monkeypatch):
    # A dependency is simply a dependency: the smoke of a package imports the
    # module its manifest declares as a dependency, and the import resolves
    # from the folder the fetcher installed the dependency in. The same smoke
    # on a package without the declaration fails: the dependency folders on
    # PYTHONPATH are what carries the import.
    dep = "lingologos-dep"
    main = "lingologos-main"
    orphan = "lingologos-orphan"
    smoke = ['{python} -c "import depmod"']
    hub = FakeHub(
        catalog=[dep, main, orphan],
        manifests={
            dep: make_manifest(dep),
            main: make_manifest(main, deps=[dep], smoke=smoke),
            orphan: make_manifest(orphan, smoke=smoke),
        },
        files={
            dep: {"lingologos-pkg.json": b"{}", "depmod.py": b"VALUE = 1\n"},
            main: {"lingologos-pkg.json": b"{}"},
            orphan: {"lingologos-pkg.json": b"{}"},
        },
    )
    use_hub(monkeypatch, hub)
    out, err = capture(lambda: pkg_manager.main(["install", main]))
    assert "smoke:" in out
    assert "failed" not in err
    out, err = capture(lambda: pkg_manager.main(["install", orphan]))
    assert "smoke:" in out
    assert "failed" in err


# ---------------------------------------------------------------------------
# The remove and the home safety
# ---------------------------------------------------------------------------

def test_remove_deletes_only_installed_packages(home, monkeypatch):
    hub = FakeHub(
        catalog=["lingologos-math"],
        manifests={"lingologos-math": make_manifest("lingologos-math")},
        files={"lingologos-math": {"lingologos-pkg.json": b"{}"}},
    )
    use_hub(monkeypatch, hub)
    pkg_manager.main(["install", "lingologos-math"])
    out, _ = capture(lambda: pkg_manager.main(["remove", "lingologos-math"]))
    assert "removed" in out
    assert not (pkg_manager.datasets_root() / "lingologos-math").exists()
    _, err = capture(lambda: pkg_manager.main(["remove", "lingologos-math"]))
    assert "not installed" in err


def test_remove_refuses_names_that_are_not_bare(home):
    for bad in ("../escape", "a/b", "", ".", ".."):
        _, err = capture(lambda bad=bad: pkg_manager.main(["remove", bad]))
        assert err != "", bad


# ---------------------------------------------------------------------------
# The cache: fresh answers are cheap, the stale cache is honest
# ---------------------------------------------------------------------------

def test_catalog_cache_is_used_and_refresh_bypasses_it(home, monkeypatch):
    hub = FakeHub(
        catalog=["lingologos-math"],
        manifests={"lingologos-math": make_manifest("lingologos-math")},
    )
    use_hub(monkeypatch, hub)
    pkg_manager.fetch_catalog()
    calls_after_first = hub.count_calls("/api/datasets?")
    assert calls_after_first == 1
    pkg_manager.fetch_catalog()
    assert hub.count_calls("/api/datasets?") == calls_after_first
    pkg_manager.fetch_catalog(refresh=True)
    assert hub.count_calls("/api/datasets?") == calls_after_first + 1


def test_stale_cache_serves_when_the_hub_is_down(home, monkeypatch):
    hub = FakeHub(
        catalog=["lingologos-math"],
        manifests={"lingologos-math": make_manifest("lingologos-math")},
    )
    use_hub(monkeypatch, hub)
    entries = pkg_manager.fetch_catalog()
    assert len(entries) == 1
    # Age the cache, then cut the hub: the session is served from the cache.
    path = pkg_manager.cache_path()
    aged = json.loads(path.read_text(encoding="utf-8"))
    aged["fetched_at"] = aged["fetched_at"] - pkg_manager.CACHE_TTL_SECONDS - 10.0
    path.write_text(json.dumps(aged), encoding="utf-8")

    def down(url):
        raise pkg_manager.PkgError("the hub is unreachable: ConnectError")

    monkeypatch.setattr(pkg_manager, "_http_get", down)
    entries = pkg_manager.fetch_catalog()
    assert [entry.name for entry in entries] == ["lingologos-math"]


# ---------------------------------------------------------------------------
# The command surface
# ---------------------------------------------------------------------------

def test_main_shows_usage_and_refuses_unknown_subcommands(home):
    out, _ = capture(lambda: pkg_manager.main([]))
    assert "usage: /pkg list" in out
    _, err = capture(lambda: pkg_manager.main(["bogus"]))
    assert "unknown /pkg subcommand" in err


def capture(function):
    """Runs a command surface function and returns (stdout, stderr) as strings."""
    import io
    from contextlib import redirect_stdout, redirect_stderr

    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = function()
    assert isinstance(code, int)
    return out.getvalue(), err.getvalue()


# ---------------------------------------------------------------------------
# The REPL wiring, at the process level and offline
# ---------------------------------------------------------------------------

def run_session(lines, env_extra=None):
    """Runs one piped REPL session with the package home pointed at a temp folder."""
    environment = dict(os.environ)
    package_parent = str(REPO_ROOT / "src")
    existing = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = (package_parent if not existing
                                 else package_parent + os.pathsep + existing)
    if env_extra:
        environment.update(env_extra)
    return subprocess.run(
        [sys.executable, "-m", "lingologos_orchestrator.lllayer", "--interactive"],
        input="".join(line + "\n" for line in lines),
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=environment,
    )


def test_repl_pkg_usage_status_and_remove_work_offline(tmp_path):
    env = {pkg_manager.HOME_ENV: str(tmp_path / "pkg-home")}
    result = run_session(["/pkg", "/pkg status", "/pkg remove ghost", "/esc"], env)
    assert result.returncode == 0
    assert "usage: /pkg list" in result.stdout
    assert "nothing yet" in result.stdout
    assert "ghost" in result.stderr and "not installed" in result.stderr


def test_repl_pkg_typo_points_at_the_command(tmp_path):
    env = {pkg_manager.HOME_ENV: str(tmp_path / "pkg-home")}
    result = run_session(["/pkgs", "/esc"], env)
    assert "did you mean /pkg?" in result.stderr