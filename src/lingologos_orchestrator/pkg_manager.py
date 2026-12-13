"""The package manager of lllayer: a regulated fetcher for the published datasets.

The hub carries the official packages of the project. This module is the only
way the REPL knows about them: it lists them, installs them, and removes them,
under rules the publisher and the session both agree on. No package is named
anywhere in this module, not even a namespace default that cannot be overridden
by the environment: every name comes from the hub itself.

The catalog
    A repository of the namespace enters the catalog when its name matches the
    naming rule: it starts with ``lingologos-`` or ends with ``-stratum``. The
    catalog is what ``/pkg list`` and ``/pkg search`` show. A repository that
    matches the rule but carries no usable manifest stays out of every install:
    the manifest is what tells the fetcher what the package is and what it
    needs, and a package without one cannot be trusted to a session. A
    repository outside the rule (a central dependency, for instance) is never
    listed, yet it can still be installed by its exact name, because the rule
    governs discovery, not resolution.

The manifest
    Every package carries ``lingologos-pkg.json`` at its root. The fields are:

    - ``name`` (required): the package name, byte-identical to the repository.
    - ``version`` (required): a plain version string, compared as text.
    - ``kind`` (required): one of ``engine``, ``stratum``, ``topology``,
      ``corpus``. It tells the session what the package is for; an engine or a
      stratum can serve an ask, a corpus is data, a topology is a set of
      instances for an orchestrator session.
    - ``disabled`` (optional, default false): a disabled package stays on the
      hub, public and complete, yet it is hidden from the catalog and an
      install by exact name refuses it with a clear message. A dependency that
      is disabled refuses the install that needs it, naming the dependency.
    - ``deps`` (optional): the exact names of the packages this one needs. The
      fetcher resolves them transitively, installs every dependency before its
      dependent, and refuses a cycle by naming the chain.
    - ``entry`` (optional): an informational note, the dotted path of the ask
      entry the package offers. Discovery never reads it; it documents.
    - ``smoke`` (optional): a list of shell commands the fetcher runs after the
      download, inside the installed folder, to prove the package works. The
      folders of the declared dependencies travel on PYTHONPATH, so an import
      that needs a dependency resolves: a dependency is simply a dependency. A
      failing smoke keeps the install and says so honestly; it never hides the
      failure and never pretends the package is broken.

The home
    Installed packages live under ``~/.lllayer/datasets/<name>/``, one folder
    per package, exactly as the repository carries them. The catalog cache
    lives under ``~/.lllayer/pkg-cache/``. Two environment variables move the
    whole home for tests and for isolated sessions: ``LINGOLOGOS_PKG_HOME`` and
    ``LINGOLOGOS_PKG_NAMESPACE``.

The hub
    Only the public HTTP API of the hub is used, through ``httpx``, which the
    package already depends on: listing the repositories of the namespace,
    listing the files of one repository, and downloading each file. No account,
    no token and no extra dependency are involved; a repository that is not
    public simply cannot be found, and the refusal says so.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

#: The namespace that carries the official packages. It is a default, never a
#: rule: the environment variable below overrides it, and nothing in this
#: module depends on the value itself.
DEFAULT_NAMESPACE = "tailot"

#: The environment variables that move the namespace and the whole home.
NAMESPACE_ENV = "LINGOLOGOS_PKG_NAMESPACE"
HOME_ENV = "LINGOLOGOS_PKG_HOME"

#: The file every package carries at its root.
MANIFEST_NAME = "lingologos-pkg.json"

#: The naming rule of the catalog: a repository enters it when its name starts
#: with one prefix or ends with one suffix. The rule governs discovery only.
CATALOG_PREFIXES = ("lingologos-",)
CATALOG_SUFFIXES = ("-stratum",)

#: The kinds a manifest may declare, in the order the catalog lists them.
KINDS = ("engine", "stratum", "topology", "corpus")
KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: How long a cached catalog stays fresh, in seconds.
CACHE_TTL_SECONDS = 3600.0

#: The timeout of one smoke command, in seconds, and of one HTTP call.
SMOKE_TIMEOUT_SECONDS = 120.0
HTTP_TIMEOUT_SECONDS = 30.0

#: The base of every hub URL this module uses.
HUB_BASE = "https://huggingface.co"


class PkgError(Exception):
    """One honest refusal of the package manager, phrased for a session."""


# ---------------------------------------------------------------------------
# The home: where packages live and where the catalog cache lives
# ---------------------------------------------------------------------------

def namespace() -> str:
    """The hub namespace the catalog is read from."""
    return os.environ.get(NAMESPACE_ENV, DEFAULT_NAMESPACE)


def pkg_home() -> Path:
    """The home of the package manager, overridable for tests and sessions."""
    override = os.environ.get(HOME_ENV)
    if override:
        return Path(override)
    return Path.home() / ".lllayer"


def datasets_root() -> Path:
    """The folder that carries every installed package, one folder per name."""
    return pkg_home() / "datasets"


def cache_path() -> Path:
    """The file that carries the cached catalog."""
    return pkg_home() / "pkg-cache" / "catalog.json"


def safe_name(name: str) -> str:
    """A package name is a bare folder name: never a path, never an escape.

    Every name that reaches the filesystem passes through here first, so a
    crafted name can never point the fetcher outside the datasets root.
    """
    if not name or name in (".", ".."):
        raise PkgError("not a valid package name: " + repr(name))
    if "/" in name or "\\" in name or ":" in name:
        raise PkgError("not a valid package name: " + repr(name))
    return name


# ---------------------------------------------------------------------------
# The hub: the only HTTP seam of the module
# ---------------------------------------------------------------------------

def _http_get(url: str) -> httpx.Response:
    """One GET against the hub. The single seam every request passes through."""
    try:
        with httpx.Client(timeout=HTTP_TIMEOUT_SECONDS, follow_redirects=True) as client:
            return client.get(url)
    except httpx.HTTPError as error:
        raise PkgError("the hub is unreachable: " + type(error).__name__ + ": " + str(error))


def _get_json(url: str) -> Tuple[Any, Optional[str]]:
    """One GET that must answer a JSON document. Returns (body, next-page link)."""
    response = _http_get(url)
    if response.status_code != 200:
        raise PkgError("the hub answered HTTP " + str(response.status_code) + " at " + url)
    try:
        body = response.json()
    except ValueError:
        raise PkgError("the hub answered a malformed JSON document at " + url)
    return body, _next_page_link(response)


def _next_page_link(response: httpx.Response) -> Optional[str]:
    """The rel=next link of a paginated answer, when there is one."""
    link = response.headers.get("link")
    if not link:
        return None
    for part in link.split(","):
        if 'rel="next"' in part:
            url = part.split(";")[0].strip()
            if url.startswith("<") and url.endswith(">"):
                return url[1:-1]
    return None


def _download_file(name: str, path: str) -> bytes:
    """Downloads one file of a repository through the resolve endpoint."""
    url = HUB_BASE + "/datasets/" + namespace() + "/" + name + "/resolve/main/" + path
    response = _http_get(url)
    if response.status_code != 200:
        raise PkgError("the file " + path + " of " + name
                       + " cannot be downloaded (HTTP " + str(response.status_code) + ")")
    return response.content


# ---------------------------------------------------------------------------
# The manifest: what a package declares about itself
# ---------------------------------------------------------------------------

def validate_manifest(name: str, data: Any) -> Tuple[Optional[dict], Optional[str]]:
    """Checks one manifest document. Returns (manifest, error), exactly one set.

    A manifest is usable when it is a JSON object that carries a name, a
    version and a known kind, and when its name matches the repository that
    carries it. Everything else is refused with the reason stated plainly.
    """
    if not isinstance(data, dict):
        return None, "the manifest is not a JSON object"
    for field in ("name", "version", "kind"):
        value = data.get(field)
        if not isinstance(value, str) or not value.strip():
            return None, "the manifest misses a usable " + field
    if data["name"] != name:
        return None, ("the manifest names " + str(data["name"])
                      + " but the repository is " + name)
    if data["kind"] not in KINDS:
        return None, "the manifest declares an unknown kind: " + str(data["kind"])
    disabled = data.get("disabled", False)
    if not isinstance(disabled, bool):
        return None, "the manifest field disabled must be a boolean"
    deps = data.get("deps", [])
    if not isinstance(deps, list) or not all(isinstance(dep, str) and dep for dep in deps):
        return None, "the manifest field deps must be a list of names"
    smoke = data.get("smoke", [])
    if not isinstance(smoke, list) or not all(isinstance(cmd, str) and cmd for cmd in smoke):
        return None, "the manifest field smoke must be a list of commands"
    return data, None


def manifest_deps(manifest: dict) -> List[str]:
    """The dependency names of a manifest, in the order declared."""
    return list(manifest.get("deps") or [])


def manifest_smoke(manifest: dict) -> List[str]:
    """The smoke commands of a manifest, in the order declared."""
    return list(manifest.get("smoke") or [])


def manifest_disabled(manifest: dict) -> bool:
    """Whether a manifest declares its package disabled by its publisher."""
    return bool(manifest.get("disabled", False))


# ---------------------------------------------------------------------------
# The catalog: the repositories of the namespace, with their manifests
# ---------------------------------------------------------------------------

class CatalogEntry:
    """One repository of the namespace: its name, its manifest, and the honest
    reason when the manifest is missing or unusable."""

    def __init__(self, name: str, manifest: Optional[dict] = None,
                 error: Optional[str] = None):
        self.name = name
        self.manifest = manifest
        self.error = error

    @property
    def has_manifest(self) -> bool:
        return self.manifest is not None

    @property
    def disabled(self) -> bool:
        return manifest_disabled(self.manifest) if self.manifest else False

    @property
    def kind(self) -> str:
        return str(self.manifest.get("kind")) if self.manifest else "unknown"

    @property
    def version(self) -> str:
        return str(self.manifest.get("version")) if self.manifest else "-"

    def refusal(self) -> str:
        """The reason this entry cannot be installed, phrased for a session."""
        if self.manifest is None:
            return self.error or "the package carries no manifest"
        if self.disabled:
            return "its publisher disabled it"
        return "the manifest is unusable"


def in_catalog(name: str) -> bool:
    """Does the naming rule let this repository into the catalog?"""
    return name.startswith(CATALOG_PREFIXES) or name.endswith(CATALOG_SUFFIXES)


def fetch_manifest(name: str) -> Tuple[Optional[dict], Optional[str]]:
    """Downloads and validates the manifest of one repository.

    Returns (manifest, error): a repository without the file answers an error
    that says so plainly, and an unusable manifest answers its own reason.
    """
    safe_name(name)
    url = HUB_BASE + "/datasets/" + namespace() + "/" + name + "/resolve/main/" + MANIFEST_NAME
    response = _http_get(url)
    if response.status_code == 404:
        return None, "the repository carries no " + MANIFEST_NAME + " yet"
    if response.status_code != 200:
        return None, ("the hub answered HTTP " + str(response.status_code)
                      + " for the manifest of " + name)
    try:
        data = json.loads(response.content.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None, "the manifest of " + name + " is not valid JSON"
    return validate_manifest(name, data)


def catalog_repo_names() -> List[str]:
    """The names of the repositories of the namespace that match the rule."""
    url = HUB_BASE + "/api/datasets?author=" + namespace() + "&limit=100"
    body, _ = _get_json(url)
    if not isinstance(body, list):
        raise PkgError("the hub answered an unexpected catalog document")
    prefix = namespace() + "/"
    names: List[str] = []
    for item in body:
        repo = str(item.get("id") or "")
        if not repo.startswith(prefix):
            continue
        name = repo[len(prefix):]
        if in_catalog(name):
            names.append(name)
    return sorted(names)


def _cache_read(path: Path) -> Optional[dict]:
    """Reads the cached catalog, or None when there is none or it is broken."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("entries"), dict):
        return None
    return data


def _cache_write(path: Path, catalog: dict) -> None:
    """Writes the cached catalog, never failing the session over a cache write."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(catalog, indent=2, sort_keys=True), encoding="utf-8")
    except OSError:
        pass


def fetch_catalog(refresh: bool = False) -> List[CatalogEntry]:
    """The full catalog: every repository of the rule, with its manifest.

    The catalog is cached on disk so a session pays the hub once per hour, not
    once per command. When the hub cannot be reached and a stale cache exists,
    the session is served from the cache with the fact stated; when there is no
    cache at all, the refusal says the hub is unreachable and nothing else.
    """
    path = cache_path()
    cached = None if refresh else _cache_read(path)
    if cached is not None:
        fetched_at = float(cached.get("fetched_at") or 0.0)
        if time.time() - fetched_at < CACHE_TTL_SECONDS:
            return _entries_from_cache(cached)
    try:
        names = catalog_repo_names()
    except PkgError:
        if cached is not None:
            print("lllayer: the hub is unreachable: serving the stale catalog cache",
                  file=sys.stderr)
            return _entries_from_cache(cached)
        raise
    entries: Dict[str, dict] = {}
    for name in names:
        manifest, error = fetch_manifest(name)
        entries[name] = {"manifest": manifest, "error": error}
    _cache_write(path, {"fetched_at": time.time(), "entries": entries})
    return _entries_from_cache({"entries": entries})


def _entries_from_cache(cached: dict) -> List[CatalogEntry]:
    """Rebuilds the catalog entries from a cache document, sorted by name."""
    out: List[CatalogEntry] = []
    for name in sorted(cached["entries"]):
        record = cached["entries"][name] or {}
        out.append(CatalogEntry(name, record.get("manifest"), record.get("error")))
    return out


def lookup_entry(name: str, entries: List[CatalogEntry]) -> CatalogEntry:
    """The entry of one name: from the catalog, or fetched by exact name.

    A repository outside the naming rule is never listed, yet it can be looked
    up by its exact name, which is how a central dependency resolves.
    """
    safe_name(name)
    for entry in entries:
        if entry.name == name:
            return entry
    manifest, error = fetch_manifest(name)
    return CatalogEntry(name, manifest, error)


# ---------------------------------------------------------------------------
# The installed state: what the home carries right now
# ---------------------------------------------------------------------------

def read_installed_manifest(name: Path) -> Optional[dict]:
    """The manifest of an installed folder, or None when it carries none."""
    path = name / MANIFEST_NAME
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def installed_map() -> Dict[str, Optional[dict]]:
    """Every folder of the datasets root: its name and its manifest, if any."""
    out: Dict[str, Optional[dict]] = {}
    root = datasets_root()
    if not root.is_dir():
        return out
    for child in sorted(root.iterdir()):
        if child.is_dir():
            out[child.name] = read_installed_manifest(child)
    return out


# ---------------------------------------------------------------------------
# Resolution: dependencies first, cycles and refusals named
# ---------------------------------------------------------------------------

def resolve_install_order(names: List[str],
                          entries: List[CatalogEntry]) -> List[CatalogEntry]:
    """Orders the requested names so every dependency comes before its dependent.

    Every name must resolve to a usable, enabled manifest; a cycle is refused
    by naming the chain, and a disabled dependency refuses the install that
    needs it, naming the dependency. The order is depth-first and stable: the
    requested names keep their order, dependencies precede dependents.
    """
    order: List[CatalogEntry] = []
    done: set = set()

    def visit(name: str, chain: List[str]) -> None:
        if name in done:
            return
        if name in chain:
            raise PkgError("circular dependency: " + " -> ".join(chain + [name]))
        entry = lookup_entry(name, entries)
        if entry.manifest is None:
            reason = " cannot be installed: " + (entry.error or "no manifest")
            raise PkgError("the package " + name + reason
                           + (" (required by " + chain[-1] + ")" if chain else ""))
        if entry.disabled:
            raise PkgError("the package " + name + " cannot be installed: its publisher "
                           "disabled it"
                           + (" (required by " + chain[-1] + ")" if chain else ""))
        for dep in manifest_deps(entry.manifest):
            visit(dep, chain + [name])
        done.add(name)
        order.append(entry)

    for name in names:
        visit(name, [])
    return order


# ---------------------------------------------------------------------------
# The download: one repository, every file, in place
# ---------------------------------------------------------------------------

def repo_files(name: str) -> List[str]:
    """The paths of every file of a repository, following pagination."""
    paths: List[str] = []
    url = HUB_BASE + "/api/datasets/" + namespace() + "/" + name + "/tree/main?recursive=true"
    while url:
        body, url = _get_json(url)
        if not isinstance(body, list):
            raise PkgError("the hub answered an unexpected file tree for " + name)
        for item in body:
            if not isinstance(item, dict) or item.get("type") != "file":
                continue
            path = str(item.get("path") or "")
            if not path or path.startswith("/") or ".." in Path(path).parts:
                raise PkgError("the file tree of " + name + " carries an unsafe path")
            paths.append(path)
    return paths


def download_repo(name: str, dest: Path) -> int:
    """Downloads every file of a repository into dest, replacing what is there.

    The destination is rebuilt from scratch so an update never leaves the
    files of an older version behind. Returns how many files arrived.
    """
    safe_name(name)
    paths = repo_files(name)
    if not paths:
        raise PkgError("the repository " + name + " carries no files")
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for path in paths:
        raw = _download_file(name, path)
        target = dest / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    return len(paths)


def run_smoke(dest: Path, commands: List[str],
              dep_dirs: Optional[List[Path]] = None) -> bool:
    """Runs the smoke commands of a package inside its installed folder.

    Every command runs with a timeout; a failure keeps the install and states
    the failure plainly, because a package that fails its smoke is still the
    package its publisher put on the hub, and the session deserves the truth.
    A command may name the installing interpreter as ``{python}``, which is
    replaced by the executable running this session, quoted for the shell, so
    a smoke that imports the package runs on the very interpreter that will.
    The folders of the dependencies, when the caller names them, travel on
    PYTHONPATH: a declared dependency is simply a dependency, and the import
    a dependent needs resolves from the folder the fetcher installed it in.
    """
    interpreter = '"' + sys.executable + '"'
    env = os.environ.copy()
    if dep_dirs:
        folders = os.pathsep.join(str(folder) for folder in dep_dirs)
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = folders + (os.pathsep + existing if existing else "")
    for command in commands:
        command = command.replace("{python}", interpreter)
        print("  smoke: " + command)
        try:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=str(dest),
                capture_output=True,
                text=True,
                timeout=SMOKE_TIMEOUT_SECONDS,
                env=env,
            )
        except subprocess.TimeoutExpired:
            print("lllayer: the smoke of " + dest.name + " timed out: " + command,
                  file=sys.stderr)
            return False
        except OSError as error:
            print("lllayer: the smoke of " + dest.name + " cannot run: " + str(error),
                  file=sys.stderr)
            return False
        if proc.returncode != 0:
            print("lllayer: the smoke of " + dest.name + " failed (exit "
                  + str(proc.returncode) + "): " + command, file=sys.stderr)
            detail = (proc.stderr or proc.stdout or "").strip().splitlines()
            for line in detail[-3:]:
                print("lllayer:   " + line, file=sys.stderr)
            return False
    return True


def dependency_folders(names: List[str], by_name: Dict[str, CatalogEntry]) -> List[Path]:
    """The installed folders of the transitive closure of the given names.

    The smoke of a package runs with the folders of the dependencies its
    manifest declares, and of what they declare in turn, so the import a
    dependent needs resolves from the folder the fetcher installed it in: a
    dependency is simply a dependency.
    """
    root = datasets_root()
    seen = set()
    stack = list(names)
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        entry = by_name.get(current)
        if entry is not None and entry.manifest is not None:
            stack.extend(manifest_deps(entry.manifest))
    return [root / safe_name(name) for name in sorted(seen)]


# ---------------------------------------------------------------------------
# The commands: what /pkg can do, each one honest about its refusals
# ---------------------------------------------------------------------------

USAGE_LINES = (
    "usage: /pkg list                 show the published packages of the hub",
    "       /pkg search <text>        filter the catalog by name or kind",
    "       /pkg info <name>          show the manifest of one package",
    "       /pkg install <name>...    download packages and their dependencies",
    "       /pkg remove <name>        delete an installed package",
    "       /pkg status               show what is installed locally",
    "",
    "add --refresh to list, search, info or install to read the catalog",
    "from the hub now instead of the cache",
)


def _print_entry_line(entry: CatalogEntry, installed: Dict[str, Optional[dict]]) -> None:
    """One line of the catalog listing: name, kind, version, installed mark."""
    mark = "  [installed]" if entry.name in installed else ""
    print("  " + entry.name.ljust(30) + entry.kind.ljust(10) + entry.version.ljust(9) + mark)


def _sorted_visible(entries: List[CatalogEntry]) -> List[CatalogEntry]:
    """The enabled entries, grouped by kind in the declared order, then by name."""
    visible = [entry for entry in entries if not entry.disabled]
    return sorted(visible, key=lambda e: (KIND_ORDER.get(e.kind, len(KINDS)), e.name))


def cmd_list(refresh: bool = False) -> int:
    """Lists the catalog: what the hub publishes and what this home has."""
    entries = fetch_catalog(refresh=refresh)
    installed = installed_map()
    visible = _sorted_visible(entries)
    hidden = len(entries) - len(visible)
    if not visible:
        print("lllayer: the catalog carries no visible package", file=sys.stderr)
        return 1
    print("published packages of the " + namespace() + " namespace:")
    for entry in visible:
        _print_entry_line(entry, installed)
    note = ""
    if hidden:
        note += " (" + str(hidden) + " hidden by their publishers)"
    print(str(len(visible)) + " packages" + note)
    return 0


def cmd_search(text: str, refresh: bool = False) -> int:
    """Filters the catalog by a plain substring of the name or the kind."""
    if not text:
        print("lllayer: usage: /pkg search <text>", file=sys.stderr)
        return 2
    needle = text.lower()
    entries = fetch_catalog(refresh=refresh)
    installed = installed_map()
    hits = [entry for entry in _sorted_visible(entries)
            if needle in entry.name.lower() or needle in entry.kind.lower()]
    if not hits:
        print("lllayer: no package matches " + repr(text), file=sys.stderr)
        return 1
    for entry in hits:
        _print_entry_line(entry, installed)
    print(str(len(hits)) + (" match" if len(hits) == 1 else " matches"))
    return 0


def cmd_info(name: str, refresh: bool = False) -> int:
    """Shows the manifest of one package, and whether this home carries it."""
    if not name:
        print("lllayer: usage: /pkg info <name>", file=sys.stderr)
        return 2
    entry = lookup_entry(name, fetch_catalog(refresh=refresh))
    installed = installed_map()
    print("package: " + entry.name)
    print("hub:     " + HUB_BASE + "/datasets/" + namespace() + "/" + entry.name)
    if entry.manifest is None:
        print("manifest: none (" + (entry.error or "unknown reason") + ")")
        return 1
    if entry.disabled:
        print("status:  disabled by its publisher (listed nowhere, install refused)")
    print("version: " + entry.version)
    print("kind:    " + entry.kind)
    deps = manifest_deps(entry.manifest)
    print("deps:    " + (", ".join(deps) if deps else "(none)"))
    if entry.name in installed:
        print("local:   installed at " + str(datasets_root() / entry.name))
    else:
        print("local:   not installed")
    print("manifest:")
    print(json.dumps(entry.manifest, indent=2, sort_keys=True))
    return 0


def cmd_install(names: List[str], refresh: bool = False, no_smoke: bool = False) -> int:
    """Downloads the requested packages and their dependencies, in order."""
    if not names:
        print("lllayer: usage: /pkg install <name>...", file=sys.stderr)
        return 2
    for name in names:
        safe_name(name)
    entries = fetch_catalog(refresh=refresh)
    order = resolve_install_order(names, entries)
    by_name = {entry.name: entry for entry in order}
    root = datasets_root()
    root.mkdir(parents=True, exist_ok=True)
    failures = 0
    for entry in order:
        manifest = entry.manifest
        version = str(manifest.get("version"))
        dest = root / entry.name
        local = read_installed_manifest(dest)
        if local is not None and str(local.get("version")) == version and dest.is_dir():
            print("lllayer: " + entry.name + " " + version + " is already installed, "
                  "keeping it", file=sys.stderr)
            continue
        print("installing " + entry.name + " " + version + " (" + entry.kind + ") ...")
        try:
            count = download_repo(entry.name, dest)
        except PkgError as error:
            print("lllayer: " + str(error), file=sys.stderr)
            failures += 1
            continue
        print("  " + str(count) + " files in " + str(dest))
        if not no_smoke:
            run_smoke(dest, manifest_smoke(manifest),
                      dep_dirs=dependency_folders(manifest_deps(manifest), by_name))
    if failures:
        print("lllayer: " + str(failures) + " package(s) could not be installed",
              file=sys.stderr)
        return 1
    print("done: " + str(len(order)) + " package(s) in place")
    return 0


def cmd_remove(name: str) -> int:
    """Deletes one installed package, and only folders of the datasets root."""
    if not name:
        print("lllayer: usage: /pkg remove <name>", file=sys.stderr)
        return 2
    safe_name(name)
    dest = datasets_root() / name
    if not dest.is_dir():
        print("lllayer: " + name + " is not installed", file=sys.stderr)
        return 1
    shutil.rmtree(dest)
    print("removed " + name)
    return 0


def cmd_status() -> int:
    """Shows what this home carries: the datasets root and every package."""
    root = datasets_root()
    print("lllayer package home:")
    print("  root:     " + str(root))
    print("  namespace: " + namespace())
    installed = installed_map()
    if not installed:
        print("  installed: nothing yet, /pkg install <name> to start")
        return 0
    for name in sorted(installed):
        manifest = installed[name]
        if manifest is None:
            print("  " + name.ljust(30) + "(no manifest)")
            continue
        version = str(manifest.get("version", "?"))
        kind = str(manifest.get("kind", "?"))
        mark = "  [disabled]" if manifest_disabled(manifest) else ""
        print("  " + name.ljust(30) + kind.ljust(10) + version + mark)
    print(str(len(installed)) + " package(s) installed")
    return 0


def main(argv: List[str]) -> int:
    """The command surface of the package manager, as the REPL calls it.

    Every subcommand answers through the same channel: results on standard
    output, refusals on standard error, each prefixed so a session can tell the
    package manager apart from the router.
    """
    if not argv:
        for line in USAGE_LINES:
            print(line)
        return 0
    command = argv[0].lower()
    rest = argv[1:]
    # The optional --refresh flag reads the catalog from the hub now instead
    # of the cache: an update published moments ago is visible at once.
    refresh = "--refresh" in rest
    rest = [token for token in rest if token != "--refresh"]
    try:
        if command == "list":
            return cmd_list(refresh)
        if command == "search":
            return cmd_search(rest[0] if rest else "", refresh)
        if command == "info":
            return cmd_info(rest[0] if rest else "", refresh)
        if command == "install":
            return cmd_install(rest, refresh)
        if command == "remove":
            return cmd_remove(rest[0] if rest else "")
        if command == "status":
            return cmd_status()
    except PkgError as error:
        print("lllayer: " + str(error), file=sys.stderr)
        return 1
    print("lllayer: unknown /pkg subcommand: " + command, file=sys.stderr)
    for line in USAGE_LINES:
        print(line)
    return 2


if __name__ == "__main__":  # pragma: no cover - debugging convenience
    raise SystemExit(main(sys.argv[1:]))