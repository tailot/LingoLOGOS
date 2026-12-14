"""The in-process gateway bridge: capability discovery, shape guards, honest fallback.

The REPL can ask the gateway bundle of a topology a question and show the real
answer of its engines. This module makes that possible without naming a single
bundle: the gateway is found by the capability contract below, the engines are
called through the adapter table the gateway bundle itself declares, and every
verdict comes out of the bundle own mapping function, so an in-process answer and
a subprocess answer carry the same shape.

Discovery
    The topology JSON declares the executables of its instances. The first
    executable is walked up at most ``MAX_ROOT_HOPS`` folders; at every folder,
    every package that lives directly inside it is probed against
    ``GATEWAY_CAPABILITY``. The first package that carries the whole contract is
    the gateway of this topology. When the executable does not resolve from the
    folder of the topology, its parents or the working directory, the walk
    starts from the folder of the topology itself: a published package keeps
    the topology it was written with, and the folder it arrives under can
    carry another name, but its gateway lives next to the topology or above it.

Inline engines
    When inline is on, the engine ask of the bundle is wrapped for the session:
    every ask of the direct path first tries the in-process ways the adapter
    folder offers (the ``pipeline.run`` of a package inside it, the ``solve``
    callable of the adapter tool), in the order the adapter argv suggests, and
    the first outcome that carries the direct shape (a ``final`` dict with a
    ``status``) becomes the verdict through the bundle own ``verdict_of``. A
    candidate that fails, raises or returns a foreign shape is disabled for the
    session and the next one is tried; when none can serve, the bundled
    subprocess ask runs unchanged. The stratum path is never inlined: the strata
    read the sentence with their own readers, and their verdict shape is the
    business of their own bundles.

Trade-offs, stated plainly
    An inline call has no timeout, because there is no program to kill: a hung
    engine hangs the session, and the honest way out is Ctrl+C. The delegation
    chains inside the bundles (a domain asking another domain as a separate
    process) are the design of those bundles and stay exactly as the subprocess
    ask leaves them.
"""

import hashlib
import importlib
import importlib.util
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

#: The capability a bundle package must expose to be the gateway of a topology.
#: Discovery probes these dotted attributes and nothing else: no bundle, no domain
#: and no package is named anywhere in this module.
GATEWAY_CAPABILITY = ("pipeline.run", "agents.run_step", "bridge.ask",
                      "bridge.verdict_of", "bridge.ADAPTERS")

#: How many folders above the executable of a topology the discovery walks, looking
#: for a package that carries the capability. Bounded on purpose: a probe, not a crawl.
MAX_ROOT_HOPS = 4


class GatewayBridgeError(Exception):
    """Discovery found no gateway bundle carrying the capability contract."""


class _NoPath(Exception):
    """One candidate cannot serve this adapter; the message says why."""


def _module_has(folder: Path, pkg_name: str, dotted: str) -> bool:
    """Does the package expose one dotted attribute of the capability contract?

    The folder of the package is made importable first: discovery probes packages
    that live next to each other in the tree, and a bare name is not enough to
    reach them.
    """
    head, _, tail = dotted.partition(".")
    text = str(folder)
    if text not in sys.path:
        sys.path.insert(0, text)
    try:
        module = importlib.import_module(pkg_name + "." + head)
    except ImportError:
        return False
    return hasattr(module, tail)


def _has_gateway_capability(folder: Path, pkg_name: str) -> bool:
    """Does the package carry the whole gateway capability contract?"""
    return all(_module_has(folder, pkg_name, dotted) for dotted in GATEWAY_CAPABILITY)


def _packages_in(folder: Path) -> List[str]:
    """The names of the packages that live directly inside a folder, sorted."""
    names: List[str] = []
    try:
        entries = sorted(folder.iterdir())
    except OSError:
        return names
    for entry in entries:
        if entry.is_dir() and (entry / "__init__.py").is_file():
            names.append(entry.name)
    return names


def _import_from(folder: Path, name: str):
    """Import a package that lives directly inside a folder, making the folder importable."""
    text = str(folder)
    if text not in sys.path:
        sys.path.insert(0, text)
    return importlib.import_module(name)


def _import_tool(path: Path):
    """Import a tool script under a name unique to its path, so same-named tools never collide."""
    digest = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:10]
    name = "lllayer_inline_tool_" + digest
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise _NoPath("the tool %s cannot be loaded" % path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        del sys.modules[name]
        raise
    return module


def _call_parameters(function: Any) -> Dict[str, Any]:
    """The named parameters of a callable, empty when the signature cannot be read."""
    try:
        return dict(inspect.signature(function).parameters)
    except (TypeError, ValueError):
        return {}


def _resolve_folder(topology_path: Path, executable: str) -> Optional[Path]:
    """The folder the executable of a topology lives in, resolving relative paths honestly.

    A relative executable is tried against the folder of the topology, then every
    folder above it, then the working directory: the three places a topology path
    can mean from. Returns None when none of them holds the file or its folder:
    a published package keeps the topology it was written with, and the folder it
    arrives under can carry another name, so the caller anchors the walk at the
    topology folder instead of at a guess.
    """
    candidate = Path(executable)
    if candidate.is_absolute():
        return candidate.parent
    bases = [topology_path.parent] + list(topology_path.parents) + [Path.cwd()]
    for base in bases:
        located = base / candidate
        if located.exists():
            return located.parent
        if located.parent.is_dir():
            return located.parent
    return None


def discover_gateway(topology_path) -> Tuple[Any, Path, List[str]]:
    """Find the gateway package of a topology, by capability and not by name.

    Returns the imported package, the folder it lives in, and the probe report of
    the walk. Raises :class:`GatewayBridgeError` when the topology declares no
    executable or when no package on the walk carries the capability contract.
    The walk starts at the folder of the resolved executable; when the executable
    resolves nowhere, it starts at the folder of the topology itself, so a
    published package whose topology kept the paths of its repository folder is
    still discovered by capability.
    """
    path = Path(topology_path)
    lines: List[str] = []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise GatewayBridgeError("the topology at %s cannot be read: %s" % (path, error))
    executable = ""
    for instance in data.get("instances") or []:
        executable = str((instance or {}).get("executable") or "")
        if executable:
            break
    if not executable:
        raise GatewayBridgeError("the topology at %s declares no executable" % path)
    resolved = _resolve_folder(path, executable)
    if resolved is None:
        # The executable does not sit where the topology writes it: a published
        # package keeps the topology of its repository folder, and the folder it
        # arrives under can carry another name. The folder of the topology is the
        # honest anchor: the gateway of a topology lives next to it or above it.
        start = path.parent.resolve()
        lines.append("gateway discovery: the executable %r does not resolve, the walk starts from the topology folder %s"
                     % (executable, start))
    else:
        start = resolved.resolve()
        lines.append("gateway discovery: the executable %r sits in %s" % (executable, start))
    folders = [start] + list(start.parents)[:MAX_ROOT_HOPS]
    for folder in folders:
        for name in _packages_in(folder):
            if _has_gateway_capability(folder, name):
                lines.append("gateway discovery: the package %r in %s carries the capability"
                             % (name, folder))
                return _import_from(folder, name), folder, lines
            lines.append("gateway discovery: the package %r in %s lacks the capability"
                         % (name, folder))
    raise GatewayBridgeError(
        "no package carrying the gateway capability was found from %s upwards" % start)


class _Candidate:
    """One in-process way to call one adapter, resolved on first use and cached."""

    def __init__(self, label: str, resolve: Callable[[], Callable[[str, str], Dict[str, Any]]]):
        self.label = label
        self._resolve = resolve
        self._call: Optional[Callable[[str, str], Dict[str, Any]]] = None
        self.disabled = False
        self.reason = ""

    def attempt(self, sentence: str, lang: str) -> Optional[Dict[str, Any]]:
        """The outcome dict of this candidate, or None: it cannot serve, and .reason says why."""
        if self.disabled:
            return None
        if self._call is None:
            try:
                self._call = self._resolve()
            except _NoPath as error:
                self.disabled = True
                self.reason = str(error)
                return None
            except Exception as error:
                self.disabled = True
                self.reason = "the import failed: %s: %s" % (type(error).__name__, error)
                return None
        try:
            outcome = self._call(sentence, lang)
        except Exception as error:
            self.disabled = True
            self.reason = "the in-process call raised %s: %s" % (type(error).__name__, error)
            return None
        if not isinstance(outcome, dict):
            self.disabled = True
            self.reason = "the in-process call returned %s, not a dict" % type(outcome).__name__
            return None
        return outcome


def _tool_candidate(folder: Path, tool: Path) -> _Candidate:
    """The adapter tool itself, called in-process when it exposes a solve callable."""

    def resolve() -> Callable[[str, str], Dict[str, Any]]:
        module = _import_tool(tool)
        function = getattr(module, "solve", None)
        if not callable(function):
            raise _NoPath("the tool %s exposes no solve callable" % tool.name)
        parameters = _call_parameters(function)

        def call(sentence: str, lang: str) -> Dict[str, Any]:
            kwargs: Dict[str, Any] = {}
            if "in_process" in parameters:
                kwargs["in_process"] = True
            if "lang" in parameters:
                kwargs["lang"] = lang
            return function(sentence, **kwargs)

        return call

    return _Candidate("the tool solve() of %s" % folder.name, resolve)


def _package_candidate(folder: Path) -> _Candidate:
    """The pipeline.run of the first package inside the adapter folder that exposes one."""

    def resolve() -> Callable[[str, str], Dict[str, Any]]:
        for name in _packages_in(folder):
            try:
                pipeline = _import_from(folder, name + ".pipeline")
            except ImportError:
                continue
            function = getattr(pipeline, "run", None)
            if not callable(function):
                continue
            parameters = _call_parameters(function)

            def call(sentence: str, lang: str,
                     _run: Callable[..., Dict[str, Any]] = function,
                     _params: Dict[str, Any] = parameters) -> Dict[str, Any]:
                kwargs = {"lang": lang} if "lang" in _params else {}
                return _run(sentence, **kwargs)

            return call
        raise _NoPath("no package in %s exposes a pipeline.run" % folder.name)

    return _Candidate("the package pipeline.run of %s" % folder.name, resolve)


class GatewayBridge:
    """The gateway of one topology, called in this process, engines included when they can be.

    Discovery finds the gateway package by capability; the adapter table of the
    bundle says where every engine lives, and the bundle own ``verdict_of`` maps
    every outcome to the verdict shape of the gateway. With inline on, the direct
    asks of the session try the in-process ways first and fall back to the bundled
    subprocess ask whenever none of them can serve; the stratum path and the
    subprocess fallback stay exactly the bundled behaviour.
    """

    def __init__(self, topology_path, inline: bool = True):
        self.topology_path = Path(topology_path)
        self.inline = bool(inline)
        #: The probe and routing report of the session, one line per discovery or routing fact.
        self.report: List[str] = []
        #: The adapter keys answered in-process so far, mapped to the candidate that served.
        self.inlined: Dict[Tuple[str, str], str] = {}
        #: The engine asks that ran the bundled subprocess ask, so the answer printer
        #: can say honestly when a bundle answered without any engine ask at all.
        self.subprocess_asks: int = 0
        self._package: Any = None
        self._root: Optional[Path] = None
        self._bridge: Any = None
        self._pipeline: Any = None
        self._original_ask: Optional[Callable[..., Dict[str, Any]]] = None
        self._routes: Dict[Tuple[str, str], List[_Candidate]] = {}

    @property
    def package_name(self) -> str:
        """The package name of the discovered gateway, empty before :meth:`open`."""
        return "" if self._package is None else str(getattr(self._package, "__name__", ""))

    def open(self) -> "GatewayBridge":
        """Discover the gateway of the topology and, with inline on, wrap the engine ask."""
        if self._package is not None:
            return self
        package, root, lines = discover_gateway(self.topology_path)
        self._package = package
        self._root = root
        self.report.extend(lines)
        self._bridge = importlib.import_module(str(package.__name__) + ".bridge")
        self._pipeline = importlib.import_module(str(package.__name__) + ".pipeline")
        if self.inline:
            self._original_ask = self._bridge.ask
            self._bridge.ask = self._ask
            self.report.append("gateway bridge: the engine asks of this session are wrapped; "
                               "the direct ones try the in-process ways first")
        else:
            self.report.append("gateway bridge: inline is off; every engine ask stays the "
                               "bundled subprocess ask")
        return self

    def close(self) -> None:
        """Undo the ask wrapper of the session, leaving the bundle module untouched."""
        if self._original_ask is not None and self._bridge is not None:
            self._bridge.ask = self._original_ask
        self._original_ask = None

    def run(self, question: str, lang: str = "it", path: str = "direct") -> Dict[str, Any]:
        """One full gateway session in this process: the outcome dict of the bundled pipeline."""
        self.open()
        return self._pipeline.run(question, lang=lang, path=path)

    def _note(self, message: str) -> None:
        """Append one report line, once per distinct message."""
        if message not in self.report:
            self.report.append(message)

    def _route(self, key: Tuple[str, str]) -> List[_Candidate]:
        """The ordered in-process candidates of one adapter, built once from the adapter table."""
        route = self._routes.get(key)
        if route is not None:
            return route
        domain, path_text = key
        route = []
        try:
            entry = self._bridge.adapter(domain, path_text)
        except Exception as error:
            self._note("gateway bridge: no adapter for the domain %r: %s" % (domain, error))
            self._routes[key] = route
            return route
        root = Path(self._bridge.repository_root())
        folder = root / str(entry.get("cwd") or "")
        argv = [str(item) for item in (entry.get("argv") or [])]
        tool = folder / argv[0] if argv else folder
        if tool.is_file() and any("--in-process" in item for item in argv):
            # The bundle itself flags the cheap path of this adapter: the tool first.
            route = [_tool_candidate(folder, tool), _package_candidate(folder)]
        elif tool.is_file():
            # No cheap-path flag in the argv: the package of the folder is the
            # quieter way, and the tool is the second chance when it cannot serve.
            route = [_package_candidate(folder), _tool_candidate(folder, tool)]
        else:
            route = [_package_candidate(folder)]
        self._routes[key] = route
        return route

    def _ask(self, domain: str, path: str, sentence: str, lang: str = "it",
             timeout: Optional[float] = None) -> Dict[str, Any]:
        """The wrapped engine ask: in-process ways first for the direct path, subprocess after.

        The signature mirrors the bundled ask exactly, because the bundle calls it
        that way. Only the direct path is inlined: its verdict shape is the one the
        guard below accepts, and the strata are the business of their own bundles.
        """
        path_text = str(path or "direct")
        if not self.inline or path_text != "direct":
            self.subprocess_asks += 1
            return self._original_ask(domain, path, sentence, lang=lang, timeout=timeout)
        key = (str(domain), path_text)
        started = time.time()
        for candidate in self._route(key):
            outcome = candidate.attempt(sentence, lang)
            if outcome is None:
                continue
            final = outcome.get("final")
            if not isinstance(final, dict) or "status" not in final:
                # A foreign shape is a property of the way, not of the sentence:
                # the candidate cannot ever serve this adapter, so it steps aside.
                candidate.disabled = True
                candidate.reason = "the in-process outcome carries no final.status"
                continue
            verdict = self._bridge.verdict_of(outcome, key[0], path_text, None,
                                              round(time.time() - started, 3))
            if key not in self.inlined:
                self.inlined[key] = candidate.label
                self._note("gateway bridge: %s %s is answered in-process via %s"
                           % (key[0], path_text, candidate.label))
            return verdict
        self._note("gateway bridge: %s %s stays the subprocess ask (%s)"
                   % (key[0], path_text,
                      "; ".join(candidate.label + ": " + (candidate.reason or "no outcome")
                                for candidate in self._routes[key] if candidate.disabled)
                      or "no candidate"))
        self.subprocess_asks += 1
        return self._original_ask(domain, path, sentence, lang=lang, timeout=timeout)