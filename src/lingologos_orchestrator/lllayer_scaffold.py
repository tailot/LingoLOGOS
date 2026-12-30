"""The bundle scaffold: ``lllayer new`` and ``lllayer verify`` in one module.

``lllayer new <name>`` creates a dataset bundle that already works and is
ready to populate: a topology, the gateway capability contract of section 10
of the technical documentation, an adapter tool, a problem corpus and its own
conformance tests. The bundle answers every sentence of its corpus and returns
an honest UNKNOWN for every sentence it does not cover; it never ships a stub
that raises NotImplementedError, because a scaffold that cannot answer is not
a starting point, it is a trap.

Two tiers
    ``--kind engine`` (the default) creates the single-domain bundle of the
    reference engines: one instance in the topology, one adapter, one honest
    refusal for every path that is not ``direct``. ``--kind gateway`` creates
    the multi-instance shape: three instances (intake, solver, arbiter) wired
    in a pipeline, the same contract, the same honest answer function. Both
    tiers are discovered by capability, never by name, and both pass
    ``lllayer verify`` as generated.

``lllayer verify <folder>`` checks a bundle against the real contract, not
against a copy of it: discovery runs through the same ``gateway_bridge`` the
REPL uses, the verdict shape guard reads the keys of section 10.5, and the
golden equivalence compares the in-process verdict with the subprocess verdict
of the bundle itself. Every check prints one line; the exit code is 0 only
when every line passed.

Provenance
    The two sample corpus entries are written by this generator, so the
    provenance rule of the repository (AGENTS.md section 6) is satisfied on
    day one and the README of the bundle says so in one line.
"""

import argparse
import ast
import importlib
import json
import keyword
import os
import stat
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .gateway_bridge import GatewayBridge, GatewayBridgeError, discover_gateway
from .schema import TopologyConfig

#: The contract version stamped in every generated manifest, so a bundle can
#: say which revision of the gateway contract it was generated against.
CONTRACT_VERSION = "gateway-v1"

#: The versions of the package this scaffold writes into the manifest.
SCAFFOLD_VERSION = "0.1.0"

#: The kinds ``lllayer new`` accepts.
KINDS = ("engine", "gateway")

#: The instance ids of the ``gateway`` tier, in pipeline order.
GATEWAY_ROLES = ("intake", "solver", "arbiter")

#: The keys every verdict of section 10.5 carries. The shape guard of
#: ``lllayer verify`` compares the output of ``bridge.verdict_of`` against it.
VERDICT_KEYS = {"domain", "path", "status", "assurance", "answer", "answer_text",
                "problem", "reasons", "states", "detected", "exit", "seconds",
                "note", "stratum_state", "ceiling"}

#: The manifest kinds the package manager accepts.
MANIFEST_KINDS = ("engine", "stratum", "topology", "corpus")


class ScaffoldError(Exception):
    """A request the scaffold refuses: a bad name, a non-empty destination."""


# ---------------------------------------------------------------------------
# Name validation and bundle creation
# ---------------------------------------------------------------------------
def validate_name(name: str) -> None:
    """Refuse every name that cannot become a package: the check is total, up front.

    The bundle name is the package name of the generated bundle, so it must be
    a plain Python identifier: no keyword, no standard library module (a
    bundle named ``json`` would shadow the real one on every sys.path that
    carries the bundle root).
    """
    if not name or not name.isidentifier():
        raise ScaffoldError(
            "the name %r is not a plain Python identifier: use letters, digits and "
            "underscores, starting with a letter or an underscore" % name)
    if keyword.iskeyword(name):
        raise ScaffoldError("the name %r is a Python keyword" % name)
    stdlib = getattr(sys, "stdlib_module_names", frozenset())
    if name in stdlib:
        raise ScaffoldError("the name %r is a standard library module and would shadow it" % name)


def _topology(name: str, kind: str) -> Dict[str, Any]:
    """The topology JSON of the bundle: one instance for the engine tier, three for the gateway."""
    executable = name + "/agents/" + name + "_agent"
    if kind == "gateway":
        instances = [{"id": role, "executable": executable, "role": role}
                     for role in GATEWAY_ROLES]
        routing = [
            {"from": "intake", "to": ["solver"]},
            {"from": "solver", "to": ["arbiter"]},
            {"from": "arbiter", "to": []},
        ]
        max_turns = len(GATEWAY_ROLES)
    else:
        instances = [{"id": name, "executable": executable, "role": name}]
        routing = [{"from": name, "to": []}]
        max_turns = 1
    return {
        "$schema": "https://lingologos.spec/schemas/topology-v1.json",
        "sessionId": "lingologos-" + name + "-01",
        "maxTurns": max_turns,
        "terminationCondition": "FIXED_PIPELINE",
        "instances": instances,
        "routingMatrix": routing,
    }


def _manifest(name: str, kind: str) -> Dict[str, Any]:
    """The ``lingologos-pkg.json`` of the bundle: both tiers are engines that serve asks."""
    return {
        "name": "lingologos-" + name,
        "version": SCAFFOLD_VERSION,
        "kind": "engine",
        "contract": CONTRACT_VERSION,
        "entry": name + ".pipeline.run",
        "deps": [],
        "smoke": ['{python} -c "import ' + name + '"'],
    }


#: The two sample entries of the generated corpus. They are written by this
#: generator, which is the provenance the README of the bundle states.
SAMPLE_CORPUS = (
    {"id": "sample-1", "problem": "hello", "answer": "hi there",
     "provenance": "template entry written by lllayer new; replace it"},
    {"id": "sample-2", "problem": "what can you do",
     "answer": "I answer the sentences listed in problems/corpus.jsonl",
     "provenance": "template entry written by lllayer new; replace it"},
)


def create_bundle(dest, name: str, kind: str = "engine") -> Path:
    """Create the bundle folder at ``dest`` and return it. Refuses to overwrite."""
    validate_name(name)
    if kind not in KINDS:
        raise ScaffoldError("unknown kind %r: the tiers are engine and gateway" % kind)
    dest = Path(dest)
    if dest.exists() and any(dest.iterdir()):
        raise ScaffoldError("refusing to overwrite the non-empty folder " + str(dest.resolve()))
    dest.mkdir(parents=True, exist_ok=True)
    files = {
        "topology.json": json.dumps(_topology(name, kind), indent=2) + "\n",
        "lingologos-pkg.json": json.dumps(_manifest(name, kind), indent=2) + "\n",
        "README.md": _render(TPL_README, name, kind),
        "requirements.txt": (
            "# This bundle has no third-party dependency.\n"
            "# The conformance tests in tests/ use pytest, which a LingoLOGOS\n"
            "# checkout already carries.\n"),
        ".gitignore": "__pycache__/\n*.pyc\n",
        "agents/" + name + "_agent": _render(TPL_AGENT, name, kind),
        name + "/__init__.py": _render(TPL_INIT, name, kind),
        name + "/pipeline.py": _render(TPL_PIPELINE, name, kind),
        name + "/agents.py": _render(TPL_AGENTS, name, kind),
        name + "/bridge.py": _render(TPL_BRIDGE, name, kind),
        name + "/corpus.py": _render(TPL_CORPUS, name, kind),
        "tools/" + name + "_tool.py": _render(TPL_TOOL, name, kind),
        "problems/corpus.jsonl": "".join(json.dumps(entry) + "\n" for entry in SAMPLE_CORPUS),
        "tests/test_conformance.py": _render(TPL_CONFORMANCE, name, kind),
    }
    for relative, text in files.items():
        path = dest / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    agent = dest / "agents" / (name + "_agent")
    if os.name != "nt":
        agent.chmod(agent.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return dest


# ---------------------------------------------------------------------------
# The verification of a bundle against the real contract
# ---------------------------------------------------------------------------
def _first_corpus_problem(folder: Path) -> str:
    """The first problem of the corpus of the bundle, or a neutral probe sentence."""
    path = folder / "problems" / "corpus.jsonl"
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            if isinstance(entry, dict) and entry.get("problem"):
                return str(entry["problem"])
    except (OSError, ValueError):
        pass
    return "verify probe sentence"


def verify_bundle(folder) -> Tuple[bool, List[str]]:
    """Check a bundle folder against the gateway contract; return (all passed, lines).

    The checks run against the real ``gateway_bridge`` of this package, never
    against a copy of the contract: discovery is the same walk the REPL runs,
    and the golden equivalence compares the in-process verdict of the bundle
    with its own subprocess verdict. Every check appends one PASS or FAIL line.
    """
    folder = Path(folder)
    lines: List[str] = []
    failures: List[str] = []

    def record(passed: bool, text: str) -> None:
        lines.append(("PASS  " if passed else "FAIL  ") + text)
        if not passed:
            failures.append(text)

    # 1. The layout: the two artifacts every bundle carries at its root.
    topology_path = folder / "topology.json"
    manifest_path = folder / "lingologos-pkg.json"
    record(topology_path.is_file(), "layout: topology.json is present")
    record(manifest_path.is_file(), "layout: lingologos-pkg.json is present")
    if failures:
        return False, lines

    # 2. The manifest: the fields the package manager reads.
    manifest: Any = None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        record(False, "manifest: it is not valid JSON: %s" % error)
    if isinstance(manifest, dict):
        missing = [key for key in ("name", "version", "kind") if not manifest.get(key)]
        record(not missing,
               "manifest: name, version and kind are present"
               + ("" if not missing else " (missing: " + ", ".join(missing) + ")"))
        record(manifest.get("kind") in MANIFEST_KINDS,
               "manifest: kind %r is one of %s" % (manifest.get("kind"), ", ".join(MANIFEST_KINDS)))

    # 3. The house rule: every source file is ASCII and parses.
    sources = sorted(folder.rglob("*.py"))
    agent_dir = folder / "agents"
    if agent_dir.is_dir():
        sources.extend(sorted(p for p in agent_dir.iterdir() if p.is_file() and p.suffix == ""))
    bad_ascii: List[str] = []
    bad_syntax: List[str] = []
    for path in sources:
        try:
            text = path.read_bytes().decode("ascii")
        except UnicodeDecodeError:
            bad_ascii.append(str(path.relative_to(folder)))
            continue
        try:
            ast.parse(text)
        except SyntaxError as error:
            bad_syntax.append("%s (%s)" % (path.relative_to(folder), error))
    record(not bad_ascii, "house: every source file is ASCII"
           + ("" if not bad_ascii else " (offenders: " + ", ".join(bad_ascii) + ")"))
    record(not bad_syntax, "house: every source file parses"
           + ("" if not bad_syntax else " (offenders: " + "; ".join(bad_syntax) + ")"))

    # 4. The topology: the schema of the orchestrator accepts it.
    try:
        TopologyConfig.from_dict(json.loads(topology_path.read_text(encoding="utf-8")))
        record(True, "topology: the schema of the orchestrator accepts it")
    except Exception as error:
        record(False, "topology: " + str(error))
        return False, lines

    # 5. Discovery: the same capability walk the REPL runs finds the package.
    try:
        package, _root, _report = discover_gateway(topology_path)
        record(True, "discovery: the package %r carries the capability contract"
               % getattr(package, "__name__", "?"))
    except GatewayBridgeError as error:
        record(False, "discovery: " + str(error))
        return False, lines

    bridge = importlib.import_module(str(package.__name__) + ".bridge")
    domain = sorted(bridge.ADAPTERS)[0]

    # 6. The shape guard: verdict_of covers the keys of section 10.5.
    probe_outcome = {"final": {"status": "VERIFIED", "assurance": 3, "answer": "x",
                               "answer_text": "x", "problem": "p", "reasons": []}}
    try:
        verdict = bridge.verdict_of(probe_outcome, domain, "direct", 0, 0.0)
        record(set(verdict) == VERDICT_KEYS,
               "shape: verdict_of covers the keys of section 10.5"
               + ("" if set(verdict) == VERDICT_KEYS
                  else " (differs: " + ", ".join(sorted(set(verdict) ^ VERDICT_KEYS)) + ")"))
    except Exception as error:
        record(False, "shape: verdict_of raised %s: %s" % (type(error).__name__, error))

    # 7. The golden equivalence: one sentence, one verdict, two ways.
    probe = _first_corpus_problem(folder)
    try:
        session = GatewayBridge(topology_path)
        session.open()
        try:
            inline = session._ask(domain, "direct", probe)
            subprocess_verdict = session._original_ask(domain, "direct", probe)
        finally:
            session.close()
        same = all(inline[key] == subprocess_verdict[key]
                   for key in ("status", "assurance", "answer_text", "problem"))
        record(same, "equivalence: the in-process and the subprocess verdict agree (%s)"
               % inline.get("status"))
    except Exception as error:
        record(False, "equivalence: %s: %s" % (type(error).__name__, error))

    # 8. The pipeline: run returns an outcome whose final carries a status.
    try:
        pipeline = importlib.import_module(str(package.__name__) + ".pipeline")
        outcome = pipeline.run(probe)
        final = outcome.get("final") if isinstance(outcome, dict) else None
        record(isinstance(final, dict) and "status" in final,
               "pipeline: run returns an outcome with a final verdict")
    except Exception as error:
        record(False, "pipeline: %s: %s" % (type(error).__name__, error))

    return not failures, lines


# ---------------------------------------------------------------------------
# The CLI commands
# ---------------------------------------------------------------------------
def _cmd_new(args: argparse.Namespace) -> int:
    dest = Path(args.dest) if args.dest else Path("datasets") / args.name
    try:
        folder = create_bundle(dest, args.name, args.kind)
    except ScaffoldError as error:
        print("lllayer new: " + str(error), file=sys.stderr)
        return 2
    root = folder.resolve()
    print("lllayer new: created the %s bundle at %s" % (args.kind, root))
    print("  populate : %s" % (root / "problems" / "corpus.jsonl"))
    print("  check    : lllayer verify %s" % root)
    print("  ask      : lllayer --topology-config %s" % (root / "topology.json"))
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    folder = Path(args.folder)
    if not folder.is_dir():
        print("lllayer verify: no such folder: " + str(folder), file=sys.stderr)
        return 2
    passed, lines = verify_bundle(folder)
    for line in lines:
        print(line)
    total = len(lines)
    good = sum(1 for line in lines if line.startswith("PASS"))
    print("lllayer verify: %d of %d checks passed" % (good, total))
    return 0 if passed else 1


def scaffold_main(argv: List[str]) -> int:
    """The entry point of the scaffold commands: ``lllayer new`` and ``lllayer verify``."""
    parser = argparse.ArgumentParser(
        prog="lllayer",
        description="Create and check LingoLOGOS dataset bundles (the gateway contract of section 10).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="scaffold_command", required=True)
    new = sub.add_parser(
        "new",
        help="create a dataset bundle that already works and is ready to populate",
        description=(
            "Create a bundle folder with the gateway capability contract, an adapter tool, "
            "a problem corpus and conformance tests. The bundle answers its corpus and "
            "refuses honestly everything else."),
    )
    new.add_argument("name", help="the bundle name: a plain Python identifier (it becomes the package name)")
    new.add_argument("--kind", choices=KINDS, default="engine",
                     help="engine: one instance, one adapter (default); gateway: three instances wired in a pipeline")
    new.add_argument("--dest", default=None,
                     help="where to create the bundle folder (default: datasets/NAME under the working directory)")
    verify = sub.add_parser(
        "verify",
        help="check a bundle against the real gateway capability contract",
        description=(
            "Run the layout, house, schema, discovery, shape, equivalence and pipeline "
            "checks of a bundle folder. The exit code is 0 only when every check passed."))
    verify.add_argument("folder", help="the bundle folder to check")
    args = parser.parse_args(argv)
    if args.scaffold_command == "new":
        return _cmd_new(args)
    return _cmd_verify(args)


# ---------------------------------------------------------------------------
# The templates: every token is @NAME@, @NAME_UPPER@, @KIND@ or @STEPS@
# ---------------------------------------------------------------------------
def _render(template: str, name: str, kind: str) -> str:
    """Fill the tokens of one template: the generated sources are pure text, never format strings."""
    steps = GATEWAY_ROLES if kind == "gateway" else (name,)
    return (template
            .replace("@NAME@", name)
            .replace("@NAME_UPPER@", name.upper())
            .replace("@KIND@", kind)
            .replace("@STEPS@", repr(steps)))


TPL_INIT = '''"""The @NAME@ bundle package: a standalone LingoLOGOS gateway (section 10 contract)."""
'''

TPL_PIPELINE = '''"""In-process execution of the @NAME@ topology: the honest answer path of this bundle.

``run`` is the first half of the gateway capability contract (section 10.4 of
the technical documentation): the lllayer bridge calls it in process when it
can, and the outcome it returns carries the verdict shape of section 10.5
under ``final``. The subprocess way (the adapter tool) computes the very same
verdict from the very same corpus, so an in-process answer and a subprocess
answer always agree.
"""

from typing import Any, Dict

from . import agents


def run(question: str, lang: str = "it", path: str = "direct") -> Dict[str, Any]:
    """One question in, one outcome dict out: ``final`` carries the verdict."""
    verdict = agents.answer(question, lang, path)
    return {
        "question": str(question),
        "lang": lang,
        "path": path,
        "final": verdict,
        "reply": _reply(verdict),
        "dossier": {},
        "records": [],
        "turns": 1,
    }


def _reply(verdict: Dict[str, Any]) -> str:
    """The one line the REPL shows: the answer, or the gap named."""
    if verdict.get("status") == "VERIFIED":
        return str(verdict.get("answer_text") or "")
    reasons = "; ".join(str(item) for item in (verdict.get("reasons") or []))
    return "UNKNOWN: " + (reasons or "no reason given")
'''

TPL_AGENTS = '''"""The agents of the @NAME@ bundle: one honest answer function, and the node steps.

``answer`` is the decision rule of this bundle and nothing else: an exact
match in the problem corpus, or an UNKNOWN verdict that names the gap. The
bundle never guesses and never dresses an UNKNOWN up as an answer.

``run_step`` is the node half of the gateway capability contract (section 10.4
of the technical documentation): the topology starts the node executable once
per turn, the executable reads one incoming envelope on stdin and ships one
outgoing envelope on stdout through this function.
"""

from typing import Any, Dict

from . import corpus

#: The roles the topology of this bundle declares, in pipeline order.
STEPS = @STEPS@


def answer(sentence: str, lang: str = "it", path: str = "direct") -> Dict[str, Any]:
    """One honest verdict dict for one sentence: the corpus lookup, or the gap named.

    This bundle declares only the direct path. The corpus is the data of the
    bundle and is not translated: ``lang`` is accepted and recorded, and never
    changes the computation of a corpus bundle.
    """
    if path != "direct":
        return _unknown("this bundle declares only the direct path; declare an adapter "
                        "for %r in bridge.py and ship a tool for it before asking another path"
                        % path)
    entry = corpus.lookup(sentence)
    if entry is None:
        return _unknown("the sentence is not in problems/corpus.jsonl yet; add an entry "
                        "with this exact problem text and the bundle will answer it")
    return {
        "status": "VERIFIED",
        "assurance": 3,
        "answer": entry.get("answer"),
        "answer_text": str(entry.get("answer") or ""),
        "problem": str(sentence),
        "reasons": ["exact match in problems/corpus.jsonl"],
        "detected": False,
    }


def _unknown(reason: str) -> Dict[str, Any]:
    """The honest verdict of a sentence the corpus does not cover."""
    return {"status": "UNKNOWN", "assurance": 0, "answer": None, "answer_text": "",
            "problem": "", "reasons": [reason], "detected": False}


def run_step(role: str, incoming: Dict[str, Any], node_id: str) -> Dict[str, Any]:
    """One turn of the topology: read the incoming envelope, answer, ship the outgoing one.

    Every role runs the same honest step: the sentence travels in
    ``payload.naturalLanguage`` and the verdict of this bundle travels in
    ``payload.verdict``. A role that should behave differently is the first
    place to extend, and the extension belongs to the dataset author.
    """
    incoming = incoming if isinstance(incoming, dict) else {}
    payload = incoming.get("payload") if isinstance(incoming.get("payload"), dict) else {}
    sentence = str(payload.get("naturalLanguage") or "")
    verdict = answer(sentence, str(incoming.get("lang") or "it"))
    turn = int(incoming.get("turn") or 0) + 1
    return {
        "sender": role,
        "turn": turn,
        "volatileState": {"internalTimeTick": turn},
        "payload": {"naturalLanguage": sentence, "verdict": verdict},
    }
'''

TPL_BRIDGE = '''"""The gateway bridge of the @NAME@ bundle: one adapter, one verdict shape.

This module is the gateway half of the capability contract of section 10 of
the technical documentation: ``ADAPTERS`` names the engine of this bundle,
``ask`` calls it as a program and returns one verdict dictionary,
``verdict_of`` maps the engine outcome to the verdict shape the REPL shows.
Together with ``pipeline.run`` and ``agents.run_step`` it makes this dataset
a standalone gateway: the lllayer REPL finds it by capability, without any
name hardcoded in the orchestrator.

The adapter is self-relative
    The adapter points at a tool that ships inside the dataset itself
    (``tools/@NAME@_tool.py``), so ``repository_root()`` is the root of this
    bundle and not of the repository: the bundle works inside the repository
    and in a standalone clone alike. ``LINGOLOGOS_@NAME_UPPER@_ROOT``
    overrides it for a copy placed elsewhere.

The exit codes of the adapter mean the same thing as in the reference bundles,
and none of them means "the answer is wrong":

    0   a verdict with positive assurance (the corpus covers the sentence)
    2   an honest UNKNOWN verdict (the corpus does not cover it yet)
    1   a usage error or a crash: no verdict

A timeout, an unparseable stdout or a missing tool is recorded as ``ERROR``.
"""

import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

#: Seconds one adapter may take. The tool of this bundle answers from its own
#: corpus, so an ask that needs longer is an answer the bundle does not promise.
TIMEOUT = 30

#: The adapter table of this bundle: one domain, one path, one tool. ``cwd`` is
#: relative to ``repository_root()`` (the root of this bundle), so the entry
#: points at a file that ships with the dataset.
ADAPTERS: Dict[str, Dict[str, Dict[str, Any]]] = {
    "@NAME@": {
        "direct": {"cwd": ".", "argv": ["tools/@NAME@_tool.py", "--json"]},
    },
}

#: The highest assurance this bundle prints on a corpus match. It is a claim
#: about this bundle only; raise it together with the decision rule, never alone.
ENGINE_CEILING = {("@NAME@", "direct"): 3}

#: The status words this bundle knows. Anything else is reported as UNKNOWN
#: rather than dressed up as a status.
STATUS_WORDS = ("VERIFIED", "UNKNOWN")

DOMAINS = ("@NAME@",)
PATHS = ("direct",)


class BridgeError(Exception):
    """Raised for a call this bundle cannot make at all: unknown domain, unknown path."""


def bundle_root() -> str:
    """The root of this dataset folder, the place ``tools/@NAME@_tool.py`` lives next to.

    ``LINGOLOGOS_@NAME_UPPER@_ROOT`` overrides it for a standalone copy placed
    elsewhere, so the tool ships with the dataset and both the repository copy
    and a published clone find their engine.
    """
    override = os.environ.get("LINGOLOGOS_@NAME_UPPER@_ROOT")
    if override:
        return os.path.abspath(override)
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(here)


#: The bridge module of the orchestrator looks this function up by the name the
#: reference bundles use; it answers with the root of this bundle.
repository_root = bundle_root


def adapter(domain: str, path: str) -> Dict[str, Any]:
    """The adapter entry of one domain and one path."""
    if domain not in ADAPTERS:
        raise BridgeError("no engine is registered for the domain %r" % domain)
    if path not in ADAPTERS[domain]:
        raise BridgeError("no adapter %r for the domain %r" % (path, domain))
    return dict(ADAPTERS[domain][path])


def installed(domain: str, path: str) -> bool:
    """Is the program of this adapter actually on disk?"""
    entry = adapter(domain, path)
    return os.path.exists(os.path.join(bundle_root(), entry["cwd"], entry["argv"][0]))


def command(domain: str, path: str, sentence: str, lang: str = "it") -> List[str]:
    """The full command line of one adapter call, as a list of arguments.

    The corpus of this bundle is not translated, so the tool takes no language
    flag: it is asked about the sentence itself.
    """
    entry = adapter(domain, path)
    return [sys.executable] + list(entry["argv"]) + [str(sentence)]


def unavailable(domain: str, path: str, note: str) -> Dict[str, Any]:
    """The verdict of an adapter that could not be called at all."""
    return {"domain": domain, "path": path, "status": "ERROR", "assurance": 0,
            "answer": None, "answer_text": "", "problem": "", "reasons": [], "states": {},
            "detected": False, "exit": None, "seconds": 0.0, "note": note,
            "stratum_state": "", "ceiling": ENGINE_CEILING.get((domain, path), 0)}


def ask(domain: str, path: str, sentence: str, lang: str = "it",
        timeout: Optional[float] = None) -> Dict[str, Any]:
    """Ask the tool of this bundle about one sentence as a program, and return one verdict.

    The verdict never carries an assurance this bundle has not printed:
    ``assurance`` is the number the tool printed, and ``ceiling`` is the bound
    of the adapter kept next to it.
    """
    entry = adapter(domain, path)
    folder = os.path.join(bundle_root(), entry["cwd"])
    program = os.path.join(folder, entry["argv"][0])
    if not os.path.exists(program):
        return unavailable(domain, path, "the tool of this bundle is not installed here")
    argv = command(domain, path, sentence, lang)
    env = dict(os.environ, PYTHONUTF8="1")
    limit = timeout or TIMEOUT
    started = time.time()
    try:
        proc = subprocess.run(argv, cwd=folder, env=env, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=limit)
    except subprocess.TimeoutExpired:
        return unavailable(domain, path, "the tool did not answer within %s seconds" % limit)
    except OSError as error:  # the program could not be started at all
        return unavailable(domain, path, "the tool could not be started: %s" % error)
    seconds = round(time.time() - started, 3)
    try:
        outcome = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError:
        return unavailable(domain, path,
                           "the tool did not print a machine readable verdict (exit %s)"
                           % proc.returncode)
    if not isinstance(outcome, dict) or not isinstance(outcome.get("final"), dict):
        return unavailable(domain, path, "the tool printed an outcome with no final verdict")
    return verdict_of(outcome, domain, path, proc.returncode, seconds)


def _level(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def verdict_of(outcome: Dict[str, Any], domain: str, path: str, code: Optional[int],
               seconds: float) -> Dict[str, Any]:
    """Map the outcome of the tool to the verdict shape of section 10.5.

    ``code`` is ``None`` for an outcome that ran in process and has no exit
    code, and the integer exit code of the subprocess ask otherwise; the
    mapping never depends on it beyond carrying it through, because the verdict
    is keyed on ``final.status`` and never on the exit code alone.
    """
    final = outcome.get("final") if isinstance(outcome, dict) else None
    if not isinstance(final, dict):
        final = {}
    status = str(final.get("status") or "UNKNOWN")
    if status not in STATUS_WORDS:
        status = "UNKNOWN"
    return {
        "domain": domain,
        "path": path,
        "status": status,
        "assurance": _level(final.get("assurance")),
        "answer": final.get("answer"),
        "answer_text": str(final.get("answer_text") or ""),
        "problem": str(final.get("problem") or ""),
        "reasons": [str(item) for item in (final.get("reasons") or [])],
        "states": {},
        "detected": bool(final.get("detected")),
        "exit": code,
        "seconds": seconds,
        "note": "",
        "stratum_state": "",
        "ceiling": ENGINE_CEILING.get((domain, path), 0),
    }
'''

TPL_CORPUS = '''"""The problem corpus of the @NAME@ bundle: JSON Lines, one entry per line.

Every line is a JSON object with at least a ``problem`` and an ``answer``.
The provenance rule of the repository (AGENTS.md section 6) applies to every
entry: hand-written, generated by a tool of this bundle, or public domain,
and the README of this folder states it in one line.
"""

import json
import os
import re
from typing import Any, Dict, List, Optional

#: The environment variable that points the bundle at another corpus file,
#: for tests and for isolated sessions.
CORPUS_ENV = "LINGOLOGOS_@NAME_UPPER@_CORPUS"


def corpus_path() -> str:
    """The corpus file of this bundle: problems/corpus.jsonl next to the package."""
    override = os.environ.get(CORPUS_ENV)
    if override:
        return override
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, "problems", "corpus.jsonl")


def normalize(text: Any) -> str:
    """The matching form of a sentence: casefolded, whitespace folded, trimmed."""
    return re.sub(r"\\s+", " ", str(text or "")).strip().casefold()


def load(path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Read the corpus: a blank or broken line is skipped, never fatal."""
    target = path or corpus_path()
    entries: List[Dict[str, Any]] = []
    try:
        with open(target, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(entry, dict):
                    entries.append(entry)
    except OSError:
        return []
    return entries


def lookup(sentence: Any) -> Optional[Dict[str, Any]]:
    """The entry whose problem matches the sentence, or None: an honest miss."""
    target = normalize(sentence)
    if not target:
        return None
    for entry in load():
        if normalize(entry.get("problem")) == target:
            return entry
    return None
'''

TPL_TOOL = '''#!/usr/bin/env python3
"""Answer one sentence of the @NAME@ bundle from its own corpus.

    python tools/@NAME@_tool.py "the sentence"
    python tools/@NAME@_tool.py --json "the sentence"

This is the adapter of the bundle: ``bridge.ask`` runs it as a program and
``solve`` is the same computation in process. Exit codes: 0 a VERIFIED
verdict, 2 an honest UNKNOWN (the corpus does not cover the sentence yet),
1 a usage error or a crash. None of them means "the answer is wrong".
"""

import argparse
import json
import os
import sys
from typing import Any, Dict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from @NAME@ import agents  # noqa: E402


def solve(problem: str, in_process: bool = False, lang: str = "it") -> Dict[str, Any]:
    """The in-process way of the adapter: the outcome the subprocess prints."""
    return {"final": agents.answer(problem, lang), "records": []}


def _describe(outcome: Dict[str, Any]) -> str:
    final = outcome["final"]
    lines = ["Status  : %s (assurance level %d)" % (final.get("status"), final.get("assurance", 0))]
    if final.get("answer_text"):
        lines.append("Answer  : %s" % final["answer_text"])
    if final.get("reasons"):
        lines.append("Notes   : %s" % "; ".join(str(item) for item in final["reasons"]))
    return "\\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("problem", nargs="?", help="the sentence to answer")
    parser.add_argument("--json", action="store_true", help="print the machine readable outcome")
    args = parser.parse_args()
    if not args.problem:
        parser.error("a problem is required")
    outcome = solve(args.problem)
    if args.json:
        print(json.dumps(outcome))
    else:
        print(_describe(outcome))
    return 0 if outcome["final"].get("status") == "VERIFIED" else 2


if __name__ == "__main__":
    sys.exit(main())
'''

TPL_AGENT = '''#!/usr/bin/env python3
"""Node executable of the @NAME@ topology.

The orchestrator starts this program once per turn, writes the incoming envelope
as JSON on stdin and reads the outgoing envelope from stdout. The behaviour is
selected by --role, which the topology sets to the node id. Extra arguments added
by the orchestrator are accepted and ignored.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from @NAME@ import agents  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="@NAME@ topology node")
    parser.add_argument("--role", required=True, choices=agents.STEPS)
    parser.add_argument("--node-id", default=None)
    args, _ignored = parser.parse_known_args()
    incoming = json.loads(sys.stdin.read())
    outgoing = agents.run_step(args.role, incoming, args.node_id or args.role)
    sys.stdout.write(json.dumps(outgoing))
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''

TPL_CONFORMANCE = '''"""Conformance tests of the @NAME@ bundle: the contract, the shape, the equivalence.

Run them with pytest, from anywhere:

    python -m pytest tests/ -v

The tests that need the lllayer orchestrator (discovery, inline equivalence)
skip themselves when the orchestrator is not importable, so the bundle keeps
its own tests working in a standalone clone.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _parent in ROOT.parents:
    _candidate = _parent / "src"
    if (_candidate / "lingologos_orchestrator").is_dir():
        if str(_candidate) not in sys.path:
            sys.path.insert(0, str(_candidate))
        break

from @NAME@ import agents, bridge, corpus, pipeline  # noqa: E402

TOPOLOGY = ROOT / "topology.json"

try:
    from lingologos_orchestrator.gateway_bridge import GATEWAY_CAPABILITY, GatewayBridge
    HAVE_ORCHESTRATOR = True
except ImportError:
    HAVE_ORCHESTRATOR = False

#: The contract, spelled locally so the tests run in a standalone clone too.
CAPABILITY = GATEWAY_CAPABILITY if HAVE_ORCHESTRATOR else (
    "pipeline.run", "agents.run_step", "bridge.ask", "bridge.verdict_of", "bridge.ADAPTERS")

#: The keys of the verdict shape of section 10.5 of the technical documentation.
VERDICT_KEYS = {"domain", "path", "status", "assurance", "answer", "answer_text",
                "problem", "reasons", "states", "detected", "exit", "seconds",
                "note", "stratum_state", "ceiling"}

MODULES = {"pipeline": pipeline, "agents": agents, "bridge": bridge}


def _first_corpus_problem():
    entries = corpus.load()
    return str(entries[0]["problem"]) if entries else "a sentence not in the corpus"


def test_capability_contract():
    for dotted in CAPABILITY:
        head, _, tail = dotted.partition(".")
        assert hasattr(MODULES[head], tail), dotted


def test_topology_is_valid_and_declares_the_agent():
    data = json.loads(TOPOLOGY.read_text(encoding="utf-8"))
    assert data["instances"], "the topology declares no instance"
    for instance in data["instances"]:
        assert instance["executable"].endswith("agents/@NAME@_agent")


def test_corpus_match_is_verified_and_a_miss_is_honest():
    problem = _first_corpus_problem()
    verdict = agents.answer(problem)
    assert verdict["status"] == "VERIFIED"
    assert verdict["assurance"] > 0
    miss = agents.answer("definitely not in the corpus")
    assert miss["status"] == "UNKNOWN"
    assert miss["reasons"]


def test_other_paths_are_refused_honestly():
    verdict = agents.answer("anything", path="stratum")
    assert verdict["status"] == "UNKNOWN"
    assert verdict["assurance"] == 0


def test_verdict_shape_of_section_10_5():
    outcome = {"final": {"status": "VERIFIED", "assurance": 3, "answer": "x",
                         "answer_text": "x", "problem": "p", "reasons": []}}
    verdict = bridge.verdict_of(outcome, "@NAME@", "direct", 0, 0.0)
    assert set(verdict) == VERDICT_KEYS
    assert verdict["status"] == "VERIFIED"


def test_pipeline_outcome_carries_the_final_verdict():
    outcome = pipeline.run(_first_corpus_problem())
    assert isinstance(outcome["final"], dict)
    assert "status" in outcome["final"]


@pytest.mark.skipif(not HAVE_ORCHESTRATOR,
                    reason="the lllayer orchestrator is not importable here")
def test_discovery_and_golden_equivalence():
    session = GatewayBridge(TOPOLOGY)
    session.open()
    try:
        sentence = _first_corpus_problem()
        domain = sorted(bridge.ADAPTERS)[0]
        inline = session._ask(domain, "direct", sentence)
        subprocess_verdict = session._original_ask(domain, "direct", sentence)
        for key in ("status", "assurance", "answer_text", "problem"):
            assert inline[key] == subprocess_verdict[key], key
    finally:
        session.close()
'''

TPL_README = '''# @NAME@ — a LingoLOGOS dataset bundle

Generated by `lllayer new @NAME@ --kind @KIND@` (contract @CONTRACT@). The
bundle is a standalone gateway in the sense of section 10 of the technical
documentation of the LingoLOGOS repository: it carries the capability
contract, so the lllayer REPL finds it by capability and never by name.

## What works right now

- `lllayer verify .` passes on the folder as generated.
- The engine answers every sentence that is in `problems/corpus.jsonl` and
  returns an honest UNKNOWN for every sentence that is not.
- The in-process way and the subprocess way agree on every verdict.

## Populate it

1. Edit `problems/corpus.jsonl`: one JSON object per line, at least
   `{"problem": "...", "answer": "..."}`. Replace the two sample entries,
   whose provenance is the generator itself.
2. Keep the provenance rule (AGENTS.md section 6 of the repository): every
   entry is hand-written, generated by a tool of this bundle, or public
   domain, and this README states it in one line.
3. Re-run `lllayer verify .` after every change.

## Ask it

    lllayer --topology-config topology.json          # interactive REPL, /ask
    python tools/@NAME@_tool.py "a corpus sentence"  # the engine directly
    python -m pytest tests/ -v                       # the conformance tests

## Layout

| Path | Role |
| --- | --- |
| `topology.json` | the declared instances of this bundle |
| `lingologos-pkg.json` | the package manifest (name, version, kind, smoke) |
| `agents/@NAME@_agent` | the node executable the topology declares |
| `@NAME@/pipeline.py` | `pipeline.run`: the in-process outcome |
| `@NAME@/agents.py` | `agents.run_step`: the node step; `answer`: the decision rule |
| `@NAME@/bridge.py` | `bridge.ADAPTERS`, `bridge.ask`, `bridge.verdict_of` |
| `@NAME@/corpus.py` | the corpus reader and the matching rule |
| `tools/@NAME@_tool.py` | the adapter tool, the subprocess way |
| `problems/corpus.jsonl` | the data: populate this |
| `tests/test_conformance.py` | the contract tests of this bundle |
'''


# The README template carries the contract version as a token of its own; the
# substitution happens once, here, so every generated README stamps it.
TPL_README = TPL_README.replace("@CONTRACT@", CONTRACT_VERSION)