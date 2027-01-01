# Changelog

All user-visible changes of this project are documented in this file.

## 0.6.0 — 2027-01-01

- **`lllayer new` and `lllayer verify`.** A dataset bundle can now be created
  from the command line: `lllayer new NAME` writes a bundle under
  `datasets/NAME` that already works and is ready to populate — topology, the
  gateway capability contract of section 10, adapter tool, a sample corpus
  written by the generator and its own conformance tests. The default is the
  single-domain engine shape of the reference bundles; `--kind gateway` builds
  the three-instance `intake` -> `solver` -> `arbiter` pipeline instead.
  `lllayer verify FOLDER` checks any bundle against the real contract through
  the gateway bridge itself: layout, manifest, ASCII and parse of every source,
  topology schema, discovery by capability, the verdict shape of section 10.5,
  the golden equivalence between the in-process and the subprocess verdict, and
  the pipeline outcome. Section 10.10 of `doc/TECHNICAL_DOCUMENTATION.md`
  states the generated contract and the checks.

## 0.5.0 — 2026-12-17

- **The neural engine became an optional extra.** `torch` and `safetensors`
  left the base dependencies for a new `engine` extra, so
  `pip install "lingologos[engine]"` is now the step that adds the neural
  decoding runtime instead of something the base install drags in. A base
  install drops from several hundred megabytes to a few tens, and the CLI, the
  daemon, the tokenizer and the formal verifier all keep working without it.
- **Importing the package now costs nothing.** `neuro_symbolic/__init__.py`
  resolves its public names through a module level `__getattr__` (PEP 562)
  rather than re-exporting them eagerly, so `import neuro_symbolic` pulls in no
  submodule until a name is actually read. The 58 exported names and their
  spelling are byte-identical; what changed is when the interpreter reaches
  for them.
- **A grammar no longer needs a neural runtime to be read.** `grammar.py`
  imports `torch` inside `PCFGrammar.from_model()`, the one method that reads a
  model's parameters, and names the type of its argument through `TYPE_CHECKING`
  instead. A grammar built from JSON or YAML never imports the engine, which is
  how every grammar in this repository is built.
- **Formal verification runs without the engine.** `verification.py` named
  `PCFGrammar` only in an annotation, and an annotation is not a runtime
  dependency once `from __future__ import annotations` is in place. The Z3
  soundness proofs are now reachable on a host that has never seen a neural
  runtime, which is the part worth stating: a grammar can be proved sound
  without downloading a model framework.
- **A missing engine reads as a remedy.** The dataset grammar decodes with
  learned weights, and a host without `torch` used to get a bare
  `ModuleNotFoundError: No module named 'torch'`, which names a package and
  suggests nothing. `DatasetGrammarRouter` now checks before importing any
  neural module and raises `TextRoutingError` naming
  `pip install "lingologos[engine]"`. The generic grammar, the default when
  nothing more specific is asked for, decodes with the built-in alphabet and is
  unaffected.
- **The contract is pinned, not promised.** `tests/test_engine_optional.py`
  reads the syntax trees to assert that `neuro_symbolic/__init__.py` re-exports
  nothing eagerly and that `grammar.py` and `verification.py` import no engine
  at module level, and asserts the honest error by behaviour. The new
  `test-light` job of `.github/workflows/ci.yml` installs the base package
  alone, fails if `torch` is importable, and runs the suite that must pass
  without it; the existing `test` job keeps the engine and runs everything,
  including the synthesis gate.

## 0.4.0 — 2026-12-16

- **Daemon mode: `lllayer` answers a web service over a socket.** `--serve`
  gives the orchestrator a resident process per node speaking JSON lines over
  standard streams, and a web service cannot sit on the other end of a pipe.
  `lllayer --daemon` binds a socket (loopback by default, `127.0.0.1:8765`)
  and stays up, answering every connected client through the same router, the
  same gateway and the same honest refusals the REPL uses. It is a shell
  around the router and never a second router: the new
  `lingologos_orchestrator.lllayer_daemon` module holds the listener and
  nothing else.
- **A client-first line protocol of its own.** The daemon speaks
  `lllayer-daemon-v1` and never touches the resident `--serve` protocol, whose
  bytes stay as they were. The client opens the session with a handshake
  naming the protocol version, the daemon answers with a hello carrying the
  protocol, the capabilities, the token state, the declared topology and the
  gateway kind, and it says nothing before that first line, so a port scan
  that only connects learns nothing. Every later line is one request (`route`,
  `ask`, `reply`, `ping`, `bye`, `shutdown`) answered by one response line; a
  malformed line comes back as an error line and the connection stays usable,
  because a confused client is not a hostile one, while a client naming another
  protocol gets one honest error and is dropped.
- **Capabilities decided at start-up, never from inside a session.** `route` is
  always served; `ask` and `reply` are exposed unless `--allow` narrows them to
  a named list, and a request for a capability the daemon does not expose comes
  back as an honest error naming `--allow`. An unknown name in `--allow` is
  refused at start-up by name, so a typo never silently narrows the session;
  one topology is loaded once per daemon process and a topology that does not
  load is a start-up error rather than a per-request one.
- **Two independent closures for a daemon on the network.** A token set with
  `--token` is required in the handshake whenever the daemon listens on a
  non-loopback address, and the check happens before the bind: anything the
  daemon cannot prove local, `0.0.0.0` and hostnames included, counts as
  network facing and demands the token, compared in constant time. Requests
  are served one at a time in a single selector thread, so the reused Z3
  solver is never observed by two clients at once, idle connections are swept
  after 300 seconds, and a request line is capped at 1 MiB so a client that
  never sends a newline cannot grow the buffer without bound.
- **The flags and the start-up contract.** `--daemon` owns the whole process
  and cannot combine with `--data`, `--data-file`, `--route`, `--show-topology`,
  `--serve`, `--interactive` or `--one-shot`, while `--listen HOST:PORT` (port 0
  picks an ephemeral port, IPv6 literals travel in brackets), `--token` and
  `--allow` require it; every conflict is a clean message and exit code 2. When
  the bind succeeds the daemon emits one `listening` JSON line on stdout with
  the real address, the capabilities and the token state, so a script can read
  an ephemeral port while a person still sees the announcement on stderr.
- **No new dependency.** The listener is standard library only (`socket`,
  `selectors`, `hmac`, `ipaddress`, `json`), so the dependency set of the
  package is the one 0.3.0 shipped. `tests/test_lllayer_daemon.py` (16 tests)
  locks the parse rules, the session with and without a topology, and the
  listener driven end to end over real sockets by real spawned daemons.

No breaking change in this release: every previous behaviour, including the
resident `--serve` protocol and the scripted and orchestrated launches, is
byte for byte what it was.

## 0.3.0 — 2026-12-14

- **The package manager of the hub (`/pkg`).** The interactive session can
  now fetch the published datasets of the project like a package manager:
  `/pkg list`, `/pkg search`, `/pkg info`, `/pkg install`, `/pkg remove` and
  `/pkg status`, backed by the new `lingologos_orchestrator.pkg_manager`
  module. The catalog is the repositories of the namespace that match the
  naming rule (`lingologos-*` or `*-stratum`); every package carries a
  `lingologos-pkg.json` manifest (name, version, kind, disabled, deps, entry,
  smoke). Installed packages live under `~/.lllayer/datasets/`, the catalog is
  cached for an hour with an honest stale-cache fallback. A package the
  publisher disabled stays off the list and its install is refused;
  dependencies resolve transitively and arrive before the package that needs
  them; cycles are refused by naming the chain; the smoke of a package runs
  with the folders of its declared dependencies on the import path, so a
  dependency is simply a dependency. No new dependency: the hub is
  reached through `httpx`, which the package already carries.
- **Discovery follows the topology, not the working directory.** The
  capability walk of `/ask` used to anchor at the working directory when the
  executable a topology writes resolves nowhere, so an installed package —
  whose topology keeps the paths of its repository folder, and arrives under
  another name — was never found, and `/ask` refused it. The walk now anchors
  at the folder of the topology itself, and an installed engine answers from
  the first ask:
  `lllayer --topology-config <package home>/datasets/<package>/topology.json`.
- **The answer receipt keeps its promise on every bundle.** The receipt of a
  `/ask` answer used to print an empty question and `engine: UNKNOWN` for a
  bundle whose pipeline answers without engine asks (the math engine is one):
  its outcome carries no question of its own, and its verdict status IS the
  engine state. The receipt now restates the question the session asked when
  the outcome carries none, and the verdict status as the engine state for the
  same reason; the route line above it tells the same story in three honest
  states: the in-process ways, the bundled subprocess ask, and a bundle that
  answered in this process without any engine ask at all.

## 0.2.1 — 2026-12-13

- **License: CC0-1.0.** The project is dedicated to the public domain. A
  `LICENSE` file carries the full CC0 1.0 legal text, and the package
  metadata declares `License-Expression: CC0-1.0` (PEP 639, setuptools
  >= 77 in the build system).
- **Minimal package README.** The published package now shows
  `README_PACKAGE.md` on PyPI: install, quick start and the command list.
  The repository `README.md` stays the full development document.
- **The workbench is no longer distributed.** The `gui` package is excluded
  from the built distribution, the `lingologos-workbench` console script and
  the `[gui]` extra are gone; the workbench runs from a checkout and its
  toolkit is installed by hand (`pip install PyQt6 PyYAML`).

## 0.2.0 — 2026-12-12

The interactive session (`lllayer`) grew five features, one per area: asking
without a topology, session state, shareable answers, a session record, and
refusals that teach their way back. No breaking change: every previous
behaviour, including the scripted and orchestrated launches, is byte for byte
what it was.

### Features

- **Ask without a topology.** A session started without a topology
  configuration now serves `/ask` through a built-in default gateway: it
  evaluates arithmetic exactly (rational arithmetic, never floats) and
  SMT-LIB questions, and refuses everything else honestly. A declared
  topology with its own gateway always takes over.
- **Language prefix on `/ask`.** `/ask en: what is the square root of 625`
  names the language the question travels in. Without the prefix the question
  keeps the gateway default, so an unprefixed ask behaves exactly as before.
- **`/status`.** Reports what the session loaded: the topology, which gateway
  serves `/ask`, the answer format and how many sentences were routed.
- **Copyable answer receipts.** Every `/ask` answer ends with a fixed receipt
  block — question, language, answer, state, engine, assurance, seconds,
  gateway — between two dashed rules, built once and appended verbatim, so an
  answer can be copied and shared as it is.
- **Session record: `/history`, `/again`, `/export PATH`.** `/history` lists
  what the session routed and asked, in order, each with its one-line result;
  `/again` repeats the last entry by rebuilding its input line and running the
  exact same code as typing it again; `/export PATH` writes the record out as
  JSON Lines, one object per line. The record lives in the session only and is
  never persisted on its own: keeping a session log is the user's to decide.
- **Refusals that teach.** A mistyped command comes back with the internal
  command it most likely meant (`/stat` suggests `/status`); `/help` shows a
  block of generic examples under the command list; and Tab completes the
  commands on terminals whose Python carries readline, degrading silently
  where it does not.

### Fixes

None in this release.

### Breaking changes

None in this release.