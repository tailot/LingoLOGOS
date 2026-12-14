"""Interactive query REPL for the lllayer CLI wrapper.

The REPL is the default lllayer experience on a terminal: it loads the chosen
grammar once, keeps the process alive, and routes every sentence typed at the
prompt through the exact same mask and validation as the one-shot ``--data``
query. Piped stdin never reaches it (the orchestrator, scripts and CI keep the
classic behaviour untouched), and ``--one-shot`` opts out explicitly while
``--interactive`` forces the session even from a pipe.

No edge is ever inferred: a sentence must name the two declared nodes, or the
session refuses it and suggests the closest declared node spellings. The REPL
adds a shell around the router, never a second router.

The /reply command surfaces the other half of a routing: the envelope the
target node answers with, built by the same :func:`generate_node_response` the
turn mode uses. The verdict it carries is the one the node actually computed
on the assertions that reached it, so a free sentence is honestly reported as
"no_assertions" instead of a SAT verdict nobody ran.

The /ask command is the other half of a session: it asks the gateway bundle of
the loaded topology a question in this process and shows the real answer the
engines computed. An optional ``<lang>:`` prefix names the language the
question travels in; without it the question keeps the gateway default, so an
unprefixed ask behaves exactly as before. An engine is called in-process when
the bundle offers a way that carries the direct verdict shape, and through the
bundled subprocess ask otherwise; the report of the session says which of the
two served (see :mod:`lingologos_orchestrator.gateway_bridge`).

A session that declared no topology has no bundle to discover, and /ask serves
it through the built-in default gateway instead: :mod:`lingologos_orchestrator.
default_gateway` evaluates the arithmetic and SMT-LIB questions such a session
can still serve and refuses everything else honestly. A declared topology with
its own gateway always takes over, and a topology whose discovery fails is
refused as before, never silently served by the fallback.

The /pkg command is the other side of the session: the package manager of the
hub. It lists, searches, inspects, installs and removes the published packages
of the project under the rules of :mod:`lingologos_orchestrator.pkg_manager`,
which is imported at the call, so a session that never asks for a package pays
nothing for it. A package the publisher disabled stays off the list and an
install that needs it is refused by name; dependencies resolve themselves and
arrive before the package that needs them.

The refusals teach their way back: a mistyped command comes back with the
closest command it could have meant, and Tab completes the internal commands
on terminals whose host Python carries readline.
"""

import difflib
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .schema import Envelope, OrchestratorError, Payload, SMTConstraints, VolatileState
from .lllayer_text import (
    GRAMMAR_AUTO,
    GRAMMAR_GENERIC,
    TopologyBinding,
    fold_text,
    load_topology_binding,
    name_variants,
    render_report,
    route_text,
)
from .node_reply import NO_ASSERTIONS_STATUS, generate_node_response
from .gateway_bridge import GatewayBridge, GatewayBridgeError
from .default_gateway import DefaultGateway
from .answer_receipt import build_receipt, render_receipt
from .session_history import SessionHistory

#: Prompt shown at the REPL. It is printed only on a real terminal, so a
#: scripted session that pipes its lines gets clean answer-only output.
PROMPT = "> "

#: One line per internal command, shown by /help.
HELP_LINES = (
    "/help                   show this help",
    "/routes                 list the declared routes of the loaded topology",
    "/nodes                  list the declared node ids",
    "/reply [node]           show the envelope the target node answers with",
    "/ask [lang:] <question> ask the gateway a question and show the engine answer",
    "/status                 show what this session loaded and which gateway serves /ask",
    "/history                show what this session routed and asked",
    "/again                  repeat the last routed sentence or asked question",
    "/export PATH            write the session history as JSON Lines",
    "/format SHAPE           switch the answer shape: tree, report or json",
    "/pkg SUBCOMMAND         manage the published packages: list, search, info,",
    "                        install, remove, status (see /pkg for the usage)",
    "/esc                    leave the session (end of stdin and Ctrl+C do the same)",
    "any other line          a sentence to route through the loaded grammar",
)

#: The internal commands, in the order the banner shows them. Tab completion
#: and the closest-command hint both draw from this one list, so the banner,
#: the help and the completion can never drift apart.
INTERNAL_COMMANDS = (
    "/help", "/routes", "/nodes", "/reply", "/ask", "/status",
    "/history", "/again", "/export", "/format", "/pkg", "/esc",
)

#: The example lines /help shows under the command list, so a first session
#: sees the shape of the commands. Every example is generic: no dataset,
#: package or node name appears here.
EXAMPLES = (
    "",
    "examples:",
    "  /ask 2+2                  ask the gateway a question it can answer",
    "  /ask en: what is 2+2      name the language the question travels in",
    "  /status                   what this session loaded and which gateway serves /ask",
    "  /history                  what this session routed and asked, in order",
    "  /export session.jsonl     keep the session record as JSON Lines",
    "  /pkg list                 what the hub publishes and what this home carries",
)

FORMAT_CHOICES = ("tree", "report", "json")

#: The optional language prefix of /ask: two or three letters, a colon, then the
#: question ("/ask en: what is the square root of 625"). Which languages a
#: gateway reads is the bundle's own knowledge, so the code is passed through as
#: written and an unknown one comes back as that bundle's honest verdict, never
#: as a crash: no list of varieties is hardcoded in src/.
LANG_PREFIX = re.compile(r"^([A-Za-z]{2,3}):\s*(\S.*)$")

#: The language a question travels in when the line carries no prefix. It matches
#: the gateway bridge default, so an unprefixed /ask keeps its old behaviour.
DEFAULT_ASK_LANG = "it"


def split_ask_lang(text: str) -> Tuple[str, str]:
    """The language an /ask line names and the question behind it.

    The prefix is two or three letters followed by a colon; without it the
    question travels in :data:`DEFAULT_ASK_LANG`. The parse never fails: a line
    that does not carry the shape is the question itself, in the default
    language, exactly as before this prefix existed.
    """
    stripped = text.strip()
    match = LANG_PREFIX.match(stripped)
    if match:
        return match.group(1).lower(), match.group(2).strip()
    return DEFAULT_ASK_LANG, stripped


def command_completions(text: str) -> List[str]:
    """The internal commands that start with the token Tab is completing.

    Only command tokens complete: a token without the leading slash, or one
    that is not a prefix of any command, completes nothing.
    """
    if not text.startswith("/"):
        return []
    return [command for command in INTERNAL_COMMANDS if command.startswith(text)]


def closest_command(command: str) -> str:
    """The internal command closest to an unknown one, empty when none is near.

    A mistyped command comes back with the spelling it most likely meant, so a
    typo costs one retype instead of a look-up in the help. The cutoff is a
    probe: a token far from every internal one gets no hint at all.
    """
    close = difflib.get_close_matches(command, INTERNAL_COMMANDS, n=1, cutoff=0.6)
    return close[0] if close else ""


def _completer(text: str, state: int):
    """The readline callback: the state-th command match, None when exhausted."""
    options = command_completions(text)
    return options[state] if state < len(options) else None


def enable_command_completion() -> bool:
    """Wires Tab completion of the internal commands, when readline is there.

    Completion is a convenience of a real terminal and needs the readline
    module of the host Python, which is not present on every platform. When it
    is missing the session simply runs without completion, never the worse and
    never broken.
    """
    try:
        import readline
    except ImportError:
        return False
    try:
        # Only spaces and tabs split words, so a command token keeps its slash.
        readline.set_completer_delims(" \t")
        readline.set_completer(_completer)
        readline.parse_and_bind("tab: complete")
    except (AttributeError, ValueError):  # pragma: no cover - depends on the host readline
        return False
    return True


def node_name_suggestions(line: str, binding: TopologyBinding) -> List[str]:
    """Closest declared node spellings for the words a sentence got wrong.

    Pure stdlib fuzzy matching: every word that is not already a declared name
    is compared against the declared names and their matchable variants, and
    the near misses are reported so the user can retry instead of guessing.
    """
    folded = fold_text(line)
    words = [word for word in re.split(r"[^0-9a-z]+", folded) if len(word) > 2]
    variants_by_owner: Dict[str, str] = {}
    for node_id in binding.node_ids:
        for variant in name_variants(node_id, binding.node_ids):
            variants_by_owner.setdefault(variant.lower(), node_id)
    known = sorted(variants_by_owner)
    suggestions: List[str] = []
    for word in words:
        if word in variants_by_owner:
            continue
        close = difflib.get_close_matches(word, known, n=1, cutoff=0.8)
        if not close:
            continue
        node_id = variants_by_owner[close[0]]
        hint = "did you mean " + close[0] + " (" + node_id + ")?"
        if hint not in suggestions:
            suggestions.append(hint)
    return suggestions[:3]


def print_routes(binding: TopologyBinding) -> None:
    """Lists the declared routes of a topology, one per line, aligned."""
    routes = binding.routes()
    if not routes:
        print("(the topology declares no routes)")
        return
    width = max(len(route.split(" -> ")[0]) for route in routes)
    for route in routes:
        source, target = route.split(" -> ")
        print(source.ljust(width) + " -> " + target)


def print_banner(binding: Optional[TopologyBinding], grammar: str, output_format: str) -> None:
    """Prints the session header: what is loaded, what works, which commands exist."""
    print("lllayer interactive query mode")
    print("grammar: " + grammar + "   format: " + output_format)
    if binding is not None:
        print(
            "topology: " + binding.session_id
            + ", " + str(len(binding.node_ids)) + " nodes"
            + ", " + str(len(binding.routes())) + " declared routes"
        )
    else:
        print("no topology loaded: /routes and /nodes need --topology-config PATH; "
              "/ask is served by the built-in default gateway")
    print("commands: " + " ".join(INTERNAL_COMMANDS))


def print_gateway_answer(outcome, gateway, seconds, output_format, lang, question=""):
    """Prints the answer of one gateway session: the reply, the verdict, the route.

    The route lines are the honest part: they name the way every engine that
    answered in-process was called, say so when the asks ran the bundled
    subprocess ask, and say so when the bundle answered in this process without
    any engine ask at all. The receipt appended at the end is the shareable
    record built by answer_receipt.py; it restates these fields, never
    recomputes them, and it prints for a refused question too.
    """
    final = outcome.get("final")
    if not isinstance(final, dict):
        final = {}
    inlined = gateway.inlined
    receipt = build_receipt(outcome, gateway.package_name, seconds, lang, question)
    if output_format == "json":
        route = {domain + " " + path: label for (domain, path), label in inlined.items()}
        print(json.dumps({
            "question": str(receipt["question"]),
            "path": str(outcome.get("path") or "direct"),
            "reply": str(outcome.get("reply") or ""),
            "final": final,
            "in_process": route,
            "seconds": seconds,
            "detected": bool(outcome.get("detected")),
            "receipt": receipt,
        }, indent=2))
        return
    print("gateway answer (" + str(outcome.get("path") or "direct") + " path, "
          + format(seconds, ".3f") + " s):")
    reply = str(outcome.get("reply") or "")
    if reply:
        lines = reply.splitlines() or [""]
        print("  reply: " + lines[0])
        for extra in lines[1:]:
            print("    " + extra)
    if final:
        # The chain reports its own state; the engine status and the two assurance
        # numbers sit next to it, so a reader sees which of the two is doing the work.
        parts = ["  state: " + str(final.get("state") or final.get("status") or "")]
        if final.get("engine_status"):
            parts.append("engine: " + str(final.get("engine_status")))
        if final.get("assurance") not in (None, ""):
            assurance = str(final.get("assurance"))
            ceiling = str(final.get("ceiling") or "")
            parts.append("assurance: " + assurance + ("/" + ceiling if ceiling else ""))
        if final.get("engine_assurance") not in (None, ""):
            parts.append("engine_assurance: " + str(final.get("engine_assurance")))
        print("   ".join(parts))
        answer = str(final.get("answer_text") or final.get("answer") or "")
        if answer:
            print("  answer: " + answer)
    subprocess_asks = int(getattr(gateway, "subprocess_asks", 0))
    if inlined:
        for (domain, path), label in sorted(inlined.items()):
            print("  engine: " + domain + " " + path + " answered in-process via " + label)
    if inlined and subprocess_asks:
        print("  engines: " + str(subprocess_asks) + " further ask(s) ran the bundled subprocess ask")
    elif subprocess_asks:
        print("  engines: every ask ran the bundled subprocess ask")
    elif not inlined:
        print("  engines: the bundle answered in this process; no engine ask went through the bridge")
    if outcome.get("detected"):
        print("  detected: the engines note findings about their own verdict")
    for line in render_receipt(receipt):
        print(line)


def run_interactive_repl(args, node_dir: Optional[Path]) -> int:
    """Runs the interactive query loop until /esc, end of stdin or Ctrl+C.

    Every sentence goes through :func:`lingologos_orchestrator.lllayer_text.route_text`,
    the same entry point the one-shot ``--data`` query uses, so the guarantee is
    the same: only trees the loaded grammar validates can come out, and a
    sentence that does not ground the route is refused, never guessed.
    """
    # The session is UTF-8 regardless of the console code page of the host.
    for stream in (sys.stdin, sys.stdout):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):  # pragma: no cover - depends on the host stream
            pass

    binding: Optional[TopologyBinding] = None
    if args.topology_config:
        try:
            binding = load_topology_binding(Path(args.topology_config))
        except (OrchestratorError, OSError) as error:
            # A topology that does not load is a start-up error, not a per-line one.
            print("lllayer: " + str(error), file=sys.stderr)
            return 2

    output_format = args.format if args.format in FORMAT_CHOICES else "tree"
    show_prompt = sys.stdin.isatty()
    print_banner(binding, args.grammar, output_format)
    if show_prompt:
        # Tab completion of the commands is a terminal convenience: it wires
        # itself when the host Python carries readline, and never fails the
        # session when it does not.
        enable_command_completion()

    warned_generic = False
    # The last routed line and its result, kept so /reply can answer the target node
    # with the sentence the session just routed. None until the first successful route.
    last_route = None
    # How many sentences the session routed successfully so far, for /status.
    routed = 0
    # The gateway of the session, built lazily at the first /ask: discovery
    # imports the bundle of the topology, so a session that never asks pays nothing.
    # It stays None when no gateway serves yet, /status says so honestly.
    gateway = None
    # The ordered record of what the session routed and asked, for /history,
    # /again and /export. It lives in the session and is never written by itself.
    history = SessionHistory()
    # A line /again rebuilt from the last history entry, fed to the loop in place
    # of a fresh input() so a replay runs the exact same code as typing it again.
    replay_line: Optional[str] = None
    while True:
        try:
            line = replay_line if replay_line is not None else input(PROMPT if show_prompt else "")
        except (EOFError, KeyboardInterrupt):
            if show_prompt:
                print()
            return 0
        replay_line = None
        line = line.strip()
        if not line:
            continue

        if line.startswith("/"):
            command = line.split()[0].lower()
            if command == "/esc":
                return 0
            if command == "/help":
                for entry in HELP_LINES:
                    print(entry)
                for entry in EXAMPLES:
                    print(entry)
                continue
            if command == "/routes":
                if binding is None:
                    print("lllayer: no topology loaded: start with --topology-config PATH "
                          "(/ask works through the built-in default gateway)", file=sys.stderr)
                else:
                    print_routes(binding)
                continue
            if command == "/nodes":
                if binding is None:
                    print("lllayer: no topology loaded: start with --topology-config PATH "
                          "(/ask works through the built-in default gateway)", file=sys.stderr)
                else:
                    for node_id in binding.node_ids:
                        print(node_id)
                continue
            if command == "/reply":
                parts = line.split()
                if len(parts) > 2:
                    print("lllayer: usage: /reply [node_id]", file=sys.stderr)
                    continue
                target = parts[1] if len(parts) == 2 else ""
                if last_route is not None:
                    sentence, last_result = last_route
                    route = last_result.evidence.get("route") or {}
                    source = str(route.get("source") or "session")
                    tree = last_result.tree
                    if not target:
                        target = str(route.get("target") or "")
                else:
                    # No sentence routed yet: the named node still answers, to an empty
                    # incoming message from the session itself.
                    sentence, source, tree = "", "session", ""
                if not target:
                    print(
                        "lllayer: nothing to answer yet: route a sentence first, "
                        "or name a node: /reply <node_id>",
                        file=sys.stderr,
                    )
                    continue
                # The sentence carries no SMT assertions of its own: the incoming envelope
                # reports that honestly, and the node recomputes the verdict on whatever
                # assertions actually reach it.
                incoming = Envelope(
                    sender=source,
                    recipient=target,
                    turn=1,
                    volatileState=VolatileState(internalTimeTick=0),
                    payload=Payload(
                        naturalLanguage=sentence,
                        abstractSyntaxTree=tree,
                        smtConstraints=SMTConstraints(z3Status=NO_ASSERTIONS_STATUS),
                    ),
                )
                reply = generate_node_response(target, "proponent", node_dir, incoming)
                if output_format == "json":
                    print(json.dumps(reply.to_dict(), indent=2))
                else:
                    print(
                        "reply from " + reply.sender + " (turn " + str(reply.turn) + "):"
                        + "\n  naturalLanguage: " + reply.payload.naturalLanguage
                        + "\n  abstractSyntaxTree: " + reply.payload.abstractSyntaxTree
                        + "\n  recipient: " + str(reply.recipient)
                        + "\n  z3Status: " + reply.payload.smtConstraints.z3Status
                    )
                continue
            if command == "/ask":
                parts = line.split(None, 1)
                if len(parts) < 2 or not parts[1].strip():
                    print("lllayer: usage: /ask [lang:] <question>", file=sys.stderr)
                    continue
                if gateway is None:
                    if args.topology_config:
                        # The bridge is built into a temporary name first: a topology
                        # whose discovery fails leaves the session gateway-less, and
                        # /status keeps reporting that honestly.
                        try:
                            bridge = GatewayBridge(
                                args.topology_config,
                                inline=not getattr(args, "no_gateway_inline", False),
                            )
                            bridge.open()
                        except GatewayBridgeError as error:
                            print("lllayer: " + str(error), file=sys.stderr)
                            continue
                        gateway = bridge
                        for entry in gateway.report:
                            print("lllayer: " + entry, file=sys.stderr)
                    else:
                        # No topology declared: the built-in default gateway serves
                        # the session instead, and a topology declared later still
                        # takes over when the session restarts with it.
                        gateway = DefaultGateway()
                        for entry in gateway.report:
                            print("lllayer: " + entry, file=sys.stderr)
                # Routing facts land in the report while the session runs: print the
                # new lines once the question has been answered.
                reported = len(gateway.report)
                # The optional "<lang>:" prefix names the language the question
                # travels in; without it the gateway default serves, so an
                # unprefixed ask keeps its old behaviour.
                lang, question = split_ask_lang(parts[1])
                started = time.time()
                try:
                    outcome = gateway.run(question, lang=lang)
                except Exception as error:
                    print("lllayer: the gateway session failed: " + type(error).__name__
                          + ": " + str(error), file=sys.stderr)
                    continue
                for entry in gateway.report[reported:]:
                    print("lllayer: " + entry, file=sys.stderr)
                print_gateway_answer(outcome, gateway,
                                     round(time.time() - started, 3), output_format, lang,
                                     question)
                # The ask joins the history with its answer, or its state when the
                # reply carries no separate answer (a refusal keeps the state). The
                # answer falls back to the first reply line, as the receipt does, so
                # a verdict that folds the answer into the reply is still readable.
                final = outcome.get("final") or {}
                answer = final.get("answer_text") or final.get("answer") or ""
                if not answer:
                    reply_lines = str(outcome.get("reply") or "").splitlines()
                    answer = reply_lines[0] if reply_lines else ""
                history.record_ask(question, lang,
                                   answer or str(final.get("state") or "NONE"))
                continue
            if command == "/status":
                print("lllayer session status:")
                if binding is not None:
                    print("  topology: " + binding.session_id
                          + " (" + str(args.topology_config) + "), "
                          + str(len(binding.node_ids)) + " nodes, "
                          + str(len(binding.routes())) + " declared routes")
                else:
                    print("  topology: none declared, start with --topology-config PATH to load one")
                if gateway is None:
                    if args.topology_config:
                        print("  gateway: discovered at the first /ask, by capability from the topology")
                    else:
                        print("  gateway: the built-in default gateway will serve the first /ask")
                elif isinstance(gateway, DefaultGateway):
                    print("  gateway: the built-in default gateway (serves every /ask)")
                else:
                    print("  gateway: " + gateway.package_name + " (discovered at the first /ask)")
                print("  format: " + output_format)
                print("  sentences routed: " + str(routed))
                continue
            if command == "/history":
                if not history.entries:
                    print("lllayer: the session has not routed or asked anything yet",
                          file=sys.stderr)
                else:
                    print("session history (" + str(len(history.entries)) + " entries):")
                    for index, entry in enumerate(history.entries, start=1):
                        print("  " + str(index) + ". " + entry["kind"] + ": " + entry["input"])
                        if entry["result"]:
                            print("       -> " + entry["result"])
                continue
            if command == "/again":
                entry = history.last()
                if entry is None:
                    print("lllayer: nothing to repeat yet: route a sentence or ask a question first",
                          file=sys.stderr)
                    continue
                if entry["kind"] == "route":
                    replay_line = entry["input"]
                else:
                    prefix = (entry["lang"] + ": ") if entry["lang"] else ""
                    replay_line = "/ask " + prefix + entry["input"]
                print("lllayer: repeating: " + replay_line, file=sys.stderr)
                continue
            if command == "/export":
                # The path is everything after the command, so a path with spaces
                # in it survives intact.
                parts = line.split(None, 1)
                if len(parts) != 2 or not parts[1].strip():
                    print("lllayer: usage: /export <path>", file=sys.stderr)
                    continue
                path = parts[1].strip()
                try:
                    count = history.export_jsonl(Path(path))
                except OSError as error:
                    print("lllayer: the export failed: " + str(error), file=sys.stderr)
                    continue
                print("exported " + str(count) + (" entry" if count == 1 else " entries")
                      + " to " + path)
                continue
            if command == "/format":
                parts = line.split()
                if len(parts) != 2 or parts[1] not in FORMAT_CHOICES:
                    print("lllayer: usage: /format tree|report|json", file=sys.stderr)
                else:
                    output_format = parts[1]
                    print("format: " + output_format)
                continue
            if command == "/pkg":
                # The package manager is the one command that leaves the session
                # for the hub, so its module is imported at the call: a session
                # that never installs anything pays nothing for it.
                from . import pkg_manager
                pkg_manager.main(line.split()[1:])
                continue
            # A mistyped command teaches its way back: when one internal command
            # is close enough to be the obvious intent, the refusal names it.
            hint = closest_command(command)
            if hint:
                print("lllayer: unknown command: " + command
                      + " (did you mean " + hint + "? try /help)", file=sys.stderr)
            else:
                print("lllayer: unknown command: " + command + " (try /help)", file=sys.stderr)
            continue

        try:
            result = route_text(
                line,
                grammar=args.grammar,
                topology_config=Path(args.topology_config) if args.topology_config else None,
                model_package=Path(args.model_package) if args.model_package else None,
                dataset_root=Path(args.dataset_root) if args.dataset_root else None,
                node_dir=node_dir,
                device=args.device,
                max_steps=args.max_decode_steps,
            )
        except (OrchestratorError, OSError) as error:
            print("lllayer: " + str(error), file=sys.stderr)
            if binding is not None:
                for hint in node_name_suggestions(line, binding):
                    print("lllayer: hint: " + hint, file=sys.stderr)
            continue

        # Same honest-fallback report as the one-shot query, emitted once per session.
        if (
            not warned_generic
            and args.grammar == GRAMMAR_AUTO
            and result.grammar == GRAMMAR_GENERIC
            and (args.model_package or args.dataset_root or node_dir or args.topology_config)
        ):
            warned_generic = True
            print(
                "lllayer: warning: no trained package or usable topology at the given paths; "
                "routed with the built-in generic grammar",
                file=sys.stderr,
            )

        if output_format == "tree":
            print(result.tree)
        elif output_format == "json":
            print(json.dumps(result.to_dict(), indent=2))
        else:
            print(render_report(result))
        last_route = (line, result)
        routed += 1
        # The routed sentence joins the history with the tree it produced, so
        # /again can replay it and /export can keep the session.
        history.record_route(line, result.tree)