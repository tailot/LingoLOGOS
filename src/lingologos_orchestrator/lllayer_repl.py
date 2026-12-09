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
"""

import difflib
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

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

#: Prompt shown at the REPL. It is printed only on a real terminal, so a
#: scripted session that pipes its lines gets clean answer-only output.
PROMPT = "> "

#: One line per internal command, shown by /help.
HELP_LINES = (
    "/help           show this help",
    "/routes         list the declared routes of the loaded topology",
    "/nodes          list the declared node ids",
    "/reply [node]   show the envelope the target node answers with",
    "/format SHAPE   switch the answer shape: tree, report or json",
    "/esc            leave the session (end of stdin and Ctrl+C do the same)",
    "any other line  a sentence to route through the loaded grammar",
)

FORMAT_CHOICES = ("tree", "report", "json")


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
        print("no topology loaded: /routes and /nodes need --topology-config PATH")
    print("commands: /help /routes /nodes /reply /format /esc")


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

    warned_generic = False
    # The last routed line and its result, kept so /reply can answer the target node
    # with the sentence the session just routed. None until the first successful route.
    last_route = None
    while True:
        try:
            line = input(PROMPT if show_prompt else "")
        except (EOFError, KeyboardInterrupt):
            if show_prompt:
                print()
            return 0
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
                continue
            if command == "/routes":
                if binding is None:
                    print("lllayer: no topology loaded: start with --topology-config PATH", file=sys.stderr)
                else:
                    print_routes(binding)
                continue
            if command == "/nodes":
                if binding is None:
                    print("lllayer: no topology loaded: start with --topology-config PATH", file=sys.stderr)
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
            if command == "/format":
                parts = line.split()
                if len(parts) != 2 or parts[1] not in FORMAT_CHOICES:
                    print("lllayer: usage: /format tree|report|json", file=sys.stderr)
                else:
                    output_format = parts[1]
                    print("format: " + output_format)
                continue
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