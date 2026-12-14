"""Interactive REPL tests: lllayer keeps one session open and routes many sentences.

The REPL is the default lllayer experience on a terminal. These tests drive it the
way a user does, by piping its lines through standard input with ``--interactive``
(forcing the session from a pipe), and they guard the gate that keeps scripted and
orchestrated launches on the classic one-shot behaviour: piped stdin without
``--interactive`` must never open the REPL.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOPOLOGY_FILE = REPO_ROOT / "config" / "topology.json"
GENESIS_TOPOLOGY_FILE = REPO_ROOT / "datasets" / "genesis" / "topology.json"


def run_lllayer(arguments, stdin_text=None):
    """Launch lllayer as a separate process the way NodeProcessRunner prepares a child."""
    environment = dict(os.environ)
    package_parent = str(REPO_ROOT / "src")
    existing = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = package_parent if not existing else package_parent + os.pathsep + existing
    process = subprocess.run(
        [sys.executable, "-m", "lingologos_orchestrator.lllayer"] + arguments,
        input=stdin_text,
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=environment,
    )
    return process


def session(lines, *extra_arguments):
    """Runs one REPL session with the given lines and returns the process result."""
    return run_lllayer(
        ["--interactive", "--topology-config", str(TOPOLOGY_FILE)] + list(extra_arguments),
        stdin_text="".join(line + "\n" for line in lines),
    )


# ---------------------------------------------------------------------------
# Suggestion helper (unit level)
# ---------------------------------------------------------------------------
def test_node_name_suggestions_find_the_closest_declared_spelling():
    from lingologos_orchestrator.lllayer_repl import node_name_suggestions
    from lingologos_orchestrator.lllayer_text import load_topology_binding

    binding = load_topology_binding(TOPOLOGY_FILE)
    hints = node_name_suggestions("passa da alfa a betta", binding)
    assert any("beta" in hint and "agente_beta" in hint for hint in hints)
    # A sentence with no near miss produces no hint at all.
    assert node_name_suggestions("passa da agente alfa ad arbitro logico", binding) == []


# ---------------------------------------------------------------------------
# The session itself
# ---------------------------------------------------------------------------
def test_repl_routes_sentences_and_lists_the_topology():
    result = session(
        [
            "passa da agente alfa ad arbitro logico",
            "/routes",
            "/nodes",
            "/esc",
        ]
    )
    assert result.returncode == 0
    assert "( Transition agente_alfa arbitro_logico )" in result.stdout
    assert "agente_alfa    -> agente_beta" in result.stdout
    assert "arbitro_logico -> arbitro_logico" not in result.stdout
    assert "lingologos-multiagent-01, 3 nodes, 6 declared routes" in result.stdout
    # The prompt is printed only on a real terminal, so a piped session stays clean.
    assert not any(line.startswith("> ") for line in result.stdout.splitlines())


@pytest.mark.skipif(
    not GENESIS_TOPOLOGY_FILE.is_file(),
    reason="the genesis bundle is not committed: datasets/ stays out of git by policy",
)
def test_repl_banner_reports_the_genesis_topology():
    result = run_lllayer(
        ["--interactive", "--topology-config", str(GENESIS_TOPOLOGY_FILE)],
        stdin_text="/esc\n",
    )
    assert result.returncode == 0
    assert "lingologos-genesis-01, 10 nodes, 10 declared routes" in result.stdout


def test_repl_refusal_suggests_the_closest_declared_name():
    result = session(["passa da alfa a betta", "/esc"])
    assert result.returncode == 0
    assert "names 1 declared node" in result.stderr
    assert "did you mean beta (agente_beta)?" in result.stderr


def test_repl_switches_the_answer_shape_at_runtime():
    result = session(
        [
            "/format json",
            "passa da agente beta ad arbitro logico",
            "/format xml",
            "/esc",
        ]
    )
    assert result.returncode == 0
    assert "format: json" in result.stdout
    assert '"grammar": "topology"' in result.stdout
    assert "usage: /format tree|report|json" in result.stderr


def test_repl_exits_cleanly_on_end_of_stdin_without_escape():
    result = session(["passa da agente alfa ad arbitro logico"])
    assert result.returncode == 0


def test_repl_reports_an_unknown_command_and_keeps_serving():
    result = session(["/foo", "passa da agente alfa ad arbitro logico", "/esc"])
    assert result.returncode == 0
    assert "unknown command: /foo" in result.stderr
    assert "( Transition agente_alfa arbitro_logico )" in result.stdout


def test_repl_help_lists_the_internal_commands():
    result = session(["/help", "/esc"])
    assert result.returncode == 0
    for command in ("/routes", "/nodes", "/reply", "/ask", "/status",
                    "/history", "/again", "/export", "/format", "/esc"):
        assert command in result.stdout


def test_repl_without_a_topology_routes_with_the_generic_grammar():
    result = run_lllayer(["--interactive"], stdin_text="notifica l utente\n/routes\n/esc\n")
    assert result.returncode == 0
    assert "( Transition StateA StateB )" in result.stdout
    assert "no topology loaded: start with --topology-config PATH" in result.stderr


def test_repl_reports_a_missing_topology_before_the_first_sentence():
    result = run_lllayer(
        ["--interactive", "--topology-config", str(REPO_ROOT / "config" / "does_not_exist.json")],
        stdin_text="/esc\n",
    )
    assert result.returncode == 2
    assert "topology configuration not found" in result.stderr


# ---------------------------------------------------------------------------
# The /reply command: the target node answers with its real envelope
# ---------------------------------------------------------------------------
def test_repl_reply_shows_the_target_node_envelope():
    result = session(
        [
            "passa da agente alfa ad arbitro logico",
            "/reply",
            "/esc",
        ]
    )
    assert result.returncode == 0
    assert "( Transition agente_alfa arbitro_logico )" in result.stdout
    # The reply is the envelope the routed target node builds for the sentence.
    assert "reply from arbitro_logico (turn 1):" in result.stdout
    assert "naturalLanguage: Node arbitro_logico formal state update." in result.stdout
    assert "abstractSyntaxTree: StateUpdate (Step 1) (Node arbitro_logico)" in result.stdout
    assert "recipient: agente_alfa" in result.stdout
    # The sentence carries no SMT assertions, so the node reports that honestly.
    assert "z3Status: no_assertions" in result.stdout


def test_repl_reply_json_format_emits_the_full_envelope():
    result = session(
        [
            "/format json",
            "passa da agente alfa ad arbitro logico",
            "/reply",
            "/esc",
        ]
    )
    assert result.returncode == 0
    # The reply envelope is the last JSON object the session prints, after the routing one.
    start = result.stdout.rindex("\n{\n")
    envelope = json.loads(result.stdout[start + 1:])
    assert envelope["sender"] == "arbitro_logico"
    assert envelope["recipient"] == "agente_alfa"
    assert envelope["payload"]["naturalLanguage"] == "Node arbitro_logico formal state update."
    assert envelope["payload"]["smtConstraints"]["z3Status"] == "no_assertions"


def test_repl_reply_without_a_route_is_refused_honestly():
    result = session(["/reply", "/esc"])
    assert result.returncode == 0
    assert "nothing to answer yet" in result.stderr
    assert "route a sentence first" in result.stderr


def test_repl_reply_answers_an_explicit_node_even_before_any_route():
    result = session(
        [
            "/reply arbitro_logico",
            "passa da agente alfa ad arbitro logico",
            "/esc",
        ]
    )
    assert result.returncode == 0
    # With no sentence routed yet, the named node answers the session itself.
    assert "reply from arbitro_logico (turn 1):" in result.stdout
    assert "recipient: session" in result.stdout


def test_repl_reply_rejects_extra_arguments():
    result = session(["/reply a b", "/esc"])
    assert result.returncode == 0
    assert "usage: /reply [node_id]" in result.stderr


# ---------------------------------------------------------------------------
# The /ask command: the gateway bundle answers with its real verdict
# ---------------------------------------------------------------------------
def test_repl_ask_without_a_question_reports_usage():
    result = session(["/ask", "/esc"])
    assert result.returncode == 0
    assert "usage: /ask [lang:] <question>" in result.stderr


def test_split_ask_lang_reads_the_optional_prefix():
    from lingologos_orchestrator.lllayer_repl import split_ask_lang

    # Two or three letters, a colon, then the question: the code is lowercased.
    assert split_ask_lang("en: what is the square root of 625") == (
        "en", "what is the square root of 625")
    assert split_ask_lang("ZH: 1 + 1") == ("zh", "1 + 1")
    # Without the prefix the question travels unchanged in the default language.
    assert split_ask_lang("quanto fa 1/2 + 1/3") == ("it", "quanto fa 1/2 + 1/3")
    # A longer word is no prefix at all: it stays part of the question.
    assert split_ask_lang("alpha: beta") == ("it", "alpha: beta")


def test_repl_ask_on_a_topology_without_a_gateway_is_refused_honestly():
    result = session(["/ask quanto fa 1/2 + 1/3", "/esc"])
    assert result.returncode == 0
    # The discovery walks up from the declared executable and finds no bundle that
    # carries the gateway capability: the session says so and keeps serving.
    assert "no package carrying the gateway capability" in result.stderr
    assert "gateway answer" not in result.stdout


@pytest.mark.skipif(
    not GENESIS_TOPOLOGY_FILE.is_file(),
    reason="the genesis bundle is not committed: datasets/ stays out of git by policy",
)
def test_repl_ask_shows_the_real_genesis_answer():
    result = run_lllayer(
        ["--interactive", "--topology-config", str(GENESIS_TOPOLOGY_FILE)],
        stdin_text="/ask quanto fa 1/2 + 1/3\n/esc\n",
    )
    assert result.returncode == 0
    assert "gateway answer" in result.stdout
    assert "5/6 (= 0.833333333333)" in result.stdout
    assert "engine: VERIFIED" in result.stdout
    assert "answered in-process" in result.stdout
    # The discovery report goes to stderr, and the engine really answered in-process.
    assert "carries the capability" in result.stderr
    assert "answered in-process via the package pipeline.run of math" in result.stderr


@pytest.mark.skipif(
    not GENESIS_TOPOLOGY_FILE.is_file(),
    reason="the genesis bundle is not committed: datasets/ stays out of git by policy",
)
def test_repl_ask_accepts_an_optional_language_prefix():
    result = run_lllayer(
        ["--interactive", "--topology-config", str(GENESIS_TOPOLOGY_FILE)],
        stdin_text="/ask en: what is the square root of 625\n/esc\n",
    )
    assert result.returncode == 0
    # The prefix names the language; the question behind it is answered as usual.
    assert "gateway answer" in result.stdout
    assert "state: ANSWERED" in result.stdout
    assert "25" in result.stdout
    # The English question was read with the English lexicon, not the Italian one.
    assert "NOT_UNDERSTOOD" not in result.stdout


# ---------------------------------------------------------------------------
# The default gateway: /ask without a topology is served by the built-in engines
# ---------------------------------------------------------------------------
def test_default_gateway_extracts_only_real_expressions():
    from lingologos_orchestrator.default_gateway import candidates

    # The extraction reads symbols: spoken forms are rewritten, then the run of
    # math tokens is what the evaluator sees.
    assert candidates("quanto fa 1/2 + 1/3") == ["1/2+1/3"]
    assert candidates("square root of 625") == ["sqrt(625)"]
    assert candidates("50% of 200") == ["(50/100)*200"]
    # A bare number in an unrelated sentence is never an expression.
    assert candidates("HTTP 404 not found") == []
    assert candidates("the value of x is unknown") == []


def test_default_gateway_answers_exact_arithmetic():
    from lingologos_orchestrator.default_gateway import DefaultGateway

    gateway = DefaultGateway()
    outcome = gateway.run("quanto fa 1/2 + 1/3")
    assert outcome["path"] == "direct"
    assert outcome["final"]["state"] == "ANSWERED"
    assert outcome["final"]["answer"] == "5/6 (= 0.833333333333)"
    assert outcome["final"]["engine_status"] == "VERIFIED"
    assert outcome["final"]["assurance"] == 2
    assert outcome["final"]["domain"] == "math"
    assert outcome["detected"] is True

    # Precedence, parentheses, powers and the spoken forms all serve.
    assert gateway.run("what is 2 + 3 * 4")["final"]["answer"] == "14"
    assert gateway.run("(2 + 3) * 4")["final"]["answer"] == "20"
    assert gateway.run("2^10")["final"]["answer"] == "1024"
    assert gateway.run("sqrt(625)")["final"]["answer"] == "25"
    assert gateway.run("square root of 625")["final"]["answer"] == "25"
    assert gateway.run("radice quadrata di 625")["final"]["answer"] == "25"
    assert gateway.run("50% of 200")["final"]["answer"] == "100"
    assert gateway.run("50% di 200")["final"]["answer"] == "100"
    assert gateway.run("2^-1")["final"]["answer"] == "1/2 (= 0.500000000000)"


def test_default_gateway_marks_approximate_answers():
    from lingologos_orchestrator.default_gateway import DefaultGateway

    gateway = DefaultGateway()
    outcome = gateway.run("sqrt(2)")
    assert outcome["final"]["state"] == "ANSWERED"
    assert outcome["final"]["engine_status"] == "PARTIAL"
    assert outcome["final"]["assurance"] == 1
    # An approximate answer says so, never a silent rounding.
    assert outcome["final"]["answer"].endswith("(approximate)")
    assert "approximate" in outcome["reply"]


def test_default_gateway_refuses_what_it_cannot_serve():
    from lingologos_orchestrator.default_gateway import DefaultGateway

    gateway = DefaultGateway()
    for question in ("hello world", "HTTP 404", "qual e il senso della vita"):
        outcome = gateway.run(question)
        assert outcome["final"]["state"] == "NOT_UNDERSTOOD"
        assert outcome["detected"] is False


def test_default_gateway_reports_an_expression_without_a_value():
    from lingologos_orchestrator.default_gateway import DefaultGateway

    gateway = DefaultGateway()
    division = gateway.run("quanto fa 1/0")
    assert division["final"]["state"] == "NOT_ANSWERABLE"
    assert "division by zero" in division["reply"]
    root = gateway.run("sqrt(-4)")
    assert root["final"]["state"] == "NOT_ANSWERABLE"
    assert "negative" in root["reply"]


def test_default_gateway_checks_smt_blocks_with_the_builtin_verifier():
    from lingologos_orchestrator.default_gateway import DefaultGateway

    gateway = DefaultGateway()
    sat = gateway.run("(declare-const x Int) (assert (> x 2)) (check-sat)")
    assert sat["final"]["state"] == "ANSWERED"
    assert sat["final"]["answer"] == "SAT"
    assert sat["final"]["domain"] == "logic"

    unsat = gateway.run("(declare-const x Int) (assert (> x 5)) (assert (< x 2)) (check-sat)")
    assert unsat["final"]["answer"] == "UNSAT"

    # The prose around the block is ignored by the balanced scan.
    prose = gateway.run("is it satisfiable: (declare-const y Int) (assert true) (check-sat)")
    assert prose["final"]["answer"] == "SAT"


def test_repl_banner_announces_the_default_gateway_without_a_topology():
    result = run_lllayer(["--interactive"], stdin_text="/esc\n")
    assert result.returncode == 0
    assert "/ask is served by the built-in default gateway" in result.stdout


def test_repl_ask_without_a_topology_is_served_by_the_default_gateway():
    result = run_lllayer(
        ["--interactive"], stdin_text="/ask quanto fa 1/2 + 1/3\n/esc\n")
    assert result.returncode == 0
    assert "gateway answer" in result.stdout
    assert "5/6 (= 0.833333333333)" in result.stdout
    assert "state: ANSWERED" in result.stdout
    # The engines served in-process and the session names the gateway honestly.
    assert "answered in-process" in result.stdout
    assert "built-in default gateway" in result.stdout
    assert "default gateway: no topology declared" in result.stderr


def test_repl_default_gateway_refuses_a_non_question():
    result = run_lllayer(["--interactive"], stdin_text="/ask hello world\n/esc\n")
    assert result.returncode == 0
    assert "gateway answer" in result.stdout
    assert "NOT_UNDERSTOOD" in result.stdout
    assert "no arithmetic expression or SMT-LIB block" in result.stdout


# ---------------------------------------------------------------------------
# The /status command: what the session loaded and which gateway serves
# ---------------------------------------------------------------------------
def test_repl_status_without_a_topology_names_the_default_gateway():
    result = run_lllayer(["--interactive"], stdin_text="/status\n/esc\n")
    assert result.returncode == 0
    assert "lllayer session status:" in result.stdout
    assert "topology: none declared" in result.stdout
    assert "the built-in default gateway will serve the first /ask" in result.stdout
    assert "format: tree" in result.stdout
    assert "sentences routed: 0" in result.stdout


def test_repl_status_with_a_topology_names_the_loaded_session():
    result = session(["/status", "/esc"])
    assert result.returncode == 0
    assert "topology: lingologos-multiagent-01" in result.stdout
    assert "3 nodes, 6 declared routes" in result.stdout
    assert "gateway: discovered at the first /ask" in result.stdout


def test_repl_status_after_an_ask_names_the_gateway_that_served():
    result = run_lllayer(
        ["--interactive"], stdin_text="/ask 2+2\n/status\n/esc\n")
    assert result.returncode == 0
    assert "the built-in default gateway (serves every /ask)" in result.stdout
    # An ask is not a routed sentence: the routing counter stays honest.
    assert "sentences routed: 0" in result.stdout


# ---------------------------------------------------------------------------
# The answer receipt: every /ask answer carries a copyable record
# ---------------------------------------------------------------------------
def test_answer_receipt_renders_a_stable_copyable_block():
    from lingologos_orchestrator.answer_receipt import build_receipt, render_receipt
    from lingologos_orchestrator.default_gateway import DefaultGateway

    gateway = DefaultGateway()
    outcome = gateway.run("quanto fa 1/2 + 1/3")
    receipt = build_receipt(outcome, gateway.package_name, 0.123, "it")
    assert receipt["question"] == "quanto fa 1/2 + 1/3"
    assert receipt["answer"] == "5/6 (= 0.833333333333)"
    assert receipt["state"] == "ANSWERED"
    assert receipt["engine"] == "VERIFIED"
    assert receipt["lang"] == "it"
    assert receipt["gateway"] == "the built-in default gateway"
    lines = render_receipt(receipt)
    assert lines[0].startswith("--- answer receipt")
    assert lines[-1].startswith("---")
    # The keys print in the stable order the receipt promises, one per line.
    order = [line.split(":")[0].strip() for line in lines[1:-1]]
    assert order == ["question", "lang", "answer", "state",
                     "engine", "assurance", "seconds", "gateway"]


def test_answer_receipt_falls_back_when_the_bundle_asks_no_engine():
    """The math-shape outcome: the pipeline answers without engine asks, so the outcome
    carries no question of its own and the verdict status IS the engine state. The
    receipt keeps its promise by restating what the session knows."""
    from lingologos_orchestrator.answer_receipt import build_receipt

    outcome = {
        "dossier": {},
        "records": [],
        "final": {"status": "VERIFIED", "assurance": 3, "answer": {2, 3},
                  "answer_text": "{2, 3}", "reasons": [], "detected": []},
    }
    receipt = build_receipt(outcome, "lingologos_math", 0.247, "it",
                            question="solve x^2 - 5*x + 6 = 0 for x")
    assert receipt["question"] == "solve x^2 - 5*x + 6 = 0 for x"
    assert receipt["answer"] == "{2, 3}"
    assert receipt["state"] == "VERIFIED"
    assert receipt["engine"] == "VERIFIED"
    assert receipt["assurance"] == 3


def test_engines_line_names_the_way_the_answer_served(capsys):
    """The route lines are honest about all three ways an answer can serve: engine asks
    answered in-process, the bundled subprocess ask, and a bundle whose pipeline
    answered in this process without any engine ask at all."""
    from lingologos_orchestrator.lllayer_repl import print_gateway_answer

    outcome = {"path": "direct", "reply": "r", "final": {"status": "VERIFIED"}}

    class _Gateway:
        package_name = "fake"

        def __init__(self, inlined, subprocess_asks):
            self.inlined = inlined
            self.subprocess_asks = subprocess_asks

    print_gateway_answer(outcome, _Gateway({("math", "direct"): "the package pipeline.run"},
                                           0), 0.1, "tree", "it", "q")
    assert "answered in-process via the package pipeline.run" in capsys.readouterr().out

    print_gateway_answer(outcome, _Gateway({}, 2), 0.1, "tree", "it", "q")
    assert "every ask ran the bundled subprocess ask" in capsys.readouterr().out

    print_gateway_answer(outcome, _Gateway({}, 0), 0.1, "tree", "it", "q")
    assert "no engine ask went through the bridge" in capsys.readouterr().out


def test_repl_ask_carries_a_copyable_receipt():
    result = run_lllayer(
        ["--interactive"], stdin_text="/ask quanto fa 1/2 + 1/3\n/esc\n")
    assert result.returncode == 0
    assert "--- answer receipt" in result.stdout
    assert "question:" in result.stdout
    assert "5/6 (= 0.833333333333)" in result.stdout
    assert "the built-in default gateway" in result.stdout


def test_repl_ask_receipt_appears_in_json_format_too():
    result = run_lllayer(
        ["--interactive"], stdin_text="/format json\n/ask 2+2\n/esc\n")
    assert result.returncode == 0
    assert '"receipt"' in result.stdout
    assert '"question": "2+2"' in result.stdout


def test_repl_ask_refusal_still_carries_a_receipt():
    result = run_lllayer(["--interactive"], stdin_text="/ask hello world\n/esc\n")
    assert result.returncode == 0
    assert "--- answer receipt" in result.stdout
    assert "NOT_UNDERSTOOD" in result.stdout


# ---------------------------------------------------------------------------
# The session history: /history, /again and /export
# ---------------------------------------------------------------------------
def test_session_history_records_and_exports(tmp_path):
    from lingologos_orchestrator.session_history import SessionHistory

    history = SessionHistory()
    assert history.last() is None
    history.record_route("passa da alfa a beta", "( Transition alfa beta )")
    history.record_ask("2+2", "it", "4")
    assert len(history.entries) == 2
    assert history.last()["kind"] == "ask"
    out = tmp_path / "h.jsonl"
    assert history.export_jsonl(out) == 2
    lines = out.read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0]) == {
        "kind": "route", "input": "passa da alfa a beta",
        "lang": "", "result": "( Transition alfa beta )",
    }
    assert json.loads(lines[1])["kind"] == "ask"


def test_repl_history_is_empty_at_first():
    result = run_lllayer(["--interactive"], stdin_text="/history\n/esc\n")
    assert result.returncode == 0
    assert "has not routed or asked anything yet" in result.stderr


def test_repl_history_lists_routes_and_asks():
    result = run_lllayer(
        ["--interactive"],
        stdin_text="notifica l utente\n/ask 2+2\n/history\n/esc\n",
    )
    assert result.returncode == 0
    assert "session history (2 entries):" in result.stdout
    assert "route: notifica l utente" in result.stdout
    assert "ask: 2+2" in result.stdout


def test_repl_again_replays_the_last_routed_sentence():
    result = run_lllayer(
        ["--interactive"], stdin_text="notifica l utente\n/again\n/esc\n")
    assert result.returncode == 0
    assert "repeating: notifica l utente" in result.stderr
    # The route ran twice: the tree appears twice.
    assert result.stdout.count("( Transition StateA StateB )") == 2


def test_repl_again_replays_the_last_ask():
    result = run_lllayer(
        ["--interactive"], stdin_text="/ask 2+2\n/again\n/esc\n")
    assert result.returncode == 0
    assert "repeating:" in result.stderr
    # The ask ran twice: the gateway answer header appears twice.
    assert result.stdout.count("gateway answer") == 2


def test_repl_again_without_anything_says_so():
    result = run_lllayer(["--interactive"], stdin_text="/again\n/esc\n")
    assert result.returncode == 0
    assert "nothing to repeat yet" in result.stderr


def test_repl_export_writes_the_history_as_jsonl(tmp_path):
    out = tmp_path / "history.jsonl"
    result = run_lllayer(
        ["--interactive"],
        stdin_text="notifica l utente\n/ask 2+2\n/export " + str(out) + "\n/esc\n",
    )
    assert result.returncode == 0
    assert "exported 2 entries to " in result.stdout
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["kind"] == "route"
    assert first["input"] == "notifica l utente"
    second = json.loads(lines[1])
    assert second["kind"] == "ask"
    assert second["input"] == "2+2"


def test_repl_export_without_a_path_shows_usage():
    result = run_lllayer(["--interactive"], stdin_text="/export\n/esc\n")
    assert result.returncode == 0
    assert "usage: /export <path>" in result.stderr


# ---------------------------------------------------------------------------
# Micro UX: completions, closest-command hints, help examples
# ---------------------------------------------------------------------------
def test_command_completions_offer_the_command_stems():
    from lingologos_orchestrator.lllayer_repl import (
        INTERNAL_COMMANDS,
        command_completions,
    )

    assert command_completions("/st") == ["/status"]
    # A stem that is a prefix of two commands offers both, in declaration order.
    assert command_completions("/h") == ["/help", "/history"]
    # A bare slash offers every command; a non-command stem offers nothing.
    assert command_completions("/") == list(INTERNAL_COMMANDS)
    assert command_completions("/zz") == []
    assert command_completions("status") == []


def test_closest_command_hints_the_nearest_spelling():
    from lingologos_orchestrator.lllayer_repl import closest_command

    assert closest_command("/stat") == "/status"
    assert closest_command("/hist") == "/history"
    # A token far from every command gets no hint at all.
    assert closest_command("/foo") == ""
    assert closest_command("/zzzz") == ""


def test_repl_unknown_command_suggests_the_closest_one():
    result = session(["/stat", "/esc"])
    assert result.returncode == 0
    assert "unknown command: /stat" in result.stderr
    assert "did you mean /status?" in result.stderr


def test_repl_unknown_command_without_a_near_one_keeps_the_plain_hint():
    result = session(["/zzzz", "/esc"])
    assert result.returncode == 0
    assert "unknown command: /zzzz" in result.stderr
    assert "try /help" in result.stderr
    assert "did you mean" not in result.stderr


def test_repl_help_shows_examples():
    result = session(["/help", "/esc"])
    assert result.returncode == 0
    assert "examples:" in result.stdout
    assert "/ask 2+2" in result.stdout
    assert "/export session.jsonl" in result.stdout


# ---------------------------------------------------------------------------
# The gate: scripted launches never see the REPL
# ---------------------------------------------------------------------------
BASE_ENVELOPE = {
    "sender": "agente_beta",
    "recipient": "agente_alfa",
    "turn": 1,
    "volatileState": {"internalTimeTick": 3},
    "payload": {
        "naturalLanguage": "Proposal for transition.",
        "abstractSyntaxTree": "(Transition StateA StateB)",
        "smtConstraints": {"declarations": [], "assertions": ["(assert true)"], "z3Status": "sat"},
    },
}


def test_piped_stdin_without_interactive_never_opens_the_repl():
    result = run_lllayer(
        [
            "--node-id", "agente_alfa",
            "--node-dir", str(REPO_ROOT / "datasets" / "agente_alfa"),
            "--topology-config", str(TOPOLOGY_FILE),
        ],
        stdin_text=json.dumps(BASE_ENVELOPE),
    )
    assert result.returncode == 0
    assert "interactive query mode" not in result.stdout
    envelope = json.loads(result.stdout)
    assert envelope["sender"] == "agente_alfa"


def test_one_shot_flag_keeps_the_classic_query_behaviour():
    result = run_lllayer(
        ["--one-shot", "--data", "notifica l utente", "--format", "tree"],
        stdin_text="",
    )
    assert result.returncode == 0
    assert "interactive query mode" not in result.stdout
    assert result.stdout.strip() == "( Transition StateA StateB )"