"""The datasets chat: tool discovery, answer parsing, saved history, and the query worker.

Covers:
  1. The profile keys that drive the module: the tool pattern, the machine readable flag,
     and the bounded wait, with the workbench.json merge able to change or disable them.
  2. Discovery: only tools that exist on disk are offered, named by their dataset.
  3. Parsing: the JSON record a tool prints, found anywhere in its output, and the
     defensive reading of the answer and the state out of that record.
  4. The saved conversation: recorded at once, read back whole, a broken file reported
     rather than fatal, and a bound on how much is kept.
  5. The query plan: the workbench interpreter, the tool as an argument, the profile
     flag, and the injected PYTHONPATH, with nothing of the project imported.
  6. The worker end to end: a stub tool answering with log lines then JSON, a stub that
     fails, and a stub that never answers and is stopped by the timeout.
"""

import json
import sys
from pathlib import Path

import pytest
from PyQt6.QtCore import Qt

from gui.model.chatlog import (
    ChatLog,
    answer_text,
    discover_query_tools,
    parse_answer,
    status_of,
)
from gui.model.profile import (
    DEFAULT_QUERY_JSON_FLAG,
    DEFAULT_QUERY_TIMEOUT_SECONDS,
    DEFAULT_QUERY_TOOL_GLOB,
    load_profile,
)
from gui.workers.query import QueryWorker, build_query_plan

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """A minimal fake workspace: root markers plus one dataset offering one tool."""
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'fake'\n", encoding="utf-8")
    (tmp_path / "src").mkdir()
    tool = tmp_path / "datasets" / "alpha" / "tools"
    tool.mkdir(parents=True)
    (tool / "ask.py").write_text("print('nothing here yet')\n", encoding="utf-8")
    return tmp_path


# --------------------------------------------------------------------------- profile keys
def test_the_profile_names_the_chat_defaults_and_a_workspace_can_change_them(workspace):
    profile = load_profile(workspace)
    assert profile.query_tool_glob == DEFAULT_QUERY_TOOL_GLOB
    assert profile.query_json_flag == DEFAULT_QUERY_JSON_FLAG
    assert profile.query_timeout_seconds == DEFAULT_QUERY_TIMEOUT_SECONDS
    assert profile.has_query_tools
    (workspace / "workbench.json").write_text(
        json.dumps({"query_tool_glob": "", "query_timeout_seconds": 30}),
        encoding="utf-8",
    )
    changed = load_profile(workspace)
    assert not changed.has_query_tools, "an empty pattern switches the module off"
    assert changed.query_timeout_seconds == 30


# ------------------------------------------------------------------------- tool discovery
def test_only_tools_that_exist_are_offered(workspace):
    tools = discover_query_tools(workspace)
    assert [tool.name for tool in tools] == ["alpha"]
    assert tools[0].script == workspace / "datasets" / "alpha" / "tools" / "ask.py"


def test_a_disabled_pattern_offers_nothing(workspace):
    (workspace / "workbench.json").write_text('{"query_tool_glob": ""}', encoding="utf-8")
    assert discover_query_tools(workspace) == []


# ---------------------------------------------------------------------- answer parsing
def test_a_record_is_found_after_any_amount_of_progress_lines():
    record, log = parse_answer("thinking\nlooking up\n{'answer': 'five'}".replace("'", '"'))
    assert record == {"answer": "five"}
    assert log == "thinking\nlooking up"


def test_output_without_a_json_object_is_all_log():
    record, log = parse_answer("the answer is five, in prose")
    assert record is None
    assert log == "the answer is five, in prose"


def test_a_broken_object_is_left_as_log_and_never_raises():
    record, _log = parse_answer("progress\n{'answer': 'unclosed")
    assert record is None


def test_a_top_level_array_is_not_taken_for_a_record():
    record, log = parse_answer("[1, 2, 3]")
    assert record is None
    assert log == "[1, 2, 3]"


def test_the_answer_line_is_read_defensively_from_the_record():
    assert answer_text({"answer": " 5/6 "}) == "5/6"
    assert answer_text({"final state": "ANSWERED"}) == "ANSWERED"
    assert "unknown thing" in answer_text({"unknown thing": 1})
    assert status_of({"final_state": "ANSWERED"}) == "ANSWERED"
    assert status_of({"nothing": 1}) == ""


# ----------------------------------------------------------------------- saved history
def test_the_conversation_is_saved_at_once_and_read_back_whole(tmp_path):
    log = ChatLog(tmp_path / "chat" / "conversations.json")
    log.load()
    log.record("alpha", "what is five?", "five", "ANSWERED", "--lang it")
    again = ChatLog(tmp_path / "chat" / "conversations.json")
    again.load()
    assert again.problems == ()
    assert len(again.exchanges) == 1
    exchange = again.exchanges[0]
    assert exchange["dataset"] == "alpha"
    assert exchange["question"] == "what is five?"
    assert exchange["answer"] == "five"
    assert exchange["state"] == "ANSWERED"
    assert exchange["params"] == "--lang it"
    assert exchange["stamp"]


def test_a_broken_history_file_is_reported_and_the_module_stays_usable(tmp_path):
    path = tmp_path / "conversations.json"
    path.write_text("{ this is not json", encoding="utf-8")
    log = ChatLog(path)
    assert log.load() == []
    assert log.problems, "the reason is kept where the panel can show it"
    log.record("alpha", "next question", "next answer")
    again = ChatLog(path)
    assert again.load(), "recording repairs the file"
    assert again.problems == ()


def test_the_history_keeps_a_bound_on_exchanges(tmp_path):
    from gui.model.chatlog import MAX_EXCHANGES

    log = ChatLog(tmp_path / "c.json")
    for index in range(MAX_EXCHANGES + 10):
        log.record("alpha", f"q{index}", f"a{index}")
    assert len(log.exchanges) == MAX_EXCHANGES
    assert log.exchanges[0]["question"] == f"q{10}"


def test_the_history_of_a_workspace_lives_in_its_runtime_folder(workspace):
    log = ChatLog.for_workspace(workspace)
    assert workspace.name in str(log.path)
    assert "chat" in log.path.parts


def test_a_saved_conversation_is_never_scanned_as_a_transcript(workspace):
    from gui.paths import open_workspace

    log = ChatLog.for_workspace(workspace)
    log.load()
    log.record("alpha", "what is five?", "five", "ANSWERED")
    scan = open_workspace(workspace).scan
    paths = [artifact.path for artifact in scan.get("transcript", [])]
    assert log.path not in paths, "a saved chat is not a session transcript"


# ------------------------------------------------------------------------- query worker
def test_the_plan_runs_the_tool_as_an_argument_of_the_workbench_interpreter(workspace):
    tool = discover_query_tools(workspace)[0]
    plan = build_query_plan(workspace, tool.script, "what is five?")
    assert plan.program == sys.executable
    assert plan.args == [str(tool.script), "what is five?", DEFAULT_QUERY_JSON_FLAG]
    assert plan.cwd == str(workspace)
    assert plan.env["PYTHONPATH"].startswith(str(workspace / "src"))


def test_extra_arguments_go_before_the_question_which_stays_positional(workspace):
    tool = discover_query_tools(workspace)[0]
    plan = build_query_plan(workspace, tool.script, "what is five?", ["--lang", "it", "--max", "5"])
    assert plan.args == [
        str(tool.script),
        "--lang",
        "it",
        "--max",
        "5",
        "what is five?",
        DEFAULT_QUERY_JSON_FLAG,
    ]


def test_a_stub_tool_receives_the_extra_arguments(workspace):
    script = make_tool(
        workspace,
        "import sys\n"
        "print('|'.join(sys.argv[1:]))\n"
        "sys.exit(0)\n",
    )
    plan = build_query_plan(workspace, script, "hi", ["--lang", "it"])
    worker = QueryWorker(plan, 60.0)
    received = capture(worker)
    assert wait_for(worker)
    assert received["answered"] == "--lang|it|hi|--json"


STUB_ANSWER = (
    "import sys, json\n"
    "print('session warming up')\n"
    "print(json.dumps({'answer': 'five sixths', 'final state': 'ANSWERED'}))\n"
    "sys.exit(0)\n"
)
STUB_FAIL = "import sys\nsys.stderr.write('the engine refused\\n')\nsys.exit(3)\n"
STUB_HANG = "import time\ntime.sleep(30)\n"


def make_tool(workspace: Path, source: str) -> Path:
    script = workspace / "datasets" / "alpha" / "tools" / "ask.py"
    script.write_text(source, encoding="utf-8")
    return script


def wait_for(worker: QueryWorker, timeout_ms: int = 30000) -> bool:
    """Pump the thread to completion without an event loop: the test owns the wait."""
    worker.start()
    return worker.wait(timeout_ms)


def capture(worker: QueryWorker):
    received = {"answered": None, "failed": None}
    direct = Qt.ConnectionType.DirectConnection
    worker.answered.connect(lambda text: received.__setitem__("answered", text), direct)
    worker.failed.connect(lambda text: received.__setitem__("failed", text), direct)
    return received


def test_a_stub_tool_answers_and_the_whole_output_comes_back(workspace):
    script = make_tool(workspace, STUB_ANSWER)
    worker = QueryWorker(build_query_plan(workspace, script, "what is five?"), 60.0)
    received = capture(worker)
    assert wait_for(worker)
    assert received["failed"] is None
    record, _log = parse_answer(received["answered"])
    assert record["answer"] == "five sixths"
    assert status_of(record) == "ANSWERED"


def test_a_failing_tool_reports_what_it_printed(workspace):
    script = make_tool(workspace, STUB_FAIL)
    worker = QueryWorker(build_query_plan(workspace, script, "boom"), 60.0)
    received = capture(worker)
    assert wait_for(worker)
    assert received["failed"] is None, "output plus a bad exit code still counts as an answer"
    assert "refused" in received["answered"]


def test_a_tool_that_never_answers_is_stopped_by_the_timeout(workspace):
    script = make_tool(workspace, STUB_HANG)
    worker = QueryWorker(build_query_plan(workspace, script, "forever"), 1.0)
    received = capture(worker)
    assert wait_for(worker, 15000)
    assert received["answered"] is None
    assert "did not answer within" in received["failed"]


def test_a_missing_interpreter_fails_loudly_and_early(workspace):
    tool = discover_query_tools(workspace)[0]
    plan = build_query_plan(workspace, tool.script, "hi")
    broken = plan.__class__(
        label="broken", program=str(workspace / "nope.exe"), args=plan.args, cwd=str(workspace)
    )
    worker = QueryWorker(broken, 5.0)
    received = capture(worker)
    assert wait_for(worker, 5000)
    assert received["failed"], "a tool that cannot start is a failure, not a silence"
