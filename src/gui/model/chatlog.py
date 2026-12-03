"""The datasets chat behind the module: tool discovery, answer parsing, saved history.

Three plain, Qt free jobs the chat panel needs and that must stay testable without a
display:

* find the query tools a workspace offers, from the pattern the profile declares, so the
  interface lists datasets without importing or running anything of the project;
* read the answer one of those tools printed: the machine readable record when the tool
  emitted one, and the plain log around it whatever the tool chose to print;
* keep the conversation on disk between runs, as one JSON document under the volatile
  runtime folder of the workspace, so closing the workbench never loses a question.

The record keys are read defensively: the workbench never assumes a tool answers with a
known schema, it only displays what is there. Nothing here knows the project: the names
of the folders and of the flag live in :mod:`gui.model.profile` and arrive as data.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from gui.model.profile import load_profile

# The folder under the runtime state of the workspace where the chat keeps its history,
# and how many exchanges one conversation keeps before the oldest ones fall out.
CHAT_FOLDER = "chat"
CHAT_FILE = "conversations.json"
MAX_EXCHANGES = 400


@dataclass(frozen=True)
class QueryTool:
    """One tool the workspace offers to a question, named by the dataset it belongs to."""

    name: str
    script: Path

    def __str__(self) -> str:
        return self.name


def discover_query_tools(root: Path) -> List[QueryTool]:
    """Query tools this workspace offers, by the profile pattern, sorted by dataset name.

    A tool is only listed when the file actually exists; nothing is run and nothing is
    imported while looking, so an unparseable or half installed dataset simply stays out
    of the list.
    """
    root = Path(root)
    profile = load_profile(root)
    if not profile.query_tool_glob:
        return []
    found: List[QueryTool] = []
    try:
        matches = sorted(root.glob(profile.query_tool_glob))
    except (OSError, ValueError):
        return []
    for script in matches:
        if not script.is_file():
            continue
        found.append(QueryTool(name=script.parent.parent.name, script=script))
    return found


def parse_answer(raw: str) -> Tuple[Optional[Dict[str, Any]], str]:
    """Split the output of one query run into ``(record, log)``.

    The record is the first JSON object the tool printed, found anywhere in the output:
    a tool may write progress lines first and its verdict last. When no object parses,
    the record is ``None`` and everything is the log, which the chat then shows as it is.
    """
    text = (raw or "").strip()
    start = text.find("{")
    if start < 0:
        return None, text
    try:
        value, _end = json.JSONDecoder().raw_decode(text[start:])
    except ValueError:
        return None, text
    if not isinstance(value, dict):
        return None, text
    return value, text[:start].strip()


def answer_text(record: Dict[str, Any]) -> str:
    """The one line the chat shows as the answer, read defensively from the record.

    Keys are tried in order and the first usable one wins; with nothing recognised the
    whole record is shown, because a tool the workbench does not know still gets its
    answer on the screen instead of an empty bubble.
    """
    for key in ("answer", "final answer", "result", "response"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    state = status_of(record)
    if state:
        return state
    return json.dumps(record, indent=2, sort_keys=True)


def status_of(record: Dict[str, Any]) -> str:
    """The final state a record reports, under any of the spellings seen in practice."""
    for key in ("final state", "final_state", "state", "status"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


class ChatLog:
    """The saved conversation: exchanges per dataset, one JSON document per workspace."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.exchanges: List[Dict[str, str]] = []
        self.problems: Tuple[str, ...] = ()

    @classmethod
    def for_workspace(cls, root: Path) -> "ChatLog":
        """The log of one workspace, under its volatile runtime folder."""
        root = Path(root)
        profile = load_profile(root)
        runtime = root / (profile.directory("runtime_state") or "runtime_state")
        return cls(runtime / CHAT_FOLDER / CHAT_FILE)

    def load(self) -> List[Dict[str, str]]:
        """Read the saved exchanges; a broken file is reported, never fatal."""
        self.problems = ()
        if not self.path.is_file():
            self.exchanges = []
            return self.exchanges
        try:
            document = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            self.problems = (f"the saved chat could not be read: {exc}",)
            self.exchanges = []
            return self.exchanges
        items = document.get("exchanges") if isinstance(document, dict) else None
        if not isinstance(items, list):
            self.problems = ("the saved chat holds no exchange list",)
            self.exchanges = []
            return self.exchanges
        self.exchanges = [item for item in items if isinstance(item, dict)]
        return self.exchanges

    def record(
        self, dataset: str, question: str, answer: str, state: str = "", params: str = ""
    ) -> Dict[str, str]:
        """Append one exchange, trim to the bound, and save at once.

        ``params`` keeps the extra arguments the question ran with, so a re-read
        conversation also says how each answer was produced.
        """
        exchange = {
            "dataset": str(dataset),
            "stamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "question": str(question),
            "params": str(params),
            "answer": str(answer),
            "state": str(state),
        }
        self.exchanges.append(exchange)
        if len(self.exchanges) > MAX_EXCHANGES:
            del self.exchanges[: len(self.exchanges) - MAX_EXCHANGES]
        self.save()
        return exchange

    def save(self) -> None:
        """Write the exchanges; a failure to write is kept in ``problems``, not raised."""
        self.problems = ()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps({"exchanges": self.exchanges}, indent=2),
                encoding="utf-8",
            )
        except OSError as exc:
            self.problems = (f"the chat could not be saved: {exc}",)

    def clear(self) -> None:
        """Forget the conversation and rewrite the file empty."""
        self.exchanges = []
        self.save()


__all__ = [
    "CHAT_FILE",
    "CHAT_FOLDER",
    "MAX_EXCHANGES",
    "ChatLog",
    "QueryTool",
    "answer_text",
    "discover_query_tools",
    "parse_answer",
    "status_of",
]
