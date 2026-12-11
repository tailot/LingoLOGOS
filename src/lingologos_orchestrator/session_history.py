"""The session history: what this session routed and asked, and how to replay it.

Every routed sentence and every asked question is recorded here, in the order
they happened, as one flat entry: ``kind`` (``route`` or ``ask``), ``input``
(the sentence or the question), ``lang`` (the language prefix of an ask, empty
for a route) and ``result`` (a one-line summary: the tree of a route, the
answer of an ask or its state when it carries none).

The history lives in the session and is never persisted on its own: ``/history``
shows it, ``/again`` replays the last entry and ``/export`` writes it out as
JSON Lines, one object per line, only when the session is asked to. Keeping it
in memory and exporting explicitly is the honest default -- a session log is
the user's to keep, not the tool's to scatter across the disk.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union


class SessionHistory:
    """The ordered record of one session's routes and asks."""

    def __init__(self) -> None:
        self.entries: List[Dict[str, Any]] = []

    def record(self, kind: str, text: str, lang: str, result: str) -> None:
        """Appends one entry; ``kind`` is ``route`` or ``ask``."""
        self.entries.append(
            {"kind": kind, "input": text, "lang": lang, "result": result}
        )

    def record_route(self, sentence: str, tree: str) -> None:
        """Records a sentence the session routed, with the tree it produced."""
        self.record("route", sentence, "", tree)

    def record_ask(self, question: str, lang: str, result: str) -> None:
        """Records a question the session asked, with its answer or state."""
        self.record("ask", question, lang, result)

    def last(self) -> Optional[Dict[str, Any]]:
        """Returns the most recent entry, or None when nothing happened yet."""
        return self.entries[-1] if self.entries else None

    def export_jsonl(self, path: Union[str, Path]) -> int:
        """Writes every entry as one JSON object per line; returns the count."""
        with open(path, "w", encoding="utf-8") as handle:
            for entry in self.entries:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return len(self.entries)