"""The query worker: ask one tool of the workspace a question, without freezing the chat.

A datasets chat question runs a live session, so the answer can take tens of seconds.
That makes it a worker job: the panel starts a :class:`QueryWorker`, the program runs as
a separate process with a bounded wait, and the whole of its output comes back through
one signal when the tool is done.

The command itself is planned by :func:`build_query_plan` from profile data only: the
interpreter of the workbench, the tool path the workspace scan found, the question as an
argument, and the machine readable flag the profile names. The tool inherits nothing of
the interface and the interface imports nothing of the tool.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

from PyQt6.QtCore import QThread, pyqtSignal

from gui.model.profile import load_profile

from .runner import NO_WINDOW_FLAGS, ToolPlan, python_path_for


def build_query_plan(
    root: Path, script: Path, question: str, extra_args: Optional[List[str]] = None
) -> ToolPlan:
    """Plan one chat question: the tool as an argument, never as an import.

    Extra arguments the user typed go before the question, so the tool reads them as
    its own options and the question stays the one positional argument.
    """
    root = Path(root)
    profile = load_profile(root)
    args = [str(script), *(extra_args or []), str(question)]
    if profile.query_json_flag:
        args.append(profile.query_json_flag)
    return ToolPlan(
        label=f"query {Path(script).parent.parent.name}",
        program=sys.executable,
        args=args,
        cwd=str(root),
        env={"PYTHONPATH": python_path_for(root)},
    )


class QueryWorker(QThread):
    """Run one query tool to completion and report all of its output in one signal."""

    answered = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, plan: ToolPlan, timeout_seconds: float = 180.0, parent=None) -> None:
        super().__init__(parent)
        self._plan = plan
        self._timeout = max(1.0, float(timeout_seconds))
        self._process: Optional[subprocess.Popen] = None

    @property
    def plan(self) -> ToolPlan:
        return self._plan

    def run(self) -> None:  # noqa: D401 - QThread entry point
        plan = self._plan
        try:
            environment = dict(os.environ)
            environment.update(plan.env)
            self._process = subprocess.Popen(
                [plan.program, *plan.args],
                cwd=plan.cwd or None,
                env=environment,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=NO_WINDOW_FLAGS,
            )
        except OSError as exc:
            self.failed.emit(f"cannot start {Path(plan.args[0]).name if plan.args else plan.program}: {exc}")
            return
        try:
            output, _rest = self._process.communicate(timeout=self._timeout)
        except subprocess.TimeoutExpired:
            self.stop()
            try:
                self._process.communicate(timeout=5.0)
            except (subprocess.TimeoutExpired, OSError):
                self._process.kill()
            self.failed.emit(
                f"the tool did not answer within {int(self._timeout)} seconds and was stopped"
            )
            return
        code = int(self._process.wait())
        text = (output or "").strip()
        if code != 0 and not text:
            self.failed.emit(f"the tool exited with code {code} and printed nothing")
            return
        self.answered.emit(text if text else f"(no output, exit code {code})")

    def stop(self) -> None:
        """Ask the tool to stop; the wait in run reports the outcome."""
        process = self._process
        if process is not None and process.poll() is None:
            try:
                process.terminate()
            except OSError:
                pass


__all__ = ["QueryWorker", "build_query_plan"]
