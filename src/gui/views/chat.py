"""The sixth module: ask a dataset tool a question and read its answer in a chat.

The panel lists the query tools the workspace scan found (the pattern lives in the
workspace profile), takes one question at a time in free text, runs the tool of the
chosen dataset as a separate process through a worker, and shows what came back as an
exchange in a conversation that survives restarts because it is saved in the volatile
runtime folder of the workspace.

The module never speaks to the project in code: it runs the tool with its own
interpreter, reads the text the tool printed, and shows the machine readable record it
finds there, if any. A tool that answers with prose is shown as prose, a tool that
answers with JSON is shown as an answer plus its state; either way nothing here imports
or knows a module of the project.
"""

from __future__ import annotations

import html
import shlex
from typing import Any, List, Optional

from PyQt6.QtWidgets import (
    QComboBox,
    QLineEdit,
    QPushButton,
    QTextBrowser,
)

from gui import widgets
from gui.model.chatlog import (
    ChatLog,
    QueryTool,
    answer_text,
    discover_query_tools,
    parse_answer,
    status_of,
)
from gui.paths import Workspace
from gui.workers.query import QueryWorker, build_query_plan

from .base import PanelBase


class ChatPanel(PanelBase):
    """A text chat over the query tools of the workspace, one exchange at a time."""

    def __init__(self, workspace: Optional[Workspace] = None, parent: Optional[Any] = None) -> None:
        super().__init__(workspace, parent)
        self.tools: List[QueryTool] = []
        self.log = ChatLog.for_workspace(self.workspace.root)
        self._worker_active = False
        self._pending_dataset = ""
        self._pending_question = ""
        self._pending_params = ""
        self.claim_workers("query_worker")
        self._build()
        self.log.load()
        for problem in self.log.problems:
            self._say(problem, "warn")
        self._render_history()
        self.refresh({})

    # --- construction --------------------------------------------------------
    def _build(self) -> None:
        row = widgets.ToolRow()
        row.add_label("Dataset")
        self.combo = QComboBox()
        self.combo.setObjectName("ChatDatasetPicker")
        self.combo.setMinimumWidth(260)
        row.add(self.combo)
        self.button_refresh = QPushButton("Find tools")
        self.button_refresh.clicked.connect(self._find_tools)
        row.add(self.button_refresh)
        row.add_spacer()
        self.root.addWidget(row)

        self.view = QTextBrowser()
        self.view.setObjectName("ChatConversation")
        self.view.setOpenLinks(False)
        self.root.addWidget(self.view, stretch=1)

        ask = widgets.ToolRow()
        self.entry = QLineEdit()
        self.entry.setObjectName("ChatQuestion")
        self.entry.setPlaceholderText("type a question for the selected dataset tool")
        self.entry.returnPressed.connect(self._send)
        ask.add(self.entry)
        self.button_send = QPushButton("Ask")
        self.button_send.clicked.connect(self._send)
        ask.add(self.button_send)
        self.button_stop = QPushButton("Stop")
        self.button_stop.clicked.connect(self._stop)
        self.button_stop.setEnabled(False)
        ask.add(self.button_stop)
        self.root.addWidget(ask)

        options = widgets.ToolRow()
        options.add_label("Extra arguments")
        self.entry_params = QLineEdit()
        self.entry_params.setObjectName("ChatParams")
        self.entry_params.setPlaceholderText("optional flags for the tool, for example --lang it --max 5")
        options.add(self.entry_params)
        self.root.addWidget(options)

        self.chip_tools = widgets.Chip("no tools")
        self.chip_saved = widgets.Chip("chat not saved")
        self.root.addWidget(self.chip_strip([self.chip_tools, self.chip_saved], status_text="idle"))

    # --- panel conventions ---------------------------------------------------
    def refresh(self, scan: Any) -> None:
        """Re-read the tools of the workspace scan and the saved conversation."""
        self._find_tools()

    def handle_stream_event(self, event: Any) -> None:
        """The chat answers questions, it does not follow the stream: nothing to do."""

    def stop_worker(self) -> None:
        """Stop a running tool before the shell closes the panel."""
        worker = self.query_worker
        if worker is not None:
            worker.stop()
        super().stop_worker()

    # --- tools ---------------------------------------------------------------
    def _find_tools(self) -> None:
        self.tools = discover_query_tools(self.workspace.root)
        chosen = self.combo.currentText()
        self.combo.blockSignals(True)
        self.combo.clear()
        for tool in self.tools:
            self.combo.addItem(tool.name)
        if chosen:
            index = self.combo.findText(chosen)
            if index >= 0:
                self.combo.setCurrentIndex(index)
        self.combo.blockSignals(False)
        self.chip_tools.setText(f"{len(self.tools)} query tools" if self.tools else "no query tools")
        self.chip_tools.set_tone("pass" if self.tools else "warn")
        self._sync_buttons()

    def _selected(self) -> Optional[QueryTool]:
        if not self.tools:
            return None
        name = self.combo.currentText()
        for tool in self.tools:
            if tool.name == name:
                return tool
        return self.tools[0]

    # --- one exchange --------------------------------------------------------
    def _send(self) -> None:
        if self._worker_active:
            self._say("a question is already running: stop it first", "warn")
            return
        tool = self._selected()
        if tool is None:
            self._say("this workspace offers no query tools to ask: check the profile pattern", "warn")
            return
        question = self.entry.text().strip()
        if not question:
            return
        params = self.entry_params.text().strip()
        try:
            extra = shlex.split(params) if params else []
        except ValueError as exc:
            self._say(f"the extra arguments are unbalanced: {exc}", "warn")
            return
        timeout = 180.0
        profile = self.workspace.profile
        if profile is not None:
            timeout = float(profile.query_timeout_seconds or 180)
        plan = build_query_plan(self.workspace.root, tool.script, question, extra)
        worker = QueryWorker(plan, timeout)
        worker.answered.connect(self._on_answer)
        worker.failed.connect(self._on_failure)
        worker.finished.connect(self._on_finished)
        self.own_worker("query_worker", worker)
        self._worker_active = True
        self._pending_dataset = tool.name
        self._pending_question = question
        self._pending_params = params
        self._append("question", f"{tool.name}: {question}" + (f"  ({params})" if params else ""))
        self._say(f"asking {self.workspace.relative(tool.script)}: {question}")
        if self.status is not None:
            self.status.setText("running")
        self._sync_buttons()
        self.entry.clear()
        worker.start()

    def _stop(self) -> None:
        worker = self.query_worker
        if worker is not None:
            worker.stop()
            self._say("the question is being stopped", "warn")

    def _on_answer(self, raw: str) -> None:
        record, log = parse_answer(raw)
        state = status_of(record) if record else ""
        if record:
            body = answer_text(record)
            note = f" [state: {state}]" if state else ""
            self._append("answer", body + note)
            if log:
                self._append("log", log)
            self._say(f"the tool answered: {body}", "ok")
        else:
            body = raw or "(the tool printed nothing)"
            self._append("answer", body)
            self._say("the tool answered without a machine readable record", "warn")
        dataset = getattr(self, "_pending_dataset", "") or self.combo.currentText()
        question = getattr(self, "_pending_question", "")
        params = getattr(self, "_pending_params", "")
        self.log.record(dataset, question, body, state, params)
        self._saved_note()

    def _on_failure(self, message: str) -> None:
        self._append("answer", f"(the question failed) {message}")
        self._say(message, "error")

    def _on_finished(self) -> None:
        self._worker_active = False
        if self.status is not None:
            self.status.setText("idle")
        self._sync_buttons()

    # --- rendering -----------------------------------------------------------
    def _append(self, kind: str, text: str) -> None:
        body = html.escape(text).replace("\n", "<br>")
        color = {"question": "#2b6cb0", "answer": "#22543d", "log": "#666666"}.get(kind, "#333333")
        bold = "strong" if kind == "question" else "span"
        self.view.append(f'<p><{bold} style="color:{color}">{body}</{bold}></p>')

    def _render_history(self) -> None:
        self.view.clear()
        for exchange in self.log.exchanges:
            dataset = html.escape(str(exchange.get("dataset", "")))
            stamp = html.escape(str(exchange.get("stamp", "")))
            question = html.escape(str(exchange.get("question", "")))
            params = str(exchange.get("params", ""))
            answer = html.escape(str(exchange.get("answer", "")))
            state = str(exchange.get("state", ""))
            note = f' <span style="color:#666">[{html.escape(state)}]</span>' if state else ""
            tail = f' <span style="color:#888">({html.escape(params)})</span>' if params else ""
            self.view.append(f'<p><strong style="color:#2b6cb0">{stamp} - {dataset}: {question}{tail}</strong></p>')
            self.view.append(f'<p><span style="color:#22543d">{answer}</span>{note}</p>')
        self._saved_note()

    def _saved_note(self) -> None:
        if self.log.problems:
            self.chip_saved.setText("chat not saved")
            self.chip_saved.set_tone("fail")
            return
        count = len(self.log.exchanges)
        self.chip_saved.setText(f"{count} saved exchanges")
        self.chip_saved.set_tone("pass" if count else "")

    def _sync_buttons(self) -> None:
        self.button_send.setEnabled(not self._worker_active and bool(self.tools))
        self.button_stop.setEnabled(self._worker_active)


__all__ = ["ChatPanel"]
