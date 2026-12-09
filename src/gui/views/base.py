"""The frame every module panel repeats, written once.

Each panel under ``gui.views`` shows its own subject inside the same shell: a strip of
status chips along the bottom, a channel to the shared log console of the workbench, and
one or more worker threads it started and has to hand back when the shell closes. Before
this module every panel carried its own copy of all three, so a change to the shutdown
rule or to the chip strip had to be repeated panel by panel.

:class:`PanelBase` owns that shared part and nothing else: it never decides what a panel
draws. It creates the root layout of the panel, keeps the reference to the workspace the
panel works on, offers ``attach_console`` and ``_say`` for the log, ``chip_strip`` for the
status row, and a small registry of worker slots whose default ``stop_worker`` walks the
slots in the order the panel declared them through
:func:`gui.workers.shutdown.shutdown_thread`. A panel with an unusual thread, or with
something of its own to release, overrides ``stop_worker`` and stays free to.

The panel classes keep their own public names: this base class is an implementation
detail of ``gui.views``, and the shell still drives panels through the same three hooks
it always used (``attach_console``, ``refresh``, ``stop_worker``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from PyQt6.QtWidgets import QVBoxLayout, QWidget

from .. import widgets
from ..paths import Workspace, open_workspace
from ..workers import shutdown_threads


class PanelBase(QWidget):
    """Shared layout root, log channel, chip strip and worker shutdown for a panel."""

    def __init__(self, workspace: Optional[Workspace] = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.workspace = workspace or open_workspace(Path.cwd())
        self.console: Optional[widgets.LogConsole] = None
        self.status: Optional[widgets.Chip] = None
        self.worker_slots: Dict[str, Any] = {}
        self.root = QVBoxLayout(self)
        self.root.setContentsMargins(8, 8, 8, 8)

    # --- log console ---------------------------------------------------------
    def attach_console(self, console: widgets.LogConsole) -> None:
        """Take the log console the shell docks, which is where this panel writes."""
        self.console = console

    def _say(self, message: str, level: str = "info") -> None:
        """Write one line to the shared console, and stay silent when there is none."""
        if self.console is not None:
            self.console.log(message, level)

    # --- status chips --------------------------------------------------------
    def chip_strip(
        self,
        chips: Sequence[widgets.Chip],
        note: Optional[str] = None,
        status_text: Optional[str] = None,
    ) -> widgets.ToolRow:
        """Build the bottom row: the status chips of this panel, then a trailing item.

        A panel that ends its strip with a free text note passes ``note``; a panel that
        ends it with the single chip that says what it is doing passes ``status_text``,
        which lands on ``self.status`` for the shell and for the tests to read.
        """
        row = widgets.ToolRow()
        for chip in chips:
            row.add(chip)
        row.add_spacer()
        if note is not None:
            row.add_label(note)
        if status_text is not None:
            self.status = widgets.Chip(status_text)
            row.add(self.status)
        return row

    # --- worker threads ------------------------------------------------------
    def claim_workers(self, *names: str) -> None:
        """Reserve the worker slots of this panel, in the order they are shut down."""
        for name in names:
            self.worker_slots.setdefault(name, None)
            setattr(self, name, None)

    def own_worker(self, name: str, worker: Any) -> Any:
        """Put a started worker into a slot this panel owns, and hand it back."""
        setattr(self, name, worker)
        self.worker_slots[name] = worker
        return worker

    def stop_worker(self) -> None:
        """Interrupt every worker this panel started, wait for it, and never drop one.

        A worker that refuses to come back is named in the console: the person closing
        the window deserves to know which thread outlived the panel, not just that the
        close was slow.
        """
        stuck = shutdown_threads(self.worker_slots.values())
        if stuck:
            self._say(f"a worker thread did not come back: {stuck}", "warn")


__all__ = ["PanelBase"]
