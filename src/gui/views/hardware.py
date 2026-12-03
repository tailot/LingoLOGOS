"""Board and hardware viewer: a tree and a schematic built only from files on disk.

Nothing here is hard coded: the die stack, the routing masks, the pin groups and the
inter die links come from reading the exported SystemVerilog board
(``export_artifacts/visualization_board/**/board_complete.v``), and the layout corner
comes from the netlist, LEF, DEF and GDS artifacts the workspace scan found. The drawing
adapts to however many dies the file declares, so two dies, four dies, eight dies or
sixteen dies go through the same code path.

The fault view is also file derived: a SystemVerilog testbench is parsed for its mesh
masks, its miswire assignments and its verdict lines, and those are exactly the values a
simulation uses to cut a route or swap a wire, so the schematic highlights them.

The module is split along that seam. :mod:`gui.views.schematic` paints the board: the die
cards, the links between them, the zoom and the pulse a stream event drives. This file is
the panel around it: the artifact tree, the derived fault plan, the export card and the
command runners. Every name that used to live here stays importable from here, so the rest
of the workbench and its tests keep saying ``gui.views.hardware``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QBrush
from PyQt6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QPushButton,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from gui.model.exportdoc import ExportManifest, load_manifest
from gui.model.hardware import BoardDescriptor, BoardDie, FaultPlan, load_board, parse_fault_plan

from .. import theme, widgets
from ..paths import Workspace
from ..workers import (
    CommandWorker,
    build_export_plan,
    build_make_plan,
    export_note,
    probe_verilator,
)
from .base import PanelBase
from .schematic import (
    DIE_GAP,
    DIE_HUES,
    DIE_MARGIN,
    HEADER_BAND,
    MAX_DIE_H,
    MAX_DIE_W,
    MAX_ZOOM,
    MIN_DIE_H,
    MIN_DIE_W,
    MIN_TEXT_PT,
    MIN_ZOOM,
    SchematicView,
    VIRTUAL_H,
    VIRTUAL_W,
    ZOOM_STEP,
)

ARTIFACT_ROLES = ("board", "netlist", "lef", "def", "gds", "sdc", "report", "rtl", "testbench", "vcd")
REQUIRED_ROLES = ("board", "netlist", "def", "gds")
# A board description reaches the schematic through two documents: the exported Verilog
# wrapper, and the die document config/topology.json that the export itself reads.
BOARD_SUFFIXES = tuple(widgets.HDL_SUFFIXES) + tuple(widgets.TOPOLOGY_SUFFIXES)

_CELL_BRUSHES: Dict[str, QBrush] = {}


def cell_brush(tone: str) -> QBrush:
    """Shared foreground brush for a status tone of a list or tree row.

    A panel fills a colour on every row it rebuilds, and a fresh QBrush per cell costs a
    colour lookup and an allocation each time. The palette is fixed for the life of the
    process, so one brush per palette key is enough and the pixels stay identical.
    """
    brush = _CELL_BRUSHES.get(tone)
    if brush is None:
        brush = QBrush(theme.color(tone))
        _CELL_BRUSHES[tone] = brush
    return brush


# ---------------------------------------------------------------------------
# Panel
# ---------------------------------------------------------------------------
class HardwarePanel(PanelBase):
    """Board module: artifact tree, schematic, derived fault plan, export and runners."""

    board_requested = pyqtSignal(object)
    source_requested = pyqtSignal(str)
    rescan_requested = pyqtSignal()

    def __init__(self, workspace: Optional[Workspace] = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(workspace, parent)
        self.board: Optional[BoardDescriptor] = None
        self.plan: Optional[FaultPlan] = None
        self.manifest: Optional[ExportManifest] = None
        self.claim_workers("worker", "export_worker")
        self.tool_plans: Dict[str, Any] = {}
        self.export_plan: Any = None
        self.export_dry_plan: Any = None
        self._build()
        self._probe_tools()
        self._probe_export()

    # --- layout --------------------------------------------------------------
    def _build(self) -> None:
        self.root.addLayout(self._toolbar())

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["element", "detail"])
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.tree.currentItemChanged.connect(self._tree_picked)
        splitter.addWidget(self.tree)

        right = QSplitter(Qt.Orientation.Vertical)
        self.schematic = SchematicView()
        self.schematic.die_clicked.connect(self._die_clicked)
        self.schematic.link_clicked.connect(self._describe_link)
        right.addWidget(self._schematic_frame())
        self.artifacts = QTreeWidget()
        self.artifacts.setHeaderLabels(["role", "file", "size", "modified"])
        self.artifacts.header().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.artifacts.itemDoubleClicked.connect(self._artifact_opened)
        right.addWidget(self.artifacts)
        self.fault_card = self._fault_card()
        right.addWidget(self.fault_card)
        self.export_card = self._export_card()
        right.addWidget(self.export_card)
        right.setStretchFactor(0, 5)
        right.setStretchFactor(1, 2)
        right.setStretchFactor(2, 3)
        right.setStretchFactor(3, 3)
        right.setSizes([560, 190, 230, 230])
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 5)
        self.root.addWidget(splitter, 1)

        self.chip_dies = widgets.Chip("dies -")
        self.chip_links = widgets.Chip("links -")
        self.chip_params = widgets.Chip("params -")
        self.chip_faults = widgets.Chip("faults -")
        self.chip_verdict = widgets.Chip("no verdict")
        self.root.addWidget(
            self.chip_strip(
                (self.chip_dies, self.chip_links, self.chip_params, self.chip_faults, self.chip_verdict),
                status_text="idle",
            )
        )

    def _schematic_frame(self) -> QWidget:
        """The drawing with its own navigation strip: zoom in, zoom out, fit, and where you are."""
        frame = QWidget()
        column = QVBoxLayout(frame)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(4)

        row = widgets.ToolRow()
        self.btn_zoom_out = QPushButton("Zoom out")
        self.btn_zoom_out.clicked.connect(self.schematic.zoom_out)
        row.add(self.btn_zoom_out)
        self.btn_zoom_in = QPushButton("Zoom in")
        self.btn_zoom_in.clicked.connect(self.schematic.zoom_in)
        row.add(self.btn_zoom_in)
        self.btn_zoom_fit = QPushButton("Fit board")
        self.btn_zoom_fit.clicked.connect(self.schematic.reset_view)
        row.add(self.btn_zoom_fit)
        self.btn_center_die = QPushButton("Center selected die")
        self.btn_center_die.clicked.connect(self._center_selected_die)
        row.add(self.btn_center_die)
        row.add_spacer()
        self.chip_zoom = widgets.Chip("zoom 100 pct")
        self.chip_canvas = widgets.Chip("canvas -")
        row.add(self.chip_zoom)
        row.add(self.chip_canvas)
        column.addWidget(row)
        column.addWidget(self.schematic, 1)

        self.schematic.zoom_changed.connect(self._report_zoom)
        return frame

    def _report_zoom(self, value: float) -> None:
        """Keep the read-outs honest about how much of the board is on screen right now."""
        self.chip_zoom.setText(f"zoom {int(round(value * 100))} pct")
        self.chip_zoom.set_tone("" if abs(value - 1.0) < 0.01 else "warn")
        size = self.schematic.virtual_size
        self.chip_canvas.setText(f"canvas {int(size.width())} x {int(size.height())}")

    def _center_selected_die(self) -> None:
        """Bring the chosen block to the middle: how you walk between many blocks."""
        index = self.schematic.selected_die
        if index is None:
            self._say("select a die on the drawing or in the element tree first", "info")
            return
        self.schematic.focus_die(index)
        die = self._die_at(index)
        if die is not None:
            self._say(f"centered on die {die.name} at zoom {self.schematic.zoom_percent()} pct")

    def _toolbar(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(6)
        self.picker = widgets.PathPicker(
            self.workspace.sim_dir,
            BOARD_SUFFIXES,
            "board Verilog such as board_complete.v, or a die document such as topology.json",
        )
        self.picker.chosen.connect(self.load_board_path)
        row.addWidget(self.picker, 1)
        self.btn_reload = QPushButton("Reload from disk")
        self.btn_reload.clicked.connect(self._reload)
        row.addWidget(self.btn_reload)
        self.btn_canvas = QPushButton("Project on canvas")
        self.btn_canvas.clicked.connect(self._send_to_canvas)
        row.addWidget(self.btn_canvas)
        return row

    def _fault_card(self) -> widgets.Card:
        card = widgets.Card("Fault plan read from a SystemVerilog testbench")
        row = widgets.ToolRow()
        self.tb_combo = QComboBox()
        self.tb_combo.setMinimumWidth(280)
        row.add(self.tb_combo)
        self.btn_faults = QPushButton("Analyze testbench")
        self.btn_faults.setObjectName("Primary")
        self.btn_faults.clicked.connect(self._analyze_testbench)
        row.add(self.btn_faults)
        self.btn_release = QPushButton("Release masks")
        self.btn_release.clicked.connect(self._release_faults)
        row.add(self.btn_release)
        row.add_spacer()
        self.btn_lint = QPushButton("Lint gate level")
        self.btn_lint.clicked.connect(lambda: self._run_target(self.workspace.profile.build_target("lint")))
        row.add(self.btn_lint)
        self.btn_sim = QPushButton("Simulate topology")
        self.btn_sim.clicked.connect(lambda: self._run_target(self.workspace.profile.build_target("simulate")))
        row.add(self.btn_sim)
        card.add_span(row, 0, 0, 2)

        self.fault_tree = QTreeWidget()
        self.fault_tree.setHeaderLabels(["item", "value", "line"])
        self.fault_tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.fault_tree.setMinimumHeight(110)
        self.fault_tree.currentItemChanged.connect(self._fault_picked)
        card.add_span(self.fault_tree, 1, 0, 2)
        card.set_body_stretch(1, 1)
        return card

    def _export_card(self) -> widgets.Card:
        """Fabrication and board export: run it, then read what it wrote."""
        card = widgets.Card(f"Fabrication and board artifacts of {self.workspace.artifacts_dir.name}")
        row = widgets.ToolRow()
        self.btn_export_check = QPushButton("Check export plan")
        self.btn_export_check.clicked.connect(lambda: self._run_export(True))
        row.add(self.btn_export_check)
        self.btn_export = QPushButton("Export artifacts")
        self.btn_export.setObjectName("Primary")
        self.btn_export.clicked.connect(lambda: self._run_export(False))
        row.add(self.btn_export)
        self.btn_manifest = QPushButton("Reload manifest")
        self.btn_manifest.clicked.connect(self._reload_manifest)
        row.add(self.btn_manifest)
        row.add_spacer()
        self.chip_export_run = widgets.Chip("run -")
        self.chip_export_count = widgets.Chip("artifacts -")
        self.chip_export_gap = widgets.Chip("required missing -")
        for chip in (self.chip_export_run, self.chip_export_count, self.chip_export_gap):
            row.add(chip)
        card.add_span(row, 0, 0, 2)

        self.export_tree = QTreeWidget()
        self.export_tree.setHeaderLabels(["artifact", "status", "size", "origin"])
        self.export_tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.export_tree.setMinimumHeight(110)
        self.export_tree.currentItemChanged.connect(self._export_picked)
        card.add_span(self.export_tree, 1, 0, 2)
        card.set_body_stretch(1, 1)
        return card

    # --- console and refresh -------------------------------------------------
    def refresh(self, scan: Any = None) -> None:
        """Rebuild every view of this panel from a workspace scan."""
        source = scan if isinstance(scan, dict) else self.workspace.scan
        self._probe_export()
        self._fill_artifacts(source)
        self._fill_testbenches(source)
        self._fill_manifest()
        if self.board is None:
            candidate = self.workspace.newest("board")
            if candidate is not None:
                self.load_board_path(candidate.path)
            else:
                self._say("the scan found no board Verilog: export the artifacts first", "warn")

    def _fill_artifacts(self, scan: Dict[str, Any]) -> None:
        self.artifacts.clear()
        for role in ARTIFACT_ROLES:
            items = scan.get(role, [])
            if not items:
                continue
            group = QTreeWidgetItem([role, f"{len(items)} files", "", ""])
            self.artifacts.addTopLevelItem(group)
            for artifact in items:
                path = artifact.path
                group.addChild(
                    QTreeWidgetItem(
                        [
                            artifact.role,
                            self.workspace.relative(path),
                            widgets.describe_size(artifact.size_bytes),
                            artifact.modified_utc,
                        ]
                    )
                )
            group.setExpanded(role in ("board", "testbench"))
        missing = [role for role in REQUIRED_ROLES if not scan.get(role)]
        if missing:
            entry = QTreeWidgetItem(["missing", ", ".join(missing), "", ""])
            entry.setForeground(1, cell_brush("fail"))
            self.artifacts.addTopLevelItem(entry)

    def _fill_testbenches(self, scan: Dict[str, Any]) -> None:
        self.tb_combo.clear()
        for artifact in scan.get("testbench", []):
            self.tb_combo.addItem(self.workspace.relative(artifact.path), str(artifact.path))
        if self.tb_combo.count() == 0:
            self.tb_combo.addItem("no testbench in the scan", "")

    # --- board ---------------------------------------------------------------
    def load_board_path(self, raw: Any) -> bool:
        path = Path(str(raw))
        if not path.is_file():
            self._say(f"no board file at {path}", "error")
            return False
        try:
            board = load_board(path)
        except Exception as exc:  # a malformed export must not take the panel down
            self._say(f"board parse failed for {path.name}: {exc}", "error")
            return False
        if not board.dies:
            self._say(f"{path.name} declares no die instance: nothing to draw", "warn")
            return False
        self.board = board
        self.schematic.set_board(board)
        self._fill_tree(board)
        self._update_chips(board)
        summary = board.summary()
        self._say(f"{self.workspace.relative(path)}: {summary['dies']} dies, {summary['links']} links, {summary['pins']} top ports")
        for warning in board.warnings:
            self._say(f"board notice: {warning}", "warn")
        return True

    def _reload(self) -> None:
        if self.board is not None and self.board.source is not None:
            self.load_board_path(self.board.source)

    def _fill_tree(self, board: BoardDescriptor) -> None:
        self.tree.clear()
        root = QTreeWidgetItem(["board", board.name])
        self.tree.addTopLevelItem(root)
        root.addChild(QTreeWidgetItem(["source", self.workspace.relative(board.source) if board.source else ""]))
        root.addChild(QTreeWidgetItem(["provenance", board.provenance]))

        parameters = QTreeWidgetItem(["parameters", f"{len(board.parameters)}"])
        root.addChild(parameters)
        for name, value in sorted(board.parameters.items()):
            parameters.addChild(QTreeWidgetItem([name, str(value)]))

        dies = QTreeWidgetItem(["dies", f"{len(board.dies)}"])
        root.addChild(dies)
        for die in board.dies:
            entry = QTreeWidgetItem([die.name, f"index {die.index}  node id {die.node_id}  mask {bin(die.routing_mask)}"])
            entry.setData(0, Qt.ItemDataRole.UserRole, ("die", die.index))
            dies.addChild(entry)
            entry.addChild(QTreeWidgetItem(["chip instance", f"{die.chip_module} {die.chip_instance}"]))
            entry.addChild(QTreeWidgetItem(["switch instance", f"{die.switch_module} {die.switch_instance}"]))
            entry.addChild(QTreeWidgetItem(["open routes", ", ".join(str(slot) for slot in die.enabled_slots())]))
            entry.addChild(QTreeWidgetItem(["tied slots", ", ".join(str(slot) for slot in die.tied_slots) or "none"]))
            for group, pins in die.pins_grouped().items():
                holder = QTreeWidgetItem([f"pin group {group}", f"{len(pins)} pins"])
                entry.addChild(holder)
                for pin in pins:
                    holder.addChild(QTreeWidgetItem([pin.name, f"{pin.direction} [{pin.width - 1}:0] {pin.dtype}"]))

        links = QTreeWidgetItem(["links", f"{len(board.links)}"])
        root.addChild(links)
        for link in board.links:
            entry = QTreeWidgetItem([link.label, f"{link.signal_count} signals, line {link.line}"])
            entry.setData(0, Qt.ItemDataRole.UserRole, ("link", link.index))
            links.addChild(entry)
            for signal in link.signals():
                entry.addChild(QTreeWidgetItem([signal, ""]))

        ports = QTreeWidgetItem(["top ports", f"{len(board.top_ports)}"])
        root.addChild(ports)
        for pin in board.top_ports:
            ports.addChild(QTreeWidgetItem([pin.name, f"{pin.direction} [{pin.width - 1}:0] {pin.dtype}"]))

        if board.warnings:
            holder = QTreeWidgetItem(["warnings", f"{len(board.warnings)}"])
            root.addChild(holder)
            for text in board.warnings:
                holder.addChild(QTreeWidgetItem([text, ""]))
        root.setExpanded(True)
        dies.setExpanded(True)

    def _update_chips(self, board: BoardDescriptor) -> None:
        summary = board.summary()
        self.chip_dies.setText(f"dies {summary['dies']}")
        self.chip_links.setText(f"links {summary['links']}")
        self.chip_params.setText(f"parameters {len(summary['parameters'])}")
        self.chip_dies.set_tone("pass" if not summary["warnings"] else "warn")

    # --- selection -----------------------------------------------------------
    def _tree_picked(self, item: Optional[QTreeWidgetItem], _previous: Any) -> None:
        if item is None:
            return
        payload = item.data(0, Qt.ItemDataRole.UserRole)
        if not payload:
            return
        kind, index = payload
        if kind == "die":
            self.schematic.select_die(index)
            if self.schematic.zoom > 1.05:
                # zoomed in, the block can be off screen: walking to it is part of picking it
                self.schematic.focus_die(index)
            die = self._die_at(index)
            if die is not None:
                self._say(f"die {die.name}: mask {bin(die.routing_mask)} opens routes {die.enabled_slots()}")
        elif kind == "link":
            self._describe_link(index)

    def _die_at(self, index: int) -> Optional[BoardDie]:
        if self.board is None:
            return None
        for die in self.board.dies:
            if die.index == index:
                return die
        return None

    def _die_clicked(self, index: int) -> None:
        die = self._die_at(index)
        if die is None:
            return
        self._say(f"selected die {die.name} declared at line {die.line}")

    def _describe_link(self, index: int) -> None:
        if self.board is None:
            return
        for link in self.board.links:
            if link.index == index:
                self._say(f"{link.label}: {link.source_name} to {link.target_name}, {link.signal_count} signals, declared at line {link.line}")
                return

    # --- artifacts -----------------------------------------------------------
    def _artifact_opened(self, item: QTreeWidgetItem, _column: int) -> None:
        role = item.text(0)
        relative = item.text(1)
        if role in ARTIFACT_ROLES and relative and not relative.endswith("files"):
            path = self.workspace.root / relative
            if role == "board":
                self.load_board_path(path)
                return
            if role == "testbench":
                index = self.tb_combo.findData(str(path))
                if index >= 0:
                    self.tb_combo.setCurrentIndex(index)
                self._analyze_testbench()
                return
            self.source_requested.emit(str(path))
            return
        if role == "missing":
            self._say(f"these artifact roles are absent from the workspace: {item.text(1)}", "warn")

    def _send_to_canvas(self) -> None:
        if self.board is None:
            self._say("nothing to project: no board has been read yet", "warn")
            return
        self.board_requested.emit(self.board)

    # --- fault plan ----------------------------------------------------------
    def analyze_testbench_path(self, raw: Any) -> bool:
        """Analyze one specific testbench, the file the source panel handed over."""
        path = Path(str(raw))
        index = self.tb_combo.findData(str(path))
        if index >= 0:
            self.tb_combo.setCurrentIndex(index)
        elif path.is_file():
            self.tb_combo.addItem(self.workspace.relative(path), str(path))
            self.tb_combo.setCurrentIndex(self.tb_combo.count() - 1)
        else:
            self._say(f"no testbench at {path}", "error")
            return False
        self._analyze_testbench()
        return True

    def _analyze_testbench(self) -> None:
        raw = self.tb_combo.currentData()
        if not raw:
            self._say("choose a SystemVerilog testbench from the scan first", "warn")
            return
        path = Path(str(raw))
        try:
            plan = parse_fault_plan(path)
        except Exception as exc:
            self._say(f"testbench parse failed for {path.name}: {exc}", "error")
            return
        self.plan = plan
        self.schematic.set_fault_plan(plan)
        self._fill_fault_tree(plan)
        sites = sum(len(entries) for entries in plan.fault_signals.values())
        self.chip_faults.setText(f"fault sites {sites}")
        self.chip_faults.set_tone("fail" if sites else "pass")
        self.chip_verdict.setText(f"declared verdicts {len(plan.verdicts)}")
        self._say(f"{path.name}: masks {sorted(plan.masks)}, tasks {len(plan.tasks)}, verdict lines {len(plan.verdicts)}")

    def _fill_fault_tree(self, plan: FaultPlan) -> None:
        self.fault_tree.clear()
        parameters = QTreeWidgetItem(["testbench parameters", f"{len(plan.parameters)}", ""])
        self.fault_tree.addTopLevelItem(parameters)
        for name, value in sorted(plan.parameters.items()):
            parameters.addChild(QTreeWidgetItem([name, str(value), ""]))

        masks = QTreeWidgetItem(["mesh masks", f"{len(plan.masks)}", ""])
        self.fault_tree.addTopLevelItem(masks)
        for name, value in sorted(plan.masks.items()):
            width = plan.mask_widths.get(name, 0)
            bits = format(value, f"0{width}b") if width else bin(value)
            entry = QTreeWidgetItem([name, f"{bits}  ({value})  width {width}", ""])
            entry.setData(0, Qt.ItemDataRole.UserRole, ("mask", name))
            masks.addChild(entry)
        masks.setExpanded(True)

        faults = QTreeWidgetItem(["fault and miswire assignments", str(sum(len(v) for v in plan.fault_signals.values())), ""])
        self.fault_tree.addTopLevelItem(faults)
        for signal, sites in sorted(plan.fault_signals.items()):
            for site in sites:
                entry = QTreeWidgetItem([site.signal, f"{site.value}  {site.note}".strip(), str(site.line)])
                entry.setData(0, Qt.ItemDataRole.UserRole, ("fault", site.line))
                faults.addChild(entry)
        faults.setExpanded(True)

        tasks = QTreeWidgetItem(["tasks", f"{len(plan.tasks)}", ""])
        self.fault_tree.addTopLevelItem(tasks)
        for name, line in plan.tasks:
            tasks.addChild(QTreeWidgetItem([name, "", str(line)]))

        verdicts = QTreeWidgetItem(["verdict lines", f"{len(plan.verdicts)}", ""])
        self.fault_tree.addTopLevelItem(verdicts)
        for line, verdict in plan.verdicts:
            entry = QTreeWidgetItem(["verdict line", verdict, str(line)])
            tone = "fail" if "PASS" not in verdict.upper() else "pass"
            entry.setForeground(1, cell_brush(tone))
            verdicts.addChild(entry)

        instances = QTreeWidgetItem(["die instances in the testbench", f"{len(plan.die_instances)}", ""])
        self.fault_tree.addTopLevelItem(instances)
        for name, line in plan.die_instances:
            instances.addChild(QTreeWidgetItem([name, "", str(line)]))

    def _fault_picked(self, item: Optional[QTreeWidgetItem], _previous: Any) -> None:
        if item is None:
            return
        payload = item.data(0, Qt.ItemDataRole.UserRole)
        if not payload:
            return
        kind, value = payload
        if kind == "mask":
            index = _mask_die_index(str(value), self.board)
            self.schematic.select_die(index)
            self._say(f"mask {value} drives the routing of die index {index}")
        elif kind == "fault":
            self._say(f"injection site at line {value}: {item.text(0)} = {item.text(1)}", "warn")

    def _release_faults(self) -> None:
        self.plan = None
        self.schematic.set_fault_plan(None)
        self.chip_faults.setText("faults -")
        self.chip_faults.set_tone("")
        self._say("testbench masks released: the schematic shows what the board file declares")

    # --- gate level runners --------------------------------------------------
    def _probe_tools(self) -> None:
        self.verilator = probe_verilator(self.workspace.root)
        profile = self.workspace.profile
        for button, target in ((self.btn_lint, profile.build_target("lint")), (self.btn_sim, profile.build_target("simulate"))):
            plan = build_make_plan(self.workspace.root, target)
            self.tool_plans[target] = plan
            usable = plan.available and self.verilator.available
            button.setEnabled(bool(usable))
            button.setToolTip(self._blocked_reason(plan) if not usable else plan.command_text)
        if not self.verilator.available:
            self._say(self.verilator.reason, "warn")
            self._say(f"command of record: {self.verilator.hint}", "info")

    def _blocked_reason(self, plan: Any) -> str:
        """Say what stops the run, and name the command that would work elsewhere."""
        if not self.verilator.available:
            return f"{self.verilator.reason}\ncommand of record: {self.verilator.hint}"
        return plan.blocked_because()

    def _run_target(self, target: str) -> None:
        plan = self.tool_plans.get(target) or build_make_plan(self.workspace.root, target)
        if not plan.available or not self.verilator.available:
            self._say(self._blocked_reason(plan).replace("\n", " | "), "error")
            return
        if self.worker is not None and self.worker.isRunning():
            self._say("a gate level run is already in progress", "warn")
            return
        self.status.setText("running")
        self.status.set_tone("warn")
        self._say(f"starting {plan.label}: {plan.command_text}")
        worker = CommandWorker(plan, self)
        worker.line_ready.connect(self._tool_line)
        worker.ended.connect(self._tool_finished)
        self.own_worker("worker", worker)
        worker.start()

    def _tool_line(self, line: str, level: str) -> None:
        if self.console is not None:
            self.console.log(line, level)

    def _tool_finished(self, code: int, summary: str) -> None:
        tone = "pass" if "PASS" in summary else "fail" if "FAIL" in summary else ("pass" if code == 0 else "fail")
        self.status.setText(f"exit {code}")
        self.status.set_tone(tone)
        self.chip_verdict.setText(summary or f"exit {code}")
        self.chip_verdict.set_tone(tone)
        self._say(summary or f"process finished with exit code {code}", "pass" if tone == "pass" else "error")

    # --- artifact export -----------------------------------------------------
    def _probe_export(self) -> None:
        """Work out what an export here can do, and say it in the button tooltip."""
        self.export_plan = build_export_plan(self.workspace.root)
        self.export_dry_plan = build_export_plan(self.workspace.root, dry_run=True)
        note = export_note(self.workspace.root)
        for button, plan in (
            (self.btn_export, self.export_plan),
            (self.btn_export_check, self.export_dry_plan),
        ):
            button.setEnabled(bool(plan.available))
            detail = plan.command_text if plan.available else plan.blocked_because()
            if plan.reason:
                detail = f"{plan.reason}\n{detail}"
            if plan.hint:
                detail = f"{detail}\n{plan.hint}"
            button.setToolTip(detail)
        self.chip_export_run.setText(note)
        self.chip_export_run.set_tone("warn" if note.startswith("no OpenLane") else "pass")

    def _reload_manifest(self) -> None:
        self._fill_manifest(load_manifest(self.workspace.artifacts_dir))
        if self.manifest is not None:
            self._say(self.manifest.headline())

    def _fill_manifest(self, manifest: Optional[ExportManifest] = None) -> None:
        """Show the manifest of the exported tree, exactly as the export wrote it."""
        self.manifest = (
            manifest if manifest is not None else load_manifest(self.workspace.artifacts_dir)
        )
        self.export_tree.clear()
        if self.manifest is None or not self.manifest.entries:
            self.chip_export_count.setText("artifacts 0")
            self.chip_export_count.set_tone("warn")
            self.chip_export_gap.setText("no manifest")
            self.chip_export_gap.set_tone("warn")
            entry = QTreeWidgetItem(["manifest.json", "absent", "", "run the export to get one"])
            entry.setForeground(1, cell_brush("warn"))
            self.export_tree.addTopLevelItem(entry)
            return
        for group, entries in self.manifest.by_group().items():
            present = sum(1 for item in entries if item.present)
            group_item = QTreeWidgetItem([group, f"{present} of {len(entries)}", "", ""])
            self.export_tree.addTopLevelItem(group_item)
            for item in entries:
                child = QTreeWidgetItem(item.as_row())
                child.setForeground(1, cell_brush(item.tone))
                group_item.addChild(child)
            group_item.setExpanded(present < len(entries))
        self.chip_export_run.setText(self.manifest.run_name())
        self.chip_export_run.setToolTip(self.manifest.run_detail())
        self.chip_export_count.setText(
            f"artifacts {self.manifest.present} of {self.manifest.total}"
        )
        self.chip_export_count.set_tone("pass" if self.manifest.present else "warn")
        gaps = self.manifest.missing_required_count
        self.chip_export_gap.setText(f"required missing {gaps}")
        self.chip_export_gap.set_tone("fail" if gaps else "pass")

    def _export_picked(self, item: Optional[QTreeWidgetItem], _previous: Any) -> None:
        """Report the purpose and the digest the manifest recorded for one artifact."""
        if item is None or self.manifest is None:
            return
        label = item.text(0)
        for entry in self.manifest.entries:
            if entry.artifact == label:
                self._say(f"{entry.status} {entry.artifact}: {entry.purpose or 'no purpose recorded'}")
                if entry.sha256:
                    self._say(f"sha256 {entry.sha256}", "info")
                return
        for group, entries in self.manifest.by_group().items():
            if group == label:
                counts = self.manifest.counts()
                joined = ", ".join(f"{status} {count}" for status, count in counts.items())
                self._say(f"{group}: {len(entries)} artifacts | {joined}")
                return

    def request_export(self, dry_run: bool = False) -> None:
        """Ask this module to export, or to report what an export here would produce.

        The plan is built again, because the OpenLane run tree may have appeared or
        disappeared since the panel was opened, and the answer must match the disk.
        """
        self._probe_export()
        self._run_export(bool(dry_run))

    def _run_export(self, dry_run: bool) -> None:
        plan = (self.export_dry_plan if dry_run else self.export_plan) or build_export_plan(
            self.workspace.root, dry_run=dry_run
        )
        if not plan.available:
            hint = f" | what would work: {plan.hint}" if plan.hint else ""
            self._say(f"export blocked: {plan.blocked_because()}{hint}", "error")
            return
        if self.export_worker is not None and self.export_worker.isRunning():
            self._say("an export run is already in progress", "warn")
            return
        self.status.setText("exporting")
        self.status.set_tone("warn")
        self._say(f"starting {plan.label}: {plan.command_text}")
        worker = CommandWorker(plan, self)
        worker.line_ready.connect(self._export_line)
        worker.ended.connect(self._export_finished)
        self.own_worker("export_worker", worker)
        worker.start()

    def _export_line(self, line: str, level: str) -> None:
        if self.console is not None:
            self.console.log(line, level)

    def _export_finished(self, code: int, summary: str) -> None:
        tone = "pass" if code == 0 else "fail"
        self.status.setText(f"export exit {code}")
        self.status.set_tone(tone)
        self._say(summary or f"export finished with exit code {code}", "pass" if code == 0 else "error")
        self._fill_manifest(load_manifest(self.workspace.artifacts_dir))
        if self.manifest is not None:
            self._say(self.manifest.headline(), "pass" if self.manifest.complete else "warn")
        if code == 0:
            self.rescan_requested.emit()

    # --- stream hook ---------------------------------------------------------
    def ping_channel(self, first: str, second: str) -> int:
        """Flash the schematic link between two names, the pair a stream event mentions."""
        return self.schematic.pulse_pair(str(first), str(second))

    def handle_stream_event(self, event: Any) -> None:
        if self.board is None:
            return
        hits = self.schematic.pulse_pair(event.sender, event.recipient)
        if hits:
            self.schematic.update()

def _mask_die_index(name: str, board: Optional[BoardDescriptor]) -> Optional[int]:
    """M0_MESH belongs to die 0, M1_MESH to die 1, and so on."""
    digits = "".join(character for character in name if character.isdigit())
    if not digits:
        return None
    index = int(digits[0])
    if board is None:
        return index
    return index if any(die.index == index for die in board.dies) else None


__all__ = [
    "BOARD_SUFFIXES",
    "DIE_GAP",
    "DIE_HUES",
    "DIE_MARGIN",
    "HardwarePanel",
    "HEADER_BAND",
    "MAX_DIE_H",
    "MAX_DIE_W",
    "MAX_ZOOM",
    "MIN_DIE_H",
    "MIN_DIE_W",
    "MIN_TEXT_PT",
    "MIN_ZOOM",
    "SchematicView",
    "VIRTUAL_H",
    "VIRTUAL_W",
    "ZOOM_STEP",
    "cell_brush",
]
