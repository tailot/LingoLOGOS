"""The topology module of the workbench: a generic node based canvas.

The canvas is a view over a :class:`gui.model.topology.TopologyGraph`. It does not know
what a node means: it draws the identifier, the kind, the dynamic port stack and the
free form attributes, and it lets the person add, move, wire, rename and delete any of
that. Node kinds are data, not code: the kind combo box is editable, an unknown kind gets
a synthesized presentation entry, and a kind can be registered from the panel so a hand
written spec or a dataset introduces new shapes without the interface being edited.

The module is split along that seam. :mod:`gui.views.canvas_items` paints the ports, the
node cards and the links; :mod:`gui.views.canvas_view` holds the scene that keeps those
items in step with a graph and the view that scrolls, zooms and accepts a dropped file.
This file is the panel around them: the toolbar, the node editor, the kind registry and
the validation report. Every name that used to live here stays importable from here, so
the rest of the workbench and its tests keep saying ``gui.views.canvas``.

All rendering is local ``QPainter`` work. There are no icons, fonts, styles or scripts
fetched from anywhere, and links are cubic Beziers with an optional pulse that a stream
event drives.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QBrush
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from gui.model.topology import (
    DIRECTION_IN,
    DIRECTION_OUT,
    KindRegistry,
    NodeSpec,
    derive_ports_from_mapping,
    load_graph_file,
    save_graph,
)

from .. import theme, widgets
from ..paths import Workspace
from .base import PanelBase
from .canvas_items import (
    FOOTER_BAND,
    HEADER_HEIGHT,
    LABEL_BAND,
    LinkItem,
    NODE_MAX_WIDTH,
    NODE_WIDTH,
    NodeItem,
    PORT_HIT,
    PORT_ROW,
    PortItem,
)
from .canvas_view import (
    CARD_STEP_X,
    CARD_STEP_Y,
    TopologyScene,
    TopologyView,
)

class CanvasPanel(PanelBase):
    """The topology module: canvas, node editor, kind registry, validation report."""

    file_dropped = pyqtSignal(str)

    def __init__(self, workspace: Optional[Workspace] = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(workspace, parent)
        self.registry = KindRegistry()
        self.scene = TopologyScene(self.registry)
        self.view = TopologyView(self.scene)
        self._build()
        self.scene.graph_changed.connect(self._refresh_summary)
        self.scene.node_selected.connect(self._show_node)
        self.view.file_dropped.connect(self.file_dropped.emit)

    # --- layout --------------------------------------------------------------
    def _build(self) -> None:
        self.root.addWidget(self._toolbar())

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.view)
        splitter.addWidget(self._side())
        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 2)
        self.root.addWidget(splitter, 1)

        self.chip_nodes = widgets.Chip("nodes 0")
        self.chip_edges = widgets.Chip("edges 0")
        self.chip_layers = widgets.Chip("layers -")
        self.chip_kind = widgets.Chip("kinds 0")
        self.root.addWidget(
            self.chip_strip(
                (self.chip_nodes, self.chip_edges, self.chip_layers, self.chip_kind),
                note=self.scene.graph.name,
            )
        )

    def _report_zoom(self, value: float) -> None:
        """The toolbar read-out of how large the graph is on screen right now."""
        self.chip_zoom.setText(f"zoom {int(round(value * 100))} pct")
        self.chip_zoom.set_tone("" if abs(value - 1.0) < 0.01 else "warn")

    def _toolbar(self) -> widgets.ToolRow:
        row = widgets.ToolRow()
        self.btn_open = QPushButton("Open topology")
        self.btn_open.clicked.connect(self._open_dialog)
        self.btn_dataset = QPushButton("Add node from dataset")
        self.btn_dataset.clicked.connect(self._dataset_dialog)
        self.btn_save = QPushButton("Save graph")
        self.btn_save.clicked.connect(self._save_dialog)
        self.btn_layout = QPushButton("Auto layout")
        self.btn_layout.clicked.connect(self._auto_layout)
        self.btn_validate = QPushButton("Validate DAG")
        self.btn_validate.clicked.connect(self._validate)
        self.btn_fit = QPushButton("Fit")
        self.btn_fit.clicked.connect(self.view.fit)
        self.btn_zoom_out = QPushButton("Zoom out")
        self.btn_zoom_out.clicked.connect(self.view.zoom_out)
        self.btn_zoom_in = QPushButton("Zoom in")
        self.btn_zoom_in.clicked.connect(self.view.zoom_in)
        for button in (self.btn_open, self.btn_dataset, self.btn_save, self.btn_layout, self.btn_validate, self.btn_fit, self.btn_zoom_out, self.btn_zoom_in):
            row.add(button)
        row.add_spacer()
        self.chip_zoom = widgets.Chip("zoom 100 pct")
        row.add(self.chip_zoom)
        self.view.zoom_changed.connect(self._report_zoom)
        # The one explicit switch for the moving packets: off means no edge timer runs,
        # whatever else the panel or the stream asks for.
        self.chk_flow = QCheckBox("Flow animation")
        self.chk_flow.setChecked(True)
        self.chk_flow.setToolTip("Animate what travels along the edges; switch off to keep an idle canvas still")
        self.chk_flow.toggled.connect(self.scene.set_flow_enabled)
        row.add(self.chk_flow)
        row.add_label("kind")
        self.kind_combo = QComboBox()
        self.kind_combo.setEditable(True)
        self.kind_combo.addItems(sorted(self.registry.known()))
        row.add(self.kind_combo)
        self.btn_add = QPushButton("Add node")
        self.btn_add.setObjectName("Primary")
        self.btn_add.clicked.connect(self._add_node)
        row.add(self.btn_add)
        return row

    def _side(self) -> QWidget:
        holder = QWidget()
        layout = QVBoxLayout(holder)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        node_card = widgets.Card("Node")
        self.node_id_label = QLabel("")
        self.node_id_label.setObjectName("MutedLabel")
        self.node_label_edit = QLineEdit()
        self.node_label_edit.setPlaceholderText("label")
        self.node_label_edit.editingFinished.connect(self._commit_label)
        self.node_kind_combo = QComboBox()
        self.node_kind_combo.setEditable(True)
        self.node_kind_combo.addItems(sorted(self.registry.known()))
        self.node_kind_combo.currentTextChanged.connect(self._commit_kind)
        node_card.add_row(self.node_id_label)
        node_card.add_row(self.node_label_edit, self.node_kind_combo)
        self.attr_table = QTableWidget(0, 2)
        self.attr_table.setHorizontalHeaderLabels(["attribute", "value"])
        self.attr_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.attr_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.attr_table.verticalHeader().setVisible(False)
        self.attr_table.itemChanged.connect(self._commit_attribute)
        table_row = node_card.body.rowCount()
        node_card.add_span(self.attr_table, table_row, 0, 2)
        node_card.set_body_stretch(table_row, 1)
        add_row = widgets.ToolRow()
        self.attr_key = QLineEdit()
        self.attr_key.setPlaceholderText("new attribute")
        self.attr_value = QLineEdit()
        self.attr_value.setPlaceholderText("value")
        add_attr = QPushButton("Add")
        add_attr.clicked.connect(self._add_attribute)
        add_row.add(self.attr_key)
        add_row.add(self.attr_value)
        add_row.add(add_attr)
        node_card.add_span(add_row, node_card.body.rowCount(), 0, 2)
        widgets.share_column(layout, node_card, 5)

        port_card = widgets.Card("Ports")
        self.port_list = QListWidget()
        self.port_list.itemSelectionChanged.connect(self._port_selected)
        list_row = port_card.body.rowCount()
        port_card.add_span(self.port_list, list_row, 0, 3)
        port_card.set_body_stretch(list_row, 1)
        port_row = widgets.ToolRow()
        self.port_name = QLineEdit()
        self.port_name.setPlaceholderText("port name")
        self.port_direction = QComboBox()
        self.port_direction.addItems([DIRECTION_OUT, DIRECTION_IN])
        add_port = QPushButton("Add port")
        add_port.clicked.connect(self._add_port)
        drop_port = QPushButton("Remove")
        drop_port.setObjectName("Danger")
        drop_port.clicked.connect(self._remove_port)
        port_row.add(self.port_name)
        port_row.add(self.port_direction)
        port_row.add(add_port)
        port_row.add(drop_port)
        port_card.add_span(port_row, port_card.body.rowCount(), 0, 3)
        widgets.share_column(layout, port_card, 4)

        kind_card = widgets.Card("Kind registry")
        self.kind_list = QListWidget()
        self.kind_list.setMinimumHeight(80)
        kind_card.add_span(self.kind_list, kind_card.body.rowCount(), 0, 3)
        kind_card.set_body_stretch(0, 1)
        self._fill_kind_list()
        widgets.share_column(layout, kind_card, 3)

        issues_card = widgets.Card("Validation")
        self.issue_list = QListWidget()
        issues_card.add_span(self.issue_list, issues_card.body.rowCount(), 0, 2)
        issues_card.set_body_stretch(0, 1)
        widgets.share_column(layout, issues_card, 4)
        return holder

    # --- console and refresh -------------------------------------------------
    def refresh(self, scan: Any = None) -> None:
        """Pick the newest topology document of the workspace when nothing is loaded."""
        if self.graph_has_content():
            return
        candidate = self.workspace.newest("topology")
        if candidate is not None:
            self.load_path(candidate.path)

    def graph_has_content(self) -> bool:
        return bool(self.scene.graph.nodes)

    # --- loading -------------------------------------------------------------
    def load_path(self, path: Any) -> bool:
        file_path = Path(str(path))
        if not file_path.is_file():
            self._say(f"no such topology document: {file_path}", "error")
            return False
        try:
            graph = load_graph_file(file_path, self.registry, self.workspace.datasets_dir)
        except Exception as exc:  # a bad document must not take the canvas down
            self._say(f"cannot read {file_path.name}: {exc}", "error")
            return False
        self.scene.set_graph(graph)
        self._fill_kind_list()
        self.view.fit()
        notes = "; ".join(graph.notes) if graph.notes else "read cleanly"
        self._say(f"{file_path.name}: dialect {graph.dialect}, {len(graph.nodes)} nodes, {len(graph.edges)} edges ({notes})")
        self._validate()
        return True

    def _open_dialog(self) -> None:
        start = self.workspace.topologies_dir if self.workspace.topologies_dir.is_dir() else self.workspace.config_dir
        found, _ = QFileDialog.getOpenFileName(self, "Open topology", str(start), widgets.filter_for(widgets.OPEN_FAMILIES["topology_document"]))
        if found:
            self.load_path(found)

    def _save_dialog(self) -> None:
        start = self.workspace.topologies_dir if self.workspace.topologies_dir.is_dir() else self.workspace.root
        found, _ = QFileDialog.getSaveFileName(self, "Save topology", str(start / f"{self.scene.graph.name}.json"), widgets.filter_for(widgets.OPEN_FAMILIES["topology_document"]))
        if not found:
            return
        try:
            target = save_graph(self.scene.graph, Path(found), self.registry)
        except (OSError, ValueError) as exc:
            self._say(f"save failed: {exc}", "error")
            return
        self._say(f"saved {self.workspace.relative(target)} in the native dialect with its kind block")

    def _dataset_dialog(self) -> None:
        start = self.workspace.datasets_dir
        found, _ = QFileDialog.getOpenFileName(self, "Open dataset", str(start), widgets.filter_for(widgets.OPEN_FAMILIES["dataset"]))
        if not found:
            return
        self.add_dataset_node(Path(found))

    def add_dataset_node(self, path: Path) -> Optional[NodeItem]:
        """Create a node whose port stack is the payload schema of a dataset file."""
        from gui.model.dataset import load_dataset  # lazy: keeps the panel import light

        try:
            document = load_dataset(path, limit=400)
        except Exception as exc:
            self._say(f"cannot read dataset {path.name}: {exc}", "error")
            return None
        mapping: Dict[str, Any] = {}
        for record in document.records[:200]:
            for key, value in record.payload.items():
                mapping.setdefault(key, value)
        if not mapping:
            self._say(f"{path.name} exposes no payload keys to derive ports from", "warn")
            return None
        node_id = path.parent.name if path.parent.name not in ("", ".") else path.stem
        item = self._node_from_payload(
            node_id,
            "dataset",
            f"{node_id} [{document.format}]",
            mapping,
            {"source": str(self.workspace.relative(path)), "records": str(len(document.records))},
        )
        if item is not None:
            self._say(f"{item.spec.node_id}: {len(item.spec.ports)} ports derived from the payload keys of {path.name}")
        return item

    def add_dataset_record_node(self, record: Any) -> Optional[NodeItem]:
        """Create a node whose port stack is the payload schema of one dataset record."""
        payload = getattr(record, "payload", None)
        if not isinstance(payload, dict) or not payload:
            self._say("that record carries no payload keys to derive ports from", "warn")
            return None
        index = int(getattr(record, "index", 0))
        node_id = self._free_node_id(f"sample_{index:03d}")
        item = self._node_from_payload(
            node_id,
            "dataset",
            f"{node_id} [record]",
            dict(payload),
            {"record": str(index)},
        )
        if item is not None:
            self._say(f"{node_id}: {len(item.spec.ports)} ports derived from the payload of record {index}")
        return item

    def _free_node_id(self, base: str) -> str:
        """First free node id based on a name, so repeated drops never collide."""
        if base not in self.scene.graph.nodes:
            return base
        suffix = 2
        while f"{base}_{suffix}" in self.scene.graph.nodes:
            suffix += 1
        return f"{base}_{suffix}"

    def _node_from_payload(
        self,
        node_id: str,
        kind: str,
        label: str,
        mapping: Dict[str, Any],
        attributes: Dict[str, str],
    ) -> Optional[NodeItem]:
        """Build one node whose ports come from a payload mapping, both directions."""
        if not mapping:
            return None
        item = self.scene.add_node(node_id, kind, label)
        node = item.spec
        for key, value in attributes.items():
            node.attributes[key] = value
        for direction in (DIRECTION_IN, DIRECTION_OUT):
            for port in derive_ports_from_mapping(mapping, direction):
                node.ports = [p for p in node.ports if not (p.direction == direction and p.name == port.name)]
                node.ports.append(port)
        item.rebuild_ports()
        self._show_node(node_id)
        return item

    # --- editing -------------------------------------------------------------
    def _add_node(self) -> None:
        kind = self.kind_combo.currentText().strip() or "generic"
        node_id, ok = QInputDialog.getText(self, "Add node", "identifier:")
        node_id = node_id.strip()
        if not ok or not node_id:
            return
        if node_id in self.scene.graph.nodes:
            self._say(f"a node named {node_id} already exists", "warn")
            return
        self.scene.add_node(node_id, kind)
        self._fill_kind_list()
        self._show_node(node_id)
        self._say(f"added node {node_id} of kind {kind}")

    def _show_node(self, node_id: str) -> None:
        node = self.scene.graph.nodes.get(node_id)
        if node is None:
            return
        self._editing = node_id
        self.node_id_label.setText(f"{node.node_id}  [{node.kind}]")
        self.node_label_edit.blockSignals(True)
        self.node_label_edit.setText(node.label)
        self.node_label_edit.blockSignals(False)
        self.node_kind_combo.blockSignals(True)
        self.node_kind_combo.setCurrentText(node.kind)
        self.node_kind_combo.blockSignals(False)
        self._fill_attributes(node)
        self._fill_ports(node)

    def _fill_attributes(self, node: NodeSpec) -> None:
        self._loading_attributes = True
        self.attr_table.clearContents()
        self.attr_table.setRowCount(len(node.attributes))
        for row, (key, value) in enumerate(sorted(node.attributes.items())):
            self.attr_table.setItem(row, 0, QTableWidgetItem(key))
            self.attr_table.setItem(row, 1, QTableWidgetItem(str(value)))
        self._loading_attributes = False

    def _fill_ports(self, node: NodeSpec) -> None:
        self.port_list.clear()
        for port in node.ports:
            entry = QListWidgetItem(f"{port.direction}  {port.name}  {port.dtype}[{port.width}]  {port.origin}")
            entry.setData(Qt.ItemDataRole.UserRole, (port.direction, port.name))
            self.port_list.addItem(entry)

    def _port_selected(self) -> None:
        items = self.port_list.selectedItems()
        if not items:
            return
        direction, name = items[0].data(Qt.ItemDataRole.UserRole)
        self.port_name.setText(name)
        self.port_direction.setCurrentText(direction)

    def _commit_label(self) -> None:
        node_id = getattr(self, "_editing", "")
        if node_id:
            self.scene.rename_node(node_id, self.node_label_edit.text().strip() or node_id)

    def _commit_kind(self, kind: str) -> None:
        node_id = getattr(self, "_editing", "")
        if node_id and kind:
            self.scene.set_kind(node_id, kind.strip())
            self._fill_kind_list()

    def _commit_attribute(self, item: QTableWidgetItem) -> None:
        if getattr(self, "_loading_attributes", False):
            return
        node_id = getattr(self, "_editing", "")
        if not node_id or item.column() != 1:
            return
        key_item = self.attr_table.item(item.row(), 0)
        if key_item is None:
            return
        self.scene.set_attribute(node_id, key_item.text(), item.text())

    def _add_attribute(self) -> None:
        node_id = getattr(self, "_editing", "")
        key = self.attr_key.text().strip()
        if not node_id or not key:
            return
        self.scene.set_attribute(node_id, key, self.attr_value.text())
        node = self.scene.graph.nodes.get(node_id)
        if node is not None:
            self._fill_attributes(node)
        self.attr_key.clear()
        self.attr_value.clear()

    def _add_port(self) -> None:
        node_id = getattr(self, "_editing", "")
        name = self.port_name.text().strip()
        if not node_id or not name:
            return
        if self.scene.add_port(node_id, self.port_direction.currentText(), name):
            node = self.scene.graph.nodes.get(node_id)
            if node is not None:
                self._fill_ports(node)
            self._say(f"{node_id}: port {self.port_direction.currentText()} {name} added")
        else:
            self._say(f"{node_id}: port {name} already exists on that side", "warn")

    def _remove_port(self) -> None:
        node_id = getattr(self, "_editing", "")
        items = self.port_list.selectedItems()
        if not node_id or not items:
            return
        direction, name = items[0].data(Qt.ItemDataRole.UserRole)
        self.scene.remove_port(node_id, direction, name)
        node = self.scene.graph.nodes.get(node_id)
        if node is not None:
            self._fill_ports(node)
        self._say(f"{node_id}: port {direction} {name} removed with its links")

    def _fill_kind_list(self) -> None:
        counts: Dict[str, int] = {}
        for node in self.scene.graph.nodes.values():
            counts[node.kind] = counts.get(node.kind, 0) + 1
        self.kind_list.clear()
        for kind in sorted(set(counts) | set(self.registry.known())):
            spec = self.registry.get(kind)
            entry = QListWidgetItem(f"{spec.title}  ({kind})  x{counts.get(kind, 0)}  {'builtin' if spec.builtin else 'declared'}")
            entry.setData(Qt.ItemDataRole.UserRole, kind)
            self.kind_list.addItem(entry)
        for combo in (self.kind_combo, self.node_kind_combo):
            current = combo.currentText()
            names = set(self.registry.known())
            if current:
                names.add(current)
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(sorted(names))
            combo.setCurrentText(current)
            combo.blockSignals(False)

    # --- validation ----------------------------------------------------------
    def _validate(self) -> None:
        issues = self.scene.validate()
        self.issue_list.clear()
        for issue in issues:
            entry = QListWidgetItem(f"[{issue.severity}] {issue.code}: {issue.message}")
            entry.setForeground(QBrush(theme.color("fail") if issue.severity == "error" else theme.color("warn")))
            self.issue_list.addItem(entry)
        if not issues:
            entry = QListWidgetItem("no issue: every edge resolves, the graph is acyclic")
            entry.setForeground(QBrush(theme.color("pass")))
            self.issue_list.addItem(entry)
            self._say("validation clean", "pass")
        else:
            errors = sum(1 for issue in issues if issue.severity == "error")
            self._say(f"validation: {errors} errors, {len(issues) - errors} notices", "warn" if errors else "info")

    def _auto_layout(self) -> None:
        positions = self.scene.apply_layout()
        self.view.fit()
        self._say(f"layered layout applied to {len(positions)} nodes")

    def _refresh_summary(self) -> None:
        stats = self.scene.graph.stats()
        self.chip_nodes.setText(f"nodes {stats['nodes']}")
        self.chip_edges.setText(f"edges {stats['edges']}")
        self.chip_layers.setText(f"layers {stats['layers']}")
        self.chip_layers.set_tone("pass" if stats["acyclic"] else "fail")
        self.chip_kind.setText(f"kinds {len(stats['kinds'])}")

    # --- stream hooks --------------------------------------------------------
    def handle_stream_event(self, event: Any) -> None:
        hits = self.scene.pulse_edge(event.sender, event.recipient)
        self.scene.mark_node_activity(event.sender)
        if hits == 0:
            self.scene.mark_node_activity(event.recipient, "seen")

    def project_board(self, board: Any) -> None:
        """Project a parsed board onto this same canvas, so links can be checked."""
        from gui.model.topology import graph_from_board

        self.scene.set_graph(graph_from_board(board))
        self.scene.apply_layout()
        self.view.fit()
        self._say(f"board {board.name} projected: {len(board.dies)} dies, {len(board.links)} links")

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt naming
        """Stop every edge timer while the panel is out of sight.

        A tab that is not the current one keeps its scene alive, and a looping timer per
        edge is the only thing that makes an invisible canvas repaint itself. Stopping the
        timers here is not a decision about the feature: the check box in the toolbar is
        the one place that says whether animation is wanted at all.
        """
        self.scene.stop_animations()
        super().hideEvent(event)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt naming
        """Bring the edge timers back, but only while the animation switch is on."""
        if self.chk_flow.isChecked():
            self.scene.start_animations()
        super().showEvent(event)

    def stop_worker(self) -> None:
        """Release what this module keeps running: pending wiring and edge flow animations."""
        self.scene.end_pending()
        self.scene.stop_animations()


__all__ = [
    "CARD_STEP_X",
    "CARD_STEP_Y",
    "CanvasPanel",
    "FOOTER_BAND",
    "HEADER_HEIGHT",
    "LABEL_BAND",
    "LinkItem",
    "NODE_MAX_WIDTH",
    "NODE_WIDTH",
    "NodeItem",
    "PORT_HIT",
    "PORT_ROW",
    "PortItem",
    "TopologyScene",
    "TopologyView",
]
