"""The scene and the scrollable view of the topology canvas.

The scene owns the items of one :class:`gui.model.topology.TopologyGraph`, rebuilds them
when the graph changes, handles wiring, selection, animation and the context menus, and
publishes graph level signals. The view only adds zoom, drag and drop and the wheel
behaviour. Item painting lives in :mod:`gui.views.canvas_items`.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import (
    QGraphicsItem,
    QGraphicsPathItem,
    QGraphicsScene,
    QGraphicsView,
    QMenu,
    QWidget,
)

from gui.model.topology import (
    DIRECTION_IN,
    DIRECTION_OUT,
    EdgeSpec,
    Issue,
    KindRegistry,
    KindSpec,
    NodeSpec,
    TopologyGraph,
    auto_layout,
    find_cycles,
    validate_graph,
)

from .. import theme
from .canvas_items import LinkItem, NodeItem, PortItem


CARD_STEP_X = 300.0
CARD_STEP_Y = 190.0


# ---------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------
class TopologyScene(QGraphicsScene):
    """Holds the items and keeps them synchronized with the graph model."""

    graph_changed = pyqtSignal()
    node_selected = pyqtSignal(str)

    def __init__(self, registry: Optional[KindRegistry] = None, parent=None) -> None:
        super().__init__(parent)
        self.registry = registry or KindRegistry()
        self.graph = TopologyGraph()
        self._nodes: Dict[str, NodeItem] = {}
        self._links: List[LinkItem] = []
        self._pending: Optional[QGraphicsPathItem] = None
        self._pending_start: Optional[QPointF] = None
        self._flow_enabled = True
        self.setSceneRect(-200, -200, 2400, 1600)

    # --- loading -------------------------------------------------------------
    def set_graph(self, graph: TopologyGraph) -> None:
        self.graph = graph
        self.sync()
        if graph.nodes and not any(spec.position for spec in graph.nodes.values()):
            self.apply_layout()
        self.graph_changed.emit()

    def sync(self) -> None:
        for item in list(self._nodes.values()) + self._links:
            self.removeItem(item)
        self._nodes.clear()
        self._links.clear()
        for node_id, spec in self.graph.nodes.items():
            item = NodeItem(spec, self.registry)
            self._place(item, spec)
            self.addItem(item)
            self._nodes[node_id] = item
        for edge in self.graph.edges:
            self._add_link(edge)
        self._fit_scene_rect()

    def _place(self, item: NodeItem, spec: NodeSpec) -> None:
        """Restore the stored position of a node, or spread new nodes out."""
        if spec.position:
            item.setPos(float(spec.position[0]), float(spec.position[1]))
        else:
            item.setPos(self._free_spot())

    def _add_link(self, edge: EdgeSpec) -> Optional[LinkItem]:
        source_node = self._nodes.get(edge.source)
        target_node = self._nodes.get(edge.target)
        source = source_node.port_item(DIRECTION_OUT, edge.source_port) if source_node else None
        target = target_node.port_item(DIRECTION_IN, edge.target_port) if target_node else None
        item = LinkItem(edge, source, target, self)
        self.addItem(item)
        self._links.append(item)
        return item

    def _fit_scene_rect(self) -> None:
        bounds = self.itemsBoundingRect().adjusted(-160, -160, 320, 320)
        self.setSceneRect(bounds)

    # --- editing -------------------------------------------------------------
    def add_node(self, node_id: str, kind: str, label: str = "", position: Optional[Tuple[float, float]] = None) -> NodeItem:
        spec = self.graph.nodes.get(node_id)
        if spec is None:
            spec = NodeSpec(node_id=node_id, kind=kind, label=label or node_id, position=position)
            spec_kind = self.registry.get(kind)
            for name in spec_kind.default_in_ports:
                spec.ensure_port(DIRECTION_IN, name, origin="kind")
            for name in spec_kind.default_out_ports:
                spec.ensure_port(DIRECTION_OUT, name, origin="kind")
            self.graph.add_node(spec)
        item = NodeItem(spec, self.registry)
        if position is None and not spec.position:
            item.setPos(self._free_spot())
        self.addItem(item)
        self._nodes[node_id] = item
        self._fit_scene_rect()
        self.graph_changed.emit()
        return item

    def _free_spot(self) -> QPointF:
        count = len(self._nodes)
        tallest = max([item.content_height() for item in self._nodes.values()] + [CARD_STEP_Y])
        return QPointF(60.0 + (count % 6) * CARD_STEP_X, 60.0 + (count // 6) * max(CARD_STEP_Y, tallest + 24.0))

    def remove_node(self, node_id: str) -> None:
        item = self._nodes.pop(node_id, None)
        if item is not None:
            self.removeItem(item)
        for link in [link for link in self._links if link.edge.source == node_id or link.edge.target == node_id]:
            self._links.remove(link)
            self.removeItem(link)
        self.graph.remove_node(node_id)
        for link in self._links:
            link.refresh()
        self.graph_changed.emit()

    def remove_link(self, link: LinkItem) -> None:
        if link in self._links:
            self._links.remove(link)
        self.removeItem(link)
        self.graph.remove_edge(link.edge)
        self.graph_changed.emit()

    def connect_ports(self, source: PortItem, target: PortItem) -> Tuple[bool, str]:
        if source.direction != DIRECTION_OUT:
            return False, "the drag must start on an output port"
        if target.direction != DIRECTION_IN:
            return False, "the drag must end on an input port"
        if source.node_id == target.node_id:
            return False, "a node cannot feed itself"
        edge = EdgeSpec(
            source=source.node_id,
            target=target.node_id,
            source_port=source.port.name,
            target_port=target.port.name,
            label=source.port.name,
            kind="channel",
        )
        stored = self.graph.connect(edge)
        if stored is None:
            return False, "that port pair is already wired"
        self._add_link(stored)
        self.graph_changed.emit()
        return True, f"{source.node_id}.{source.port.name} -> {target.node_id}.{target.port.name}"

    def add_port(self, node_id: str, direction: str, name: str) -> bool:
        node = self.graph.nodes.get(node_id)
        if node is None or not name:
            return False
        if node.port(direction, name) is not None:
            return False
        node.ensure_port(direction, name, origin="manual")
        item = self._nodes.get(node_id)
        if item is not None:
            item.rebuild_ports()
        for link in self._links:
            link.refresh()
        self.graph_changed.emit()
        return True

    def remove_port(self, node_id: str, direction: str, name: str) -> None:
        node = self.graph.nodes.get(node_id)
        if node is None:
            return
        node.ports = [p for p in node.ports if not (p.direction == direction and p.name == name)]
        for edge in [e for e in list(self.graph.edges) if (e.source == node_id and e.source_port == name and direction == DIRECTION_OUT) or (e.target == node_id and e.target_port == name and direction == DIRECTION_IN)]:
            self.graph.remove_edge(edge)
        item = self._nodes.get(node_id)
        if item is not None:
            item.rebuild_ports()
        for link in list(self._links):
            if link.edge.key() not in {e.key() for e in self.graph.edges}:
                self._links.remove(link)
                self.removeItem(link)
            else:
                link.refresh()
        self.graph_changed.emit()

    def set_attribute(self, node_id: str, key: str, value: str) -> None:
        node = self.graph.nodes.get(node_id)
        if node is None or not key:
            return
        node.attributes[key] = value
        item = self._nodes.get(node_id)
        if item is not None:
            item.update()
        self.graph_changed.emit()

    def rename_node(self, node_id: str, label: str) -> None:
        node = self.graph.nodes.get(node_id)
        if node is None:
            return
        node.label = label
        item = self._nodes.get(node_id)
        if item is not None:
            item.update()
        self.graph_changed.emit()

    def set_kind(self, node_id: str, kind: str) -> None:
        node = self.graph.nodes.get(node_id)
        if node is None or not kind:
            return
        node.kind = kind
        item = self._nodes.get(node_id)
        if item is not None:
            item.update()
        self.graph_changed.emit()

    def register_kind(self, spec: KindSpec) -> None:
        self.registry.register(spec)
        for item in self._nodes.values():
            item.update()
        self.graph_changed.emit()

    def node_moved(self, node_id: str, position: Tuple[float, float]) -> None:
        node = self.graph.nodes.get(node_id)
        if node is not None:
            node.position = position
        for link in self._links:
            if link.edge.source == node_id or link.edge.target == node_id:
                link.refresh()

    def node_anchor(self, node_id: str, direction: str, port_name: str) -> QPointF:
        item = self._nodes.get(node_id)
        if item is None:
            return QPointF(0, 0)
        node = item.spec
        port = node.port(direction, port_name)
        if port is None:
            stack = node.outputs if direction == DIRECTION_OUT else node.inputs
            if stack:
                port = stack[0]
        if port is None:
            corner = QPointF(item.content_width(), 0) if direction == DIRECTION_OUT else QPointF(0, 0)
            return item.mapToScene(corner)
        return item.mapToScene(item.port_anchor(port))

    # --- pending drag link ---------------------------------------------------
    def begin_pending(self, start: PortItem) -> None:
        self._pending_start = start.scenePos()
        self._pending = QGraphicsPathItem()
        self._pending.setPen(QPen(theme.color("link_hot"), 1.6, Qt.PenStyle.DashLine))
        self._pending.setZValue(8)
        self.addItem(self._pending)
        self.move_pending(self._pending_start)

    def move_pending(self, point: QPointF) -> None:
        if self._pending is None:
            return
        start = self._pending_start or point
        dx = max(40.0, abs(point.x() - start.x()) * 0.45)
        path = QPainterPath(start)
        path.cubicTo(QPointF(start.x() + dx, start.y()), QPointF(point.x() - dx, point.y()), point)
        self._pending.setPath(path)

    def end_pending(self) -> None:
        if self._pending is not None:
            self.removeItem(self._pending)
            self._pending = None
        self._pending_start = None

    # --- validation and layout ----------------------------------------------
    def validate(self) -> List[Issue]:
        issues = validate_graph(self.graph)
        for item in self._nodes.values():
            item.set_flag("")
        for link in self._links:
            link.mark_invalid(False)
        for cycle in find_cycles(self.graph):
            ring = list(cycle) + cycle[:1]
            for position in range(len(cycle)):
                self._mark_link(ring[position], ring[position + 1], True)
        for issue in issues:
            for node_id in issue.subjects:
                item = self._nodes.get(node_id)
                if item is not None:
                    item.set_flag("check " + issue.code)
        return issues

    def _mark_link(self, source_id: str, target_id: str, flag: bool) -> None:
        for link in self._links:
            if link.edge.source == source_id and link.edge.target == target_id:
                link.mark_invalid(flag)

    def apply_layout(self) -> Dict[str, Tuple[float, float]]:
        heights = {node_id: item.content_height() for node_id, item in self._nodes.items()}
        positions = auto_layout(self.graph, heights=heights)
        for node_id, (x, y) in positions.items():
            item = self._nodes.get(node_id)
            if item is not None:
                item.setPos(x, y)
                node = self.graph.nodes.get(node_id)
                if node is not None:
                    node.position = (x, y)
        for link in self._links:
            link.refresh()
        self._fit_scene_rect()
        self.graph_changed.emit()
        return positions

    def pulse_edge(self, source_id: str, target_id: str) -> int:
        hits = 0
        for link in self._links:
            if link.edge.source == source_id and link.edge.target == target_id:
                link.pulse()
                hits += 1
        return hits

    @property
    def flow_enabled(self) -> bool:
        """Whether the edge flow animation is allowed to tick in this scene."""
        return self._flow_enabled

    def set_flow_enabled(self, enabled: bool) -> int:
        """The one explicit switch for edge flow animation; returns the timers it changed."""
        self._flow_enabled = bool(enabled)
        return self.start_animations() if self._flow_enabled else self.stop_animations()

    def start_animations(self) -> int:
        """Start the flow animation of every edge, when the scene allows it."""
        if not self._flow_enabled:
            return 0
        return sum(1 for link in self._links if link.start_flow())

    def stop_animations(self) -> int:
        """Stop every running edge flow animation; returns how many were stopped.

        This is what a hidden panel calls: a timer that keeps repainting an invisible
        scene is work nobody can see. The switch above decides whether the timers may
        run at all, so stopping them here never turns them back on by itself.
        """
        stopped = 0
        for link in self._links:
            if link.is_flowing():
                stopped += 1
            link.stop_pulse()
        return stopped

    def mark_node_activity(self, node_id: str, text: str = "active") -> None:
        item = self._nodes.get(node_id)
        if item is not None:
            item.set_flag(text)
            QTimer.singleShot(1200, lambda: item.set_flag("") if item.scene() is not None else None)

    def selected_node(self) -> Optional[NodeItem]:
        for item in self.selectedItems():
            if isinstance(item, NodeItem):
                return item
        return None

    def context_menu_for(self, item: Optional[QGraphicsItem], position: QPointF) -> QMenu:
        menu = QMenu()
        if isinstance(item, NodeItem):
            menu.setTitle(item.node_id)
            action = menu.addAction("Delete node")
            action.triggered.connect(lambda: self.remove_node(item.node_id))
        elif isinstance(item, LinkItem):
            menu.setTitle(f"{item.edge.source} -> {item.edge.target}")
            action = menu.addAction("Delete link")
            action.triggered.connect(lambda: self.remove_link(item))
        return menu

    def node_context_menu(self, item: NodeItem, position: QPointF) -> None:
        self.clearSelection()
        item.setSelected(True)
        self.node_selected.emit(item.node_id)
        menu = self.context_menu_for(item, position)
        if menu.isEmpty():
            return
        if self._view():
            menu.exec(self._view().mapToGlobal(position.toPoint()))

    def link_context_menu(self, item: LinkItem, position: QPointF) -> None:
        menu = self.context_menu_for(item, position)
        if menu.isEmpty():
            return
        if self._view():
            menu.exec(self._view().mapToGlobal(position.toPoint()))

    def _view(self):
        views = self.views()
        return views[0] if views else None


# ---------------------------------------------------------------------------
# View
# ---------------------------------------------------------------------------
class TopologyView(QGraphicsView):
    """Interactive view: zoom, pan, rubber band, port drag wiring, file drop.

    Zoom is one number the view reports every time it changes, so the panel can show it and
    the buttons, the keyboard and the wheel all end up in the same place. Fitting the graph
    stays the default way to open a document.
    """

    file_dropped = pyqtSignal(str)
    zoom_changed = pyqtSignal(float)

    MIN_SCALE = 0.1
    MAX_SCALE = 12.0

    def __init__(self, scene: TopologyScene, parent: Optional[QWidget] = None) -> None:
        super().__init__(scene, parent)
        self.topology_scene = scene
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        self.setDragMode(QGraphicsView.DragMode.RubberBandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setAcceptDrops(True)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.SmartViewportUpdate)
        self._drag_from: Optional[PortItem] = None

    def drawBackground(self, painter: QPainter, rect: QRectF) -> None:  # noqa: N802 - Qt naming
        painter.fillRect(rect, theme.color("window"))
        grid = QColor(theme.color("frame"))
        grid.setAlpha(90)
        painter.setPen(QPen(grid, 0.0))
        step = 40.0
        left = int(rect.left() - (rect.left() % step))
        top = int(rect.top() - (rect.top() % step))
        for x in range(left, int(rect.right()), int(step)):
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
        for y in range(top, int(rect.bottom()), int(step)):
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))

    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.apply_zoom(1.15 if event.angleDelta().y() > 0 else 1.0 / 1.15)
            event.accept()
            return
        super().wheelEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt naming
        item = self.itemAt(event.position().toPoint())
        if isinstance(item, PortItem) and event.button() == Qt.MouseButton.LeftButton:
            self._drag_from = item
            self.topology_scene.begin_pending(item)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if self._drag_from is not None:
            self.topology_scene.move_pending(self.mapToScene(event.position().toPoint()))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if self._drag_from is not None:
            target = self.itemAt(event.position().toPoint())
            start = self._drag_from
            self._drag_from = None
            self.topology_scene.end_pending()
            if isinstance(target, PortItem):
                self.topology_scene.connect_ports(start, target)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            for item in list(self.scene().selectedItems()):
                if isinstance(item, NodeItem):
                    self.topology_scene.remove_node(item.node_id)
                elif isinstance(item, LinkItem):
                    self.topology_scene.remove_link(item)
            event.accept()
            return
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier and event.key() in (Qt.Key.Key_Equal, Qt.Key.Key_Plus):
            self.zoom_in()
            event.accept()
            return
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier and event.key() == Qt.Key.Key_Minus:
            self.zoom_out()
            event.accept()
            return
        super().keyPressEvent(event)

    # --- zoom ----------------------------------------------------------------
    def zoom_level(self) -> float:
        """The scale currently in force, whatever path got us there."""
        return float(self.transform().m11())

    def apply_zoom(self, factor: float) -> None:
        """Scale the scene, clamped to a sane range, and report the number that resulted."""
        current = self.zoom_level()
        if current <= 0.0:
            return
        target = max(self.MIN_SCALE, min(self.MAX_SCALE, current * float(factor)))
        step = target / current
        if abs(step - 1.0) < 1e-9:
            return
        self.scale(step, step)
        self.zoom_changed.emit(self.zoom_level())

    def zoom_in(self) -> None:
        self.apply_zoom(1.15)

    def zoom_out(self) -> None:
        self.apply_zoom(1.0 / 1.15)

    def fit(self) -> None:
        bounds = self.scene().itemsBoundingRect()
        if not bounds.isEmpty():
            self.fitInView(bounds.adjusted(-40, -40, 40, 40), Qt.AspectRatioMode.KeepAspectRatio)
            self.zoom_changed.emit(self.zoom_level())

    # --- drops ---------------------------------------------------------------
    def dragEnterEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:  # noqa: N802 - Qt naming
        for url in event.mimeData().urls():
            self.file_dropped.emit(url.toLocalFile())
        event.acceptProposedAction()


# ---------------------------------------------------------------------------
# Panel


__all__ = [
    "CARD_STEP_X",
    "CARD_STEP_Y",
    "TopologyScene",
    "TopologyView",
]
