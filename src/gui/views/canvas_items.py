"""The drawable items of the topology canvas: ports, node cards, links.

This module is the paint layer of the canvas: it knows the geometry of a node card and of
a connectable port, and nothing about documents, selection policy or the panel around it.
:class:`gui.views.canvas_view.TopologyScene` creates these items and keeps them in step
with the graph model; the items call back into the scene through the three hooks they need
(node moved, node menu, link menu), which is why the scene class is imported where it is
used and not at module level.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from PyQt6.QtCore import (
    QAbstractAnimation,
    QPointF,
    QRectF,
    Qt,
    QVariantAnimation,
)
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QCursor,
    QFont,
    QFontMetrics,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPainterPathStroker,
    QPen,
)
from PyQt6.QtWidgets import (
    QGraphicsItem,
    QGraphicsObject,
    QGraphicsTextItem,
)

from gui.model.topology import (
    DIRECTION_IN,
    DIRECTION_OUT,
    EdgeSpec,
    KindRegistry,
    NodeSpec,
    PortSpec,
)

from .. import theme

if TYPE_CHECKING:  # the scene of the next module builds these items, never the opposite
    from .canvas_view import TopologyScene


def _is_topology_scene(scene: Any) -> bool:
    """Is this scene the one of the canvas? Checked where used, to avoid an import cycle."""
    from .canvas_view import TopologyScene

    return isinstance(scene, TopologyScene)

NODE_WIDTH = 208.0
NODE_MAX_WIDTH = 264.0
HEADER_HEIGHT = 26.0
LABEL_BAND = 22.0
PORT_ROW = 19.0
PORT_HIT = 12.0
FOOTER_BAND = 16.0


def _accent_of(kind: str, registry: KindRegistry) -> str:
    return registry.get(kind).accent


def _fit_text(font: QFont, text: str, width: float) -> str:
    """Shrink ``text`` to one line that fits ``width`` scene units, ellipsis when trimmed."""
    flat = " ".join(str(text).split())
    room = int(max(0.0, float(width)))
    if room <= 0:
        return ""
    metrics = QFontMetrics(font)
    if metrics.horizontalAdvance(flat) <= room:
        return flat
    trimmed = metrics.elidedText(flat, Qt.TextElideMode.ElideRight, room)
    return trimmed if trimmed else flat[:1]


# ---------------------------------------------------------------------------
# Items
# ---------------------------------------------------------------------------
class PortItem(QGraphicsObject):
    """A connectable dot on the side of a node, one per entry of the port stack."""

    def __init__(self, node: "NodeItem", port: PortSpec, parent: Optional[QGraphicsItem] = None) -> None:
        super().__init__(parent)
        self.node = node
        self.port = port
        self._hover = False
        self.setAcceptHoverEvents(True)
        self.setZValue(6)
        self.setToolTip(f"{port.direction} {port.name}")
        self.setPos(self._anchor())

    @property
    def direction(self) -> str:
        return self.port.direction

    @property
    def node_id(self) -> str:
        return self.node.node_id

    def _anchor(self) -> QPointF:
        return self.node.port_anchor(self.port)

    def sync(self) -> None:
        self.prepareGeometryChange()
        self.setPos(self._anchor())

    def boundingRect(self) -> QRectF:  # noqa: N802 - Qt naming
        half = PORT_HIT / 2.0
        return QRectF(-half, -half, PORT_HIT, PORT_HIT)

    def paint(self, painter: QPainter, option, widget=None) -> None:  # noqa: N802 - Qt naming
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        accent = theme.color(_accent_of(self.node.kind, self.node.registry))
        radius = 4.0 if not self._hover else 5.5
        if self.port.origin == "payload":
            painter.setPen(QPen(accent.darker(120), 1.4))
            painter.setBrush(QBrush(accent))
        else:
            painter.setPen(QPen(accent, 1.4))
            painter.setBrush(QBrush(theme.color("window")))
        painter.drawEllipse(QPointF(0, 0), radius, radius)

    def hoverEnterEvent(self, event) -> None:  # noqa: N802 - Qt naming
        self._hover = True
        self.prepareGeometryChange()
        self.update()

    def hoverLeaveEvent(self, event) -> None:  # noqa: N802 - Qt naming
        self._hover = False
        self.prepareGeometryChange()
        self.update()

    def itemChange(self, change, value):  # noqa: N802 - Qt naming
        return value


class NodeItem(QGraphicsObject):
    """The drawing of one NodeSpec: header, label, attributes, and the two port stacks."""

    def __init__(self, spec: NodeSpec, registry: KindRegistry, parent: Optional[QGraphicsItem] = None) -> None:
        super().__init__(parent)
        self.spec = spec
        self.registry = registry
        self._port_items: Dict[str, PortItem] = {}
        self._flag: Optional[QGraphicsTextItem] = None
        self._flag_text = ""
        self._selected = False
        self._width_cache: Optional[float] = None
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, True)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, True)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges, True)
        self.setAcceptHoverEvents(True)
        self.setZValue(4)
        if spec.position:
            self.setPos(spec.position[0], spec.position[1])
        self.rebuild_ports()

    # --- identity ------------------------------------------------------------
    @property
    def node_id(self) -> str:
        return self.spec.node_id

    @property
    def kind(self) -> str:
        return self.spec.kind

    def ports_of(self, direction: str) -> List[PortItem]:
        return [item for key, item in self._port_items.items() if key.startswith(f"{direction}:")]

    def port_item(self, direction: str, name: str) -> Optional[PortItem]:
        return self._port_items.get(f"{direction}:{name}")

    # --- geometry ------------------------------------------------------------
    def port_row_count(self) -> int:
        return max(1, len(self.spec.inputs), len(self.spec.outputs))

    def footer_height(self) -> float:
        """Reserved band for the attribute counter and the validation badge."""
        if self.spec.attributes or self._flag_text:
            return FOOTER_BAND + 4.0
        return 6.0

    def content_height(self) -> float:
        """Header, label, one row per port and the footer: nothing overlaps."""
        return HEADER_HEIGHT + LABEL_BAND + self.port_row_count() * PORT_ROW + self.footer_height()

    def content_width(self) -> float:
        """Card width: wide enough for the longest title, label or port name it can show."""
        if self._width_cache is None:
            self._width_cache = self._measure_width()
        return self._width_cache

    def _measure_width(self) -> float:
        title_font = theme.ui_font(9.0, True)
        label_font = theme.mono_font(10.0, True)
        port_font = theme.mono_font(8.0)
        widest_port = 0
        for port in self.spec.ports:
            widest_port = max(widest_port, QFontMetrics(port_font).horizontalAdvance(_flat(port.name)))
        needed = 2.0 * (widest_port + 20.0)
        needed = max(needed, QFontMetrics(title_font).horizontalAdvance(_flat(self.registry.get(self.kind).title)) + 20.0)
        needed = max(needed, QFontMetrics(label_font).horizontalAdvance(_flat(self.spec.label)) + 20.0)
        return max(NODE_WIDTH, min(NODE_MAX_WIDTH, needed))

    def boundingRect(self) -> QRectF:  # noqa: N802 - Qt naming
        return QRectF(0, 0, self.content_width(), self.content_height())

    def port_anchor(self, port: PortSpec) -> QPointF:
        stack = port.direction == DIRECTION_OUT and self.spec.outputs or self.spec.inputs
        index = 0
        for position, candidate in enumerate(stack):
            if candidate.name == port.name:
                index = position
                break
        y = HEADER_HEIGHT + LABEL_BAND + index * PORT_ROW + PORT_ROW / 2.0
        x = self.content_width() if port.direction == DIRECTION_OUT else 0.0
        return QPointF(x, y)

    def port_label_band(self, direction: str) -> QRectF:
        """Where a port name is drawn, inside the card and clear of the port dot."""
        width = self.content_width()
        name_width = max(24.0, width / 2.0 - 22.0)
        if direction == DIRECTION_OUT:
            return QRectF(width - 16.0 - name_width, 0.0, name_width, PORT_ROW)
        return QRectF(16.0, 0.0, name_width, PORT_ROW)

    def refresh_text(self) -> None:
        """Drop the measured width and the tool tip after the spec or the registry changed."""
        self._width_cache = None
        self._refresh_tool_tip()
        self.prepareGeometryChange()
        self.update()

    def _refresh_tool_tip(self) -> None:
        kind = self.registry.get(self.kind)
        lines = [f"{self.spec.node_id}  ({kind.title})"]
        if self.spec.label and self.spec.label != self.spec.node_id:
            lines.append(f"label {self.spec.label}")
        lines += [f"in   {port.name}" for port in self.spec.inputs]
        lines += [f"out  {port.name}" for port in self.spec.outputs]
        if self.spec.attributes:
            keys = ", ".join(sorted(self.spec.attributes))
            lines.append(f"attributes {keys}")
        self.setToolTip("\n".join(lines))

    def rebuild_ports(self) -> None:
        scene = self.scene()
        for item in self._port_items.values():
            item.setParentItem(None)
            if scene is not None:
                scene.removeItem(item)
        self._port_items.clear()
        for port in self.spec.ports:
            item = PortItem(self, port, self)
            self._port_items[port.key] = item
        self.prepareGeometryChange()
        self._width_cache = None
        self._refresh_tool_tip()
        self.update()

    def sync_ports(self) -> None:
        for item in self._port_items.values():
            item.sync()

    # --- presentation --------------------------------------------------------
    def set_flag(self, text: str) -> None:
        """Overlay a short badge, used by validation and by the stream to mark activity."""
        if text == self._flag_text:
            return
        self._flag_text = text
        self.prepareGeometryChange()
        self.update()

    def paint(self, painter: QPainter, option, widget=None) -> None:  # noqa: N802 - Qt naming
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        width = self.content_width()
        height = self.content_height()
        accent = QColor(theme.color(_accent_of(self.kind, self.registry)))
        body = QRectF(0.0, 0.0, width, height)

        outline = QPainterPath()
        outline.addRoundedRect(body, 8, 8)
        gradient = QLinearGradient(body.topLeft(), body.bottomLeft())
        gradient.setColorAt(0.0, theme.color("panel_alt"))
        gradient.setColorAt(1.0, theme.color("panel"))
        painter.setPen(QPen(Qt.PenStyle.NoPen))
        painter.setBrush(QBrush(gradient))
        painter.drawPath(outline)

        # The header band is a plain rectangle clipped by the card outline: filling two
        # overlapping sub paths punched the band out instead, because QPainterPath fills
        # with the odd even rule by default.
        painter.setClipPath(outline)
        header = QRectF(body.left(), body.top(), width, HEADER_HEIGHT)
        label = QRectF(body.left(), header.bottom(), width, LABEL_BAND)
        painter.setPen(QPen(Qt.PenStyle.NoPen))
        painter.setBrush(QBrush(accent))
        painter.drawRect(header)
        painter.setPen(QPen(accent.darker(150), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawLine(label.topLeft(), label.topRight())
        painter.drawLine(header.bottomLeft(), header.bottomRight())
        painter.setClipping(False)

        border = accent if self._selected else theme.color("frame")
        painter.setPen(QPen(QColor(border), 2 if self._selected else 1))
        painter.drawPath(outline)

        title_font = theme.ui_font(9.0, True)
        painter.setFont(title_font)
        painter.setPen(QPen(QColor("#0b0f14")))
        title_cell = QRectF(header.left() + 10.0, header.top(), width - 20.0, HEADER_HEIGHT)
        painter.drawText(
            title_cell,
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            _fit_text(title_font, self.registry.get(self.kind).title, title_cell.width()),
        )

        label_font = theme.mono_font(10.0, True)
        painter.setFont(label_font)
        painter.setPen(QPen(theme.color("text")))
        label_cell = QRectF(body.left() + 10.0, label.top(), width - 20.0, LABEL_BAND)
        painter.drawText(
            label_cell,
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            _fit_text(label_font, self.spec.label, label_cell.width()),
        )

        port_font = theme.mono_font(8.0)
        painter.setFont(port_font)
        painter.setPen(QPen(theme.color("text_dim")))
        for port in self.spec.inputs:
            band = self.port_label_band(DIRECTION_IN)
            anchor = self.port_anchor(port)
            cell = QRectF(band.left(), anchor.y() - PORT_ROW / 2.0, band.width(), band.height())
            painter.drawText(cell, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, _fit_text(port_font, port.name, cell.width()))
        for port in self.spec.outputs:
            band = self.port_label_band(DIRECTION_OUT)
            anchor = self.port_anchor(port)
            cell = QRectF(band.left(), anchor.y() - PORT_ROW / 2.0, band.width(), band.height())
            painter.drawText(cell, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, _fit_text(port_font, port.name, cell.width()))

        if self.spec.attributes or self._flag_text:
            footer_top = height - self.footer_height()
            if self._flag_text:
                painter.setPen(QPen(theme.color("warn")))
                flag_cell = QRectF(body.left() + 10.0, footer_top, width * 0.55, FOOTER_BAND)
                painter.drawText(flag_cell, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, _fit_text(label_font, self._flag_text, flag_cell.width()))
            if self.spec.attributes:
                painter.setFont(theme.mono_font(8.0))
                painter.setPen(QPen(theme.color("data")))
                count_cell = QRectF(body.left() + width * 0.45, footer_top, width * 0.55 - 10.0, FOOTER_BAND)
                painter.drawText(count_cell, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, f"{len(self.spec.attributes)} attributes")

    def itemChange(self, change, value):  # noqa: N802 - Qt naming
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            self.sync_ports()
            scene = self.scene()
            if _is_topology_scene(scene):
                scene.node_moved(self.node_id, (value.x(), value.y()))
        elif change == QGraphicsItem.GraphicsItemChange.ItemSelectedHasChanged:
            self._selected = bool(value)
            self.update()
        return value

    def contextMenuEvent(self, event) -> None:  # noqa: N802 - Qt naming
        scene = self.scene()
        if _is_topology_scene(scene):
            scene.node_context_menu(self, event.scenePos())
        event.accept()


class LinkItem(QGraphicsObject):
    """Directed cubic Bezier between two ports, with an arrow head and a pulse mode."""

    def __init__(self, edge: EdgeSpec, source: Optional[PortItem], target: Optional[PortItem], scene: "TopologyScene") -> None:
        super().__init__()
        self.edge = edge
        self.source = source
        self.target = target
        self._scene = scene
        self._phase = 0.0
        self._pulse = 0.0
        self._selected = False
        self._invalid = False
        self.setAcceptHoverEvents(True)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, True)
        self.setZValue(2)
        self._animation = QVariantAnimation(self)
        self._animation.setDuration(1400)
        self._animation.setStartValue(0.0)
        self._animation.setEndValue(1.0)
        self._animation.setLoopCount(-1)
        self._animation.valueChanged.connect(self._on_phase)
        if scene.flow_enabled:
            self._animation.start()
        self.refresh()

    def _on_phase(self, value) -> None:
        self._phase = float(value)
        if self._pulse > 0.0:
            self._pulse = max(0.0, self._pulse - 0.02)
        self.update()

    def endpoints(self) -> Tuple[QPointF, QPointF]:
        if self.source is not None and self.target is not None:
            return self.source.scenePos(), self.target.scenePos()
        scene = self._scene
        start = scene.node_anchor(self.edge.source, DIRECTION_OUT, self.edge.source_port)
        end = scene.node_anchor(self.edge.target, DIRECTION_IN, self.edge.target_port)
        return start, end

    def build_path(self) -> QPainterPath:
        start, end = self.endpoints()
        dx = max(40.0, abs(end.x() - start.x()) * 0.45)
        path = QPainterPath(start)
        path.cubicTo(QPointF(start.x() + dx, start.y()), QPointF(end.x() - dx, end.y()), end)
        return path

    def refresh(self) -> None:
        self.prepareGeometryChange()
        self._path = self.build_path()
        stroker = QPainterPathStroker()
        stroker.setWidth(12.0)
        self._bounds = stroker.createStroke(self._path).boundingRect()
        self.update()

    def boundingRect(self) -> QRectF:  # noqa: N802 - Qt naming
        bounds = getattr(self, "_bounds", None)
        if bounds is None or bounds.isEmpty():
            return QRectF(-1, -1, 2, 2)
        return bounds

    def shape(self) -> QPainterPath:  # noqa: N802 - Qt naming
        stroker = QPainterPathStroker()
        stroker.setWidth(14.0)
        return stroker.createStroke(self._path)

    def is_flowing(self) -> bool:
        """Whether the flow timer of this edge is ticking right now."""
        return self._animation.state() == QAbstractAnimation.State.Running

    def start_flow(self) -> bool:
        """Start the flow timer, and refuse when the scene has animation switched off."""
        if not self._scene.flow_enabled or self.is_flowing():
            return False
        self._animation.start()
        return True

    def pulse(self) -> None:
        self._pulse = 1.0
        self.start_flow()
        self.update()

    def stop_pulse(self) -> None:
        """Release the flow animation of this edge; used when the panel is torn down."""
        self._pulse = 0.0
        self._animation.stop()
        self.update()

    def mark_invalid(self, flag: bool) -> None:
        self._invalid = bool(flag)
        self.update()

    def paint(self, painter: QPainter, option, widget=None) -> None:  # noqa: N802 - Qt naming
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        base = theme.color("link")
        if self._invalid:
            base = theme.color("fail")
        elif self._selected:
            base = theme.color("link_hot")
        width = 1.6 + 2.2 * self._pulse
        painter.setPen(QPen(base, width, Qt.PenStyle.SolidLine if self._pulse <= 0.0 else Qt.PenStyle.DashLine, Qt.PenCapStyle.RoundCap))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(self._path)

        start, end = self.endpoints()
        arrow = QPainterPath()
        angle = _angle_of(start, end)
        head = 9.0
        arrow.moveTo(end)
        arrow.lineTo(end - QPointF(head * _cos(angle - 0.5), head * _sin(angle - 0.5)))
        arrow.lineTo(end - QPointF(head * _cos(angle + 0.5), head * _sin(angle + 0.5)))
        arrow.closeSubpath()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(base))
        painter.drawPath(arrow)

        if self._pulse > 0.0:
            point = self._path.pointAtPercent(min(1.0, self._phase))
            painter.setBrush(QBrush(theme.color("link_hot")))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(point, 4.5, 4.5)

        label = self.edge.label or self.edge.target_port or self.edge.source_port
        if label:
            mid = self._path.pointAtPercent(0.5)
            painter.setFont(theme.mono_font(7.5))
            painter.setPen(QPen(theme.color("text_dim")))
            painter.drawText(QRectF(mid.x() - 60, mid.y() - 12, 120, 12), Qt.AlignmentFlag.AlignCenter, _elide(label, 22))

    def itemChange(self, change, value):  # noqa: N802 - Qt naming
        if change == QGraphicsItem.GraphicsItemChange.ItemSelectedHasChanged:
            self._selected = bool(value)
            self.update()
        return value

    def hoverEnterEvent(self, event) -> None:  # noqa: N802 - Qt naming
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))

    def contextMenuEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if _is_topology_scene(self._scene):
            self._scene.link_context_menu(self, event.scenePos())
        event.accept()


def _flat(text: str) -> str:
    return " ".join(str(text).split())


def _elide(text: str, width: int) -> str:
    flat = _flat(text)
    return flat if len(flat) <= width else flat[: max(1, width - 1)] + "~"


def _cos(angle: float) -> float:
    return math.cos(angle)


def _sin(angle: float) -> float:
    return math.sin(angle)


def _angle_of(start: QPointF, end: QPointF) -> float:
    return math.atan2(end.y() - start.y(), end.x() - start.x())
