"""The board schematic of the workbench: a painted die layout, zoomed and pulsed.

This module draws a parsed board descriptor: one card per die with its parameters, the
links between dies as curves, and the pulse a stream event drives along them. It knows the
geometry of the drawing and nothing about artifacts, fault plans, exports or the panel that
hosts it: :mod:`gui.views.hardware` feeds it a board and asks it to zoom.

All rendering is local ``QPainter`` work: no icon, font, style or script is fetched from
anywhere, and the colours come from the theme palette of the workbench.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from PyQt6.QtCore import QPointF, QRectF, QSizeF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPainterPathStroker,
    QPen,
    QPolygonF,
    QTransform,
)
from PyQt6.QtWidgets import QWidget

from gui.model.hardware import BoardDescriptor, BoardDie, FaultPlan

from .. import theme

DIE_HUES = ("accent", "gf", "data", "smt", "pass", "warn")
VIRTUAL_W = 1240.0
VIRTUAL_H = 820.0
# The virtual canvas is only a starting size: a board with more dies than it can hold at a
# readable cell size grows it, and the zoom shows the rest. These are the cell bounds.
MIN_DIE_W = 250.0
MIN_DIE_H = 190.0
MAX_DIE_W = 340.0
MAX_DIE_H = 236.0
DIE_GAP = 34.0
DIE_MARGIN = 46.0
HEADER_BAND = 30.0
MIN_ZOOM = 0.25
MAX_ZOOM = 8.0
ZOOM_STEP = 1.2
# Text is kept readable at every zoom: when the fit scale is small the font grows in
# virtual units instead of shrinking on screen, and a line that no longer fits is dropped.
MIN_TEXT_PT = 6.5


def _fit_text(font: QFont, text: str, width: float) -> str:
    """One line that fits ``width`` drawing units, ellipsised by real font metrics."""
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
# Schematic
# ---------------------------------------------------------------------------
class SchematicView(QWidget):
    """Paints the die stack and its links, scaled to whatever the file declares.

    The view is a free canvas: it fits the whole board by default, then the person can
    zoom in and out and drag the drawing around to walk between the blocks, however many
    dies the file declares. Zooming is anchored on the cursor, the pan is in screen
    pixels, and hit testing goes through the same transform, so a click always lands on
    the block it is drawn on.
    """

    die_clicked = pyqtSignal(int)
    link_clicked = pyqtSignal(int)
    zoom_changed = pyqtSignal(float)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.board: Optional[BoardDescriptor] = None
        self.plan: Optional[FaultPlan] = None
        self._rects: Dict[int, QRectF] = {}
        self._link_paths: Dict[int, Tuple[QPainterPath, QPointF]] = {}
        self._transform = QTransform()
        self._selected_die: Optional[int] = None
        self._selected_link: Optional[int] = None
        self._active: set = set()
        self._virtual = QSizeF(VIRTUAL_W, VIRTUAL_H)
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self._scale = 1.0
        self._drag_origin: Optional[QPointF] = None
        self._drag_from = QPointF(0.0, 0.0)
        self._drag_moved = False
        self.setMinimumHeight(300)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    # --- data ----------------------------------------------------------------
    def set_board(self, board: Optional[BoardDescriptor]) -> None:
        self.board = board
        self._selected_die = None
        self._selected_link = None
        self.die_rects()
        self.reset_view()
        self.update()

    def set_fault_plan(self, plan: Optional[FaultPlan]) -> None:
        self.plan = plan
        self.update()

    def select_die(self, index: Optional[int]) -> None:
        self._selected_die = index
        self.update()

    @property
    def selected_die(self) -> Optional[int]:
        return self._selected_die

    @property
    def selected_link(self) -> Optional[int]:
        return self._selected_link

    def pulse_pair(self, first: str, second: str) -> int:
        """Flash the links that carry traffic between two node names."""
        if self.board is None:
            return 0
        hits = 0
        for link in self.board.links:
            if {link.source_name, link.target_name} == {first, second}:
                self._active.add(link.index)
                hits += 1
        if hits:
            self.update()
            QTimer.singleShot(1400, self._clear_active)
        return hits

    def _clear_active(self) -> None:
        self._active.clear()
        self.update()

    # --- geometry ------------------------------------------------------------
    def die_rects(self) -> Dict[int, QRectF]:
        """Adaptive placement: a balanced grid, on a canvas that grows with the die count.

        A two die board keeps the 1240 x 820 canvas it has always had. A board with many
        more dies than that can hold at a readable cell size pushes the canvas out, so
        every block keeps the room its text needs and the zoom, not the layout, decides
        how much of it is on screen.
        """
        if self.board is None or not self.board.dies:
            self._virtual = QSizeF(VIRTUAL_W, VIRTUAL_H)
            return {}
        total = len(self.board.dies)
        columns = max(1, int(math.ceil(math.sqrt(total))))
        rows = max(1, int(math.ceil(total / columns)))
        cell_w = max((VIRTUAL_W - 2 * DIE_MARGIN) / columns, MIN_DIE_W + DIE_GAP)
        cell_h = max((VIRTUAL_H - 2 * DIE_MARGIN) / rows, MIN_DIE_H + DIE_GAP)
        width = min(cell_w - DIE_GAP, MAX_DIE_W)
        height = min(cell_h - DIE_GAP, MAX_DIE_H)
        self._virtual = QSizeF(2 * DIE_MARGIN + columns * cell_w, 2 * DIE_MARGIN + rows * cell_h)
        rects: Dict[int, QRectF] = {}
        for position, die in enumerate(self.board.dies):
            row = position // columns
            column = position % columns
            center_x = DIE_MARGIN + column * cell_w + cell_w / 2.0
            center_y = DIE_MARGIN + row * cell_h + cell_h / 2.0
            rects[die.index] = QRectF(center_x - width / 2.0, center_y - height / 2.0, width, height)
        return rects

    # --- zoom and pan --------------------------------------------------------
    @property
    def zoom(self) -> float:
        """1.0 means the whole board is fitted on screen, the default the view opens with."""
        return self._zoom

    @property
    def virtual_size(self) -> QSizeF:
        return QSizeF(self._virtual)

    def zoom_percent(self) -> int:
        return int(round(self._zoom * 100))

    def _usable(self) -> QRectF:
        return QRectF(self.rect()).adjusted(8, HEADER_BAND, -8, -8)

    def _fit_scale(self) -> float:
        usable = self._usable()
        if self._virtual.width() <= 0 or self._virtual.height() <= 0:
            return 1.0
        return max(0.05, min(usable.width() / self._virtual.width(), usable.height() / self._virtual.height()))

    def _refresh_transform(self) -> QTransform:
        """Compose fit scale, zoom and pan into the one transform drawing and picking use."""
        self._scale = self._fit_scale() * self._zoom
        base = self._usable().center()
        transform = (
            QTransform()
            .translate(base.x() + self._pan.x(), base.y() + self._pan.y())
            .scale(self._scale, self._scale)
            .translate(-self._virtual.width() / 2.0, -self._virtual.height() / 2.0)
        )
        self._transform = transform
        return transform

    def set_zoom(self, value: float, anchor: Optional[QPointF] = None) -> None:
        """Scale the drawing, holding the point under ``anchor`` (the cursor) still."""
        target = max(MIN_ZOOM, min(MAX_ZOOM, float(value)))
        if abs(target - self._zoom) < 1e-6:
            return
        point = QPointF(anchor) if anchor is not None else self._usable().center()
        held = self._to_virtual(point)
        self._zoom = target
        self._refresh_transform()
        base = self._usable().center()
        self._pan = QPointF(
            point.x() - self._scale * (held.x() - self._virtual.width() / 2.0) - base.x(),
            point.y() - self._scale * (held.y() - self._virtual.height() / 2.0) - base.y(),
        )
        self._refresh_transform()
        self.zoom_changed.emit(self._zoom)
        self.update()

    def zoom_in(self) -> None:
        self.set_zoom(self._zoom * ZOOM_STEP)

    def zoom_out(self) -> None:
        self.set_zoom(self._zoom / ZOOM_STEP)

    def reset_view(self) -> None:
        """Back to the default: the whole board fitted, centred, zoom factor one."""
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self._refresh_transform()
        self.zoom_changed.emit(self._zoom)
        self.update()

    def pan_by(self, dx: float, dy: float) -> None:
        self._pan = QPointF(self._pan.x() + float(dx), self._pan.y() + float(dy))
        self._refresh_transform()
        self.update()

    def center_on(self, point: QPointF) -> None:
        """Slide the drawing until a point of the virtual canvas sits in the middle."""
        self._pan = QPointF(
            -self._scale * (point.x() - self._virtual.width() / 2.0),
            -self._scale * (point.y() - self._virtual.height() / 2.0),
        )
        self._refresh_transform()
        self.update()

    def focus_die(self, index: int) -> bool:
        """Bring one die into the middle of the view: how you walk between the blocks."""
        self.die_rects()
        self._refresh_transform()
        rect = self._rects.get(index)
        if rect is None:
            return False
        self.center_on(rect.center())
        return True

    def _edge_anchor(self, rect: QRectF, towards: QPointF) -> QPointF:
        center = rect.center()
        delta = towards - center
        if delta.x() == 0 and delta.y() == 0:
            return center
        scale = 1.0
        if delta.x():
            edge = rect.right() if delta.x() > 0 else rect.left()
            scale = min(scale, abs(edge - center.x()) / abs(delta.x()))
        if delta.y():
            edge = rect.bottom() if delta.y() > 0 else rect.top()
            scale = min(scale, abs(edge - center.y()) / abs(delta.y()))
        return center + QPointF(delta.x() * scale, delta.y() * scale)

    def build_paths(self) -> None:
        self._link_paths.clear()
        if self.board is None:
            return
        for link in self.board.links:
            start_rect = self._rects.get(link.source_index)
            end_rect = self._rects.get(link.target_index)
            if start_rect is None or end_rect is None:
                continue
            start = self._edge_anchor(start_rect, end_rect.center())
            end = self._edge_anchor(end_rect, start_rect.center())
            path = QPainterPath(start)
            if abs(end.x() - start.x()) >= abs(end.y() - start.y()):
                bend = max(30.0, abs(end.x() - start.x()) * 0.35)
                path.cubicTo(QPointF(start.x() + bend, start.y()), QPointF(end.x() - bend, end.y()), end)
            else:
                bend = max(30.0, abs(end.y() - start.y()) * 0.35)
                path.cubicTo(QPointF(start.x(), start.y() + bend), QPointF(end.x(), end.y() - bend), end)
            self._link_paths[link.index] = (path, end)

    # --- painting ------------------------------------------------------------
    def paintEvent(self, event) -> None:  # noqa: N802 - Qt naming
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), theme.color("window"))
        if self.board is None:
            painter.setPen(QPen(theme.color("text_dim")))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "no board loaded: open an exported board Verilog")
            painter.end()
            return

        self._rects = self.die_rects()
        painter.setWorldTransform(self._refresh_transform())
        self.build_paths()
        self._paint_links(painter)
        self._paint_dies(painter)
        painter.setWorldTransform(QTransform())
        self._paint_header(painter)
        painter.end()

    def _readable_font(self, font: QFont) -> QFont:
        """Keep text legible at any zoom: it grows in virtual units instead of shrinking."""
        if self._scale < 1.0:
            needed = MIN_TEXT_PT / max(self._scale, 0.02)
            if needed > font.pointSizeF():
                font.setPointSizeF(needed)
        return font

    def _line_width(self, base: float) -> float:
        """A pen width in virtual units that never falls below a hairline on screen."""
        return max(base, 1.3 / max(self._scale, 0.02))

    def _paint_header(self, painter: QPainter) -> None:
        """The band above the drawing, drawn in screen space so it is always readable."""
        summary = self.board.summary()
        band = QRectF(8.0, 6.0, max(40.0, self.width() - 16.0), 18.0)
        font = theme.mono_font(10.5)
        painter.setFont(font)
        note = ""
        if self.plan is not None and self.plan.masks:
            source = self.plan.source.name if self.plan.source else "testbench"
            note = f"masks forced by {source}"
        note_width = QFontMetrics(font).horizontalAdvance(note) + 14.0 if note else 0.0
        room = max(40.0, band.width() - note_width)
        label = f"{summary['board']}  {summary['dies']} dies  {summary['links']} links  provenance {summary['provenance']}"
        if self._zoom != 1.0:
            label += f"  zoom {self.zoom_percent()} pct"
        painter.setPen(QPen(theme.color("text")))
        painter.drawText(QRectF(band.left(), band.top(), room, band.height()), Qt.AlignmentFlag.AlignLeft, _fit_text(font, label, room))
        if note:
            painter.setPen(QPen(theme.color("warn")))
            painter.drawText(band, Qt.AlignmentFlag.AlignRight, note)

    def _paint_links(self, painter: QPainter) -> None:
        if self.board is None:
            return
        for link in self.board.links:
            entry = self._link_paths.get(link.index)
            if entry is None:
                continue
            path, end = entry
            hot = link.index in self._active
            picked = link.index == self._selected_link
            base = theme.color("link_hot") if hot else (theme.color("data") if picked else theme.color("link"))
            painter.setPen(QPen(base, self._line_width(3.4 if hot else 2.2 if picked else 1.5)))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)

            tail = path.pointAtPercent(0.92)
            angle = math.atan2(end.y() - tail.y(), end.x() - tail.x())
            head = 11.0
            arrow = QPolygonF(
                [
                    end,
                    end - QPointF(head * math.cos(angle - 0.42), head * math.sin(angle - 0.42)),
                    end - QPointF(head * math.cos(angle + 0.42), head * math.sin(angle + 0.42)),
                ]
            )
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(base))
            painter.drawPolygon(arrow)

            font = self._readable_font(theme.mono_font(9.0))
            height = QFontMetrics(font).height()
            mid = path.pointAtPercent(0.5)
            cell = QRectF(mid.x() - 90.0, mid.y() - height / 2.0, 180.0, height)
            painter.setFont(font)
            painter.setPen(QPen(base))
            painter.drawText(cell, Qt.AlignmentFlag.AlignCenter, _fit_text(font, f"L{link.index} {link.signal_count} sig", cell.width()))

    def _paint_dies(self, painter: QPainter) -> None:
        for die in self.board.dies:
            rect = self._rects.get(die.index)
            if rect is None:
                continue
            accent = theme.color(DIE_HUES[die.index % len(DIE_HUES)])
            picked = die.index == self._selected_die

            shape = QPainterPath()
            shape.addRoundedRect(rect, 10, 10)
            gradient = QLinearGradient(rect.topLeft(), rect.bottomLeft())
            gradient.setColorAt(0.0, theme.color("panel_alt"))
            gradient.setColorAt(1.0, theme.color("panel"))
            painter.setBrush(QBrush(gradient))
            painter.setPen(QPen(accent, self._line_width(3.0 if picked else 1.4)))
            painter.drawPath(shape)
            self._paint_die_body(painter, die, rect, accent)

    def _paint_die_body(self, painter: QPainter, die: BoardDie, rect: QRectF, accent: QColor) -> None:
        """What a block can show at this zoom, from the die name down, without overlap."""
        pad = 12.0
        inner = max(10.0, rect.width() - 2 * pad)
        used = 16.0

        name_font = self._readable_font(theme.ui_font(12.0, True))
        name_h = QFontMetrics(name_font).height()
        painter.setFont(name_font)
        painter.setPen(QPen(accent))
        painter.drawText(QRectF(rect.left() + pad, rect.top() + 8, inner, name_h), Qt.AlignmentFlag.AlignLeft, _fit_text(name_font, die.name, inner))
        used += name_h + 4.0

        id_font = self._readable_font(theme.mono_font(9.5))
        id_h = QFontMetrics(id_font).height()
        suffix = "  standalone" if die.standalone else ""
        id_text = f"node id {die.node_id} of {die.total_nodes}{suffix}"
        if rect.height() - used > 2 * (id_h + 4.0) + 30.0:
            painter.setFont(id_font)
            painter.setPen(QPen(theme.color("text_dim")))
            painter.drawText(QRectF(rect.left() + pad, rect.top() + used, inner, id_h), Qt.AlignmentFlag.AlignLeft, _fit_text(id_font, id_text, inner))
            used += id_h + 4.0

        band = QRectF(rect.left() + pad, rect.top() + used, inner, max(0.0, rect.height() - used - 12.0))
        used += self._paint_mask(painter, die, band, accent)

        lines: List[str] = []
        if die.chip_instance:
            lines.append(f"chip   {die.chip_module} {die.chip_instance}")
        if die.switch_instance:
            lines.append(f"switch {die.switch_module} {die.switch_instance}")
        lines.append(f"pins {len(die.pins)}  slots {die.channel_slots}  tied {len(die.tied_slots)}")
        row_font = self._readable_font(theme.mono_font(9.0))
        row_h = QFontMetrics(row_font).height()
        space = rect.height() - used - 16.0
        keep = max(0, min(len(lines), int(space // (row_h + 2.0))))
        y = rect.bottom() - 8.0 - keep * (row_h + 2.0)
        painter.setFont(row_font)
        painter.setPen(QPen(theme.color("text")))
        for text in lines[len(lines) - keep :] if keep else []:
            painter.drawText(QRectF(rect.left() + pad, y, inner, row_h), Qt.AlignmentFlag.AlignLeft, _fit_text(row_font, text, inner))
            y += row_h + 2.0

    def _paint_mask(self, painter: QPainter, die: BoardDie, band: QRectF, accent: QColor) -> float:
        """One cell per routing slot: filled means the route is open. Returns the height used."""
        forced = self._forced_mask(die)
        bits = forced if forced is not None else die.mask_bits()
        if not bits:
            return 0.0
        font = self._readable_font(theme.mono_font(8.5))
        label_h = QFontMetrics(font).height()
        gap = 4.0
        room_w = (band.width() + gap) / len(bits) - gap
        box = min(15.0, room_w, max(0.0, band.height() - label_h - 6.0))
        box = max(box, min(10.0 / max(self._scale, 0.02), room_w))
        if box < 6.0 or band.height() < label_h + box + 6.0:
            return 0.0
        top = band.top() + label_h + 2.0
        painter.setFont(font)
        painter.setPen(QPen(theme.color("text_dim")))
        label = "testbench mask" if forced else "routing mask"
        painter.drawText(QRectF(band.left(), band.top(), band.width(), label_h), Qt.AlignmentFlag.AlignLeft, _fit_text(font, label, band.width()))
        # Built once for the whole band: one cell per routing slot would otherwise build a
        # pen and a brush per cell on every repaint. QPainter copies what you hand it, so
        # sharing these does not leak a style from one cell into the next.
        pen_open = QPen(accent.darker(130), self._line_width(1.0))
        brush_open = QBrush(accent)
        pen_shut = QPen(theme.color("frame"), self._line_width(1.0))
        brush_shut = QBrush(theme.color("window"))
        pen_digit = QPen(theme.color("text_dim"))
        for slot, bit in enumerate(bits):
            x = band.left() + slot * (box + gap)
            if x + box > band.right():
                break
            cell = QRectF(x, top, box, box)
            if bit:
                painter.setPen(pen_open)
                painter.setBrush(brush_open)
            else:
                painter.setPen(pen_shut)
                painter.setBrush(brush_shut)
            painter.drawRect(cell)
            if box >= 9.0:
                painter.setPen(pen_digit)
                painter.drawText(cell, Qt.AlignmentFlag.AlignCenter, str(slot))
        return label_h + 2.0 + box + 6.0

    def _forced_mask(self, die: BoardDie) -> Optional[List[int]]:
        """A testbench mask for this die index overrides what the board file says."""
        if self.plan is None or not self.plan.masks:
            return None
        wanted = {f"M{die.index}_MESH", f"M{die.index}_MASK"}
        key = next((name for name in self.plan.masks if name.upper() in wanted), None)
        if key is None:
            return None
        width = self.plan.mask_widths.get(key, 0)
        value = self.plan.masks[key]
        return [(value >> slot) & 1 for slot in range(width)]

    # --- hit testing and navigation -----------------------------------------
    def _to_virtual(self, point: QPointF) -> QPointF:
        inverted, ok = self._transform.inverted()
        return inverted.map(point) if ok else QPointF(point)

    def _pick(self, point: QPointF) -> bool:
        """Select the die or link under a screen point; the transform makes it zoom proof."""
        position = self._to_virtual(point)
        for index, rect in self._rects.items():
            if rect.contains(position):
                self._selected_die = index
                self._selected_link = None
                self.die_clicked.emit(index)
                self.update()
                return True
        stroker = QPainterPathStroker()
        stroker.setWidth(max(16.0, 12.0 / max(self._scale, 0.02)))
        for index, entry in self._link_paths.items():
            if stroker.createStroke(entry[0]).contains(position):
                self._selected_link = index
                self._selected_die = None
                self.link_clicked.emit(index)
                self.update()
                return True
        return False

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt naming
        point = QPointF(event.position())
        if event.button() == Qt.MouseButton.MiddleButton:
            self._begin_drag(point)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            if not self._pick(point):
                # not on a block or a link: the drag walks through the board, a click clears
                self._begin_drag(point)
            event.accept()
            return
        super().mousePressEvent(event)

    def _begin_drag(self, point: QPointF) -> None:
        self._drag_origin = point
        self._drag_from = QPointF(self._pan)
        self._drag_moved = False
        self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if self._drag_origin is None:
            super().mouseMoveEvent(event)
            return
        current = QPointF(event.position())
        delta = current - self._drag_origin
        if not self._drag_moved and (abs(delta.x()) > 2 or abs(delta.y()) > 2):
            self._drag_moved = True
        if self._drag_moved:
            self._pan = QPointF(self._drag_from.x() + delta.x(), self._drag_from.y() + delta.y())
            self._refresh_transform()
            self.update()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt naming
        """Keep the transform current so a click never uses the maths of an older size."""
        super().resizeEvent(event)
        self._refresh_transform()
        self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if self._drag_origin is None or event.button() not in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton):
            super().mouseReleaseEvent(event)
            return
        moved = self._drag_moved
        self._drag_origin = None
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        if not moved and event.button() == Qt.MouseButton.LeftButton:
            self._selected_die = None
            self._selected_link = None
            self.update()

    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt naming
        """Zooming is anchored on the cursor, so the block you point at stays under it."""
        steps = event.angleDelta().y()
        if steps == 0:
            super().wheelEvent(event)
            return
        factor = ZOOM_STEP if steps > 0 else 1.0 / ZOOM_STEP
        self.set_zoom(self._zoom * factor, event.position())
        event.accept()

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt naming
        key = event.key()
        if key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.zoom_in()
        elif key in (Qt.Key.Key_Minus, Qt.Key.Key_Underscore):
            self.zoom_out()
        elif key == Qt.Key.Key_0:
            self.reset_view()
        elif key == Qt.Key.Key_Left:
            self.pan_by(60, 0)
        elif key == Qt.Key.Key_Right:
            self.pan_by(-60, 0)
        elif key == Qt.Key.Key_Up:
            self.pan_by(0, 60)
        elif key == Qt.Key.Key_Down:
            self.pan_by(0, -60)
        else:
            super().keyPressEvent(event)




__all__ = [
    "DIE_GAP",
    "DIE_HUES",
    "DIE_MARGIN",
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
]
