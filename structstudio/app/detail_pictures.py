"""Pictures of the rebar detailing values (Define > Project Settings > Rebar, 2026-12-10): what
each value of the development / lap / hook table measures - a straight bar's ld, a lap, a hooked
bar's ldh, a standard hook's bend and extension, a tie's 135-degree hook - with the value of the
bar size picked, the one picked drawn stronger.  Drawings, not to scale."""
from __future__ import annotations

import math
from typing import Dict

from PySide6 import QtCore, QtGui, QtWidgets

# the picture each value is shown on
KIND_OF = {"ld": "ld", "ld_top": "ld", "lap": "lap", "lap_top": "lap", "ldh": "ldh",
           "hook_bend": "hook", "ext90": "hook", "tie_bend": "tie", "ext135": "tie"}
TITLES = {"ld": "Straight bar: development", "lap": "Lap splice (class B)", "ldh": "Hooked bar: development",
          "hook": "Standard hook (90°)", "tie": "Stirrup / tie hook (135°)"}

CONCRETE = QtGui.QColor(225, 225, 225)
EDGE = QtGui.QColor(150, 150, 150)
BAR = QtGui.QColor(150, 30, 30)
DIM = QtGui.QColor(70, 110, 170)
PICKED = QtGui.QColor(230, 120, 0)


class DetailPicture(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.kind, self.key = "ld", "ld"
        self.size = ""
        self.manual = set()
        self.review = False
        self.texts: Dict[str, str] = {}
        # Size the drawing and its labels together at larger UI fonts.
        self._scale = max(1., self.fontMetrics().height() / 17.)
        self.setFixedWidth(math.ceil(260 * self._scale))
        self.setMinimumHeight(math.ceil(240 * self._scale))

    def show_value(self, key: str, size: str, texts: Dict[str, str], manual=(), *, review=False):
        """The picture of value ``key`` for bar ``size`` (texts: key -> the value as shown)."""
        self.key = key if key in KIND_OF else "ld"
        self.kind = KIND_OF[self.key]
        self.size, self.texts = size, dict(texts)
        self.manual = set(manual)
        self.review = review
        self.setToolTip("\n".join(self._label(k, k) for k in texts))
        self.update()

    # ------------------------------------------------------------------ drawing helpers
    def _label(self, key: str, name: str) -> str:
        v = self.texts.get(key, "")
        mark = "*" if key in self.manual else ""
        return f"{name}{mark} = {v}" if v else name

    def _pen(self, key: str = "") -> QtGui.QPen:
        picked = key and key == self.key
        return QtGui.QPen(PICKED if picked else DIM, 2.0 if picked else 1.0)

    def _dim(self, p: QtGui.QPainter, a: QtCore.QPointF, b: QtCore.QPointF, text: str, key: str,
             side: float = 1.0):
        """A dimension line a-b with ticks and its text beside it (``side`` +1 / -1)."""
        p.setPen(self._pen(key))
        p.drawLine(a, b)
        dx, dy = b.x() - a.x(), b.y() - a.y()
        n = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / n * 4, dx / n * 4
        for q in (a, b):
            p.drawLine(QtCore.QPointF(q.x() - nx, q.y() - ny), QtCore.QPointF(q.x() + nx, q.y() + ny))
        f = p.font()
        f.setBold(key == self.key)
        p.setFont(f)
        mid = QtCore.QPointF((a.x() + b.x()) / 2, (a.y() + b.y()) / 2)
        fm = QtGui.QFontMetricsF(f)
        w, h = fm.horizontalAdvance(text), fm.height()
        off = 12 * side
        if abs(dx) >= abs(dy):  # (horizontal: above / below)
            r = QtCore.QRectF(mid.x() - w / 2, mid.y() + (off - h if side < 0 else off - h / 2 + 4), w, h)
        else:  # (vertical: left / right)
            r = QtCore.QRectF(mid.x() + (off if side > 0 else off - w), mid.y() - h / 2, w, h)
        if r.left() < 5:
            r.moveLeft(5)
        if r.right() > 255:
            r.moveRight(255)
        p.drawText(r, QtCore.Qt.AlignCenter, text)
        f.setBold(False)
        p.setFont(f)

    def _bar(self, p: QtGui.QPainter, path: QtGui.QPainterPath, width: float = 4.0):
        p.setPen(QtGui.QPen(BAR, width, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin))
        p.setBrush(QtCore.Qt.NoBrush)
        p.drawPath(path)

    def _block(self, p: QtGui.QPainter, r: QtCore.QRectF):
        p.setPen(QtGui.QPen(EDGE, 1.0))
        p.setBrush(CONCRETE)
        p.drawRect(r)
        p.setBrush(QtCore.Qt.NoBrush)

    # ------------------------------------------------------------------ paint
    def paintEvent(self, _ev):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.fillRect(self.rect(), self.palette().base())
        p.scale(self._scale, self._scale)
        W, H = int(self.width() / self._scale), int(self.height() / self._scale)
        f = p.font()
        f.setPixelSize(13)
        p.setFont(f)
        p.setPen(self.palette().text().color())
        title = TITLES[self.kind]
        if self.review and self.kind in ("hook", "tie"):
            title = "Review hook (90°)" if self.kind == "hook" else "Review tie (135°)"
        title += f" - {self.size}" if self.size else ""
        title = p.fontMetrics().elidedText(title, QtCore.Qt.ElideMiddle, W - 12)
        p.drawText(QtCore.QRectF(6, 4, W - 12, 18), QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter, title)
        p.translate(0, 36)
        getattr(self, "_draw_" + self.kind)(p, W, H - 36)
        p.end()

    def _draw_ld(self, p, W, H):
        # a beam over a support: the top bar from the face back, the bottom bar into the span
        x0, x1 = 16, W - 16
        top, bot = 30, H - 68
        self._block(p, QtCore.QRectF(x0, top, x1 - x0, bot - top))
        face = x0 + (x1 - x0) * 0.25
        p.setPen(QtGui.QPen(EDGE, 1, QtCore.Qt.DashLine))
        p.drawLine(QtCore.QPointF(face, top - 14), QtCore.QPointF(face, bot + 14))
        p.drawText(QtCore.QRectF(6, bot + 26, W - 12, 18), QtCore.Qt.AlignLeft, "Critical section")
        yt, yb = top + 14, bot - 14
        end_t, end_b = x1 - 18, x1 - 40
        pt = QtGui.QPainterPath(QtCore.QPointF(face, yt))
        pt.lineTo(end_t, yt)
        pb = QtGui.QPainterPath(QtCore.QPointF(face, yb))
        pb.lineTo(end_b, yb)
        self._bar(p, pt)
        self._bar(p, pb)
        self._dim(p, QtCore.QPointF(face, top - 8), QtCore.QPointF(end_t, top - 8),
                  self._label("ld_top", "ld top"), "ld_top", -1)
        self._dim(p, QtCore.QPointF(face, yb + 10), QtCore.QPointF(end_b, yb + 10), self._label("ld", "ld"), "ld")
        p.setPen(self.palette().text().color())
        p.drawText(QtCore.QRectF(6, H - 20, W - 12, 18), QtCore.Qt.AlignLeft,
                   "* Manual length" if {"ld", "ld_top"} & self.manual else "Top bars (>300 mm): ×1.3")

    def _draw_lap(self, p, W, H):
        x0, x1 = 16, W - 16
        top, bot = 30, H - 40
        self._block(p, QtCore.QRectF(x0, top, x1 - x0, bot - top))
        a, b = x0 + (x1 - x0) * 0.25, x0 + (x1 - x0) * 0.78
        for y, (s, e) in ((top + 26, (x0 + 4, b)), (top + 34, (a, x1 - 4))):
            path = QtGui.QPainterPath(QtCore.QPointF(s, y))
            path.lineTo(e, y)
            self._bar(p, path)
        self._dim(p, QtCore.QPointF(a, top + 52), QtCore.QPointF(b, top + 52), self._label("lap", "Lap B"), "lap")
        self._dim(p, QtCore.QPointF(a, top - 8), QtCore.QPointF(b, top - 8),
                  self._label("lap_top", "Lap top"), "lap_top", -1)
        p.setPen(self.palette().text().color())
        p.drawText(QtCore.QRectF(6, H - 20, W - 12, 18), QtCore.Qt.AlignLeft,
                   "* Manual length" if {"lap", "lap_top"} & self.manual else
                   "Independent code values" if {"ld", "ld_top"} & self.manual else "Class B: 1.3 ld, min. 300 mm")

    def _draw_ldh(self, p, W, H):
        # a column (left) with the beam's top bar hooked down into it
        cx0, cx1 = 20, 20 + W * 0.42
        self._block(p, QtCore.QRectF(cx0, 4, cx1 - cx0, H - 30))
        self._block(p, QtCore.QRectF(cx1, 30, W - 12 - cx1, 70))
        y = 44
        xh = cx0 + 18
        r = 10.0
        path = QtGui.QPainterPath(QtCore.QPointF(W - 14, y))
        path.lineTo(xh + r, y)
        path.arcTo(QtCore.QRectF(xh, y, 2 * r, 2 * r), 90, 90)
        path.lineTo(xh, y + 90)
        self._bar(p, path)
        self._dim(p, QtCore.QPointF(xh - 2, y - 18), QtCore.QPointF(cx1, y - 18), self._label("ldh", "ldh"), "ldh", -1)
        self._dim(p, QtCore.QPointF(xh + 10, y + r + 6), QtCore.QPointF(xh + 10, y + 90),
                  self._label("ext90", "12db"), "ext90", 1)
        p.setPen(QtGui.QPen(EDGE, 1, QtCore.Qt.DashLine))
        p.drawLine(QtCore.QPointF(cx1, 20), QtCore.QPointF(cx1, H - 26))
        p.setPen(self.palette().text().color())
        p.drawText(QtCore.QRectF(6, H - 20, W - 12, 18), QtCore.Qt.AlignLeft, "from the face to the hook's outside")

    def _draw_hook(self, p, W, H):
        y = 40
        R = min(W, H) * 0.16  # (the bend's inside radius, drawn large)
        xb = W * 0.40
        path = QtGui.QPainterPath(QtCore.QPointF(16, y))
        path.lineTo(xb, y)
        path.arcTo(QtCore.QRectF(xb - R, y, 2 * R, 2 * R), 90, -90)
        path.lineTo(xb + R, H - 40)
        self._bar(p, path, 6.0)
        # the bend's inside diameter
        cx, cy = xb, y + R
        p.setPen(QtGui.QPen(EDGE, 1, QtCore.Qt.DashLine))
        p.drawEllipse(QtCore.QPointF(cx, cy), R - 3, R - 3)
        self._dim(p, QtCore.QPointF(cx - R + 3, cy), QtCore.QPointF(cx + R - 3, cy),
                  self._label("hook_bend", "D"), "hook_bend", 1)
        self._dim(p, QtCore.QPointF(xb + R + 14, cy), QtCore.QPointF(xb + R + 14, H - 40),
                  self._label("ext90", "ext"), "ext90", 1)
        p.setPen(self.palette().text().color())
        p.drawText(QtCore.QRectF(6, H - 20, W - 12, 18), QtCore.Qt.AlignLeft, "D: inside bend diameter")

    def _draw_tie(self, p, W, H):
        # a tie's corner (outside), the hook bent 135 degrees into the core around the corner bar
        x0, y0 = 70, 26
        side = min(W - 100, H - 60)
        self._block(p, QtCore.QRectF(x0 - 14, y0 - 14, side + 28, side + 28))
        R = 9.0
        path = QtGui.QPainterPath(QtCore.QPointF(x0 + side, y0))
        path.lineTo(x0 + R, y0)
        path.arcTo(QtCore.QRectF(x0, y0, 2 * R, 2 * R), 90, 90)
        path.lineTo(x0, y0 + side)
        self._bar(p, path, 3.0)
        # the hook: around the corner and 135 degrees into the core
        hook = QtGui.QPainterPath(QtCore.QPointF(x0 + side * 0.35, y0))
        hook.arcTo(QtCore.QRectF(x0 + side * 0.35 - 2 * R, y0, 2 * R, 2 * R), 90, 135)
        sx, sy = hook.currentPosition().x(), hook.currentPosition().y()
        L = side * 0.55
        ex, ey = sx + L * math.cos(math.radians(45)), sy + L * math.sin(math.radians(45))
        hook.lineTo(ex, ey)
        self._bar(p, hook, 3.0)
        p.setPen(QtGui.QPen(BAR.darker(130), 1))
        p.setBrush(BAR)
        p.drawEllipse(QtCore.QPointF(x0 + R, y0 + R), 5, 5)
        p.setBrush(QtCore.Qt.NoBrush)
        self._dim(p, QtCore.QPointF(sx + 14, sy - 14), QtCore.QPointF(ex + 14, ey - 14),
                  self._label("ext135", "ext"), "ext135", 1)
        self._dim(p, QtCore.QPointF(x0 - 8, y0), QtCore.QPointF(x0 - 8, y0 + 2 * R),
                  self._label("tie_bend", "D"), "tie_bend", -1)
        p.setPen(self.palette().text().color())
        p.drawText(QtCore.QRectF(6, H - 20, W - 12, 18), QtCore.Qt.AlignLeft, "135°: ext into the core")
