"""A small 3D drawing (23 Dec 2026): faces and lines on three axes, turned with the mouse - the interaction surface and the
moment - rotation curves of a hinge.  Painted, no OpenGL: it works in any window, over remote desktop and in reports."""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

VIEWS = {"3D": (35.0, 20.0)}  # (plan angle, elevation), deg


class Plot3D(QtWidgets.QWidget):
    """``set_data(faces, lines, marks, axes)``: faces - polygons of (x, y, z), lines - (points, colour, width), marks -
    (point, text, colour); each axis is drawn to its own scale.  Drag turns it, the wheel zooms, a double click fits it."""

    turned = QtCore.Signal()

    def __init__(self, parent=None, min_size=(300, 260), views: Optional[dict] = None):
        super().__init__(parent)
        self.setMinimumSize(*min_size)
        self.views = dict(views or VIEWS)
        self.az, self.el = next(iter(self.views.values()))
        self.zoom = 1.0
        self.faces: List[np.ndarray] = []
        self.lines: List[tuple] = []
        self.marks: List[tuple] = []
        self.axes: Tuple[str, str, str] = ("X", "Y", "Z")
        self.message = ""
        self._scale, self._minus = np.ones(3), np.full(3, 1.3)
        self._drag = None
        self.setToolTip("Drag: turn. Wheel: zoom. Double click: fit")

    def set_data(self, faces=(), lines=(), marks=(), axes=("X", "Y", "Z"), message: str = ""):
        self.faces = [np.asarray(f, float).reshape(-1, 3) for f in faces]
        self.lines = [(np.asarray(p, float).reshape(-1, 3), c, w) for p, c, w in lines]
        self.marks = [(np.asarray(p, float), t, c) for p, t, c in marks]
        self.axes, self.message = tuple(axes), message
        allp = [*self.faces, *(p for p, _c, _w in self.lines), *(p[None, :] for p, _t, _c in self.marks)]
        top = np.max(np.abs(np.vstack(allp)), axis=0) if allp else np.ones(3)
        self._scale = np.where(top > 0, 1.0 / np.where(top > 0, top, 1.0), 1.0)
        low = np.min(np.vstack(allp), axis=0) if allp else -np.ones(3)
        self._minus = np.where(low < -1e-9 * top, 1.3, 0.15)  # (an axis with nothing on its negative side: a stub)
        self.update()

    def view(self, name: str):
        self.az, self.el = self.views[name]
        self.zoom = 1.0
        self.update()
        self.turned.emit()

    # ---- projection
    def _basis(self):
        """(right, up, towards the eye) of the view, in the drawing's axes."""
        a, e = math.radians(self.az), math.radians(self.el)
        eye = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        right = np.array([-math.sin(a), math.cos(a), 0.0])
        return right, np.cross(eye, right), eye

    def project(self, pts) -> np.ndarray:
        """(screen x, screen y, depth towards the eye) of points."""
        q = np.asarray(pts, float).reshape(-1, 3) * self._scale
        r, u, e = self._basis()
        k = 0.36 * min(self.width(), self.height()) * self.zoom
        return np.column_stack([self.width() / 2 + k * (q @ r), self.height() / 2 - k * (q @ u), q @ e])

    def paintEvent(self, _ev):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        pal = self.palette()
        p.fillRect(self.rect(), pal.color(QtGui.QPalette.Base))
        fg = pal.color(QtGui.QPalette.Text)
        if self.message or not (self.faces or self.lines):
            p.setPen(fg)
            p.drawText(self.rect(), QtCore.Qt.AlignCenter | QtCore.Qt.TextWordWrap, self.message or "No data")
            return
        poly = [self.project(f) for f in self.faces]
        order = sorted(range(len(poly)), key=lambda i: float(poly[i][:, 2].mean()))
        back = [i for i in order if poly[i][:, 2].mean() < 0]
        front = [i for i in order if poly[i][:, 2].mean() >= 0]
        self._faces(p, poly, back)
        self._axes(p, fg)
        self._faces(p, poly, front)
        self._axes(p, fg, names=True)
        for pts, col, w in self.lines:
            q = self.project(pts)
            p.setPen(QtGui.QPen(QtGui.QColor(col), w))
            p.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(x, y) for x, y, _d in q]))
        fm = p.fontMetrics()
        for pt, text, col in self.marks:
            x, y, _d = self.project(pt)[0]
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(QtGui.QColor(col))
            p.drawEllipse(QtCore.QPointF(x, y), 3.5, 3.5)
            p.setBrush(QtCore.Qt.NoBrush)
            if text:
                p.setPen(QtGui.QColor(col))
                p.drawText(QtCore.QPointF(min(x + 5, self.width() - fm.horizontalAdvance(text) - 2), y - 4), text)

    def _faces(self, p, poly, which):
        light = np.array([0.3, 0.5, 0.8])
        for i in which:
            f = self.faces[i] * self._scale
            n = np.zeros(3)
            for a, b in zip(f, np.roll(f, -1, axis=0)):
                n += np.cross(a, b)
            ln = float(np.linalg.norm(n))
            t = 0.55 + 0.45 * abs(float(n @ light)) / ln if ln > 0 else 0.8
            col = QtGui.QColor(int(110 * t + 60), int(150 * t + 60), int(220 * t + 30), 175)
            p.setPen(QtGui.QPen(QtGui.QColor(30, 60, 130, 150 if len(self.faces) < 120 else 45), 0.7))
            p.setBrush(col)
            p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(x, y) for x, y, _d in poly[i]]))
        p.setBrush(QtCore.Qt.NoBrush)

    def _axes(self, p, fg, names: bool = False):
        fm = p.fontMetrics()
        for k, name in enumerate(self.axes):
            v = np.zeros(3)
            v[k] = 1.3 / self._scale[k]
            a, b = self.project([-v * self._minus[k] / 1.3, v])
            if not names:
                p.setPen(QtGui.QPen(fg, 1, QtCore.Qt.DashLine))
                p.drawLine(QtCore.QPointF(a[0], a[1]), QtCore.QPointF(b[0], b[1]))
            elif math.hypot(b[0] - a[0], b[1] - a[1]) > 12:  # (not an axis seen end on)
                p.setPen(fg)
                w = fm.horizontalAdvance(name)
                p.drawText(QtCore.QPointF(min(max(b[0] + 4, 2), self.width() - w - 2),
                                          min(max(b[1] - 3, fm.ascent()), self.height() - 3)), name)

    # ---- mouse
    def mousePressEvent(self, ev):
        self._drag = ev.position()

    def mouseMoveEvent(self, ev):
        if self._drag is None:
            return
        d = ev.position() - self._drag
        self._drag = ev.position()
        self.az = (self.az - 0.5 * d.x()) % 360.0
        self.el = max(-90.0, min(90.0, self.el + 0.5 * d.y()))
        self.update()
        self.turned.emit()

    def mouseReleaseEvent(self, _ev):
        self._drag = None

    def mouseDoubleClickEvent(self, _ev):
        self.view(next(iter(self.views)))

    def wheelEvent(self, ev):
        self.zoom = max(0.2, min(8.0, self.zoom * (1.0015 ** ev.angleDelta().y())))
        self.update()
        ev.accept()


def view_buttons(plot: Plot3D, names: Sequence[str] = ()) -> QtWidgets.QHBoxLayout:
    """A row of buttons, one for each view of ``plot``."""
    row = QtWidgets.QHBoxLayout()
    for n in names or plot.views:
        b = QtWidgets.QPushButton(n)
        b.setAutoDefault(False)
        b.clicked.connect(lambda _=False, n=n: plot.view(n))
        row.addWidget(b)
    row.addStretch(1)
    return row


# axes of an interaction surface: (M2, M3, P) - P upwards, tension +
SURFACE_VIEWS = {"3D": (35.0, 20.0), "P-M3": (0.0, 0.0), "P-M2": (-90.0, 0.0), "M2-M3": (-90.0, 90.0)}
CURVE_VIEWS = {"3D": (-55.0, 25.0), "R2-R3": (-90.0, 90.0), "M-R3": (0.0, 0.0), "M-R2": (-90.0, 0.0)}
