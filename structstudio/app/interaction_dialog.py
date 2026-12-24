"""Design > Concrete Frame Design > Interaction Diagram: the P-M capacity of a column with its
bars (ACI 318-19, strain compatibility) and, after an analysis, the forces of its load
combinations on it with their demand / capacity ratios."""
from __future__ import annotations

import math
from typing import List, Optional

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

import copy

from ..design import interaction as IA
from ..design import slenderness as SL
from ..display_units import DisplayUnits


def _ticks(lo: float, hi: float, n: int = 6) -> List[float]:
    """Round values between ``lo`` and ``hi`` (about ``n`` of them)."""
    if hi <= lo:
        return []
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(k * mag for k in (1, 2, 2.5, 5, 10) if k * mag >= raw)
    first = math.ceil(lo / step) * step
    out, v = [], first
    while v <= hi + 1e-9 * step:
        out.append(round(v, 10))
        v += step
    return out


class InteractionPlot(QtWidgets.QWidget):
    """P up (compression), M along the chosen direction to the right, the opposite direction
    to the left; the design curve (phi), the nominal one dashed, the forces as points."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.curves = []  # [(P array, M array, pen)]
        self.points = []  # [(M, P, colour, selected)]
        self.fP, self.fM, self.lP, self.lM = 1e-3, 1e-3, "kN", "kN-m"
        self.title = ""
        self.setMinimumSize(420, 380)

    def paintEvent(self, _ev):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        pal = self.palette()
        p.fillRect(self.rect(), pal.color(QtGui.QPalette.Base))
        allP = [v for P, M, _ in self.curves for v in P] + [pt[1] for pt in self.points]
        allM = [abs(v) for P, M, _ in self.curves for v in M] + [abs(pt[0]) for pt in self.points]
        if not allP:
            p.setPen(pal.color(QtGui.QPalette.Text))
            p.drawText(self.rect(), QtCore.Qt.AlignCenter, self.title or "No section")
            return
        Pmin, Pmax = min(allP + [0.0]), max(allP + [0.0])
        Mmax = max(allM + [1e-9])
        ml, mr, mt, mb = 70, 20, 28, 40
        W, H = self.width() - ml - mr, self.height() - mt - mb
        X = lambda m: ml + W / 2 + m / (1.1 * Mmax) * W / 2  # noqa: E731
        span = (Pmax - Pmin) * 1.1 or 1.0
        Y = lambda P: mt + (Pmax + 0.05 * span - P) / span * H  # noqa: E731
        txt = pal.color(QtGui.QPalette.Text)
        grid = QtGui.QPen(QtGui.QColor(225, 225, 225), 1)
        axis = QtGui.QPen(QtGui.QColor(150, 150, 150), 1)
        for m in _ticks(-1.1 * Mmax * self.fM, 1.1 * Mmax * self.fM):
            x = X(m / self.fM)
            p.setPen(grid)
            p.drawLine(QtCore.QPointF(x, mt), QtCore.QPointF(x, mt + H))
            p.setPen(txt)
            p.drawText(QtCore.QRectF(x - 40, mt + H + 2, 80, 14), QtCore.Qt.AlignCenter, f"{m:g}")
        for P in _ticks((Pmin - 0.05 * span) * self.fP, (Pmax + 0.05 * span) * self.fP):
            y = Y(P / self.fP)
            p.setPen(grid)
            p.drawLine(QtCore.QPointF(ml, y), QtCore.QPointF(ml + W, y))
            p.setPen(txt)
            p.drawText(QtCore.QRectF(0, y - 8, ml - 6, 16), QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter, f"{P:g}")
        p.setPen(axis)
        p.drawLine(QtCore.QPointF(X(0), mt), QtCore.QPointF(X(0), mt + H))
        p.drawLine(QtCore.QPointF(ml, Y(0)), QtCore.QPointF(ml + W, Y(0)))
        p.setPen(txt)
        p.drawText(QtCore.QRectF(ml, mt + H + 18, W, 18), QtCore.Qt.AlignCenter, f"M ({self.lM})")
        p.save()
        p.translate(12, mt + H / 2)
        p.rotate(-90)
        p.drawText(QtCore.QRectF(-80, -8, 160, 16), QtCore.Qt.AlignCenter, f"P ({self.lP}), compression +")
        p.restore()
        p.drawText(QtCore.QRectF(ml, 4, W, 18), QtCore.Qt.AlignCenter, self.title)
        for P, M, pen in self.curves:
            p.setPen(pen)
            p.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(X(m), Y(v)) for v, m in zip(P, M)]))
        for m, P, col, sel in self.points:
            p.setPen(QtGui.QPen(col, 1))
            p.setBrush(col)
            r = 5 if sel else 3
            p.drawEllipse(QtCore.QPointF(X(m), Y(P)), r, r)
            if sel:
                p.setBrush(QtCore.Qt.NoBrush)
                p.drawEllipse(QtCore.QPointF(X(m), Y(P)), 9, 9)


class Surface3DView(QtWidgets.QWidget):
    """The P-M2-M3 design surface turned in 3D: meridians every 15 degrees and rings at round
    values of P, the forces as points (green: D/C <= 1, red: over).  Drag to turn, wheel to
    zoom, double-click to go back to the first view."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.lines = []  # [[(M3, M2, P), ...], ...] SI
        self.points = []  # [(M3, M2, P, colour, selected)]
        self.quads = []  # the shell: [((M3, M2, P) x 4)], a translucent surface round the forces
        self.shell = True
        self.yaw, self.pitch, self.zoom = math.radians(35), math.radians(20), 1.0
        self.fP, self.fM, self.lP, self.lM = 1e-3, 1e-3, "kN", "kN-m"
        self._drag = None
        self.setMinimumSize(420, 380)

    def reset(self):
        self.yaw, self.pitch, self.zoom = math.radians(35), math.radians(20), 1.0
        self.update()

    def set_surface(self, surf, demands, selected=()):
        self.lines, self.points, self.quads = [], [], []
        if surf is None:
            self.update()
            return
        mer = []
        for k in range(24):
            a = math.radians(15 * k)
            P, M = IA.meridian(surf, a, True)
            mer.append((a, P, M))
            self.lines.append([(m * math.cos(a), m * math.sin(a), p) for p, m in zip(P, M)])
        lo = max(min(P.min() for _, P, _ in mer), -1e30)
        hi = min(max(P.max() for _, P, _ in mer), 1e30)
        for pv in _ticks(lo * self.fP, hi * self.fP, 8):
            p = pv / self.fP
            ring = []
            for a, P, M in mer:
                m = float(np.interp(p, P, M)) if P.min() <= p <= P.max() else 0.0
                ring.append((m * math.cos(a), m * math.sin(a), p))
            self.lines.append(ring + ring[:1])
        # the shell: the meridians sampled at common levels of P, joined into quadrilaterals
        levels = np.linspace(lo, hi, 28)
        rings = []
        for a, P, M in mer:
            ms = np.interp(levels, P, M, left=0.0, right=0.0)
            rings.append([(m * math.cos(a), m * math.sin(a), pv) for m, pv in zip(ms, levels)])
        n = len(rings)
        for k in range(n):
            A, B = rings[k], rings[(k + 1) % n]
            for j in range(len(levels) - 1):
                self.quads.append((A[j], B[j], B[j + 1], A[j + 1]))
        for r, (cn, st, P, M2, M3, dc) in enumerate(demands):
            col = QtGui.QColor(200, 30, 30) if dc > 1.0 else QtGui.QColor(20, 150, 60)
            self.points.append((M3, M2, P, col, r in selected))
        self.update()

    def _project(self):
        allp = [q for ln in self.lines for q in ln] + [(x, y, z) for x, y, z, _, _ in self.points]
        if not allp:
            return None
        A = np.array(allp, float)
        mspan = max(float(np.abs(A[:, :2]).max()), 1e-9)
        pspan = max(float(np.ptp(A[:, 2])), 1e-9)
        pmid = 0.5 * (A[:, 2].max() + A[:, 2].min())
        cy, sy, cp, sp = math.cos(self.yaw), math.sin(self.yaw), math.cos(self.pitch), math.sin(self.pitch)
        s = 0.42 * min(self.width(), self.height()) * self.zoom

        def pr(x, y, z):
            # moments scaled to 1, P scaled to 1.2 (the surface reads as a solid, not a needle)
            X, Y, Z = x / mspan, y / mspan, 1.2 * (z - pmid) / pspan
            u = X * cy - Y * sy
            w = X * sy + Y * cy
            v = Z * cp - w * sp
            return QtCore.QPointF(self.width() / 2 + s * u, self.height() / 2 - s * v), w * cp + Z * sp
        return pr, mspan, pspan, pmid

    def paintEvent(self, _ev):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        pal = self.palette()
        p.fillRect(self.rect(), pal.color(QtGui.QPalette.Base))
        got = self._project()
        txt = pal.color(QtGui.QPalette.Text)
        if got is None:
            p.setPen(txt)
            p.drawText(self.rect(), QtCore.Qt.AlignCenter, "No diagram")
            return
        pr, mspan, pspan, pmid = got
        # axes through the origin
        ax = QtGui.QPen(QtGui.QColor(140, 140, 140), 1)
        for (a, b, label) in (((-mspan, 0, 0), (mspan, 0, 0), "M3"), ((0, -mspan, 0), (0, mspan, 0), "M2"),
                              ((0, 0, pmid - 0.6 * pspan), (0, 0, pmid + 0.6 * pspan), "P")):
            p.setPen(ax)
            pa, pb = pr(*a)[0], pr(*b)[0]
            p.drawLine(pa, pb)
            p.setPen(txt)
            p.drawText(pb + QtCore.QPointF(4, -4), label)
        blue = QtGui.QColor(30, 80, 200)
        items = []  # (depth, kind, data): drawn from the back to the front
        if self.shell:
            for qd in self.quads:
                pts = [pr(*v) for v in qd]
                poly = QtGui.QPolygonF([q for q, _ in pts])
                # facing: the sign of the projected area (front faces lighter)
                area = 0.0
                for i in range(4):
                    a, b = poly[i], poly[(i + 1) % 4]
                    area += a.x() * b.y() - b.x() * a.y()
                items.append((sum(w for _, w in pts) / 4, 0, (poly, area)))
        else:
            for k, ln in enumerate(self.lines):
                pen = QtGui.QPen(blue if k < 24 else QtGui.QColor(110, 140, 220), 1.2 if k < 24 else 1.0)
                p.setPen(pen)
                p.drawPolyline(QtGui.QPolygonF([pr(*q)[0] for q in ln]))
        for x, y, z, col, sel in self.points:
            q, w = pr(x, y, z)
            items.append((w, 1, (q, col, sel)))
        items.sort(key=lambda it: -it[0])  # (larger w: farther)
        edge = QtGui.QPen(QtGui.QColor(30, 80, 200, 70), 0.6)
        for _, kind, data in items:
            if kind == 0:
                poly, area = data
                front = area < 0
                p.setPen(edge)
                p.setBrush(QtGui.QColor(70, 120, 230, 60) if front else QtGui.QColor(40, 70, 170, 35))
                p.drawPolygon(poly)
            else:
                q, col, sel = data
                p.setPen(QtGui.QPen(col, 1))
                p.setBrush(col)
                r = 5 if sel else 3.5
                p.drawEllipse(q, r, r)
                if sel:
                    p.setBrush(QtCore.Qt.NoBrush)
                    p.drawEllipse(q, 9, 9)
        p.setPen(txt)
        p.drawText(QtCore.QRectF(6, 4, self.width() - 12, 18), QtCore.Qt.AlignLeft,
                   f"phi Pn - phi Mn2 - phi Mn3; M range +/- {mspan * self.fM:.0f} {self.lM}; "
                   f"drag to turn, wheel to zoom, double-click: first view; S: shell / lines")

    def mousePressEvent(self, ev):
        self._drag = ev.position()

    def mouseMoveEvent(self, ev):
        if self._drag is None:
            return
        d = ev.position() - self._drag
        self._drag = ev.position()
        self.yaw += d.x() * 0.01
        self.pitch = max(-1.5, min(1.5, self.pitch + d.y() * 0.01))
        self.update()

    def mouseReleaseEvent(self, _ev):
        self._drag = None

    def mouseDoubleClickEvent(self, _ev):
        self.reset()

    def keyPressEvent(self, ev):
        if ev.key() == QtCore.Qt.Key_S:
            self.shell = not self.shell
            self.update()
        else:
            super().keyPressEvent(ev)

    def wheelEvent(self, ev):
        self.zoom *= 1.1 if ev.angleDelta().y() > 0 else 1 / 1.1
        self.zoom = max(0.2, min(8.0, self.zoom))
        self.update()


class SectionSketch(QtWidgets.QWidget):
    """The column's section with its bars (local 2 to the right, local 3 up), the side the
    moment direction drawn puts in compression (shaded) and the neutral axis' direction."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.sec = None
        self.alpha = 0.0
        self.setMinimumSize(190, 190)
        self.setToolTip("Shaded: the compression side of the direction drawn; dashed: the neutral axis' "
                        "direction; the arrow: towards the compression")

    def set_section(self, sec, alpha: float):
        self.sec, self.alpha = sec, alpha
        self.update()

    def paintEvent(self, _ev):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        pal = self.palette()
        p.fillRect(self.rect(), pal.color(QtGui.QPalette.Base))
        txt = pal.color(QtGui.QPalette.Text)
        s = self.sec
        if s is None:
            p.setPen(txt)
            p.drawText(self.rect(), QtCore.Qt.AlignCenter, "No section")
            return
        pts = np.array(s.outline, float)
        span = float(np.abs(pts).max()) or 1.0
        m = 24.0
        k = (min(self.width(), self.height()) / 2 - m) / span
        cx, cy = self.width() / 2, self.height() / 2 + 4
        Q = lambda y2, y3: QtCore.QPointF(cx + k * y2, cy - k * y3)  # noqa: E731
        poly = QtGui.QPolygonF([Q(a, b) for a, b in pts])
        p.setPen(QtGui.QPen(QtGui.QColor(90, 90, 90), 1.2))
        p.setBrush(QtGui.QColor(215, 215, 210))
        p.drawPolygon(poly)
        # the compression side of the moment direction drawn: the half towards (cos a, sin a)
        n = (math.cos(self.alpha), math.sin(self.alpha))
        half = []
        m_ = len(pts)
        for i in range(m_):
            a, b = pts[i], pts[(i + 1) % m_]
            da, db = a[0] * n[0] + a[1] * n[1], b[0] * n[0] + b[1] * n[1]
            if da >= 0:
                half.append(a)
            if (da >= 0) != (db >= 0):
                t = da / (da - db)
                half.append(a + t * (b - a))
        if len(half) >= 3:
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(QtGui.QColor(230, 150, 60, 90))
            p.drawPolygon(QtGui.QPolygonF([Q(a, b) for a, b in half]))
        # the neutral axis' direction (through the middle, across the moment direction)
        p.setPen(QtGui.QPen(QtGui.QColor(200, 60, 30), 1, QtCore.Qt.DashLine))
        L = 1.3 * span
        p.drawLine(Q(-n[1] * L, n[0] * L), Q(n[1] * L, -n[0] * L))
        for P, _fy in getattr(s, "steel", None) or []:  # (2026-12-16: a composite section's steel)
            p.setPen(QtGui.QPen(QtGui.QColor(40, 70, 130), 1))
            p.setBrush(QtGui.QColor(110, 140, 190))
            p.drawPolygon(QtGui.QPolygonF([Q(a, b) for a, b in P]))
        Ab = max(b[2] for b in s.bars) if s.bars else 1.0
        for y2, y3, A in s.bars:
            r = max(2.5, k * math.sqrt(A / math.pi) * 1.0)
            p.setPen(QtGui.QPen(QtGui.QColor(20, 20, 20), 1))
            p.setBrush(QtGui.QColor(60, 60, 60) if A >= 0.99 * Ab else QtGui.QColor(120, 120, 120))
            p.drawEllipse(Q(y2, y3), r, r)
        # local axes and the compression arrow
        p.setPen(QtGui.QPen(txt, 1))
        o = QtCore.QPointF(14, self.height() - 14)
        p.drawLine(o, o + QtCore.QPointF(22, 0))
        p.drawLine(o, o + QtCore.QPointF(0, -22))
        p.drawText(o + QtCore.QPointF(25, 4), "2")
        p.drawText(o + QtCore.QPointF(-4, -25), "3")
        p.setPen(QtGui.QPen(QtGui.QColor(200, 100, 20), 2))
        tip = Q(n[0] * 1.15 * span, n[1] * 1.15 * span)
        p.drawLine(Q(0, 0), tip)
        p.setPen(txt)
        p.drawText(QtCore.QRectF(4, 2, self.width() - 8, 16), QtCore.Qt.AlignLeft,
                   f"{s.name}, {IA.bars_text(s)}")


def SL_prefs():
    from ..model.design import SlendernessPrefs
    return SlendernessPrefs()


def _sway_index(v) -> int:
    return 0 if v is None else (2 if v else 1)


def _num(v: float) -> str:
    return f"{v:.2f}" if math.isfinite(v) else "inf"


def _dc_text(dc: float) -> str:
    return f"{dc:.3f}" if math.isfinite(dc) else "unstable"


def _delta_text(a) -> str:
    """delta (sway: delta_s x delta) of an axis; "-": slenderness neglected (6.2.5.1)."""
    if a.neglected:
        return "-"
    if not math.isfinite(a.delta) or not math.isfinite(a.delta_s):
        return "inf"
    return f"{a.delta_s:.2f} x {a.delta:.2f}" if a.sway else f"{a.delta:.2f}"


class InteractionDialog(QtWidgets.QDialog):
    def __init__(self, model, frames: List[str], results=None, parent=None, rebar=None, doc=None):
        super().__init__(parent)
        self.model, self.results, self.rebar, self.doc = model, results, rebar, doc
        # the slenderness data worked on here; kept in the model's design data on closing
        self.sprefs = copy.deepcopy(getattr(model.design, "slenderness", None) or SL_prefs())
        self.slender = []
        self.setWindowTitle("Interaction Diagram")
        self.resize(1150, 680)
        du = DisplayUnits.of(model)
        self.fP, self.fM = du.si_factor("force"), du.si_factor("moment")
        self.lP, self.lM = du.label("force"), du.label("moment")
        self.surface: Optional[IA.Surface] = None
        self.demands = []
        lay = QtWidgets.QHBoxLayout(self)
        left = QtWidgets.QVBoxLayout()
        top = QtWidgets.QFormLayout()
        self.frame = QtWidgets.QComboBox()
        self.frame.addItems(frames)
        top.addRow("Column", self.frame)
        self.alpha = QtWidgets.QDoubleSpinBox()
        self.alpha.setRange(0, 360)
        self.alpha.setDecimals(2)
        self.alpha.setSingleStep(1.0)
        self.alpha.setWrapping(True)
        self.alpha.setSuffix(" °")
        self.alpha.setToolTip("Direction of the moment: 0 = +M3, 90 = +M2, 180 = -M3, 270 = -M2; any angle can "
                              "be typed (0.01°)")
        dirs = QtWidgets.QHBoxLayout()
        dirs.addWidget(self.alpha, 1)
        self.dir_btns = []
        for deg in (0, 90, 180, 270):  # (owner's ask: the four axes at a click)
            b = QtWidgets.QPushButton(f"{deg}°")
            b.setFixedWidth(46)
            b.setToolTip({0: "+M3", 90: "+M2", 180: "-M3", 270: "-M2"}[deg])
            b.clicked.connect(lambda _=False, d=deg: self.alpha.setValue(float(d)))
            dirs.addWidget(b)
            self.dir_btns.append(b)
        top.addRow("Moment direction", dirs)
        self.nominal = QtWidgets.QCheckBox("Nominal curve too (no phi)")
        self.nominal.setChecked(True)
        top.addRow("", self.nominal)
        self.shell_box = QtWidgets.QCheckBox("3D: shaded shell (off: lines)")
        self.shell_box.setChecked(True)
        top.addRow("", self.shell_box)
        top.addRow(self._slender_box())
        head = QtWidgets.QHBoxLayout()
        head.addLayout(top, 1)
        # the section with its bars, the compression side of the direction drawn (owner's ask)
        self.sketch = SectionSketch()
        head.addWidget(self.sketch)
        left.addLayout(head)
        self.plot = InteractionPlot()
        self.view3d = Surface3DView()
        for w in (self.plot, self.view3d):
            w.fP, w.fM, w.lP, w.lM = self.fP, self.fM, self.lP, self.lM
        self.views = QtWidgets.QTabWidget()
        self.views.addTab(self.plot, "P-M (one direction)")
        self.views.addTab(self.view3d, "3D (P-M2-M3)")
        left.addWidget(self.views, 1)
        self.info = QtWidgets.QLabel("")
        self.info.setWordWrap(True)
        left.addWidget(self.info)
        lay.addLayout(left, 3)
        right = QtWidgets.QVBoxLayout()
        self.head = QtWidgets.QLabel("")
        self.head.setWordWrap(True)
        right.addWidget(self.head)
        from .partial_note import PartialNote
        self.partial_note = PartialNote(self, "The D/C is not one to design by")
        right.addWidget(self.partial_note)
        self.table = QtWidgets.QTableWidget(0, 9)
        self.table.setHorizontalHeaderLabels(("Combination", "Station", f"Pu ({self.lP})", f"Mu2 ({self.lM})",
                                              f"Mu3 ({self.lM})", "D/C", "delta2", "delta3", "Note"))
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.itemSelectionChanged.connect(self._pick_row)
        right.addWidget(self.table, 1)
        note = QtWidgets.QLabel(
            "ACI 318-19: strain compatibility, 0.003, stress block 0.85 f'c over beta1 c, bars elastic - plastic; "
            "phi 0.65 ties / 0.75 spiral to 0.90 (Table 21.2.2); phi Pn,max = phi 0.80 Po (ties) / 0.85 Po "
            "(spiral). D/C along the ray from the origin to the force, in the plane of its moment's direction; "
            "bars not symmetric about both axes: the worst of the four signs. The curve drawn is the one of the "
            "direction chosen; each force's D/C is in its own direction. Slenderness (ACI 318-19 6.6.4, moment "
            "magnification): Station Mc, the magnified moments of each combination; off: the moments of the "
            "analysis at the stations. A composite section (steel inside): AISC 360 - plastic stress distribution "
            "(I1.2a), length effects Pn / Pno (I2), Method 2 simplified (Commentary I5); slenderness by Appendix 8 "
            "(B1, B2).")
        note.setWordWrap(True)
        right.addWidget(note)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        right.addWidget(bb)
        lay.addLayout(right, 2)
        self.frame.currentTextChanged.connect(self._load)
        self.alpha.valueChanged.connect(self._draw)
        self.nominal.toggled.connect(self._draw)
        self.shell_box.toggled.connect(self._shell)
        self._load()

    def _load(self, *_):
        name = self.frame.currentText()
        self.surface, self.demands = None, []
        self._slender_fields()
        self._surface()
        self._forces()

    def _surface(self):
        """The design surface of the column shown (a composite one's length effects come from the
        slenderness data)."""
        name = self.frame.currentText()
        self.surface = None
        try:
            self.surface = IA.design_surface(self.model, name, self.rebar, self.sprefs)
        except (IA.NotSupported, KeyError) as exc:
            self.info.setText(str(exc))
        if self.surface is None:
            return
        s = self.surface
        sec = s.sec
        if getattr(s, "composite", False):
            self.info.setText(f"{sec.name}: encased composite, {sec.code}: As {sec.As * 1e4:.1f} cm², Asr "
                              f"{sec.Ast * 1e4:.1f} cm², Ac {sec.Ac * 1e4:.0f} cm², f'c {sec.fc / 1e6:.1f} MPa; Pno "
                              f"{sec.Pno * self.fP:.1f} {self.lP}; phi_c Pn {s.phi_c * s.Pn_max * self.fP:.1f} "
                              f"{self.lP}; " + "; ".join(s.notes + sec.notes))
        else:
            self.info.setText(f"{sec.name}: Ag {sec.Ag * 1e4:.0f} cm², Ast {sec.Ast * 1e4:.1f} cm² "
                              f"(rho {100 * sec.Ast / sec.Ag:.2f} %), f'c {sec.fc / 1e6:.1f} MPa, fy "
                              f"{sec.fy / 1e6:.0f} MPa, {'spiral' if sec.spiral else 'ties'}; phi Pn,max "
                              f"{s.phi_c * s.Pn_max * self.fP:.1f} {self.lP}"
                              + ("; " + "; ".join(sec.notes) if sec.notes else ""))

    def _forces(self):
        """The forces on the column and their D/C: with slenderness the magnified moments of each
        combination (station "Mc"), else the analysis' at the stations."""
        name = self.frame.currentText()
        self.demands, self.slender = [], []
        extra = []  # (delta2, delta3, note) per row
        why = ""
        if self.surface is not None and self.results is not None:
            if self.sbox.isChecked():
                try:
                    self.slender = SL.magnified(self.model, self.results, name, rebar=self.rebar, prefs=self.sprefs)
                except SL.SlenderError as exc:
                    why = str(exc)
            if self.slender:
                for res in self.slender:
                    if not res.axes:
                        continue
                    a2, a3 = res.axes["2"], res.axes["3"]
                    # (unstable: drawn at the first-order moments, D/C "unstable")
                    M2 = math.copysign(a2.Mc if math.isfinite(a2.Mc) else a2.M_first, a2.M2 or 1.0)
                    M3 = math.copysign(a3.Mc if math.isfinite(a3.Mc) else a3.M_first, a3.M2 or 1.0)
                    dc = math.inf if res.unstable else IA.ratio(self.surface, res.Pu, M2, M3)
                    self.demands.append((res.combo, None, res.Pu, M2, M3, dc))
                    extra.append((_delta_text(a2), _delta_text(a3), "; ".join(res.notes)))
            else:
                for cn, st, P, M2, M3 in IA.column_demands(self.model, self.results, name):
                    self.demands.append((cn, st, P, M2, M3, IA.ratio(self.surface, P, M2, M3)))
                    extra.append(("", "", why))
            order = sorted(range(len(self.demands)), key=lambda i: -self.demands[i][5])
            self.demands = [self.demands[i] for i in order]
            extra = [extra[i] for i in order]
        self.head.setText(("No analysis results: the capacity only (run the analysis to see the forces)."
                           if self.results is None else
                           f"{len(self.demands)} force(s); the largest D/C "
                           f"{_dc_text(self.demands[0][5])}" if self.demands else "No forces for this column.")
                          + (f" Slenderness: {why}" if why else ""))
        self.partial_note.show_for(self.results, [d[0] for d in self.demands])
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.demands))
        du = DisplayUnits.of(self.model)
        for r, (cn, st, P, M2, M3, dc) in enumerate(self.demands):
            stt = "Mc" if st is None else f"{st * du.factor('coordinates'):.3f}"
            vals = (cn, stt, f"{P * self.fP:.2f}", _num(M2 * self.fM), _num(M3 * self.fM), _dc_text(dc)) + extra[r]
            for k, t in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(t)
                if (k == 5 and dc > 1.0) or (k == 8 and ("unstable" in t or "over 1.4" in t)):
                    it.setForeground(QtGui.QColor(200, 30, 30))
                self.table.setItem(r, k, it)
        self.table.resizeColumnsToContents()
        self.table.blockSignals(False)
        if self.demands:
            self.table.selectRow(0)
        self._draw()

    # ------------------------------------------------------------------- slenderness
    def _slender_box(self):
        """(2026-12-16) ACI 318-19 6.6.4 for the column shown: sway or not about each axis, k, lu,
        (EI)eff, loads along the column."""
        box = QtWidgets.QGroupBox("Slenderness (ACI 318-19 6.6.4)")
        box.setCheckable(True)
        box.setChecked(bool(self.sprefs.on))
        g = QtWidgets.QGridLayout(box)
        g.setVerticalSpacing(3)
        # (owner's ask: say plainly what M3 / M2 are and what "auto" decides)
        for k, t in enumerate(("Moment", "Frame sway (ACI 6.6.4.3)", "k (effective length)")):
            h = QtWidgets.QLabel(t)
            h.setStyleSheet("color: gray")
            g.addWidget(h, 0, k)
        self.sway3, self.sway2 = QtWidgets.QComboBox(), QtWidgets.QComboBox()
        for w, ax, along in ((self.sway3, "M3", "2"), (self.sway2, "M2", "3")):
            w.addItems(("Auto: by Q (Q <= 0.05: nonsway)", "Nonsway (braced)", "Sway (unbraced)"))
            w.setToolTip(f"Does the story sway along local {along} (bending {ax})? Auto: the stability index Q = "
                         "sum Pu x drift / (story shear x height) of each combination from the analysis - Q <= 0.05 "
                         "nonsway, else sway (ACI 318-19 6.6.4.3b); no lateral load that way: sway. Or set it.")
        self.k3, self.k2 = QtWidgets.QDoubleSpinBox(), QtWidgets.QDoubleSpinBox()
        for w, ax in ((self.k3, "M3"), (self.k2, "M2")):
            w.setRange(0.0, 20.0)
            w.setDecimals(3)
            w.setSingleStep(0.05)
            w.setSpecialValueText("auto")
            w.setToolTip("Effective length factor k (auto: 1.0 nonsway; sway from the alignment chart)")
        for row, (sw, kw, txt, tip) in enumerate((
                (self.sway3, self.k3, "M3",
                 "M3: bending about local axis 3 - the column bends in its 1-2 plane, across its depth t3; "
                 "the story sways along local 2"),
                (self.sway2, self.k2, "M2",
                 "M2: bending about local axis 2 - the column bends in its 1-3 plane, across its width t2; "
                 "the story sways along local 3")), start=1):
            lab = QtWidgets.QLabel(txt)
            lab.setToolTip(tip)
            g.addWidget(lab, row, 0)
            g.addWidget(sw, row, 1)
            g.addWidget(kw, row, 2)
        du = DisplayUnits.of(self.model)
        self.lf, ll = du.si_factor("coordinates"), du.label("coordinates")
        self.lu = QtWidgets.QDoubleSpinBox()
        self.lu.setRange(0.0, 1e6)
        self.lu.setDecimals(3)
        self.lu.setSpecialValueText("auto")
        self.lu.setSuffix(f" {ll}")
        self.lu.setToolTip("Unsupported length (auto: the length less the deepest beam at the top)")
        self.transverse = QtWidgets.QComboBox()
        self.transverse.addItems(("Span loads: auto", "Span loads: yes", "Span loads: no"))
        self.transverse.setToolTip("Loads along the column (Cm 1.0); auto: from its loads")
        g.addWidget(QtWidgets.QLabel("lu (clear height)"), 3, 0)
        g.addWidget(self.lu, 3, 1)
        g.addWidget(self.transverse, 3, 2)
        self.ei = QtWidgets.QComboBox()
        self.ei.addItems(("(EI)eff (a) 0.4 Ec Ig", "(EI)eff (b) 0.2 Ec Ig + Es Ise"))
        self.ei.setCurrentIndex(1 if self.sprefs.ei == "b" else 0)
        self.ei.setToolTip("ACI 318-19 6.6.4.4.4, divided by 1 + beta_dns (a composite column: AISC (EI)eff)")
        g.addWidget(self.ei, 4, 0, 1, 3)
        self.sinfo = QtWidgets.QLabel("")
        self.sinfo.setWordWrap(True)
        g.addWidget(self.sinfo, 5, 0, 1, 3)
        g.setColumnStretch(1, 1)
        self.sbox = box
        box.toggled.connect(self._slender_changed)
        for w in (self.sway3, self.sway2):
            w.currentIndexChanged.connect(self._slender_changed)
        for w in (self.k3, self.k2, self.lu):
            w.valueChanged.connect(self._slender_changed)
        for w in (self.ei, self.transverse):
            w.currentIndexChanged.connect(self._slender_changed)
        self._filling = False
        return box

    def _slender_fields(self):
        """The fields of the column shown."""
        from ..model.design import ColumnSlenderness
        name = self.frame.currentText()
        rec = self.sprefs.columns.get(name) or ColumnSlenderness()
        L = self.model.units.factor("length")
        self._filling = True
        try:
            self.sway3.setCurrentIndex(_sway_index(rec.sway3))
            self.sway2.setCurrentIndex(_sway_index(rec.sway2))
            self.k3.setValue(rec.k3 or 0.0)
            self.k2.setValue(rec.k2 or 0.0)
            self.lu.setValue((rec.lu or 0.0) * L * self.lf)
            self.transverse.setCurrentIndex(0 if rec.transverse is None else (1 if rec.transverse else 2))
        finally:
            self._filling = False
        self._slender_info()

    def _slender_info(self):
        name = self.frame.currentText()
        comp = False
        try:
            from ..design.composite import is_composite
            comp = name in self.model.frames and is_composite(self.model, name)
        except Exception:
            pass
        self.sbox.setTitle("Slenderness (AISC 360 Appendix 8)" if comp else "Slenderness (ACI 318-19 6.6.4)")
        self.ei.setEnabled(not comp)
        txt = ""
        try:
            if name in self.model.frames and SL.is_vertical(self.model, name):
                inp = SL.column_input(self.model, name, self.sprefs)
                lu = inp.lu or SL.auto_lu(self.model, name)
                parts = []
                for ax, sw, k in (("3", inp.sway3, inp.k3), ("2", inp.sway2, inp.k2)):
                    r = SL.radius(self.model, name, ax)
                    if sw is None and not k:
                        parts.append(f"M{ax}: sway or not by Q (k 1.00 if nonsway, "
                                     f"{SL.k_of(self.model, name, ax, True, None):.2f} if sway)")
                        continue
                    kk = SL.k_of(self.model, name, ax, bool(sw), k)
                    parts.append(f"M{ax}: k {kk:.2f}, k lu / r {kk * lu / r:.1f}" if r > 0 else f"M{ax}: -")
                txt = f"lu {lu * self.lf:.3f}. " + "; ".join(parts)
            elif name in self.model.frames:
                txt = "Not vertical: slenderness not done"
        except Exception as exc:  # (an incomplete model: the window still opens)
            txt = str(exc)
        self.sinfo.setText(txt)

    def _slender_changed(self, *_):
        if getattr(self, "_filling", True):
            return
        from ..model.design import ColumnSlenderness
        name = self.frame.currentText()
        L = self.model.units.factor("length")
        self.sprefs.on = self.sbox.isChecked()
        self.sprefs.ei = "b" if self.ei.currentIndex() == 1 else "a"
        rec = ColumnSlenderness(lu=(self.lu.value() / self.lf / L) or None, k2=self.k2.value() or None,
                                k3=self.k3.value() or None, sway2=(None, False, True)[self.sway2.currentIndex()],
                                sway3=(None, False, True)[self.sway3.currentIndex()],
                                transverse=(None, True, False)[self.transverse.currentIndex()])
        if rec == ColumnSlenderness():
            self.sprefs.columns.pop(name, None)
        else:
            self.sprefs.columns[name] = rec
        self._slender_info()
        if getattr(self.surface, "composite", False):  # (its length effects follow lu and k)
            self._surface()
        if self.surface is not None:
            self._forces()

    def done(self, r):
        """Closing: the slenderness data go into the model's design data (undoable; the
        analysis results are kept - they do not depend on it)."""
        cur = getattr(self.model.design, "slenderness", None)
        if self.doc is not None and cur is not None and self.sprefs != cur:
            new = copy.deepcopy(self.sprefs)
            try:
                self.doc.edit_design(lambda m: setattr(m.design, "slenderness", new))
            except Exception as exc:  # (never block closing the window)
                QtWidgets.QMessageBox.warning(self, "Interaction Diagram", f"Slenderness data not kept: {exc}")
        super().done(r)

    def _shell(self, on):
        self.view3d.shell = bool(on)
        self.view3d.update()

    def _pick_row(self):
        rows = {i.row() for i in self.table.selectedItems()}
        if rows:
            _, _, P, M2, M3, _ = self.demands[min(rows)]
            if math.hypot(M2, M3) > 0:
                self.alpha.blockSignals(True)
                self.alpha.setValue(math.degrees(math.atan2(M2, M3)) % 360.0)
                self.alpha.blockSignals(False)
        self._draw()

    def _draw(self, *_):
        s = self.surface
        self.plot.curves, self.plot.points = [], []
        if s is None:
            self.plot.title = "No diagram"
            self.plot.update()
            self.view3d.set_surface(None, [])
            self.sketch.set_section(None, 0.0)
            return
        a = math.radians(self.alpha.value())
        blue = QtGui.QPen(QtGui.QColor(30, 80, 200), 2)
        grey = QtGui.QPen(QtGui.QColor(120, 120, 120), 1, QtCore.Qt.DashLine)
        for fac, pen in ((True, blue), (False, grey)):
            if not fac and not self.nominal.isChecked():
                continue
            P1, M1 = IA.meridian(s, a, fac)
            P2, M2 = IA.meridian(s, a + math.pi, fac)
            P = list(P2[::-1]) + list(P1)
            M = [-m for m in M2[::-1]] + list(M1)
            self.plot.curves.append((P, M, pen))
        sel = {i.row() for i in self.table.selectedItems()}
        for r, (cn, st, P, M2, M3, dc) in enumerate(self.demands):
            mag = math.hypot(M2, M3)
            # the force's moment along the direction drawn (its own side)
            m = M2 * math.sin(a) + M3 * math.cos(a)
            m = math.copysign(mag, m) if mag else 0.0
            col = QtGui.QColor(200, 30, 30) if dc > 1.0 else QtGui.QColor(20, 150, 60)
            self.plot.points.append((m, P, col, r in sel))
        self.view3d.set_surface(s, self.demands, sel)
        self.sketch.set_section(s.sec, a)
        self.plot.title = (f"{self.frame.currentText()}, direction {self.alpha.value():.0f}° (0: M3, 90: M2); "
                           "blue: phi" + (", dashed: nominal" if self.nominal.isChecked() else "")
                           + "; green: inside, red: outside")
        self.plot.update()
