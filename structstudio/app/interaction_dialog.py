"""Design > Concrete Frame Design > Interaction Diagram: the P-M capacity of a column with its
bars (ACI 318-19, strain compatibility) and, after an analysis, the forces of its load
combinations on it with their demand / capacity ratios."""
from __future__ import annotations

import math
from typing import List, Optional

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from ..design import interaction as IA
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


class InteractionDialog(QtWidgets.QDialog):
    def __init__(self, model, frames: List[str], results=None, parent=None, rebar=None):
        super().__init__(parent)
        self.model, self.results, self.rebar = model, results, rebar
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
        self.alpha.setRange(-180, 180)
        self.alpha.setDecimals(1)
        self.alpha.setSuffix(" °")
        self.alpha.setToolTip("Direction of the moment: 0 = about local 3 (M3), 90 = about local 2 (M2)")
        top.addRow("Moment direction", self.alpha)
        self.nominal = QtWidgets.QCheckBox("Nominal curve too (no phi)")
        self.nominal.setChecked(True)
        top.addRow("", self.nominal)
        self.shell_box = QtWidgets.QCheckBox("3D: shaded shell (off: lines)")
        self.shell_box.setChecked(True)
        top.addRow("", self.shell_box)
        left.addLayout(top)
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
        self.table = QtWidgets.QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(("Combination", "Station", f"Pu ({self.lP})", f"Mu2 ({self.lM})",
                                              f"Mu3 ({self.lM})", "D/C"))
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
            "direction chosen; each force's D/C is in its own direction. Slenderness is not included (the "
            "moments are those of the analysis).")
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
        try:
            sec = IA.column_section(self.model, name, self.rebar)
            self.surface = IA.interaction_surface(sec)
        except (IA.NotSupported, KeyError) as exc:
            self.info.setText(str(exc))
        if self.surface is not None:
            s = self.surface.sec
            self.info.setText(f"{s.name}: Ag {s.Ag * 1e4:.0f} cm², Ast {s.Ast * 1e4:.1f} cm² "
                              f"(rho {100 * s.Ast / s.Ag:.2f} %), f'c {s.fc / 1e6:.1f} MPa, fy {s.fy / 1e6:.0f} MPa, "
                              f"{'spiral' if s.spiral else 'ties'}; phi Pn,max "
                              f"{self.surface.phi_c * self.surface.Pn_max * self.fP:.1f} {self.lP}"
                              + ("; " + "; ".join(s.notes) if s.notes else ""))
            if self.results is not None:
                for cn, st, P, M2, M3 in IA.column_demands(self.model, self.results, name):
                    self.demands.append((cn, st, P, M2, M3, IA.ratio(self.surface, P, M2, M3)))
                self.demands.sort(key=lambda d: -d[5])
        self.head.setText(("No analysis results: the capacity only (run the analysis to see the forces)."
                           if self.results is None else
                           f"{len(self.demands)} force(s); the largest D/C "
                           f"{self.demands[0][5]:.3f}" if self.demands else "No forces for this column."))
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.demands))
        du = DisplayUnits.of(self.model)
        for r, (cn, st, P, M2, M3, dc) in enumerate(self.demands):
            vals = (cn, f"{st * du.factor('coordinates'):.3f}", f"{P * self.fP:.2f}", f"{M2 * self.fM:.2f}",
                    f"{M3 * self.fM:.2f}", f"{dc:.3f}")
            for k, t in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(t)
                if k == 5 and dc > 1.0:
                    it.setForeground(QtGui.QColor(200, 30, 30))
                self.table.setItem(r, k, it)
        self.table.resizeColumnsToContents()
        self.table.blockSignals(False)
        if self.demands:
            self.table.selectRow(0)
        self._draw()

    def _shell(self, on):
        self.view3d.shell = bool(on)
        self.view3d.update()

    def _pick_row(self):
        rows = {i.row() for i in self.table.selectedItems()}
        if rows:
            _, _, P, M2, M3, _ = self.demands[min(rows)]
            if math.hypot(M2, M3) > 0:
                self.alpha.blockSignals(True)
                self.alpha.setValue(math.degrees(math.atan2(M2, M3)))
                self.alpha.blockSignals(False)
        self._draw()

    def _draw(self, *_):
        s = self.surface
        self.plot.curves, self.plot.points = [], []
        if s is None:
            self.plot.title = "No diagram"
            self.plot.update()
            self.view3d.set_surface(None, [])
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
        self.plot.title = (f"{self.frame.currentText()} - moment direction {self.alpha.value():.1f}° "
                           f"(0: M3, 90: M2); blue: phi Pn - phi Mn" + ("; dashed: nominal" if self.nominal.isChecked() else ""))
        self.plot.update()
