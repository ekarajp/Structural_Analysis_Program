"""Frame nonlinear hinges (20 Dec 2026, owner's ask): Define > Nonlinear Hinges > Frame Hinges (typed -
Manual - with the backbone drawn), Assign > Frame > Hinges, Auto hinges and cases of DPT 1303-57
for a model ready for pushover and nonlinear time history, Display > Static Pushover Curve and
Display > Hinge Results."""
from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Sequence

from PySide6 import QtCore, QtGui, QtWidgets

from ..model.nonlinear import FrameHingeAssignment, HingeProperty

DOFS = ("M3", "M2", "P")
POINT_NAMES = ("B", "C", "D", "E")
PERF_COLOURS = {"<IO": QtGui.QColor(40, 150, 60), "IO to LS": QtGui.QColor(40, 110, 220),
                "LS to CP": QtGui.QColor(230, 160, 20), ">CP": QtGui.QColor(210, 40, 40)}


def _du():
    from .forms import display_units
    return display_units()


# ------------------------------------------------------------------------- a plot
class XYPlot(QtWidgets.QWidget):
    """A small graph: axes, ticks, labelled lines and marks."""

    def __init__(self, parent=None, min_size=(360, 240)):
        super().__init__(parent)
        self.setMinimumSize(*min_size)
        self.series = []  # [(xs, ys, colour, label)]
        self.marks = []  # [(x, y, text, colour)]
        self.vlines = []  # [(x, text, colour)]
        self.xlabel = self.ylabel = self.message = ""
        self.highlight: Optional[int] = None  # (series 0) a point drawn larger

    def set_data(self, series, xlabel="", ylabel="", marks=(), vlines=(), message=""):
        self.series, self.xlabel, self.ylabel = list(series), xlabel, ylabel
        self.marks, self.vlines, self.message = list(marks), list(vlines), message
        self.update()

    @staticmethod
    def _ticks(lo, hi, n=5):
        span = hi - lo
        if span <= 0:
            return [lo]
        raw = span / n
        mag = 10 ** math.floor(math.log10(raw))
        step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=raw)
        start = math.ceil(lo / step) * step
        return [start + i * step for i in range(int((hi - start) / step + 1e-9) + 1)]

    def paintEvent(self, _ev):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        pal = self.palette()
        p.fillRect(self.rect(), pal.color(QtGui.QPalette.Base))
        fg = pal.color(QtGui.QPalette.Text)
        L, R, T, B = 70, 16, 14, 44
        w, h = self.width() - L - R, self.height() - T - B
        pts = [(x, y) for xs, ys, _c, _l in self.series for x, y in zip(xs, ys)]
        if self.message or not pts:
            p.setPen(fg)
            p.drawText(self.rect(), QtCore.Qt.AlignCenter | QtCore.Qt.TextWordWrap, self.message or "No data")
            return
        xs_all = [x for x, _ in pts] + [x for x, *_ in self.vlines] + [0.0]
        ys_all = [y for _, y in pts] + [0.0]
        x0, x1 = min(xs_all), max(xs_all)
        y0, y1 = min(ys_all), max(ys_all)
        if x1 - x0 <= 0:
            x1 = x0 + 1.0
        if y1 - y0 <= 0:
            y1 = y0 + 1.0
        px, py = 0.05 * (x1 - x0), 0.08 * (y1 - y0)
        x0, x1, y0, y1 = x0 - px, x1 + px, y0 - py, y1 + py
        X = lambda x: L + (x - x0) / (x1 - x0) * w  # noqa: E731
        Y = lambda y: T + h - (y - y0) / (y1 - y0) * h  # noqa: E731
        grid = QtGui.QPen(pal.color(QtGui.QPalette.Mid), 1, QtCore.Qt.DotLine)
        p.setPen(QtGui.QPen(fg, 1))
        p.drawRect(QtCore.QRectF(L, T, w, h))
        fm = p.fontMetrics()
        for t in self._ticks(x0, x1):
            p.setPen(grid)
            p.drawLine(QtCore.QPointF(X(t), T), QtCore.QPointF(X(t), T + h))
            p.setPen(fg)
            s = f"{t:.4g}"
            p.drawText(QtCore.QPointF(X(t) - fm.horizontalAdvance(s) / 2, T + h + fm.ascent() + 3), s)
        for t in self._ticks(y0, y1):
            p.setPen(grid)
            p.drawLine(QtCore.QPointF(L, Y(t)), QtCore.QPointF(L + w, Y(t)))
            p.setPen(fg)
            s = f"{t:.4g}"
            p.drawText(QtCore.QPointF(L - 5 - fm.horizontalAdvance(s), Y(t) + fm.ascent() / 2 - 1), s)
        p.setPen(QtGui.QPen(fg, 1))
        if x0 < 0 < x1:
            p.drawLine(QtCore.QPointF(X(0), T), QtCore.QPointF(X(0), T + h))
        if y0 < 0 < y1:
            p.drawLine(QtCore.QPointF(L, Y(0)), QtCore.QPointF(L + w, Y(0)))
        for x, text, col in self.vlines:
            p.setPen(QtGui.QPen(col, 1, QtCore.Qt.DashLine))
            p.drawLine(QtCore.QPointF(X(x), T), QtCore.QPointF(X(x), T + h))
            p.drawText(QtCore.QPointF(X(x) + 3, T + fm.ascent() + 2), text)
        for k, (xs, ys, col, _lab) in enumerate(self.series):
            p.setPen(QtGui.QPen(col, 2))
            path = QtGui.QPainterPath()
            for i, (x, y) in enumerate(zip(xs, ys)):
                (path.moveTo if i == 0 else path.lineTo)(QtCore.QPointF(X(x), Y(y)))
            p.drawPath(path)
            if k == 0 and self.highlight is not None and 0 <= self.highlight < len(xs):
                p.setBrush(col)
                p.drawEllipse(QtCore.QPointF(X(xs[self.highlight]), Y(ys[self.highlight])), 5, 5)
                p.setBrush(QtCore.Qt.NoBrush)
        for x, y, text, col in self.marks:
            p.setPen(QtGui.QPen(col, 1))
            p.setBrush(col)
            p.drawEllipse(QtCore.QPointF(X(x), Y(y)), 3.5, 3.5)
            p.setBrush(QtCore.Qt.NoBrush)
            p.drawText(QtCore.QPointF(X(x) + 5, Y(y) - 5), text)
        p.setPen(fg)
        p.drawText(QtCore.QRectF(L, self.height() - 18, w, 18), QtCore.Qt.AlignCenter, self.xlabel)
        p.save()
        p.translate(14, T + h / 2)
        p.rotate(-90)
        p.drawText(QtCore.QRectF(-h / 2, -10, h, 20), QtCore.Qt.AlignCenter, self.ylabel)
        p.restore()
        labs = [(c, lab) for _x, _y, c, lab in self.series if lab]
        xl = L + 8
        for col, lab in labs:
            p.setPen(QtGui.QPen(col, 2))
            p.drawLine(QtCore.QPointF(xl, T + 10), QtCore.QPointF(xl + 16, T + 10))
            p.setPen(fg)
            p.drawText(QtCore.QPointF(xl + 20, T + 14), lab)
            xl += 30 + fm.horizontalAdvance(lab)


def backbone_xy(prop: HingeProperty, negative: bool = False):
    """(plastic deformations, forces) of a property's backbone as typed (normalised when it has
    scale factors), A at 0 then B C D E."""
    pts = prop.points_neg if (negative and prop.points_neg) else prop.points
    xs = [0.0] + [d for d, _ in pts]
    ys = [0.0] + [f for _, f in pts]
    return xs, ys


# ---------------------------------------------------------------------- define
class HingePropertiesDialog(QtWidgets.QDialog):
    """Define > Nonlinear Hinges > Frame Hinges: the hinge properties, typed (Manual) or made by Auto."""

    def __init__(self, doc, parent=None, selected: Sequence[str] = ()):
        super().__init__(parent)
        self.doc, self.selected = doc, list(selected)
        self.setWindowTitle("Frame Hinges")
        self.resize(980, 640)
        self.props: Dict[str, HingeProperty] = copy.deepcopy(dict(doc.model.hinge_properties))
        self.current: Optional[str] = None
        self._loading = False
        lay = QtWidgets.QHBoxLayout(self)
        left = QtWidgets.QVBoxLayout()
        self.list = QtWidgets.QListWidget()
        self.list.currentTextChanged.connect(self._pick)
        left.addWidget(self.list, 1)
        row = QtWidgets.QHBoxLayout()
        for text, slot in (("Add", self.add), ("Copy", self.copy), ("Delete", self.delete)):
            b = QtWidgets.QPushButton(text)
            b.setAutoDefault(False)
            b.clicked.connect(slot)
            row.addWidget(b)
        left.addLayout(row)
        self.auto_btn = QtWidgets.QPushButton("Auto (DPT 1303-57)...")
        self.auto_btn.setAutoDefault(False)
        self.auto_btn.setToolTip("Hinges of the beams and columns from their bars, and the nonlinear cases")
        self.auto_btn.clicked.connect(self.auto)
        left.addWidget(self.auto_btn)
        lay.addLayout(left, 1)
        right = QtWidgets.QVBoxLayout()
        form = QtWidgets.QFormLayout()
        self.name = QtWidgets.QLineEdit()
        self.name.setReadOnly(True)
        self.dof = QtWidgets.QComboBox()
        self.dof.addItems(DOFS)
        self.force_sf = QtWidgets.QDoubleSpinBox()
        self.force_sf.setRange(0.0, 1e12)
        self.force_sf.setDecimals(3)
        self.def_sf = QtWidgets.QDoubleSpinBox()
        self.def_sf.setRange(0.0, 1e6)
        self.def_sf.setDecimals(6)
        self.force_sf.setToolTip("Forces of the table times this (0: the table's forces as they are)")
        self.def_sf.setToolTip("Deformations of the table times this (rad for M, length for P; 0: as they are)")
        self.unsym = QtWidgets.QCheckBox("Negative side its own")
        self.hyst = QtWidgets.QComboBox()
        self.hyst.addItems(["Takeda", "Kinematic", "Elastic"])
        self.residual = QtWidgets.QDoubleSpinBox()
        self.residual.setRange(0.0, 1.0)
        self.residual.setDecimals(2)
        self.residual.setToolTip("Force left after E, as a part of E's")
        form.addRow("Name", self.name)
        form.addRow("DOF", self.dof)
        form.addRow("Force SF", self.force_sf)
        form.addRow("Deformation SF", self.def_sf)
        form.addRow("Hysteresis", self.hyst)
        form.addRow("After E", self.residual)
        form.addRow(self.unsym)
        right.addLayout(form)
        tabs = QtWidgets.QHBoxLayout()
        self.tab_pos = self._table("Positive")
        self.tab_neg = self._table("Negative")
        tabs.addWidget(self.tab_pos[0])
        tabs.addWidget(self.tab_neg[0])
        right.addLayout(tabs)
        self.note = QtWidgets.QLabel("")
        self.note.setWordWrap(True)
        self.note.setStyleSheet("color: palette(dark);")
        right.addWidget(self.note)
        self.plot = XYPlot()
        right.addWidget(self.plot, 1)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        right.addWidget(bb)
        lay.addLayout(right, 3)
        for w in (self.force_sf, self.def_sf, self.residual):
            w.valueChanged.connect(self._changed)
        for w in (self.dof, self.hyst):
            w.currentIndexChanged.connect(self._changed)
        self.unsym.toggled.connect(self._changed)
        self._fill()

    def _table(self, title):
        g = QtWidgets.QGroupBox(title)
        v = QtWidgets.QVBoxLayout(g)
        t = QtWidgets.QTableWidget(4, 2)
        t.setMinimumHeight(150)
        t.setVerticalHeaderLabels(list(POINT_NAMES))
        t.setHorizontalHeaderLabels(["Plastic deformation", "Force"])
        t.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        t.itemChanged.connect(self._changed)
        v.addWidget(t)
        acc = QtWidgets.QHBoxLayout()
        boxes = []
        for lab in ("IO", "LS", "CP"):
            s = QtWidgets.QDoubleSpinBox()
            s.setRange(0.0, 1e6)
            s.setDecimals(5)
            s.valueChanged.connect(self._changed)
            acc.addWidget(QtWidgets.QLabel(lab))
            acc.addWidget(s)
            boxes.append(s)
        v.addLayout(acc)
        return g, t, boxes

    def _fill(self, keep: Optional[str] = None):
        self.list.blockSignals(True)
        self.list.clear()
        for n in sorted(self.props):
            it = QtWidgets.QListWidgetItem(n + ("  (auto)" if self.props[n].generated else ""))
            it.setData(QtCore.Qt.UserRole, n)
            self.list.addItem(it)
        self.list.blockSignals(False)
        names = sorted(self.props)
        target = keep if keep in self.props else (names[0] if names else None)
        if target is not None:
            self.list.setCurrentRow(names.index(target))
            self._load(target)
        else:
            self.current = None
            self.plot.set_data([], message="Add a hinge, or Auto (DPT 1303-57)")

    def _pick(self, _text):
        it = self.list.currentItem()
        if it is None:
            return
        self._store()
        self._load(it.data(QtCore.Qt.UserRole))

    def _load(self, name):
        self._loading = True
        self.current = name
        p = self.props[name]
        if p.is_pmm:  # (a fiber P-M2-M3 hinge: no backbone typed here)
            self.dof.addItem(p.dof) if self.dof.findText(p.dof) < 0 else None
        self.name.setText(name)
        self.dof.setCurrentText(p.dof)
        self.force_sf.setValue(p.force_sf or 0.0)
        self.def_sf.setValue(p.deformation_sf or 0.0)
        self.hyst.setCurrentText(p.hysteresis if self.hyst.findText(p.hysteresis) >= 0 else "Takeda")
        self.residual.setValue(p.residual or 0.0)
        self.unsym.setChecked(p.points_neg is not None)
        for (g, t, boxes), pts, acc in ((self.tab_pos, p.points, p.acceptance),
                                        (self.tab_neg, p.points_neg or p.points, p.acceptance_neg or p.acceptance)):
            t.blockSignals(True)
            for i in range(4):
                d, f = pts[i] if i < len(pts) else (0.0, 0.0)
                t.setItem(i, 0, QtWidgets.QTableWidgetItem(f"{d:.6g}"))
                t.setItem(i, 1, QtWidgets.QTableWidgetItem(f"{f:.6g}"))
            t.blockSignals(False)
            for b, v in zip(boxes, acc or (0.0, 0.0, 0.0)):
                b.setValue(v)
        self.note.setText(p.generated or "Typed (Manual)")
        self._loading = False
        self._refresh()

    def _read(self, tab):
        g, t, boxes = tab
        pts = []
        for i in range(4):
            try:
                d = float(t.item(i, 0).text().replace(",", ""))
                f = float(t.item(i, 1).text().replace(",", ""))
            except (AttributeError, ValueError):
                d = f = 0.0
            pts.append((d, f))
        acc = tuple(b.value() for b in boxes)
        return pts, (acc if any(acc) else None)

    def _store(self):
        if self.current is None or self.current not in self.props:
            return
        p = self.props[self.current]
        pts, acc = self._read(self.tab_pos)
        new = dict(dof=self.dof.currentText(), force_sf=self.force_sf.value(), deformation_sf=self.def_sf.value(),
                   hysteresis=self.hyst.currentText(), residual=self.residual.value(), points=pts, acceptance=acc)
        if self.unsym.isChecked():
            pn, an = self._read(self.tab_neg)
            new.update(points_neg=pn, acceptance_neg=an)
        else:
            new.update(points_neg=None, acceptance_neg=None)
        changed = any(getattr(p, k) != v for k, v in new.items())
        for k, v in new.items():
            setattr(p, k, v)
        if changed and p.generated and not p.generated.startswith("Edited"):
            p.generated = "Edited from: " + p.generated

    def _changed(self, *_):
        if self._loading:
            return
        self._store()
        self._refresh()

    def _refresh(self):
        self.tab_neg[0].setVisible(self.unsym.isChecked())
        if self.current is None:
            return
        p = self.props[self.current]
        series = [(*backbone_xy(p), QtGui.QColor(30, 90, 200), "+")]
        if p.points_neg:
            xs, ys = backbone_xy(p, True)
            series.append(([-x for x in xs], [-y for y in ys], QtGui.QColor(200, 90, 30), "-"))
        marks = []
        for acc, sg in ((p.acceptance, 1), (p.acceptance_neg if p.points_neg else None, -1)):
            if not acc:
                continue
            xs, ys = backbone_xy(p, sg < 0)
            for v, lab, col in zip(acc, ("IO", "LS", "CP"), (PERF_COLOURS["<IO"], PERF_COLOURS["IO to LS"],
                                                              PERF_COLOURS["LS to CP"])):
                y = _interp(xs, ys, v)
                marks.append((sg * v, sg * y, lab, col))
        if not p.points_neg and p.acceptance:  # (symmetric: the negative side mirrored)
            xs, ys = backbone_xy(p)
            series.append(([-x for x in xs], [-y for y in ys], QtGui.QColor(30, 90, 200, 110), ""))
        unit = "rad" if p.dof != "P" else "length"
        self.plot.set_data(series, f"Plastic deformation ({unit}{' / SF' if p.deformation_sf else ''})",
                           f"Force{' / SF' if p.force_sf else ''}", marks)

    # ---- buttons
    def _new_name(self, base="H"):
        i = 1
        while f"{base}{i}" in self.props:
            i += 1
        return f"{base}{i}"

    def add(self):
        self._store()
        n = self._new_name()
        # (a typical start: normalised by My, a = 0.02, b = 0.04, c = 0.2 - to be typed)
        self.props[n] = HingeProperty(n, "M3", [(0.0, 1.0), (0.02, 1.1), (0.02, 0.2), (0.04, 0.2)], force_sf=1.0,
                                      deformation_sf=1.0, acceptance=(0.005, 0.01, 0.02), hysteresis="Takeda")
        self._fill(n)

    def copy(self):
        if self.current is None:
            return
        self._store()
        n = self._new_name(self.current + "-")
        p = copy.deepcopy(self.props[self.current])
        p.name, p.generated = n, ""
        self.props[n] = p
        self._fill(n)

    def delete(self):
        if self.current is None:
            return
        used = [f for f, fr in self.doc.model.frames.items() if any(h.property == self.current for h in fr.hinges)]
        if used:
            QtWidgets.QMessageBox.information(self, "Hinges", f"{self.current} is assigned to "
                                              f"{', '.join(used[:5])}{' ...' if len(used) > 5 else ''}: "
                                              "remove it there first (Assign > Frame > Hinges).")
            return
        del self.props[self.current]
        self.current = None
        self._fill()

    def auto(self):
        self._store()
        d = AutoHingesDialog(self.doc, self, selected=self.selected)
        if d.exec():
            self.props = copy.deepcopy(dict(self.doc.model.hinge_properties))
            self._fill()

    def accept(self):
        self._store()
        props = self.props

        def change(m):
            m.hinge_properties = copy.deepcopy(props)
        self.doc.edit(change)
        super().accept()


def _interp(xs, ys, x):
    for i in range(len(xs) - 1):
        if xs[i] <= x <= xs[i + 1]:
            if xs[i + 1] == xs[i]:
                return ys[i + 1]
            t = (x - xs[i]) / (xs[i + 1] - xs[i])
            return ys[i] + t * (ys[i + 1] - ys[i])
    return ys[-1] if ys else 0.0


# ---------------------------------------------------------------------- assign
class AssignHingesDialog(QtWidgets.QDialog):
    """Assign > Frame > Hinges: the hinges of the frames picked (property, relative distance)."""

    def __init__(self, doc, frames: Sequence[str], parent=None):
        super().__init__(parent)
        self.doc, self.frames = doc, [f for f in frames if f in doc.model.frames]
        self.setWindowTitle("Frame Hinges")
        self.resize(560, 420)
        v = QtWidgets.QVBoxLayout(self)
        v.addWidget(QtWidgets.QLabel(f"{len(self.frames)} frame(s) picked"))
        self.table = QtWidgets.QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Hinge property", "Relative distance"])
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        v.addWidget(self.table, 1)
        row = QtWidgets.QHBoxLayout()
        for text, slot in (("Add", self._add_row), ("Remove", self._remove_row)):
            b = QtWidgets.QPushButton(text)
            b.setAutoDefault(False)
            b.clicked.connect(slot)
            row.addWidget(b)
        row.addStretch(1)
        self.auto_btn = QtWidgets.QPushButton("Auto (DPT 1303-57)...")
        self.auto_btn.setAutoDefault(False)
        self.auto_btn.clicked.connect(self.auto)
        row.addWidget(self.auto_btn)
        v.addLayout(row)
        self.mode = QtWidgets.QComboBox()
        self.mode.addItems(["Replace the frames' hinges", "Add to them"])
        v.addWidget(self.mode)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        first = doc.model.frames[self.frames[0]].hinges if self.frames else []
        same = all([(h.property, h.relative_distance) for h in doc.model.frames[f].hinges]
                   == [(h.property, h.relative_distance) for h in first] for f in self.frames)
        for h in (first if same else []):
            self._add_row(h.property, h.relative_distance)

    def _add_row(self, prop: str = "", rd: float = 0.0):
        if isinstance(prop, bool):
            prop = ""
        r = self.table.rowCount()
        self.table.insertRow(r)
        cb = QtWidgets.QComboBox()
        cb.addItems(sorted(self.doc.model.hinge_properties))
        if prop:
            cb.setCurrentText(prop)
        sp = QtWidgets.QDoubleSpinBox()
        sp.setRange(0.0, 1.0)
        sp.setDecimals(3)
        sp.setSingleStep(0.05)
        sp.setValue(rd)
        self.table.setCellWidget(r, 0, cb)
        self.table.setCellWidget(r, 1, sp)

    def _remove_row(self):
        r = self.table.currentRow()
        if r >= 0:
            self.table.removeRow(r)

    def rows(self):
        out = []
        for r in range(self.table.rowCount()):
            p = self.table.cellWidget(r, 0).currentText()
            if p:
                out.append(FrameHingeAssignment(p, self.table.cellWidget(r, 1).value()))
        return out

    def auto(self):
        d = AutoHingesDialog(self.doc, self, selected=self.frames)
        if d.exec():
            super().accept()

    def accept(self):
        rows, frames, replace = self.rows(), list(self.frames), self.mode.currentIndex() == 0

        def change(m):
            for f in frames:
                fr = m.frames[f]
                fr.hinges = (list(rows) if replace else list(fr.hinges) + list(rows))
        self.doc.edit(change)
        super().accept()


# ------------------------------------------------------------------------ auto
class AutoHingesDialog(QtWidgets.QDialog):
    """Auto (DPT 1303-57): the beams' and columns' hinges from their bars and, if asked, the
    nonlinear cases - gravity, pushes, time history - in one go."""

    def __init__(self, doc, parent=None, selected: Sequence[str] = ()):
        super().__init__(parent)
        from ..design import hinges_dpt1303 as HD
        self.doc, self.HD = doc, HD
        m = doc.model
        self.selected = [f for f in selected if f in m.frames and m.frames[f].type in ("Beam", "Column")]
        self.setWindowTitle("Auto Hinges (DPT 1303-57)")
        self.report = None
        v = QtWidgets.QVBoxLayout(self)
        g1 = QtWidgets.QGroupBox("Hinges")
        f1 = QtWidgets.QFormLayout(g1)
        self.which = QtWidgets.QComboBox()
        n_all = sum(1 for fr in m.frames.values() if fr.type in ("Beam", "Column"))
        if self.selected:
            self.which.addItem(f"Selected beams and columns ({len(self.selected)})", "sel")
        self.which.addItem(f"All beams and columns ({n_all})", "all")
        self.member = QtWidgets.QComboBox()
        self.member.addItem("Primary", True)
        self.member.addItem("Secondary", False)
        self.member.setToolTip("Which acceptance criteria LS and CP of Tables 7.3-1 / 7.3-2")
        self.fy_f = QtWidgets.QDoubleSpinBox()
        self.fc_f = QtWidgets.QDoubleSpinBox()
        for s in (self.fy_f, self.fc_f):
            s.setRange(0.5, 2.0)
            s.setDecimals(2)
            s.setSingleStep(0.05)
            s.setValue(1.0)
            s.setToolTip("Expected / specified strength (1.0: the specified)")
        self.replace = QtWidgets.QCheckBox("Replace their hinges")
        self.replace.setChecked(True)
        f1.addRow("Frames", self.which)
        f1.addRow("Members", self.member)
        f1.addRow("fy factor", self.fy_f)
        f1.addRow("f'c factor", self.fc_f)
        f1.addRow(self.replace)
        v.addWidget(g1)
        self.g2 = QtWidgets.QGroupBox("Nonlinear cases")
        self.g2.setCheckable(True)
        self.g2.setChecked(True)
        f2 = QtWidgets.QFormLayout(self.g2)
        self.dirs = {}
        drow = QtWidgets.QHBoxLayout()
        for dname in ("+X", "-X", "+Y", "-Y"):
            c = QtWidgets.QCheckBox(dname)
            c.setChecked(True)
            self.dirs[dname] = c
            drow.addWidget(c)
        drow.addStretch(1)
        self.drift = QtWidgets.QDoubleSpinBox()
        self.drift.setRange(0.5, 10.0)
        self.drift.setDecimals(1)
        self.drift.setValue(4.0)
        self.drift.setSuffix(" % of H")
        self.drift.setToolTip("The roof is pushed to this part of its height; it should reach 1.5 x the target "
                              "displacement (5.3.3.2.1)")
        self.steps = QtWidgets.QSpinBox()
        self.steps.setRange(10, 500)
        self.steps.setValue(60)
        self.fn = QtWidgets.QComboBox()
        self.fn.addItem("None", "")
        from ..model.loads import TimeHistoryFunction
        for n, fn in m.functions.items():
            if isinstance(fn, TimeHistoryFunction):
                self.fn.addItem(n, n)
        self.th_scale = QtWidgets.QDoubleSpinBox()
        self.th_scale.setRange(0.0, 100.0)
        self.th_scale.setDecimals(3)
        self.th_scale.setValue(1.0)
        self.th_scale.setToolTip("The function's values times this, in g")
        f2.addRow(QtWidgets.QLabel("Gravity QG = 1.1 (D + 0.25 L) first (5.2.8)"))
        f2.addRow("Push", drow)
        f2.addRow("To", self.drift)
        f2.addRow("Steps", self.steps)
        f2.addRow("Time history", self.fn)
        f2.addRow("Scale (g)", self.th_scale)
        v.addWidget(self.g2)
        self.info = QtWidgets.QLabel("Beams: Table 7.3-1, columns: Table 7.3-2 of DPT 1303-57, from the bars "
                                     "given in the model; the gravity forces from a linear analysis of QG.")
        self.info.setWordWrap(True)
        v.addWidget(self.info)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Cancel)
        self.go = bb.addButton("Create", QtWidgets.QDialogButtonBox.AcceptRole)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

    def frames(self):
        m = self.doc.model
        if self.which.currentData() == "sel":
            return list(self.selected)
        return [n for n, fr in m.frames.items() if fr.type in ("Beam", "Column")]

    def accept(self):
        HD = self.HD
        opt = HD.AutoOptions(primary=bool(self.member.currentData()), fy_factor=self.fy_f.value(),
                             fc_factor=self.fc_f.value(), replace=self.replace.isChecked())
        frames = self.frames()
        m = self.doc.model
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            loads = HD.gravity_case_loads(m)
            grav = None
            if loads:
                try:
                    grav = HD.gravity_forces(m, loads)
                except Exception as exc:  # noqa: BLE001 (said: the hinges made with no gravity forces)
                    grav = None
                    self._grav_error = str(exc)
            rep = HD.auto_hinges(m, frames, opt, grav)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        if not loads:
            rep.notes.append("no Dead or Live load pattern: gravity forces taken as 0")
        elif grav is None:
            rep.notes.append("the gravity analysis failed: forces taken as 0 (" + getattr(self, "_grav_error", "") + ")")
        cases = self.g2.isChecked()
        copt = HD.CaseOptions(directions=tuple(d for d, c in self.dirs.items() if c.isChecked()),
                              drift=self.drift.value() / 100.0, n_steps=self.steps.value(),
                              th_function=self.fn.currentData() or "", th_scale=self.th_scale.value())
        made = []

        def change(mm):
            HD.apply(mm, rep, opt)
            if cases:
                made.extend(HD.setup_cases(mm, copt))
        if rep.hinges:
            self.doc.edit(change)
        self.report = rep
        AutoReportDialog(rep, made, self).exec()
        if rep.hinges:
            super().accept()


class AutoReportDialog(QtWidgets.QDialog):
    """What Auto made: each hinge with its values, and the frames left out and why."""

    def __init__(self, rep, made: Sequence[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Auto Hinges - made")
        self.resize(1000, 520)
        v = QtWidgets.QVBoxLayout(self)
        head = f"{len(rep.hinges)} hinge(s)"
        if made:
            head += "; cases: " + ", ".join(made)
        if rep.skipped:
            head += f"; {len(rep.skipped)} frame(s) left out"
        v.addWidget(QtWidgets.QLabel(head))
        cols = ["Hinge", "My+ (kN m)", "My- (kN m)", "a", "b", "c", "IO", "LS", "CP", "Row", "Notes"]
        t = QtWidgets.QTableWidget(len(rep.hinges), len(cols))
        t.setHorizontalHeaderLabels(cols)
        for i, h in enumerate(rep.hinges):
            vals = [h.name, f"{h.my_pos / 1e3:.1f}", f"{h.my_neg / 1e3:.1f}"] + [f"{x:.4g}" for x in h.params] + [
                h.row, "; ".join(h.notes)]
            for k, s in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(s)
                it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
                t.setItem(i, k, it)
        t.resizeColumnsToContents()
        self.table = t
        v.addWidget(t, 1)
        if rep.skipped:
            sk = QtWidgets.QPlainTextEdit("\n".join(f"{f}: {why}" for f, why in rep.skipped))
            sk.setReadOnly(True)
            sk.setMaximumHeight(110)
            v.addWidget(QtWidgets.QLabel("Left out"))
            v.addWidget(sk)
        note = QtWidgets.QLabel("; ".join(rep.notes) + ". A preliminary model: check it before using its results.")
        note.setWordWrap(True)
        v.addWidget(note)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        bb.accepted.connect(self.accept)
        v.addWidget(bb)


# ---------------------------------------------------------------------- display
def _nl_cases(doc, kind: str) -> List[str]:
    """The cases with nonlinear results: ``kind`` "push" (static, displacement controlled - the
    pushes) or "any" (the pushes first)."""
    res = doc.results
    if res is None:
        return []
    push, other = [], []
    for n in res.case_names:
        r = res.cases.get(n) if hasattr(res, "cases") else None
        if r is None or not getattr(r, "history", None):
            continue
        c = doc.model.load_cases.get(n)
        is_push = r.history.get("kind") == "NonlinearStatic" and str(getattr(c, "control", "")).lower().startswith("disp")
        (push if is_push else other).append(n)
    return push if kind == "push" else push + other


class PushoverCurveDialog(QtWidgets.QDialog):
    """Display > Static Pushover Curve: base shear against the control displacement, and the
    hinges in each range at each step."""

    def __init__(self, doc, parent=None):
        super().__init__(parent)
        self.doc = doc
        self.setWindowTitle("Static Pushover Curve")
        self.resize(900, 620)
        v = QtWidgets.QVBoxLayout(self)
        row = QtWidgets.QHBoxLayout()
        self.case = QtWidgets.QComboBox()
        self.case.addItems(_nl_cases(doc, "push"))
        row.addWidget(QtWidgets.QLabel("Case"))
        row.addWidget(self.case, 1)
        v.addLayout(row)
        self.plot = XYPlot(min_size=(600, 300))
        v.addWidget(self.plot, 2)
        self.table = QtWidgets.QTableWidget()
        v.addWidget(self.table, 1)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        self.case.currentTextChanged.connect(self._show)
        self.table.currentCellChanged.connect(lambda r, *_: self._mark(r))
        self._show()

    def _show(self, *_):
        name = self.case.currentText()
        self.rows = []
        if not name:
            self.plot.set_data([], message="No pushover results: run the analysis with a nonlinear static case "
                                           "(Assign > Frame > Hinges > Auto makes them)")
            return
        du = _du()
        rows = self.doc.results.pushover_curve(name)
        self.rows = rows
        fL = du.factor("coordinates") if du else 1.0
        fF = du.factor("force") if du else 1.0
        xs = [abs((r.get("Displacement") or 0.0)) * fL for r in rows]
        ys = [abs(r.get("BaseForce") or 0.0) * fF for r in rows]
        lu = du.label("coordinates") if du else ""
        fu = du.label("force") if du else ""
        self.plot.set_data([(xs, ys, QtGui.QColor(30, 90, 200), "")], f"Control displacement ({lu})",
                           f"Base shear ({fu})")
        keys = ["A to B", "B to C", "C to D", "D to E", ">E", "<IO", "IO to LS", "LS to CP", ">CP"]
        cols = ["Step", f"Displacement ({lu})", f"Base shear ({fu})"] + keys
        t = self.table
        t.clear()
        t.setColumnCount(len(cols))
        t.setRowCount(len(rows))
        t.setHorizontalHeaderLabels(cols)
        for i, (r, x, y) in enumerate(zip(rows, xs, ys)):
            vals = [str(r.get("Step", i)), f"{x:.4g}", f"{y:.4g}"] + [str(r.get(k, 0)) for k in keys]
            for k, s in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(s)
                it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
                if keys and k >= 3 and cols[k] in PERF_COLOURS and s != "0":
                    it.setForeground(PERF_COLOURS[cols[k]])
                t.setItem(i, k, it)
        t.resizeColumnsToContents()

    def _mark(self, r):
        self.plot.highlight = r
        self.plot.update()


class HingeResultsDialog(QtWidgets.QDialog):
    """Display > Hinge Results: each hinge's deformation, force, state and range at a step."""

    def __init__(self, doc, parent=None):
        super().__init__(parent)
        self.doc = doc
        self.setWindowTitle("Hinge Results")
        self.resize(900, 560)
        v = QtWidgets.QVBoxLayout(self)
        row = QtWidgets.QHBoxLayout()
        self.case = QtWidgets.QComboBox()
        self.case.addItems(_nl_cases(doc, "any"))
        self.step = QtWidgets.QSpinBox()
        self.step.setMinimum(1)
        self.only = QtWidgets.QCheckBox("Yielded only")
        row.addWidget(QtWidgets.QLabel("Case"))
        row.addWidget(self.case, 1)
        row.addWidget(QtWidgets.QLabel("Step"))
        row.addWidget(self.step)
        row.addWidget(self.only)
        v.addLayout(row)
        self.summary = QtWidgets.QLabel("")
        v.addWidget(self.summary)
        self.table = QtWidgets.QTableWidget()
        v.addWidget(self.table, 1)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        self.case.currentTextChanged.connect(self._case)
        self.step.valueChanged.connect(self._show)
        self.only.toggled.connect(self._show)
        self._case()

    def _case(self, *_):
        name = self.case.currentText()
        if not name:
            self.summary.setText("No nonlinear results: run the analysis with a nonlinear case.")
            return
        h = self.doc.results.cases[name].history
        n = len(h.get("steps", [])) if h.get("kind") == "NonlinearStatic" else 1
        self.step.blockSignals(True)
        self.step.setMaximum(max(n, 1))
        self.step.setValue(max(n, 1))
        self.step.setEnabled(n > 1)
        self.step.blockSignals(False)
        self._show()

    def _show(self, *_):
        name = self.case.currentText()
        if not name:
            return
        rows = self.doc.results.hinge_results(name, self.step.value() - 1 if self.step.isEnabled() else -1)
        if self.only.isChecked():
            rows = [r for r in rows if r["State"] not in ("A to B", None, "")]
        du = _du()
        fM = du.factor("moment") if du else 1.0
        cols = ["Frame", "Hinge", "DOF", "End", "Rotation", "Plastic", "Force", "State", "Range"]
        t = self.table
        t.clear()
        t.setColumnCount(len(cols))
        t.setRowCount(len(rows))
        t.setHorizontalHeaderLabels(cols)
        counts = {}
        for i, r in enumerate(rows):
            counts[r["Performance"]] = counts.get(r["Performance"], 0) + 1
            vals = [r["Frame"], r["Hinge"], r["DOF"], r["End"], f"{r['Deformation']:.5f}",
                    f"{r['PlasticDeformation']:.5f}", f"{r['Force'] * fM:.4g}", r["State"] or "", r["Performance"] or ""]
            for k, s in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(str(s))
                it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
                col = PERF_COLOURS.get(r["Performance"] or "")
                if col is not None and k == len(vals) - 1:
                    it.setForeground(col)
                t.setItem(i, k, it)
        t.resizeColumnsToContents()
        self.summary.setText(", ".join(f"{k}: {v}" for k, v in sorted(counts.items(), key=lambda kv: str(kv[0]))
                                       if k) or "")
