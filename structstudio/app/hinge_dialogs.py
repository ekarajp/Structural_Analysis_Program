"""Frame nonlinear hinges (20 Dec 2026, owner's ask): Define > Nonlinear Hinges > Frame Hinges (typed -
Manual - with the backbone drawn), Assign > Frame > Hinges, Auto hinges and cases of DPT 1303-57
for a model ready for pushover and nonlinear time history, Display > Static Pushover Curve and
Display > Hinge Results."""
from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Sequence

from PySide6 import QtCore, QtGui, QtWidgets

from ..design import hinges_dpt1303 as HD
from ..model.nonlinear import FrameHingeAssignment, HingeProperty

DOFS = ("M3", "M2", "P", "V2", "V3", "T")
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
    """Define > Nonlinear Hinges > Frame Hinges: the hinge properties, typed (Manual), from a
    standard's table, or made by Auto (Assign > Frame > Auto Hinges - not from here: Define holds
    properties, Assign puts them on members).  As ETABS's Frame Hinge Property Data (seen in ETABS
    21, 20 Dec 2026): deformation controlled (ductile) or force controlled (brittle); P, V2, V3, T,
    M2, M3; extra points between B-C and C-D; drops or extrapolated after E; scale factors of the
    negative side; the yield force from the member (table hinges)."""

    def __init__(self, doc, parent=None, selected: Sequence[str] = ()):
        super().__init__(parent)
        self.doc, self.selected = doc, list(selected)
        self.setWindowTitle("Frame Hinges")
        self.resize(1040, 760)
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
        self.gen_btn = QtWidgets.QPushButton("Generated...")
        self.gen_btn.setAutoDefault(False)
        self.gen_btn.setToolTip("The hinges whose yield force comes from their member: each one's My")
        self.gen_btn.clicked.connect(self.show_generated)
        left.addWidget(self.gen_btn)
        lay.addLayout(left, 1)
        right = QtWidgets.QVBoxLayout()
        top = QtWidgets.QGridLayout()
        self.name = QtWidgets.QLineEdit()
        self.name.setReadOnly(True)
        self.source = QtWidgets.QComboBox()
        self.source.addItem("User-defined", "user")
        for s in HD.TABLE_STANDARDS:
            self.source.addItem(f"{s} table", s)
        self.source.setToolTip("Take a, b, c and IO / LS / CP from a standard's table, or type them")
        self.b_ductile = QtWidgets.QRadioButton("Deformation controlled (ductile)")
        self.b_brittle = QtWidgets.QRadioButton("Force controlled (brittle)")
        self.b_ductile.setChecked(True)
        self.dof = QtWidgets.QComboBox()
        self.dof.addItems(DOFS)
        self.hyst = QtWidgets.QComboBox()
        self.hyst.addItems(["Takeda", "Kinematic", "Elastic"])
        self.hyst.setToolTip("Kinematic is symmetric (from the positive side)")
        top.addWidget(QtWidgets.QLabel("Name"), 0, 0)
        top.addWidget(self.name, 0, 1)
        top.addWidget(QtWidgets.QLabel("Source"), 0, 2)
        top.addWidget(self.source, 0, 3)
        top.addWidget(self.b_ductile, 1, 1)
        top.addWidget(self.b_brittle, 1, 3)
        top.addWidget(QtWidgets.QLabel("DOF"), 2, 0)
        top.addWidget(self.dof, 2, 1)
        top.addWidget(QtWidgets.QLabel("Hysteresis"), 2, 2)
        top.addWidget(self.hyst, 2, 3)
        right.addLayout(top)
        right.addWidget(self._table_group())
        # scale factors (+ / -)
        sg = self.sfgroup = QtWidgets.QGroupBox("Scale factors")
        sl = QtWidgets.QGridLayout(sg)

        def spin(lo, hi, dec, tip=""):
            s = QtWidgets.QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setDecimals(dec)
            s.setToolTip(tip)
            return s
        self.force_sf = spin(0.0, 1e12, 3, "Forces of the curve times this (0: the curve's forces as they are)")
        self.def_sf = spin(0.0, 1e6, 6, "Deformations of the curve times this (rad for M and T, length for P and V)")
        self.force_sf_neg = spin(0.0, 1e12, 3, "0: as the positive side")
        self.def_sf_neg = spin(0.0, 1e6, 6, "0: as the positive side")
        self.force_label = QtWidgets.QLabel("Force SF")
        sl.addWidget(QtWidgets.QLabel("Positive"), 0, 1)
        sl.addWidget(QtWidgets.QLabel("Negative"), 0, 2)
        sl.addWidget(self.force_label, 1, 0)
        sl.addWidget(self.force_sf, 1, 1)
        sl.addWidget(self.force_sf_neg, 1, 2)
        sl.addWidget(QtWidgets.QLabel("Deformation SF"), 2, 0)
        sl.addWidget(self.def_sf, 2, 1)
        sl.addWidget(self.def_sf_neg, 2, 2)
        right.addWidget(sg)
        # the ductile curve
        dg = self.dgroup = QtWidgets.QGroupBox("Curve")
        dl = QtWidgets.QVBoxLayout(dg)
        opts = QtWidgets.QHBoxLayout()
        self.unsym = QtWidgets.QCheckBox("Negative side its own")
        self.extra_bc = QtWidgets.QCheckBox("Point between B and C")
        self.extra_cd = QtWidgets.QCheckBox("Point between C and D")
        for w in (self.unsym, self.extra_bc, self.extra_cd):
            opts.addWidget(w)
        opts.addStretch(1)
        dl.addLayout(opts)
        tabs = QtWidgets.QHBoxLayout()
        self.tab_pos = self._table("Positive")
        self.tab_neg = self._table("Negative")
        tabs.addWidget(self.tab_pos[0])
        tabs.addWidget(self.tab_neg[0])
        dl.addLayout(tabs)
        after = QtWidgets.QHBoxLayout()
        after.addWidget(QtWidgets.QLabel("Beyond E"))
        self.after_drop = QtWidgets.QRadioButton("Drops to")
        self.after_extra = QtWidgets.QRadioButton("Extrapolated")
        self.after_drop.setChecked(True)
        self.residual = spin(0.0, 1.0, 2, "Force left after E, as a part of E's")
        self.residual.setSuffix(" of E")
        for w in (self.after_drop, self.residual, self.after_extra):
            after.addWidget(w)
        after.addStretch(1)
        dl.addLayout(after)
        right.addWidget(dg)
        right.addWidget(self._brittle_group())
        self.note = QtWidgets.QLabel("")
        self.note.setWordWrap(True)
        self.note.setStyleSheet("color: palette(dark);")
        right.addWidget(self.note)
        self.plot = XYPlot(min_size=(360, 200))
        right.addWidget(self.plot, 1)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        right.addWidget(bb)
        lay.addLayout(right, 3)
        for w in (self.force_sf, self.def_sf, self.force_sf_neg, self.def_sf_neg, self.residual):
            w.valueChanged.connect(self._changed)
        for w in (self.dof, self.hyst):
            w.currentIndexChanged.connect(self._changed)
        for w in (self.unsym, self.after_drop, self.after_extra):
            w.toggled.connect(self._changed)
        for w in (self.extra_bc, self.extra_cd):
            w.toggled.connect(self._extra_changed)
        self.b_brittle.toggled.connect(self._behavior_changed)
        self.source.currentIndexChanged.connect(self._source_changed)
        self._fill()

    # ---- the force-controlled (brittle) inputs
    def _brittle_group(self):
        g = self.bgroup = QtWidgets.QGroupBox("Force controlled")
        f = QtWidgets.QGridLayout(g)

        def spin(lo, hi, dec, val=0.0):
            s = QtWidgets.QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setDecimals(dec)
            s.setValue(val)
            s.valueChanged.connect(self._changed)
            return s
        self.bf_by_ratio = QtWidgets.QRadioButton("Maximum = yield force (Force SF) times")
        self.bf_by_force = QtWidgets.QRadioButton("Maximum force")
        self.bf_by_ratio.setChecked(True)
        self.bf_ratio, self.bf_ratio_n = spin(0.0, 100.0, 3, 1.0), spin(0.0, 100.0, 3, 0.0)
        self.bf_force, self.bf_force_n = spin(0.0, 1e12, 3), spin(0.0, 1e12, 3)
        self.bf_ratio_n.setToolTip("0: as the positive side")
        self.bf_force_n.setToolTip("0: as the positive side")
        f.addWidget(QtWidgets.QLabel("Positive"), 0, 1)
        f.addWidget(QtWidgets.QLabel("Negative"), 0, 2)
        f.addWidget(self.bf_by_ratio, 1, 0)
        f.addWidget(self.bf_ratio, 1, 1)
        f.addWidget(self.bf_ratio_n, 1, 2)
        f.addWidget(self.bf_by_force, 2, 0)
        f.addWidget(self.bf_force, 2, 1)
        f.addWidget(self.bf_force_n, 2, 2)
        self.bf_lose = QtWidgets.QCheckBox("Loses all its force at the maximum (else stays elastic)")
        f.addWidget(self.bf_lose, 3, 0, 1, 3)
        f.addWidget(QtWidgets.QLabel("IO / LS / CP (force / maximum)"), 4, 0)
        acc = QtWidgets.QHBoxLayout()
        self.bf_acc = []
        for lab, v in (("IO", 0.5), ("LS", 0.8), ("CP", 1.0)):
            s = spin(0.0, 10.0, 3, v)
            acc.addWidget(QtWidgets.QLabel(lab))
            acc.addWidget(s)
            self.bf_acc.append(s)
        f.addLayout(acc, 4, 1, 1, 2)
        for w in (self.bf_by_ratio, self.bf_by_force, self.bf_lose):
            w.toggled.connect(self._changed)
        return g

    # ---- a standard's table (owner, 20 Dec 2026: ready values, not all typed)
    def _table_group(self):
        g = self.tgroup = QtWidgets.QGroupBox("Table")
        f = QtWidgets.QGridLayout(g)

        def combo(items):
            c = QtWidgets.QComboBox()
            for text, data in items:
                c.addItem(text, data)
            c.currentIndexChanged.connect(self._table_changed)
            return c

        def spin(lo, hi, dec, step, tip=""):
            s = QtWidgets.QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setDecimals(dec)
            s.setSingleStep(step)
            s.setToolTip(tip)
            s.valueChanged.connect(self._table_changed)
            return s

        def check(text):
            c = QtWidgets.QCheckBox(text)
            c.toggled.connect(self._table_changed)
            return c
        self.t_member = combo((("Concrete beam", "beam"), ("Concrete column", "column")))
        self.t_mode = combo((("Flexure", "flexure"), ("Shear", "shear")))
        self.t_primary = combo((("Primary", True), ("Secondary", False)))
        self.t_rho = spin(-1.0, 2.0, 3, 0.05, "(rho - rho') / rho_bal")
        self.t_conf = combo((("Conforming (C)", True), ("Non-conforming (NC)", False)))
        self.t_conf.setToolTip("C: stirrups at <= d/3 in the hinge region and Vs >= 0.75 V")
        self.t_v = spin(0.0, 3.0, 3, 0.05, "V / (bw d sqrt f'c), f'c in MPa")
        self.t_close = check("Stirrups at <= d/2")
        self.t_p = spin(0.0, 1.5, 3, 0.05, "P / (Ag f'c)")
        self.t_rho_t = spin(0.0, 0.1, 4, 0.0005, "rho = Av / (bw s)")
        self.t_hoops = check("Hoops 135 deg at <= d/3, Vs >= 0.75 V")
        self.t_hoops.setToolTip("Asked when P / (Ag f'c) > 0.7: else no plastic rotation")
        self.yield_member = check("Yield force from the member (its bars)")
        self.yield_member.setToolTip("My of each member end it is assigned to, worked out for the analysis "
                                     "(Generated... lists them)")
        self.t_rows = []
        for r, (lab, w) in enumerate((("Member", self.t_member), ("Controlled by", self.t_mode),
                                       ("Component", self.t_primary), ("(rho - rho')/rho_bal", self.t_rho),
                                       ("Stirrups", self.t_conf), ("P/(Ag f'c)", self.t_p), ("rho = Av/(bw s)", self.t_rho_t),
                                       ("V/(bw d sqrt f'c)", self.t_v), ("", self.t_close), ("", self.t_hoops))):
            lw = QtWidgets.QLabel(lab)
            f.addWidget(lw, r // 2, (r % 2) * 2)
            f.addWidget(w, r // 2, (r % 2) * 2 + 1)
            self.t_rows.append((lw, w))
        f.addWidget(self.yield_member, 5, 0, 1, 4)
        self.t_row = QtWidgets.QLabel("")
        self.t_row.setWordWrap(True)
        f.addWidget(self.t_row, 6, 0, 1, 4)
        return g

    def _table_dict(self) -> dict:
        return {"standard": self.source.currentData(), "member": self.t_member.currentData(),
                "mode": self.t_mode.currentData(), "primary": bool(self.t_primary.currentData()),
                "rho_ratio": self.t_rho.value(), "conforming": bool(self.t_conf.currentData()),
                "v_index": self.t_v.value(), "s_close": self.t_close.isChecked(), "p_ratio": self.t_p.value(),
                "rho_t": self.t_rho_t.value(), "hoops_ok": self.t_hoops.isChecked()}

    def _set_table(self, tb: dict):
        t = dict(HD.TABLE_DEFAULTS)
        t.update(tb or {})
        for c, k in ((self.t_member, "member"), (self.t_mode, "mode"), (self.t_primary, "primary"),
                     (self.t_conf, "conforming")):
            i = c.findData(t[k])
            c.setCurrentIndex(max(i, 0))
        for s, k in ((self.t_rho, "rho_ratio"), (self.t_v, "v_index"), (self.t_p, "p_ratio"), (self.t_rho_t, "rho_t")):
            s.setValue(float(t[k]))
        self.t_close.setChecked(bool(t["s_close"]))
        self.t_hoops.setChecked(bool(t["hoops_ok"]))

    def _is_table(self) -> bool:
        return self.source.currentData() not in ("user", "auto")

    def _shown(self):
        """Which parts show / are typed, from the source and the behaviour."""
        on = self._is_table()
        brittle = self.b_brittle.isChecked()
        self.tgroup.setVisible(on)
        self.dgroup.setVisible(not brittle)
        self.bgroup.setVisible(brittle)
        self.b_brittle.setEnabled(not on)
        beam = self.t_member.currentData() == "beam"
        shear = self.t_mode.currentData() == "shear"
        show = {self.t_rho: beam and not shear, self.t_conf: beam and not shear, self.t_close: beam and shear,
                self.t_p: not beam, self.t_rho_t: not beam, self.t_hoops: not beam,
                self.t_v: not (beam and shear) and not (not beam and shear)}
        for lw, w in self.t_rows:
            vis = show.get(w, True)
            lw.setVisible(vis)
            w.setVisible(vis)
        for g, tb, boxes in (self.tab_pos, self.tab_neg):
            tb.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers if on else
                               QtWidgets.QAbstractItemView.AllEditTriggers)
            for b in boxes:
                b.setReadOnly(on)
        from_member = on and self.yield_member.isChecked()
        self.def_sf.setEnabled(not on and not brittle)
        self.def_sf_neg.setEnabled(not on and not brittle and self.unsym.isChecked())
        self.force_sf_neg.setEnabled(not on and self.unsym.isChecked())
        self.force_sf.setEnabled(not from_member)
        self.unsym.setEnabled(not on)
        self.extra_bc.setEnabled(not on)
        self.extra_cd.setEnabled(not on)
        self.tab_neg[0].setVisible(self.unsym.isChecked() and not brittle)
        if from_member:
            self.force_label.setText("My: from each member")
            self.force_sf.setToolTip("Worked out from the bars of each member end (Generated... lists them)")
        elif on or brittle:
            self.force_label.setText("My (yield moment)" if on else "Yield force (Force SF)")
            self.force_sf.setToolTip("The member's yield moment: the table's curve is in My" if on else
                                     "The force the maximum is a part of")
        else:
            self.force_label.setText("Force SF")
            self.force_sf.setToolTip("Forces of the curve times this (0: the curve's forces as they are)")

    # backwards name (tests, callers)
    _table_shown = _shown

    def _table_changed(self, *_):
        if self._loading:
            return
        self._shown()
        self._changed()

    def _behavior_changed(self, *_):
        if self._loading:
            return
        self._shown()
        self._changed()

    def _source_changed(self, *_):
        if self._loading or self.current is None:
            return
        p = self.props[self.current]
        if self._is_table():
            self.b_ductile.setChecked(True)
            if self.dof.currentText() not in ("M2", "M3"):
                self.dof.setCurrentText("M3")
            if not p.force_sf:
                self.force_sf.setValue(1.0)
            self.unsym.setChecked(False)
            self.extra_bc.setChecked(False)
            self.extra_cd.setChecked(False)
            self.yield_member.setChecked(True)
        self._shown()
        self._changed()

    def _labels(self) -> List[str]:
        out = ["B"]
        if self.extra_bc.isChecked():
            out.append("BC")
        out.append("C")
        if self.extra_cd.isChecked():
            out.append("CD")
        out += ["D", "E"]
        return out

    def _extra_changed(self, *_):
        if self._loading or self.current is None:
            return
        p = self.props[self.current]
        old = list(p.point_labels or POINT_NAMES)
        new = self._labels()

        def remap(pts):
            if pts is None:
                return None
            have = dict(zip(old, pts))
            out = []
            for i, n in enumerate(new):
                if n in have:
                    out.append(have[n])
                else:  # a new point: half way between its neighbours
                    a, b = have[new[i - 1]], have[new[i + 1]]
                    out.append(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
            return out
        p.points = remap(p.points)
        p.points_neg = remap(p.points_neg)
        p.point_labels = None if new == list(POINT_NAMES) else new
        self._load(self.current)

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

    @staticmethod
    def _kind_text(p: HingeProperty) -> str:
        src = "Auto" if p.generated else (f"{p.table.get('standard', '')} table" if p.table else "User")
        beh = "Brittle" if getattr(p, "behavior", "ductile") == "brittle" else "Ductile"
        return f"{p.dof} · {beh} · {src}"

    def _fill(self, keep: Optional[str] = None):
        self.list.blockSignals(True)
        self.list.clear()
        for n in sorted(self.props):
            it = QtWidgets.QListWidgetItem(f"{n}   ({self._kind_text(self.props[n])})")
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
            self.plot.set_data([], message="Add a hinge (or Assign > Frame > Auto Hinges)")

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
        self.force_sf_neg.setValue(getattr(p, "force_sf_neg", 0.0) or 0.0)
        self.def_sf_neg.setValue(getattr(p, "deformation_sf_neg", 0.0) or 0.0)
        self.hyst.setCurrentText(p.hysteresis if self.hyst.findText(p.hysteresis) >= 0 else "Takeda")
        self.residual.setValue(p.residual or 0.0)
        (self.after_drop if p.drop_after_e else self.after_extra).setChecked(True)
        self.unsym.setChecked(p.points_neg is not None)
        brittle = getattr(p, "behavior", "ductile") == "brittle"
        (self.b_brittle if brittle else self.b_ductile).setChecked(True)
        labels = list(p.point_labels or POINT_NAMES)
        self.extra_bc.setChecked("BC" in labels)
        self.extra_cd.setChecked("CD" in labels)
        for (g, t, boxes), pts, acc in ((self.tab_pos, p.points, p.acceptance),
                                        (self.tab_neg, p.points_neg or p.points, p.acceptance_neg or p.acceptance)):
            t.blockSignals(True)
            t.setRowCount(len(labels))
            t.setVerticalHeaderLabels(labels)
            for i in range(len(labels)):
                d, f = pts[i] if i < len(pts) else (0.0, 0.0)
                t.setItem(i, 0, QtWidgets.QTableWidgetItem(f"{d:.6g}"))
                t.setItem(i, 1, QtWidgets.QTableWidgetItem(f"{f:.6g}"))
            t.blockSignals(False)
            for b, v in zip(boxes, (acc if not brittle else None) or (0.0, 0.0, 0.0)):
                b.setValue(v)
        # brittle inputs
        by_force = bool(getattr(p, "max_force", 0.0))
        (self.bf_by_force if by_force else self.bf_by_ratio).setChecked(True)
        self.bf_ratio.setValue(getattr(p, "max_force_ratio", 1.0))
        self.bf_ratio_n.setValue(getattr(p, "max_force_ratio_neg", 0.0))
        self.bf_force.setValue(getattr(p, "max_force", 0.0))
        self.bf_force_n.setValue(getattr(p, "max_force_neg", 0.0))
        self.bf_lose.setChecked(bool(getattr(p, "lose_at_max", False)))
        for b, v in zip(self.bf_acc, (p.acceptance if brittle and p.acceptance else (0.5, 0.8, 1.0))):
            b.setValue(v)
        ai = self.source.findData("auto")
        if ai >= 0:
            self.source.removeItem(ai)
        if p.generated and not p.table:
            self.source.addItem("Auto (from the member)", "auto")
            self.source.setCurrentIndex(self.source.count() - 1)
        else:
            i = self.source.findData((p.table or {}).get("standard", "user"))
            self.source.setCurrentIndex(max(i, 0))
        self._set_table(p.table)
        self.yield_member.setChecked(bool(getattr(p, "yield_from_member", False)))
        self._shown()
        if p.table:
            vals, row = HD.table_values(p.table)
            self._row_text(vals, row)
        self.note.setText(p.generated or ("" if p.table else "Typed (Manual)"))
        self._loading = False
        self._refresh()

    def _row_text(self, vals, row):
        self.t_row.setText(f"{row}: a {vals[0]:.4g}, b {vals[1]:.4g}, c {vals[2]:.3g}, IO {vals[3]:.4g}, "
                           f"LS {vals[4]:.4g}, CP {vals[5]:.4g}")

    def _read(self, tab):
        g, t, boxes = tab
        pts = []
        for i in range(t.rowCount()):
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
        brittle = self.b_brittle.isChecked()
        new = dict(dof=self.dof.currentText(), force_sf=self.force_sf.value(), deformation_sf=self.def_sf.value(),
                   hysteresis=self.hyst.currentText(), residual=self.residual.value(),
                   drop_after_e=self.after_drop.isChecked(), behavior="brittle" if brittle else "ductile")
        if brittle:
            acc = tuple(b.value() for b in self.bf_acc)
            by_force = self.bf_by_force.isChecked()
            new.update(acceptance=acc, acceptance_neg=None, table={}, yield_from_member=False,
                       max_force_ratio=self.bf_ratio.value(), max_force_ratio_neg=self.bf_ratio_n.value(),
                       max_force=self.bf_force.value() if by_force else 0.0,
                       max_force_neg=self.bf_force_n.value() if by_force else 0.0,
                       lose_at_max=self.bf_lose.isChecked(), force_sf_neg=0.0, deformation_sf_neg=0.0)
        else:
            pts, acc = self._read(self.tab_pos)
            labels = self._labels()
            new.update(points=pts, acceptance=acc, point_labels=None if labels == list(POINT_NAMES) else labels)
            if self.unsym.isChecked():
                pn, an = self._read(self.tab_neg)
                new.update(points_neg=pn, acceptance_neg=an, force_sf_neg=self.force_sf_neg.value(),
                           deformation_sf_neg=self.def_sf_neg.value())
            else:
                new.update(points_neg=None, acceptance_neg=None, force_sf_neg=0.0, deformation_sf_neg=0.0)
            if self._is_table():
                tb = self._table_dict()
                vals, row = HD.table_values(tb)
                new.update(points=HD.table_points(vals), deformation_sf=1.0, acceptance=tuple(vals[3:6]),
                           points_neg=None, acceptance_neg=None, table=tb, point_labels=None,
                           yield_from_member=self.yield_member.isChecked())
                if p.generated:
                    p.generated = ""
                self._row_text(vals, row)
            else:
                new.update(table={}, yield_from_member=False)
        changed = any(getattr(p, k) != v for k, v in new.items())
        for k, v in new.items():
            setattr(p, k, v)
        if self._is_table() and changed and not brittle:
            self._show_points(p)
        if changed and p.generated and not p.generated.startswith("Edited"):
            p.generated = "Edited from: " + p.generated
        it = self.list.currentItem()
        if it is not None and it.data(QtCore.Qt.UserRole) == self.current:
            it.setText(f"{self.current}   ({self._kind_text(p)})")

    def _show_points(self, p):
        g, t, boxes = self.tab_pos
        t.blockSignals(True)
        t.setRowCount(len(p.points))
        t.setVerticalHeaderLabels(list(p.point_labels or POINT_NAMES))
        for i, (d, f) in enumerate(p.points):
            t.setItem(i, 0, QtWidgets.QTableWidgetItem(f"{d:.6g}"))
            t.setItem(i, 1, QtWidgets.QTableWidgetItem(f"{f:.6g}"))
        t.blockSignals(False)
        for b, v in zip(boxes, p.acceptance or (0.0, 0.0, 0.0)):
            b.blockSignals(True)
            b.setValue(v)
            b.blockSignals(False)

    def _changed(self, *_):
        if self._loading:
            return
        self._store()
        self._shown()
        self._refresh()

    def _refresh(self):
        if self.current is None:
            return
        p = self.props[self.current]
        if getattr(p, "behavior", "ductile") == "brittle":
            r = 1.0 if p.max_force else (p.max_force_ratio or 1.0)
            xs = [0.0, 0.0, 0.01] if not p.lose_at_max else [0.0, 0.0, 0.0, 0.01]
            ys = [0.0, r, r] if not p.lose_at_max else [0.0, r, 0.0, 0.0]
            marks = [(0.0, a * r, lab, col) for a, lab, col in zip(p.acceptance or (), ("IO", "LS", "CP"),
                                                                     (PERF_COLOURS["<IO"], PERF_COLOURS["IO to LS"],
                                                                      PERF_COLOURS["LS to CP"]))]
            self.plot.set_data([(xs, ys, QtGui.QColor(30, 90, 200), "+")], "Deformation",
                               "Force / maximum" if p.max_force else "Force / yield force", marks)
            return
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
        if p.points and not p.drop_after_e:  # (extrapolated beyond E)
            xs, ys = backbone_xy(p)
            if len(xs) >= 2:
                series.append(([xs[-1], xs[-1] * 1.4 + 1e-9], [ys[-1], ys[-1]], QtGui.QColor(30, 90, 200, 110), ""))
        unit = "rad" if p.dof in ("M2", "M3", "T") else "length"
        self.plot.set_data(series, f"Plastic deformation ({unit}{' / SF' if p.deformation_sf else ''})",
                           f"Force{' / SF' if p.force_sf else ''}", marks)

    # ---- generated (yield force from the member)
    def show_generated(self):
        self._store()
        m = copy.deepcopy(self.doc.model)
        m.hinge_properties = copy.deepcopy(self.props)
        GeneratedHingesDialog(m, self).exec()

    # ---- buttons
    def _new_name(self, base="H"):
        i = 1
        while f"{base}{i}" in self.props:
            i += 1
        return f"{base}{i}"

    def add(self):
        self._store()
        n = self._new_name()
        # (from the first standard's table - a conforming beam in flexure, its yield force from the
        # member; Source: User-defined to type)
        tb = dict(HD.TABLE_DEFAULTS)
        vals, _row = HD.table_values(tb)
        self.props[n] = HingeProperty(n, "M3", HD.table_points(vals), force_sf=1.0, deformation_sf=1.0,
                                      acceptance=tuple(vals[3:6]), hysteresis="Takeda", table=tb,
                                      yield_from_member=True)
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

    def accept(self):
        self._store()
        props = self.props

        def change(m):
            m.hinge_properties = copy.deepcopy(props)
        self.doc.edit(change)
        super().accept()


class GeneratedHingesDialog(QtWidgets.QDialog):
    """The hinges whose yield force comes from their member (ETABS's generated properties, named
    frame + H + number): each one's My+ / My- from the bars, or why it has none."""

    def __init__(self, model, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Generated Hinges")
        self.resize(720, 420)
        v = QtWidgets.QVBoxLayout(self)
        rows = HD.generated_hinges(model)
        mu = model.units.label("moment") if hasattr(model.units, "label") else ""
        self.table = QtWidgets.QTableWidget(len(rows), 7)
        self.table.setHorizontalHeaderLabels(["Name", "Frame", "Property", "At", "DOF", f"My+ {mu}".strip(),
                                              f"My- {mu}".strip()])
        for i, r in enumerate(rows):
            vals = [r["name"], r["frame"], r["property"], where_text(r["place"]), r["dof"],
                    f"{r['my_pos']:.4g}" if "my_pos" in r else r.get("error", ""),
                    f"{r['my_neg']:.4g}" if "my_neg" in r else ""]
            for j, x in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(str(x))
                if "error" in r and j == 5:
                    it.setForeground(QtGui.QColor(200, 30, 30))
                self.table.setItem(i, j, it)
        self.table.resizeColumnsToContents()
        v.addWidget(QtWidgets.QLabel(f"{len(rows)} hinge(s) with the yield force from their member"
                                     if rows else "No hinge takes its yield force from its member"))
        v.addWidget(self.table, 1)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        bb.accepted.connect(self.accept)
        v.addWidget(bb)


def _interp(xs, ys, x):
    for i in range(len(xs) - 1):
        if xs[i] <= x <= xs[i + 1]:
            if xs[i + 1] == xs[i]:
                return ys[i + 1]
            t = (x - xs[i]) / (xs[i + 1] - xs[i])
            return ys[i] + t * (ys[i + 1] - ys[i])
    return ys[-1] if ys else 0.0


# ---------------------------------------------------------------------- assign
def where_text(rd: float) -> str:
    """A hinge's place along its member, in words: Start (I), End (J) or a fraction of L."""
    if rd <= 1e-9:
        return "Start (I)"
    if rd >= 1 - 1e-9:
        return "End (J)"
    return f"{rd:.2f} L"


class MemberSketch(QtWidgets.QWidget):
    """A member from I to J with its hinges drawn where they are (the selected one larger)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(92)
        self.hinges: List[tuple] = []  # [(relative distance, label)]
        self.selected: Optional[int] = None

    def set_hinges(self, hinges, selected=None):
        self.hinges, self.selected = list(hinges), selected
        self.update()

    def paintEvent(self, _ev):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        pal = self.palette()
        fg = pal.color(QtGui.QPalette.WindowText)
        w, h = self.width(), self.height()
        x0, x1, y = 40.0, w - 40.0, h / 2.0 - 6
        p.setPen(QtGui.QPen(fg, 3))
        p.drawLine(QtCore.QPointF(x0, y), QtCore.QPointF(x1, y))
        p.setPen(QtGui.QPen(fg, 1))
        for x, txt in ((x0, "I"), (x1, "J")):
            p.drawLine(QtCore.QPointF(x, y - 8), QtCore.QPointF(x, y + 8))
            p.drawText(QtCore.QRectF(x - 20, y - 30, 40, 16), QtCore.Qt.AlignCenter, txt)
        if not self.hinges:
            p.drawText(QtCore.QRectF(0, y + 12, w, 18), QtCore.Qt.AlignCenter, "No hinges")
            return
        groups: Dict[float, List[str]] = {}
        for rd, lab in self.hinges:
            groups.setdefault(round(rd, 4), []).append(lab)
        sel_rd = round(self.hinges[self.selected][0], 4) if self.selected is not None else None
        for rd, labs in groups.items():
            x = x0 + (x1 - x0) * rd
            r = 8.0 if rd == sel_rd else 6.0
            p.setPen(QtGui.QPen(QtGui.QColor(200, 30, 30), 2))
            p.setBrush(QtGui.QColor(255, 255, 255))
            p.drawEllipse(QtCore.QPointF(x, y), r, r)
            p.setPen(QtGui.QPen(fg, 1))
            fm = p.fontMetrics()
            for k, lab in enumerate(labs):
                tw = fm.horizontalAdvance(lab) + 6
                xl = min(max(x - tw / 2, 2), w - tw - 2)
                p.drawText(QtCore.QRectF(xl, y + 12 + k * (fm.height()), tw, fm.height()), QtCore.Qt.AlignCenter, lab)


class AssignHingesDialog(QtWidgets.QDialog):
    """Assign > Frame > Hinges (Manual): pick a hinge property and where it goes on the frames
    picked - both ends, the start, the end or a place along them - Add; the list below is what the
    frames get (owner, 20 Dec 2026: the earlier table of property / relative distance was hard to
    follow).  Auto is its own command (Assign > Frame > Auto Hinges)."""

    WHERE = (("Both ends", "both"), ("Start (I)", "i"), ("End (J)", "j"), ("At", "at"))

    def __init__(self, doc, frames: Sequence[str], parent=None):
        super().__init__(parent)
        self.doc, self.frames = doc, [f for f in frames if f in doc.model.frames]
        self.setWindowTitle("Frame Hinges")
        self.resize(560, 520)
        v = QtWidgets.QVBoxLayout(self)
        names = ", ".join(self.frames[:6]) + (" ..." if len(self.frames) > 6 else "")
        v.addWidget(QtWidgets.QLabel(f"Frames: {names} ({len(self.frames)})"))
        self.sketch = MemberSketch()
        v.addWidget(self.sketch)

        g = QtWidgets.QGroupBox("Add a hinge")
        f = QtWidgets.QGridLayout(g)
        f.addWidget(QtWidgets.QLabel("Property"), 0, 0)
        self.prop = QtWidgets.QComboBox()
        f.addWidget(self.prop, 0, 1, 1, 3)
        self.define_btn = QtWidgets.QPushButton("Define...")
        self.define_btn.setAutoDefault(False)
        self.define_btn.clicked.connect(self.define)
        f.addWidget(self.define_btn, 0, 4)
        f.addWidget(QtWidgets.QLabel("Where"), 1, 0)
        self.where = QtWidgets.QButtonGroup(self)
        for k, (text, key) in enumerate(self.WHERE):
            b = QtWidgets.QRadioButton(text)
            b.setProperty("where", key)
            self.where.addButton(b, k)
            f.addWidget(b, 1, 1 + k)
        self.where.button(0).setChecked(True)
        self.at = QtWidgets.QDoubleSpinBox()
        self.at.setRange(0.0, 1.0)
        self.at.setDecimals(2)
        self.at.setSingleStep(0.05)
        self.at.setValue(0.5)
        self.at.setSuffix(" L")
        self.at.setToolTip("0 = start (I), 1 = end (J)")
        f.addWidget(self.at, 2, 4)
        self.where.idToggled.connect(lambda *_: self.at.setEnabled(self._where() == "at"))
        self.at.setEnabled(False)
        self.add_btn = QtWidgets.QPushButton("Add")
        self.add_btn.setAutoDefault(False)
        self.add_btn.clicked.connect(self.add)
        f.addWidget(self.add_btn, 3, 4)
        self.empty = QtWidgets.QLabel("No hinge properties yet: Define... (or Assign > Frame > Auto Hinges).")
        self.empty.setWordWrap(True)
        f.addWidget(self.empty, 3, 0, 1, 4)
        v.addWidget(g)

        v.addWidget(QtWidgets.QLabel("Hinges on these frames"))
        self.list = QtWidgets.QTreeWidget()
        self.list.setRootIsDecorated(False)
        self.list.setHeaderLabels(["Where", "Property", "DOF"])
        self.list.currentItemChanged.connect(lambda *_: self._draw())
        v.addWidget(self.list, 1)
        row = QtWidgets.QHBoxLayout()
        for text, slot in (("Remove", self.remove), ("Remove all", self.clear)):
            b = QtWidgets.QPushButton(text)
            b.setAutoDefault(False)
            b.clicked.connect(slot)
            row.addWidget(b)
        row.addStretch(1)
        v.addLayout(row)
        self.replace = QtWidgets.QCheckBox("Replace the frames' current hinges")
        v.addWidget(self.replace)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

        self.items: List[FrameHingeAssignment] = []
        first = doc.model.frames[self.frames[0]].hinges if self.frames else []
        same = all([(h.property, h.relative_distance) for h in doc.model.frames[fr].hinges]
                   == [(h.property, h.relative_distance) for h in first] for fr in self.frames)
        if same:
            # the list is what they have: OK replaces it with the list as edited
            self.items = [FrameHingeAssignment(h.property, h.relative_distance) for h in first]
            self.replace.setChecked(True)
            self.replace.setVisible(False)
        else:
            self.replace.setText("The frames have different hinges: replace them (else the list is added)")
        self._props()
        self._fill()

    # ---- helpers
    def _where(self) -> str:
        b = self.where.checkedButton()
        return b.property("where") if b else "both"

    def _props(self, select: str = ""):
        cur = select or self.prop.currentText()
        self.prop.clear()
        hp = self.doc.model.hinge_properties
        for n in sorted(hp):
            self.prop.addItem(n)
        if cur and self.prop.findText(cur) >= 0:
            self.prop.setCurrentText(cur)
        has = self.prop.count() > 0
        self.add_btn.setEnabled(has)
        self.empty.setVisible(not has)

    def _fill(self):
        self.items.sort(key=lambda h: (h.relative_distance, h.property))
        self.list.clear()
        hp = self.doc.model.hinge_properties
        for h in self.items:
            dof = getattr(hp.get(h.property), "dof", "") if h.property in hp else "?"
            self.list.addTopLevelItem(QtWidgets.QTreeWidgetItem([where_text(h.relative_distance), h.property, dof]))
        self._draw()

    def _draw(self):
        it = self.list.currentItem()
        sel = self.list.indexOfTopLevelItem(it) if it is not None else None
        self.sketch.set_hinges([(h.relative_distance, h.property) for h in self.items], sel)

    # ---- actions
    def add(self):
        p = self.prop.currentText()
        if not p:
            return
        w = self._where()
        rds = {"both": [0.0, 1.0], "i": [0.0], "j": [1.0], "at": [round(self.at.value(), 4)]}[w]
        for rd in rds:
            if not any(h.property == p and abs(h.relative_distance - rd) < 1e-9 for h in self.items):
                self.items.append(FrameHingeAssignment(p, rd))
        self._fill()

    def remove(self):
        it = self.list.currentItem()
        if it is None:
            return
        del self.items[self.list.indexOfTopLevelItem(it)]
        self._fill()

    def clear(self):
        self.items = []
        self._fill()

    def define(self):
        before = set(self.doc.model.hinge_properties)
        HingePropertiesDialog(self.doc, self, selected=self.frames).exec()
        new = sorted(set(self.doc.model.hinge_properties) - before)
        self._props(new[0] if new else "")
        self.items = [h for h in self.items if h.property in self.doc.model.hinge_properties]
        self._fill()

    def rows(self):
        return [FrameHingeAssignment(h.property, h.relative_distance) for h in self.items]

    def accept(self):
        rows, frames, replace = self.rows(), list(self.frames), self.replace.isChecked()

        def change(m):
            for fr in frames:
                f = m.frames[fr]
                f.hinges = list(rows) if replace else list(f.hinges) + [h for h in rows if not any(
                    h.property == o.property and abs(h.relative_distance - o.relative_distance) < 1e-9 for o in f.hinges)]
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
        mid = QtWidgets.QHBoxLayout()
        self.plot = XYPlot(min_size=(560, 300))
        mid.addWidget(self.plot, 3)
        mid.addWidget(self._target_group(), 2)
        v.addLayout(mid, 2)
        self.table = QtWidgets.QTableWidget()
        v.addWidget(self.table, 1)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        self.target = None
        self.case.currentTextChanged.connect(self._show)
        self.table.currentCellChanged.connect(lambda r, *_: self._mark(r))
        self._show()

    # ---- target displacement, DPT 1303-57 Eq. 5.3-8 (20 Dec 2026)
    def _target_group(self):
        g = QtWidgets.QGroupBox("Target displacement (DPT 1303-57)")
        f = QtWidgets.QFormLayout(g)
        self.t_soil = QtWidgets.QComboBox()
        self.t_soil.addItems(list("ABCDEF"))
        self.t_soil.setCurrentText("D")
        self.t_soil.setToolTip("Soil class: a = 130 (A, B), 90 (C), 60 (D, E, F) in C1")
        self.t_sa_src = QtWidgets.QComboBox()
        self.t_sa_src.addItem("Typed Sa", "")
        from ..model.loads import ResponseSpectrumFunction
        for n, fn in self.doc.model.functions.items():
            if isinstance(fn, ResponseSpectrumFunction):
                self.t_sa_src.addItem(f"Spectrum {n}", n)
        self.t_sa = QtWidgets.QDoubleSpinBox()
        self.t_sa.setRange(0.0, 10.0)
        self.t_sa.setDecimals(4)
        self.t_sa.setSuffix(" g")
        self.t_sa.setValue(0.3)
        self.t_c0 = QtWidgets.QDoubleSpinBox()
        self.t_c0.setRange(0.0, 5.0)
        self.t_c0.setDecimals(4)
        self.t_c0.setToolTip("Gamma_1 phi_r of the push's mode at the control joint (method 1), or typed "
                             "(Table 5.3-2)")
        self.t_cm = QtWidgets.QDoubleSpinBox()
        self.t_cm.setRange(0.0, 1.0)
        self.t_cm.setDecimals(4)
        self.t_cm.setToolTip("The mode's effective modal mass ratio (or Table 5.3-1); 1 when Te > 1 s")
        f.addRow("Soil class", self.t_soil)
        f.addRow("Sa", self.t_sa_src)
        f.addRow("", self.t_sa)
        f.addRow("C0", self.t_c0)
        f.addRow("Cm", self.t_cm)
        self.t_btn = QtWidgets.QPushButton("Calculate")
        self.t_btn.setAutoDefault(False)
        self.t_btn.clicked.connect(self.calc_target)
        f.addRow(self.t_btn)
        self.t_out = QtWidgets.QLabel("")
        self.t_out.setWordWrap(True)
        self.t_out.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        f.addRow(self.t_out)
        self.t_sa_src.currentIndexChanged.connect(lambda *_: self.t_sa.setEnabled(not self.t_sa_src.currentData()))
        return g

    def _modal_of(self, name):
        """(Ti, C0, Cm, mode number, W in model force units, direction index, note) of a push from its
        modal case; None when there is none."""
        m, res = self.doc.model, self.doc.results
        case = m.load_cases.get(name)
        dofs = ("UX", "UY", "UZ")
        dname = str(getattr(case, "monitored_dof", "UX") or "UX").upper()
        k_dir = dofs.index(dname) if dname in dofs else 0
        modal, mode = None, 0
        if getattr(case, "mode_loads", None):
            modal, mode = case.mode_loads[0][0], int(case.mode_loads[0][1])
        if modal is None or modal not in getattr(res, "cases", {}):
            modal = next((n for n, r in res.cases.items() if getattr(r, "modal", None) is not None), None)
        if modal is None:
            return None
        md = res.cases[modal].modal
        k = (max(range(md.n_modes), key=lambda i: md.mass_ratios[i, k_dir]) if mode <= 0 else mode - 1)
        node = res.am.point_to_node.get(getattr(case, "monitored_point", None))
        c0 = None
        if node is not None:
            phi = md.shapes[:, k].reshape(-1, 6)
            c0 = abs(float(md.participation[k, k_dir]) * float(phi[node, k_dir]))
        W = float(md.total_mass[k_dir]) * 9.80665 / res.U.factor("force")
        return float(md.periods[k]), c0, float(md.mass_ratios[k, k_dir]), k + 1, W, k_dir, modal

    def calc_target(self):
        from ..design import target_dpt1303 as TD
        name = self.case.currentText()
        if not name or not self.rows:
            return None
        info = self._modal_of(name)
        if info is None:
            self.t_out.setText("No modal results: Ti, C0 and Cm need the modal case (Analyze with it).")
            return None
        Ti, c0, cm, mode, W, k_dir, modal = info
        res = self.doc.results
        D0 = self.rows[0].get("Displacement") or 0.0
        D = [abs((r.get("Displacement") or 0.0) - D0) for r in self.rows]
        V = [abs(r.get("BaseForce") or 0.0) for r in self.rows]
        fn = self.doc.model.functions.get(self.t_sa_src.currentData() or "")
        sa_of = (lambda T: fn.value(T)) if fn is not None else (lambda T: self.t_sa.value())
        try:
            r = TD.target_displacement(D, V, Ti, W, sa_of, self.t_soil.currentText(), self.t_c0.value(),
                                       self.t_cm.value(), units_g=9.80665 / res.U.factor("length"))
        except (ValueError, StopIteration) as exc:
            self.t_out.setText(f"Not worked out: {exc}")
            return None
        self.target = r
        lu, fu = self.doc.model.units.length, self.doc.model.units.label("force")
        b = r.bilinear
        lines = [f"Mode {mode} of {modal}: Ti {r.Ti:.4g} s, Ki {r.Ki:.4g} {fu}/{lu}",
                 f"Idealised: Vy {b.Vy:.4g} {fu} at {b.Dy:.4g} {lu}, Ke {b.Ke:.4g}, Dd {b.Dd:.4g} {lu}",
                 f"Te {r.Te:.4g} s, Sa {r.Sa:.4g} g, W {r.W:.4g} {fu}",
                 f"R {r.R:.4g}, C0 {r.C0:.4g}, C1 {r.C1:.4g}, C2 {r.C2:.4g}, Cm {r.Cm:.4g}",
                 f"Target displacement dt = {r.dt:.4g} {lu}"] + r.notes
        k = next((i for i, d in enumerate(D) if d >= r.dt), None)
        if k is not None:  # the hinges at the first step reaching dt (5.3.3.3.1: assessed there)
            row = self.rows[k]
            cnt = ", ".join(f"{key} {row.get(key, 0)}" for key in ("<IO", "IO to LS", "LS to CP", ">CP")
                            if row.get(key, 0))
            lines.append(f"At dt (step {row.get('Step', k)}): {cnt or 'no hinge counts'}")
        self.t_out.setText("\n".join(lines))
        self._show(keep_target=True)
        return r

    def _target_defaults(self, name):
        info = self._modal_of(name) if name else None
        if info is None:
            return
        Ti, c0, cm, *_ = info
        if c0 is not None:
            self.t_c0.setValue(c0)
        self.t_cm.setValue(cm)

    def _show(self, *_, keep_target=False):
        name = self.case.currentText()
        if not keep_target:
            self.target = None
            self.t_out.setText("")
            self._target_defaults(name)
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
        series = [(xs, ys, QtGui.QColor(30, 90, 200), "")]
        marks = []
        if self.target is not None:
            b, d0 = self.target.bilinear, abs(rows[0].get("Displacement") or 0.0) * fL
            series.append(([d0, d0 + b.Dy * fL, d0 + b.Dd * fL], [0.0, b.Vy * fF, b.Vd * fF],
                           QtGui.QColor(200, 90, 30), "idealised"))
            dt = d0 + self.target.dt * fL
            from ..design.target_dpt1303 import _interp_v
            marks.append((dt, _interp_v(xs, ys, dt) if dt <= xs[-1] else ys[-1], "dt", QtGui.QColor(200, 30, 30)))
        self.plot.set_data(series, f"Control displacement ({lu})", f"Base shear ({fu})", marks)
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
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.table = QtWidgets.QTableWidget()
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        split.addWidget(self.table)
        # (20 Dec 2026, as ETABS's hinge plot) the selected hinge's force against its deformation,
        # step by step, the step shown marked
        self.plot = XYPlot(min_size=(360, 180))
        split.addWidget(self.plot)
        split.setSizes([300, 220])
        v.addWidget(split, 1)
        self.rows: List[dict] = []
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        self.table.itemSelectionChanged.connect(self._plot)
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
        keep = self._key(self.table.currentRow())
        rows = self.doc.results.hinge_results(name, self.step.value() - 1 if self.step.isEnabled() else -1)
        if self.only.isChecked():
            rows = [r for r in rows if r["State"] not in ("A to B", None, "")]
        self.rows = rows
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
        again = next((i for i in range(len(rows)) if self._key(i) == keep), 0 if rows else -1)
        if again >= 0:
            t.selectRow(again)
        self._plot()

    def _key(self, i):
        if i is None or i < 0 or i >= len(self.rows):
            return None
        r = self.rows[i]
        return (r["Element"], r["Hinge"], r["DOF"], r["End"])

    def history(self, key) -> List[tuple]:
        """[(deformation, force)] of one hinge at every step of the case (a pushover); a time
        history: its end state only."""
        name = self.case.currentText()
        res = self.doc.results
        h = res.cases[name].history
        n = len(h.get("steps", [])) if h.get("kind") == "NonlinearStatic" else 1
        out = [(0.0, 0.0)]
        for s in range(n):
            for r in res.hinge_results(name, s if n > 1 else -1):
                if (r["Element"], r["Hinge"], r["DOF"], r["End"]) == key:
                    out.append((r["Deformation"], r["Force"]))
                    break
        return out

    def _plot(self):
        key = self._key(self.table.currentRow())
        if key is None:
            self.plot.set_data([], message="Pick a hinge in the table")
            return
        du = _du()
        dof = key[2]
        fq = "force" if dof in ("P", "V2", "V3") else "moment"
        fk = du.factor(fq) if du else 1.0
        pts = self.history(key)
        xs, ys = [p[0] for p in pts], [p[1] * fk for p in pts]
        k = self.step.value() if self.step.isEnabled() else len(pts) - 1
        k = min(max(k, 0), len(pts) - 1)
        r = self.rows[self.table.currentRow()]
        col = PERF_COLOURS.get(r["Performance"] or "", QtGui.QColor(200, 30, 30))
        marks = [(xs[k], ys[k], f"step {k}", col)]
        unit = "rad" if dof in ("M2", "M3", "T") else self.doc.model.units.length
        fu = du.label(fq) if du else self.doc.model.units.label(fq)
        self.plot.set_data([(xs, ys, QtGui.QColor(30, 90, 200), f"{key[1]} {key[3]}")],
                           f"Deformation ({unit})", f"Force ({fu})", marks)
