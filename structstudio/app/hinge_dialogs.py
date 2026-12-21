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

DOFS = ("M3", "M2", "P", "V2", "V3", "T", "PMM")  # (PMM: fiber P-M2-M3, 21 Dec 2026)
POINT_NAMES = ("B", "C", "D", "E")
from . import hinge_colours as HC

# (21 Dec 2026, QA H04) one colour table for the model window, the tables and the graphs
PERF_COLOURS = {v: QtGui.QColor(*c) for _lab, v, c in HC.PERFORMANCE if v}
STATE_COLOURS = {v: QtGui.QColor(*c) for _lab, v, c in HC.STATE}
ELASTIC_COLOUR = QtGui.QColor(130, 130, 130)


EN_RANGE = {"<IO": "<DL", "IO to LS": "DL to SD", "LS to CP": "SD to NC", ">CP": ">NC"}


def is_en_hinge(model, name: str) -> bool:
    """(21 Dec 2026) a hinge of EN 1998-3: its IO, LS, CP are DL, SD, NC."""
    hp = model.hinge_properties.get(name)
    if hp is None:
        return False
    std = (getattr(hp, "source_info", {}) or {}).get("standard") or (getattr(hp, "table", {}) or {}).get("standard")
    return str(std or "").startswith("EN")


def range_label(model, name: str, perf: str) -> str:
    """The range as the hinge's standard names it."""
    return EN_RANGE.get(perf, perf) if is_en_hinge(model, name) else perf


def _num(x, fmt=".4g") -> str:
    """A number for a table: significant digits, never "-0" or "-0.00000" (QA H07)."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if x == 0.0 or abs(x) < 1e-300:
        return "0"
    t = format(x, fmt)
    return "0" if t.lstrip("-") in ("0", "0.0") else t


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
        self.xlabel = self.ylabel = self.message = self.title = ""
        self.highlight: Optional[int] = None  # (series 0) a point drawn larger

    def set_data(self, series, xlabel="", ylabel="", marks=(), vlines=(), message="", title=""):
        self.series, self.xlabel, self.ylabel = list(series), xlabel, ylabel
        self.marks, self.vlines, self.message = list(marks), list(vlines), message
        self.title = title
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
        fm0 = p.fontMetrics()
        labs = [(c, lab) for _x, _y, c, lab in self.series if lab]
        # (QA H07) the title and the legend in a strip above the plot: never over the lines
        L, R, B = 70, 16, 44
        T = 14 + (fm0.height() + 6 if (labs or self.title) else 0)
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
            # the text kept inside the plot: to the left of the mark at the right edge, below it at the top
            tw = fm.horizontalAdvance(text)
            tx = X(x) + 5 if X(x) + 5 + tw <= L + w - 2 else X(x) - 5 - tw
            ty = Y(y) - 5 if Y(y) - 5 - fm.ascent() >= T + 2 else Y(y) + 5 + fm.ascent()
            ty = min(ty, T + h - 3)
            p.drawText(QtCore.QPointF(max(L + 2, tx), ty), text)
        p.setPen(fg)
        p.drawText(QtCore.QRectF(L, self.height() - 18, w, 18), QtCore.Qt.AlignCenter, self.xlabel)
        p.save()
        p.translate(14, T + h / 2)
        p.rotate(-90)
        p.drawText(QtCore.QRectF(-h / 2, -10, h, 20), QtCore.Qt.AlignCenter, self.ylabel)
        p.restore()
        yl = 14 + fm.ascent()
        if self.title:
            p.setPen(fg)
            p.drawText(QtCore.QPointF(L, yl), self.title)
        widths = [30 + fm.horizontalAdvance(lab) for _c, lab in labs]
        xl = max(L + (fm.horizontalAdvance(self.title) + 16 if self.title else 0), L + w - sum(widths))
        for (col, lab), wd in zip(labs, widths):
            p.setPen(QtGui.QPen(col, 2))
            p.drawLine(QtCore.QPointF(xl, yl - fm.ascent() / 2 + 1), QtCore.QPointF(xl + 16, yl - fm.ascent() / 2 + 1))
            p.setPen(fg)
            p.drawText(QtCore.QPointF(xl + 20, yl), lab)
            xl += wd


def backbone_xy(prop: HingeProperty, negative: bool = False):
    """(plastic deformations, forces) of a property's backbone as typed (normalised when it has
    scale factors), A at 0 then B C D E."""
    pts = prop.points_neg if (negative and prop.points_neg) else prop.points
    xs = [0.0] + [d for d, _ in pts]
    ys = [0.0] + [f for _, f in pts]
    return xs, ys


# ---------------------------------------------------------------------- define
def _fit_rows(t: "QtWidgets.QTableWidget"):
    """(22 Dec 2026) a points table as tall as its rows (no empty space below them)."""
    hh = t.horizontalHeader().sizeHint().height() or 24
    t.setFixedHeight(hh + 22 * max(t.rowCount(), 1) + 2 * t.frameWidth() + 2)
    t.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)


def _narrow(*spins, width: int = 96):
    """(22 Dec 2026) spin boxes no wider than their numbers need (a wide range made them wide)."""
    for s in spins:
        s.setMaximumWidth(width)


class _OneLineLabel(QtWidgets.QLabel):
    """(22 Dec 2026) a note in one line, cut with "..." to the width; the whole text in its tooltip and
    from text()."""

    def __init__(self, text: str = ""):
        super().__init__()
        self._full = ""
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.setText(text)

    def setText(self, text):  # noqa: N802 (Qt)
        self._full = str(text or "")
        self.setToolTip(self._full if self._full else "")
        self._elide()

    def text(self):  # noqa: D102
        return self._full

    def _elide(self):
        fm = self.fontMetrics()
        w = max(self.width(), 200)
        one = " ".join(self._full.split())
        super().setText(fm.elidedText(one, QtCore.Qt.ElideRight, w))

    def resizeEvent(self, ev):  # noqa: N802 (Qt)
        super().resizeEvent(ev)
        self._elide()


class HingePropertiesDialog(QtWidgets.QDialog):
    """Define > Nonlinear Hinges > Frame Hinges: the hinge properties, typed (Manual), from a
    standard's table, or made by Auto (Assign > Frame > Auto Hinges - not from here: Define holds
    properties, Assign puts them on members).  As ETABS's Frame Hinge Property Data (seen in ETABS
    21, 20 Dec 2026): deformation controlled (ductile) or force controlled (brittle); P, V2, V3, T,
    M2, M3; extra points between B-C and C-D; drops or extrapolated after E; scale factors of the
    negative side; the yield force from the member (table hinges)."""

    def __init__(self, doc, parent=None, selected: Sequence[str] = (), edit: Optional[str] = None,
                 props: Optional[Dict[str, HingeProperty]] = None):
        super().__init__(parent)
        self.doc, self.selected = doc, list(selected)
        # (22 Dec 2026, as ETABS: a short list first, then the property's own window) ``edit``: this window
        # shows that one property of ``props`` (the list window's working copy) and OK only stores it there
        self.single = edit
        self.setWindowTitle("Frame Hinges")
        # (22 Dec 2026, owner: as compact as ETABS's Frame Hinge Property Data) a narrow list, one row
        # of name / DOF / hysteresis, the curve and its graph side by side, the table inputs on their own tab
        self.resize(1100, 500)
        self.props: Dict[str, HingeProperty] = props if props is not None else \
            copy.deepcopy(dict(doc.model.hinge_properties))
        self.current: Optional[str] = None
        self._loading = False
        lay = QtWidgets.QHBoxLayout(self)
        lay.setSpacing(6)
        self._left_widgets = []
        left = QtWidgets.QVBoxLayout()
        self.list = QtWidgets.QListWidget()
        self.list.setMaximumWidth(220)
        self.list.currentTextChanged.connect(self._pick)
        left.addWidget(self.list, 1)
        row = QtWidgets.QGridLayout()
        for k, (text, slot) in enumerate((("Add", self.add), ("Copy", self.copy), ("Delete", self.delete))):
            b = QtWidgets.QPushButton(text)
            b.setAutoDefault(False)
            b.clicked.connect(slot)
            row.addWidget(b, 0, k)
        self.gen_btn = QtWidgets.QPushButton("Generated...")
        self.gen_btn.setAutoDefault(False)
        self.gen_btn.setToolTip("The hinges whose yield force comes from their member: each one's My")
        self.gen_btn.clicked.connect(self.show_generated)
        row.addWidget(self.gen_btn, 1, 0, 1, 3)
        left.addLayout(row)
        lay.addLayout(left, 0)
        self._left_widgets = [self.list, self.gen_btn] + [row.itemAt(k).widget() for k in range(row.count())]
        right = QtWidgets.QVBoxLayout()
        right.setSpacing(4)
        top = QtWidgets.QGridLayout()
        top.setVerticalSpacing(3)
        self.name = QtWidgets.QLineEdit()
        self.name.setReadOnly(True)
        self.source = QtWidgets.QComboBox()
        self.source.addItem("User-defined", "user")
        for s in HD.TABLE_STANDARDS:
            self.source.addItem(f"{s} Annex A (from each member)" if HD.member_based({"standard": s}) else f"{s} table", s)
        self.source.setToolTip("Take a, b, c and IO / LS / CP from a standard's table, or type them")
        self.b_ductile = QtWidgets.QRadioButton("Ductile")
        self.b_ductile.setToolTip("Deformation controlled")
        self.b_brittle = QtWidgets.QRadioButton("Brittle")
        self.b_brittle.setToolTip("Force controlled")
        self.b_ductile.setChecked(True)
        self.dof = QtWidgets.QComboBox()
        self.dof.addItems(DOFS)
        self.hyst = QtWidgets.QComboBox()
        self.hyst.addItems(["Takeda", "Kinematic", "Elastic"])
        self.hyst.setToolTip("Hysteresis; Kinematic is symmetric (from the positive side)")
        top.addWidget(QtWidgets.QLabel("Name"), 0, 0)
        top.addWidget(self.name, 0, 1)
        top.addWidget(QtWidgets.QLabel("DOF"), 0, 2)
        top.addWidget(self.dof, 0, 3)
        top.addWidget(self.hyst, 0, 4)
        top.addWidget(QtWidgets.QLabel("Source"), 1, 0)
        top.addWidget(self.source, 1, 1)
        bh = QtWidgets.QHBoxLayout()
        bh.addWidget(self.b_ductile)
        bh.addWidget(self.b_brittle)
        top.addLayout(bh, 1, 2, 1, 3)
        top.setColumnStretch(1, 1)
        right.addLayout(top)

        def spin(lo, hi, dec, tip=""):
            s = QtWidgets.QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setDecimals(dec)
            s.setToolTip(tip)
            return s
        # scale factors (+ / -): one row
        sg = self.sfgroup = QtWidgets.QWidget()
        sl = QtWidgets.QHBoxLayout(sg)
        sl.setContentsMargins(0, 0, 0, 0)
        self.force_sf = spin(0.0, 1e12, 3, "Forces of the curve times this (0: the curve's forces as they are)")
        self.def_sf = spin(0.0, 1e6, 6, "Deformations of the curve times this (rad for M and T, length for P and V)")
        self.force_sf_neg = spin(0.0, 1e12, 3, "Negative side; 0: as the positive side")
        self.def_sf_neg = spin(0.0, 1e6, 6, "Negative side; 0: as the positive side")
        self.force_label = QtWidgets.QLabel("Force SF")
        _narrow(self.force_sf, self.force_sf_neg, self.def_sf, self.def_sf_neg, width=104)
        for w in (self.force_label, self.force_sf, QtWidgets.QLabel("-"), self.force_sf_neg,
                  QtWidgets.QLabel("Deformation SF"), self.def_sf, QtWidgets.QLabel("-"), self.def_sf_neg):
            sl.addWidget(w)
        sl.addStretch(1)
        right.addWidget(sg)
        self.tabs = QtWidgets.QTabWidget()
        curve_page = QtWidgets.QWidget()
        cl = QtWidgets.QHBoxLayout(curve_page)
        cl.setContentsMargins(4, 4, 4, 4)
        cleft = QtWidgets.QVBoxLayout()
        # the ductile curve
        dg = self.dgroup = QtWidgets.QWidget()
        dl = QtWidgets.QVBoxLayout(dg)
        dl.setContentsMargins(0, 0, 0, 0)
        dl.setSpacing(3)
        opts = QtWidgets.QHBoxLayout()
        self.unsym = QtWidgets.QCheckBox("Negative side its own")
        self.extra_bc = QtWidgets.QCheckBox("B-C point")
        self.extra_bc.setToolTip("A point between B and C")
        self.extra_cd = QtWidgets.QCheckBox("C-D point")
        self.extra_cd.setToolTip("A point between C and D")
        for w in (self.unsym, self.extra_bc, self.extra_cd):
            opts.addWidget(w)
        opts.addStretch(1)
        dl.addLayout(opts)
        self.tab_pos = self._table("Positive")
        self.tab_neg = self._table("Negative")
        pn = QtWidgets.QHBoxLayout()
        pn.setSpacing(4)
        pn.addWidget(self.tab_pos[0])
        pn.addWidget(self.tab_neg[0])
        dl.addLayout(pn)
        after = QtWidgets.QHBoxLayout()
        after.addWidget(QtWidgets.QLabel("Beyond E"))
        self.after_drop = QtWidgets.QRadioButton("Drops to")
        self.after_extra = QtWidgets.QRadioButton("Extrapolated")
        self.after_drop.setChecked(True)
        self.residual = spin(0.0, 1.0, 2, "Force left after E, as a part of E's")
        self.residual.setSuffix(" of E")
        _narrow(self.residual, width=80)
        for w in (self.after_drop, self.residual, self.after_extra):
            after.addWidget(w)
        after.addStretch(1)
        dl.addLayout(after)
        cleft.addWidget(dg)
        # (21 Dec 2026) P-M interaction: My follows the axial force (concrete columns) - one row
        pg = self.pmgroup = QtWidgets.QWidget()
        pl = QtWidgets.QHBoxLayout(pg)
        pl.setContentsMargins(0, 0, 0, 0)
        self.pm_on = QtWidgets.QCheckBox("P-M: My follows P")
        self.pm_on.setToolTip("While pushed, the curve's moments times Mn(P) / Mn(P of the curve) of the member's "
                              "section and bars (concrete columns; isotropic, as ETABS's P-M hinges)")
        self.pm_p = QtWidgets.QDoubleSpinBox()
        self.pm_p.setRange(-1e12, 1e12)
        self.pm_p.setDecimals(3)
        self.pm_p.setToolTip("The axial force the curve is for (compression +)")
        self.pm_p_label = QtWidgets.QLabel("P")
        _narrow(self.pm_p, width=100)
        pl.addWidget(self.pm_on)
        pl.addStretch(1)
        pl.addWidget(self.pm_p_label)
        pl.addWidget(self.pm_p)
        self.pm_on.toggled.connect(self._changed)
        self.pm_p.valueChanged.connect(self._changed)
        cleft.addWidget(pg)
        # (21 Dec 2026) fiber P-M2-M3 hinge: the section's fibers over a hinge length
        fg = self.fgroup = QtWidgets.QGroupBox("Fiber P-M2-M3")
        fl = QtWidgets.QGridLayout(fg)
        self.f_sec = QtWidgets.QComboBox()
        self.f_sec.addItem("From the member (its concrete and bars)", "")
        for n in sorted(getattr(doc.model, "fiber_sections", {}) or {}):
            self.f_sec.addItem(n, n)
        self.f_sec.setToolTip("From the member: each column's own section and bars (concrete and bar curves of their "
                              "materials, else unconfined concrete and Menegotto-Pinto steel)")
        self.f_lp = QtWidgets.QDoubleSpinBox()
        self.f_lp.setRange(0.0, 1e6)
        self.f_lp.setDecimals(4)
        self.f_lp.setToolTip("0: half the section depth")
        self.f_acc = []
        for _ in range(3):
            b = QtWidgets.QDoubleSpinBox()
            b.setRange(0.0, 1.0)
            b.setDecimals(4)
            b.setSingleStep(0.001)
            self.f_acc.append(b)
        fl.addWidget(QtWidgets.QLabel("Section"), 0, 0)
        fl.addWidget(self.f_sec, 0, 1, 1, 5)
        self.f_lp_label = QtWidgets.QLabel(f"Hinge length [{doc.model.units.length}] (0: half the depth)")
        fl.addWidget(self.f_lp_label, 1, 0, 1, 2)
        fl.addWidget(self.f_lp, 1, 2)
        fl.addWidget(QtWidgets.QLabel("Plastic rotation (rad): IO"), 2, 0)
        for k, (lab, b) in enumerate(zip(("IO", "LS", "CP"), self.f_acc)):
            if k:
                fl.addWidget(QtWidgets.QLabel(lab), 2, 2 * k)
            fl.addWidget(b, 2, 2 * k + 1)
        # (22 Dec 2026) the hinge length by a rule from the member's bars
        from ..engine.nonlinear.hinges import HINGE_LENGTH_RULES
        self.f_rule = QtWidgets.QComboBox()
        for k, v in HINGE_LENGTH_RULES.items():
            self.f_rule.addItem(v, k)
        self.f_rule.setToolTip("From the member's bars (section From the member only): the largest bar, its fy "
                               "(and fu)")
        self.f_lc = QtWidgets.QDoubleSpinBox()
        self.f_lc.setRange(0.01, 1.0)
        self.f_lc.setDecimals(3)
        self.f_lc.setValue(0.5)
        self.f_lc.setToolTip("LC / L: critical section to the point of contraflexure (0.5 double curvature, 1.0 "
                             "cantilever)")
        self.f_fye = QtWidgets.QDoubleSpinBox()
        self.f_fye.setRange(0.5, 2.0)
        self.f_fye.setDecimals(3)
        self.f_fye.setValue(1.0)
        self.f_fye.setToolTip("fye / fy: expected yield of the bars (Eq. 4.30)")
        fl.addWidget(QtWidgets.QLabel("Length rule"), 3, 0)
        fl.addWidget(self.f_rule, 3, 1, 1, 5)
        fl.addWidget(QtWidgets.QLabel("LC/L"), 4, 0)
        fl.addWidget(self.f_lc, 4, 1)
        fl.addWidget(QtWidgets.QLabel("fye/fy"), 4, 2)
        fl.addWidget(self.f_fye, 4, 3)
        self.f_rule.currentIndexChanged.connect(self._rule_shown)
        self.f_rule.currentIndexChanged.connect(self._changed)
        self.f_sec.currentIndexChanged.connect(self._changed)
        for w in [self.f_lp, self.f_lc, self.f_fye] + self.f_acc:
            w.valueChanged.connect(self._changed)
        self._rule_shown()
        cleft.addWidget(fg)
        cleft.addWidget(self._brittle_group())
        cleft.addStretch(1)
        cl.addLayout(cleft, 3)
        self.plot = XYPlot(min_size=(300, 170))
        cl.addWidget(self.plot, 2)
        self.tabs.addTab(curve_page, "Curve")
        # the table's inputs (a standard's table as the source)
        t_page = QtWidgets.QWidget()
        tl = QtWidgets.QVBoxLayout(t_page)
        tl.setContentsMargins(4, 4, 4, 4)
        tl.addWidget(self._table_group())
        tl.addStretch(1)
        self._t_tab = self.tabs.addTab(t_page, "Table")
        right.addWidget(self.tabs, 1)
        self.note = _OneLineLabel()
        self.note.setStyleSheet("color: palette(dark);")
        right.addWidget(self.note)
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
        self._fill(edit)
        if edit is not None:
            for w in self._left_widgets:
                if w is not None:
                    w.setVisible(False)
            self.setWindowTitle(f"Hinge Property Data - {edit}")
        self._sized = False

    def showEvent(self, ev):  # noqa: N802 (Qt)
        super().showEvent(ev)
        if not self._sized:  # (the first show: the compact size, never below what the content needs)
            self._sized = True
            w, h = (860, 470) if self.single is not None else (1100, 500)

            def fit():
                ms = self.minimumSizeHint()
                self.resize(max(w, ms.width()), max(h, ms.height()))
            fit()
            QtCore.QTimer.singleShot(0, fit)  # (after the layout's own first pass)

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
        g = self.tgroup = QtWidgets.QWidget()
        f = QtWidgets.QGridLayout(g)
        f.setContentsMargins(0, 0, 0, 0)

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
        # (21 Dec 2026) EN 1998-3 Annex A
        self.t_detail = check("Detailing for earthquake resistance")
        self.t_detail.setToolTip("Without: (A.1) and (A.3) divided by 1.2 (A.3.2.2(3))")
        self.t_expr = combo((("(A.3) plastic part", "A.3"), ("(A.1) total", "A.1")))
        self.t_expr.setToolTip("NC capacity: (A.3) its plastic part (suits hinges), or (A.1) the total less theta_y")
        self.t_av = spin(-1.0, 1.0, 0, 1.0, "av of (A.10a): 1 when shear cracking precedes flexural yielding "
                                            "(My > Lv VR,c, EN 1992-1-1 6.2.2(1)), else 0; Auto: worked out at each end")
        self.t_av.setSpecialValueText("Auto")
        self.t_lv = spin(0.1, 1.0, 2, 0.05, "Shear span Lv = this x the clear length (0.5: double curvature)")
        self.yield_member = check("Yield force from the member (its bars)")
        self.yield_member.setToolTip("My of each member end it is assigned to, worked out for the analysis "
                                     "(Generated... lists them)")
        self.t_rows = []
        for r, (lab, w) in enumerate((("Member", self.t_member), ("Controlled by", self.t_mode),
                                       ("Component", self.t_primary), ("(rho - rho')/rho_bal", self.t_rho),
                                       ("Stirrups", self.t_conf), ("P/(Ag f'c)", self.t_p), ("rho = Av/(bw s)", self.t_rho_t),
                                       ("V/(bw d sqrt f'c)", self.t_v), ("", self.t_close), ("", self.t_hoops),
                                       ("NC by", self.t_expr), ("av", self.t_av), ("Lv / clear length", self.t_lv),
                                       ("", self.t_detail))):
            lw = QtWidgets.QLabel(lab)
            f.addWidget(lw, r // 2, (r % 2) * 2)
            f.addWidget(w, r // 2, (r % 2) * 2 + 1)
            self.t_rows.append((lw, w))
        f.addWidget(self.yield_member, 7, 0, 1, 4)
        self.t_row = QtWidgets.QLabel("")
        self.t_row.setWordWrap(True)
        f.addWidget(self.t_row, 8, 0, 1, 4)
        return g

    def _table_dict(self) -> dict:
        return {"standard": self.source.currentData(), "member": self.t_member.currentData(),
                "mode": self.t_mode.currentData(), "primary": bool(self.t_primary.currentData()),
                "rho_ratio": self.t_rho.value(), "conforming": bool(self.t_conf.currentData()),
                "v_index": self.t_v.value(), "s_close": self.t_close.isChecked(), "p_ratio": self.t_p.value(),
                "rho_t": self.t_rho_t.value(), "hoops_ok": self.t_hoops.isChecked(),
                "detailing": self.t_detail.isChecked(), "expression": self.t_expr.currentData(),
                "av": self.t_av.value(), "lv_ratio": self.t_lv.value()}

    def _set_table(self, tb: dict):
        t = dict(HD.TABLE_DEFAULTS)
        t.update(tb or {})
        for c, k in ((self.t_member, "member"), (self.t_mode, "mode"), (self.t_primary, "primary"),
                     (self.t_conf, "conforming")):
            i = c.findData(t[k])
            c.setCurrentIndex(max(i, 0))
        for s, k in ((self.t_rho, "rho_ratio"), (self.t_v, "v_index"), (self.t_p, "p_ratio"), (self.t_rho_t, "rho_t"),
                     (self.t_av, "av"), (self.t_lv, "lv_ratio")):
            s.setValue(float(t[k]))
        self.t_close.setChecked(bool(t["s_close"]))
        self.t_hoops.setChecked(bool(t["hoops_ok"]))
        self.t_detail.setChecked(bool(t["detailing"]))
        self.t_expr.setCurrentIndex(max(self.t_expr.findData(t["expression"]), 0))

    def _rule_shown(self, *_):
        """(22 Dec 2026) the typed length or the rule's inputs."""
        r = self.f_rule.currentData() or ""
        self.f_lp.setEnabled(not r)
        self.f_lc.setEnabled(bool(r))
        self.f_fye.setEnabled(r == "PCK2007")

    def _is_table(self) -> bool:
        return self.source.currentData() not in ("user", "auto")

    def _shown(self):
        """Which parts show / are typed, from the source and the behaviour."""
        pmm = self.dof.currentText() == "PMM"
        self.fgroup.setVisible(pmm)
        if pmm:  # (a fiber hinge: no curve, table, scale factors or brittle behaviour)
            for g in (self.tgroup, self.sfgroup, self.dgroup, self.bgroup, self.pmgroup):
                g.setVisible(False)
            self.tabs.setTabVisible(self._t_tab, False)
            self.b_brittle.setEnabled(False)
            self.source.setEnabled(False)
            return
        self.source.setEnabled(True)
        self.sfgroup.setVisible(True)
        on = self._is_table()
        brittle = self.b_brittle.isChecked()
        self.tgroup.setVisible(on)
        self.tabs.setTabVisible(self._t_tab, on)
        self.dgroup.setVisible(not brittle)
        self.bgroup.setVisible(brittle)
        self.b_brittle.setEnabled(not on)
        beam = self.t_member.currentData() == "beam"
        shear = self.t_mode.currentData() == "shear"
        en = on and HD.member_based({"standard": self.source.currentData()})
        show = {self.t_rho: beam and not shear, self.t_conf: beam and not shear, self.t_close: beam and shear,
                self.t_p: not beam, self.t_rho_t: not beam, self.t_hoops: not beam,
                self.t_v: not (beam and shear) and not (not beam and shear)}
        if en:  # (EN 1998-3: flexure; its values from each member)
            show = {w: False for w in show}
            show.update({self.t_p: not beam, self.t_mode: False})
        for w in (self.t_detail, self.t_expr, self.t_av, self.t_lv):
            show[w] = en
        if en and not self.yield_member.isChecked():
            self.yield_member.setChecked(True)
        self.yield_member.setEnabled(not en)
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
        pm_ok = self.dof.currentText() in ("M2", "M3") and not brittle
        self.pmgroup.setVisible(pm_ok)
        # a table hinge's curve is for the row's P/(Ag f'c): no P to type
        self.pm_p.setEnabled(self.pm_on.isChecked() and not on)
        self.pm_p_label.setText("P: the row's" if on else f"P [{self.doc.model.units.label('force')}]")
        self.pm_p_label.setToolTip("The axial force of the curve: the table row's P/(Ag f'c)" if on else
                                   "The axial force the curve is for (compression +)")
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
        v.setContentsMargins(4, 2, 4, 2)
        v.setSpacing(2)
        t = QtWidgets.QTableWidget(4, 2)
        t.verticalHeader().setDefaultSectionSize(22)
        _fit_rows(t)
        t.setVerticalHeaderLabels(list(POINT_NAMES))
        t.setHorizontalHeaderLabels(["Plastic def.", "Force"])
        t.horizontalHeaderItem(0).setToolTip("Plastic deformation / deformation SF")
        t.horizontalHeaderItem(1).setToolTip("Force / force SF")
        t.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        t.horizontalHeader().setMinimumSectionSize(60)
        t.setMinimumWidth(170)
        t.itemChanged.connect(self._changed)
        v.addWidget(t)
        acc = QtWidgets.QHBoxLayout()
        acc.setSpacing(2)
        boxes = []
        for lab in ("IO", "LS", "CP"):
            s = QtWidgets.QDoubleSpinBox()
            s.setRange(0.0, 1e6)
            s.setDecimals(5)
            s.setButtonSymbols(QtWidgets.QAbstractSpinBox.NoButtons)
            s.setToolTip(f"{lab}: plastic deformation / deformation SF")
            _narrow(s, width=62)
            s.valueChanged.connect(self._changed)
            acc.addWidget(QtWidgets.QLabel(lab))
            acc.addWidget(s)
            boxes.append(s)
        v.addLayout(acc)
        return g, t, boxes

    @staticmethod
    def _kind_text(p: HingeProperty) -> str:
        if p.is_pmm:
            return f"Fiber P-M2-M3 · {p.fiber_section or 'from the member'}"
        src = "Auto" if p.generated else (f"{p.table.get('standard', '')} table" if p.table else "User")
        beh = "Brittle" if getattr(p, "behavior", "ductile") == "brittle" else "Ductile"
        pm = " · P-M" if getattr(p, "pm_interaction", False) else ""
        return f"{p.dof} · {beh} · {src}{pm}"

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
            _fit_rows(t)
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
        self.pm_on.setChecked(bool(getattr(p, "pm_interaction", False)))
        self.pm_p.setValue(float(getattr(p, "pm_p_ref", 0.0) or 0.0))
        if p.is_pmm:
            i = self.f_sec.findData(p.fiber_section or "")
            if i < 0 and p.fiber_section:
                self.f_sec.addItem(f"{p.fiber_section} (not defined)", p.fiber_section)
                i = self.f_sec.count() - 1
            self.f_sec.setCurrentIndex(max(i, 0))
            self.f_lp.setValue(float(p.hinge_length or 0.0))
            self.f_rule.setCurrentIndex(max(self.f_rule.findData(getattr(p, "hinge_length_rule", "") or ""), 0))
            self.f_lc.setValue(float(getattr(p, "lc_ratio", 0.5) or 0.5))
            self.f_fye.setValue(float(getattr(p, "fye_ratio", 1.0) or 1.0))
            self._rule_shown()
            for b, v in zip(self.f_acc, p.acceptance or (0.0, 0.0, 0.0)):
                b.setValue(v)
        self._shown()
        if p.table and not HD.member_based(p.table):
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
        if self.dof.currentText() == "PMM":
            acc = tuple(b.value() for b in self.f_acc)
            sec = self.f_sec.currentData() or ""
            new = dict(dof="PMM", fiber_section=sec or None, fiber_from_member=not sec,
                       hinge_length=self.f_lp.value(), hinge_length_rule=(self.f_rule.currentData() or "") if not sec
                       else "", lc_ratio=self.f_lc.value(), fye_ratio=self.f_fye.value(),
                       acceptance=acc if any(acc) else None, acceptance_neg=None,
                       behavior="ductile", table={}, yield_from_member=False, pm_interaction=False, pm_p_ref=0.0)
            changed = any(getattr(p, k) != v for k, v in new.items())
            for k, v in new.items():
                setattr(p, k, v)
            if changed and p.generated and not p.generated.startswith("Edited"):
                p.generated = "Edited from: " + p.generated
            it = self.list.currentItem()
            if it is not None and it.data(QtCore.Qt.UserRole) == self.current:
                it.setText(f"{self.current}   ({self._kind_text(p)})")
            return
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
            if self._is_table() and HD.member_based({"standard": self.source.currentData()}):
                tb = self._table_dict()
                # (EN 1998-3) the curve and limits of each member end, worked out for the analysis
                new.update(points=[(0.0, 1.0), (0.0, 1.0), (0.0, 0.0), (0.0, 0.0)], deformation_sf=1.0,
                           acceptance=None, points_neg=None, acceptance_neg=None, table=tb, point_labels=None,
                           yield_from_member=True)
                if p.generated:
                    p.generated = ""
                self.t_row.setText("EN 1998-3 Annex A: theta_y (A.10a), NC " + ("(A.3)" if tb["expression"] == "A.3"
                                                                                 else "(A.1)")
                                   + ", SD = 3/4 theta_u, DL = theta_y - of each member end (Generated... lists them)")
            elif self._is_table():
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
        pm = (not brittle) and new["dof"] in ("M2", "M3") and self.pm_on.isChecked()
        new.update(pm_interaction=pm, pm_p_ref=self.pm_p.value() if pm else 0.0)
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
        _fit_rows(t)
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
        if p.table and HD.member_based(p.table):
            self.plot.set_data([], message="EN 1998-3 Annex A: the curve of each member end - My of its bars, flat to "
                                           "NC, then lost; DL, SD, NC as IO, LS, CP (Generated... lists them)")
            return
        if p.is_pmm:
            src = p.fiber_section or "the member's section and bars"
            self.plot.set_data([], message=f"Fiber P-M2-M3 hinge ({src}): its moment and rotation follow from the "
                                           "fibers - no curve is typed")
            return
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
        GeneratedHingesDialog(m, self, doc=self.doc).exec()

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
        if self.single is not None:  # (the list window stores the model)
            super().accept()
            return
        props = self.props

        def change(m):
            m.hinge_properties = copy.deepcopy(props)
        self.doc.edit(change)
        super().accept()


class HingeListDialog(QtWidgets.QDialog):
    """(22 Dec 2026, owner: compact as ETABS) Define > Nonlinear Hinges > Frame Hinges: the list of hinge
    properties with Add New / Add Copy / Modify/Show / Delete (ETABS 21's Define Frame/Wall Hinge
    Properties, seen 22 Dec 2026); each property opens in its own window (HingePropertiesDialog with
    ``edit``).  OK puts the list in the model; Cancel leaves the model as it was."""

    def __init__(self, doc, parent=None, selected: Sequence[str] = ()):
        super().__init__(parent)
        self.doc, self.selected = doc, list(selected)
        self.setWindowTitle("Frame Hinges")
        self.resize(520, 380)
        self.props: Dict[str, HingeProperty] = copy.deepcopy(dict(doc.model.hinge_properties))
        lay = QtWidgets.QHBoxLayout(self)
        self.table = QtWidgets.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Name", "DOF", "Kind"])
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(20)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(2, QtWidgets.QHeaderView.Stretch)
        self.table.cellDoubleClicked.connect(lambda *_: self.modify())
        lay.addWidget(self.table, 1)
        col = QtWidgets.QVBoxLayout()
        self.buttons = {}
        for key, text, slot in (("add", "Add New...", self.add), ("copy", "Add Copy...", self.copy),
                                ("modify", "Modify/Show...", self.modify), ("delete", "Delete", self.delete),
                                ("generated", "Generated...", self.show_generated)):
            b = QtWidgets.QPushButton(text)
            b.setAutoDefault(False)
            b.clicked.connect(slot)
            col.addWidget(b)
            self.buttons[key] = b
        self.buttons["generated"].setToolTip("The hinges whose yield force comes from their member: each one's My")
        col.addStretch(1)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel,
                                        QtCore.Qt.Vertical)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        for b in bb.buttons():
            b.setAutoDefault(False)
            b.setDefault(False)
        col.addWidget(bb)
        lay.addLayout(col)
        self._fill()

    def _fill(self, keep: Optional[str] = None):
        names = sorted(self.props)
        t = self.table
        t.setRowCount(len(names))
        for i, n in enumerate(names):
            p = self.props[n]
            kind = HingePropertiesDialog._kind_text(p).split(" · ", 1)[-1]
            for k, v in enumerate((n, p.dof, kind)):
                it = QtWidgets.QTableWidgetItem(v)
                it.setData(QtCore.Qt.UserRole, n)
                t.setItem(i, k, it)
        t.resizeColumnsToContents()
        t.horizontalHeader().setSectionResizeMode(2, QtWidgets.QHeaderView.Stretch)
        if names:
            t.selectRow(names.index(keep) if keep in names else 0)
        for k in ("copy", "modify", "delete"):
            self.buttons[k].setEnabled(bool(names))

    def current(self) -> Optional[str]:
        r = self.table.currentRow()
        it = self.table.item(r, 0) if r >= 0 else None
        return it.data(QtCore.Qt.UserRole) if it is not None else None

    def _edit(self, name) -> bool:
        before = copy.deepcopy(self.props.get(name))
        d = HingePropertiesDialog(self.doc, self, selected=self.selected, edit=name, props=self.props)
        if d.exec() == QtWidgets.QDialog.Accepted:
            return True
        if before is not None:
            self.props[name] = before
        return False

    def _new_name(self, base="H"):
        i = 1
        while f"{base}{i}" in self.props:
            i += 1
        return f"{base}{i}"

    def add(self):
        n = self._new_name()
        tb = dict(HD.TABLE_DEFAULTS)
        vals, _row = HD.table_values(tb)
        self.props[n] = HingeProperty(n, "M3", HD.table_points(vals), force_sf=1.0, deformation_sf=1.0,
                                      acceptance=tuple(vals[3:6]), hysteresis="Takeda", table=tb,
                                      yield_from_member=True)
        if not self._edit(n):
            del self.props[n]
            n = None
        self._fill(n)
        return n

    def copy(self):
        cur = self.current()
        if cur is None:
            return None
        n = self._new_name(cur + "-")
        p = copy.deepcopy(self.props[cur])
        p.name, p.generated = n, ""
        self.props[n] = p
        if not self._edit(n):
            del self.props[n]
            n = cur
        self._fill(n)
        return n

    def modify(self):
        cur = self.current()
        if cur is not None:
            self._edit(cur)
            self._fill(cur)

    def delete(self):
        cur = self.current()
        if cur is None:
            return
        used = [f for f, fr in self.doc.model.frames.items() if any(h.property == cur for h in fr.hinges)]
        if used:
            QtWidgets.QMessageBox.information(self, "Hinges", f"{cur} is assigned to "
                                              f"{', '.join(used[:5])}{' ...' if len(used) > 5 else ''}: "
                                              "remove it there first (Assign > Frame > Hinges).")
            return
        del self.props[cur]
        self._fill()

    def show_generated(self):
        m = copy.deepcopy(self.doc.model)
        m.hinge_properties = copy.deepcopy(self.props)
        for (fr, k), n in getattr(self, "_reassign", {}).items():  # (converted earlier in this window)
            if fr in m.frames and k < len(m.frames[fr].hinges):
                m.frames[fr].hinges[k].property = n
        GeneratedHingesDialog(m, self, doc=self.doc, on_convert=self.convert).exec()

    def convert(self, row) -> Optional[str]:
        """(22 Dec 2026, ETABS's Convert Auto To User Prop) the generated hinge ``row`` (hinge_place.generated)
        as a user property with the values it is built with; that frame's hinge uses it after OK."""
        if not row.get("used"):
            return None
        name = row["name"]
        while name in self.props:
            name += "-U"
        self.props[name] = converted_property(self.doc.model, row, self.props.get(row["property"]), name)
        if not hasattr(self, "_reassign"):
            self._reassign = {}
        self._reassign[(row["frame"], row["index"])] = name
        self._fill(keep=name)
        return name

    def accept(self):
        props = self.props
        moves = dict(getattr(self, "_reassign", {}))

        def change(m):
            m.hinge_properties = copy.deepcopy(props)
            for (fr, k), n in moves.items():
                hs = m.frames[fr].hinges if fr in m.frames else []
                if k < len(hs):
                    hs[k] = FrameHingeAssignment(n, hs[k].relative_distance, getattr(hs[k], "location", "relative"),
                                                 float(getattr(hs[k], "distance", 0.0)))
        self.doc.edit(change)
        super().accept()


def converted_property(model, row, src: Optional[HingeProperty], name: str) -> HingeProperty:
    """A user hinge property holding what generated hinge ``row`` is built with (``row["used"]``: SI): the
    force normalised by the force at B (Force SF), deformations in model units (Deformation SF 1), the
    acceptance criteria absolute; brittle: its maximum force.  Its hysteresis and drops as ``src``; no
    longer from a table, the member or P-M (said in its note)."""
    u = row["used"]
    dof = row["dof"]
    U = model.units
    fq = U.factor("force" if dof in ("P", "V2", "V3") else "moment")
    dq = U.factor("length") if dof in ("P", "V2", "V3") else 1.0
    pos = u["points"]
    neg = u.get("points_neg")
    fb = abs(pos[0][1]) if pos else 0.0
    fbn = abs(neg[0][1]) if neg else fb
    brittle = u.get("brittle")
    kw = {}
    if src is not None:
        for k in ("hysteresis", "drop_after_e", "residual", "rigid_factor", "drop_regularisation", "point_labels",
                  "source_info", "behavior", "lose_at_max"):
            if hasattr(src, k):
                kw[k] = copy.deepcopy(getattr(src, k))
    pts = [(d / dq, f / fb) for d, f in pos] if fb > 0 else [(0.0, 1.0)]
    pts_n = [(d / dq, abs(f) / fbn) for d, f in neg] if (neg and fbn > 0) else None
    if brittle:
        acc = u.get("acceptance")
        acc_n = u.get("acceptance_neg")
        kw.update(behavior="brittle", max_force=brittle["fmax"] / fq, max_force_neg=brittle["fmax_neg"] / fq,
                  lose_at_max=bool(brittle.get("lose")))
    else:
        acc = None if u.get("acceptance") is None else tuple(a / dq for a in u["acceptance"])
        acc_n = None if u.get("acceptance_neg") is None else tuple(a / dq for a in u["acceptance_neg"])
    src_name = src.name if src is not None else row["property"]
    note = (f"Converted from generated hinge {row['name']} ({src_name} at {row['frame']} {row['end']}): the values it "
            "was built with; no longer from a table, the member or P-M")
    kw["source_info"] = {**dict(kw.get("source_info") or {}), "converted_from": note}
    return HingeProperty(name, dof, points=pts, points_neg=pts_n, force_sf=fb / fq, deformation_sf=1.0,
                         force_sf_neg=(fbn / fq) if pts_n else 0.0, acceptance=acc, acceptance_neg=acc_n, **kw)


class GeneratedHingesDialog(QtWidgets.QDialog):
    """The hinges the analysis builds (ETABS's generated hinge properties, named frame + H +
    number - Codex's ETABS 21.1 check, 22 Dec 2026): each one's frame, end, DOF, the property it
    comes from and its source, where it falls, and - read only - the curve, the scale factors and
    the IO / LS / CP it is built with (a hinge from its member: My of that member end).  To change
    one, change its property (Define > Frame Hinges)."""

    COLS = ("Name", "Frame", "End", "DOF", "Property", "Source", "Given", "Rel. clear", "From I")

    def __init__(self, model, parent=None, doc=None, on_convert=None):
        super().__init__(parent)
        self.model, self.doc, self.on_convert = model, doc, on_convert
        self.setWindowTitle("Generated Hinges (read only)")
        self.resize(900, 560)
        du = _du()
        self._lk = du.factor("length") if du else 1.0
        self._lu = du.label("length") if du else model.units.length
        v = QtWidgets.QVBoxLayout(self)
        v.setSpacing(4)
        self.rows = self._rows()
        n_fr = len({r["frame"] for r in self.rows})
        self.head = QtWidgets.QLabel(
            f"{len(self.rows)} hinge(s) on {n_fr} frame(s) - read only: the values the analysis uses. "
            "To change one, change its property (Define > Frame Hinges)." if self.rows else
            "No hinges assigned (or the model cannot be meshed yet).")
        self.head.setWordWrap(True)
        v.addWidget(self.head)
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        cols = list(self.COLS)
        cols[-1] = f"From I ({self._lu})"
        self.table = QtWidgets.QTableWidget(len(self.rows), len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        from ..engine.nonlinear.hinge_place import location_text
        Lf = model.units.factor("length")
        for i, r in enumerate(self.rows):
            prop = model.hinge_properties.get(r["property"])
            src = HingePropertiesDialog._kind_text(prop).split(" · ", 1)[-1] if prop is not None else "?"
            vals = [r["name"], r["frame"], r["end"], r["dof"], r["property"], src,
                    location_text(r, self._lu, self._lk), _num(r["rd"]), _num(r["x"] / Lf * self._lk)]
            for k, x in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(str(x))
                if r.get("error"):
                    it.setForeground(QtGui.QColor(200, 30, 30))
                    it.setToolTip(r["error"])
                self.table.setItem(i, k, it)
        self.table.resizeColumnsToContents()
        split.addWidget(self.table)
        low = QtWidgets.QWidget()
        lh = QtWidgets.QHBoxLayout(low)
        lh.setContentsMargins(0, 0, 0, 0)
        self.detail = QtWidgets.QTableWidget(0, 3)
        self.detail.setHorizontalHeaderLabels(["", "+", "-"])
        self.detail.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.detail.verticalHeader().setVisible(False)
        self.detail.setMinimumWidth(300)
        lh.addWidget(self.detail)
        self.plot = XYPlot(min_size=(320, 190))
        lh.addWidget(self.plot, 1)
        split.addWidget(low)
        split.setSizes([260, 230])
        v.addWidget(split, 1)
        self.note = _OneLineLabel("")
        v.addWidget(self.note)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        # (22 Dec 2026, ETABS's Convert Auto To User Prop) the hinge picked as a user property (applies on the
        # list's OK); shown only when opened from Define > Frame Hinges
        self.convert_btn = bb.addButton("Convert to User Prop", QtWidgets.QDialogButtonBox.ActionRole)
        self.convert_btn.setAutoDefault(False)
        self.convert_btn.setToolTip("A user hinge property with the values this hinge is built with; this frame's "
                                    "hinge uses it after the list's OK")
        self.convert_btn.setVisible(on_convert is not None)
        self.convert_btn.clicked.connect(self.convert)
        bb.rejected.connect(self.reject)
        bb.accepted.connect(self.accept)
        v.addWidget(bb)
        self.table.itemSelectionChanged.connect(self._show)
        if self.rows:
            self.table.selectRow(0)
        else:
            self._show()

    def convert(self) -> Optional[str]:
        i = self.table.currentRow()
        if self.on_convert is None or i < 0 or i >= len(self.rows) or not self.rows[i].get("used"):
            return None
        name = self.on_convert(self.rows[i])
        if name:
            self.note.setText(f"{self.rows[i]['name']} -> user property {name} (on OK of the list)")
        return name

    def _rows(self) -> List[dict]:
        from ..engine.nonlinear.hinge_place import generated
        doc = self.doc
        try:
            res = getattr(doc, "results", None) if doc is not None else None
            if res is not None and getattr(res, "engine", None) is not None:
                am, asm = res.am, res.engine.asm
            else:
                am = doc.analysis_mesh() if doc is not None else None
                if am is None:
                    from ..mesh.mesher import build_analysis_model
                    am = build_analysis_model(self.model)
                from ..engine.solvers import Engine
                asm = Engine(self.model, am).asm
            return generated(self.model, am, asm)
        except Exception:  # (an incomplete model: no list)
            return []

    def _units(self, dof):
        du = _du()
        fq = "force" if dof in ("P", "V2", "V3") else "moment"
        mf = self.model.units.factor(fq)
        fk = (du.factor(fq) if du else 1.0) / mf  # SI -> shown
        fu = du.label(fq) if du else self.model.units.label(fq)
        if dof in ("M2", "M3", "T"):
            return 1.0, "rad", fk, fu
        lf = self.model.units.factor("length")
        return self._lk / lf, self._lu, fk, fu

    def _show(self):
        i = self.table.currentRow()
        t = self.detail
        if i < 0 or i >= len(self.rows):
            t.setRowCount(0)
            self.plot.set_data([], message="Pick a hinge")
            self.note.setText("")
            return
        r = self.rows[i]
        u = r.get("used")
        self.convert_btn.setEnabled(u is not None)
        if u is None:
            t.setRowCount(0)
            msg = r.get("error") or r.get("note") or "no curve"
            self.plot.set_data([], message=msg)
            self.note.setText(msg)
            return
        dk, du_, fk, fu = self._units(r["dof"])
        pos = u["points"]
        neg = u["points_neg"] or pos
        acc, acc_n = u["acceptance"], u["acceptance_neg"] or u["acceptance"]
        sfd = u.get("def_sf") or None
        sfd_n = u.get("def_sf_neg") or sfd
        brittle = bool(u.get("brittle"))
        lines = [(f"Force SF ({fu})", u.get("force_sf"), u.get("force_sf_neg"), fk),
                 (f"Deformation SF ({du_})", sfd, sfd_n, dk),
                 (f"Yield force B ({fu})", pos[0][1] if pos else None, neg[0][1] if neg else None, fk)]
        names = ("DL", "SD", "NC") if is_en_hinge(self.model, r["property"]) else ("IO", "LS", "CP")
        for k, lab in enumerate(names):
            a = acc[k] if acc else None
            b = acc_n[k] if acc_n else None
            if brittle:
                lines.append((f"{lab} (force / max)", a, b, 1.0))
                continue
            lines.append((f"{lab} plastic ({du_})", a, b, dk))
            if sfd and a is not None:
                lines.append((f"{lab} / SF", a / sfd, (b / sfd_n) if (b is not None and sfd_n) else None, 1.0))
        t.setRowCount(len(lines))
        for k, (lab, a, b, scale) in enumerate(lines):
            for c, x in enumerate((lab, a, b)):
                txt = lab if c == 0 else ("" if x is None else _num(x * scale))
                t.setItem(k, c, QtWidgets.QTableWidgetItem(txt))
        t.resizeColumnsToContents()
        xs = [0.0] + [p[0] * dk for p in pos]
        ys = [0.0] + [p[1] * fk for p in pos]
        series = [(xs, ys, QtGui.QColor(30, 90, 200), "+")]
        if u["points_neg"]:
            series.append(([0.0] + [-p[0] * dk for p in neg], [0.0] + [-abs(p[1]) * fk for p in neg],
                           QtGui.QColor(200, 90, 30), "-"))
        marks = []
        if acc and not brittle:
            for lab, a in zip(names, acc):
                marks.append((a * dk, _interp(xs, ys, a * dk), lab, QtGui.QColor(40, 150, 60)))
        fw, dw = _DOF_WORDS.get(r["dof"], ("Force", "Deformation"))
        self.plot.set_data(series, f"Plastic {dw.lower()} ({du_})", f"{fw} ({fu})", marks,
                           title=f"{r['name']} = {r['property']} at {r['frame']} {r['end']} ({r['dof']})")
        self.note.setText(f"{r['name']}: {r['frame']} end {r['end']}, {r['dof']}, from {r['property']} - read only"
                          + (" · brittle: IO/LS/CP as force / maximum force" if brittle else ""))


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
    """Assign > Frame > Hinges: pick a hinge property and where it goes on the frames picked -
    both ends, the start, the end, or At a place given (as ETABS 21.1, Codex's check 22 Dec 2026)
    relative to the clear length or as a distance from the I- or J-end offset face - Add; the
    list is what every frame picked gets.  The Check tab shows, before OK, the hinges each frame
    will have: its generated name (frame + H + number), where it falls (relative and from the I
    joint, with the unit) and any place beyond the frame's clear length (refused on OK)."""

    WHERE = (("Both ends", "both"), ("Start (I)", "i"), ("End (J)", "j"), ("At", "at"))
    LOCATIONS = (("Relative to clear length", "relative"), ("Distance from I-end offset", "from_i"),
                 ("Distance from J-end offset", "from_j"))

    def __init__(self, doc, frames: Sequence[str], parent=None):
        super().__init__(parent)
        self.doc, self.frames = doc, [f for f in frames if f in doc.model.frames]
        self.setWindowTitle("Frame Hinges")
        self.resize(560, 420)
        du = _du()
        self._lk = du.factor("length") if du else 1.0  # model length -> shown
        self._lu = du.label("length") if du else doc.model.units.length
        v = QtWidgets.QVBoxLayout(self)
        v.setSpacing(4)
        names = ", ".join(self.frames[:6]) + (" ..." if len(self.frames) > 6 else "")
        self.frames_label = QtWidgets.QLabel(f"Frames: {names} ({len(self.frames)})")
        v.addWidget(self.frames_label)
        self.sketch = MemberSketch()
        self.sketch.setMaximumHeight(92)
        v.addWidget(self.sketch)

        f = QtWidgets.QGridLayout()
        f.setVerticalSpacing(3)
        f.addWidget(QtWidgets.QLabel("Property"), 0, 0)
        self.prop = QtWidgets.QComboBox()
        f.addWidget(self.prop, 0, 1, 1, 4)
        self.define_btn = QtWidgets.QPushButton("Define...")
        self.define_btn.setAutoDefault(False)
        self.define_btn.clicked.connect(self.define)
        f.addWidget(self.define_btn, 0, 5)
        f.addWidget(QtWidgets.QLabel("Where"), 1, 0)
        self.where = QtWidgets.QButtonGroup(self)
        self.where_btns = []
        for k, (text, key) in enumerate(self.WHERE):
            b = QtWidgets.QRadioButton(text)
            b.setProperty("where", key)
            self.where.addButton(b, k)
            self.where_btns.append(b)
            f.addWidget(b, 1, 1 + k)
        self.where.button(0).setChecked(True)
        self.loc = QtWidgets.QComboBox()
        for text, key in self.LOCATIONS:
            self.loc.addItem(text, key)
        self.loc.setToolTip("Clear length: between the end offsets (0 = the face at I, 1 = at J)")
        f.addWidget(self.loc, 2, 1, 1, 3)
        self.at = QtWidgets.QDoubleSpinBox()
        self.at.setDecimals(4)
        self.at.setMaximumWidth(110)
        f.addWidget(self.at, 2, 4)
        self.add_btn = QtWidgets.QPushButton("Add")
        self.add_btn.setAutoDefault(False)
        self.add_btn.clicked.connect(self.add)
        f.addWidget(self.add_btn, 2, 5)
        self.empty = QtWidgets.QLabel("No hinge properties yet: Define... (or Assign > Frame > Auto Hinges).")
        self.empty.setWordWrap(True)
        f.addWidget(self.empty, 3, 0, 1, 6)
        v.addLayout(f)
        self.where.idToggled.connect(lambda *_: self._at_state())
        self.loc.currentIndexChanged.connect(lambda *_: self._loc_changed())

        lr = QtWidgets.QHBoxLayout()
        self.tabs = QtWidgets.QTabWidget()
        self.list = QtWidgets.QTreeWidget()
        self.list.setRootIsDecorated(False)
        self.list.setHeaderLabels(["Where", "Property", "DOF"])
        self.list.setToolTip("The hinges every frame picked gets")
        self.list.currentItemChanged.connect(lambda *_: self._draw())
        self.tabs.addTab(self.list, "Hinges")
        self.check = QtWidgets.QTableWidget(0, 7)
        self.check.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.check.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.check.verticalHeader().setVisible(False)
        self.check.setHorizontalHeaderLabels(["Frame", "Name", "Property", "Given", "Rel. clear",
                                              f"From I ({self._lu})", f"Clear L ({self._lu})"])
        self.check.setToolTip("What OK gives each frame: generated name, where the hinge falls (from the I joint) "
                              "and the clear length")
        self.tabs.addTab(self.check, "Check")
        lr.addWidget(self.tabs, 1)
        row = QtWidgets.QVBoxLayout()
        self.remove_btns = []
        for text, slot in (("Remove", self.remove), ("Remove all", self.clear)):
            b = QtWidgets.QPushButton(text)
            b.setAutoDefault(False)
            b.clicked.connect(slot)
            row.addWidget(b)
            self.remove_btns.append(b)
        row.addStretch(1)
        lr.addLayout(row)
        v.addLayout(lr, 1)
        self.count = QtWidgets.QLabel("")
        v.addWidget(self.count)
        self.replace = QtWidgets.QCheckBox("Replace the frames' current hinges")
        v.addWidget(self.replace)
        self.bb = bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        # (22 Dec 2026) Tab goes through the window in the order it is read
        chain = [self.prop, self.define_btn, *self.where_btns, self.loc, self.at, self.add_btn, self.tabs, self.list,
                 *self.remove_btns, self.replace, bb.button(QtWidgets.QDialogButtonBox.Ok),
                 bb.button(QtWidgets.QDialogButtonBox.Cancel)]
        for a, b in zip(chain, chain[1:]):
            QtWidgets.QWidget.setTabOrder(a, b)

        self.items: List[FrameHingeAssignment] = []
        first = doc.model.frames[self.frames[0]].hinges if self.frames else []
        same = all([self._spec(h) for h in doc.model.frames[fr].hinges] == [self._spec(h) for h in first]
                   for fr in self.frames)
        if same:
            # the list is what they have: OK replaces it with the list as edited
            self.items = [self._copy(h) for h in first]
            self.replace.setChecked(True)
            self.replace.setVisible(False)
        else:
            self.replace.setText("The frames have different hinges: replace them (else the list is added)")
        self.replace.toggled.connect(lambda *_: self._check())
        self._loc_changed()
        self._at_state()
        self._props()
        self._fill()

    # ---- helpers
    @staticmethod
    def _spec(h):
        loc = getattr(h, "location", "relative") or "relative"
        return (h.property, loc, round(h.relative_distance, 6) if loc == "relative"
                else round(float(getattr(h, "distance", 0.0)), 9))

    @staticmethod
    def _copy(h) -> FrameHingeAssignment:
        return FrameHingeAssignment(h.property, h.relative_distance, getattr(h, "location", "relative") or "relative",
                                    float(getattr(h, "distance", 0.0)))

    def _where(self) -> str:
        b = self.where.checkedButton()
        return b.property("where") if b else "both"

    def _at_state(self):
        on = self._where() == "at"
        self.loc.setEnabled(on)
        self.at.setEnabled(on)

    def _loc_changed(self):
        key = self.loc.currentData()
        self.at.blockSignals(True)
        if key == "relative":
            self.at.setRange(0.0, 1.0)
            self.at.setSingleStep(0.05)
            self.at.setSuffix("")
            self.at.setValue(0.5)
            self.at.setToolTip("0 = the face at I, 1 = the face at J")
        else:
            self.at.setRange(0.0, 1e6)
            self.at.setSingleStep(0.1)
            self.at.setSuffix(f" {self._lu}")
            self.at.setValue(0.0)
            self.at.setToolTip(f"Distance from the {'I' if key == 'from_i' else 'J'}-end offset face, in {self._lu}")
        self.at.blockSignals(False)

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

    def _where_text(self, h) -> str:
        from ..engine.nonlinear.hinge_place import location_text
        return location_text(h, self._lu, self._lk)

    def _sort_key(self, h):
        loc = getattr(h, "location", "relative")
        place = h.relative_distance if loc == "relative" else (0.0 if loc == "from_i" else 1.0)
        return (place, loc, float(getattr(h, "distance", 0.0)) * (1 if loc == "from_i" else -1), h.property)

    def _fill(self):
        self.items.sort(key=self._sort_key)
        self.list.clear()
        hp = self.doc.model.hinge_properties
        for h in self.items:
            dof = getattr(hp.get(h.property), "dof", "") if h.property in hp else "?"
            self.list.addTopLevelItem(QtWidgets.QTreeWidgetItem([self._where_text(h), h.property, dof]))
        self._draw()
        self._check()

    def _draw(self):
        it = self.list.currentItem()
        sel = self.list.indexOfTopLevelItem(it) if it is not None else None
        pts = []
        for h in self.items:  # (the sketch: a distance from an end drawn near that end)
            loc = getattr(h, "location", "relative")
            pts.append((h.relative_distance if loc == "relative" else 0.08 if loc == "from_i" else 0.92,
                        h.property))
        self.sketch.set_hinges(pts, sel)

    def final(self, frame: str) -> List[FrameHingeAssignment]:
        """The hinges ``frame`` has after OK."""
        rows = [self._copy(h) for h in self.items]
        if self.replace.isChecked():
            return rows
        old = [self._copy(h) for h in self.doc.model.frames[frame].hinges]
        return old + [h for h in rows if self._spec(h) not in {self._spec(o) for o in old}]

    def placed(self) -> List[dict]:
        """Every hinge of every frame after OK, where it falls (hinge_place.targets); [] when the
        model cannot be meshed yet."""
        from ..engine.nonlinear.hinge_place import targets
        am = self.doc.analysis_mesh() if hasattr(self.doc, "analysis_mesh") else None
        if am is None:
            return []
        out = []
        for fr in self.frames:
            out += targets(self.doc.model, am, fr, self.final(fr))
        return out

    def _check(self):
        rows = self.placed()
        n_new = len(self.items)
        t = self.check
        t.setRowCount(len(rows))
        Lf = self.doc.model.units.factor("length")
        bad = 0
        for i, r in enumerate(rows):
            vals = [r["frame"], r["name"], r["property"], self._where_text(r), _num(r["rd"]),
                    _num(r["x"] / Lf * self._lk), _num(r["clear"] / Lf * self._lk)]
            for k, x in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(str(x))
                if r["problem"]:
                    it.setForeground(QtGui.QColor(200, 30, 30))
                    it.setToolTip(r["problem"])
                t.setItem(i, k, it)
            bad += bool(r["problem"])
        t.resizeColumnsToContents()
        n_fr = len(self.frames)
        if rows:
            txt = f"OK gives {n_fr} frame(s) {len(rows)} hinge(s) in all"
        elif self.frames and self.items:
            txt = f"OK gives {n_fr} frame(s) the {n_new} hinge(s) of the list (places shown once the model meshes)"
        else:
            txt = f"{n_fr} frame(s); no hinges"
        if bad:
            txt += f" - {bad} beyond the clear length (red)"
        self.count.setText(txt)
        self.tabs.setTabText(1, f"Check ({len(rows)})")

    # ---- actions
    def add(self):
        p = self.prop.currentText()
        if not p:
            return
        w = self._where()
        if w == "at":
            key = self.loc.currentData()
            if key == "relative":
                new = [FrameHingeAssignment(p, round(self.at.value(), 4))]
            else:
                new = [FrameHingeAssignment(p, 0.0 if key == "from_i" else 1.0, key, self.at.value() / self._lk)]
        else:
            new = [FrameHingeAssignment(p, rd) for rd in {"both": [0.0, 1.0], "i": [0.0], "j": [1.0]}[w]]
        have = {self._spec(h) for h in self.items}
        for h in new:
            if self._spec(h) not in have:
                self.items.append(h)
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
        HingeListDialog(self.doc, self, selected=self.frames).exec()
        new = sorted(set(self.doc.model.hinge_properties) - before)
        self._props(new[0] if new else "")
        self.items = [h for h in self.items if h.property in self.doc.model.hinge_properties]
        self._fill()

    def rows(self):
        return [self._copy(h) for h in self.items]

    def accept(self):
        placed = self.placed()
        bad = [r for r in placed if r["problem"]]
        if bad:
            QtWidgets.QMessageBox.warning(
                self, "Frame Hinges", "Beyond the clear length of the frame:\n" + "\n".join(
                    f"{r['frame']} {r['name']}: {self._where_text(r)} (clear length "
                    f"{_num(r['clear'] / self.doc.model.units.factor('length') * self._lk)} {self._lu})"
                    for r in bad[:12]))
            self.tabs.setCurrentIndex(1)
            return
        rd_of = {(r["frame"], r["index"]): r["rd"] for r in placed}
        per = {}
        for fr in self.frames:
            hs = self.final(fr)
            for k, h in enumerate(hs):  # (a distance from an end: the place it gives on this frame, kept)
                if h.location != "relative" and (fr, k) in rd_of:
                    h.relative_distance = round(rd_of[(fr, k)], 6)
            per[fr] = hs

        def change(m):
            for fr, hs in per.items():
                m.frames[fr].hinges = [self._copy(h) for h in hs]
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
        self.selected = [f for f in selected if f in m.frames and m.frames[f].type in ("Beam", "Column", "Brace")]
        self.setWindowTitle("Auto Hinges")
        self.report = None
        v = QtWidgets.QVBoxLayout(self)
        g1 = QtWidgets.QGroupBox("Hinges")
        f1 = QtWidgets.QFormLayout(g1)
        # (21 Dec 2026) the standard of the hinges
        self.standard = QtWidgets.QComboBox()
        self.standard.addItem("DPT 1303-57 (Tables 7.3-1, 7.3-2)", HD.SOURCE)
        self.standard.addItem("EN 1998-3 (Annex A)", "EN 1998-3")
        self.standard.addItem("ASCE 41-06 (Tables 6-7, 6-8)", "ASCE 41-06")
        self.standard.addItem("ASCE 41-13 (Tables 9-6, 10-7, 10-8)", "ASCE 41-13")
        self.standard.addItem("ASCE 41-17 (Tables 9-7.1, 10-7 to 10-9)", "ASCE 41-17")
        self.asce_detail = QtWidgets.QComboBox()
        self.asce_detail.addItem("ACI 318 seismic, 135-degree hooks", "135")
        self.asce_detail.addItem("Closed hoops, 90-degree hooks", "90")
        self.asce_detail.addItem("Other (lap-spliced ...)", "other")
        self.asce_detail.setToolTip("ASCE 41-13 Table 10-11: the columns' transverse reinforcement details; "
                                    "ASCE 41-17: ties anchored in the core (135-degree hooks) or not")
        # (22 Dec 2026) steel members: Fye / fy (Table 9-3) and K of PCL (41-13)
        self.st_f = QtWidgets.QDoubleSpinBox()
        self.st_f.setRange(1.0, 1.5)
        self.st_f.setDecimals(2)
        self.st_f.setSingleStep(0.05)
        self.st_f.setValue(1.10)
        self.st_f.setToolTip("Steel Fye / fy (ASCE 41 Table 9-3: 1.10 for a material not listed; 1.05 or 1.10 "
                             "for listed ASTM grades)")
        self.st_k = QtWidgets.QDoubleSpinBox()
        self.st_k.setRange(0.5, 3.0)
        self.st_k.setDecimals(2)
        self.st_k.setValue(1.0)
        self.st_k.setToolTip("K of the columns' PCL (ASCE 41-13: AISC 360-10 E3, KL = K x joint-to-joint length)")
        # (23 Dec 2026) 41-17: web stiffeners of members shorter than 2.6 MCE/VCE (Table 9-7.2 link rows, note h)
        self.st_stiff = QtWidgets.QSpinBox()
        self.st_stiff.setRange(0, 3)
        self.st_stiff.setValue(0)
        self.st_stiff.setToolTip("Web stiffeners of short members (ASCE 41-17 Table 9-7.2 note h: 3 or more as "
                                 "tabulated, none / 2)")
        self.en_expr = QtWidgets.QComboBox()
        self.en_expr.addItem("(A.3) plastic part", "A.3")
        self.en_expr.addItem("(A.1) total less theta_y", "A.1")
        self.en_detail = QtWidgets.QCheckBox("Detailing for earthquake resistance (else / 1.2, A.3.2.2(3))")
        self.en_detail.setChecked(bool(getattr(m.design.concrete_frame, "seismic", False)))
        self.en_av = QtWidgets.QDoubleSpinBox()
        self.en_av.setRange(-1.0, 1.0)
        self.en_av.setSpecialValueText("Auto")
        self.en_av.setDecimals(0)
        self.en_av.setValue(1.0)
        self.en_av.setToolTip("av of (A.10a): 1 when shear cracking precedes flexural yielding (My > Lv VR,c, EN "
                              "1992-1-1 6.2.2(1)), else 0; Auto: worked out at each member end")
        self.en_lv = QtWidgets.QDoubleSpinBox()
        self.en_lv.setRange(0.1, 1.0)
        self.en_lv.setDecimals(2)
        self.en_lv.setValue(0.5)
        self.en_lv.setToolTip("Shear span Lv = this x the clear length")
        self.which = QtWidgets.QComboBox()
        n_all = sum(1 for fr in m.frames.values() if fr.type in ("Beam", "Column", "Brace"))
        if self.selected:
            self.which.addItem(f"Selected members ({len(self.selected)})", "sel")
        self.which.addItem(f"All beams, columns, braces ({n_all})", "all")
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
            s.setToolTip("Strength used / specified (DPT: expected; EN 1998-3: mean / confidence factor)")
        self.replace = QtWidgets.QCheckBox("Replace their hinges")
        self.replace.setChecked(True)
        self.pm_cols = QtWidgets.QCheckBox("Columns: My follows the axial force (P-M)")
        self.pm_cols.setChecked(True)
        self.pm_cols.setToolTip("While pushed, each column hinge's moment follows Mn(P) of its section and bars "
                                "(the acceptance criteria stay those of the gravity P)")
        f1.addRow("Standard", self.standard)
        f1.addRow("Frames", self.which)
        f1.addRow("Members", self.member)
        self.en_rows = []
        for lab, w in (("NC by", self.en_expr), ("", self.en_detail), ("av (A.10a)", self.en_av),
                       ("Lv / clear length", self.en_lv)):
            f1.addRow(lab, w)
            self.en_rows.append((f1.labelForField(w), w))
        f1.addRow("Column hoops", self.asce_detail)
        self.asce_rows = [(f1.labelForField(self.asce_detail), self.asce_detail)]
        srow = QtWidgets.QHBoxLayout()
        srow.addWidget(self.st_f)
        self.st_k_lab = QtWidgets.QLabel("K")
        srow.addWidget(self.st_k_lab)
        srow.addWidget(self.st_k)
        self.st_stiff_lab = QtWidgets.QLabel("Stiffeners")
        srow.addWidget(self.st_stiff_lab)
        srow.addWidget(self.st_stiff)
        self.st_box = QtWidgets.QWidget()
        self.st_box.setLayout(srow)
        srow.setContentsMargins(0, 0, 0, 0)
        f1.addRow("Steel: Fye/fy", self.st_box)
        self.steel_rows = [(f1.labelForField(self.st_box), self.st_box)]
        self.standard.currentIndexChanged.connect(self._standard_changed)
        fr = QtWidgets.QHBoxLayout()
        fr.addWidget(self.fy_f)
        fr.addWidget(QtWidgets.QLabel("f'c"))
        fr.addWidget(self.fc_f)
        f1.addRow("Factors: fy", fr)
        f1.addRow(self.replace)
        f1.addRow(self.pm_cols)
        # (22 Dec 2026) steel braces and BRBs (ASCE 41-13 Table 9-7 / 41-17 Table 9-8): their options apart
        self.brace_opts = {"brace_k": 1.0, "brace_f26": True, "brace_tension_only": False, "brace_ry": 1.0,
                           "brb": False, "brb_beta": 0.0, "brb_omega": 0.0, "brb_tested": False,
                           "brace_stitch_a": 0.0, "brace_connectors": "welded", "brace_stitches_ok": True,
                           "brace_angle_leg": "long"}
        self.brace_btn = QtWidgets.QPushButton("Braces...")
        self.brace_btn.setAutoDefault(False)
        self.brace_btn.setToolTip("Steel braces and BRBs (ASCE 41-13 / 41-17): KL, connections, BRB beta and omega")
        self.brace_btn.clicked.connect(self.edit_braces)
        f1.addRow(self.brace_btn)
        # (22 Dec 2026, owner: compact) the hinges and the cases side by side
        cols = QtWidgets.QHBoxLayout()
        cols.addWidget(g1, 1)
        v.addLayout(cols)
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
        self.th_scale.setToolTip("The function in g: its values times this (the case's scale: this x g)")
        # (21 Dec 2026, QA H02) the control joint, shown before the cases are made, and chosen
        self.control = QtWidgets.QComboBox()
        self.control.setEditable(True)
        self.control_info = QtWidgets.QLabel("")
        self.control_info.setWordWrap(True)
        self._fill_control()
        self.g2.setToolTip("Gravity first (DPT 1303-57 5.2.8: 1.1 (D + 0.25 L); ASCE 41-17 Eq. 7-3: D + 0.25 L), "
                           "then the pushes from it")
        f2.addRow("Control joint", self.control)
        f2.addRow(self.control_info)
        f2.addRow("Push", drow)
        tr = QtWidgets.QHBoxLayout()
        tr.addWidget(self.drift)
        tr.addWidget(QtWidgets.QLabel("Steps"))
        tr.addWidget(self.steps)
        f2.addRow("To", tr)
        hr = QtWidgets.QHBoxLayout()
        hr.addWidget(self.fn, 1)
        hr.addWidget(QtWidgets.QLabel("x"))
        hr.addWidget(self.th_scale)
        hr.addWidget(QtWidgets.QLabel("g"))
        f2.addRow("Time history", hr)
        cols.addWidget(self.g2, 1)
        self.info = _OneLineLabel("")
        v.addWidget(self.info)
        self._standard_changed()
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Cancel)
        self.go = bb.addButton("Create", QtWidgets.QDialogButtonBox.AcceptRole)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

    def _standard_changed(self, *_):
        std = str(self.standard.currentData())
        en = std.startswith("EN")
        for lab, w in self.en_rows:
            w.setVisible(en)
            if lab is not None:
                lab.setVisible(en)
        for lab, w in getattr(self, "asce_rows", []):
            w.setVisible(std in ("ASCE 41-13", "ASCE 41-17"))
            if lab is not None:
                lab.setVisible(std in ("ASCE 41-13", "ASCE 41-17"))
        for lab, w in getattr(self, "steel_rows", []):
            w.setVisible(std in ("ASCE 41-13", "ASCE 41-17"))
            if lab is not None:
                lab.setVisible(std in ("ASCE 41-13", "ASCE 41-17"))
        if hasattr(self, "st_k"):
            self.st_k.setVisible(std == "ASCE 41-13")
            self.st_k_lab.setVisible(std == "ASCE 41-13")
            self.st_stiff.setVisible(std == "ASCE 41-17")
            self.st_stiff_lab.setVisible(std == "ASCE 41-17")
        if std.startswith("ASCE"):
            cols = {"ASCE 41-06": "Table 6-8", "ASCE 41-13": "Tables 10-8 and 10-11 (Vp/Vo, hoop details)",
                    "ASCE 41-17": "Table 10-8 (10-9 circular with spirals; VyE/VCol0E)"}[std]
            steel = {"ASCE 41-13": "; steel I beams and columns: Table 9-6 (PCL by AISC 360-10 Chapter E)",
                     "ASCE 41-17": "; steel I beams and columns: Table 9-7.1 (with Errata 1), short ones Table "
                                   "9-7.2 link rows"}.get(std, "")
            self.info.setText(
                f"{std}: beams {'Table 6-7' if std.endswith('06') else 'Table 10-7'}, columns {cols}, from the "
                "bars given in the model; factors: expected / lower-bound strength (Table "
                f"{'6-4' if std.endswith('06') else '10-1'}: f'c 1.50, fy 1.25){steel}; the gravity forces from a "
                f"linear analysis of QG{' (Eq. 7-3)' if std == 'ASCE 41-17' else ''}.")
            return
        self.info.setText(
            "EN 1998-3 Annex A from the bars, ties and shear span of each member end: theta_y (A.10a), NC, SD = 3/4 "
            "theta_u, DL = theta_y (kept as IO, LS, CP, named DL, SD, NC); the strengths times the factors (mean / confidence factor); "
            "the gravity forces from a linear analysis of QG." if en else
            "Beams: Table 7.3-1, columns: Table 7.3-2 of DPT 1303-57, from the bars given in the model; the gravity "
            "forces from a linear analysis of QG.")

    def _fill_control(self):
        """The roof joints, the one DPT 1303-57 5.3.3.2.3 suggests first; an existing push's
        control joint kept (never changed without being shown)."""
        HD, m = self.HD, self.doc.model
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            info = HD.control_point_info(m)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        top, _z = HD._roof_joints(m)
        names = [p.name for p in top]
        sugg = info["name"] if info else ""
        cur = next((getattr(c, "monitored_point", None) for n, c in m.load_cases.items()
                    if n.startswith("PUSH") and getattr(c, "monitored_point", None) in m.points), None)
        self.control.clear()
        if sugg:
            self.control.addItem(sugg)
        for n in names:
            if n != sugg:
                self.control.addItem(n)
        if cur and self.control.findText(cur) < 0:
            self.control.addItem(cur)
        self.control.setCurrentText(cur or sugg)
        if info:
            lu = m.units.length
            txt = (f"Suggested {sugg} ({info['x']:.4g}, {info['y']:.4g}, {info['z']:.4g} {lu}): nearest the "
                   f"{info['how']} at ({info['cx']:.4g}, {info['cy']:.4g}) (5.3.3.2.3).")
            if info["tied"]:
                txt += " As near: " + ", ".join(info["tied"]) + " (the smallest x, then y, is taken)."
            if cur and cur != sugg:
                txt += f" The existing pushes use {cur}: kept."
            txt += " With a penthouse, choose a joint of the main roof."
            self.control_info.setText(txt)
        else:
            self.control_info.setText("No roof joint: the model has no frames.")

    def edit_braces(self):
        """The steel braces' options (a small form; kept for this window)."""
        d = QtWidgets.QDialog(self)
        d.setWindowTitle("Braces (ASCE 41 steel)")
        f = QtWidgets.QFormLayout(d)
        o = self.brace_opts
        k = QtWidgets.QDoubleSpinBox()
        k.setRange(0.3, 2.0)
        k.setDecimals(2)
        k.setValue(o["brace_k"])
        k.setToolTip("KL / frame length (9.5.2.3.2: 0.5 crossing braces on a common gusset; end-to-end length "
                     "with gussets; 0.7 work point to work point with FR welded ends)")
        f26 = QtWidgets.QCheckBox("Connections to AISC 341 F2.6")
        f26.setChecked(o["brace_f26"])
        to = QtWidgets.QCheckBox("Tension-only bracing")
        to.setChecked(o["brace_tension_only"])
        ry = QtWidgets.QDoubleSpinBox()
        ry.setRange(1.0, 2.0)
        ry.setDecimals(2)
        ry.setValue(o["brace_ry"])
        ry.setToolTip("Ry of AISC 341 Table A3.1 (41-17 compactness limits; BRB Fye = Ry Fy)")
        is_brb = QtWidgets.QCheckBox("Buckling-restrained braces (BRB)")
        is_brb.setChecked(o["brb"])
        beta, omega = QtWidgets.QDoubleSpinBox(), QtWidgets.QDoubleSpinBox()
        for w, key in ((beta, "brb_beta"), (omega, "brb_omega")):
            w.setRange(0.0, 3.0)
            w.setDecimals(3)
            w.setValue(o[key])
            w.setToolTip("From the BRB qualification tests (AISC 341 K3); 0 = not given (no hinge made)")
        tested = QtWidgets.QCheckBox("Tested to 9.5.4.4.3 (else x 0.7)")
        tested.setChecked(o["brb_tested"])
        # (23 Dec 2026) double angles (AISC 360 E6, ASCE 41 note c) and single angles (AISC 360 E5)
        L_lab = self.doc.model.units.label("length")
        stitch = QtWidgets.QDoubleSpinBox()
        stitch.setRange(0.0, 1e6)
        stitch.setDecimals(4)
        stitch.setValue(o["brace_stitch_a"])
        stitch.setToolTip("Distance between the stitches of double angles (AISC 360 E6); 0 = not given")
        conn = QtWidgets.QComboBox()
        conn.addItem("Welded / pretensioned", "welded")
        conn.addItem("Snug-tight bolts", "snug")
        conn.setCurrentIndex(0 if o["brace_connectors"] == "welded" else 1)
        f25 = QtWidgets.QCheckBox("Stitches to AISC 341 F2.5b")
        f25.setChecked(o["brace_stitches_ok"])
        leg = QtWidgets.QComboBox()
        leg.addItem("Longer leg", "long")
        leg.addItem("Shorter leg", "short")
        leg.setCurrentIndex(0 if o["brace_angle_leg"] == "long" else 1)
        f.addRow("KL / L", k)
        f.addRow(f26)
        f.addRow(to)
        f.addRow("Ry", ry)
        f.addRow(f"Stitch spacing, 2L / 2C ({L_lab})", stitch)
        f.addRow("Stitches, 2L / 2C", conn)
        f.addRow(f25)
        f.addRow("Single angle connected by", leg)
        f.addRow(is_brb)
        f.addRow("beta", beta)
        f.addRow("omega", omega)
        f.addRow(tested)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(d.accept)
        bb.rejected.connect(d.reject)
        f.addRow(bb)
        if d.exec() == QtWidgets.QDialog.Accepted:
            self.brace_opts.update(brace_k=k.value(), brace_f26=f26.isChecked(), brace_tension_only=to.isChecked(),
                                   brace_ry=ry.value(), brb=is_brb.isChecked(), brb_beta=beta.value(),
                                   brb_omega=omega.value(), brb_tested=tested.isChecked(),
                                   brace_stitch_a=stitch.value(), brace_connectors=conn.currentData(),
                                   brace_stitches_ok=f25.isChecked(), brace_angle_leg=leg.currentData())

    def frames(self):
        m = self.doc.model
        if self.which.currentData() == "sel":
            return list(self.selected)
        return [n for n, fr in m.frames.items() if fr.type in ("Beam", "Column", "Brace")]

    def accept(self):
        HD = self.HD
        opt = HD.AutoOptions(primary=bool(self.member.currentData()), fy_factor=self.fy_f.value(),
                             fc_factor=self.fc_f.value(), replace=self.replace.isChecked(),
                             pm_columns=self.pm_cols.isChecked(), standard=self.standard.currentData(),
                             en_expression=self.en_expr.currentData(), en_detailing=self.en_detail.isChecked(),
                             en_av=self.en_av.value(), en_lv_ratio=self.en_lv.value(),
                             asce_detail=self.asce_detail.currentData(), steel_factor=self.st_f.value(),
                             steel_k=self.st_k.value(), steel_link_stiffeners=self.st_stiff.value(),
                             **self.brace_opts)
        frames = self.frames()
        m = self.doc.model
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            loads = HD.gravity_case_loads(m, str(opt.standard))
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
        ctl = self.control.currentText().strip()
        if cases and ctl not in m.points:
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), f"Control joint {ctl!r} is not a joint of the "
                                                                     "model: choose one.")
            self.control.setFocus()
            return
        copt = HD.CaseOptions(directions=tuple(d for d, c in self.dirs.items() if c.isChecked()),
                              drift=self.drift.value() / 100.0, n_steps=self.steps.value(),
                              th_function=self.fn.currentData() or "", th_scale=self.th_scale.value(),
                              control=ctl, standard=opt.standard)
        made = []

        def change(mm):
            HD.apply(mm, rep, opt)
            if cases:
                made.extend(HD.setup_cases(mm, copt))
        if rep.hinges:
            self.doc.edit(change)
        self.report = rep
        self._last_opt = opt
        rd = AutoReportDialog(rep, made, self)
        rd.exec()
        if rep.hinges or rd.user_made:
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
        # (23 Dec 2026) braces computed but with no table row for a side: the engineer's own values
        self.rep = rep
        self.user_made: List[str] = []
        if getattr(rep, "partial", None):
            row = QtWidgets.QHBoxLayout()
            lab = QtWidgets.QLabel(f"{len(rep.partial)} brace(s): no table row for a side - strength computed")
            self.user_btn = QtWidgets.QPushButton("User Values...")
            self.user_btn.setToolTip("Make these hinges with your own a, b, c, IO, LS, CP for the missing side "
                                     "(marked USER VALUES)")
            self.user_btn.clicked.connect(self.user_values)
            row.addWidget(lab, 1)
            row.addWidget(self.user_btn)
            v.addLayout(row)
        note = QtWidgets.QLabel("; ".join(rep.notes) + ". A preliminary model: check it before using its results.")
        note.setWordWrap(True)
        v.addWidget(note)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        bb.accepted.connect(self.accept)
        v.addWidget(bb)

    def user_values(self):
        par = self.parent()
        doc, opt = getattr(par, "doc", None), getattr(par, "_last_opt", None)
        if doc is None or opt is None:
            return
        d = UserValuesDialog(doc, self.rep.partial, opt, self)
        if d.exec() == QtWidgets.QDialog.Accepted and d.made:
            self.user_made = list(d.made)
            self.user_btn.setText(f"User Values... ({len(d.made)} made)")


class UserValuesDialog(QtWidgets.QDialog):
    """(23 Dec 2026) Braces whose ASCE 41 table has no row for one side (a double channel in tension, a
    stocky single angle): the program's PCE, Pye, Delta_c and Delta_T, and the engineer's a, b, c, IO, LS,
    CP for that side with where they come from; the hinges are marked USER VALUES."""

    COLS = ["Hinge", "Side", "Force (kN)", "Delta", "a / Delta", "b / Delta", "c", "IO / Delta", "LS / Delta",
            "CP / Delta", "Why no row"]

    def __init__(self, doc, partial, opt, parent=None):
        super().__init__(parent)
        self.doc, self.partial, self.opt = doc, list(partial), opt
        self.made: List[str] = []
        self.setWindowTitle("User Values - braces with no table row")
        self.resize(1100, 420)
        v = QtWidgets.QVBoxLayout(self)
        info = QtWidgets.QLabel(
            "The table has no row for these sides. Your values make the hinge, marked USER VALUES - say where they "
            "come from (tests per ASCE 41 7.6, a study, a judgement). Rows left empty are not made.")
        info.setWordWrap(True)
        v.addWidget(info)
        Lf = doc.model.units.factor("length")
        lab = doc.model.units.label("length")
        self.rows = []  # (partial index, side)
        for i, ph in enumerate(self.partial):
            for side in ph.missing:
                self.rows.append((i, side))
        t = QtWidgets.QTableWidget(len(self.rows), len(self.COLS))
        t.setHorizontalHeaderLabels(self.COLS)
        for r, (i, side) in enumerate(self.rows):
            ph = self.partial[i]
            P, dlt = (ph.Pt, ph.dT) if side == "t" else (ph.Pc, ph.dc)
            fixed = [ph.name, "Tension" if side == "t" else "Compression", f"{P / 1e3:.1f}",
                     f"{dlt / Lf:.4g} {lab}"]
            for k, txt in enumerate(fixed):
                it = QtWidgets.QTableWidgetItem(txt)
                it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
                t.setItem(r, k, it)
            for k in range(4, 10):
                t.setItem(r, k, QtWidgets.QTableWidgetItem(""))
            it = QtWidgets.QTableWidgetItem(ph.why + (" (tension-only: note f is not applied to your values)"
                                                      if side == "t" and ph.tension_only else ""))
            it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
            t.setItem(r, 10, it)
        t.resizeColumnsToContents()
        self.table = t
        v.addWidget(t, 1)
        f = QtWidgets.QFormLayout()
        self.source = QtWidgets.QLineEdit()
        self.source.setPlaceholderText("e.g. tests of ... (ASCE 41 7.6), approved by ...")
        f.addRow("Source of the values", self.source)
        v.addLayout(f)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

    def values(self):
        """{partial index: {side: 6 values}} of the filled rows; ValueError for a row half filled or not numbers."""
        out = {}
        for r, (i, side) in enumerate(self.rows):
            txt = [(self.table.item(r, k).text() if self.table.item(r, k) else "").strip() for k in range(4, 10)]
            if not any(txt):
                continue
            if not all(txt):
                raise ValueError(f"{self.partial[i].name}: fill all six values (or none)")
            try:
                vals = tuple(float(x) for x in txt)
            except ValueError:
                raise ValueError(f"{self.partial[i].name}: the values must be numbers") from None
            out.setdefault(i, {})[side] = vals
        return out

    def accept(self):
        from ..design import hinges_dpt1303 as HD
        try:
            vals = self.values()
            if not vals:
                raise ValueError("no row filled")
            made = []
            for i, sides in vals.items():
                ph = self.partial[i]
                if set(sides) != set(ph.missing):
                    raise ValueError(f"{ph.name}: fill the {' and '.join('tension' if s == 't' else 'compression' for s in ph.missing)} rows")
                made.append(HD.user_values_hinge(self.doc.model, ph, sides, self.source.text()))
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), str(exc))
            return
        rep = HD.AutoReport(hinges=made)
        self.doc.edit(lambda mm: HD.apply(mm, rep, self.opt))
        self.made = [h.name for h in made]
        super().accept()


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
    """Display > Static Pushover Curve: base shear against the control displacement, the hinges
    in each state and range at each step, and the target displacement of DPT 1303-57.

    21 Dec 2026 (QA): a result is never shown for inputs it was not worked out with (H01: any
    input changed clears it at once, and a failed Calculate leaves none); the hinges "at dt" are
    those of real steps, said as such (H05); inputs that cannot give a target are refused with
    the reason (H06); the steps of the case and its sub-steps are told apart."""

    def __init__(self, doc, parent=None):
        super().__init__(parent)
        self.doc = doc
        self.setWindowTitle("Static Pushover Curve")
        self.resize(940, 660)
        self._quiet = False
        self.target = None
        self.rows: List[dict] = []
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
        self.steps_info = QtWidgets.QLabel("")
        self.steps_info.setWordWrap(True)
        v.addWidget(self.steps_info)
        self.table = QtWidgets.QTableWidget()
        v.addWidget(self.table, 1)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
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
                             "(Table 5.3-2). Must be above 0.")
        self.t_cm = QtWidgets.QDoubleSpinBox()
        self.t_cm.setRange(0.0, 1.0)
        self.t_cm.setDecimals(4)
        self.t_cm.setToolTip("The mode's effective modal mass ratio (or Table 5.3-1); 1 when Te > 1 s. Must be "
                             "above 0.")
        self.t_r1 = QtWidgets.QComboBox()
        self.t_r1.addItem("C1, C2 by the equations", "equations")
        self.t_r1.addItem("C1 = C2 = 1 (elastic)", "C1 = C2 = 1")
        self.t_r1.setToolTip("Used only when R < 1. The standard gives no rule for R < 1; both values are shown.")
        # (21 Dec 2026) the method; FEMA 440 4.4 strength limit for both
        self.t_method = QtWidgets.QComboBox()
        self.t_method.addItem("DPT 1303-57 (Eq. 5.3-8)", "dpt")
        # (22 Dec 2026) read from the standards: the same coefficient method in ASCE/SEI 41-06 / 41-13
        self.t_method.addItem("ASCE 41-06 coefficient method (Eq. 3-14)", "asce06")
        self.t_method.addItem("ASCE 41-13 coefficient method (Eq. 7-28)", "asce13")
        self.t_method.addItem("FEMA 440 equivalent linearization (Ch. 6)", "el")
        self.t_method.addItem("EN 1998-1 N2 (Annex B)", "n2")
        self.t_tc = QtWidgets.QDoubleSpinBox()
        self.t_tc.setRange(0.0, 10.0)
        self.t_tc.setDecimals(3)
        self.t_tc.setSuffix(" s")
        self.t_tc.setToolTip("Tc of the elastic spectrum (EN 1998-1 Tables 3.2 / 3.3 or the National Annex): typed")
        self.t_mech = QtWidgets.QComboBox()
        self.t_mech.addItem("At the peak base shear", "peak")
        self.t_mech.addItem("At the last point", "end")
        self.t_mech.addItem("Iterate dm* = dt* (B.5, optional)", "iterate")
        self.t_mech.setToolTip("d_m*: where the plastic mechanism forms (B.3) - the program's choice is shown")
        self.t_cap = QtWidgets.QCheckBox("d_t* not above 3 d_et* (AC1)")
        self.t_cap.setChecked(True)
        self.t_c0_kind = QtWidgets.QComboBox()
        from ..design.target_dpt1303 import C0_KINDS
        for i_, k_ in enumerate(C0_KINDS):
            self.t_c0_kind.addItem(k_, i_)
        self.t_stories = QtWidgets.QSpinBox()
        self.t_stories.setRange(1, 200)
        self.t_stories.setPrefix("stories ")
        self.t_c0_btn = QtWidgets.QPushButton("C0 from table")
        self.t_c0_btn.setAutoDefault(False)
        self.t_c0_btn.setToolTip("ASCE 41-06 Table 3-2 / 41-13 Table 7-5 (the same values), interpolated")
        self.t_c0_btn.clicked.connect(self._c0_from_table)
        self.t_c0_row = QtWidgets.QWidget()
        c0r = QtWidgets.QHBoxLayout(self.t_c0_row)
        c0r.setContentsMargins(0, 0, 0, 0)
        c0r.addWidget(self.t_c0_kind, 1)
        c0r.addWidget(self.t_stories)
        c0r.addWidget(self.t_c0_btn)
        self.t_beta0 = QtWidgets.QDoubleSpinBox()
        self.t_beta0.setRange(0.5, 20.0)
        self.t_beta0.setDecimals(1)
        self.t_beta0.setValue(5.0)
        self.t_beta0.setSuffix(" %")
        self.t_beta0.setToolTip("beta_0: the damping of the spectrum (normally 5 %)")
        self.t_lambda = QtWidgets.QComboBox()
        self.t_lambda.addItem("Not near field (lambda 0.2)", 0.2)
        self.t_lambda.addItem("Near field (lambda 0.8)", 0.8)
        self.t_lambda.setToolTip("FEMA 440 Eq. 4-1")
        self.t_apd = QtWidgets.QDoubleSpinBox()
        self.t_apd.setRange(-1.0, 0.0)
        self.t_apd.setDecimals(4)
        self.t_apd.setSingleStep(0.005)
        self.t_apd.setToolTip("alpha_P-Delta: the P-Delta part of the negative slope, over Ke (FEMA 440 4.3) - typed; "
                              "0 if not separated")
        f.addRow("Method", self.t_method)
        f.addRow("Soil class", self.t_soil)
        f.addRow("Sa", self.t_sa_src)
        f.addRow("", self.t_sa)
        f.addRow("C0", self.t_c0)
        f.addRow("C0 table", self.t_c0_row)
        f.addRow("Cm", self.t_cm)
        f.addRow("R < 1", self.t_r1)
        f.addRow("beta_0", self.t_beta0)
        f.addRow("Tc", self.t_tc)
        f.addRow("d_m*", self.t_mech)
        f.addRow("", self.t_cap)
        f.addRow("Site", self.t_lambda)
        f.addRow("alpha P-Delta", self.t_apd)
        self._form = f
        self.t_btn = QtWidgets.QPushButton("Calculate")
        self.t_btn.setAutoDefault(False)
        self.t_btn.clicked.connect(self.calc_target)
        self.t_case_btn = QtWidgets.QPushButton("New Case to dt...")
        self.t_case_btn.setAutoDefault(False)
        self.t_case_btn.setEnabled(False)
        self.t_case_btn.setToolTip("A copy of this push that stops at dt: run it to read the hinges at dt itself")
        self.t_case_btn.clicked.connect(self.make_case_to_dt)
        brow = QtWidgets.QHBoxLayout()
        self.t_check_btn = QtWidgets.QPushButton("Check at dt...")
        self.t_check_btn.setAutoDefault(False)
        self.t_check_btn.setEnabled(False)
        self.t_check_btn.setToolTip("Performance Check of the members at the first step at or past dt")
        self.t_check_btn.clicked.connect(self.check_at_dt)
        brow.addWidget(self.t_btn)
        brow.addWidget(self.t_case_btn)
        brow.addWidget(self.t_check_btn)
        f.addRow(brow)
        self.t_out = QtWidgets.QLabel("")
        self.t_out.setWordWrap(True)
        self.t_out.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        f.addRow(self.t_out)
        self.t_sa_src.currentIndexChanged.connect(lambda *_: self.t_sa.setEnabled(not self.t_sa_src.currentData()))
        for w in (self.t_soil, self.t_sa_src, self.t_r1, self.t_method, self.t_lambda, self.t_mech):
            w.currentIndexChanged.connect(self._stale)
        for w in (self.t_sa, self.t_c0, self.t_cm, self.t_beta0, self.t_apd, self.t_tc):
            w.valueChanged.connect(self._stale)
        self.t_cap.toggled.connect(self._stale)
        self.t_method.currentIndexChanged.connect(self._method_shown)
        self._method_shown()
        return g

    def _method_shown(self, *_):
        m_ = self.t_method.currentData()
        coef = m_ in ("dpt", "asce06", "asce13")
        shown = ((self.t_soil, coef), (self.t_r1, coef), (self.t_beta0, m_ == "el"), (self.t_c0, m_ != "n2"),
                 (self.t_cm, m_ != "n2"), (self.t_c0_row, m_ in ("asce06", "asce13")), (self.t_tc, m_ == "n2"),
                 (self.t_mech, m_ == "n2"), (self.t_cap, m_ == "n2"), (self.t_lambda, m_ != "n2"),
                 (self.t_apd, m_ != "n2"))
        for w, on in shown:
            w.setVisible(on)
            lab = self._form.labelForField(w)
            if lab is not None:
                lab.setVisible(on)
        g = self.t_soil.parentWidget()
        if g is not None:
            g.setTitle({"el": "Target displacement (FEMA 440)", "n2": "Target displacement (EN 1998-1 N2)",
                        "asce06": "Target displacement (ASCE 41-06)",
                        "asce13": "Target displacement (ASCE 41-13)"}.get(m_, "Target displacement (DPT 1303-57)"))

    def _c0_from_table(self):
        from ..design.target_dpt1303 import c0_table
        self.t_c0.setValue(c0_table(self.t_stories.value(), int(self.t_c0_kind.currentData())))

    def _stale(self, *_):
        """(QA H01) an input changed: the result worked out with the old inputs goes at once."""
        if self._quiet:
            return
        had = self.target is not None or bool(self.t_out.text())
        self.target = None
        self.t_case_btn.setEnabled(False)
        self.t_check_btn.setEnabled(False)
        if had:
            self.t_out.setText("Inputs changed: press Calculate.")
        self._draw()

    def _modal_of(self, name):
        """(Ti, C0, Cm, mode number, W in model force units, direction index, modal case, the mode of
        the largest mass ratio in the direction) of a push from its modal case; None when there is
        none."""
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
        if modal is None or getattr(res.cases[modal], "modal", None) is None:
            return None
        md = res.cases[modal].modal
        dom = max(range(md.n_modes), key=lambda i: md.mass_ratios[i, k_dir])
        k = dom if mode <= 0 else mode - 1
        if not 0 <= k < md.n_modes:
            return None
        node = res.am.point_to_node.get(getattr(case, "monitored_point", None))
        c0 = None
        if node is not None:
            phi = md.shapes[:, k].reshape(-1, 6)
            c0 = abs(float(md.participation[k, k_dir]) * float(phi[node, k_dir]))
        W = float(md.total_mass[k_dir]) * 9.80665 / res.U.factor("force")
        return float(md.periods[k]), c0, float(md.mass_ratios[k, k_dir]), k + 1, W, k_dir, modal, dom + 1

    @staticmethod
    def _counts(row) -> str:
        st = ", ".join(f"{k} {row.get(k, 0)}" for k in ("A to B", "B to C", "C to D", "D to E", ">E") if row.get(k, 0))
        rg = ", ".join(f"{k} {row.get(k, 0)}" for k in ("<IO", "IO to LS", "LS to CP", ">CP") if row.get(k, 0))
        return f"state: {st or '-'}; range: {rg or '-'}"

    def calc_target(self):
        from ..design import target_dpt1303 as TD
        self.target = None
        self.t_case_btn.setEnabled(False)
        self.t_check_btn.setEnabled(False)
        name = self.case.currentText()

        def fail(msg):
            self.t_out.setText(f"Not worked out: {msg}")
            self._draw()
            return None
        if not name or not self.rows:
            return fail("no pushover results for this case.")
        info = self._modal_of(name)
        if info is None:
            return fail("no modal results for the push's mode: Ti, C0 and Cm need the modal case (Analyze with it).")
        Ti, c0, cm, mode, W, k_dir, modal, dom = info
        res = self.doc.results
        lu, fu = self.doc.model.units.length, self.doc.model.units.label("force")
        D = [abs(r.get("Displacement") or 0.0) for r in self.rows]
        V = [abs(r.get("BaseForce") or 0.0) for r in self.rows]
        fn = self.doc.model.functions.get(self.t_sa_src.currentData() or "")
        sa_of = (lambda T: fn.value(T)) if fn is not None else (lambda T: self.t_sa.value())
        ug = 9.80665 / res.U.factor("length")
        dname = ("X", "Y", "Z")[k_dir]
        meth = self.t_method.currentData()
        if meth == "el":
            r = self._calc_el(D, V, W, sa_of, fn, ug, mode, modal, Ti, lu, fu)
            if isinstance(r, str):
                return fail(r)
            lines = r.lines
        elif meth == "n2":
            r = self._calc_n2(name, D, V, fn, lu, fu)
            if isinstance(r, str):
                return fail(r)
            lines = r.lines
        else:
            std = {"asce06": "ASCE 41-06", "asce13": "ASCE 41-13"}.get(meth, "DPT 1303-57")
            try:
                r = TD.target_displacement(D, V, Ti, W, sa_of, self.t_soil.currentText(), self.t_c0.value(),
                                           self.t_cm.value(), units_g=ug, r_below_1=self.t_r1.currentData(),
                                           standard=std)
            except (ValueError, StopIteration, ZeroDivisionError) as exc:
                return fail(str(exc))
            b = r.bilinear
            lines = [f"Mode {mode} of {modal}: Ti {r.Ti:.4g} s, Ki {r.Ki:.4g} {fu}/{lu}",
                     f"Idealised: Vy {b.Vy:.4g} {fu} at {b.Dy:.4g} {lu}, Ke {b.Ke:.4g}, Dd {b.Dd:.4g} {lu}",
                     f"Te {r.Te:.4g} s, Sa {r.Sa:.4g} g, W {r.W:.4g} {fu}",
                     f"R {r.R:.4g}, C0 {r.C0:.4g}, C1 {r.C1:.4g}, C2 {r.C2:.4g}, Cm {r.Cm:.4g}",
                     f"Target displacement dt = {r.dt:.4g} {lu}"] + list(r.notes)
            lines.append(self._strength_text(D, V, r.bilinear, r.R, r.Te))
        if mode != dom:
            lines.append(f"Mode {mode} is not the mode of the largest mass ratio in {dname} (mode {dom}): check that "
                         "the push follows the fundamental mode (5.3.3.2.4).")
        if c0 is not None and abs(self.t_c0.value() - c0) > 1e-4 * max(c0, 1.0):
            lines.append(f"C0 typed ({self.t_c0.value():.4g}); from the mode: {c0:.4g}.")
        h = res.cases[name].history if name in getattr(res, "cases", {}) else {}
        if h.get("failed"):
            lines.append(f"The analysis stopped early ({h['failed']}): the curve ends at step "
                         f"{self.rows[-1].get('Step')}.")
        if D[-1] < 1.5 * r.dt and meth not in ("el", "n2"):
            clause = {"asce06": "ASCE 41-06 3.3.3.2.1", "asce13": "ASCE 41-13 7.4.3.2.1"}.get(meth, "5.3.3.2.1")
            lines.append(f"The curve reaches {D[-1]:.4g} {lu}; {clause} asks for it to 1.5 dt = {1.5 * r.dt:.4g} "
                         f"{lu}: push further.")
        # (QA H05) the hinges of real steps: the first step at or past dt, and the one before
        tol = 1e-9 * max(r.dt, D[-1], 1e-12)
        k = next((i for i, d in enumerate(D) if d >= r.dt - tol), None)
        if k is None:
            lines.append(f"dt is beyond the last step ({D[-1]:.4g} {lu}): no hinge states at dt.")
        else:
            row = self.rows[k]
            if abs(D[k] - r.dt) <= tol:
                lines.append(f"At dt, step {row.get('Step', k)}: {self._counts(row)}")
            else:
                lines.append(f"First step at or past dt: step {row.get('Step', k)} at {D[k]:.4g} {lu} "
                             f"(dt + {D[k] - r.dt:.3g}): {self._counts(row)}")
                if k > 0:
                    pr = self.rows[k - 1]
                    lines.append(f"Step before dt: step {pr.get('Step', k - 1)} at {D[k - 1]:.4g} {lu}: "
                                 f"{self._counts(pr)}")
                lines.append("Hinge states are not interpolated between steps: for those at dt itself use "
                             "New Case to dt.")
        self.target = r
        self.t_case_btn.setEnabled(True)
        self.t_check_btn.setEnabled(k is not None)
        self._dt_row = k
        self.t_out.setText("\n".join(lines))
        self._draw()
        return r

    def _strength_text(self, D, V, bl, R, T) -> str:
        """FEMA 440 4.4 (dynamic instability): R against R_max."""
        from ..design import fema440 as FE
        try:
            sc = FE.strength_check(D, V, bl, R, T, float(self.t_lambda.currentData()), self.t_apd.value())
        except (ValueError, ZeroDivisionError) as exc:
            return f"FEMA 440 4.4: not worked out ({exc})"
        if sc.alpha_e is None:
            return f"FEMA 440 4.4: {sc.note}."
        head = (f"FEMA 440 4.4: R {sc.R:.3g} {'<=' if sc.ok else '>'} R_max {sc.Rmax:.3g} (alpha_2 "
                f"{sc.alpha_2:.3g}, alpha_e {sc.alpha_e:.3g}, t {sc.t:.3g}; {sc.note})")
        return head + ("" if sc.ok else ": investigate dynamic instability with a nonlinear dynamic analysis")

    def _calc_el(self, D, V, W, sa_of, fn, ug, mode, modal, Ti, lu, fu):
        """FEMA 440 Ch. 6 Procedure A: an object with dt, bilinear, R, lines (or the reason, str)."""
        import types
        from ..design import fema440 as FE
        from ..design import target_dpt1303 as TD
        if fn is None:
            return "FEMA 440 equivalent linearization needs a response spectrum function (choose it under Sa)"
        C0, Cm = self.t_c0.value(), self.t_cm.value()
        try:
            TD.check_inputs(D, V, Ti, W, C0, Cm, "D")
            e = FE.equivalent_linearization(D, V, W, C0, Cm, sa_of, self.t_beta0.value(), units_g=ug)
        except (ValueError, ZeroDivisionError) as exc:
            return str(exc)
        try:
            bl = TD.idealise(D, V, min(e.d_roof, max(D)))
        except ValueError:
            bl = TD.idealise(D, V, None)
        R = float(sa_of(e.T0)) / (bl.Vy / W) * Cm
        lines = [f"Mode {mode} of {modal}: Ti {Ti:.4g} s; capacity spectrum Sd = D / C0 ({C0:.4g}), "
                 f"Sa = V / (Cm W) (Cm {Cm:.4g}, W {W:.4g} {fu})",
                 f"Procedure A ({e.iterations} trials): mu {e.mu:.3g}, beta_eff {e.beta:.3g} % (Eq. 6-4 to 6-6), "
                 f"T0 {e.T0:.4g} s, Teff {e.Teff:.4g} s (6-10 to 6-12), B {e.B:.3g} (6-17)",
                 f"Performance point: Sd {e.sd:.4g} {lu}, Sa {e.sa:.4g} g; roof d = {e.d_roof:.4g} {lu}, "
                 f"V = {e.V:.4g} {fu}"] + list(e.notes)
        lines.append(self._strength_text(D, V, bl, R, e.Teff))
        return types.SimpleNamespace(dt=e.d_roof, bilinear=bl, R=R, lines=lines, el=e)

    def _calc_n2(self, name, D, V, fn, lu, fu):
        """EN 1998-1 Annex B (N2): an object with dt (model units), bilinear, R, lines (or the reason, str)."""
        import types
        from ..design import n2_ec8 as N2
        if fn is None:
            return "the N2 method needs the elastic response spectrum function (choose it under Sa)"
        res, m = self.doc.results, self.doc.model
        h = res.cases[name].history if name in getattr(res, "cases", {}) else {}
        pp = h.get("push_pattern")
        if not pp:
            return "the push has no lateral load per level in its result: run the analysis again"
        case = m.load_cases.get(name)
        pt = m.points.get(getattr(case, "monitored_point", None) or "")
        if pt is None:
            return "the push has no control joint"
        fL, fF = m.units.factor("length"), m.units.factor("force")
        try:
            tr = N2.transformation(pp["z"], pp["force"], pp["mass"], pt.z * fL)
            r = N2.target([d * fL for d in D], [v * fF for v in V], tr, fn.value, self.t_tc.value(),
                          self.t_mech.currentData(), self.t_cap.isChecked())
        except (ValueError, ZeroDivisionError) as exc:
            return str(exc)
        g = r.gamma
        bl = types.SimpleNamespace(Vy=g * r.Fy_star / fF, Dy=g * r.dy_star / fL, Dd=g * r.dm_star / fL,
                                   Vd=g * r.Fy_star / fF, Ke=r.Fy_star / r.dy_star * fL / fF)
        lines = [f"EN 1998-1 Annex B: m* {r.m_star * 9.80665 / fF:.4g} {fu} (as weight), Gamma {g:.4g} (B.2, B.3); "
                 f"Phi per level {', '.join(f'{x:.3g}' for x in tr.phi)}",
                 f"Idealised (B.6): Fy* {r.Fy_star / fF:.4g} {fu}, d_y* {r.dy_star / fL:.4g} {lu}, d_m* "
                 f"{r.dm_star / fL:.4g} {lu} ({self.t_mech.currentText().lower()}), E_m* {r.Em_star / fF / fL:.4g}",
                 f"T* {r.T_star:.4g} s (B.7), Se(T*) {r.Se:.4g} g, Tc {self.t_tc.value():.4g} s; d_et* "
                 f"{r.det_star / fL:.4g} {lu} (B.8)"
                 + (f", q_u {r.qu:.4g} (B.11)" if r.qu is not None else ""),
                 f"d_t* {r.dt_star / fL:.4g} {lu} {r.case}" + (f", limited to 3 d_et* (AC1; {r.dt_uncapped / fL:.4g} "
                                                               f"{lu} without)" if r.capped else ""),
                 f"Target displacement dt = Gamma d_t* = {r.dt / fL:.4g} {lu} (B.13)"]
        lines += [n + " (SI)" if " m" in n else n for n in r.notes]
        if pp.get("span_loads"):
            lines.append("the push has member loads: only its joint loads are in Phi (B.1)")
        return types.SimpleNamespace(dt=r.dt / fL, bilinear=bl, R=r.qu or 1.0, lines=lines, n2=r)

    def check_at_dt(self):
        """The Performance Check at the first step at or past dt (that step's states: not interpolated)."""
        k = getattr(self, "_dt_row", None)
        if self.target is None or k is None:
            return None
        step = int(self.rows[k].get("Step") or (k + 1)) - 1  # (the curve's steps are 1-based)
        d = PerformanceCheckDialog(self.doc, self.case.currentText(), step, self,
                                   note=f"at the first step at or past dt = {self.target.dt:.4g}")
        d.show()
        return d

    def make_case_to_dt(self):
        """A copy of the push that stops at dt (same control, load, start), so its last step is the
        state at dt; Analyze it, then read it in Hinge Results."""
        import copy as _copy
        import math as _m
        r, name = self.target, self.case.currentText()
        c = self.doc.model.load_cases.get(name)
        if r is None or c is None or not self.rows:
            return None
        last = self.rows[-1].get("Displacement") or 0.0
        sign = -1.0 if last < 0 else 1.0
        total = abs(last) or 1.0
        n = max(5, int(_m.ceil(max(int(getattr(c, "n_steps", 10)), 1) * r.dt / total)))
        new = f"{name} to dt"
        k = 2
        while new in self.doc.model.load_cases:
            new = f"{name} to dt ({k})"
            k += 1
        nc = _copy.deepcopy(c)
        nc.name = new
        nc.target_displacement = sign * r.dt
        nc.n_steps = n
        self.doc.edit(lambda m: m.load_cases.__setitem__(new, nc))
        QtWidgets.QMessageBox.information(self, "New Case to dt",
                                          f"Case {new!r} made: as {name!r}, to {sign * r.dt:.4g} "
                                          f"{self.doc.model.units.length} in {n} steps. Run the analysis, then "
                                          "read its last step in Display > Hinge Results.")
        return new

    def _target_defaults(self, name):
        info = self._modal_of(name) if name else None
        self._quiet = True
        try:
            if info is None:
                return
            Ti, c0, cm, *_ = info
            self.t_c0.setValue(c0 if c0 is not None else 0.0)
            self.t_cm.setValue(cm)
        finally:
            self._quiet = False

    def _show(self, *_):
        """The case chosen: its curve, steps and default C0 / Cm; no target yet."""
        name = self.case.currentText()
        self.target = None
        self.t_case_btn.setEnabled(False)
        self.t_out.setText("")
        self._target_defaults(name)
        self.rows = []
        self.steps_info.setText("")
        if name:
            self.rows = self.doc.results.pushover_curve(name)
            self.steps_info.setText(self._steps_text(name))
        self._draw()

    def _steps_text(self, name) -> str:
        """(QA note) the steps of the case and the sub-steps the analysis added, told apart."""
        res = self.doc.results
        h = res.cases[name].history if name in getattr(res, "cases", {}) else {}
        steps = h.get("steps", [])
        c = self.doc.model.load_cases.get(name)
        n = int(getattr(c, "n_steps", 0) or 0)
        drops = int(h.get("drop_substeps", 0) or 0)
        extra = len(steps) - n if n else 0
        t = f"{len(steps)} result steps"
        if n and extra > 0:
            t += f": {n} steps of the case + {extra} sub-steps"
            if drops:
                t += f" ({drops} release hinge strength drops at a held displacement)"
        elif n:
            t += f" ({n} steps of the case)"
        if h.get("failed"):
            t += f". Stopped early: {h['failed']}"
        return t + "."

    def _draw(self):
        name = self.case.currentText()
        rows = self.rows
        if not name:
            self.plot.set_data([], message="No pushover results: run the analysis with a nonlinear static case "
                                           "(Assign > Frame > Hinges > Auto makes them)")
            self.table.clear()
            self.table.setRowCount(0)
            return
        du = _du()
        fL = du.factor("coordinates") if du else 1.0
        fF = du.factor("force") if du else 1.0
        xs = [abs((r.get("Displacement") or 0.0)) * fL for r in rows]
        ys = [abs(r.get("BaseForce") or 0.0) * fF for r in rows]
        lu = du.label("coordinates") if du else self.doc.model.units.length
        fu = du.label("force") if du else self.doc.model.units.label("force")
        series = [(xs, ys, QtGui.QColor(30, 90, 200), "")]
        marks = []
        if self.target is not None and rows:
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
            vals = [str(r.get("Step", i)), _num(x), _num(y)] + [str(r.get(k, 0)) for k in keys]
            for k, s in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(s)
                it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
                col = STATE_COLOURS.get(cols[k]) or PERF_COLOURS.get(cols[k])
                if k >= 3 and col is not None and s != "0":
                    it.setForeground(col)
                t.setItem(i, k, it)
        t.resizeColumnsToContents()

    def _mark(self, r):
        self.plot.highlight = r
        self.plot.update()


_DOF_WORDS = {"PMM": ("Moment (resultant)", "Rotation"), "M2": ("Moment", "Rotation"), "M3": ("Moment", "Rotation"), "T": ("Torque", "Twist"),
              "P": ("Axial force", "Axial deformation"), "V2": ("Shear", "Shear deformation"),
              "V3": ("Shear", "Shear deformation")}


class HingeResultsDialog(QtWidgets.QDialog):
    """Display > Hinge Results: each hinge's deformation, force, State and Status at a step - or
    at every step (step by step) - and the picked hinge's force against its deformation.

    * 21 Dec 2026 (QA H04 / H07): one colour table with the model window; the units in the headers.
    * 22 Dec 2026 (Codex's ETABS 21.1 check): State (the part of the curve: A-B, B-C ... >E) and
      Status (the acceptance range: <IO, IO-LS, LS-CP, >CP) each its own column, and the colours of
      the graph's mark, the table and the model window by the one picked here (Colours); each hinge
      named as generated (frame + H + number) with its place (from the I joint); the rows filtered by
      frame and hinge, at this step or at every step; the case and step shown in the model window
      too (Same in model window), so view, graph and table are of one case and step; the counts are
      of hinges, and the places (member ends) they are at."""

    def __init__(self, doc, parent=None, on_view=None):
        super().__init__(parent)
        self.doc = doc
        self.on_view = on_view
        self.setWindowTitle("Hinge Results")
        self.resize(980, 620)
        v = QtWidgets.QVBoxLayout(self)
        v.setSpacing(4)
        row = QtWidgets.QHBoxLayout()
        self.case = QtWidgets.QComboBox()
        self.case.addItems(_nl_cases(doc, "any"))
        self.step = QtWidgets.QSpinBox()
        self.step.setMinimum(1)
        self.step.setKeyboardTracking(False)
        self.of = QtWidgets.QLabel("")
        self.scope = QtWidgets.QComboBox()
        self.scope.addItem("This step", "step")
        self.scope.addItem("All steps", "all")
        self.scope.setToolTip("All steps: one row per hinge and step (step by step)")
        row.addWidget(QtWidgets.QLabel("Case"))
        row.addWidget(self.case, 1)
        row.addWidget(QtWidgets.QLabel("Step"))
        row.addWidget(self.step)
        row.addWidget(self.of)
        row.addWidget(self.scope)
        v.addLayout(row)
        row2 = QtWidgets.QHBoxLayout()
        self.frame_f = QtWidgets.QComboBox()
        self.frame_f.setToolTip("The hinges of one frame")
        self.hinge_f = QtWidgets.QComboBox()
        self.hinge_f.setToolTip("One hinge (generated name)")
        self.only = QtWidgets.QCheckBox("Yielded only")
        self.colours = QtWidgets.QComboBox()
        self.colours.addItem("Status (IO, LS, CP)", "performance")
        self.colours.addItem("State (B, C, D, E)", "state")
        self.colours.setToolTip("The colours of the graph's mark and of the model window's hinges")
        from . import scene as _sc
        if _sc.DISPLAY.get("hinges") == "state":
            self.colours.setCurrentIndex(1)
        self.same = QtWidgets.QCheckBox("Same in model window")
        self.same.setToolTip("Show this case and step, and these colours, in the model window")
        self.same.setChecked(on_view is not None)
        self.same.setVisible(on_view is not None)
        for w in (QtWidgets.QLabel("Frame"), self.frame_f, QtWidgets.QLabel("Hinge"), self.hinge_f, self.only):
            row2.addWidget(w)
        row2.addStretch(1)
        for w in (QtWidgets.QLabel("Colours"), self.colours, self.same):
            row2.addWidget(w)
        v.addLayout(row2)
        self.summary = QtWidgets.QLabel("")
        self.summary.setWordWrap(True)
        v.addWidget(self.summary)
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.table = QtWidgets.QTableWidget()
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        split.addWidget(self.table)
        # (22 Dec 2026) wall hinges: one row per wall, its vertical strains and state (shown when the case
        # has nonlinear walls)
        self.walls = QtWidgets.QTableWidget()
        self.walls.verticalHeader().setVisible(False)
        self.walls.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.walls.setVisible(False)
        split.addWidget(self.walls)
        # (20 Dec 2026, as ETABS's hinge plot) the selected hinge's force against its deformation,
        # step by step, the step shown marked
        self.plot = XYPlot(min_size=(360, 200))
        split.addWidget(self.plot)
        split.setSizes([300, 240])
        v.addWidget(split, 1)
        self.rows: List[dict] = []
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        self.check_btn = bb.addButton("Performance Check...", QtWidgets.QDialogButtonBox.ActionRole)
        self.check_btn.setAutoDefault(False)
        self.check_btn.clicked.connect(self.performance_check)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        chain = [self.case, self.step, self.scope, self.frame_f, self.hinge_f, self.only, self.colours, self.same,
                 self.table, self.check_btn, bb.button(QtWidgets.QDialogButtonBox.Close)]
        for a, b in zip(chain, chain[1:]):
            QtWidgets.QWidget.setTabOrder(a, b)
        self.table.itemSelectionChanged.connect(self._plot)
        self.case.currentTextChanged.connect(self._case)
        self.step.valueChanged.connect(self._step_changed)
        self.scope.currentIndexChanged.connect(self._show)
        self.only.toggled.connect(self._show)
        self.frame_f.currentIndexChanged.connect(self._frame_changed)
        self.hinge_f.currentIndexChanged.connect(self._show)
        self.colours.currentIndexChanged.connect(self._colours_changed)
        self.same.toggled.connect(lambda on: on and self._to_view())
        self._case()

    # ---- case, step, filters
    def n_steps(self) -> int:
        name = self.case.currentText()
        if not name:
            return 0
        h = self.doc.results.cases[name].history
        return len(h.get("steps", [])) if h.get("kind") == "NonlinearStatic" else 1

    def step_index(self) -> int:
        """The step shown, as hinge_results takes it (0-based; -1 a time history's end)."""
        return self.step.value() - 1 if self.step.isEnabled() else -1

    def _case(self, *_):
        name = self.case.currentText()
        if not name:
            self.summary.setText("No nonlinear results: run the analysis with a nonlinear case.")
            return
        n = self.n_steps()
        from . import scene as _sc
        shown = (_sc.DISPLAY.get("nl_step") or {}).get(name)
        self.step.blockSignals(True)
        self.step.setMaximum(max(n, 1))
        self.step.setValue(min(shown + 1, n) if shown is not None and n > 1 else max(n, 1))
        self.step.setEnabled(n > 1)
        self.step.blockSignals(False)
        self.of.setText(f"of {n}" if n > 1 else "(end)")
        self.scope.setEnabled(n > 1)
        self._frames()
        self._show()
        self._to_view()

    def _frames(self):
        rows = self.doc.results.hinge_results(self.case.currentText(), self.step_index())
        frames = sorted({r["Frame"] for r in rows})
        cur = self.frame_f.currentData()
        self.frame_f.blockSignals(True)
        self.frame_f.clear()
        self.frame_f.addItem(f"All ({len(frames)})", "")
        for f in frames:
            self.frame_f.addItem(f, f)
        k = self.frame_f.findData(cur) if cur else 0
        self.frame_f.setCurrentIndex(max(k, 0))
        self.frame_f.blockSignals(False)
        self._hinges(rows)

    def _hinges(self, rows=None):
        rows = rows if rows is not None else self.doc.results.hinge_results(self.case.currentText(),
                                                                            self.step_index())
        fr = self.frame_f.currentData()
        names = [r.get("Name") or r["Hinge"] for r in rows if not fr or r["Frame"] == fr]
        cur = self.hinge_f.currentData()
        self.hinge_f.blockSignals(True)
        self.hinge_f.clear()
        self.hinge_f.addItem(f"All ({len(names)})", "")
        for n in names:
            self.hinge_f.addItem(n, n)
        k = self.hinge_f.findData(cur) if cur else 0
        self.hinge_f.setCurrentIndex(max(k, 0))
        self.hinge_f.blockSignals(False)

    def _frame_changed(self, *_):
        self._hinges()
        self._show()

    def _step_changed(self, *_):
        if self.scope.currentData() == "all":  # (all steps listed: the step only moves the mark)
            self._plot()
        else:
            self._show()
        self._to_view()

    def _colours_changed(self, *_):
        self._show()
        self._to_view()

    def _to_view(self):
        """The model window shows this case, step and colours (Same in model window)."""
        if not (self.on_view and self.same.isChecked() and self.case.currentText()):
            return
        from . import scene as _sc
        name = self.case.currentText()
        steps = _sc.DISPLAY.setdefault("nl_step", {})
        if self.step.isEnabled():
            steps[name] = self.step.value() - 1
        else:
            steps.pop(name, None)
        _sc.DISPLAY["hinges"] = self.colours.currentData()
        self.on_view(name)

    def _filtered(self, rows):
        fr, hn = self.frame_f.currentData(), self.hinge_f.currentData()
        return [r for r in rows if (not fr or r["Frame"] == fr) and (not hn or (r.get("Name") or r["Hinge"]) == hn)]

    def _units(self, dof):
        """(deformation unit, force unit, force factor) of a hinge DOF in the display units."""
        du = _du()
        fq = "force" if dof in ("P", "V2", "V3") else "moment"
        fk = du.factor(fq) if du else 1.0
        fu = du.label(fq) if du else self.doc.model.units.label(fq)
        du_ = "rad" if dof in ("M2", "M3", "T", "PMM") else self.doc.model.units.length
        return du_, fu, fk

    def _show_walls(self, name):
        """(22 Dec 2026) the wall hinge rows of the case and step."""
        try:
            rows = self.doc.results.wall_hinge_results(name, self.step_index())
        except Exception:
            rows = []
        self.walls.setVisible(bool(rows))
        if not rows:
            return
        du = _du()
        fu = du.label("force") if du else self.doc.model.units.label("force")
        mu = du.label("moment") if du else self.doc.model.units.label("moment")
        fk = du.factor("force") if du else 1.0
        mk = du.factor("moment") if du else 1.0
        cols = ["Wall", "Type", f"P ({fu})", f"M bottom ({mu})", "θp bottom", "θp top", "Peak θp", "Status",
                "Peak status", "Max strain", "Min strain", "State", "Drift %", "Shear"]
        self.walls.setColumnCount(len(cols))
        self.walls.setHorizontalHeaderLabels(cols)
        self.walls.setRowCount(len(rows))

        def num(r, k, f, fac=1.0):
            return f"{r[k] * fac:{f}}" if k in r and r[k] is not None else "-"
        for i, r in enumerate(rows):
            vals = [r["Wall"], r.get("Kind", ""), num(r, "P", ".1f", fk), num(r, "MBottom", ".1f", mk),
                    num(r, "ThetaPBottom", ".5f"), num(r, "ThetaPTop", ".5f"), num(r, "PeakThetaP", ".5f"),
                    r.get("Status", "-"), r.get("PeakStatus", "-"), num(r, "MaxStrain", ".5f"),
                    num(r, "MinStrain", ".5f"), r["State"],
                    f"{100 * r['Drift']:.3f}" if r.get("Drift") is not None else "-",
                    (f"{r['ShearStatus']} (V/Vn {r['VRatio']:.2f})" if r.get("ShearStatus") else "-")]
            for j, v in enumerate(vals):
                self.walls.setItem(i, j, QtWidgets.QTableWidgetItem(v))
        self.walls.resizeColumnsToContents()

    def _show(self, *_):
        name = self.case.currentText()
        if not name:
            return
        self._show_walls(name)
        keep = self._key(self.table.currentRow())
        res = self.doc.results
        here = self._filtered(res.hinge_results(name, self.step_index()))
        if self.scope.currentData() == "all" and self.step.isEnabled():
            rows = []
            for s in range(self.n_steps()):
                for r in self._filtered(res.hinge_results(name, s)):
                    rows.append(dict(r, Step=s + 1))
            # (step by step: each hinge's steps together, as ETABS's Hinge States table)
            order = {(r["Element"], r["Hinge"], r["DOF"], r["End"]): k for k, r in enumerate(here)}
            rows.sort(key=lambda r: (order.get((r["Element"], r["Hinge"], r["DOF"], r["End"]), 0), r["Step"]))
        else:
            rows = here
        if self.only.isChecked():
            rows = [r for r in rows if not HC.elastic(r["State"])]
        self.rows = rows
        kinds = {("rot" if r["DOF"] in ("M2", "M3", "T", "PMM") else "len") for r in rows}
        moments = {("m" if r["DOF"] in ("M2", "M3", "T", "PMM") else "f") for r in rows}
        one = len(kinds) == 1 and len(moments) == 1 and rows
        pmcols = any("MyRatio" in r for r in rows)
        du = _du()
        lk = du.factor("length") if du else 1.0
        lu = du.label("length") if du else self.doc.model.units.length
        lead = (["Step"] if any("Step" in r for r in rows) else []) + ["Frame", "Name", "Property", "DOF", "End",
                                                                       f"From I ({lu})"]
        if one:
            d_u, f_u, _k = self._units(rows[0]["DOF"])
            fw, dw = _DOF_WORDS.get(rows[0]["DOF"], ("Force", "Deformation"))
            if all(_DOF_WORDS.get(r["DOF"], ("", ""))[0] == fw for r in rows):
                heads = [f"{dw} ({d_u})", f"Plastic ({d_u})", f"{fw} ({f_u})"]
            else:
                heads = [f"Deformation ({d_u})", f"Plastic ({d_u})", f"Force ({f_u})"]
            cols = lead + heads + ["State", "Status"]
        else:
            cols = lead + ["Deformation", "Plastic", "Force", "Units", "State", "Status"]
        if pmcols:  # (P-M hinges) the axial force and My(P) / My of the curve
            pu = du.label("force") if du else self.doc.model.units.label("force")
            cols += [f"P ({pu}, tension +)", "My/My curve"]
        t = self.table
        t.clear()
        t.setColumnCount(len(cols))
        t.setRowCount(len(rows))
        t.setHorizontalHeaderLabels(cols)
        for i, r in enumerate(rows):
            d_u, f_u, fk = self._units(r["DOF"])
            vals = ([str(r["Step"])] if "Step" in r else []) + [
                r["Frame"], r.get("Name", ""), r["Hinge"], r["DOF"], r["End"],
                _num(r["Distance"] * lk) if "Distance" in r else "",
                _num(r["Deformation"]), _num(r["PlasticDeformation"]), _num(r["Force"] * fk)]
            if not one:
                vals.append(f"{d_u}, {f_u}")
            vals += [r["State"] or "", range_label(self.doc.model, r["Hinge"], r["Performance"] or "")]
            ist = len(vals) - 2
            if pmcols:
                if "MyRatio" in r:
                    vals += [_num(r["P"] * (du.factor("force") if du else 1.0)),
                             _num(r["MyRatio"]) + (" (axial limit)" if r.get("AxialLimit") else "")]
                else:
                    vals += ["", ""]
            yielded = not HC.elastic(r["State"])
            for k, x in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(str(x))
                it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
                if k == ist:  # State
                    it.setForeground(STATE_COLOURS.get(r["State"] or "", ELASTIC_COLOUR) if yielded else ELASTIC_COLOUR)
                elif k == ist + 1:  # Status: coloured once yielded (elastic: grey)
                    it.setForeground(PERF_COLOURS.get(r["Performance"] or "", ELASTIC_COLOUR) if yielded
                                     else ELASTIC_COLOUR)
                t.setItem(i, k, it)
        t.resizeColumnsToContents()
        self.summary.setText(self._summary(here) + self._where_text())
        again = next((i for i in range(len(rows)) if self._key(i) == keep), -1)
        if again < 0 and rows:
            # (all steps: the row of the step shown)
            again = next((i for i in range(len(rows)) if rows[i].get("Step", self.step.value()) == self.step.value()),
                         0)
        if again >= 0:
            t.selectRow(again)
            t.scrollToItem(t.item(again, 0))
        self._plot()

    def _where_text(self) -> str:
        n = self.n_steps()
        name = self.case.currentText()
        if self.step.isEnabled():
            return f" \u00b7 {name}, step {self.step.value()} of {n}"
        return f" \u00b7 {name}, end of the record"

    def performance_check(self):
        name = self.case.currentText()
        if not name:
            return None
        d = PerformanceCheckDialog(self.doc, name, self.step_index(), self)
        d.show()
        return d

    @staticmethod
    def _summary(rows) -> str:
        """The number of hinges (and of places - member ends - they are at): elastic, then each
        state and each status of the yielded ones."""
        if not rows:
            return "No hinges."
        st = HC.counts("state", rows)
        pf = HC.counts("performance", rows)
        n_el = st.get("A to B", 0)
        places = len({(r.get("Element"), r.get("End")) for r in rows})
        parts = [f"{len(rows)} hinges" + (f" at {places} places" if places != len(rows) else ""),
                 f"elastic (A to B) {n_el}"]
        ys = ", ".join(f"{k} {st[k]}" for k in HC.order("state") if st.get(k))
        yp = ", ".join(f"{k} {pf[k]}" for k in HC.order("performance") if pf.get(k))
        if ys:
            parts.append(f"yielded by state: {ys}")
        if yp:
            parts.append(f"yielded by status: {yp}")
        return " \u00b7 ".join(parts)

    def _key(self, i):
        if i is None or i < 0 or i >= len(self.rows):
            return None
        r = self.rows[i]
        return (r["Element"], r["Hinge"], r["DOF"], r["End"]) + ((r["Step"],) if "Step" in r else ())

    def history(self, key) -> List[tuple]:
        """[(deformation, force)] of one hinge at every step of the case (a pushover); a time
        history: its end state only."""
        key = tuple(key[:4])
        name = self.case.currentText()
        res = self.doc.results
        n = self.n_steps()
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
        dof = key[2]
        d_u, f_u, fk = self._units(dof)
        fw, dw = _DOF_WORDS.get(dof, ("Force", "Deformation"))
        pts = self.history(key)
        xs, ys = [p[0] for p in pts], [p[1] * fk for p in pts]
        k = self.step.value() if self.step.isEnabled() else len(pts) - 1
        k = min(max(k, 0), len(pts) - 1)
        # the colour and the words of the mark: of the step marked, in the colours picked
        name = self.case.currentText()
        at = next((x for x in self.doc.results.hinge_results(name, self.step_index())
                   if (x["Element"], x["Hinge"], x["DOF"], x["End"]) == key[:4]), self.rows[self.table.currentRow()])
        scheme = self.colours.currentData()
        if HC.elastic(at["State"]):
            col = ELASTIC_COLOUR
        elif scheme == "state":
            col = STATE_COLOURS.get(at["State"] or "", ELASTIC_COLOUR)
        else:
            col = PERF_COLOURS.get(at["Performance"] or "", ELASTIC_COLOUR)
        marks = [(xs[k], ys[k], f"step {k}", col)]
        r = self.rows[self.table.currentRow()]
        status = range_label(self.doc.model, at["Hinge"], at["Performance"] or "") or "-"
        title = (f"{r['Frame']} / {key[1]} / {dof} / {key[3]} \u00b7 {r.get('Name', '')} \u00b7 {name} step {k}: "
                 f"State {at['State'] or 'A to B'}, Status {status}")
        self.plot.set_data([(xs, ys, QtGui.QColor(30, 90, 200), "")], f"{dw} ({d_u})", f"{fw} ({f_u})", marks,
                           title=title)


class PerformanceCheckDialog(QtWidgets.QDialog):
    """(21 Dec 2026) the members of a pushover at a step against a performance level: flexure from
    their hinges' ranges, shear from the standard Auto made them by (design.performance)."""

    def __init__(self, doc, case: str, step: int, parent=None, note: str = ""):
        super().__init__(parent)
        self.doc, self.case, self.note = doc, case, note
        self.setWindowTitle("Performance Check")
        self.resize(1000, 560)
        v = QtWidgets.QVBoxLayout(self)
        row = QtWidgets.QHBoxLayout()
        h = doc.results.cases[case].history
        n = len(h.get("steps", []))
        self.step = QtWidgets.QSpinBox()
        self.step.setRange(1, max(n, 1))
        self.step.setValue(n if step < 0 else step + 1)
        self.level = QtWidgets.QComboBox()
        for a, b in __import__("structstudio.design.performance", fromlist=["LEVELS"]).LEVELS:
            self.level.addItem(f"{a} (EN 1998-3: {b})")
        self.level.setCurrentIndex(1)
        row.addWidget(QtWidgets.QLabel(f"Case {case}"))
        row.addStretch(1)
        row.addWidget(QtWidgets.QLabel("Step"))
        row.addWidget(self.step)
        row.addWidget(QtWidgets.QLabel("Level"))
        row.addWidget(self.level)
        v.addLayout(row)
        # (22 Dec 2026) EN 1998-3 brittle checks: partial factors (EN 1998-1 5.2.4), EN 1992-1-1, joints
        er = QtWidgets.QHBoxLayout()
        self.partial = QtWidgets.QComboBox()
        self.partial.addItem("5.2.4(2): persistent (1.5, 1.15)", "persistent")
        self.partial.addItem("5.2.4(3): accidental (1.2, 1.0)", "accidental")
        self.partial.addItem("Typed (National Annex)", "typed")
        self.partial.setToolTip("Partial factors of EN 1998-1 5.2.4 for EN 1998-3 shear and joints of primary members "
                                "(A.3.3.1(6)); EN 1992-1-1 Table 2.1N recommended values")
        self.g_c = QtWidgets.QDoubleSpinBox()
        self.g_s = QtWidgets.QDoubleSpinBox()
        for w_, v_ in ((self.g_c, 1.5), (self.g_s, 1.15)):
            w_.setRange(1.0, 3.0)
            w_.setDecimals(2)
            w_.setSingleStep(0.05)
            w_.setValue(v_)
            w_.setEnabled(False)
        self.ec2 = QtWidgets.QCheckBox("Lower of EN 1992-1-1 (A.3.3.1(4))")
        self.ec2.setChecked(True)
        self.joints = QtWidgets.QCheckBox("Joints (A.3.4)")
        self.joints.setChecked(True)
        er.addWidget(QtWidgets.QLabel("EN partial factors"))
        er.addWidget(self.partial)
        er.addWidget(QtWidgets.QLabel("gamma_c"))
        er.addWidget(self.g_c)
        er.addWidget(QtWidgets.QLabel("gamma_s"))
        er.addWidget(self.g_s)
        er.addWidget(self.ec2)
        er.addWidget(self.joints)
        er.addStretch(1)
        v.addLayout(er)
        self.summary = QtWidgets.QLabel("")
        self.summary.setWordWrap(True)
        v.addWidget(self.summary)
        self.table = QtWidgets.QTableWidget()
        v.addWidget(self.table, 1)
        self.jtable = QtWidgets.QTableWidget()
        self.jlabel = QtWidgets.QLabel("Beam-column joints (EN 1998-3 A.3.4.1, EN 1998-1 5.5.2.3 / 5.5.3.3)")
        v.addWidget(self.jlabel)
        v.addWidget(self.jtable, 1)
        self.notes = QtWidgets.QLabel("")
        self.notes.setWordWrap(True)
        v.addWidget(self.notes)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        self.step.valueChanged.connect(self._show)
        self.level.currentIndexChanged.connect(self._show)
        self.partial.currentIndexChanged.connect(self._partial_changed)
        for w_ in (self.g_c, self.g_s):
            w_.valueChanged.connect(self._show)
        self.ec2.toggled.connect(self._show)
        self.joints.toggled.connect(self._show)
        self._show()

    def _partial_changed(self, *_):
        typed = self.partial.currentData() == "typed"
        for w_ in (self.g_c, self.g_s):
            w_.setEnabled(typed)
        self._show()

    def options(self):
        from ..design import performance as PF
        return PF.CheckOptions(partial=self.partial.currentData(), gamma_c=self.g_c.value(),
                               gamma_s=self.g_s.value(), ec2_min=self.ec2.isChecked(), joints=self.joints.isChecked())

    def _show(self, *_):
        from ..design import performance as PF
        pc = self.options()
        rows, notes = PF.check(self.doc.model, self.doc.results, self.case, self.step.value() - 1,
                               self.level.currentIndex(), pc)
        self.rows = rows
        du = _du()
        fF = du.factor("force") if du else 1.0
        fu = du.label("force") if du else self.doc.model.units.label("force")
        # (22 Dec 2026) "Hinges": the hinges' deformations against the level - rotations of beams and columns,
        # axial deformations of braces (P hinges)
        cols = ["Frame", "Type", "Worst range", "Hinges", "Shear at", f"V ({fu})", f"VR ({fu})", "V/VR", "Shear by",
                "Result", "Notes"]
        t = self.table
        t.clear()
        t.setColumnCount(len(cols))
        t.setRowCount(len(rows))
        t.setHorizontalHeaderLabels(cols)
        n_bad = 0
        for i, r in enumerate(rows):
            worst = max(r.shear, key=lambda x: x[1].ratio) if r.shear else None
            vals = [r.frame, r.kind, r.worst or "-", ("OK" if r.flexure_ok else "Exceeds")
                    + (" (axial)" if r.kind == "Brace" else ""),
                    worst[0] if worst else "-", _num(worst[1].V / self.doc.model.units.factor("force") * fF) if worst
                    else "-", _num(worst[1].VR / self.doc.model.units.factor("force") * fF) if worst else "-",
                    _num(worst[1].ratio, ".3g") if worst else "-", worst[1].how if worst else "not checked",
                    "OK" if r.ok else "Not OK", "; ".join(r.notes + (worst[1].notes if worst else []))]
            n_bad += 0 if r.ok else 1
            for k, sv in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(str(sv))
                it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
                if k == 9:
                    it.setForeground(QtGui.QColor(30, 130, 60) if r.ok else QtGui.QColor(200, 30, 30))
                t.setItem(i, k, it)
        t.resizeColumnsToContents()
        lev = self.level.currentText().split(" (")[0]
        self.summary.setText(f"{len(rows)} members with hinges at step {self.step.value()}"
                             + (f" ({self.note})" if self.note else "") + f": {len(rows) - n_bad} within {lev}, "
                             f"{n_bad} not.")
        self.joint_rows = PF.joint_checks(self.doc.model, self.doc.results, self.case, self.step.value() - 1, pc) \
            if pc.joints else []
        jt = self.jtable
        jt.clear()
        jcols = ["Joint", "Beams along", "Kind", f"Vjhd ({fu})", f"Capacity ({fu})", "Vjhd / capacity", "Result", "By",
                 "Notes"]
        jt.setColumnCount(len(jcols))
        jt.setRowCount(len(self.joint_rows))
        jt.setHorizontalHeaderLabels(jcols)
        fm = self.doc.model.units.factor("force")
        n_jbad = 0
        for i, jr in enumerate(self.joint_rows):
            ok = jr.ratio <= 1.0
            n_jbad += 0 if ok else 1
            vals = [jr.point, jr.direction, jr.kind, _num(jr.Vjhd / fm * fF), _num(jr.VR / fm * fF),
                    _num(jr.ratio, ".3g"), "OK" if ok else "Not OK", jr.how, "; ".join(jr.notes)]
            for k, sv in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(str(sv))
                it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
                if k == 6:
                    it.setForeground(QtGui.QColor(30, 130, 60) if ok else QtGui.QColor(200, 30, 30))
                jt.setItem(i, k, it)
        jt.resizeColumnsToContents()
        self.jtable.setVisible(bool(self.joint_rows))
        self.jlabel.setVisible(bool(self.joint_rows))
        if self.joint_rows:
            self.summary.setText(self.summary.text() + f" Joints: {len(self.joint_rows) - n_jbad} OK, {n_jbad} not.")
        self.notes.setText("; ".join(notes + ["shear checked for the members whose hinges Auto made (its standard); "
                                              "joints for columns of EN 1998-3 hinges; "
                                              "a tool for the engineer, not a certified assessment"]))
