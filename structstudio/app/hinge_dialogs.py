"""Frame nonlinear hinges (20 Dec 2026, owner's ask): Define > Nonlinear Hinges > Frame Hinges (typed -
Manual - with the backbone drawn), Assign > Frame > Hinges, Auto hinges and cases of DPT 1303-57
for a model ready for pushover and nonlinear time history, Display > Static Pushover Curve and
Display > Hinge Results."""
from __future__ import annotations

import copy
import dataclasses
import math
from typing import Dict, List, Optional, Sequence

from PySide6 import QtCore, QtGui, QtWidgets

from ..design import hinges_dpt1303 as HD
from ..model.nonlinear import INTERACTING_DOFS, FrameHingeAssignment, HingeProperty

DOFS = ("M3", "M2", "P", "V2", "V3", "T", "PMM", "FPM3")  # (PMM: fiber P-M2-M3, 21 Dec 2026; FPM3: fiber P-M3)
# (23 Dec 2026) the hysteresis models the engine has (CSI Analysis Reference Manual, Hysteresis Models; Elastic:
# nonlinear elastic) and those listed but not done, with why
HYSTERESIS_TYPES = ("Isotropic", "Kinematic", "Takeda", "Pivot", "Degrading", "Concrete", "BRB Hardening",
                    "Elastic")
HYSTERESIS_PENDING: Dict[str, str] = {}
# (23 Dec 2026) the parameters of Pivot (Dowell, Seible & Wilson 1998) and Degrading (CSI): key, label, low,
# high, default, tip
PIVOT_PARAMS = (("a1", "Alpha1", 0.0, 1e6, 10.0, "Unloading from + force aims at -a1 Fy+ on the + elastic line"),
                ("a2", "Alpha2", 0.0, 1e6, 10.0, "Unloading from - force aims at +a2 Fy- on the - elastic line"),
                ("b1", "Beta1", 0.0, 1.0, 0.5, "Reloading toward + passes b1 Fy+ on the + elastic line (pinching)"),
                ("b2", "Beta2", 0.0, 1.0, 0.5, "Reloading toward - passes b2 Fy- on the - elastic line (pinching)"),
                ("eta", "Eta", 0.0, 1e3, 0.0, "Softening of the elastic slopes after plastic deformation (0: none)"))
DEGRADING_SIDE = (("f0", "Energy factor f0 (yield)", 0.0, 1.0, 1.0, "1 >= f0 >= f1 >= f2 > 0"),
                  ("f1", "Energy factor f1", 0.0, 1.0, 0.5, "at x1"),
                  ("f2", "Energy factor f2", 0.0, 1.0, 0.2, "at x2 and beyond"),
                  ("x1", "Plastic def. x1 / SF", 0.0, 1e6, 2.0, "x1 times the deformation SF"),
                  ("x2", "Plastic def. x2 / SF", 0.0, 1e6, 10.0, "x2 times the deformation SF (x2 > x1)"),
                  ("a", "Accumulated weight a", 0.0, 1.0, 0.0, "0 <= a <= 1 (small or zero recommended)"))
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
        half = max(min(T + h / 2, self.height() - T - h / 2), h / 2)  # (as long as the widget lets it: not cut)
        p.drawText(QtCore.QRectF(-half, -10, 2 * half, 20), QtCore.Qt.AlignCenter, self.ylabel)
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


class _ValueSpin(QtWidgets.QDoubleSpinBox):
    """(22 Dec 2026, Codex P1-6) A number that the program can work out instead: while it does the field reads
    "from member" and not 0 (a disabled 0 looked like a value in use); the number typed is kept, and still is what
    value() gives and setValue() changes."""

    _own = False
    _kept = 0.0
    _special = ""

    def value(self):
        return self._kept if self._own else super().value()

    def setValue(self, v):  # noqa: N802 (Qt)
        if not self._own:
            super().setValue(v)
        elif v != self._kept:
            self._kept = min(max(float(v), self.minimum()), self.maximum())
            self.valueChanged.emit(self._kept)

    def computed(self, on: bool, text: str = "from member"):
        was = self.blockSignals(True)
        if on:
            if not self._own:
                self._kept, self._special = super().value(), self.specialValueText()
                self._own = True
            self.setSpecialValueText(text)
            super().setValue(self.minimum())
        elif self._own:
            self._own = False
            self.setSpecialValueText(self._special)
            super().setValue(self._kept)
        self.blockSignals(was)
        self.setEnabled(not on)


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
        # (23 Dec 2026, owner: as detailed as ETABS's Hinge Property Data - its groups, seen in Codex's ETABS
        # 21.1 screens 03a-03c: Displacement Control Parameters with the A-E table of both sides and its plot,
        # Symmetric, BC / CD; Scaling with Use Yield Moment / Rotation; Acceptance Criteria both sides and Show
        # on Plot; Type (Moment-Rotation / -Curvature, Force-Displacement / Stress-Strain, hinge length);
        # Load Carrying Capacity Beyond Point E; Hysteresis Type and Parameters)
        right = QtWidgets.QVBoxLayout()
        right.setSpacing(4)
        top = QtWidgets.QGridLayout()
        top.setVerticalSpacing(3)
        self.name = QtWidgets.QLineEdit()
        self.name.setReadOnly(True)
        self.source = QtWidgets.QComboBox()
        self.source.addItem("User-defined", "user")
        for s_ in HD.TABLE_STANDARDS:
            self.source.addItem(f"{s_} (from each member)" if s_ in HD.MEMBER_STANDARDS else
                                f"{s_} Annex A (from each member)" if HD.member_based({"standard": s_})
                                else f"{s_} table", s_)
        self.source.setToolTip("Take a, b, c and IO / LS / CP from a standard's table, from each member's own section, "
                               "or type them")
        self.b_ductile = QtWidgets.QRadioButton("Deformation Controlled (Ductile)")
        self.b_brittle = QtWidgets.QRadioButton("Force Controlled (Brittle)")
        self.b_ductile.setChecked(True)
        self.dof = QtWidgets.QComboBox()
        self.dof.addItems(DOFS)
        top.addWidget(QtWidgets.QLabel("Hinge Property Name"), 0, 0)
        top.addWidget(self.name, 0, 1)
        top.addWidget(QtWidgets.QLabel("DOF"), 0, 2)
        top.addWidget(self.dof, 0, 3)
        top.addWidget(QtWidgets.QLabel("Values from"), 1, 0)
        top.addWidget(self.source, 1, 1)
        bh = QtWidgets.QHBoxLayout()
        bh.addWidget(self.b_ductile)
        bh.addWidget(self.b_brittle)
        top.addLayout(bh, 1, 2, 1, 2)
        top.setColumnStretch(1, 1)
        right.addLayout(top)

        def spin(lo, hi, dec, tip=""):
            s = _ValueSpin()
            s.setRange(lo, hi)
            s.setDecimals(dec)
            s.setToolTip(tip)
            s.setButtonSymbols(QtWidgets.QAbstractSpinBox.NoButtons)
            return s
        body = QtWidgets.QHBoxLayout()
        cleft = QtWidgets.QVBoxLayout()
        cright = QtWidgets.QVBoxLayout()
        body.addLayout(cleft, 3)
        body.addLayout(cright, 2)
        right.addLayout(body, 1)
        # ---- Displacement Control Parameters: the points of both sides, the plot, Symmetric, BC / CD
        dg = self.dgroup = QtWidgets.QGroupBox("Backbone curve (A - E, both sides)")
        dl = QtWidgets.QGridLayout(dg)
        dl.setContentsMargins(6, 4, 6, 4)
        dl.setVerticalSpacing(3)
        self.pts = QtWidgets.QTableWidget(9, 3)
        self.pts.verticalHeader().setVisible(False)
        self.pts.verticalHeader().setDefaultSectionSize(20)
        self.pts.setHorizontalHeaderLabels(["Point", "Moment/SF", "Rotation/SF"])
        self.pts.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.pts.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        self.pts.setMinimumWidth(250)
        self.pts.itemChanged.connect(self._changed)
        dl.addWidget(self.pts, 0, 0, 3, 1)
        self.plot = XYPlot(min_size=(240, 170))
        dl.addWidget(self.plot, 0, 1)
        self.sym = QtWidgets.QCheckBox("Same curve both sides (symmetric)")
        self.unsym = QtWidgets.QCheckBox("Negative side its own", self)  # (kept: the model's flag; hidden, in step)
        self.unsym.setVisible(False)
        self.sym.setChecked(True)
        self.sym.toggled.connect(lambda v: self.unsym.setChecked(not v))
        self.unsym.toggled.connect(lambda v: (self.sym.blockSignals(True), self.sym.setChecked(not v),
                                              self.sym.blockSignals(False)))
        extra = QtWidgets.QVBoxLayout()
        extra.setSpacing(1)
        extra.addWidget(self.sym)
        extra.addWidget(QtWidgets.QLabel("Extra points"))
        self.extra_bc = QtWidgets.QCheckBox("BC (between B and C)")
        self.extra_cd = QtWidgets.QCheckBox("CD (between C and D)")
        extra.addWidget(self.extra_bc)
        extra.addWidget(self.extra_cd)
        dl.addLayout(extra, 1, 1)
        dl.setColumnStretch(0, 3)
        dl.setColumnStretch(1, 2)
        cleft.addWidget(dg)
        # ---- Scaling (Positive / Negative)
        sg = self.sfgroup = QtWidgets.QGroupBox("Scale factors")
        sl = QtWidgets.QGridLayout(sg)
        sl.setContentsMargins(6, 4, 6, 4)
        sl.setVerticalSpacing(3)
        self.force_sf = spin(0.0, 1e12, 3, "Forces of the curve times this (0: the curve's forces as they are)")
        self.def_sf = spin(0.0, 1e6, 6, "Deformations of the curve times this")
        self.force_sf_neg = spin(0.0, 1e12, 3, "Negative side; 0: as the positive side")
        self.def_sf_neg = spin(0.0, 1e6, 6, "Negative side; 0: as the positive side")
        _narrow(self.force_sf, self.force_sf_neg, self.def_sf, self.def_sf_neg, width=110)
        self.yield_member = QtWidgets.QCheckBox("Use Yield Moment")
        self.yield_member.setToolTip("The yield force of each member the hinge is on: steel Z Fye (M2, M3), A Fye "
                                     "(P), Vy (V2, V3: FEMA 273 Eq. 5-8 / AISC 360-16 G); concrete the section and "
                                     "its bars (M2, M3), Vc + Vs (V2, V3) - Generated... lists them")
        self.use_yd = QtWidgets.QCheckBox("Use Yield Rotation\n(Steel Objects Only)")
        self.use_yd.setToolTip("The yield deformation of each steel member: My / (6 E I / L) (ASCE 41-13 Eq. 9-1, "
                               "P = 0) for M2 and M3, Py / (E A / L) for P, Vy / (12 E I / L^3) for V2, V3")
        self.yfac = spin(0.5, 2.0, 3, "Expected / specified yield of steel for Use Yield when the material has no "
                                      "Fye (ASCE 41 Table 9-3: 1.10 for a material not listed)")
        self.yfac.setValue(1.0)
        _narrow(self.yfac, width=70)
        self.yfac_label = QtWidgets.QLabel("Steel Fye / fy")
        self.force_label = QtWidgets.QLabel("Moment SF")
        self.def_label = QtWidgets.QLabel("Rotation SF")
        self.f_unit = QtWidgets.QLabel("")
        self.d_unit = QtWidgets.QLabel("")
        sl.addWidget(QtWidgets.QLabel("Positive"), 0, 2)
        sl.addWidget(QtWidgets.QLabel("Negative"), 0, 3)
        sl.addWidget(self.yield_member, 1, 0)
        sl.addWidget(self.force_label, 1, 1)
        sl.addWidget(self.force_sf, 1, 2)
        sl.addWidget(self.force_sf_neg, 1, 3)
        sl.addWidget(self.f_unit, 1, 4)
        sl.addWidget(self.use_yd, 2, 0)
        sl.addWidget(self.def_label, 2, 1)
        sl.addWidget(self.def_sf, 2, 2)
        sl.addWidget(self.def_sf_neg, 2, 3)
        sl.addWidget(self.d_unit, 2, 4)
        sl.addWidget(self.yfac_label, 3, 0)
        sl.addWidget(self.yfac, 3, 1)
        self.yfac.valueChanged.connect(self._changed)
        # (23 Dec 2026) a steel P hinge's compression side at the buckling strength (FEMA 273 5.5.2.3)
        self.p_buck = QtWidgets.QCheckBox("Compression: Pcr")
        self.p_buck.setToolTip("Use Yield Force in compression: the expected buckling strength (AISC E3, phi 1, "
                               "Fye, K x the frame's length); deformation SF Pcr / (E A / L)")
        self.p_buck.toggled.connect(self._table_changed)
        # (22 Dec 2026, Codex E1) its effective length factor
        self.p_k = _dspin(0.1, 10.0, 3, "Effective length factor K of Pcr (both axes); a cantilever: 2.0 in "
                          "theory", width=60)
        self.p_k.setValue(1.0)
        # (22 Dec 2026, Codex P1-6) named, next to its tick - as the parametric form
        self.p_k_label = QtWidgets.QLabel("K")
        self.p_k_label.setToolTip(self.p_k.toolTip())
        self.p_k_label.setBuddy(self.p_k)
        self.p_row = QtWidgets.QWidget()
        pr = QtWidgets.QHBoxLayout(self.p_row)
        pr.setContentsMargins(0, 0, 0, 0)
        pr.addWidget(self.p_buck)
        pr.addWidget(self.p_k_label)
        pr.addWidget(self.p_k)
        pr.addStretch(1)
        sl.addWidget(self.p_row, 3, 2, 1, 3)
        # (what 0 stands for, read in the field itself)
        self.force_sf.setSpecialValueText("1 (none)")
        self.force_sf_neg.setSpecialValueText("as +")
        self.def_sf_neg.setSpecialValueText("as +")
        self.p_k.valueChanged.connect(self._changed)
        cleft.addWidget(sg)
        # ---- Acceptance Criteria (Plastic Rotation/SF), both sides
        ag = self.agroup = QtWidgets.QGroupBox("Acceptance criteria")
        al = QtWidgets.QGridLayout(ag)
        al.setContentsMargins(6, 4, 6, 4)
        al.setVerticalSpacing(3)
        al.addWidget(QtWidgets.QLabel("Positive"), 0, 2)
        al.addWidget(QtWidgets.QLabel("Negative"), 0, 3)
        self.acc_pos, self.acc_neg = [], []
        for r, (lab, key) in enumerate((("Immediate Occupancy", "<IO"), ("Life Safety", "IO to LS"),
                                        ("Collapse Prevention", "LS to CP")), start=1):
            sw = QtWidgets.QLabel()
            sw.setFixedSize(22, 14)
            col = PERF_COLOURS[key]
            sw.setStyleSheet(f"background: rgb({col.red()}, {col.green()}, {col.blue()}); border: 1px solid #555;")
            al.addWidget(sw, r, 0)
            al.addWidget(QtWidgets.QLabel(lab), r, 1)
            for side, lst in ((2, self.acc_pos), (3, self.acc_neg)):
                b = spin(0.0, 1e6, 5, f"{lab}: plastic deformation / deformation SF")
                _narrow(b, width=110)
                b.valueChanged.connect(self._changed)
                al.addWidget(b, r, side)
                lst.append(b)
        self.show_acc = QtWidgets.QCheckBox("Show IO / LS / CP on the graph")
        self.show_acc.toggled.connect(self._changed)
        al.addWidget(self.show_acc, 4, 0, 1, 4)
        cleft.addWidget(ag)
        # (kept names: a side's group, table and IO / LS / CP boxes)
        self.tab_pos = (dg, self.pts, self.acc_pos)
        self.tab_neg = (dg, self.pts, self.acc_neg)
        cleft.addWidget(self._brittle_group())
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
        cleft.addStretch(1)
        # ---- Type
        tg = self.typegroup = QtWidgets.QGroupBox("Curve type")
        tl_ = QtWidgets.QGridLayout(tg)
        tl_.setContentsMargins(6, 4, 6, 4)
        tl_.setVerticalSpacing(3)
        self.type_def = QtWidgets.QRadioButton("Moment - Rotation")
        self.type_alt = QtWidgets.QRadioButton("Moment - Curvature")
        self.type_def.setChecked(True)
        self.curve_len = spin(0.0, 1e6, 4, "The hinge length: rotation = curvature x length (strain x length)")
        _narrow(self.curve_len, width=96)
        self.curve_rel = QtWidgets.QCheckBox("Relative to the frame length")
        self.curve_rel.setToolTip("The length as a part of the frame's length")
        self.curve_len_label = QtWidgets.QLabel("Hinge length")
        tl_.addWidget(self.type_def, 0, 0, 1, 2)
        tl_.addWidget(self.type_alt, 1, 0, 1, 2)
        tl_.addWidget(self.curve_len_label, 2, 0)
        tl_.addWidget(self.curve_len, 2, 1)
        tl_.addWidget(self.curve_rel, 3, 1)
        cright.addWidget(tg)
        # ---- Load Carrying Capacity Beyond Point E
        eg = self.egroup = QtWidgets.QGroupBox("After point E")
        el_ = QtWidgets.QGridLayout(eg)
        el_.setContentsMargins(6, 4, 6, 4)
        el_.setVerticalSpacing(3)
        self.after_drop = QtWidgets.QRadioButton("Force drops (to the residual)")
        self.after_extra = QtWidgets.QRadioButton("Last segment extended")
        self.after_drop.setChecked(True)
        self.residual = spin(0.0, 1.0, 2, "Force left after E, as a part of E's (0: drops to zero as ETABS)")
        self.residual.setSuffix(" of E")
        _narrow(self.residual, width=80)
        el_.addWidget(self.after_drop, 0, 0)
        el_.addWidget(QtWidgets.QLabel("Residual"), 0, 1)
        el_.addWidget(self.residual, 0, 2)
        el_.addWidget(self.after_extra, 1, 0, 1, 3)
        cright.addWidget(eg)
        # ---- Hysteresis Type and Parameters (CSI Analysis Reference Manual, Hysteresis Models)
        hg = self.hgroup = QtWidgets.QGroupBox("Hysteresis (cyclic behaviour)")
        hl = QtWidgets.QVBoxLayout(hg)
        hl.setContentsMargins(6, 4, 6, 4)
        hrow = QtWidgets.QHBoxLayout()
        hrow.addWidget(QtWidgets.QLabel("Hysteresis"))
        self.hyst = QtWidgets.QComboBox()
        for h in HYSTERESIS_TYPES:
            self.hyst.addItem(h)
        for h, why in HYSTERESIS_PENDING.items():
            self.hyst.addItem(h)
            it = self.hyst.model().item(self.hyst.count() - 1)
            it.setEnabled(False)
            it.setToolTip(why)
        self.hyst.setToolTip("Cyclic behaviour of the hinge (CSI's hysteresis models)")
        hrow.addWidget(self.hyst, 1)
        hl.addLayout(hrow)
        self.hstack = QtWidgets.QStackedWidget()
        none = QtWidgets.QLabel("No parameters for this model")
        none.setWordWrap(True)
        none.setAlignment(QtCore.Qt.AlignCenter)
        self.hstack.addWidget(none)
        brb = QtWidgets.QWidget()
        bl = QtWidgets.QGridLayout(brb)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.addWidget(QtWidgets.QLabel("Positive"), 0, 1)
        bl.addWidget(QtWidgets.QLabel("Negative"), 0, 2)
        self.brb_w = {}
        for r, (key, lab, lo, hi, val, tip) in enumerate((
                ("h", "Hardening factor h", 1.0, 100.0, 1.0, "h >= 1 at full hardening"),
                ("x2", "Max plastic def. x2 / SF", 0.0, 1e6, 1.0, "full hardening at x2 times the deformation SF"),
                ("x4", "Accumulated x4 / SF", 0.0, 1e6, 1.0, "full hardening at x4 times the deformation SF "
                                                             "(accumulated plastic deformation)"),
                ("a", "Accumulated weight a", 0.0, 1.0, 0.0, "0 <= a <= 1 (small or zero recommended)")), start=1):
            bl.addWidget(QtWidgets.QLabel(lab), r, 0)
            for c, side in ((1, "pos"), (2, "neg")):
                w = spin(lo, hi, 4, tip)
                w.setValue(val)
                _narrow(w, width=80)
                w.valueChanged.connect(self._changed)
                bl.addWidget(w, r, c)
                self.brb_w[f"{key}_{side}"] = w
        self.hstack.addWidget(brb)
        conc = QtWidgets.QWidget()
        cl_ = QtWidgets.QGridLayout(conc)
        cl_.setContentsMargins(0, 0, 0, 0)
        self.conc_f = spin(0.0, 1.0, 3, "Energy degradation factor f: 0 a clean gap, 1 the most energy")
        _narrow(self.conc_f, width=80)
        self.conc_f.valueChanged.connect(self._changed)
        cl_.addWidget(QtWidgets.QLabel("Energy degradation factor f"), 0, 0)
        cl_.addWidget(self.conc_f, 0, 1)
        self.hstack.addWidget(conc)
        piv = QtWidgets.QWidget()
        pl_ = QtWidgets.QGridLayout(piv)
        pl_.setContentsMargins(0, 0, 0, 0)
        self.piv_w = {}
        for r, (key, lab, lo, hi, val, tip) in enumerate(PIVOT_PARAMS):
            w = spin(lo, hi, 4, tip)
            w.setValue(val)
            _narrow(w, width=80)
            w.valueChanged.connect(self._changed)
            pl_.addWidget(QtWidgets.QLabel(lab), r // 2, 2 * (r % 2))
            pl_.addWidget(w, r // 2, 2 * (r % 2) + 1)
            self.piv_w[key] = w
        self.hstack.addWidget(piv)
        deg = QtWidgets.QWidget()
        dl_ = QtWidgets.QGridLayout(deg)
        dl_.setContentsMargins(0, 0, 0, 0)
        dl_.addWidget(QtWidgets.QLabel("Positive"), 0, 1)
        dl_.addWidget(QtWidgets.QLabel("Negative"), 0, 2)
        self.deg_w = {}
        for r, (key, lab, lo, hi, val, tip) in enumerate(DEGRADING_SIDE, start=1):
            dl_.addWidget(QtWidgets.QLabel(lab), r, 0)
            for c, side in ((1, "pos"), (2, "neg")):
                w = spin(lo, hi, 4, tip)
                w.setValue(val)
                _narrow(w, width=80)
                w.valueChanged.connect(self._changed)
                dl_.addWidget(w, r, c)
                self.deg_w[f"{key}_{side}"] = w
        r0 = len(DEGRADING_SIDE) + 1
        for key, lab, val, tip in (("s", "Stiffness degradation s", 0.0, "0 all elastic degradation, 1 all stiffness"),
                                   ("w", "Larger-smaller weight w", 0.0, "usually 0 (the smaller side's factor)")):
            w = spin(0.0, 1.0, 4, tip)
            w.setValue(val)
            _narrow(w, width=80)
            w.valueChanged.connect(self._changed)
            dl_.addWidget(QtWidgets.QLabel(lab), r0, 0)
            dl_.addWidget(w, r0, 1)
            self.deg_w[key] = w
            r0 += 1
        self.hstack.addWidget(deg)
        hl.addWidget(self.hstack)
        cright.addWidget(hg)
        # (21 Dec 2026) P-M interaction: My follows the axial force (concrete columns)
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
        cright.addWidget(pg)
        # a standard's table as the source: its inputs
        self.tablegroup = QtWidgets.QGroupBox("Standard's Table")
        tgl = QtWidgets.QVBoxLayout(self.tablegroup)
        tgl.setContentsMargins(6, 4, 6, 4)
        tgl.addWidget(self._table_group())
        cright.addWidget(self.tablegroup)
        cright.addStretch(1)
        self.note = _OneLineLabel()
        self.note.setStyleSheet("color: palette(dark);")
        right.addWidget(self.note)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        right.addWidget(bb)
        lay.addLayout(right, 3)
        for w in (self.force_sf, self.def_sf, self.force_sf_neg, self.def_sf_neg, self.residual, self.curve_len):
            w.valueChanged.connect(self._changed)
        for w in (self.dof, self.hyst):
            w.currentIndexChanged.connect(self._changed)
        for w in (self.unsym, self.after_drop, self.after_extra, self.type_alt, self.curve_rel, self.use_yd):
            w.toggled.connect(self._changed)
        self.yield_member.toggled.connect(self._table_changed)
        for w in (self.extra_bc, self.extra_cd):
            w.toggled.connect(self._extra_changed)
        self.b_brittle.toggled.connect(self._behavior_changed)
        self.source.currentIndexChanged.connect(self._source_changed)
        self._fill(edit)
        if edit is not None:
            for w in self._left_widgets:
                if w is not None:
                    w.setVisible(False)
            self.setWindowTitle(f"Hinge Property Data for {edit}")
        self._sized = False

    def showEvent(self, ev):  # noqa: N802 (Qt)
        super().showEvent(ev)
        if not self._sized:  # (the first show: the compact size, never below what the content needs)
            self._sized = True
            w, h = (900, 640) if self.single is not None else (1150, 660)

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
        # (22 Dec 2026) each member's own values: the steel's unbraced length, the section's held to the table
        self.t_lb = spin(0.0, 1.0, 2, 0.05, "Steel: unbraced length Lb / member length, for lateral-torsional buckling; "
                                            "0: braced")
        self.t_lb.setSpecialValueText("braced")
        self.t_cap = check("Not over the table")
        self.t_cap.setToolTip("Section analysis: C, IO, LS, CP at most the table's (AISC 342-22 / ASCE 41-17), which come "
                              "from tests")
        self.t_rows = []
        for r, (lab, w) in enumerate((("Member", self.t_member), ("Controlled by", self.t_mode),
                                       ("Component", self.t_primary), ("(rho - rho')/rho_bal", self.t_rho),
                                       ("Stirrups", self.t_conf), ("P/(Ag f'c)", self.t_p), ("rho = Av/(bw s)", self.t_rho_t),
                                       ("V/(bw d sqrt f'c)", self.t_v), ("", self.t_close), ("", self.t_hoops),
                                       ("NC by", self.t_expr), ("av", self.t_av), ("Lv / clear length", self.t_lv),
                                       ("", self.t_detail), ("Lb / L", self.t_lb), ("", self.t_cap))):
            lw = QtWidgets.QLabel(lab)
            f.addWidget(lw, r // 2, (r % 2) * 2)
            f.addWidget(w, r // 2, (r % 2) * 2 + 1)
            self.t_rows.append((lw, w))
        self.t_row = QtWidgets.QLabel("")
        self.t_row.setWordWrap(True)
        f.addWidget(self.t_row, 9, 0, 1, 4)
        return g

    def _table_dict(self) -> dict:
        return {"standard": self.source.currentData(), "member": self.t_member.currentData(),
                "mode": self.t_mode.currentData(), "primary": bool(self.t_primary.currentData()),
                "rho_ratio": self.t_rho.value(), "conforming": bool(self.t_conf.currentData()),
                "v_index": self.t_v.value(), "s_close": self.t_close.isChecked(), "p_ratio": self.t_p.value(),
                "rho_t": self.t_rho_t.value(), "hoops_ok": self.t_hoops.isChecked(),
                "detailing": self.t_detail.isChecked(), "expression": self.t_expr.currentData(),
                "av": self.t_av.value(), "lv_ratio": self.t_lv.value(),
                "lb_ratio": self.t_lb.value(), "cap_table": self.t_cap.isChecked()}

    def _set_table(self, tb: dict):
        t = dict(HD.TABLE_DEFAULTS)
        t.update(tb or {})
        for c, k in ((self.t_member, "member"), (self.t_mode, "mode"), (self.t_primary, "primary"),
                     (self.t_conf, "conforming")):
            i = c.findData(t[k])
            c.setCurrentIndex(max(i, 0))
        for s, k in ((self.t_rho, "rho_ratio"), (self.t_v, "v_index"), (self.t_p, "p_ratio"), (self.t_rho_t, "rho_t"),
                     (self.t_av, "av"), (self.t_lv, "lv_ratio"), (self.t_lb, "lb_ratio")):
            s.setValue(float(t[k]))
        self.t_close.setChecked(bool(t["s_close"]))
        self.t_hoops.setChecked(bool(t["hoops_ok"]))
        self.t_detail.setChecked(bool(t["detailing"]))
        self.t_cap.setChecked(bool(t["cap_table"]))
        self.t_expr.setCurrentIndex(max(self.t_expr.findData(t["expression"]), 0))

    def _rule_shown(self, *_):
        """(22 Dec 2026) the typed length or the rule's inputs."""
        r = self.f_rule.currentData() or ""
        self.f_lp.setEnabled(not r)
        self.f_lc.setEnabled(bool(r))
        self.f_fye.setEnabled(r == "PCK2007")

    def _is_table(self) -> bool:
        return self.source.currentData() not in ("user", "auto")

    # ETABS's words for each DOF: (force, deformation) of Moment-Rotation and of the second type
    _WORDS = {"M": (("Moment", "Rotation"), ("Moment", "Curvature")), "PV": (("Force", "Displacement"),
                                                                            ("Stress", "Strain")),
              "T": (("Moment", "Rotation"), None)}

    def _dof_kind(self) -> str:
        d = self.dof.currentText()
        return "M" if d in ("M2", "M3") else ("PV" if d in ("P", "V2", "V3") else "T")

    def _words(self):
        w = self._WORDS[self._dof_kind()]
        alt = self.type_alt.isChecked() and w[1] is not None
        return w[1] if alt else w[0]

    def _units(self):
        """(force SF unit, deformation SF unit) shown beside the scale factors."""
        U = self.doc.model.units
        k = self._dof_kind()
        alt = self.type_alt.isChecked() and k != "T"
        if k == "PV":
            return (U.label("stress"), "") if alt else (U.label("force"), U.label("length"))
        return U.label("moment"), (f"1/{U.label('length')}" if alt else "rad")

    def _shown(self):
        """Which parts show / are typed, from the source, the DOF, the type and the behaviour."""
        pmm = self.dof.currentText() in ("PMM", "FPM3")
        self.fgroup.setVisible(pmm)
        if pmm:  # (a fiber hinge: no curve, table, scale factors or brittle behaviour)
            for g in (self.tablegroup, self.sfgroup, self.dgroup, self.agroup, self.bgroup, self.pmgroup,
                      self.typegroup, self.egroup, self.hgroup):
                g.setVisible(False)
            self.b_brittle.setEnabled(False)
            self.source.setEnabled(False)
            return
        self.source.setEnabled(True)
        on = self._is_table()
        brittle = self.b_brittle.isChecked()
        self.tablegroup.setVisible(on)
        self.tgroup.setVisible(on)
        for g in (self.dgroup, self.agroup, self.typegroup, self.egroup, self.hgroup):
            g.setVisible(not brittle)
        self.sfgroup.setVisible(True)
        self.bgroup.setVisible(brittle)
        self.b_brittle.setEnabled(not on)
        k = self._dof_kind()
        # Type: the second kind (curvature / strain) for M2 M3 and P V2 V3; a table's curve is a rotation
        alt_ok = k != "T" and not on and not brittle
        if not alt_ok and self.type_alt.isChecked():
            self.type_def.setChecked(True)
        f_w, d_w = self._words()
        tw = self._WORDS[k]
        self.type_def.setText(f"{tw[0][0]} - {tw[0][1]}")
        self.type_alt.setText(f"{tw[1][0]} - {tw[1][1]}" if tw[1] else "")
        self.type_alt.setVisible(tw[1] is not None)
        self.type_alt.setEnabled(alt_ok)
        alt = self.type_alt.isChecked()
        for w in (self.curve_len, self.curve_rel, self.curve_len_label):
            w.setEnabled(alt)
        self.pts.setHorizontalHeaderLabels(["Point", f"{f_w}/SF", f"{d_w}/SF"])
        self.sfgroup.setTitle(f"Scale factors: {f_w.lower()} and {d_w.lower()}")
        self.agroup.setTitle(f"Acceptance criteria (plastic {d_w.lower()} / SF)")
        fu, du = self._units()
        self.f_unit.setText(fu)
        self.d_unit.setText(du)
        beam = self.t_member.currentData() == "beam"
        shear = self.t_mode.currentData() == "shear"
        en = on and HD.member_based({"standard": self.source.currentData()})
        show = {self.t_rho: beam and not shear, self.t_conf: beam and not shear, self.t_close: beam and shear,
                self.t_p: not beam, self.t_rho_t: not beam, self.t_hoops: not beam,
                self.t_v: not (beam and shear) and not (not beam and shear)}
        if en:  # (EN 1998-3: flexure; its values from each member)
            show = {w: False for w in show}
            show.update({self.t_p: not beam, self.t_mode: False})
        own = on and self.source.currentData() in HD.MEMBER_STANDARDS
        for w in (self.t_detail, self.t_expr, self.t_av):
            show[w] = en and not own
        show[self.t_lv] = en
        show[self.t_lb], show[self.t_cap] = own, self.source.currentData() == HD.MEMBER_SECTION
        if own:  # (each member's own kind, gravity P and strengths)
            show.update({self.t_member: False, self.t_primary: False, self.t_p: False})
        if en and not self.yield_member.isChecked():
            self.yield_member.setChecked(True)
        self.yield_member.setEnabled(not en and not brittle)
        for g in (self.dgroup, self.agroup, self.typegroup, self.egroup):
            g.setVisible(not brittle and not own)  # (nothing in them to read or set)
        for lw, w in self.t_rows:
            if w is self.t_lv:
                lw.setText("LC / L" if own else "Lv / clear length")
            vis = show.get(w, True)
            lw.setVisible(vis)
            w.setVisible(vis)
        sym = not self.unsym.isChecked()
        self.pts.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers if on else
                                 QtWidgets.QAbstractItemView.AllEditTriggers)
        for b in self.acc_pos:
            b.setReadOnly(on)
        for b in self.acc_neg:
            b.setReadOnly(on or sym)
            b.setEnabled(not sym)
        from_member = self.yield_member.isChecked()
        self.yield_member.setText(f"Use Yield {f_w}")
        self.use_yd.setText(f"Use Yield {d_w}\n(Steel Objects Only)")
        self.use_yd.setEnabled(not on and not brittle and not alt
                               and self.dof.currentText() in ("M2", "M3", "P", "V2", "V3", "T"))
        self.p_row.setVisible(self.dof.currentText() == "P")
        self.p_buck.setEnabled(from_member and not brittle and not alt)
        self.p_k.setEnabled(from_member and not brittle and not alt and self.p_buck.isChecked())
        self.p_k_label.setEnabled(self.p_k.isEnabled())
        if not self.use_yd.isEnabled() and self.use_yd.isChecked():
            self.use_yd.setChecked(False)
        yd = self.use_yd.isChecked()
        for w_, own, ok in ((self.def_sf, yd, not on and not brittle),
                            (self.def_sf_neg, yd and not sym, not on and not brittle and not sym),
                            (self.force_sf_neg, from_member and not sym, not on and not sym),
                            (self.force_sf, from_member, True)):
            w_.computed(own)
            w_.setEnabled(ok and not own)
        self.sym.setEnabled(not on)
        self.unsym.setEnabled(not on)
        self.extra_bc.setEnabled(not on)
        self.extra_cd.setEnabled(not on)
        pm_ok = self.dof.currentText() in ("M2", "M3") and not brittle
        self.pmgroup.setVisible(pm_ok)
        self.pm_p.setEnabled(self.pm_on.isChecked() and not on)
        self.pm_p_label.setText("P: gravity" if own else "P: the row's" if on else f"P [{self.doc.model.units.label('force')}]")
        self.pm_p_label.setToolTip("The axial force of the curve: the table row's P/(Ag f'c)" if on else
                                   "The axial force the curve is for (compression +)")
        hi = {"BRB Hardening": 1, "Concrete": 2, "Pivot": 3, "Degrading": 4}.get(self.hyst.currentText(), 0)
        self.hstack.setCurrentIndex(hi)
        if from_member:
            self.force_label.setText("My: from each member" if k == "M" else f"{f_w}: from each member")
            self.force_sf.setToolTip("Worked out for each member end (Generated... lists them)")
        elif on or brittle:
            self.force_label.setText("My (yield moment)" if on else "Yield force (Force SF)")
            self.force_sf.setToolTip("The member's yield moment: the table's curve is in My" if on else
                                     "The force the maximum is a part of")
        else:
            self.force_label.setText(f"{f_w} SF")
            self.force_sf.setToolTip("Forces of the curve times this (0: the curve's forces as they are)")
        self.def_label.setText(f"{d_w} SF")
        steel_use = (from_member and (not on or own)) or yd
        self.yfac.setEnabled(steel_use)
        self.yfac_label.setEnabled(steel_use)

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
        elif p.points and not any(abs(d) > 0 for d, _f in p.points):
            # (22 Dec 2026) from each member's own values to typed ones: there is no curve yet - the starting one, which
            # Check Model names until it is changed
            from ..engine.nonlinear.hinge_place import USER_START as START
            p.points, p.acceptance = list(START["points"]), tuple(START["acceptance"])
            self._loading = True
            self._show_points(p)
            self._loading = False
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

    # ---- the points of both sides in one table, as ETABS: E- D- C- B- A B C D E
    _PT_COLOURS = {"A": (200, 200, 200), "B": (0, 220, 0), "BC": (150, 230, 150), "C": (0, 230, 230),
                   "CD": (150, 230, 230), "D": (230, 0, 230), "E": (230, 0, 0)}

    def _rows(self, labels):
        return [(lab, -1) for lab in reversed(labels)] + [("A", 0)] + [(lab, 1) for lab in labels]

    def _fill_pts(self, pos, neg, labels):
        """Rows of both sides: (force, plastic deformation) as typed (the negative side with its sign)."""
        t = self.pts
        sym = neg is None
        neg = neg if neg is not None else pos
        rows = self._rows(labels)
        t.blockSignals(True)
        t.setRowCount(len(rows))
        grey = QtGui.QColor(225, 225, 225)
        for r, (lab, side) in enumerate(rows):
            name = lab + ("-" if side < 0 else "")
            it = QtWidgets.QTableWidgetItem(name)
            it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
            it.setBackground(QtGui.QColor(*self._PT_COLOURS.get(lab, (240, 240, 240))))
            t.setItem(r, 0, it)
            if side == 0:
                vals = (0.0, 0.0)
            else:
                pts_ = pos if side > 0 else neg
                i = labels.index(lab)
                d, f = pts_[i] if i < len(pts_) else (0.0, 0.0)
                vals = (side * abs(f), side * abs(d)) if side < 0 else (f, d)
            for c, v in enumerate(vals, start=1):
                x = QtWidgets.QTableWidgetItem(_num(v, ".6g"))
                if side == 0 or (side < 0 and sym):
                    x.setFlags(x.flags() & ~QtCore.Qt.ItemIsEditable)
                    x.setBackground(grey)
                t.setItem(r, c, x)
        t.blockSignals(False)
        hh = t.horizontalHeader().sizeHint().height() or 24
        t.setMinimumHeight(min(hh + 20 * len(rows) + 6, 300))

    def _read_side(self, side):
        """(plastic deformation, force) magnitudes of a side from the table, B first."""
        out = []
        labels = self._labels()
        rows = self._rows(labels)
        for lab in labels:
            r = rows.index((lab, side))
            try:
                f = float(self.pts.item(r, 1).text().replace(",", ""))
                d = float(self.pts.item(r, 2).text().replace(",", ""))
            except (AttributeError, ValueError):
                d = f = 0.0
            out.append((abs(d), abs(f)) if side < 0 else (d, f))
        return out

    @staticmethod
    def _kind_text(p: HingeProperty) -> str:
        if p.is_pmm:
            return f"Fiber P-M2-M3 · {p.fiber_section or 'from the member'}"
        std = (p.table or {}).get("standard", "")
        src = "Auto" if p.generated else (std if std in HD.MEMBER_STANDARDS else f"{std} table" if p.table else "User")
        if p.dof.upper() in ("PARS", "PARC") and not p.generated:
            src = {"table": "Table", "section": "Section analysis"}.get((p.par or {}).get("limits"), src)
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
        if p.is_pmm or p.is_interacting:  # (fiber / interacting hinges: no backbone typed here)
            self.dof.addItem(p.dof) if self.dof.findText(p.dof) < 0 else None
        self.name.setText(name)
        self.dof.setCurrentText(p.dof)
        self.force_sf.setValue(p.force_sf or 0.0)
        self.def_sf.setValue(p.deformation_sf or 0.0)
        self.force_sf_neg.setValue(getattr(p, "force_sf_neg", 0.0) or 0.0)
        self.def_sf_neg.setValue(getattr(p, "deformation_sf_neg", 0.0) or 0.0)
        self.hyst.setCurrentText(p.hysteresis if self.hyst.findText(p.hysteresis) >= 0 else "Takeda")
        hp = dict(getattr(p, "hyst_params", {}) or {})
        for k, w in self.brb_w.items():
            w.setValue(float(hp.get(k, {"h": 1.0, "x2": 1.0, "x4": 1.0, "a": 0.0}[k.split("_")[0]])))
        self.conc_f.setValue(float(hp.get("f", 0.0)))
        for key, _lab, _lo, _hi, val, _tip in PIVOT_PARAMS:
            self.piv_w[key].setValue(float(hp.get(key, val)))
        for key, _lab, _lo, _hi, val, _tip in DEGRADING_SIDE:
            for side in ("pos", "neg"):
                self.deg_w[f"{key}_{side}"].setValue(float(hp.get(f"{key}_{side}", val)))
        for key in ("s", "w"):
            self.deg_w[key].setValue(float(hp.get(key, 0.0)))
        kind = getattr(p, "curve_kind", "") or ""
        (self.type_alt if kind else self.type_def).setChecked(True)
        rel = bool(getattr(p, "curve_length_relative", True))
        self.curve_rel.setChecked(rel)
        self.curve_len.setValue(float(getattr(p, "curve_length_rel", 0.1) if rel else getattr(p, "curve_length_abs", 0.0)))
        self.use_yd.setChecked(bool(getattr(p, "use_yield_deformation", False)))
        self.yfac.setValue(float(getattr(p, "yield_factor", 1.0) or 1.0))
        self.p_buck.setChecked(getattr(p, "compression_yield", "") == "buckling")
        self.p_k.setValue(float(getattr(p, "buckling_k", 1.0) or 1.0))
        self.show_acc.setChecked(bool(getattr(p, "show_acceptance", True)))
        self.residual.setValue(p.residual or 0.0)
        (self.after_drop if p.drop_after_e else self.after_extra).setChecked(True)
        self.unsym.setChecked(p.points_neg is not None)
        self.sym.blockSignals(True)
        self.sym.setChecked(p.points_neg is None)
        self.sym.blockSignals(False)
        brittle = getattr(p, "behavior", "ductile") == "brittle"
        (self.b_brittle if brittle else self.b_ductile).setChecked(True)
        labels = list(p.point_labels or POINT_NAMES)
        self.extra_bc.setChecked("BC" in labels)
        self.extra_cd.setChecked("CD" in labels)
        self._fill_pts(p.points or [], p.points_neg, labels)
        for boxes, acc in ((self.acc_pos, p.acceptance), (self.acc_neg, p.acceptance_neg or p.acceptance)):
            for b, v in zip(boxes, (acc if not brittle else None) or (0.0, 0.0, 0.0)):
                b.blockSignals(True)
                b.setValue(v)
                b.blockSignals(False)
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
        elif p.table and p.table.get("standard") in HD.MEMBER_STANDARDS:
            self.t_row.setText(self._own_text())
        self.note.setText(p.generated or ("" if p.table else
                                          ((getattr(p, "source_info", {}) or {}).get("defaults") or "Typed (Manual)")))
        self._loading = False
        self._refresh()

    def _own_text(self) -> str:
        return ("At each member's gravity P (QD + 0.25 QL + QS)" + (
            "; Priestley et al. 2007, flexure and shear" if self.source.currentData() == HD.MEMBER_SECTION else "")
            + ". Generated... lists the values.")

    def _row_text(self, vals, row):
        self.t_row.setText(f"{row}: a {vals[0]:.4g}, b {vals[1]:.4g}, c {vals[2]:.3g}, IO {vals[3]:.4g}, "
                           f"LS {vals[4]:.4g}, CP {vals[5]:.4g}")

    def _read(self, tab):
        g, t, boxes = tab
        pts = self._read_side(1 if tab is self.tab_pos else -1)
        acc = tuple(b.value() for b in boxes)
        return pts, (acc if any(acc) else None)

    def _store(self):
        if self.current is None or self.current not in self.props:
            return
        p = self.props[self.current]
        if p.is_interacting:  # (its own window: InteractingHingeDialog; nothing stored from this one)
            return
        if self.dof.currentText() in ("PMM", "FPM3"):
            acc = tuple(b.value() for b in self.f_acc)
            sec = self.f_sec.currentData() or ""
            new = dict(dof=self.dof.currentText(), fiber_section=sec or None, fiber_from_member=not sec,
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
        kind = ""
        if self.type_alt.isChecked() and not self.type_alt.isHidden() and self._dof_kind() != "T":
            kind = "curvature" if self._dof_kind() == "M" else "strain"
        hyst = self.hyst.currentText()
        hp = {}
        if hyst == "BRB Hardening":
            hp = {k: w.value() for k, w in self.brb_w.items()}
        elif hyst == "Concrete":
            hp = {"f": self.conc_f.value()}
        elif hyst == "Pivot":
            hp = {k: w.value() for k, w in self.piv_w.items()}
        elif hyst == "Degrading":
            hp = {k: w.value() for k, w in self.deg_w.items()}
        rel = self.curve_rel.isChecked()
        new = dict(dof=self.dof.currentText(), force_sf=self.force_sf.value(), deformation_sf=self.def_sf.value(),
                   hysteresis=hyst, residual=self.residual.value(),
                   drop_after_e=self.after_drop.isChecked(), behavior="brittle" if brittle else "ductile",
                   curve_kind=kind if not brittle else "", curve_length_relative=rel,
                   curve_length_rel=self.curve_len.value() if rel else p.curve_length_rel,
                   curve_length_abs=p.curve_length_abs if rel else self.curve_len.value(),
                   use_yield_deformation=self.use_yd.isChecked() and not brittle, hyst_params=hp,
                   yield_factor=self.yfac.value(), show_acceptance=self.show_acc.isChecked(),
                   compression_yield="buckling" if (self.p_buck.isChecked() and self.dof.currentText() == "P"
                                                    and not brittle) else "",
                   buckling_k=self.p_k.value())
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
                self.t_row.setText(self._own_text() if tb["standard"] in HD.MEMBER_STANDARDS else
                                   "EN 1998-3 Annex A: theta_y (A.10a), NC " + ("(A.3)" if tb["expression"] == "A.3"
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
                new.update(table={}, yield_from_member=self.yield_member.isChecked())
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
        self._fill_pts(p.points, p.points_neg, list(p.point_labels or POINT_NAMES))
        for b, v in zip(self.acc_pos, p.acceptance or (0.0, 0.0, 0.0)):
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
        if p.table and p.table.get("standard") in HD.MEMBER_STANDARDS:
            self.plot.set_data([], message="Each member's own curve - see Generated...")
            return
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
        for acc, sg in (((p.acceptance, 1), (p.acceptance_neg if p.points_neg else None, -1))
                        if getattr(p, "show_acceptance", True) else ()):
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
        f_w, d_w = self._words()
        self.plot.set_data(series, f"Plastic {d_w.lower()}{' / SF' if p.deformation_sf else ''}",
                           f"{f_w}{' / SF' if p.force_sf else ''}", marks)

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


# (23 Dec 2026) ETABS's hinge types (the DOF list of Hinge Property Data, Codex's screen 03-dof-list) -> ours;
# None: listed, not done yet (said in the tooltip)
HINGE_TYPES = (("Axial P", "P"), ("Shear V2", "V2"), ("Shear V3", "V3"), ("Torsion T", "T"), ("Moment M2", "M2"),
               ("Moment M3", "M3"), ("Interacting M2-M3", "M2-M3"), ("Interacting P-M2", "P-M2"),
               ("Interacting P-M3", "P-M3"), ("Interacting P-M2-M3", "IPMM"),
               ("Parametric Concrete P-M2-M3", "PARC"), ("Parametric Steel P-M2-M3", "PARS"),
               ("Fiber P-M3", "FPM3"), ("Fiber P-M2-M3", "PMM"))
HINGE_TYPE_PENDING: Dict[str, str] = {}


def hinge_type_text(p: HingeProperty) -> str:
    for txt, code in HINGE_TYPES:
        if code == p.dof:
            return txt
    return "Fiber P-M2-M3" if p.is_pmm else p.dof


# (23 Dec 2026) ETABS's Default For Added Hinges (its help): steel from FEMA 273, concrete from ATC-40, read
# from the documents (NAS International: fema273.pdf, ATC 40 Vol. 1) and checked against the page images.
# Ratios d, e of FEMA 273 are total deformation / yield (Figure 5-1, B at 1): plastic = d - 1, e - 1, the
# limits IO / LS / CP (primary) the same way (0 when under 1).  3 % strain hardening B-C (FEMA 273 5.4.2.2,
# "3% of the elastic slope": C = 1 + 0.03 (d - 1)); concrete C 1.1 (ETABS's help: 10 % hardening).
# Whether ETABS shows exactly these numbers: Codex's check C2 (reports/Claude-60-Progress/
# codex-brief-etabs-hinge-20261223.md).
FEMA273_STEEL = {
    # FEMA 273 Table 5-4 (p. 5-16) beams a. (b/2tf < 52/sqrt(Fye)): d 10, e 12, c 0.6; IO 2, LS 7, CP 9
    "M": dict(points=[(0.0, 1.0), (9.0, 1.27), (9.0, 0.6), (11.0, 0.6)], acceptance=(1.0, 6.0, 8.0),
              src="FEMA 273 Table 5-4 beams a. (d 10, e 12, c 0.6; IO 2, LS 7, CP 9), Eq. 5-1 / 5-3, 3% hardening"),
    # Table 5-8 (p. 5-28) braces in tension: d 12, e 15, c 0.8; IO 1, LS 8, CP 10;
    # braces in compression c. W or I shape (d, e over the deformation at buckling): d 1, e 9, c 0.2;
    # IO 0.8, LS 6, CP 8
    "P": dict(points=[(0.0, 1.0), (11.0, 1.33), (11.0, 0.8), (14.0, 0.8)], acceptance=(0.0, 7.0, 9.0),
              points_neg=[(0.0, 1.0), (0.0, 1.0), (0.0, 0.2), (8.0, 0.2)], acceptance_neg=(0.0, 5.0, 7.0),
              src="FEMA 273 Table 5-8 braces in tension (d 12, e 15, c 0.8) and in compression c. W or I "
                  "(d 1, e 9, c 0.2; force Pcr, 5.5.2.3), 3% hardening in tension"),
    # Table 5-8 (p. 5-29) link beam a. (2MCE/eVCE <= 1.6): d 16, e 18, c 0.8; IO 1.5, LS 12, CP 15
    "V": dict(points=[(0.0, 1.0), (15.0, 1.45), (15.0, 0.8), (17.0, 0.8)], acceptance=(0.5, 11.0, 14.0),
              src="FEMA 273 Table 5-8 link beam a. (d 16, e 18, c 0.8; IO 1.5, LS 12, CP 15), Vy Eq. 5-8, "
                  "3% hardening; the yield displacement Vy / (12 E I / L^3) (ETABS: 0.01 rad - Codex C3)"),
}
# ATC-40 Table 9-6 (p. 9-48) beams controlled by flexure, the 4 conforming rows averaged (ETABS's help):
# a (0.025 + 0.02 + 0.02 + 0.015) / 4 = 0.02, b (0.05 + 0.04 + 0.03 + 0.02) / 4 = 0.035, c 0.2; the limits
# Table 11-3 (p. 11-13) primary, same rows: IO 0.005, LS (0.02 + 0.01 + 0.01 + 0.005) / 4 = 0.01125,
# SS (0.025 + 0.02 + 0.02 + 0.015) / 4 = 0.02 (ETABS's CP)
ATC40_CONCRETE_M = dict(points=[(0.0, 1.0), (0.02, 1.1), (0.02, 0.2), (0.035, 0.2)],
                        acceptance=(0.005, 0.01125, 0.02),
                        src="ATC-40 Table 9-6 beams in flexure, conforming rows averaged (a 0.02, b 0.035, c 0.2); "
                            "limits Table 11-3 (IO 0.005, LS 0.01125, SS 0.02); C 1.1")
from ..engine.nonlinear.hinge_place import USER_START  # noqa: E402 (Check Model reads it too)


def _si_scale(units, q: str, si: float) -> float:
    """``si`` (SI) in the model's units of quantity ``q``."""
    return si / units.factor(q)


def default_hinge(name: str, kind: str, dof: str = "M3", units=None) -> HingeProperty:
    """(22 Dec 2026) As _default_hinge, the typed scale factors of the user curves the same physical values in
    any units (Codex E2: 1 model unit was 1 m in kN m models, 1 mm in N mm): forces 1 kN (1 kN m), deformations
    1 mm (1 rad) - placeholders to set, no engineering source; the parametric hinges' deformation SFs 1 mm and
    1 rad in place of 0.  Without ``units``: as before (1 model unit)."""
    p = _default_hinge(name, kind, dof)
    if units is None:
        return p
    d = p.dof.upper()
    if d in ("PARS", "PARC"):
        par = dict(p.par or {})
        for k, q, si in (("dsf_Pt", "length", 1e-3), ("dsf_Pc", "length", 1e-3), ("dsf_M2", None, 1.0),
                         ("dsf_M3", None, 1.0)):
            if not par.get(k):
                par[k] = _si_scale(units, q, si) if q else si
        p.par = par
        return p
    if d in INTERACTING_DOFS or d in ("PMM", "FPM3") or p.table:
        return p
    trans = d in ("P", "V2", "V3")
    if not p.use_yield_deformation and p.deformation_sf == 1.0 and trans:
        p.deformation_sf = _si_scale(units, "length", 1e-3)
    if not p.yield_from_member and p.force_sf == 1.0:
        p.force_sf = _si_scale(units, "force" if trans else "moment", 1e3)
    return p


def _default_hinge(name: str, kind: str, dof: str = "M3") -> HingeProperty:
    """(23 Dec 2026) A new property's starting values by the defaults picked and its DOF (ETABS's Default For
    Added Hinges): "steel" FEMA 273 (FEMA273_STEEL; Use Yield Force and Deformation, Kinematic), "concrete"
    ATC-40 for M2 / M3 (yield moment of each member's bars, Takeda), "user" ETABS's own starting curve.  What
    has no source read here (steel T; concrete P, V2, V3, T curves) starts from the user curve and says so;
    concrete V2 / V3 still take Use Yield Force (Vc + Vs)."""
    dof = (dof or "M3").upper()
    # (22 Dec 2026) the standards of New Hinge Property: "aisc342" (steel), "asce4117", "en" (concrete); the DOFs they
    # say nothing of start as the material's others
    conc = kind in ("asce4117", "en")
    if kind == "en" and dof in ("M2", "M3"):
        tb = dict(HD.TABLE_DEFAULTS, standard="EN 1998-3", member="column" if dof == "M2" else "beam")
        return HingeProperty(name, dof, [(0.0, 1.0), (0.0, 1.0), (0.0, 0.0), (0.0, 0.0)], force_sf=1.0, deformation_sf=1.0,
                             hysteresis="Takeda", table=tb, yield_from_member=True,
                             source_info={"defaults": "concrete: EN 1998-3 Annex A, each member", "defaults_kind": kind})
    if kind in ("recommended", "aisc342", "asce4117") and (
            dof in ("M2", "M3") or dof in INTERACTING_DOFS and dof not in ("PARS", "PARC")):
        # (22 Dec 2026, owner) each member's own values by the table for its material (design.hinge_limits)
        return HingeProperty(name, dof, [(0.0, 1.0), (0.0, 1.0), (0.0, 0.0), (0.0, 0.0)], force_sf=0.0,
                             deformation_sf=1.0, hysteresis="Isotropic" if dof in INTERACTING_DOFS else "Takeda",
                             pm_surface="ACI 318 phi 1" if conc else "AISC 342-22", yield_factor=1.10,
                             yield_from_member=not conc or dof in ("M2", "M3"),
                             table={"standard": HD.MEMBER_TABLE, "lb_ratio": 1.0},  # (not known to be braced: at its ends)
                             source_info={"defaults": HD.MEMBER_TABLE, "defaults_kind": kind})
    kind = "concrete" if conc else "steel" if kind == "aisc342" else kind
    if dof in ("PARS", "PARC"):
        # (24 Dec 2026) the scale factors from each member (deformations too for steel); the rest as
        # PARAM_DEFAULTS (shape exponents: ETABS's Help; others ours - Codex C5)
        return HingeProperty(name, dof, list(USER_START["points"]), force_sf=0.0, deformation_sf=1.0,
                             hysteresis="Isotropic", yield_from_member=True, use_yield_deformation=True,
                             par={"limits": "table", "lb": 1.0},  # (owner, 22 Dec 2026: the tables' values first; Lb = L)
                             source_info={"defaults": "parametric: Use Yield Forces and Deformations",
                                          "defaults_kind": kind})
    if dof in INTERACTING_DOFS:
        # (23 Dec 2026) interacting hinges (ETABS's help: steel ASCE 41-13 Eq. 9-4 - one P-M plane; for
        # M2-M3 / P-M2-M3 AISC 342-22 Eq. C3-4, 22 Dec 2026; concrete ACI 318 with phi 1); the curve in radians:
        # concrete ATC-40's, otherwise ETABS's user curve
        d = ATC40_CONCRETE_M if kind in ("concrete", "dpt") else USER_START
        surf = {"steel": "ASCE 41-13 Eq 9-4" if dof in ("P-M2", "P-M3") else "AISC 342-22", "concrete": "ACI 318 phi 1",
                "dpt": "ACI 318 phi 1"}.get(kind, "AISC H1")
        return HingeProperty(name, dof, list(d["points"]), force_sf=0.0, deformation_sf=1.0,
                             acceptance=tuple(d["acceptance"]), hysteresis="Isotropic", pm_surface=surf,
                             yield_from_member=kind == "steel",
                             source_info={"defaults": f"{kind}: {surf}; curve in radians", "defaults_kind": kind})
    if kind == "steel" and dof in ("M2", "M3", "P", "V2", "V3"):
        d = FEMA273_STEEL["M" if dof in ("M2", "M3") else dof[0]]
        p = HingeProperty(name, dof, list(d["points"]), force_sf=0.0, deformation_sf=1.0,
                          acceptance=tuple(d["acceptance"]), hysteresis="Kinematic", yield_from_member=True,
                          use_yield_deformation=True, yield_factor=1.10,
                          source_info={"defaults": "steel: " + d["src"] + "; Fye the material's (else 1.10 fy)",
                                       "defaults_kind": "steel"})
        if "points_neg" in d:
            p.points_neg, p.acceptance_neg = list(d["points_neg"]), tuple(d["acceptance_neg"])
            p.compression_yield = "buckling"
            p.hysteresis = "Takeda"  # (unsymmetric: Kinematic is built on the positive side here)
            p.source_info["defaults"] += "; Takeda (ETABS: Kinematic - two-sided Kinematic pending Codex C1)"
        return p
    if kind == "dpt" and dof in ("M2", "M3"):
        # (owner, 23 Dec 2026: our own code too) DPT 1303-57's table, a conforming beam in flexure, My of
        # each member's bars (the earlier concrete default)
        tb = dict(HD.TABLE_DEFAULTS)
        vals, _row = HD.table_values(tb)
        return HingeProperty(name, dof, HD.table_points(vals), force_sf=1.0, deformation_sf=1.0,
                             acceptance=tuple(vals[3:6]), hysteresis="Takeda", table=tb, yield_from_member=True,
                             source_info={"defaults": "concrete: DPT 1303-57 table (conforming beam in flexure; "
                                                      "change the row in the window)", "defaults_kind": "dpt"})
    if kind == "concrete" and dof in ("M2", "M3"):
        d = ATC40_CONCRETE_M
        return HingeProperty(name, dof, list(d["points"]), force_sf=0.0, deformation_sf=1.0,
                             acceptance=tuple(d["acceptance"]), hysteresis="Takeda", yield_from_member=True,
                             source_info={"defaults": "concrete: " + d["src"], "defaults_kind": "concrete"})
    d = USER_START
    p = HingeProperty(name, dof, list(d["points"]), force_sf=0.0, deformation_sf=1.0,
                      acceptance=tuple(d["acceptance"]), hysteresis="Isotropic", yield_from_member=dof != "T")
    if kind == "steel" and dof == "T":
        p.yield_from_member, p.force_sf = True, 0.0
        p.source_info = {"defaults": "steel T: Use Yield Torque (AISC 360-16 H3 with Fye); FEMA 273 and ETABS's "
                                     "defaults give no torsion curve - ETABS's user curve in radians",
                         "defaults_kind": "steel"}
    elif kind in ("concrete", "dpt"):
        if dof in ("V2", "V3"):
            # (24 Dec 2026, ETABS's help - Default For Added Hinges, concrete shear: Vy = 2 As sqrt(f'c) + fy Asv
            # d; C, D, E from ATC-40 Table 9.12 item 2, the average of the two rows "conventional longitudinal
            # reinforcement" with "conforming transverse reinforcement" - d (0.018 + 0.012) / 2, e (0.030 +
            # 0.020) / 2, c (0.60 + 0.30) / 2 - and 10 % hardening)
            p.points = [(0.0, 1.0), (0.015, 1.1), (0.015, 0.45), (0.025, 0.45)]
            p.acceptance = None
            p.hysteresis = "Takeda"
            p.source_info = {"defaults": "concrete V: Vy = Vc + Vs of the member's ties; ATC-40 Table 9.12 item 2, "
                                         "conforming rows averaged (d 0.015, e 0.025, c 0.45), 10% hardening - the "
                                         "deformation SF as ETABS (Codex D4)", "defaults_kind": kind}
        elif dof == "P":
            # (22 Dec 2026, Codex E2) Use Yield Force from the member: tension As fy, compression Po (ACI 318-19
            # 22.4.3.1, 22.4.2.2); the user curve; the displacement SF to set (1 mm here)
            p.yield_from_member, p.force_sf = True, 0.0
            p.source_info = {"defaults": "concrete P: Use Yield Force - tension As fy, compression Po (ACI 318-19 "
                                         "22.4); ETABS's user curve; set the displacement SF", "defaults_kind": kind}
        else:
            p.yield_from_member, p.force_sf = False, 1.0
            p.source_info = {"defaults": f"concrete {dof}: pending (ETABS's values: Codex C2) - ETABS's user "
                                         "curve; give the scale factors", "defaults_kind": kind}
    else:
        p.yield_from_member = dof in ("M2", "M3")
        if not p.yield_from_member:
            p.force_sf = 1.0
    return p


def _dspin(lo, hi, dec, tip="", width=96):
    s = _ValueSpin()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setToolTip(tip)
    s.setButtonSymbols(QtWidgets.QAbstractSpinBox.NoButtons)
    s.setMaximumWidth(width)
    return s


PM_SURFACES = (("AISC H1 (phi 1)", "AISC H1", "Steel: H1-1a / H1-1b with phi = 1"),
               ("ASCE 41-13 Eq 9-4", "ASCE 41-13 Eq 9-4", "Steel: M = 1.18 Mp (1 - P/Pye) <= Mp (P-M2, P-M3)"),
               ("AISC 342-22 Eq C3-4", "AISC 342-22", "Steel: M3 / Mpce3(P) + M2 / Mpce2(P) = 1; wide flanges by C3-7, C3-8 "
                "about axis 2"),
               ("Section plastic", "Section plastic", "Steel: the member's section fully yielded, from its outline and "
                "Fye; no local or lateral buckling"),
               ("ACI 318 (phi 1)", "ACI 318 phi 1", "Concrete: the member's section and bars, nominal"),
               ("User", "User", "Curves of P, M2, M3 points"))


class InteractingHingeDialog(QtWidgets.QDialog):
    """(23 Dec 2026, ETABS's Interacting P-M2 / P-M3 / M2-M3 / P-M2-M3 hinge data; own layout) the
    interaction surface (formula or user curves, Check Surface), the strengths (from each member or typed),
    the axial forces and angles and a moment - rotation curve for each pair, the acceptance criteria, how the
    surface changes size and what happens after point E."""

    def __init__(self, doc, parent, name: str, props: Dict[str, HingeProperty]):
        super().__init__(parent)
        self.doc, self.props, self.name_ = doc, props, name
        p = props[name]
        self.p = p
        U = doc.model.units
        fu, mu = U.label("force"), U.label("moment")
        self.setWindowTitle(f"Interacting Hinge Property Data - {name}")
        v = QtWidgets.QVBoxLayout(self)
        v.addWidget(QtWidgets.QLabel(f"{name}: {hinge_type_text(p)}"))
        body = QtWidgets.QHBoxLayout()
        v.addLayout(body)
        left, right = QtWidgets.QVBoxLayout(), QtWidgets.QVBoxLayout()
        body.addLayout(left)
        body.addLayout(right, 1)
        # ---- the surface
        g = QtWidgets.QGroupBox("Interaction surface")
        gl = QtWidgets.QGridLayout(g)
        self.surf = QtWidgets.QComboBox()
        for lab, code, tip in PM_SURFACES:
            self.surf.addItem(lab, code)
            self.surf.setItemData(self.surf.count() - 1, tip, QtCore.Qt.ToolTipRole)
        i = self.surf.findData(p.pm_surface)
        self.surf.setCurrentIndex(max(i, 0))
        gl.addWidget(self.surf, 0, 0, 1, 3)
        self.from_member = QtWidgets.QRadioButton("Strengths from each member (A Fye, Z Fye)")
        self.typed = QtWidgets.QRadioButton("Strengths typed")
        (self.from_member if p.yield_from_member else self.typed).setChecked(True)
        gl.addWidget(self.from_member, 1, 0, 1, 3)
        gl.addWidget(self.typed, 2, 0, 1, 3)
        self.st = []
        for r, (lab, unit) in enumerate((("Pc (compression)", fu), ("Pt (tension)", fu), ("M2", mu), ("M3", mu))):
            w = _dspin(0.0, 1e15, 3)
            w.setValue(float(p.pm_strengths[r]) if len(p.pm_strengths) > r else 0.0)
            gl.addWidget(QtWidgets.QLabel(lab), 3 + r, 0)
            gl.addWidget(w, 3 + r, 1)
            gl.addWidget(QtWidgets.QLabel(unit), 3 + r, 2)
            self.st.append(w)
        self.user_btn = QtWidgets.QPushButton("User Surface...")
        self.user_btn.setAutoDefault(False)
        self.user_btn.clicked.connect(self.edit_user)
        gl.addWidget(self.user_btn, 7, 0)
        self.check_btn = QtWidgets.QPushButton("Check Surface")
        self.check_btn.setAutoDefault(False)
        self.check_btn.clicked.connect(self.check_surface)
        gl.addWidget(self.check_btn, 7, 1, 1, 2)
        left.addWidget(g)
        # ---- options
        go = QtWidgets.QGroupBox("Options")
        ol = QtWidgets.QGridLayout(go)
        self.axial_h = QtWidgets.QCheckBox("Surface size changes in P too")
        self.axial_h.setToolTip("Unticked: only in M2, M3 (the axial behaviour elastic - perfectly plastic)")
        self.axial_h.setChecked(bool(p.pm_axial_hardening))
        ol.addWidget(self.axial_h, 0, 0, 1, 2)
        self.dsf = _dspin(0.0, 1e6, 6, "Rotations of the curves times this (0: as typed)")
        self.dsf.setValue(float(p.deformation_sf or 0.0))
        ol.addWidget(QtWidgets.QLabel("Rotation SF"), 1, 0)
        ol.addWidget(self.dsf, 1, 1)
        self.drop = QtWidgets.QCheckBox("Drop after point E")
        self.drop.setChecked(bool(p.drop_after_e))
        ol.addWidget(self.drop, 2, 0, 1, 2)
        self.hyst = QtWidgets.QLabel("Hysteresis: Isotropic")
        self.hyst.setToolTip("Interacting hinges use the isotropic model (CSI)")
        ol.addWidget(self.hyst, 3, 0, 1, 2)
        left.addWidget(go)
        left.addStretch(1)
        # ---- curves
        gc = QtWidgets.QGroupBox("Moment - rotation curves")
        cl = QtWidgets.QGridLayout(gc)
        self.p_edit = QtWidgets.QLineEdit()
        self.p_edit.setToolTip(f"Axial forces of the curves [{fu}], tension +, separated by commas")
        self.a_edit = QtWidgets.QLineEdit()
        self.a_edit.setToolTip("Moment angles of the curves [deg]: 0 = +M2, 90 = +M3")
        # (22 Dec 2026) the rotations typed, or each member's own
        self.rot = QtWidgets.QComboBox()
        for lab, code in ((f"{HD.MEMBER_TABLE} (from each member)", HD.MEMBER_TABLE),
                          (f"{HD.MEMBER_SECTION} (from each member)", HD.MEMBER_SECTION), ("Typed", "")):
            self.rot.addItem(lab, code)
        self.rot.setCurrentIndex(max(self.rot.findData((p.table or {}).get("standard", "")), 0) if p.table else 2)
        cl.addWidget(QtWidgets.QLabel("Rotations"), 5, 0)
        cl.addWidget(self.rot, 5, 1, 1, 2)
        cl.addWidget(QtWidgets.QLabel(f"P values [{fu}]"), 0, 0)
        cl.addWidget(self.p_edit, 0, 1)
        cl.addWidget(QtWidgets.QLabel("Angles [deg]"), 1, 0)
        cl.addWidget(self.a_edit, 1, 1)
        apply_btn = QtWidgets.QPushButton("Set Curves")
        apply_btn.setAutoDefault(False)
        apply_btn.clicked.connect(self.set_grid)
        cl.addWidget(apply_btn, 0, 2, 2, 1)
        self._typed_only = [self.p_edit, self.a_edit, apply_btn]
        self.pick = QtWidgets.QComboBox()
        self.pick.currentIndexChanged.connect(self._show_curve)
        cl.addWidget(QtWidgets.QLabel("Curve"), 2, 0)
        cl.addWidget(self.pick, 2, 1)
        copy_btn = QtWidgets.QPushButton("Copy to All")
        copy_btn.setAutoDefault(False)
        copy_btn.clicked.connect(self.copy_all)
        cl.addWidget(copy_btn, 2, 2)
        self._typed_only += [self.pick, copy_btn]
        self.tab = QtWidgets.QTableWidget(4, 2)
        self.tab.setHorizontalHeaderLabels(["M / My", "Rotation / SF"])
        self.tab.setVerticalHeaderLabels(list(POINT_NAMES))
        self.tab.verticalHeader().setDefaultSectionSize(20)
        self.tab.itemChanged.connect(self._read_curve)
        cl.addWidget(self.tab, 3, 0, 1, 3)
        self.acc = []
        ar = QtWidgets.QHBoxLayout()
        for lab in ("IO", "LS", "CP"):
            w = _dspin(0.0, 1e6, 6, f"{lab}: plastic rotation / SF", width=80)
            w.valueChanged.connect(self._read_curve)
            ar.addWidget(QtWidgets.QLabel(lab))
            ar.addWidget(w)
            self.acc.append(w)
        cl.addLayout(ar, 4, 0, 1, 3)
        right.addWidget(gc)
        self.note = QtWidgets.QLabel("")
        self.note.setWordWrap(True)
        v.addWidget(self.note)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        self.user_surface = [list(map(tuple, cv)) for cv in p.pm_user_surface]
        self.curves = [dict(c, points=[tuple(x) for x in c["points"]]) for c in p.pm_curves]
        if not self.curves:
            self.curves = [{"P": 0.0, "angle": self._default_angle(), "points": list(p.points or USER_START["points"]),
                            "acceptance": tuple(p.acceptance) if p.acceptance else None}]
        self._loading = False
        self._fill_grid()
        self._typed_only += [self.tab, *self.acc]
        self.surf.currentIndexChanged.connect(self._shown)
        self.rot.currentIndexChanged.connect(self._shown)
        self.from_member.toggled.connect(self._shown)
        self._shown()
        self.resize(820, 520)

    def _default_angle(self):
        return {"P-M2": 0.0, "P-M3": 90.0}.get(self.p.dof.upper(), 0.0)

    def _shown(self, *_):
        code = self.surf.currentData()
        self.user_btn.setEnabled(code == "User")
        need = code in ("AISC H1", "ASCE 41-13 Eq 9-4", "AISC 342-22")
        self.from_member.setEnabled(need)
        self.typed.setEnabled(need)
        for w in self.st:
            w.computed(not (need and self.typed.isChecked()), "from member" if need else "not used")
        dof = self.p.dof.upper()
        self.a_edit.setEnabled(dof in ("M2-M3", "IPMM"))
        self.p_edit.setEnabled(dof != "M2-M3")
        msg = ""
        if code == "ASCE 41-13 Eq 9-4" and dof not in ("P-M2", "P-M3"):
            msg = "ASCE 41-13 Eq 9-4 is for P-M2 / P-M3 hinges - here: AISC 342-22 or Section plastic"
        elif code == "Section plastic":
            msg = "The surface of each member's steel section and Fye"
        elif code == "ACI 318 phi 1":
            msg = "The surface of each member's section and bars (concrete)"
        own = bool(self.rot.currentData())
        if own:
            for w in self._typed_only:
                w.setEnabled(False)
            msg = "; ".join(x for x in (msg, "Rotations and IO, LS, CP: see Generated Hinges") if x)
        else:
            for w in self._typed_only[2:]:
                w.setEnabled(True)
        self.axial_h.setEnabled(not own)
        self.dsf.setEnabled(not own)
        self.note.setText(msg)

    # ---- curves
    def _fill_grid(self):
        Ps = sorted({float(c["P"]) for c in self.curves})
        As = sorted({float(c["angle"]) for c in self.curves})
        self.p_edit.setText(", ".join(_num(x) for x in Ps))
        self.a_edit.setText(", ".join(_num(x) for x in As))
        self.pick.blockSignals(True)
        self.pick.clear()
        for k, c in enumerate(self.curves):
            self.pick.addItem(f"P {_num(c['P'])}, angle {_num(c['angle'])}", k)
        self.pick.blockSignals(False)
        self._show_curve()

    def set_grid(self):
        try:
            Ps = [float(x) for x in self.p_edit.text().replace(";", ",").split(",") if x.strip()] or [0.0]
            As = [float(x) for x in self.a_edit.text().replace(";", ",").split(",") if x.strip()] \
                or [self._default_angle()]
        except ValueError:
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), "Type numbers separated by commas.")
            return
        old = {(round(float(c["P"]), 9), round(float(c["angle"]), 9)): c for c in self.curves}
        base = self.curves[0]
        self.curves = []
        for P in sorted(set(Ps)):
            for a in sorted(set(As)):
                c = old.get((round(P, 9), round(a, 9)))
                self.curves.append(dict(c) if c else {"P": P, "angle": a, "points": list(base["points"]),
                                                      "acceptance": base.get("acceptance")})
        self._fill_grid()

    def _cur(self):
        k = self.pick.currentData()
        return None if k is None else self.curves[int(k)]

    def _show_curve(self, *_):
        c = self._cur()
        if c is None:
            return
        self._loading = True
        self.tab.setRowCount(len(c["points"]))
        self.tab.setVerticalHeaderLabels(list(POINT_NAMES)[:len(c["points"])])
        for r, (rot, f) in enumerate(c["points"]):
            self.tab.setItem(r, 0, QtWidgets.QTableWidgetItem(_num(f, ".6g")))
            self.tab.setItem(r, 1, QtWidgets.QTableWidgetItem(_num(rot, ".6g")))
        acc = c.get("acceptance") or (0.0, 0.0, 0.0)
        for w, a in zip(self.acc, acc):
            w.setValue(float(a))
        self._loading = False

    def _read_curve(self, *_):
        if self._loading:
            return
        c = self._cur()
        if c is None:
            return
        pts = []
        for r in range(self.tab.rowCount()):
            try:
                f = float(self.tab.item(r, 0).text())
                rot = float(self.tab.item(r, 1).text())
            except (AttributeError, ValueError):
                return
            pts.append((rot, f))
        c["points"] = pts
        a = tuple(w.value() for w in self.acc)
        c["acceptance"] = a if any(a) else None

    def copy_all(self):
        c = self._cur()
        if c is None:
            return
        for o in self.curves:
            o["points"], o["acceptance"] = list(c["points"]), c.get("acceptance")

    # ---- the user surface
    def edit_user(self):
        d = UserSurfaceDialog(self, self.user_surface, self.doc.model.units)
        if d.exec() == QtWidgets.QDialog.Accepted:
            self.user_surface = d.curves

    def check_surface(self):
        """Check the surface as the analysis will build it (for the user surface: convex, around the origin)."""
        import numpy as np
        from ..engine.nonlinear import pmm_hinge as PH
        code = self.surf.currentData()
        if code != "User":
            QtWidgets.QMessageBox.information(self, "Check Surface", "A formula surface: made for each member "
                                              "when the analysis is built (no check needed here).")
            return
        pts = [pt for cv in self.user_surface for pt in cv]
        if len(pts) < 4:
            QtWidgets.QMessageBox.warning(self, "Check Surface", "Give the surface's curves first (User Surface...).")
            return
        ns = len({len(cv) for cv in self.user_surface})
        msgs = []
        if ns > 1:
            msgs.append("The curves have different numbers of points (CSI: all the same).")
        firsts = {tuple(cv[0]) for cv in self.user_surface}
        lasts = {tuple(cv[-1]) for cv in self.user_surface}
        if len(firsts) > 1 or len(lasts) > 1:
            msgs.append("The first (and the last) points of all curves must be the same.")
        arr = np.array(pts, float)
        sd = tuple(c for k, c in enumerate(PH.COMP) if np.ptp(arr[:, k]) > 0)
        try:
            S = PH.Surface(pts, tuple(float(np.abs(arr[:, k]).max()) or 1.0 for k in range(3)), sd, "User")
            if S.pushed_in:
                msgs.append(f"Not convex: {len(S.pushed_in)} point(s) will be pushed out to the convex surface.")
        except (ValueError, Exception) as exc:  # noqa: B014 (scipy's QhullError)
            msgs.append(str(exc))
        QtWidgets.QMessageBox.information(self, "Check Surface", "\n".join(msgs) if msgs else "The surface is fine.")

    def accept(self):
        self._read_curve()
        n = {len(c["points"]) for c in self.curves}
        if len(n) > 1:
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), "All curves need the same number of points.")
            return
        p = self.p
        p.pm_surface = self.surf.currentData()
        std = self.rot.currentData()
        p.table = dict(p.table or {}, standard=std) if std else {}
        p.yield_from_member = (self.from_member.isChecked() and self.from_member.isEnabled()) or \
            self.surf.currentData() == "Section plastic"  # (the member's own section always)
        p.pm_strengths = tuple(w.value() for w in self.st)
        p.pm_user_surface = [list(cv) for cv in self.user_surface]
        p.pm_curves = [dict(c) for c in self.curves]
        p.pm_axial_hardening = self.axial_h.isChecked()
        p.deformation_sf = self.dsf.value()
        p.drop_after_e = self.drop.isChecked()
        p.hysteresis = "Isotropic"
        p.points = list(self.curves[0]["points"])
        p.acceptance = self.curves[0].get("acceptance")
        if p.generated:
            p.generated = ""
        super().accept()


class ParametricHingeDialog(QtWidgets.QDialog):
    """(24 Dec 2026, ETABS's Hinge Property Data for a Parametric Steel / Concrete P-M2-M3 Hinge and its forms -
    own layout, in tabs) scale factors (Use Yield Forces / Deformations), yield surface shape, force -
    deformation (e-p-p or trilinear, strength loss), cyclic degradation and deformation capacities."""

    TIPS = {"aT2": "1.5 to 3.0", "aC2": "1.5 to 3.0", "aT3": "1.5 to 3.0", "aC3": "1.5 to 3.0",
            "beta": "1.1 to 3.0", "gamma": "1.1 to 3.0"}

    def __init__(self, doc, parent, name: str, props: Dict[str, HingeProperty]):
        super().__init__(parent)
        from ..engine.nonlinear.pmm_hinge import PARAM_DEFAULTS
        self.doc = doc
        self.p = props[name]
        self.steel = self.p.dof.upper() == "PARS"
        par = dict(PARAM_DEFAULTS)
        par.update(self.p.par or {})
        U = doc.model.units
        # (22 Dec 2026, Codex E1 C0) no deformation SF yet: 1 mm and 1 rad (a placeholder - 0 cannot be analysed)
        for k, q, si in (("dsf_Pt", "length", 1e-3), ("dsf_Pc", "length", 1e-3), ("dsf_M2", None, 1.0),
                         ("dsf_M3", None, 1.0)):
            if not par.get(k):
                par[k] = si / U.factor(q) if q else si
        self.par = par
        fu, mu, lu = U.label("force"), U.label("moment"), U.label("length")
        self.setWindowTitle(f"Parametric {'Steel' if self.steel else 'Concrete'} P-M2-M3 Hinge - {name}")
        v = QtWidgets.QVBoxLayout(self)
        # (22 Dec 2026, owner: usable as it opens) where the values come from; the rest under Advanced
        self.simple = QtWidgets.QFormLayout()
        v.addLayout(self.simple)
        self.about = QtWidgets.QLabel("")
        self.about.setWordWrap(True)
        v.addWidget(self.about)
        self.advanced = QtWidgets.QCheckBox("Advanced")
        self.advanced.setToolTip("Scale factors, yield surface, curve, cyclic degradation, capacities")
        v.addWidget(self.advanced)
        tabs = self.tabs = QtWidgets.QTabWidget()
        v.addWidget(tabs)
        self.w: Dict[str, QtWidgets.QWidget] = {}

        def page(title, plot=None):
            """A tab: its form; ``plot`` = [(label, data)] a graph beside it with a list of what it shows."""
            wdg = QtWidgets.QWidget()
            f = QtWidgets.QFormLayout()
            if plot is None:
                wdg.setLayout(f)
                tabs.addTab(wdg, title)
                return f
            left = QtWidgets.QWidget()
            left.setLayout(f)
            sc = QtWidgets.QScrollArea()
            sc.setWidgetResizable(True)
            sc.setFrameShape(QtWidgets.QFrame.NoFrame)
            sc.setWidget(left)
            sc.setMinimumWidth(350)
            sc.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
            sc.viewport().setAutoFillBackground(False)
            left.setAutoFillBackground(False)
            h = QtWidgets.QHBoxLayout(wdg)
            h.addWidget(sc)
            r = QtWidgets.QVBoxLayout()
            top = QtWidgets.QHBoxLayout()
            pick = QtWidgets.QComboBox()
            for t, k in plot:
                pick.addItem(t, k)
            real = QtWidgets.QCheckBox("Scaled data")
            real.setToolTip("The graph in forces and deformations (x the scale factors) - for typed scale factors")
            top.addWidget(pick)
            top.addWidget(real)
            top.addStretch(1)
            r.addLayout(top)
            g = XYPlot(min_size=(300, 240))
            r.addWidget(g, 1)
            h.addLayout(r, 1)
            pick.currentIndexChanged.connect(self._draw)
            real.toggled.connect(self._draw)
            self.plots.append((title, pick, real, g))
            tabs.addTab(wdg, title)
            return f
        self.plots = []

        def num(form, key, label, lo=0.0, hi=1e12, dec=4, tip=""):
            s = _dspin(lo, hi, dec, tip, width=110)
            s.setValue(float(par.get(key, 0.0) or 0.0))
            form.addRow(label, s)
            self.w[key] = s
            s.valueChanged.connect(self._draw)
            return s

        def combo(form, key, label, items):
            c = QtWidgets.QComboBox()
            for t, d in items:
                c.addItem(t, d)
            c.setCurrentIndex(max(c.findData(par.get(key)), 0))
            form.addRow(label, c)
            self.w[key] = c
            c.currentIndexChanged.connect(self._draw)
            return c
        # ---- scale factors
        f = page("Scale factors")
        self.use_f = QtWidgets.QCheckBox("Use Yield Forces (from each member)")
        self.use_f.setChecked(bool(self.p.yield_from_member))
        f.addRow(self.use_f)
        for k, lab, un in (("sf_Pt", "Tension", fu), ("sf_Pc", "Compression", fu), ("sf_M2", "Bending, axis 2", mu),
                           ("sf_M3", "Bending, axis 3", mu)):
            num(f, k, f"{lab} [{un}]")
        if self.steel:
            # (22 Dec 2026, Codex E1) the compression SF at the member's buckling strength
            self.pcr = QtWidgets.QCheckBox("Compression: Pcr")
            self.pcr.setToolTip("Use Yield Forces in compression: the expected buckling strength (AISC E3, phi 1, "
                                "Fye, K x the frame's length); off: A Fye (ASCE 41-13 Eq. 9-4, Pye)")
            self.pcr.setChecked(getattr(self.p, "compression_yield", "") == "buckling")
            self.kbuck = _dspin(0.1, 10.0, 3, "Effective length factor K (both axes); a cantilever: 2.0 in theory")
            self.kbuck.setValue(float(getattr(self.p, "buckling_k", 1.0) or 1.0))
            row = QtWidgets.QHBoxLayout()
            row.addWidget(self.pcr)
            row.addWidget(QtWidgets.QLabel("K"))
            row.addWidget(self.kbuck)
            row.addStretch(1)
            f.addRow(row)
        self.use_d = QtWidgets.QCheckBox("Use Yield Deformations (from each member)")
        self.use_d.setChecked(bool(self.p.use_yield_deformation))
        self.use_d.setToolTip("P L / (E A), M L / (6 E I)" + ("" if self.steel else "; EI, EA of a cracked column by ASCE "
                                                              "41-17 Table 10-5"))
        f.addRow(self.use_d)
        if not self.steel:
            num(f, "stiff_P", f"Gravity P, typed [{fu}]", 0.0, 1e12, 3,
                "Compression +, for EI and the rotations of a table or the section. EI = 0.3 EcIg up to 0.1 Ag f'c, "
                "0.7 EcIg from 0.5 (ASCE 41-17 Table 10-5)")
        for k, lab, un in (("dsf_Pt", "Tension", lu), ("dsf_Pc", "Compression", lu), ("dsf_M2", "Bending, axis 2", "rad"),
                           ("dsf_M3", "Bending, axis 3", "rad")):
            num(f, k, f"{lab} [{un}]", dec=6)
        # (22 Dec 2026, Codex P2-9: Moment - Curvature) the bending deformation SFs as curvatures x a hinge length
        self.spec = QtWidgets.QComboBox()
        self.spec.addItem("Moment - Rotation", "")
        self.spec.addItem("Moment - Curvature", "curvature")
        self.spec.setToolTip("Curvature: the bending deformation SFs are curvatures; rotation = curvature x hinge length")
        self.spec.setCurrentIndex(1 if getattr(self.p, "curve_kind", "") == "curvature" else 0)
        f.addRow("Type", self.spec)
        row = QtWidgets.QHBoxLayout()
        self.lp = _dspin(0.0, 1e6, 4, "The plastic hinge length", width=90)
        self.lp_rel = QtWidgets.QCheckBox("x member length")
        self.lp_rel.setChecked(bool(self.p.curve_length_relative))
        self.lp.setValue(self.p.curve_length_rel if self.p.curve_length_relative else self.p.curve_length_abs)
        row.addWidget(self.lp)
        row.addWidget(self.lp_rel)
        row.addStretch(1)
        f.addRow(f"Hinge length [{lu}]", row)
        self._sf_form, self._lu = f, lu
        # ---- yield surface
        f = page("Yield surface", (("P-M3", "P-M3"), ("P-M2", "P-M2"), ("M2-M3", "M2-M3")))
        for k, lab in (("aT2", "Alpha T2 (tension, P-M2)"), ("aC2", "Alpha C2 (compression, P-M2)"),
                       ("aT3", "Alpha T3 (tension, P-M3)"), ("aC3", "Alpha C3 (compression, P-M3)"),
                       ("beta", "Beta (M exponent, P-M)"), ("gamma", "Gamma (M exponent, M2-M3)")):
            num(f, k, lab, 1.0, 10.0, 3, self.TIPS[k])
        if not self.steel:
            num(f, "pb", "Balance point P / Comp SF", 0.0, 0.999, 3,
                "0 to under 1; with Use Yield Forces: the section's balanced point")
        # ---- force - deformation
        f = page("Force - deformation", (("M3", "M3"), ("M2", "M2"), ("P", "P")) if not self.steel else
                 (("M3", "M3"), ("M2", "M2"), ("P", "P"), ("M3 at PL", "M3L"), ("M2 at PL", "M2L")))
        # (22 Dec 2026) C, E, D / B and IO, LS, CP in bending: typed, a standard's table or the member's own section
        combo(self.simple, "limits", "Rotations and IO, LS, CP", ((
            "Table, " + ("AISC 342-22" if self.steel else "ASCE 41-17"), "table"),
            ("Section analysis", "section"), ("Typed", "typed")))
        self.w["limits"].setToolTip(
            "Table: " + ("AISC 342-22 Table C3.6 (columns, braces), C2.2 (beams)" if self.steel else
                         "ASCE 41-17 Table 10-8, 10-9 (columns)")
            + "\nSection analysis: moment - curvature of the member's own section" + ("" if self.steel else " and bars")
            + " (Priestley et al. 2007)" + ("" if self.steel else ", with its shear strength") + "\nBoth side by side: Generated Hinges > Compare...")
        combo(f, "pg", "Gravity P", (("Each member's own", "auto"), ("Typed", "typed")))
        self.w["pg"].setToolTip("QD + 0.25 QL + QS, a linear analysis of the model (ASCE 41-17 Eq. 7-3)")
        if self.steel:
            num(f, "stiff_P", f"Gravity P, typed [{fu}]", -1e12, 1e12, 3, "Compression +")
        self.lc = _dspin(0.05, 1.0, 3, "Critical section to the point of contraflexure / member length: 0.5 double "
                                       "curvature, 1.0 a cantilever", width=110)
        self.lc.setValue(float(getattr(self.p, "lc_ratio", 0.5) or 0.5))
        f.addRow("LC / L", self.lc)
        self.cap = QtWidgets.QCheckBox("Not over the table")
        self.cap.setToolTip("Section analysis: C, IO, LS, CP at most the table's, which come from tests")
        self.cap.setChecked(bool(par.get("cap_table", True)))
        self.cap.toggled.connect(self._shown)
        f.addRow(self.cap)
        if self.steel:
            num(f, "lb", "Lb / L", 0.0, 1.0, 3, "Unbraced length / member length for lateral-torsional buckling (AISC "
                                                "342-22 C2-4); 0: braced")
            self.w["lb"].setSpecialValueText("braced")
        combo(f, "curve", "Curve shape", (("Elastic perfectly plastic", "epp"), ("Trilinear", "trilinear")))
        loss = (("None", "none"), ("Independent of P", "independent")) + \
            ((("Dependent on P", "dependent"),) if self.steel else ())
        combo(f, "loss", "Strength loss (M2, M3)", loss)
        num(f, "u", "U / B", 1.0, 100.0, 3)
        num(f, "dB_axial", "D / B, axial", 0.0, 1.0, 3)
        num(f, "dB_bend", "D / B, bending", 0.0, 1.0, 3)
        for k, lab in (("uT", "U, tension"), ("uC", "U, compression"), ("u2", "U, bending 2"), ("u3", "U, bending 3"),
                       ("c2", "C, bending 2"), ("c3", "C, bending 3"), ("dc", "D / C, bending"),
                       ("eT", "E, tension"), ("eC", "E, compression"), ("e2", "E, bending 2"),
                       ("e3", "E, bending 3")):
            num(f, k, lab + " (/SF)", 0.0, 1e6, 4)
        if self.steel:
            for k, lab in (("PU", "P upper / Comp SF"), ("PL", "P lower / Comp SF"), ("dB_axial_L", "D / B axial at PL"),
                           ("dB_bend_L", "D / B bending at PL"), ("c2L", "C bending 2 at PL (/SF)"),
                           ("c3L", "C bending 3 at PL (/SF)"), ("dcL", "D / C at PL")):
                num(f, k, lab, 0.0, 1e6, 4)
        # ---- cyclic
        f = page("Cyclic degradation")
        combo(f, "cyclic", "Option", (("None", "none"), ("Based on B, U, C, D, E", "bucde"), ("User defined", "user")))
        self.cyc = []
        old = [0.0] + [float(x) for x in list(par.get("cyc_defs", [0, 2, 4, 8, 20]))[1:4]] + [float(par["e3"])]
        d2 = list(par.get("cyc_defs2") or []) or old
        d3 = list(par.get("cyc_defs3") or []) or old
        fac = list(par.get("cyc_f", [1, 1, 1, 1, 1]))
        grid = QtWidgets.QGridLayout()
        for c, h in enumerate(("Point", "Bending 2 (/SF)", "Bending 3 (/SF)", "Energy factor")):
            grid.addWidget(QtWidgets.QLabel(h), 0, c)
        for k, lab in enumerate(("B", "1", "2", "3", "E")):
            a2, a3 = (_dspin(0.0, 1e6, 4, "plastic rotation / SF, not decreasing", width=90) for _ in range(2))
            e = _dspin(0.0, 1.0, 3, "1: full loops; 0: none (the energy of a cycle / the elastic - plastic one)", width=70)
            a2.setValue(float(d2[k]) if k < len(d2) else 0.0)
            a3.setValue(float(d3[k]) if k < len(d3) else 0.0)
            e.setValue(float(fac[k]) if k < len(fac) else 1.0)
            grid.addWidget(QtWidgets.QLabel(lab), k + 1, 0)
            for c, w_ in enumerate((a2, a3, e)):
                grid.addWidget(w_, k + 1, c + 1)
            self.cyc.append((a2, a3, e))
        grid.setColumnStretch(4, 1)
        f.addRow(grid)
        self.w["cyclic"].currentIndexChanged.connect(self._shown)
        # ---- capacities
        f = page("Capacities")
        combo(f, "cap", "Option", (("Independent of P" + ("" if self.steel else " and V"), "independent"),
                                   ("Dependent on P" + ("" if self.steel else " and V"), "dependent")))
        for k, lab in (("io", "IO, bending 3 (/SF)"), ("ls", "LS, bending 3 (/SF)"), ("cp", "CP, bending 3 (/SF)"),
                       ("ratio2", "Axis 2 / axis 3 capacity")):
            num(f, k, lab, 0.0, 1e6, 4)
        # (22 Dec 2026, Codex E4) dependent on P (and V): the columns at PU / PL (and VU / VL), compression +
        for k, lab in (("capPU", "P upper, PU"), ("capPL", "P lower, PL")) + \
                (() if self.steel else (("capVU", "V upper, VU"), ("capVL", "V lower, VL"))):
            num(f, k, f"{lab} [{fu}]", -1e12, 1e12, 3, "compression +" if k[3] == "P" else "the end shear")
        heads = ["at PU", "at PL"] if self.steel else ["PU, VU", "PU, VL", "PL, VU", "PL, VL"]
        dep = list(par.get("cap_dep") or [])
        grid = QtWidgets.QGridLayout()
        for c, h in enumerate(heads):
            grid.addWidget(QtWidgets.QLabel(h), 0, c + 1)
        self.capd = []
        for r, lv in enumerate(("IO", "LS", "CP")):
            grid.addWidget(QtWidgets.QLabel(lv), r + 1, 0)
        for c in range(len(heads)):
            col = []
            for r, key in enumerate(("io", "ls", "cp")):
                sp = _dspin(0.0, 1e6, 4, "deformation / SF, bending 3", width=70)
                sp.setValue(float(dep[c][r]) if c < len(dep) and r < len(dep[c]) else float(par[key]))
                grid.addWidget(sp, r + 1, c + 1)
                col.append(sp)
            self.capd.append(col)
        grid.setColumnStretch(len(heads) + 1, 1)
        f.addRow(grid)
        self.w["cap"].currentIndexChanged.connect(self._shown)
        # (22 Dec 2026, Codex P2-8) the starting values that no document gives
        self.start = QtWidgets.QLabel("")
        self.start.setWordWrap(True)
        self.start.setStyleSheet("color: #b26a00;")
        v.addWidget(self.start)
        self.checked = QtWidgets.QCheckBox("Values checked for this section")
        self.checked.setToolTip("Mark once U, C, D, E, D / B and IO, LS, CP are set for the section (Check Model warns "
                                "until then)")
        self.checked.setChecked(bool(par.get("checked")))
        v.addWidget(self.checked)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        for k in ("curve", "loss", "limits", "pg"):
            self.w[k].currentIndexChanged.connect(self._shown)
        self.use_f.toggled.connect(self._shown)
        self.use_d.toggled.connect(self._shown)
        if self.steel:
            self.pcr.toggled.connect(self._shown)
        # (Tab: a page's fields, then its graph)
        for (_t, pick, real, _g), last in zip(self.plots, ("pb" if not self.steel else "gamma",
                                                           "dcL" if self.steel else "e3")):
            QtWidgets.QWidget.setTabOrder(self.w[last], pick)
            QtWidgets.QWidget.setTabOrder(pick, real)
        self.spec.currentIndexChanged.connect(self._shown)
        self.checked.toggled.connect(self._draw)
        for w_ in [w_ for r in self.cyc for w_ in r]:
            w_.valueChanged.connect(self._draw)
        given = par.get("limits") != "typed" and self.p.yield_from_member and self.p.use_yield_deformation
        self.advanced.setChecked(not given)
        self.advanced.toggled.connect(self._advanced_shown)
        self._shown()
        self._advanced_shown()

    def _advanced_shown(self, *_):
        on = self.advanced.isChecked()
        self.tabs.setVisible(on)
        self.checked.setVisible(on)
        self.layout().activate()
        lay = self.layout()
        self.resize(760, 640) if on else self.resize(480, max(lay.heightForWidth(480), lay.minimumSize().height()) + 8)

    def _shown(self, *_):
        for k in ("sf_Pt", "sf_Pc", "sf_M2", "sf_M3"):
            self.w[k].computed(self.use_f.isChecked())
        curv = self.spec.currentData() == "curvature"
        if curv and self.use_d.isChecked():
            self.use_d.setChecked(False)
        self.use_d.setEnabled(not curv)
        how = self.w["limits"].currentData()
        given = how != "typed"
        self.about.setText({
            "table": "Ready to use: each member's strength, rotations and limits from the standard, at its gravity axial "
                     "force.",
            "section": "Each member's section worked out" + (" (not over the table)." if self.cap.isChecked() else
                                                             ". Over the table is allowed: check Compare..."),
            "typed": "Values to type under Advanced."}[how])
        if not given and not self.advanced.isChecked():
            self.advanced.setChecked(True)
        typed_p = self.w["pg"].currentData() == "typed"
        self.w["pg"].setEnabled(given)
        self.w["stiff_P"].setEnabled(typed_p if given else not self.steel and self.use_d.isChecked())
        self.lc.setEnabled(given)
        self.cap.setEnabled(how == "section")
        if "lb" in self.w:
            self.w["lb"].setEnabled(given)
        for k in ("dsf_Pt", "dsf_Pc", "dsf_M2", "dsf_M3"):
            self.w[k].computed(self.use_d.isChecked())
        for k, ax in (("dsf_M2", 2), ("dsf_M3", 3)):
            self._sf_form.labelForField(self.w[k]).setText(
                f"Bending, axis {ax} [{'1/' + self._lu if curv else 'rad'}]")
        self.lp.setEnabled(curv)
        self.lp_rel.setEnabled(curv)
        if given and self.w["cap"].currentData() == "dependent":
            self.w["cap"].setCurrentIndex(self.w["cap"].findData("independent"))
        self.w["cap"].setEnabled(not given)
        dep = self.w["cap"].currentData() == "dependent"
        for k in ("capPU", "capPL", "capVU", "capVL"):
            if k in self.w:
                self.w[k].setEnabled(dep)
        for k in ("io", "ls", "cp"):
            self.w[k].computed(given, "from table" if how == "table" else "from section")
            if not given:
                self.w[k].setEnabled(not dep)
        self.w["ratio2"].computed(given, "from table" if how == "table" else "from section")
        for col in self.capd:
            for sp in col:
                sp.setEnabled(dep)
        user = self.w["cyclic"].currentData() == "user"
        for r in self.cyc:
            r[0].setEnabled(user)
            r[1].setEnabled(user)
            r[2].setEnabled(self.w["cyclic"].currentData() != "none")
        tri, loss = self.w["curve"].currentData() == "trilinear", self.w["loss"].currentData()
        for k in ("u", "uT", "uC", "u2", "u3"):  # (what the picked curve does not use is off)
            self.w[k].setEnabled(tri)
        for k in ("dB_axial", "dB_bend", "c2", "c3", "dc"):
            self.w[k].setEnabled(loss != "none")
        for k in ("PU", "PL", "dB_axial_L", "dB_bend_L", "c2L", "c3L", "dcL"):
            if k in self.w:
                self.w[k].setEnabled(loss == "dependent" and not given)
        if given and loss != "independent":  # (the drop at C)
            self.w["loss"].setCurrentIndex(self.w["loss"].findData("independent"))
            loss = "independent"
        self.w["loss"].setEnabled(not given)
        self.w["dB_axial"].setEnabled(loss != "none")
        word = "from table" if how == "table" else "from section"
        for k, on in (("u", given), ("u2", given), ("u3", given), ("c2", given), ("c3", given), ("dc", given),
                      ("e2", given), ("e3", given), ("eT", given), ("eC", given), ("dB_axial", given),
                      ("dB_bend", given)):
            was = self.w[k].isEnabled() if k not in ("e2", "e3", "eT", "eC") else True
            self.w[k].computed(on, word)
            if not on:
                self.w[k].setEnabled(was)
        if self.steel:
            self.pcr.setEnabled(self.use_f.isChecked())
            self.kbuck.setEnabled(self.use_f.isChecked() and self.pcr.isChecked())
        elif "pb" in self.w:
            # (from the section's balanced point)
            self.w["pb"].computed(self.use_f.isChecked(), "balanced point")
        self._draw()

    def values(self) -> dict:
        """The parameters as the fields stand."""
        par = {}
        for k, w in self.w.items():
            par[k] = w.currentData() if isinstance(w, QtWidgets.QComboBox) else w.value()
        par["cyc_defs2"] = [r[0].value() for r in self.cyc]
        par["cyc_defs3"] = [r[1].value() for r in self.cyc]
        par["cyc_defs"] = list(par["cyc_defs3"])
        par["cyc_f"] = [r[2].value() for r in self.cyc]
        par["cap_dep"] = [[sp.value() for sp in col] for col in self.capd]
        par["checked"] = self.checked.isChecked()
        par["cap_table"] = self.cap.isChecked()
        return par

    def _draw(self, *_):
        if not getattr(self, "checked", None) or not hasattr(self, "capd"):
            return  # (still being built)
        from ..engine.nonlinear import pmm_hinge as PH
        par = self.values()
        L1 = self.doc.model.units.factor("length")
        dsf = None if self.use_d.isChecked() else {k: par["dsf_" + k] * (L1 if k[0] == "P" else 1.0)
                                                   for k in ("Pt", "Pc", "M2", "M3")}
        left = PH.placeholders(par, dsf)
        self.start.setText("Starting values, not from a standard - set for the section: " + "; ".join(left) if left else "")
        self.start.setVisible(bool(left))
        U = self.doc.model.units
        fu, mu, lu = U.label("force"), U.label("moment"), self._lu
        ru = f"1/{lu}" if self.spec.currentData() == "curvature" else "rad"
        typed_f = not self.use_f.isChecked()
        typed_d = not self.use_d.isChecked()
        for title, pick, real, g in self.plots:
            what = pick.currentData()
            if title == "Yield surface":
                ok = typed_f and all(par[k] > 0 for k in ("sf_Pt", "sf_Pc", "sf_M2", "sf_M3"))
                real.setEnabled(ok)
                sc = ok and real.isChecked()
                kind = "steel" if self.steel else "concrete"
                ratio = par["sf_Pt"] / par["sf_Pc"] if ok else (0.2 if kind == "concrete" else 1.0)
                q = dict(par, pb=0.35) if kind == "concrete" and self.use_f.isChecked() else par
                pts = PH.param_surface(q, kind, what, ratio)
                if what == "M2-M3":
                    kx, ky = (par["sf_M2"], par["sf_M3"]) if sc else (1.0, 1.0)
                    xl, yl = (f"M2 ({mu})", f"M3 ({mu})") if sc else ("M2 / SF", "M3 / SF")
                    xy = [(a * kx, b * ky) for a, b in pts]
                else:
                    kx = par["sf_M" + what[-1]] if sc else 1.0
                    xy = [(m * kx, P * ((par["sf_Pt"] if P >= 0 and kind == "steel" else par["sf_Pc"]) if sc else 1.0))
                          for m, P in pts]
                    xl, yl = (f"M{what[-1]} ({mu})", f"P ({fu}, tension +)") if sc else \
                        (f"M{what[-1]} / SF", "P / SF (tension +)")
                g.set_data([([a for a, _b in xy], [b for _a, b in xy], QtGui.QColor(30, 90, 200), "")], xl, yl,
                           title=what + (" (PB and Pt / Pc: each member's own)" if kind == "concrete" and not typed_f
                                         else ""))
                continue
            if par["limits"] != "typed":
                real.setEnabled(False)
                g.set_data([], message="Each member's own - see Generated Hinges")
                continue
            lose = par["loss"] != "none"
            at_pl = what.endswith("L")
            comp = what[:2] if what != "P" else "P"
            b = PH.param_backbone(par, comp, at_pl and par["loss"] == "dependent")
            keys = ("Pt", "Pc") if comp == "P" else (comp, comp)
            ok = typed_f and typed_d and all(par["sf_" + k] > 0 and par["dsf_" + k] > 0 for k in keys)
            real.setEnabled(ok)
            sc = ok and real.isChecked()
            series, marks = [], []
            for sgn, side, k in ((1.0, "+", keys[0]), (-1.0, "-", keys[1])):
                kx, ky = (par["dsf_" + k], par["sf_" + k]) if sc else (1.0, 1.0)
                xs = [sgn * x * kx for _l, x, _y in b[side]]
                ys = [sgn * y * ky for _l, _x, y in b[side]]
                series.append((xs, ys, QtGui.QColor(30, 90, 200), ""))
                if sgn > 0 or comp == "P":
                    marks += [(x, y, lab, QtGui.QColor(90, 90, 90)) for (lab, _x, _y), x, y in zip(b[side], xs, ys)
                              if lab and lab != "A"]
            if comp == "M3" and par["cap"] != "dependent":
                kx = par["dsf_M3"] if sc else 1.0
                ky = par["sf_M3"] if sc else 1.0
                xs, ys = [x for _l, x, _y in b["+"]], [y for _l, _x, y in b["+"]]
                marks += [(par[k] * kx, _interp(xs, ys, par[k]) * ky, k.upper(), QtGui.QColor(40, 150, 60))
                          for k in ("io", "ls", "cp")]
            un, fm = (lu, fu) if comp == "P" else (ru, mu)
            g.set_data(series, f"Plastic deformation ({un})" if sc else "Plastic deformation / SF",
                       f"{comp} ({fm})" if sc else f"{comp} / SF", marks,
                       title=f"{comp}" + (" at PL" if at_pl else (" at PU" if lose and par["loss"] == "dependent" and
                                                                  comp != "P" else "")))

    def accept(self):
        par = self.values()
        if par["cap"] == "dependent":
            for col in par["cap_dep"]:
                if not col[0] <= col[1] <= col[2]:
                    QtWidgets.QMessageBox.warning(self, self.windowTitle(), "Capacities: IO <= LS <= CP in each column.")
                    return
        for k in ("aT2", "aC2", "aT3", "aC3", "beta", "gamma"):
            if par[k] <= 1.0:
                QtWidgets.QMessageBox.warning(self, self.windowTitle(), f"{k} must be over 1.")
                return
        # (22 Dec 2026, Codex E1 C0) scale factors over 0 - the analysis cannot use 0
        names = {"Pt": "Tension", "Pc": "Compression", "M2": "Bending, axis 2", "M3": "Bending, axis 3"}
        bad = []
        if not self.use_f.isChecked():
            bad += [f"force SF, {names[k[3:]]}" for k in ("sf_Pt", "sf_Pc", "sf_M2", "sf_M3") if par[k] <= 0]
        if not self.use_d.isChecked():
            bad += [f"deformation SF, {names[k[4:]]}" for k in ("dsf_Pt", "dsf_Pc", "dsf_M2", "dsf_M3")
                    if par[k] <= 0]
        curv = self.spec.currentData() == "curvature"
        if curv and self.lp.value() <= 0:
            bad.append("hinge length")
        if bad:
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), "Must be over 0:\n" + "\n".join(bad))
            return
        if par["cyclic"] == "user":
            for lab, k in (("2", "cyc_defs2"), ("3", "cyc_defs3")):
                if any(y < x for x, y in zip(par[k], par[k][1:])):
                    QtWidgets.QMessageBox.warning(self, self.windowTitle(),
                                                  f"Cyclic degradation: bending {lab} deformations must not decrease.")
                    return
        p = self.p
        p.par = par
        p.lc_ratio = self.lc.value()
        p.curve_kind = "curvature" if curv else ""
        p.curve_length_relative = self.lp_rel.isChecked()
        if self.lp_rel.isChecked():
            p.curve_length_rel = self.lp.value()
        else:
            p.curve_length_abs = self.lp.value()
        p.yield_from_member = self.use_f.isChecked()
        p.use_yield_deformation = self.use_d.isChecked()
        if self.steel:
            p.compression_yield = "buckling" if self.pcr.isChecked() else ""
            p.buckling_k = self.kbuck.value()
        p.hysteresis = "Isotropic"
        if p.generated:
            p.generated = ""
        super().accept()


class UserSurfaceDialog(QtWidgets.QDialog):
    """(23 Dec 2026, ETABS's Interaction Surface Data, own layout) the user surface: curves of (P, M2, M3)
    points, ordered from the most compressive P to the most tensile (tension +); all curves with as many
    points and the same first and last points."""

    def __init__(self, parent, curves, units):
        super().__init__(parent)
        self.setWindowTitle("User Interaction Surface")
        fu, mu = units.label("force"), units.label("moment")
        v = QtWidgets.QVBoxLayout(self)
        top = QtWidgets.QHBoxLayout()
        self.n_curves = QtWidgets.QSpinBox()
        self.n_curves.setRange(1, 72)
        self.n_pts = QtWidgets.QSpinBox()
        self.n_pts.setRange(2, 60)
        curves = [list(cv) for cv in curves] or [[(-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)],
                                                 [(-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)],
                                                 [(-1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0)],
                                                 [(-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0)]]
        self.n_curves.setValue(len(curves))
        self.n_pts.setValue(max(len(cv) for cv in curves))
        for lab, w in (("Curves", self.n_curves), ("Points per curve", self.n_pts)):
            top.addWidget(QtWidgets.QLabel(lab))
            top.addWidget(w)
        rb = QtWidgets.QPushButton("Resize")
        rb.setAutoDefault(False)
        rb.clicked.connect(self._resize)
        top.addWidget(rb)
        top.addStretch(1)
        v.addLayout(top)
        self.tab = QtWidgets.QTableWidget(0, 4)
        self.tab.setHorizontalHeaderLabels(["Curve", f"P [{fu}]", f"M2 [{mu}]", f"M3 [{mu}]"])
        self.tab.verticalHeader().setDefaultSectionSize(20)
        v.addWidget(self.tab)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        self._fill(curves)
        self.resize(460, 420)

    def _fill(self, curves):
        rows = [(k, pt) for k, cv in enumerate(curves) for pt in cv]
        self.tab.setRowCount(len(rows))
        for r, (k, pt) in enumerate(rows):
            it = QtWidgets.QTableWidgetItem(str(k + 1))
            it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
            self.tab.setItem(r, 0, it)
            for c in range(3):
                self.tab.setItem(r, c + 1, QtWidgets.QTableWidgetItem(_num(pt[c], ".6g")))

    def _read(self):
        out = {}
        for r in range(self.tab.rowCount()):
            k = int(self.tab.item(r, 0).text()) - 1
            vals = []
            for c in range(3):
                it = self.tab.item(r, c + 1)
                vals.append(float(it.text()) if it is not None and it.text().strip() else 0.0)
            out.setdefault(k, []).append(tuple(vals))
        return [out[k] for k in sorted(out)]

    def _resize(self):
        try:
            cur = self._read()
        except ValueError:
            cur = []
        nc, npts = self.n_curves.value(), self.n_pts.value()
        new = []
        for k in range(nc):
            cv = list(cur[k]) if k < len(cur) else list(cur[-1] if cur else [(0.0, 0.0, 0.0)])
            cv = (cv + [cv[-1]] * npts)[:npts]
            new.append(cv)
        self._fill(new)

    def accept(self):
        try:
            self.curves = self._read()
        except ValueError:
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), "Type numbers.")
            return
        super().accept()


class HingeDefaultsDialog(QtWidgets.QDialog):
    """New Hinge Property (22 Dec 2026, owner): the material - Concrete, Steel or User Defined -, the standard and the
    members; OK and it is in the list, ready.  Adjust the values opens its data next, Modify/Show later.  Other type and
    User Defined go on to the type (HingeTypeDialog), as ETABS's workflow."""

    # (text, default_hinge's kind, members it has values for, words)
    CONCRETE = (("ASCE 41-17", "asce4117", 2, "Each member's own strength, rotations and IO, LS, CP. Ready to use."),
                ("DPT 1303-57", "dpt", 2, "Each member's strength; one table row for all of them: check it suits."),
                ("EN 1998-3", "en", 2, "Each member's own values; columns at P/(Ag f'c) 0.10: check it."),
                ("ATC-40", "concrete", 1, "Each member's strength; Table 9-6 beams, conforming, one row: check it suits."))
    STEEL = (("AISC 342-22", "aisc342", 2, "Each member's own strength, rotations and IO, LS, CP. Ready to use."),
             ("FEMA 273", "steel", 1, "Each member's strength; Table 5-4 beams, one row: check it suits."))

    def __init__(self, parent=None, model=None):
        super().__init__(parent)
        self.setWindowTitle("New Hinge Property")
        self.units = getattr(model, "units", None)
        v = QtWidgets.QVBoxLayout(self)
        row = QtWidgets.QHBoxLayout()
        self.concrete = QtWidgets.QRadioButton("Concrete")
        self.steel = QtWidgets.QRadioButton("Steel")
        self.user = QtWidgets.QRadioButton("User Defined")
        for w in (self.concrete, self.steel, self.user):
            row.addWidget(w)
        row.addStretch(1)
        v.addLayout(row)
        f = QtWidgets.QFormLayout()
        self.standard = QtWidgets.QComboBox()
        self.members = QtWidgets.QComboBox()
        f.addRow("Standard", self.standard)
        f.addRow("For", self.members)
        v.addLayout(f)
        self.info = QtWidgets.QLabel("")
        self.info.setWordWrap(True)
        self.info.setMinimumHeight(2 * self.fontMetrics().lineSpacing() + 2)
        v.addWidget(self.info)
        self.adjust = QtWidgets.QCheckBox("Adjust the values")
        self.adjust.setToolTip("Open its data next; or later, Modify/Show Property")
        v.addWidget(self.adjust)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        (self.steel if self._mostly_steel(model) else self.concrete).setChecked(True)
        for w in (self.concrete, self.steel, self.user):
            w.toggled.connect(lambda on: self._material() if on else None)
        self.standard.currentIndexChanged.connect(self._standard)
        self.members.currentIndexChanged.connect(self._sync)
        self._material()
        self.setMinimumWidth(360)

    @staticmethod
    def _mostly_steel(model) -> bool:
        """The material the window opens on: that of most of the model's beams and columns (concrete without any)."""
        if model is None:
            return False
        from ..design.hinge_limits import is_steel
        n = [0, 0]
        for k, fr in model.frames.items():
            if fr.type in ("Beam", "Column"):
                n[bool(is_steel(model, k))] += 1
        return n[1] > n[0]

    def _rows(self):
        return self.CONCRETE if self.concrete.isChecked() else self.STEEL if self.steel.isChecked() else ()

    def _material(self):
        self.standard.blockSignals(True)
        self.standard.clear()
        for text, kind, _n, _w in self._rows():
            self.standard.addItem(text, kind)
        self.standard.blockSignals(False)
        self._standard()

    def _standard(self, *_):
        rows = self._rows()
        self.members.blockSignals(True)
        self.members.clear()
        if rows:
            if rows[self.standard.currentIndex()][2] == 2:
                self.members.addItem("Beams and columns", "both")
            self.members.addItem("Beams", "beam")
            if self.members.count() > 1:
                self.members.addItem("Columns", "column")
            self.members.addItem("Other type...", "")
        self.members.blockSignals(False)
        self._sync()

    def _sync(self, *_):
        rows = self._rows()
        self.standard.setEnabled(bool(rows))
        self.members.setEnabled(bool(rows))
        ready = bool(self.members.currentData())
        self.adjust.setEnabled(ready)
        self.info.setText(rows[self.standard.currentIndex()][3] if ready else
                          "Next: its type and values." if rows else "Next: its type and a curve to type.")

    def choice(self) -> str:
        """default_hinge's kind."""
        return str(self.standard.currentData()) if self._rows() else "user"

    def ready(self) -> Dict[str, HingeProperty]:
        """{name: property} complete; {} for a type to pick next."""
        what = self.members.currentData()
        if not self._rows() or not what:
            return {}
        kind, steel = self.choice(), self.steel.isChecked()
        uses = {"beam": ("Beam",), "column": ("Column",)}.get(what, ("Beam", "Column"))
        if kind in ("asce4117", "aisc342"):
            from ..design.hinge_limits import recommended_kinds
            return {p.name: p for u in uses for p in recommended_kinds()[(u, steel, False)]}
        out = {}
        for u in uses:
            for dof in ("M3",) if u == "Beam" else ("M3", "M2"):
                name = f"{self.standard.currentText()} {u}" + (f" {dof}" if u == "Column" else "")
                p = out[name] = default_hinge(name, kind, dof, self.units)
                if u == "Column":
                    p.pm_interaction = True
                if p.table:
                    p.table["member"] = u.lower()
                    if kind == "dpt":  # (the column's row, conforming - P/(Ag f'c) and ties as its table opens)
                        vals, _row = HD.table_values(p.table)
                        p.points, p.acceptance = HD.table_points(vals), tuple(vals[3:6])
        return out


class HingeTypeDialog(QtWidgets.QDialog):
    """(23 Dec 2026, ETABS's small Hinge Property Data - Codex's screen 17b) Add New: the name, Force Controlled
    (Brittle) or Deformation Controlled (Ductile) and the type; Modify/Show Hinge Property... opens its data."""

    def __init__(self, list_dlg, name: str, parent=None, defaults: str = ""):
        super().__init__(parent or list_dlg)
        self.ld, self.prop_name = list_dlg, name
        # (23 Dec 2026) a new property: its values follow the type picked (default_hinge of these defaults)
        self.defaults = defaults
        self.setWindowTitle("Hinge Property Data")
        v = QtWidgets.QVBoxLayout(self)
        g1 = QtWidgets.QGroupBox("Hinge Property Name")
        l1 = QtWidgets.QVBoxLayout(g1)
        self.name = QtWidgets.QLineEdit(name)
        l1.addWidget(self.name)
        v.addWidget(g1)
        g2 = QtWidgets.QGroupBox("Hinge Type")
        l2 = QtWidgets.QVBoxLayout(g2)
        self.brittle = QtWidgets.QRadioButton("Force Controlled  (Brittle)")
        self.ductile = QtWidgets.QRadioButton("Deformation Controlled  (Ductile)")
        self.ductile.setChecked(True)
        self.kind = QtWidgets.QComboBox()
        for txt, code in HINGE_TYPES:
            self.kind.addItem(txt, code)
            if code is None:
                it = self.kind.model().item(self.kind.count() - 1)
                it.setEnabled(False)
                it.setToolTip(HINGE_TYPE_PENDING.get(txt, "Not done yet"))
        self.kind.setCurrentIndex(self.kind.findText("Moment M3"))
        self.modify_btn = QtWidgets.QPushButton("Modify/Show Hinge Property...")
        self.modify_btn.setAutoDefault(False)
        self.modify_btn.clicked.connect(self.modify)
        for w in (self.brittle, self.ductile, self.kind, self.modify_btn):
            l2.addWidget(w)
        v.addWidget(g2)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        self.kind.currentIndexChanged.connect(self._sync)
        self.brittle.toggled.connect(self._sync)
        self._sync()

    def _sync(self, *_):
        """The property follows the type picked (a new user property: ETABS's defaults)."""
        p = self.ld.props[self.prop_name]
        code = self.kind.currentData()
        coupled = code in ("PMM", "FPM3") or code in INTERACTING_DOFS
        self.brittle.setEnabled(not coupled)
        if coupled:
            self.ductile.setChecked(True)
        if code in ("PMM", "FPM3"):
            p.dof = code
            p.fiber_from_member = True
            p.table, p.yield_from_member = {}, False
            return
        if self.defaults and code != p.dof:
            p = self.ld.props[self.prop_name] = default_hinge(self.prop_name, self.defaults, code,
                                                              self.ld.doc.model.units)
        p.dof = code
        p.behavior = "brittle" if self.brittle.isChecked() else "ductile"
        if p.table and code not in ("M2", "M3") and code not in INTERACTING_DOFS:
            p.table, p.yield_from_member = {}, False

    def modify(self):
        self._rename()
        if self.ld.props[self.prop_name].is_interacting:
            cls = ParametricHingeDialog if self.ld.props[self.prop_name].dof in ("PARS", "PARC") \
                else InteractingHingeDialog
            cls(self.ld.doc, self, self.prop_name, self.ld.props).exec()
            return
        HingePropertiesDialog(self.ld.doc, self, edit=self.prop_name, props=self.ld.props).exec()

    def _rename(self) -> bool:
        new = self.name.text().strip()
        if not new or new == self.prop_name:
            return bool(new)
        if new in self.ld.props:
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), f"{new} is already a hinge property.")
            return False
        p = self.ld.props.pop(self.prop_name)
        p.name = new
        self.ld.props[new] = p
        self.prop_name = new
        return True

    def accept(self):
        if not self._rename():
            return
        super().accept()


class HingeListDialog(QtWidgets.QDialog):
    """Define > Nonlinear Hinges > Frame Hinges (23 Dec 2026, as ETABS 21's Define Frame/Wall Hinge Properties,
    Codex's screens 04 and 17a): Defined Hinge Props (All Hinge Props with Show Generated Props) with Name, and
    with Show Hinge Details its Type, Behavior, Generated and From; Click to: Add New Property... (the small
    Hinge Property Data first), Add Copy of Property..., Modify/Show Property..., Delete Property; Convert Auto
    To User Prop for a generated one.  OK puts the list in the model; Cancel leaves the model as it was."""

    def __init__(self, doc, parent=None, selected: Sequence[str] = ()):
        super().__init__(parent)
        self.doc, self.selected = doc, list(selected)
        self.setWindowTitle("Define Frame/Wall Hinge Properties")
        self.resize(820, 420)
        self.props: Dict[str, HingeProperty] = copy.deepcopy(dict(doc.model.hinge_properties))
        self._gen: List[dict] = []
        lay = QtWidgets.QHBoxLayout(self)
        self.listgroup = QtWidgets.QGroupBox("Defined Hinge Props")
        gl = QtWidgets.QVBoxLayout(self.listgroup)
        self.table = QtWidgets.QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Name", "Type", "Behavior", "Generated", "From"])
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(20)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.cellDoubleClicked.connect(lambda *_: self.modify())
        self.table.itemSelectionChanged.connect(self._enable)
        gl.addWidget(self.table)
        self.note = QtWidgets.QLabel("" if self.props else "Add New Property, then OK: ready to use.")
        self.note.setWordWrap(True)
        gl.addWidget(self.note)
        lay.addWidget(self.listgroup, 1)
        col = QtWidgets.QVBoxLayout()
        clk = QtWidgets.QGroupBox("Click to:")
        cl = QtWidgets.QVBoxLayout(clk)
        self.buttons = {}
        for key, text, slot in (("add", "Add New Property...", self.add), ("copy", "Add Copy of Property...", self.copy),
                                ("modify", "Modify/Show Property...", self.modify),
                                ("delete", "Delete Property", self.delete)):
            b = QtWidgets.QPushButton(text)
            b.setAutoDefault(False)
            b.clicked.connect(slot)
            cl.addWidget(b)
            self.buttons[key] = b
        col.addWidget(clk)
        self.show_details = QtWidgets.QCheckBox("Show Hinge Details")
        self.show_generated_box = QtWidgets.QCheckBox("Show Generated Props")
        self.show_generated_box.setToolTip("The hinges the analysis builds from the properties on each frame (named "
                                           "frame + H + number), read only")
        col.addWidget(self.show_details)
        col.addWidget(self.show_generated_box)
        self.convert_btn = QtWidgets.QPushButton("Convert Auto To User Prop")
        self.convert_btn.setAutoDefault(False)
        self.convert_btn.setToolTip("A user hinge property with the values the generated hinge picked is built with; "
                                    "its frame uses it after OK")
        self.convert_btn.clicked.connect(self._convert_picked)
        col.addWidget(self.convert_btn)
        # (kept: the generated hinges in their own window, with the curve each is built with)
        self.buttons["generated"] = QtWidgets.QPushButton("Generated Details...")
        self.buttons["generated"].setAutoDefault(False)
        self.buttons["generated"].clicked.connect(self.show_generated)
        col.addWidget(self.buttons["generated"])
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
        self.show_details.toggled.connect(lambda *_: self._fill(self.current()))
        self.show_generated_box.toggled.connect(self._generated_toggled)
        self._fill()

    def _generated_toggled(self, on):
        self._gen = self._generated_rows() if on else []
        self.listgroup.setTitle("All Hinge Props" if on else "Defined Hinge Props")
        self._fill(self.current())

    def _generated_rows(self) -> List[dict]:
        m = copy.deepcopy(self.doc.model)
        m.hinge_properties = copy.deepcopy(self.props)
        g = GeneratedHingesDialog.__new__(GeneratedHingesDialog)
        g.model, g.doc = m, self.doc
        rows = GeneratedHingesDialog._rows(g)
        moved = getattr(self, "_reassign", {})
        return [r for r in rows if (r["frame"], r["index"]) not in moved]

    def _row_values(self, p: HingeProperty):
        beh = "Force Controlled" if getattr(p, "behavior", "ductile") == "brittle" else "Deformation Controlled"
        frm = "Auto" if p.generated else (f"{p.table.get('standard', '')} table" if p.table else "User")
        limits = (getattr(p, "par", None) or {}).get("limits", "typed") if p.dof in ("PARS", "PARC") else "typed"
        if limits != "typed":
            frm = "Section analysis" if limits == "section" else (
                "AISC 342-22" if p.dof == "PARS" else "ASCE 41-17") + " table"
        return [hinge_type_text(p), beh, "No", frm]

    def _fill(self, keep: Optional[str] = None):
        names = sorted(self.props)
        t = self.table
        details = self.show_details.isChecked()
        rows = [(n, self._row_values(self.props[n]), None) for n in names]
        for r in self._gen:
            hp = self.props.get(r["property"])
            vals = self._row_values(hp) if hp is not None else ["?", "?", "", ""]
            vals[2], vals[3] = "Yes", r["property"]
            rows.append((r["name"], vals, r))
        t.setRowCount(len(rows))
        grey = QtGui.QColor(215, 215, 215)
        self._rowinfo = []
        for i, (n, vals, gen) in enumerate(rows):
            for k, v in enumerate([n] + vals):
                it = QtWidgets.QTableWidgetItem(v)
                it.setData(QtCore.Qt.UserRole, n)
                if gen is not None:
                    it.setBackground(grey)
                t.setItem(i, k, it)
            self._rowinfo.append(gen)
        for c in range(1, 5):
            t.setColumnHidden(c, not details)
        t.resizeColumnsToContents()
        t.horizontalHeader().setStretchLastSection(True)
        keys = [r[0] for r in rows]
        if keys:
            t.selectRow(keys.index(keep) if keep in keys else 0)
        self._enable()

    def _picked_generated(self) -> Optional[dict]:
        r = self.table.currentRow()
        info = getattr(self, "_rowinfo", [])
        return info[r] if 0 <= r < len(info) else None

    def _enable(self, *_):
        gen = self._picked_generated() is not None
        has = self.table.rowCount() > 0 and self.table.currentRow() >= 0
        self.buttons["add"].setEnabled(not gen)
        self.buttons["copy"].setEnabled(has and not gen)
        self.buttons["modify"].setEnabled(has)
        self.buttons["delete"].setEnabled(has and not gen)
        self.convert_btn.setVisible(self.show_generated_box.isChecked())
        self.convert_btn.setEnabled(gen)

    def _convert_picked(self):
        row = self._picked_generated()
        if row is None:
            return None
        name = self.convert(row)
        if name and self.show_generated_box.isChecked():
            self._gen = self._generated_rows()
            self._fill(name)
        return name

    def current(self) -> Optional[str]:
        r = self.table.currentRow()
        it = self.table.item(r, 0) if r >= 0 else None
        if it is None or self._picked_generated() is not None:
            return None
        return it.data(QtCore.Qt.UserRole)

    def _edit(self, name) -> bool:
        before = copy.deepcopy(self.props.get(name))
        if self.props[name].is_interacting:
            cls = ParametricHingeDialog if self.props[name].dof in ("PARS", "PARC") else InteractingHingeDialog
            d = cls(self.doc, self, name, self.props)
        else:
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

    def add_ready(self, props: Dict[str, HingeProperty]) -> List[str]:
        """Complete properties into the list; a name there already: the new one gets a number."""
        new = []
        for n, p in props.items():
            k, use = 1, n
            while use in self.props:
                k, use = k + 1, f"{n} {k + 1}"
            self.props[use] = dataclasses.replace(copy.deepcopy(p), name=use)
            new.append(use)
        self.show_details.setChecked(True)
        self._fill(new[0])
        self.note.setText(f"Added {len(new)}. OK, then Assign > Frame > Hinges.")
        return new

    def add(self):
        """Add New Property: the material, standard and members (HingeDefaultsDialog); OK and it is in the list, ready
        (22 Dec 2026, owner: one button, nothing to adjust), its data opened next with Adjust the values.  Other type
        and User Defined as ETABS's workflow: the name, behaviour and type (HingeTypeDialog), then its data
        (Modify/Show Hinge Property...)."""
        dd = HingeDefaultsDialog(self, self.doc.model)
        if dd.exec() != QtWidgets.QDialog.Accepted:
            return None
        ready = dd.ready()
        if ready:
            new = self.add_ready(ready)
            if dd.adjust.isChecked():
                for n in new:
                    self._edit(n)
                self._fill(new[0])
            return new[0]
        n = self._new_name("FH")
        self.props[n] = default_hinge(n, dd.choice(), units=self.doc.model.units)
        before = copy.deepcopy(self.props)
        d = HingeTypeDialog(self, n, defaults=dd.choice())
        if d.exec() != QtWidgets.QDialog.Accepted:
            self.props = before
            del self.props[n]
            self._fill()
            return None
        n = d.prop_name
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
        gen = self._picked_generated()
        if gen is not None:  # (a generated hinge: read only, in its own window)
            self.show_generated(select=gen["name"])
            return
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

    def show_generated(self, select: Optional[str] = None):
        m = copy.deepcopy(self.doc.model)
        m.hinge_properties = copy.deepcopy(self.props)
        for (fr, k), n in getattr(self, "_reassign", {}).items():  # (converted earlier in this window)
            if fr in m.frames and k < len(m.frames[fr].hinges):
                m.frames[fr].hinges[k].property = n
        g = GeneratedHingesDialog(m, self, doc=self.doc, on_convert=self.convert)
        if select is not None:
            for i, r in enumerate(g.rows):
                if r["name"] == select:
                    g.table.selectRow(i)
        g.exec()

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
        self.detail.verticalHeader().setDefaultSectionSize(22)
        self.detail.setMinimumWidth(300)
        lh.addWidget(self.detail, 1)
        gv = QtWidgets.QVBoxLayout()
        # (22 Dec 2026, Codex P1-5) a parametric hinge: its yield surface or a component's curve
        self.graph = QtWidgets.QComboBox()
        for t_, k_ in (("Surface P-M3", "P-M3"), ("Surface P-M2", "P-M2"), ("Surface M2-M3", "M2-M3"), ("Curve M3", "M3"),
                       ("Curve M2", "M2"), ("Curve P", "P")):
            self.graph.addItem(t_, k_)
        self.graph.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
        self.graph.currentIndexChanged.connect(self._param_plot)
        gv.addWidget(self.graph)
        self.plot = XYPlot(min_size=(320, 190))
        gv.addWidget(self.plot, 1)
        lh.addLayout(gv, 1)
        split.addWidget(low)
        split.setSizes([200, 290])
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
        self.export_btn = bb.addButton("Export...", QtWidgets.QDialogButtonBox.ActionRole)
        self.export_btn.setAutoDefault(False)
        self.export_btn.setToolTip("Every hinge's values, one per row, with where they come from")
        self.export_btn.setEnabled(bool(self.rows))
        self.export_btn.clicked.connect(self.export)
        # (22 Dec 2026, owner: worked out besides the tables)
        self.compare_btn = bb.addButton("Compare...", QtWidgets.QDialogButtonBox.ActionRole)
        self.compare_btn.setAutoDefault(False)
        self.compare_btn.setToolTip("Bending rotations as used, by a standard's table and by the section's analysis")
        self.compare_btn.setEnabled(any(set(("M2", "M3")) & {r["dof"]} or r["dof"] in ("PARS", "PARC", "PMM") or
                                        "M" in str(r["dof"]) for r in self.rows))
        self.compare_btn.clicked.connect(self.compare)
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

    def compare(self):
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            from ..engine.nonlinear.hinge_place import compare
            rows, why = compare(self.model, *self._meshed()), ""
        except Exception as exc:  # noqa: BLE001 (said in the window)
            rows, why = [], str(exc)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        d = HingeCompareDialog(self.model, rows, self, why)
        d.exec()
        d.deleteLater()

    def _meshed(self):
        doc = self.doc
        res = getattr(doc, "results", None) if doc is not None else None
        if res is not None and getattr(res, "engine", None) is not None:
            return res.am, res.engine.asm
        am = doc.analysis_mesh() if doc is not None else None
        if am is None:
            from ..mesh.mesher import build_analysis_model
            am = build_analysis_model(self.model)
        from ..engine.solvers import Engine
        return am, Engine(self.model, am).asm

    def _rows(self) -> List[dict]:
        from ..engine.nonlinear.hinge_place import generated
        try:
            return generated(self.model, *self._meshed())
        except Exception:  # (an incomplete model: no list)
            return []

    def _units(self, dof):
        du = _du()
        fq = "force" if dof in ("P", "V2", "V3") else "moment"
        mf = self.model.units.factor(fq)
        fk = (du.factor(fq) if du else 1.0) / mf  # SI -> shown
        fu = du.label(fq) if du else self.model.units.label(fq)
        if dof in ("M2", "M3", "T") + INTERACTING_DOFS:
            return 1.0, "rad", fk, fu
        lf = self.model.units.factor("length")
        return self._lk / lf, self._lu, fk, fu

    def _shown(self, q: str, x):
        """(value in the display units, its unit) of an SI value of quantity ``q`` ("" a plain number or text)."""
        if isinstance(x, str) or not q:
            return x, ""
        if q == "angle":
            return x, "rad"
        du = _du()
        k = (du.factor(q) if du else 1.0) / self.model.units.factor(q)
        return x * k, (du.label(q) if du else self.model.units.label(q))

    def export_list(self) -> List[dict]:
        out = []
        for r in self.rows:
            base = {"Name": r["name"], "Frame": r["frame"], "End": r["end"], "DOF": r["dof"], "Property": r["property"]}
            if r.get("param"):
                vals = [(n,) + self._shown(q, x) + (src,) for n, q, x, src in r["param"]]
            elif r.get("used"):
                vals = [(n + side, x * k, un, "") for n, un, xp, xn, k in self._lines(r)
                        for side, x in ((" +", xp), (" -", xn)) if x is not None]
            else:
                vals = [("Note", r.get("error") or r.get("note") or "", "", "")]
            out += [dict(base, Item=n, Value=x, Unit=u, Source=src) for n, x, u, src in vals]
        return out

    def export(self):
        path, _f = QtWidgets.QFileDialog.getSaveFileName(self, "Export hinges", "hinges.csv",
                                                         "CSV (*.csv);;Excel (*.xlsx)")
        return _export(self, path, self.export_list(), "Generated Hinges") if path else None

    def _param_show(self, r):
        """A parametric or interacting hinge: each value and where it comes from."""
        t = self.detail
        t.setHorizontalHeaderLabels(["", "Value", "From"])
        t.setRowCount(len(r["param"]))
        for k, (n, q, x, src) in enumerate(r["param"]):
            x, un = self._shown(q, x)
            for c, txt in enumerate((f"{n} ({un})" if un else n, x if isinstance(x, str) else _num(x, ".7g"), src)):
                it = QtWidgets.QTableWidgetItem(txt)
                it.setToolTip(txt)
                if src.startswith("starting value"):
                    it.setForeground(QtGui.QColor(178, 106, 0))
                t.setItem(k, c, it)
        t.resizeColumnsToContents()
        par = "hinge" in r
        self.graph.setVisible(par)
        if par:
            self._param_plot()
        else:
            self.plot.set_data([], message=r["note"])
        self.note.setText(f"{r['name']}: {r['frame']} end {r['end']}, {r['dof']}, from {r['property']} - read only; "
                          "P tension +, unless written compression +")

    def _param_plot(self, *_):
        i = self.table.currentRow()
        r = self.rows[i] if 0 <= i < len(self.rows) else {}
        if "hinge" not in r:
            return
        from ..engine.nonlinear import pmm_hinge as PH
        h, what = r["hinge"], self.graph.currentData()
        (sP, fu), (sM, mu) = self._shown("force", 1.0), self._shown("moment", 1.0)
        sf, dsf, par = h["sf"], h["dsf"], h["par"]
        blue = QtGui.QColor(30, 90, 200)
        title = f"{r['name']} = {r['property']} at {r['frame']} {r['end']}"
        if "-" in what:
            pts = PH.param_surface(par, h["kind"], what, sf["Pt"] / sf["Pc"])
            if what == "M2-M3":
                xs, ys = [x * sf["M2"] * sM for x, _y in pts], [y * sf["M3"] * sM for _x, y in pts]
                xl, yl = f"M2 ({mu})", f"M3 ({mu})"
            else:
                m = "M" + what[-1]
                xs = [x * sf[m] * sM for x, _y in pts]
                ys = [y * sP * (sf["Pt"] if y >= 0 and h["kind"] == "steel" else sf["Pc"]) for _x, y in pts]
                xl, yl = f"{m} ({mu})", f"P ({fu}, tension +)"
            self.plot.set_data([(xs, ys, blue, "")], xl, yl, title=title)
            return
        b = PH.param_backbone(par, what)
        sL, lu = self._shown("length", 1.0)
        series = []
        for sg, side, k in ((1.0, "+", "Pt" if what == "P" else what), (-1.0, "-", "Pc" if what == "P" else what)):
            kx, ky = (dsf[k] * sL, sf[k] * sP) if what == "P" else (dsf[k], sf[k] * sM)
            series.append(([sg * x * kx for _l, x, _y in b[side]], [sg * y * ky for _l, _x, y in b[side]], blue, ""))
        marks = []
        if what == "M3" and par.get("cap") != "dependent":
            xs, ys = series[0][0], series[0][1]
            marks = [(par[k] * dsf["M3"], _interp(xs, ys, par[k] * dsf["M3"]), k.upper(), QtGui.QColor(40, 150, 60))
                     for k in ("io", "ls", "cp")]
        self.plot.set_data(series, f"Plastic deformation ({lu if what == 'P' else 'rad'})",
                           f"{what} ({fu if what == 'P' else mu})", marks,
                           title=title + (" (at PU)" if par.get("loss") == "dependent" and what != "P" else ""))

    def _lines(self, r) -> List[tuple]:
        """[(name, unit, + value, - value, factor to the unit)] of a curve hinge."""
        dk, du_, fk, fu = self._units(r["dof"])
        u = r["used"]
        pos = u["points"]
        neg = u["points_neg"] or pos
        acc, acc_n = u["acceptance"], u["acceptance_neg"] or u["acceptance"]
        sfd = u.get("def_sf") or None
        sfd_n = u.get("def_sf_neg") or sfd
        lines = [("Force SF", fu, u.get("force_sf"), u.get("force_sf_neg"), fk),
                 ("Deformation SF", du_, sfd, sfd_n, dk),
                 ("Yield force B", fu, pos[0][1] if pos else None, neg[0][1] if neg else None, fk)]
        names = ("DL", "SD", "NC") if is_en_hinge(self.model, r["property"]) else ("IO", "LS", "CP")
        for k, lab in enumerate(names):
            a = acc[k] if acc else None
            b = acc_n[k] if acc_n else None
            if u.get("brittle"):
                lines.append((f"{lab} (force / max)", "", a, b, 1.0))
                continue
            lines.append((f"{lab} plastic", du_, a, b, dk))
            if sfd and a is not None:
                lines.append((f"{lab} / SF", "", a / sfd, (b / sfd_n) if (b is not None and sfd_n) else None, 1.0))
        return lines

    def _show(self):
        i = self.table.currentRow()
        t = self.detail
        self.graph.setVisible(False)
        if i < 0 or i >= len(self.rows):
            t.setRowCount(0)
            self.plot.set_data([], message="Pick a hinge")
            self.note.setText("")
            return
        r = self.rows[i]
        u = r.get("used")
        self.convert_btn.setEnabled(u is not None)
        if r.get("param"):
            self._param_show(r)
            return
        t.setHorizontalHeaderLabels(["", "+", "-"])
        if u is None:
            t.setRowCount(0)
            msg = r.get("error") or r.get("note") or "no curve"
            self.plot.set_data([], message=msg)
            self.note.setText(msg)
            return
        dk, du_, fk, fu = self._units(r["dof"])
        pos = u["points"]
        neg = u["points_neg"] or pos
        acc = u["acceptance"]
        brittle = bool(u.get("brittle"))
        names = ("DL", "SD", "NC") if is_en_hinge(self.model, r["property"]) else ("IO", "LS", "CP")
        lines = self._lines(r)
        t.setRowCount(len(lines))
        for k, (lab, un, a, b, scale) in enumerate(lines):
            for c, x in enumerate((lab, a, b)):
                txt = (f"{lab} ({un})" if un else lab) if c == 0 else ("" if x is None else _num(x * scale, ".7g"))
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


class HingeCompareDialog(QtWidgets.QDialog):
    """(22 Dec 2026, owner: besides the tables' values, worked out ones too) every bending hinge's plastic rotations
    as the analysis uses them, by a standard's table and by its own section's moment - curvature (hinge_place.compare)."""

    SETS = (("used", "Used"), ("table", "Table"), ("section", "Section"))
    HEAD = ("C", "IO", "LS", "CP")

    def __init__(self, model, rows: List[dict], parent=None, why: str = ""):
        super().__init__(parent)
        self.model, self.rows = model, rows
        self.setWindowTitle("Compare Bending Rotations")
        self.resize(980, 460)
        v = QtWidgets.QVBoxLayout(self)
        du = _du()
        self._k = (du.factor("force") if du else 1.0) / model.units.factor("force")
        self._fu = du.label("force") if du else model.units.label("force")
        top = QtWidgets.QLabel("Plastic rotation, rad. Table: from tests. Section: flexure and shear - no lap splice or "
                               "loss in cycles; a hinge uses it not over the table unless told to.")
        top.setWordWrap(True)
        v.addWidget(top)
        heads = ["Name", "Axis", "Side", f"Gravity P ({self._fu})"] + [f"{t} {h}" for _k, t in self.SETS
                                                                      for h in self.HEAD] + ["Section / Table, CP"]
        t = self.table = QtWidgets.QTableWidget(len(rows), len(heads))
        t.setHorizontalHeaderLabels(heads)
        t.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        t.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        t.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        t.verticalHeader().setVisible(False)
        for i, r in enumerate(rows):
            for c, x in enumerate(self._cells(r)):
                it = QtWidgets.QTableWidgetItem("-" if x is None else x if isinstance(x, str) else _num(x, ".4g"))
                t.setItem(i, c, it)
        t.resizeColumnsToContents()
        v.addWidget(t, 1)
        self.note = QtWidgets.QLabel(why or ("" if rows else "No bending hinges"))
        self.note.setWordWrap(True)
        self.note.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.note.setMinimumHeight(4 * self.fontMetrics().height())
        self.note.setAlignment(QtCore.Qt.AlignTop | QtCore.Qt.AlignLeft)
        v.addWidget(self.note)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        b = self.export_btn = bb.addButton("Export...", QtWidgets.QDialogButtonBox.ActionRole)
        b.setAutoDefault(False)
        b.setEnabled(bool(rows))
        b.clicked.connect(self.export)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        t.itemSelectionChanged.connect(self._show)
        if rows:
            t.selectRow(0)

    def _cells(self, r) -> list:
        out = [r["name"], r["dof"], {"+-": "both"}.get(r["side"], r["side"]), None if r["P"] is None else r["P"] * self._k]
        for k, _t in self.SETS:
            out += list(r[k]) if r[k] else [None] * 4
        a, b = r["section"], r["table"]
        return out + [a[3] / b[3] if a and b and b[3] > 0 else None]

    def _show(self):
        i = self.table.currentRow()
        if 0 <= i < len(self.rows):
            r = self.rows[i]
            self.note.setText(f"Table: {r['table_why']}\nSection: {r['section_why']}")

    def export_list(self) -> List[dict]:
        heads = [self.table.horizontalHeaderItem(c).text() for c in range(self.table.columnCount())]
        return [dict(zip(heads, ("" if x is None else x for x in self._cells(r))), **{
            "Table from": r["table_why"], "Section from": r["section_why"]}) for r in self.rows]

    def export(self):
        path, _f = QtWidgets.QFileDialog.getSaveFileName(self, "Export comparison", "hinge_rotations.csv",
                                                         "CSV (*.csv);;Excel (*.xlsx)")
        return _export(self, path, self.export_list(), self.windowTitle()) if path else None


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
    AUTO = "Auto (by a standard)..."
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
        self.empty = QtWidgets.QLabel("No properties of your own yet: Auto, or Define...")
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
        self.prop.addItem(self.AUTO, "auto")  # (22 Dec 2026, as ETABS: Auto is one of the properties to add)
        for n in sorted(hp):
            self.prop.addItem(n)
        if cur and self.prop.findText(cur) >= 0:
            self.prop.setCurrentText(cur)
        elif hp:
            self.prop.setCurrentIndex(1)
        self.empty.setVisible(not hp)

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
    def add_auto(self):
        """Auto: Auto Hinges for the frames picked, at the place picked; what it makes is in the model at once."""
        d = AutoHingesDialog(self.doc, self, selected=self.frames, cases=False)
        w = self._where()
        if w in ("i", "j"):
            d.tabs.ends.setCurrentIndex(d.tabs.ends.findData(w.upper()))
        elif w == "at":  # (a place on the clear length: from the nearer face)
            r = self.at.value() if self.loc.currentData() == "relative" else None
            if r is not None:
                d.tabs.ends.setCurrentIndex(d.tabs.ends.findData("I" if r <= 0.5 else "J"))
                d.tabs.offset.setValue(min(r, 1.0 - r))
                d.advanced.setChecked(True)
        d.exec()
        if d.result() == QtWidgets.QDialog.Accepted:
            super().accept()

    def add(self):
        p = self.prop.currentText()
        if not p:
            return
        if self.prop.currentData() == "auto":
            self.add_auto()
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

    def __init__(self, doc, parent=None, selected: Sequence[str] = (), cases: bool = True):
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
        # (22 Dec 2026, owner: a standard for concrete and one for steel; the first of each, picked already, is ready)
        for text, code in (("ASCE 41-17", "ASCE 41-17"), ("DPT 1303-57", HD.SOURCE), ("EN 1998-3", "EN 1998-3"),
                           ("ASCE 41-13", "ASCE 41-13"), ("ASCE 41-06", "ASCE 41-06")):
            self.standard.addItem(text, code)
        self.steel_std = QtWidgets.QComboBox()
        for text, code in (("AISC 342-22", HD.AISC_342), ("ASCE 41-17", "ASCE 41-17"), ("ASCE 41-13", "ASCE 41-13")):
            self.steel_std.addItem(text, code)
        self.steel_std.setToolTip("Beams and columns; braces with AISC 342-22: ASCE 41-17")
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
        # (22 Dec 2026) the rotations: the standard's table, or each member's section held to that table
        self.rot = QtWidgets.QComboBox()
        self.rot.addItem("The standard's table", "table")
        self.rot.addItem("Section analysis, not over the table", "section")
        self.rot.setToolTip("Section analysis: moment - curvature and shear of each member (Priestley et al. 2007)")
        self.rot_lc = QtWidgets.QDoubleSpinBox()
        self.rot_lc.setRange(0.1, 1.0)
        self.rot_lc.setDecimals(2)
        self.rot_lc.setValue(0.5)
        self.rot_lc.setToolTip("LC / L: critical section to the point of contraflexure (0.5 double curvature)")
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
        f1.addRow("Concrete", self.standard)
        f1.addRow("Steel", self.steel_std)
        f1.addRow("Frames", self.which)
        rr = QtWidgets.QHBoxLayout()
        rr.addWidget(self.rot, 1)
        rr.addWidget(QtWidgets.QLabel("LC / L"))
        rr.addWidget(self.rot_lc)
        rot_w = QtWidgets.QWidget()
        rot_w.setLayout(rr)
        rr.setContentsMargins(0, 0, 0, 0)
        self.en_rows = []
        for lab, w in (("NC by", self.en_expr), ("", self.en_detail), ("av (A.10a)", self.en_av),
                       ("Lv / clear length", self.en_lv)):
            self.en_rows.append((lab, w))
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
        fr = QtWidgets.QHBoxLayout()
        fr.addWidget(self.fy_f)
        fr.addWidget(QtWidgets.QLabel("f'c"))
        fr.addWidget(self.fc_f)
        fr.addStretch(1)
        fac_w = QtWidgets.QWidget()
        fac_w.setLayout(fr)
        fr.setContentsMargins(0, 0, 0, 0)
        # (22 Dec 2026) steel braces and BRBs (ASCE 41-13 Table 9-7 / 41-17 Table 9-8): their options apart
        self.brace_opts = {"brace_k": 1.0, "brace_f26": True, "brace_tension_only": False, "brace_ry": 1.0,
                           "brb": False, "brb_beta": 0.0, "brb_omega": 0.0, "brb_tested": False,
                           "brace_stitch_a": 0.0, "brace_connectors": "welded", "brace_stitches_ok": True,
                           "brace_angle_leg": "long"}
        self.brace_btn = QtWidgets.QPushButton("Braces...")
        self.brace_btn.setAutoDefault(False)
        self.brace_btn.setToolTip("Steel braces and BRBs (ASCE 41-13 / 41-17): KL, connections, BRB beta and omega")
        self.brace_btn.clicked.connect(self.edit_braces)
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
        tr.addStretch(1)
        to_w = QtWidgets.QWidget()
        to_w.setLayout(tr)
        tr.setContentsMargins(0, 0, 0, 0)
        hr = QtWidgets.QHBoxLayout()
        hr.addWidget(self.fn, 1)
        hr.addWidget(QtWidgets.QLabel("x"))
        hr.addWidget(self.th_scale)
        hr.addWidget(QtWidgets.QLabel("g"))
        th_w = QtWidgets.QWidget()
        th_w.setLayout(hr)
        hr.setContentsMargins(0, 0, 0, 0)
        cols.addWidget(self.g2, 1)
        self.info = _OneLineLabel("")
        v.addWidget(self.info)
        # (22 Dec 2026, owner: few choices, safe as it opens) the rest under Advanced
        from .auto_hinge_options import AdvancedTabs, shared_options
        self.advanced = QtWidgets.QCheckBox("Advanced")
        self.advanced.toggled.connect(self._standard_changed)
        ar = QtWidgets.QHBoxLayout()
        ar.addWidget(self.advanced)
        ar.addStretch(1)
        v.addLayout(ar)
        res = getattr(doc, "results", None)
        run = [n for n in getattr(res, "cases", {}) or {} if n in m.load_cases] + (
            list(m.load_combinations) if res is not None else [])
        du = _du()
        self.tabs = AdvancedTabs(
            {"replace": self.replace, "member": self.member, "rotations": rot_w, "pm": self.pm_cols,
             "hoops": self.asce_detail, "factors": fac_w, "steel": self.st_box, "braces": self.brace_btn,
             "en": self.en_rows, "cases": (("To", to_w), ("Time history", th_w))}, run,
            (du.factor("force"), du.label("force")) if du else (1.0, m.units.force))
        self.tabs.dofs.currentIndexChanged.connect(self._dofs_changed)
        v.addWidget(self.tabs)
        self.standard.currentIndexChanged.connect(self._standard_changed)
        self.steel_std.currentIndexChanged.connect(self._standard_changed)
        if not cases:  # (from Assign > Frame > Hinges: the hinges only)
            self.g2.setChecked(False)
            self.g2.hide()
        had = shared_options(m, self.selected or [n for n, x in m.frames.items() if x.hinges])
        if had:
            self._load(had)
        self._standard_changed()
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Cancel)
        self.go = bb.addButton("Create", QtWidgets.QDialogButtonBox.AcceptRole)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

    def _load(self, had: dict):
        """Open on the options the hinges there were made with."""
        o = self.HD.AutoOptions(**{k: x for k, x in had.items() if k in self.HD.AutoOptions.__dataclass_fields__})
        for c, x in ((self.standard, o.standard), (self.steel_std, o.steel_standard or o.standard)):
            if c.findData(x) >= 0:
                c.setCurrentIndex(c.findData(x))
        self._standard_changed()
        for c, x in ((self.member, o.primary), (self.en_expr, o.en_expression), (self.asce_detail, o.asce_detail),
                     (self.rot, o.rotations)):
            if c.findData(x) >= 0:
                c.setCurrentIndex(c.findData(x))
        for w, x in ((self.fy_f, o.fy_factor), (self.fc_f, o.fc_factor), (self.st_f, o.steel_factor), (self.st_k, o.steel_k),
                     (self.st_stiff, o.steel_link_stiffeners), (self.rot_lc, o.lc_ratio), (self.en_av, o.en_av),
                     (self.en_lv, o.en_lv_ratio)):
            w.setValue(x)
        self.pm_cols.setChecked(o.pm_columns)
        if "en_detailing" in had:
            self.en_detail.setChecked(o.en_detailing)
        self.brace_opts.update({k: x for k, x in had.items() if k in self.brace_opts})
        self.tabs.load(o)
        self.advanced.setChecked(bool({k for k in had if not k.startswith("en_")} - {"standard", "steel_standard",
                                                                                    "replace"}))

    def _fit(self):
        lay = self.layout()
        lay.activate()
        w = max(self.minimumSizeHint().width(), 620)
        self.control_info.setMinimumHeight(self.control_info.heightForWidth(240))
        self.resize(w, max(lay.heightForWidth(w), lay.minimumSize().height()) + 4)

    def _dofs_changed(self, *_):
        self.pm_cols.setEnabled(self.tabs.dofs.currentData() == "M2+M3")

    def _standard_changed(self, *_):
        std, steel = str(self.standard.currentData()), str(self.steel_std.currentData())
        en = std.startswith("EN")
        self.rot.setEnabled(not en)
        self.rot_lc.setEnabled(not en)
        if hasattr(self, "tabs"):
            self.tabs.show_for(std, steel)
            self.tabs.setVisible(self.advanced.isChecked())
            self.tabs.setTabVisible(self.tabs._tab(self.tabs.f_cases), not self.g2.isHidden())
            self.st_k.setVisible(steel == "ASCE 41-13")
            self.st_k_lab.setVisible(steel == "ASCE 41-13")
            self.st_stiff.setVisible(steel == "ASCE 41-17")
            self.st_stiff_lab.setVisible(steel == "ASCE 41-17")
            self._dofs_changed()
            QtCore.QTimer.singleShot(0, self._fit) if self.isVisible() else self._fit()
        self._info_text(std, en)

    def _info_text(self, std, en):
        """One line: what the standards picked use (the tables by name in the tip)."""
        conc = {"ASCE 41-17": "Tables 10-7, 10-8, 10-9", "ASCE 41-13": "Tables 10-7, 10-8, 10-11", "ASCE 41-06":
                "Tables 6-7, 6-8", "EN 1998-3": "EN 1998-3 Annex A: DL, SD, NC shown as IO, LS, CP"}.get(
                    std, "Tables 7.3-1, 7.3-2")
        steel = {"ASCE 41-17": "Table 9-7.1 (Errata 1), braces 9-8", "ASCE 41-13": "Table 9-6, braces 9-7"}.get(
            str(self.steel_std.currentData()), "Tables C2.2, C3.6; braces ASCE 41-17 Table 9-8")
        self.info.setText(f"Each member's own values, from its section, bars and gravity force. Concrete: {conc}. Steel: "
                          f"{steel}.")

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
            where = (f"Suggested {sugg} ({info['x']:.4g}, {info['y']:.4g}, {info['z']:.4g} {lu}); the "
                     f"{info['how']} at ({info['cx']:.4g}, {info['cy']:.4g}) (DPT 1303-57 5.3.3.2.3)")
            txt = f"{sugg}: nearest the {info['how'].split(' (')[0]}."
            if info["tied"]:
                txt += " As near: " + ", ".join(info["tied"][:3]) + (" ..." if len(info["tied"]) > 3 else "") + "."
                where += "; of joints as near, the smallest x, then y"
            if cur and cur != sugg:
                txt += f" The existing pushes use {cur}: kept."
            self.control_info.setToolTip(where + ". With a penthouse, choose a joint of the main roof.")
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
                             rotations=self.rot.currentData() if self.rot.isEnabled() else "table",
                             lc_ratio=self.rot_lc.value(), results=getattr(self.doc, "results", None),
                             steel_standard=self.steel_std.currentData(),
                             **self.brace_opts, **self.tabs.used())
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
        if rep.hinges or rep.given:
            self.doc.edit(change)
        self.report = rep
        self._last_opt = opt
        rd = AutoReportDialog(rep, made, self)
        rd.exec()
        if rep.hinges or rep.given or rd.user_made:
            super().accept()


class AutoReportDialog(QtWidgets.QDialog):
    """What Auto made: each hinge with its values, and the frames left out and why."""

    def __init__(self, rep, made: Sequence[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Auto Hinges - made")
        self.resize(1000, 520)
        v = QtWidgets.QVBoxLayout(self)
        shown = rep.shown + rep.hinges
        head = f"{len(shown)} hinge(s)"
        if made:
            head += "; cases: " + ", ".join(made)
        if rep.skipped:
            head += f"; {len(rep.skipped)} frame(s) left out"
        if made:
            head += ".  Next: Run, then Display > Static Pushover Curve"
        v.addWidget(QtWidgets.QLabel(head))
        cols = ["Hinge", "My+ (kN m)", "My- (kN m)", "a", "b", "c", "IO", "LS", "CP", "Row", "Notes"]
        t = QtWidgets.QTableWidget(len(shown), len(cols))
        t.setHorizontalHeaderLabels(cols)
        for i, h in enumerate(shown):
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
_DOF_WORDS.update({d: ("Moment (projected)", "Rotation (projected)") for d in INTERACTING_DOFS})
_DOF_WORDS["FPM3"] = ("Moment (resultant)", "Rotation")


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
        # (22 Dec 2026, Codex P1-5) what the picked hinge has at the step shown: its forces, the limits used
        self.detail = QtWidgets.QTableWidget(0, 2)
        self.detail.horizontalHeader().setVisible(False)
        self.detail.horizontalHeader().setStretchLastSection(True)
        self.detail.verticalHeader().setVisible(False)
        self.detail.verticalHeader().setDefaultSectionSize(20)
        self.detail.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        low = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        low.addWidget(self.plot)
        low.addWidget(self.detail)
        low.setSizes([660, 300])
        split.addWidget(low)
        split.setCollapsible(2, False)
        split.setSizes([300, 0, 260])  # (the walls between: hidden)
        v.addWidget(split, 1)
        self.rows: List[dict] = []
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        self.check_btn = bb.addButton("Performance Check...", QtWidgets.QDialogButtonBox.ActionRole)
        self.check_btn.setAutoDefault(False)
        self.check_btn.clicked.connect(self.performance_check)
        self.export_btn = bb.addButton("Export...", QtWidgets.QDialogButtonBox.ActionRole)
        self.export_btn.setAutoDefault(False)
        self.export_btn.setToolTip("The rows listed, with the forces and limits of each step")
        self.export_btn.clicked.connect(self.export)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        self.cur = None  # the hinge followed: (element, property, DOF, end)
        self._hist: Dict[tuple, list] = {}
        self._hist_of = None
        chain = [self.case, self.step, self.scope, self.frame_f, self.hinge_f, self.only, self.colours, self.same,
                 self.table, self.detail, self.check_btn, self.export_btn, bb.button(QtWidgets.QDialogButtonBox.Close)]
        for a, b in zip(chain, chain[1:]):
            QtWidgets.QWidget.setTabOrder(a, b)
        self.table.itemSelectionChanged.connect(self._picked)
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
        if self.scope.currentData() == "all" and self.rows:
            # (all steps listed: the rows stay; the counts, the row, the graph and the walls go to the step.
            # 22 Dec 2026, Codex P1-4: the counts stayed at the step the list was made at)
            self._show_walls(self.case.currentText())
            self._head()
            self._select()
            self._plot()
        else:
            self._show()
        self._to_view()

    def _head(self, here=None):
        """The counts of the hinges filtered, at the step shown."""
        if here is None:
            here = self._filtered(self.doc.results.hinge_results(self.case.currentText(), self.step_index()))
        self.summary.setText(self._summary(here) + self._where_text())

    def _row_of(self, key, step=None) -> int:
        """The row of a hinge (at ``step`` in a list of all steps); -1 not listed."""
        if key is None:
            return -1
        return next((i for i, r in enumerate(self.rows)
                     if (r["Element"], r["Hinge"], r["DOF"], r["End"]) == key and r.get("Step", step) == step), -1)

    def _select(self):
        """The row of the hinge followed at the step shown (none when it is filtered out there)."""
        i = self._row_of(self.cur, self.step.value())
        t = self.table
        was = t.blockSignals(True)
        if i >= 0:
            t.selectRow(i)
            t.scrollToItem(t.item(i, 0))
        else:
            t.clearSelection()
            t.setCurrentCell(-1, -1)
        t.blockSignals(was)

    def _picked(self):
        """A row picked: its hinge followed and, in a list of all steps, its step shown everywhere."""
        i = self.table.currentRow()
        key = self._key(i)
        if key is None:
            return
        self.cur = key[:4]
        st = self.rows[i].get("Step")
        if st is not None and st != self.step.value():
            self.step.blockSignals(True)
            self.step.setValue(st)
            self.step.blockSignals(False)
            self._show_walls(self.case.currentText())
            self._head()
            self._to_view()
        self._plot()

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
        du_ = "rad" if dof in ("M2", "M3", "T", "PMM", "FPM3") + INTERACTING_DOFS else self.doc.model.units.length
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
        rotl = ("M2", "M3", "T", "PMM", "FPM3") + INTERACTING_DOFS
        kinds = {("rot" if r["DOF"] in rotl else "len") for r in rows}
        moments = {("m" if r["DOF"] in rotl else "f") for r in rows}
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
        pclcols = any("P/PCL" in r for r in rows)
        if pclcols:  # (22 Dec 2026) steel columns: P/PCL, force controlled at 0.5 or more (ASCE 41-13 9.4.2.4.3)
            cols += ["P/PCL", "ASCE 41"]
        t = self.table
        was = t.blockSignals(True)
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
            ifc = -1
            if pclcols:
                if "P/PCL" in r:
                    ifc = len(vals) + 1
                    vals += [_num(r["P/PCL"]), "Force-controlled" if r["ForceControlled"] else ""]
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
                elif k == ifc and x:
                    it.setForeground(QtGui.QColor(200, 0, 0))
                    it.setToolTip("P >= 0.5 PCL: force controlled, ASCE 41-13 9.4.2.4.3 item 2 (Table 9-6 note b) - "
                                  "the plastic rotation limits do not apply; check by Eq. 9-12")
                t.setItem(i, k, it)
        t.resizeColumnsToContents()
        t.blockSignals(was)
        self._head(here)
        if rows and self._row_of(self.cur, self.step.value()) < 0 and \
                self.cur not in {(r["Element"], r["Hinge"], r["DOF"], r["End"]) for r in rows}:
            # (nothing followed yet, or filtered out: the first hinge listed - at the step shown if it is there)
            r = next((r for r in rows if r.get("Step", self.step.value()) == self.step.value()), rows[0])
            self.cur = (r["Element"], r["Hinge"], r["DOF"], r["End"])
        elif not rows:
            self.cur = None
        self._select()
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
        parts = [f"{len(rows)} hinge" + ("s" if len(rows) != 1 else "") + (f" at {places} places" if places != len(rows) else ""),
                 f"elastic (A to B) {n_el}"]
        ys = ", ".join(f"{k} {st[k]}" for k in HC.order("state") if st.get(k))
        yp = ", ".join(f"{k} {pf[k]}" for k in HC.order("performance") if pf.get(k))
        if ys:
            parts.append(f"yielded by state: {ys}")
        if yp:
            parts.append(f"yielded by status: {yp}")
        fc = [r.get("Name") or r["Frame"] for r in rows if r.get("ForceControlled")]
        if fc:  # (22 Dec 2026) ASCE 41-13 9.4.2.4.3 item 2
            parts.append(f"force-controlled (P >= 0.5 PCL) {len(fc)}: {', '.join(fc[:4])}" + (" ..." if len(fc) > 4 else ""))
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
        if self._hist_of is not res:
            self._hist, self._hist_of = {}, res
        if (name, key) in self._hist:  # (read once: the graph is drawn again at every step moved)
            return self._hist[(name, key)]
        n = self.n_steps()
        out = [(0.0, 0.0)]
        for s in range(n):
            for r in res.hinge_results(name, s if n > 1 else -1):
                if (r["Element"], r["Hinge"], r["DOF"], r["End"]) == key:
                    out.append((r["Deformation"], r["Force"]))
                    break
        self._hist[(name, key)] = out
        return out

    def _plot(self):
        key = self.cur
        if key is None:
            self.detail.setRowCount(0)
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
                   if (x["Element"], x["Hinge"], x["DOF"], x["End"]) == key), None)
        if at is None:
            self.detail.setRowCount(0)
            self.plot.set_data([], message="No results of this hinge at the step")
            return
        self._details(at)
        scheme = self.colours.currentData()
        if HC.elastic(at["State"]):
            col = ELASTIC_COLOUR
        elif scheme == "state":
            col = STATE_COLOURS.get(at["State"] or "", ELASTIC_COLOUR)
        else:
            col = PERF_COLOURS.get(at["Performance"] or "", ELASTIC_COLOUR)
        marks = [(xs[k], ys[k], f"step {k}", col)]
        r = at
        status = range_label(self.doc.model, at["Hinge"], at["Performance"] or "") or "-"
        title = (f"{r['Frame']} / {key[1]} / {dof} / {key[3]} \u00b7 {r.get('Name', '')} \u00b7 {name} step {k}: "
                 f"State {at['State'] or 'A to B'}, Status {status}")
        self.plot.set_data([(xs, ys, QtGui.QColor(30, 90, 200), "")], f"{dw} ({d_u})", f"{fw} ({f_u})", marks,
                           title=title)


    # ---- the step's values
    @staticmethod
    def _place(share, zone, a: str) -> str:
        """Where P (or V) is in the table of dependent capacities, in words."""
        hi, lo = a + "U", a + "L"
        if zone == "above":
            return f"{hi} column (at {hi} or beyond: held)"
        if zone == "below":
            return f"{lo} column (at {lo} or beyond: held)"
        if share in (0.0, 1.0):
            return f"at {hi if share else lo}: {hi if share else lo} column"
        return f"between {lo} and {hi}: {100 * share:.1f} % {hi}" if zone else ""

    def _values(self, r) -> List[tuple]:
        """[(name, unit, value)] of a hinge's row in the display units: the forces, the deformations, the limits
        used and where they come from."""
        du = _du()
        U = self.doc.model.units
        fu, mu = (du.label(q) if du else U.label(q) for q in ("force", "moment"))
        ff, mf = (du.factor(q) if du else 1.0 for q in ("force", "moment"))
        d_u, f_u, fk = self._units(r["DOF"])
        L, lk = (du.label("length"), du.factor("length")) if du else (U.length, 1.0)
        out = []
        if "M2" in r:
            out += [("P (tension +)", fu, r["P"] * ff)]
            if "V2" in r:
                out += [("V2", fu, r["V2"] * ff), ("V3", fu, r["V3"] * ff), ("|V|", fu, r["V"] * ff)]
            out += [("M2", mu, r["M2"] * mf), ("M3", mu, r["M3"] * mf)]
            if "U1Plastic" in r:
                out += [("U1 plastic", L, r["U1Plastic"] * lk)]
            out += [("R2", "rad", r["R2"]), ("R3", "rad", r["R3"])]
        else:
            fw, dw = _DOF_WORDS.get(r["DOF"], ("Force", "Deformation"))
            out += [(fw, f_u, r["Force"] * fk), (dw, d_u, r["Deformation"])]
            if "P" in r:
                out += [("P (tension +)", fu, r["P"] * ff)]
        out += [("Plastic", d_u, r["PlasticDeformation"])]
        if "PlasticNorm" in r:
            out += [("Plastic / SF", "", r["PlasticNorm"])] + [(f"{k} used / SF", "", r[k]) for k in ("IO", "LS", "CP")]
            if r.get("ZoneP"):
                out += [("Limits by P", "", self._place(r["ShareP"], r["ZoneP"], "P"))]
            if r.get("ZoneV"):
                out += [("Limits by |V|", "", self._place(r["ShareV"], r["ZoneV"], "V"))]
        if "P/PCL" in r:
            out += [("PCL", fu, r["PCL"] * ff), ("P/PCL", "", r["P/PCL"])]
            if r["ForceControlled"]:
                out += [("Force-controlled by", "", "ASCE 41-13 9.4.2.4.3 (2), Table 9-6 note b")]
        return out

    def _details(self, r):
        rows = [(f"{n} ({u})" if u else n, x) for n, u, x in self._values(r)]
        rows += [("State", r["State"] or "A to B"),
                 ("Status", range_label(self.doc.model, r["Hinge"], r["Performance"] or "") or "-")]
        t = self.detail
        t.setRowCount(len(rows))
        for i, (n, x) in enumerate(rows):
            for k, txt in enumerate((n, x if isinstance(x, str) else _num(x, ".7g"))):
                it = QtWidgets.QTableWidgetItem(txt)
                it.setToolTip(txt)
                t.setItem(i, k, it)
        t.resizeColumnToContents(0)

    def export_list(self) -> List[dict]:
        """The rows listed, each with all its values (display units in the names; numbers in full)."""
        out, names = [], []
        for r in self.rows:
            d = {"Case": self.case.currentText(), "Step": r.get("Step", self.step.value() if self.step.isEnabled()
                                                                else "end"),
                 "Frame": r["Frame"], "Name": r.get("Name", ""), "Property": r["Hinge"], "DOF": r["DOF"],
                 "End": r["End"]}
            for n, u, x in self._values(r):
                d[f"{n} ({u})" if u else n] = x
            d["State"] = r["State"] or "A to B"
            d["Status"] = range_label(self.doc.model, r["Hinge"], r["Performance"] or "") or "-"
            if "ForceControlled" in r:
                d["ASCE 41"] = "Force-controlled" if r["ForceControlled"] else ""
            names += [k for k in d if k not in names]
            out.append(d)
        return [{k: d.get(k, "") for k in names} for d in out]

    def export(self):
        if not self.rows:
            return None
        path, _f = QtWidgets.QFileDialog.getSaveFileName(self, "Export hinge results", "hinge_results.csv",
                                                         "CSV (*.csv);;Excel (*.xlsx)")
        if not path:
            return None
        return _export(self, path, self.export_list(), "Hinge Results")


def _export(parent, path: str, rows: List[dict], title: str):
    from . import file_guard
    from .panels import export_rows
    if file_guard.refuse(parent, path, title):  # (never over the open project)
        return None
    try:
        export_rows(rows, path)
    except OSError as exc:
        QtWidgets.QMessageBox.warning(parent, title, str(exc))
        return None
    return path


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
                "Member", "Result", "Notes"]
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
                    _num(r.strength.worst, ".3g") if r.strength is not None else "-", "OK" if r.ok else "Not OK", "; ".join(r.notes + (worst[1].notes if worst else [])
                                                               + ([r.strength.text] if r.strength is not None else []))]
            n_bad += 0 if r.ok else 1
            for k, sv in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(str(sv))
                it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
                if k == 9:
                    it.setToolTip("AISC 342-22 C3-9, C3-10, C3-11 of a steel column or brace, m = 1: the largest")
                if k == 10:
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
