"""Design > Concrete Frame Design: the beam and column reinforcement schedules (the marks
B1, B2 ... / C1, C2 ... with their bars, as in the schedules of the drawings) and the
assignment of a mark to beam lines / columns.  A frame with a mark is checked with its bars;
a frame without one is designed.  See :mod:`structstudio.model.reinforcement`.

Every value is chosen, never typed as free text: a number of bars and a bar size from the
project's sizes, spacings and covers in boxes with their unit and a sensible range.  The
schedule shows what it means: the cross-section at each position (bars, stirrup, cover,
whether the bars fit) and the elevation of a beam line with the length each position's bars
cover."""
from __future__ import annotations

import copy
import re
from typing import Dict, List, Optional

from PySide6 import QtCore, QtGui, QtWidgets

from ..display_units import DisplayUnits
from ..model.beam_lines import beam_lines
from ..model.reinforcement import is_round  # (2026-12-16)
from ..model.reinforcement import (BEAM_POSITIONS, BEAM_SET_PREFIX, COLUMN_SET_PREFIX, POSITION_TITLES,
                                   SPAN_RATIO_NOTE, BarLayer, BeamReinforcement, BeamZone, ColumnReinforcement,
                                   column_stacks, fit_problems, free_mark, mark_users, section_at,
                                   apply_corners, max_layers, segment_tags, set_places, set_zone_keys,
                                   split_key, split_shared_sets, zone_for, zone_key)
from .forms import spin_text
from .reinforcement_views import (POSITION_COLORS, POSITION_NUMBER, STACK_COLORS, BeamElevationView,
                                  BeamSectionView, ColumnSectionView, ColumnStackView, typical_line)

NONE_MARK = "(none - to be designed)"
# (said wherever a set's state is shown: a set given is not a member checked)
NO_CHECK = "no strength check has been run (concrete frame design is not available yet)"
# the reach of the support bars, as on the drawings (fraction of the span)
END_REACH = [(0.2, "L/5"), (0.25, "L/4"), (0.3, "0.3 L"), (1.0 / 3.0, "L/3")]
SUPPORT_REACH = [(0.25, "L/4"), (0.3, "0.3 L"), (1.0 / 3.0, "L/3")]


def _num(v: float) -> str:
    v = float(f"{v:.6g}")
    return f"{v:g}"


def rebar_materials(model) -> List[str]:
    return [n for n, m in model.materials.items() if m.type == "Rebar"]


def sizes_by_diameter(model) -> List[str]:
    return sorted(model.rebar_sizes, key=lambda n: (model.rebar_sizes[n].diameter, n))


def _first(model, *names) -> str:
    sizes = model.rebar_sizes
    return next((n for n in names if n in sizes), next(iter(sizes_by_diameter(model)), ""))


def _natural(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def cover_warning(r, project: float, factor: float, unit: str) -> str:
    """Explain how to reconcile a mismatching stored length without changing it on OK."""
    from ..model.rebar_defaults import cover_conflict
    if not cover_conflict(r, project):
        return ""
    return (f"Stored cover {_num(r.cover * factor)} {unit} differs from project {_num(project * factor)} {unit}. "
            "Stored value kept. Select this member and enable Override to keep it, "
            "or enable then disable Override to use the project value.")


class CountBox(QtWidgets.QSpinBox):
    """Keep the input locale, but use the same digits as drawings and lengths."""

    def textFromValue(self, value):
        return str(value)


class LengthBox(QtWidgets.QDoubleSpinBox):
    """A length in the display unit, within ``lo_m`` .. ``hi_m`` metres, stepping by
    ``step_m`` (value() / setValue() in model units).  A value given (from the model) is
    kept exactly while the box is not changed - no rounding to the decimals shown, no
    clamping: a value outside the usual range widens the range (and says so) rather than
    being cut."""

    def __init__(self, model, k: float, unit: str, lo_m: float, hi_m: float, step_m: float, parent=None):
        super().__init__(parent)
        self._L = model.units.factor("length")  # model -> m
        self._k = k  # model -> shown
        f = k / self._L  # m -> shown
        # (2026-12-11) the decimals of the unit (Options > Display Units: m 2, cm 1, mm 0 unless
        # given) - a value that needs more is shown with them (set_model_value)
        from ..display_units import DisplayUnits
        du = DisplayUnits.of(model)
        self._dec = du.decimals("section_dim") if du.label("section_dim") == unit else \
            du.decimals("coordinates") if du.label("coordinates") == unit else (0 if f >= 1000 else 1 if f >= 100 else 2)
        self._lo, self._hi = lo_m * f, hi_m * f
        self.setDecimals(max(6, self._dec))  # (what can be typed; shown: _dec, more when needed)
        self.setRange(self._lo, self._hi)
        self.setSingleStep(step_m * f)
        self.setSuffix(f" {unit}")
        self.setKeyboardTracking(False)
        self.setAccelerated(True)
        self._exact = None  # (the model value given, while the box shows it unchanged)
        self._shown = None

    def textFromValue(self, v: float) -> str:
        """The unit's decimals, more when the value needs them (0.075 m): never rounded."""
        n = self._dec
        while n < self.decimals() and abs(round(v, n) - v) > 1e-9 * max(1.0, abs(v)):
            n += 1
        return spin_text(self.locale(), v, n)

    def model_value(self) -> float:
        if self._exact is not None and self._shown is not None and abs(self.value() - self._shown) < 1e-12:
            return self._exact  # (not changed: the value as it was, to the last digit)
        return self.value() / self._k

    def set_model_value(self, v: float):
        import math
        shown = v * self._k  # (shown with the decimals it needs: 152.4, 41.275 - textFromValue)
        lo, hi = min(self._lo, shown), max(self._hi, shown)
        self.setRange(lo, hi)
        out = math.isfinite(shown) and (shown < self._lo - 1e-9 or shown > self._hi + 1e-9)
        self.setToolTip(f"{_num(shown)} is outside the usual {_num(self._lo)} .. {_num(self._hi)}: kept as it is"
                        if out else "")
        self.setStyleSheet("QDoubleSpinBox { color: #b9770e; }" if out else "")
        self.setValue(shown)
        self._exact, self._shown = v, self.value()


class SizeBox(QtWidgets.QComboBox):
    """A bar size of the project (Define > Reinforcing Bar Sizes), smallest first, with its
    diameter."""

    def __init__(self, model, k: float, unit: str, parent=None):
        super().__init__(parent)
        for n in sizes_by_diameter(model):
            self.addItem(f"{n}  (Ø {_num(model.rebar_sizes[n].diameter * k)} {unit})", n)
        if not self.count():
            self.addItem("(no bar sizes - Define > Reinforcing Bar Sizes)", "")
        # (2026-12-09: in a narrow box the name alone - DB16 - the list keeps the diameters)
        self.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(5)

    def paintEvent(self, _):
        p = QtWidgets.QStylePainter(self)
        opt = QtWidgets.QStyleOptionComboBox()
        self.initStyleOption(opt)
        field = self.style().subControlRect(QtWidgets.QStyle.CC_ComboBox, opt,
                                            QtWidgets.QStyle.SC_ComboBoxEditField, self)
        short, w = False, self.parentWidget()
        while w is not None and not short:  # (a compact card: every size by its name alike)
            short, w = bool(w.property("short_sizes")), w.parentWidget()
        if self.currentData() and (short or self.fontMetrics().horizontalAdvance(opt.currentText) + 4 > field.width()):
            opt.currentText = self.currentData()
        p.drawComplexControl(QtWidgets.QStyle.CC_ComboBox, opt)
        p.drawControl(QtWidgets.QStyle.CE_ComboBoxLabel, opt)

    def size(self) -> str:
        return self.currentData() or ""

    def set_size(self, name: str):
        i = self.findData(name)
        if i < 0 and name:  # (a size not in the project: kept as it is, marked - never another size)
            self.addItem(f"{name}  (not in Define > Reinforcing Bar Sizes)", name)
            i = self.count() - 1
            self.setItemData(i, QtGui.QBrush(QtGui.QColor("#c0392b")), QtCore.Qt.ForegroundRole)
            self.setToolTip(f"{name} is not a bar size of the project: kept; give it in Define > Reinforcing "
                            "Bar Sizes or pick another size")
        if i >= 0:
            self.setCurrentIndex(i)


class BarRow(QtWidgets.QWidget):
    """A layer of bars in groups, each a count (none ... 20) of one size - any mix, as 4-DB20 +
    1-DB16.  The first group: in the 1st layer of a beam the set's 2 corner bars (fixed here:
    ``lock_main``); "+" adds a group (up to 4), "x" takes one away."""

    changed = QtCore.Signal()
    MAX_GROUPS = 4

    def __init__(self, model, k, unit, parent=None):
        super().__init__(parent)
        self._model, self._k, self._unit = model, k, unit
        self._v = QtWidgets.QVBoxLayout(self)
        self._v.setContentsMargins(0, 0, 0, 0)
        self._v.setSpacing(2)
        self._spins: List[QtWidgets.QSpinBox] = []
        self._sizes: List[SizeBox] = []
        self._lines: List[QtWidgets.QWidget] = []
        self._main_locked = False
        self._count_locked = False
        self._shown = 1
        self._ensure(2)  # (the groups after these made when wanted: a window with many opens quickly)
        # (the first two groups by name: count / size, extra / extra_size)
        self.count, self.size = self._spins[0], self._sizes[0]
        self.extra, self.extra_size = self._spins[1], self._sizes[1]
        self._sync()

    def _ensure(self, n: int):
        """Groups 0 .. n-1 made."""
        model, k, unit = self._model, self._k, self._unit
        for i in range(len(self._spins), min(n, self.MAX_GROUPS)):
            line = QtWidgets.QWidget(self)  # (in its window before it is shown)
            h = QtWidgets.QHBoxLayout(line)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(3)
            sp = CountBox()
            sp.setRange(0, 20)
            sp.setSuffix(" ×")
            sp.setSpecialValueText("none" if i == 0 else "0 ×")
            if i:
                sp.setPrefix("+ ")
                sp.setSpecialValueText("+ 0 ×")
            sz = SizeBox(model, k, unit)
            sz.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            sz.setMinimumContentsLength(6)
            h.addWidget(sp)
            h.addWidget(sz, 1)
            if i == 0:
                self.add_btn = QtWidgets.QToolButton()
                self.add_btn.setText("+")
                self.add_btn.setToolTip("Add another bar size (4-DB20 + 1-DB16)")
                self.add_btn.clicked.connect(self.add_group)
                h.addWidget(self.add_btn)
            else:
                rm = QtWidgets.QToolButton()
                rm.setText("×")
                rm.setToolTip("Remove")
                rm.clicked.connect(lambda _=False, j=i: self.remove_group(j))
                h.addWidget(rm)
            line.setVisible(i < self._shown)
            self._v.addWidget(line)
            sp.valueChanged.connect(lambda val, j=i: self._count_changed(j, val))
            sz.currentIndexChanged.connect(lambda *_: self.changed.emit())
            self._spins.append(sp)
            self._sizes.append(sz)
            self._lines.append(line)

    def _count_changed(self, j, val):
        if j and val and j >= self._shown:
            self._shown = j + 1  # (a count given: its group shows)
        if j and val and not self._sizes[j].isEnabled():  # (from none: the size before it, not the smallest)
            self._sizes[j].blockSignals(True)
            self._sizes[j].set_size(self._sizes[j - 1].size())
            self._sizes[j].blockSignals(False)
        self._sync()

    def _sync(self, *_):
        self._ensure(max(2, self._shown))
        for i, (line, sp, sz) in enumerate(zip(self._lines, self._spins, self._sizes)):
            line.setVisible(i < self._shown)
            sz.setEnabled(sp.value() > 0 and not (i == 0 and self._main_locked))
        if hasattr(self, "count"):
            self.count.setEnabled(not (self._main_locked or self._count_locked))
        self.add_btn.setEnabled(self._shown < self.MAX_GROUPS)
        self.changed.emit()

    def lock_count(self, on: bool = True):
        """The first group fixed at 2 bars (the corner bars, there always) - of any size."""
        self._count_locked = on
        if on:
            self.count.blockSignals(True)
            self.count.setValue(2)
            self.count.blockSignals(False)
            self.count.setToolTip("2 corner bars (size free)")
        else:
            self.count.setToolTip("")
        self._sync()

    def add_group(self):
        if self._shown < self.MAX_GROUPS:
            j = self._shown
            self._ensure(j + 1)
            self._shown += 1
            self._spins[j].blockSignals(True)
            self._spins[j].setValue(1)
            self._spins[j].blockSignals(False)
            self._sizes[j].set_size(self._sizes[j - 1].size())  # (the size before it, to change - not the smallest)
            self._sync()

    def remove_group(self, j: int):
        """Group ``j`` taken away: the ones after it move up."""
        vals = [(sp.value(), sz.size()) for sp, sz in zip(self._spins, self._sizes)][:self._shown]
        del vals[j]
        self._fill(vals)

    def _fill(self, vals):
        self._shown = max(1, len(vals))
        self._ensure(self._shown)
        for i, (sp, sz) in enumerate(zip(self._spins, self._sizes)):
            n, size = vals[i] if i < len(vals) else (0, "")
            sp.blockSignals(True)
            sp.setValue(n)
            sp.blockSignals(False)
            if size:
                sz.set_size(size)
        self._sync()

    def lock_main(self, size: Optional[str]):
        """The first group fixed as the 2 corner bars of ``size`` (None: free again)."""
        self._main_locked = size is not None
        if size is not None:
            self.count.blockSignals(True)
            self.count.setValue(2)
            self.count.blockSignals(False)
            self.size.set_size(size)
            self.count.setToolTip("The 2 corner bars of the set (Corner bars above)")
        self._sync()

    def value(self) -> BarLayer:
        groups = [(sp.value(), sz.size()) for sp, sz in list(zip(self._spins, self._sizes))[:self._shown]
                  if sp.value() and sz.size()]
        if self._count_locked and groups and self._spins[0].value() and groups[0][0] != 2:
            groups[0] = (2, groups[0][1])
        return BarLayer.of(*groups)

    def set_value(self, b: BarLayer, default_size: str):
        gs = [(b.count, b.size or default_size)] + [g for g in b.groups()[1 if b.count and b.size else 0:]]
        if not (b.count and b.size):
            gs = [(0, default_size)] + b.groups()
        if getattr(self, "_count_locked", False) and gs[0][0] > 2:  # (corners locked: 2 + the rest, none lost)
            gs = [(2, gs[0][1]), (gs[0][0] - 2, gs[0][1])] + gs[1:]
        self._fill(gs[:self.MAX_GROUPS])


class LayerStack(QtWidgets.QWidget):
    """The layers of bars of one side (top or bottom): how many layers (1 ... the most that
    fit the depth), each a count and a size; the 1st at the face."""

    changed = QtCore.Signal()
    MAX_ROWS = 8

    def __init__(self, model, k, unit, side: str, parent=None):
        super().__init__(parent)
        self.side = side
        lay = QtWidgets.QFormLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        self.n = CountBox()
        self.n.setRange(1, self.MAX_ROWS)
        self.n.setSuffix(" layer(s)")
        self.limit_note = QtWidgets.QLabel("")
        head = QtWidgets.QHBoxLayout()
        head.addWidget(self.n)
        head.addWidget(self.limit_note, 1)
        lay.addRow(side.title(), head)
        self._form, self._args = lay, (model, k, unit)
        self.rows: List[BarRow] = []
        self.labels: List[QtWidgets.QLabel] = []
        self._ensure(2)  # (the layers after these made when wanted)
        self.n.valueChanged.connect(self._shown)
        self._shown()

    def _ensure(self, n: int):
        for i in range(len(self.rows), min(n, self.MAX_ROWS)):
            row = BarRow(*self._args)
            lab = QtWidgets.QLabel("  1st" if i == 0 else f"  {_ordinal(i + 1)}")
            self._form.addRow(lab, row)
            if self.rows:  # (a layer made now: the size of the one before it, not the smallest)
                row.size.blockSignals(True)
                row.size.set_size(self.rows[-1].size.size())
                row.size.blockSignals(False)
            row.changed.connect(self.changed.emit)
            self.rows.append(row)
            self.labels.append(lab)

    def lock_corner_count(self, on: bool = True):
        """The 1st layer's first group: 2 corner bars, always there, of any size."""
        self.rows[0].lock_count(on)

    def _shown(self, *_):
        self._ensure(self.n.value())
        for i, (row, lab) in enumerate(zip(self.rows, self.labels)):
            row.setVisible(i < self.n.value())
            lab.setVisible(i < self.n.value())
        self.changed.emit()

    def set_limit(self, most: int, depth_text: str = ""):
        """At most ``most`` layers fit (the spin box allows no more - unless the bars have more,
        which is said in red)."""
        n = self.n.value()
        self.n.blockSignals(True)
        self.n.setMaximum(max(1, min(self.MAX_ROWS, max(most, n))))
        self.n.blockSignals(False)
        if n > most:
            self.limit_note.setText(f"at most {most} fit{depth_text}")
            self.limit_note.setStyleSheet("color: #c0392b")
        else:  # (what the box lets in: the depth's, at most its rows)
            self.limit_note.setText(f"up to {min(most, self.MAX_ROWS)}{depth_text}")
            self.limit_note.setStyleSheet("")

    def set_corner(self, size: Optional[str]):
        """The 1st layer's main bars: the set's 2 corner bars of ``size``."""
        self.rows[0].lock_main(size)

    def value(self) -> List[BarLayer]:
        return [row.value() for row in self.rows[:self.n.value()]]

    def set_value(self, layers: List[BarLayer], default_size: str):
        n = max(1, len(layers))
        self.n.blockSignals(True)
        self.n.setMaximum(max(self.n.maximum(), min(self.MAX_ROWS, n)))
        self.n.setValue(min(self.MAX_ROWS, n))
        self.n.blockSignals(False)
        self._ensure(n)
        for i, row in enumerate(self.rows):
            row.set_value(layers[i] if i < len(layers) else BarLayer(), default_size)
        self._shown()


def _ordinal(i: int) -> str:
    return {1: "1st", 2: "2nd", 3: "3rd"}.get(i, f"{i}th")


class _MarkList(QtWidgets.QWidget):
    """The marks on the left: list, Add / Copy / Rename / Delete."""

    def __init__(self, parent):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(QtWidgets.QLabel("Rebar sets"))
        self.list = QtWidgets.QListWidget()
        lay.addWidget(self.list, 1)
        row = QtWidgets.QGridLayout()
        self.add = QtWidgets.QPushButton("Add")
        self.copy = QtWidgets.QPushButton("Copy")
        self.rename = QtWidgets.QPushButton("Rename")
        self.delete = QtWidgets.QPushButton("Delete")
        for i, b in enumerate((self.add, self.copy, self.rename, self.delete)):
            row.addWidget(b, i // 2, i % 2)
        lay.addLayout(row)


def watch_edits(widget: QtWidgets.QWidget, on_edit, skip=()):
    """(2026-12-11) ``on_edit()`` at a change in any field inside ``widget`` (but ``skip``): how a
    window tells the members the user edited from those only shown (the caller ignores the
    changes it makes itself)."""
    skip = set(skip)
    for w in widget.findChildren(QtWidgets.QWidget):
        if w in skip or any(w.isAncestorOf(x) or x.isAncestorOf(w) for x in skip):
            continue
        if isinstance(w, (QtWidgets.QSpinBox, QtWidgets.QDoubleSpinBox)):
            w.valueChanged.connect(lambda *_: on_edit())
        elif isinstance(w, QtWidgets.QComboBox):
            w.currentIndexChanged.connect(lambda *_: on_edit())
        elif isinstance(w, QtWidgets.QLineEdit) and not isinstance(w.parent(), (QtWidgets.QAbstractSpinBox,
                                                                                 QtWidgets.QComboBox)):
            w.textEdited.connect(lambda *_: on_edit())
        elif isinstance(w, QtWidgets.QAbstractButton):
            if w.isCheckable():
                w.toggled.connect(lambda *_: on_edit())
            else:
                w.clicked.connect(lambda *_: on_edit())


def _fit_to_screen(dialog, w: int, h: int):
    """Size a window ``w`` x ``h``, or what the screen has room for."""
    scr = dialog.screen() or QtWidgets.QApplication.primaryScreen()
    if scr is not None:
        g = scr.availableGeometry()
        w, h = min(w, g.width() - 24), min(h, g.height() - 48)
    dialog.resize(max(640, w), max(480, h))


class _ScheduleDialog(QtWidgets.QDialog):
    """What the beam and column schedules share: the marks, their materials and cover, a
    section to draw, OK (one undo step, the analysis results kept) / Cancel."""

    kind = "Beam"
    prefix = "B"
    _attr = ""

    def __init__(self, doc, parent=None, select: Optional[str] = None):
        super().__init__(parent)
        self.doc, self.model = doc, doc.model
        self.du = DisplayUnits.of(self.model)
        self.k = self.du.factor("section_dim")
        self.ulen = self.du.label("section_dim")
        self.table: Dict[str, object] = copy.deepcopy(self._source())
        self.renamed: Dict[str, str] = {}  # original name -> new name (frames follow on OK)
        self.deleted: List[str] = []
        self.added: set = set()  # the sets made in this window (they are no set of the model yet)
        self.reassigned: Dict[str, Optional[str]] = {}  # frame -> set given here (None: none) - on OK
        self.section_changes: Dict[str, str] = {}  # frame -> frame section given here - on OK
        self._current: Optional[str] = None
        self._loading = False
        lay = QtWidgets.QHBoxLayout(self)
        self.marks = _MarkList(self)
        self.marks.setMaximumWidth(210)
        lay.addWidget(self.marks)
        from .fit import scroll_page
        right = QtWidgets.QVBoxLayout()
        lay.addLayout(right, 1)
        header = QtWidgets.QWidget()
        header_lay = QtWidgets.QVBoxLayout(header)
        header_lay.setContentsMargins(0, 0, 0, 0)
        head = QtWidgets.QGridLayout()
        self.name_label = QtWidgets.QLabel("")
        f = self.name_label.font()
        f.setBold(True)
        f.setPointSizeF(f.pointSizeF() + 2)
        self.name_label.setFont(f)
        self.name_label.setTextFormat(QtCore.Qt.PlainText)
        self.name_label.setWordWrap(True)
        header_lay.addWidget(self.name_label)
        mats = rebar_materials(self.model)
        self.long_mat = QtWidgets.QComboBox()
        self.tie_mat = QtWidgets.QComboBox()
        for cb in (self.long_mat, self.tie_mat):
            cb.addItems(mats or ["(no Rebar material - Define > Materials)"])
        self.cover = LengthBox(self.model, self.k, self.ulen, 0.015, 0.10, 0.005)
        self.section_box = QtWidgets.QComboBox()
        head.addWidget(QtWidgets.QLabel("Longitudinal bars"), 0, 1)
        head.addWidget(self.long_mat, 0, 2)
        head.addWidget(QtWidgets.QLabel("Stirrups / ties"), 1, 1)
        head.addWidget(self.tie_mat, 1, 2)
        head.addWidget(QtWidgets.QLabel("Clear cover to the stirrups"), 0, 3)
        head.addWidget(self.cover, 0, 4)
        self.aggregate = LengthBox(self.model, self.k, self.ulen, 0.0, 0.05, 0.005)
        self.aggregate.setSpecialValueText("20 (assumed)" if self.ulen == "mm" else "not given (20 mm)")
        self.aggregate.setToolTip("Nominal maximum aggregate size: the least clear gap between bars is at least "
                                  "4/3 of it (ACI 318-19 25.2.1, 25.2.3); not given: 20 mm assumed")
        head.addWidget(QtWidgets.QLabel("Max aggregate"), 3, 3)
        head.addWidget(self.aggregate, 3, 4)
        # (the section drawn is the members' own - not chosen: kept for the drawing, not shown)
        self.section_label = QtWidgets.QLabel("Section shown")
        self.section_box.setVisible(False)
        self.section_label.setVisible(False)
        self.copy_src = QtWidgets.QComboBox()
        self.copy_src.setToolTip("Another rebar set whose bars to take (copied: the two stay separate)")
        self.copy_btn = QtWidgets.QPushButton("Copy its bars here")
        head.addWidget(QtWidgets.QLabel("Bars like the set"), 2, 1)
        head.addWidget(self.copy_src, 2, 2)
        head.addWidget(self.copy_btn, 2, 3)
        # the tag: the name in the drawings and reports (optional; Auto Tag names the rest)
        self.tag_edit = QtWidgets.QLineEdit()
        self.tag_edit.setMaxLength(20)
        self.tag_edit.setPlaceholderText("none - Auto Tag can name it")
        # (letters of any script with their marks - Thai too -, digits and . _ - : as Auto Tag keeps them)
        self.tag_edit.setValidator(QtGui.QRegularExpressionValidator(
            QtCore.QRegularExpression(r"[\p{L}\p{M}\p{N}._\-]*")))
        self.tag_edit.setToolTip("The name in the drawings and reports (not used by the analysis or design): "
                                 "sets with the same details share it")
        self.tag_lock = QtWidgets.QCheckBox("Lock tag")
        self.tag_lock.setToolTip("Auto Tag keeps a locked tag (and gives it to the sets with the same details)")
        tag_row = QtWidgets.QHBoxLayout()
        tag_row.addWidget(self.tag_edit, 1)
        tag_row.addWidget(self.tag_lock)
        head.addWidget(QtWidgets.QLabel("Tag (drawings)"), 3, 1)
        head.addLayout(tag_row, 3, 2)
        self.tag_edit.textEdited.connect(self._tag_edited)
        head.setColumnStretch(2, 1)
        head.setColumnStretch(4, 1)
        header_lay.addLayout(head)
        # locked: the bars are checked; unlocked: the program designs anew (the bars kept aside)
        # one of two, so the state is always plain to see
        mode_box = QtWidgets.QGroupBox("Rebar set status")
        mode = QtWidgets.QHBoxLayout(mode_box)
        self.lock = QtWidgets.QRadioButton("Locked")
        self.unlock = QtWidgets.QRadioButton("Unlocked")
        self.lock.setToolTip(f"These bars are the ones given to the {self.kind.lower()}s of this rebar set "
                             f"(to be checked by the concrete design; {NO_CHECK})")
        self.unlock.setToolTip(f"The {self.kind.lower()}s of this rebar set are to be designed; the bars are kept "
                               "aside for when it is locked again")
        self.lock_group = QtWidgets.QButtonGroup(self)
        self.lock_group.setExclusive(True)
        for b in (self.lock, self.unlock):
            f2 = b.font()
            f2.setBold(True)
            b.setFont(f2)
            self.lock_group.addButton(b)
            mode.addWidget(b)
        self.lock.setChecked(True)
        self.lock_note = QtWidgets.QLabel("")
        self.lock_note.setWordWrap(True)
        mode.addSpacing(12)
        mode.addWidget(self.lock_note, 1)
        header_lay.addWidget(mode_box)
        right.addWidget(scroll_page(header))
        # (the body scrolls when the window is smaller than it needs: the window always fits the
        # screen, with OK / Cancel in reach)
        body_host = QtWidgets.QWidget()
        self.body = QtWidgets.QVBoxLayout(body_host)
        self.body.setContentsMargins(0, 0, 0, 0)
        self.body_scroll = QtWidgets.QScrollArea()
        self.body_scroll.setWidgetResizable(True)
        self.body_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.body_scroll.setWidget(body_host)
        right.addWidget(self.body_scroll, 1)
        self.usage = QtWidgets.QLabel("")
        self.usage.setWordWrap(True)
        place_row = QtWidgets.QHBoxLayout()
        place_row.addWidget(self.usage, 1)
        self.show_btn = QtWidgets.QPushButton("Show in Model")
        self.show_btn.setToolTip("Select this set's members in the model: plans go to their story, elevations to "
                                 "the elevation that holds them, 3-D views keep their view")
        self.show_btn.clicked.connect(self.show_in_model)
        place_row.addWidget(self.show_btn)
        right.addLayout(place_row)
        self.laps = QtWidgets.QLabel("")
        self.laps.setWordWrap(True)
        self.laps.setToolTip("ACI 318-19 25.4.2.3 (simplified: clear spacing and cover at least db, the code's "
                             "minimum stirrups), uncoated bars; top bars x 1.3; lap class B = 1.3 ld (25.5.2), "
                             "at least 300 mm. From fy of the longitudinal bars' material and f'c of the members' "
                             "concrete - a guide for detailing, not a check")
        right.addWidget(self.laps)
        self.error = QtWidgets.QLabel("")
        self.error.setStyleSheet("color: #c0392b")
        self.error.setWordWrap(True)
        right.addWidget(self.error)
        note = QtWidgets.QLabel(
            f"Locked: these bars are given to its {self.kind.lower()}s; unlocked or with no set: to be designed. "
            f"Bars given are not a strength check - {NO_CHECK}. Changing a set keeps the analysis results.")
        note.setToolTip(
            f"A rebar set is the bars of one place ({'a run of whole spans of one depth along a beam line' if self.kind == 'Beam' else 'a run of columns in a column stack'}). "
            f"Make and place the sets with Detailing > Add/Edit {self.kind} Rebar, or "
            "right-click on the selected members > Rebar Set. Bars like another set's are copied, not shared.")
        note.setWordWrap(True)
        dim = QtGui.QColor(self.palette().color(QtGui.QPalette.WindowText))
        dim.setAlpha(170)
        pal = note.palette()
        pal.setColor(QtGui.QPalette.WindowText, dim)
        note.setPalette(pal)
        right.addWidget(note)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        right.addWidget(bb)
        self.build_body()
        for w in (self.cover, self.aggregate):
            w.valueChanged.connect(self.redraw)
        self.section_box.currentIndexChanged.connect(self.redraw)
        self.lock.toggled.connect(self._mode_changed)
        self.marks.list.currentItemChanged.connect(
            lambda it, _old: self._select(it.data(QtCore.Qt.UserRole) if it is not None else ""))
        self.copy_btn.clicked.connect(self.copy_bars_from)
        self.marks.add.clicked.connect(self.add)
        what = "beam spans" if self.kind == "Beam" else "columns"
        self.marks.add.setToolTip(f"A new rebar set: pick the {what} in the model, then Enter or right-click - "
                                  f"this window opens again on it (as Assign)")
        self.marks.copy.setToolTip(f"A new rebar set with the bars of the one shown: pick the {what} for it in "
                                   f"the model, then Enter or right-click")
        self.marks.copy.clicked.connect(self.copy_mark)
        self.marks.rename.clicked.connect(self.rename_mark)
        self.marks.delete.clicked.connect(self.delete_mark)
        self._fill_list(select)

    # --- to override -----------------------------------------------------------------
    def _source(self) -> dict:
        raise NotImplementedError

    def new_mark(self, name: str):
        raise NotImplementedError

    def build_body(self):
        raise NotImplementedError

    def show_mark(self, r):
        raise NotImplementedError

    def read_mark(self, r):
        raise NotImplementedError

    def redraw(self, *_):
        pass

    def enable_bars(self, on: bool):
        """The bar inputs usable (Check) or greyed (Design: kept, not used)."""

    def _mode_changed(self, *_):
        locked = self.lock.isChecked()
        self.lock_note.setText(f"- bars given to the {self.kind.lower()}s of this rebar set (not yet checked)"
                               if locked else
                               f"- the {self.kind.lower()}s of this rebar set are to be designed; these bars are kept "
                               "aside for when it is locked again")
        self.enable_bars(locked and self._current is not None)
        if self._current is not None and not self._loading:
            self.table[self._current].locked = locked
            self._label_item(self._current)

    def _label_item(self, name: str):
        lst = self.marks.list
        for i in range(lst.count()):
            it = lst.item(i)
            if it.data(QtCore.Qt.UserRole) == name:
                r = self.table[name]
                placed = bool(self._users(name))
                it.setText(name + (f"  \u00b7  {r.label}" if r.label else "") + ("" if r.locked else "   (unlocked)")
                           + ("" if placed else "   (no place)"))
                it.setForeground(QtGui.QBrush() if placed else QtGui.QBrush(QtGui.QColor("#8a8a8a")))
                it.setToolTip(f"{name}: " + (f"tag {r.label} (the name in the drawings and reports)" if r.label else
                                             "no tag yet (the name in the drawings and reports)"))

    def sections_for(self, name: str) -> List[str]:
        """Sections to draw, those of the frames with the mark first."""
        raise NotImplementedError

    def _section_of(self, frame: str) -> str:
        """A member's frame section as edited here (given on OK)."""
        return self.section_changes.get(frame, self.model.frames[frame].section)

    def _new_section(self, base: Optional[str], key: str) -> Optional[str]:
        """New Section...: a frame section made here, from a form started from ``base`` (stored
        in the model at once - its own undo step); its name, or None."""
        from .section_manager import new_section_like
        try:
            return new_section_like(self.doc, self, base, key)
        except Exception as exc:  # (a locked reference, the analysis running ...)
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), str(exc))
            return None

    # --- sections --------------------------------------------------------------------
    def _fill_sections(self, name: str):
        self.section_box.blockSignals(True)
        self.section_box.clear()
        for s in self.sections_for(name):
            self.section_box.addItem(s)
        if not self.section_box.count():
            self.section_box.addItem("(none)")
        self.section_box.blockSignals(False)

    # --- marks -----------------------------------------------------------------------
    def _fill_list(self, select: Optional[str] = None):
        lst = self.marks.list
        lst.blockSignals(True)
        lst.clear()
        for n in sorted(self.table, key=_natural):
            it = QtWidgets.QListWidgetItem(n)
            it.setData(QtCore.Qt.UserRole, n)
            lst.addItem(it)
            self._label_item(n)
        lst.blockSignals(False)
        names = [lst.item(i).data(QtCore.Qt.UserRole) for i in range(lst.count())]
        has = bool(names)
        for w in (self.marks.copy, self.marks.rename, self.marks.delete):
            w.setEnabled(has)
        self.set_editable(has)
        self.body_scroll.widget().setEnabled(has)
        self.body_scroll.setVisible(has)
        if not has:
            self.show_btn.setEnabled(False)
            self.laps.clear()
            self.lock_note.clear()
            self.error.clear()
        if has:
            pick = select if select in names else names[0]
            lst.setCurrentRow(names.index(pick))
            self._select(pick)
        else:
            self._current = None
            self.name_label.setText(f"No {self.kind.lower()} set yet. Choose Add to start.")
            self.usage.setText("")
            self.redraw()

    def set_editable(self, on: bool):
        has_mats = bool(rebar_materials(self.model))
        for w in (self.long_mat, self.tie_mat):
            w.setEnabled(on and has_mats)
        for w in (self.cover, self.aggregate, self.section_box, self.lock, self.unlock, self.copy_src, self.copy_btn,
                  self.tag_edit, self.tag_lock):
            w.setEnabled(on)

    def _commit_form(self) -> bool:
        if self._current is None or self._current not in self.table:
            return True
        try:
            self.read_mark(self.table[self._current])
        except ValueError as exc:
            self.error.setText(f"{self._current}: {exc}")
            return False
        self.error.setText("")
        return True

    def _select(self, name: str):
        if not name or name == self._current:
            return
        if not self._commit_form():
            lst = self.marks.list
            lst.blockSignals(True)
            for i in range(lst.count()):
                if lst.item(i).data(QtCore.Qt.UserRole) == self._current:
                    lst.setCurrentRow(i)
            lst.blockSignals(False)
            return
        self._current = name
        r = self.table[name]
        self._loading = True
        try:
            self.name_label.setText(name)
            self.tag_edit.setText(r.label or "")
            self.tag_lock.setChecked(bool(r.tag_locked))
            self.copy_src.clear()
            for n in sorted(self.table, key=_natural):
                if n != name:
                    lab = self.table[n].label
                    self.copy_src.addItem(n + (f"  \u00b7  {lab}" if lab else ""), n)
            self.copy_btn.setEnabled(self.copy_src.count() > 0)
            for cb, v in ((self.long_mat, r.long_material), (self.tie_mat, r.tie_material)):
                i = cb.findText(v) if v else 0
                cb.setCurrentIndex(max(0, i))
            self.cover.set_model_value(r.cover)
            self.aggregate.set_model_value(r.aggregate)
            self._fill_sections(name)
            self.show_mark(r)
            (self.lock if r.locked else self.unlock).setChecked(True)
        finally:
            self._loading = False
        self._mode_changed()
        self._show_usage(name)
        self.redraw()

    def _read_common(self, r):
        mats = rebar_materials(self.model)
        r.long_material = self.long_mat.currentText() if mats else ""
        r.tie_material = self.tie_mat.currentText() if mats else ""
        r.cover = self.cover.model_value()
        r.aggregate = self.aggregate.model_value()
        r.locked = self.lock.isChecked()
        r.label = self.tag_edit.text().strip()
        r.tag_locked = self.tag_lock.isChecked() and bool(r.label)

    def original(self, name: str) -> str:
        """The name the set has in the model (a set made in this window has none: its own)."""
        if name in self.added:
            return name
        return {v: k for k, v in self.renamed.items()}.get(name, name)

    def _users(self, name: str) -> List[str]:
        # (made here: not the frames of a set of the model that had the name)
        base = [] if name in self.added else mark_users(self.model.frames, self.original(name), self.kind)
        base = [f for f in base if f not in self.reassigned]
        return base + [f for f, n in self.reassigned.items() if n == name and f not in base]

    def set_of(self, frame: str) -> Optional[str]:
        """The set of ``frame`` as edited here (its name here)."""
        if frame in self.reassigned:
            return self.reassigned[frame]
        n = self.model.frames[frame].reinforcement if frame in self.model.frames else None
        if not n or n in self.deleted:
            return None
        n = self.renamed.get(n, n)
        return n if n in self.table and n not in self.added else None

    def _show_usage(self, name: str):
        """Where the set is: its place (a run of spans / columns), or that it has none or several."""
        places = [] if name in self.added else set_places(self.model, self.kind, self.original(name))
        if self.reassigned:  # (places given here: the frames as edited)
            users = self._users(name)
            places = [users] if users else []
        r = self.table.get(name)
        dn = f" Tag: {r.label}." if r is not None and r.label else ""
        self.show_btn.setEnabled(bool(places) and hasattr(self.parent(), "show_frames"))
        if not places:
            self.usage.setText(f"No place yet (Assign {self.kind} Rebar Set).{dn}")
            self.usage.setStyleSheet("")
            return

        def desc(fr):
            st = sorted({str(self.model.frames[n].story) for n in fr if self.model.frames[n].story}, key=_natural)
            where = (st[0] if len(st) == 1 else f"{st[0]} to {st[-1]}") if st else ""
            run = fr[0] if len(fr) == 1 else f"{fr[0]} ... {fr[-1]}"
            return f"{where + ': ' if where else ''}{run} ({len(fr)} {self.kind.lower()}{'s' if len(fr) > 1 else ''})"
        if len(places) == 1:
            self.usage.setText(f"Place: {desc(places[0])}.{dn}")
            self.usage.setStyleSheet("")
        else:
            self.usage.setText(f"At {len(places)} places ({'; '.join(desc(p) for p in places[:3])}"
                               f"{' ...' if len(places) > 3 else ''}) - a rebar set is one place: assign it again "
                               f"to give each place a set of its own.{dn}")
            self.usage.setStyleSheet("color: #b9770e")

    def _show_laps(self):
        """The development and lap lengths of the current set's bars (as edited)."""
        if not hasattr(self, "laps"):
            return
        if self._current is None or self._current not in self.table:
            self.laps.setText("")
            return
        from ..model.reinforcement import lengths_text, set_lengths
        r = copy.deepcopy(self.table[self._current])
        try:
            self.read_mark(r)
        except ValueError:
            pass
        # (every concrete of the set's members: the one that controls named)
        secs = sorted({self._section_of(n) for n in self._users(self._current)}, key=_natural)
        if not secs and self.section_box.currentText():
            secs = [self.section_box.currentText()]
        k = self.k / self.model.units.factor("length")  # m -> shown
        txt = lengths_text(set_lengths(self.model, self.kind, r, secs), k, self.ulen, self.kind)
        self.laps.setText(("Development / class B tension lap lengths (ACI 318-19 25.4.2, 25.5): " + txt)
                          if txt else "")

    def _tag_edited(self, text):
        """A tag typed: locked (Auto Tag keeps it); the list shows it at once."""
        self.tag_lock.setChecked(bool(text.strip()))
        if self._current is not None and self._current in self.table:
            self.table[self._current].label = text.strip()
            self._label_item(self._current)

    def show_in_model(self):
        """Select the current set's members in the model and turn the windows to them."""
        if self._current is None:
            return
        names = self._users(self._current)
        win = self.parent()
        hook = getattr(win, "show_frames", None)
        if names and hook is not None:
            hook(names, f"rebar set {self._current}")

    def copy_bars_from(self):
        """Take the bars of another set (a copy: the sets stay separate); the name, lock and
        tag stay this set's."""
        src = self.copy_src.currentData()
        if self._current is None or src not in self.table or not self._commit_form():
            return
        cur = self.table[self._current]
        r = copy.deepcopy(self.table[src])
        r.name, r.locked, r.label, r.notes = cur.name, cur.locked, cur.label, cur.notes  # (its own tag kept)
        r.tag_locked, r.auto_name = cur.tag_locked, cur.auto_name
        self.table[self._current] = r
        name, self._current = self._current, None
        self._select(name)

    def _ask_name(self, title: str, default: str) -> Optional[str]:
        while True:
            name, ok = QtWidgets.QInputDialog.getText(self, title, "Rebar set (the name of this place's bars; its tag - the name in the drawings - is given apart)",
                                                      text=default)
            if not ok:
                return None
            name = name.strip()
            if not name:
                continue
            if name in self.table:
                QtWidgets.QMessageBox.information(self, title, f"There is already a rebar set {name}: type another")
                default = name
                continue
            return name

    def _pick_window(self):
        """The main window that can wait for a selection in the model (None in a bare dialog)."""
        w = self.parent()
        return w if w is not None and hasattr(w, "begin_pick_for") and hasattr(w, "new_rebar_set_for") else None

    def _go_pick(self, bars_from: Optional[str] = None) -> bool:
        """Add / Copy as Assign does: the edits so far kept (OK), the window closes, the members
        are picked in the model - Enter or right-click - and the window opens again on the new
        set with them.  False where there is no model window to pick in."""
        w = self._pick_window()
        if w is None:
            return False
        if not self._commit_form():
            return True
        kind = self.kind
        self.accept()  # (the edits so far: applied, one undo step)
        if bars_from is not None:
            bars_from = self.renamed.get(bars_from, bars_from) if bars_from not in self.table else bars_from
        w.begin_pick_for("frame", lambda: w.new_rebar_set_for(kind, bars_from),
                         f"{'Copy ' + bars_from if bars_from else 'Add'} {kind} Rebar Set - pick the "
                         f"{'beam spans' if kind == 'Beam' else 'columns'}")
        if hasattr(w, "state"):
            w.state.set_selection([])  # (the members are picked anew)
        return True

    def add(self):
        if self._go_pick():
            return
        if not self._commit_form():
            return
        auto = free_mark(self.table, self.prefix)
        name = auto  # (named at once, as members are - Rename gives it another name)
        if name:
            self.table[name] = self.new_mark(name)
            self.table[name].auto_name = name == auto
            self.added.add(name)
            self._current = None
            self._fill_list(name)

    def copy_mark(self):
        if self._current is None:
            return
        if self._current not in self.added and self._go_pick(self._current):
            return
        if not self._commit_form():
            return
        auto = free_mark(self.table, self.prefix)
        name = auto  # (named at once - Rename gives it another name)
        if name:
            r = copy.deepcopy(self.table[self._current])
            r.name, r.auto_name = name, name == auto
            r.label, r.tag_locked = "", False  # (its tag is its own: Auto Tag names it)
            self.added.add(name)
            self.table[name] = r
            self._current = None
            self._fill_list(name)

    def rename_mark(self):
        if self._current is None or not self._commit_form():
            return
        old = self._current
        name = self._ask_name(f"Rename {old}", old)
        if not name:
            return
        r = self.table.pop(old)
        r.name = name
        r.auto_name = False  # (a name the user gave: Renumber keeps it)
        self.table[name] = r
        for f, n in list(self.reassigned.items()):  # (storeys given it here follow)
            if n == old:
                self.reassigned[f] = name
        if old in self.added:  # (made here: no frames follow)
            self.added.discard(old)
            self.added.add(name)
        else:
            self.renamed[self.original(old)] = name
        self._current = None
        self._fill_list(name)

    def delete_mark(self):
        if self._current is None:
            return
        name = self._current
        n = len(self._users(name))
        text = f"Delete rebar set {name}?"
        if n:
            text += f"\n\nIt is assigned to {n} {self.kind.lower()}(s): they will have no rebar set (to be designed)."
        if QtWidgets.QMessageBox.question(self, "Delete", text) != QtWidgets.QMessageBox.Yes:
            return
        if name in self.added:
            self.added.discard(name)
        else:
            orig = self.original(name)
            self.renamed.pop(orig, None)
            self.deleted.append(orig)
        self.table.pop(name)
        self._current = None
        self.error.setText("")
        self._fill_list()

    # --- OK --------------------------------------------------------------------------
    def accept(self):
        if not self._commit_form():
            return
        table, renamed, deleted, attr = self.table, dict(self.renamed), list(self.deleted), self._attr
        reassigned, sections = dict(self.reassigned), dict(self.section_changes)

        def change(model):
            from ..model.reinforcement import keep_sets_apart, tagged_state
            before = tagged_state(model)
            setattr(model.design, attr, copy.deepcopy(table))
            is_col = self.kind == "Column"
            for f in model.frames.values():
                if (f.type == "Column") != is_col:
                    continue  # (a set of the other kind may have the same name)
                if f.reinforcement in deleted:
                    f.reinforcement = None
                elif f.reinforcement in renamed:
                    f.reinforcement = renamed[f.reinforcement]
            for n, name in reassigned.items():  # (storeys given a set here)
                if n in model.frames:
                    model.frames[n].reinforcement = name if name in table else None
            for n, sec in sections.items():  # (a storey given another size)
                if n in model.frames and sec in model.frame_sections:
                    model.frames[n].section = sec
            if reassigned:  # (a run cut in two: each part a set of its own)
                keep_sets_apart(model, before)
        try:
            if sections:  # (a column of another size: the model changes - the analysis is run again)
                with self.doc.named("Rebar Set"):
                    self.doc.edit(change, "model")
            else:
                with self.doc.named("Rebar Set"):
                    self.doc.edit_design(change, "design")
        except Exception as exc:  # (a locked reference, the analysis running ...)
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), str(exc))
            return
        super().accept()


def _concrete_sections(model, kinds) -> List[str]:
    out = []
    for n, s in model.frame_sections.items():
        mat = model.materials.get(s.material)
        if (getattr(mat, "type", "") or "").startswith("Concrete") and s.shape in kinds and s.t3:
            out.append(n)
    return out


def _users_first(model, users: List[str], candidates: List[str], kind: str) -> List[str]:
    """The sections of the frames with the mark (most used first), then those the frames of
    the kind use, then the rest."""
    def counted(names):
        counts: Dict[str, int] = {}
        for u in names:
            s = model.frames[u].section
            if s in candidates:
                counts[s] = counts.get(s, 0) + 1
        return sorted(counts, key=lambda s: (-counts[s], _natural(s)))
    out = counted(users)
    out += [s for s in counted([n for n, f in model.frames.items() if f.type == kind]) if s not in out]
    # (not the sections only frames of the other kind use: a column size in the beam schedule)
    other = {f.section for f in model.frames.values() if (f.type == "Column") != (kind == "Column")}
    return out + [s for s in sorted(candidates, key=_natural) if s not in out and s not in other]


def support_geometry(model, line) -> dict:
    """{station: (kind, width along the line m, girder depth m)} of the supports of a beam
    line - a column's width cut along the line, a wall's thickness or a girder's width over the
    sine of their angle."""
    import math
    m = model
    L = m.units.factor("length")
    ux = uy = 0.0
    if len(line.points) > 1 and line.points[0] in m.points and line.points[-1] in m.points:
        a, b = m.points[line.points[0]], m.points[line.points[-1]]
        n = math.hypot(b.x - a.x, b.y - a.y) or 1.0
        ux, uy = (b.x - a.x) / n, (b.y - a.y) / n
    sups = {}
    for sp in line.supports:
        w, gd = 0.30, 0.0
        if sp.point in m.points:
            for fr in m.frames.values():
                if sp.point not in (fr.point_i, fr.point_j):
                    continue
                sec = m.frame_sections.get(fr.section)
                if sec is None or not sec.t3:
                    continue
                if fr.type == "Column" and sp.kind == "column":
                    if is_round(sec):
                        w = sec.t3 * L
                    else:  # vertical column: local 2 is X turned by the angle
                        ang = math.radians(fr.angle or 0.0)
                        c = abs(math.cos(ang) * ux + math.sin(ang) * uy)
                        w = (sec.t3 * c + (sec.t2 or sec.t3) * math.sqrt(max(0.0, 1 - c * c))) * L
                    break
                if fr.type == "Beam" and sp.kind == "beam" and fr.name not in line.frames:
                    # (a girder at an angle: its width cut along this line, w / sin)
                    pa, pb = m.points.get(fr.point_i), m.points.get(fr.point_j)
                    sn = 1.0
                    if pa is not None and pb is not None:
                        gx, gy = pb.x - pa.x, pb.y - pa.y
                        gn = math.hypot(gx, gy) or 1.0
                        sn = max(abs(ux * gy / gn - uy * gx / gn), 0.2)
                    from ..model.reinforcement import cage_width  # (a T girder: its web)
                    w, gd = cage_width(m, fr.section) / sn, sec.t3 * L
                    break
        elif sp.kind == "column":
            w = 0.40
        if sp.kind == "wall":  # (a wall: its thickness cut along this line, t / sin)
            w = 0.25
            for ar in m.areas.values():
                if ar.type != "Wall" or sp.point not in ar.points:
                    continue
                ss = m.shell_sections.get(ar.section)
                pts = [m.points[q_] for q_ in ar.points if q_ in m.points]
                hor = [(b_.x - a_.x, b_.y - a_.y) for a_, b_ in zip(pts, pts[1:] + pts[:1])
                       if math.hypot(b_.x - a_.x, b_.y - a_.y) > 1e-9]
                if ss is None or not ss.thickness or not hor:
                    continue
                gx, gy = max(hor, key=lambda v: math.hypot(*v))
                gn = math.hypot(gx, gy)
                sn = max(abs(ux * gy / gn - uy * gx / gn), 0.2)
                w = ss.thickness * L / sn
                break
        sups[round(sp.station, 9)] = (sp.kind, w, gd)
    return sups


# ------------------------------------------------------------------------------- beams
class _ElevationScroll(QtWidgets.QScrollArea):
    """The beam elevation in a sideways scroll: a long line keeps a readable scale."""

    def __init__(self, view, parent=None):
        super().__init__(parent)
        self.view = view
        self.setWidget(view)
        self.setWidgetResizable(True)
        self.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.setFixedHeight(300)

    def update_width(self):
        vw = self.viewport().width()
        vh = self.height() - (self.horizontalScrollBar().sizeHint().height() + 2)
        self.view.setMinimumWidth(max(0, self.view.content_width(vw, vh) if vw > 50 else 0))
        if self.view.minimumWidth() <= vw:
            self.view.setMinimumWidth(0)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self.update_width()


def _hline() -> QtWidgets.QFrame:
    f = QtWidgets.QFrame()
    f.setFrameShape(QtWidgets.QFrame.HLine)
    f.setFrameShadow(QtWidgets.QFrame.Sunken)
    return f


class PositionPanel(QtWidgets.QGroupBox):
    """One column of the beam schedule: the section drawing and the bars at the position."""

    changed = QtCore.Signal()

    def __init__(self, position: str, dialog, parent=None, title: str = None, key: str = None,
                 compact: bool = False):
        super().__init__(parent)
        self.position = position
        self.key = key or position
        m, k, u = dialog.model, dialog.k, dialog.ulen
        col = POSITION_COLORS[position]
        self.setTitle(title or f"{POSITION_NUMBER[position]}  {POSITION_TITLES[position]}")
        self.setStyleSheet(f"QGroupBox::title {{ color: {col}; font-weight: bold; }}")
        lay = QtWidgets.QVBoxLayout(self)
        self.view = BeamSectionView()
        self.top_stack = LayerStack(m, k, u, "top")
        self.bottom_stack = LayerStack(m, k, u, "bottom")
        if compact:  # (2026-12-09: the drawing beside the bars - a card about half as tall)
            self.setProperty("short_sizes", True)
            lay.setContentsMargins(6, 4, 6, 4)
            lay.setSpacing(4)
            self.view.setMinimumSize(120, 120)
            self.view.setFixedSize(160, 170)
            body = QtWidgets.QHBoxLayout()
            body.addWidget(self.view, 0, QtCore.Qt.AlignTop)
            side = QtWidgets.QVBoxLayout()
            side.setSpacing(2)
            side.addWidget(self.top_stack)
            side.addWidget(_hline())  # (top | bottom | stirrups: each apart at a glance)
            side.addWidget(self.bottom_stack)
            side.addWidget(_hline())
            for st in (self.top_stack, self.bottom_stack):
                lab = st._form.itemAt(0, QtWidgets.QFormLayout.LabelRole)
                if lab is not None and lab.widget() is not None:
                    lab.widget().setStyleSheet("font-weight: bold;")
            body.addLayout(side, 1)
            lay.addLayout(body)
            form = side
        else:
            self.view.setFixedHeight(210)  # (the same size in every column: the sections compare at one scale)
            lay.addWidget(self.view)
            lay.addWidget(self.top_stack)
            lay.addWidget(self.bottom_stack)
        # (the 1st and 2nd rows by their old names)
        self.top, self.top2 = self.top_stack.rows[0], self.top_stack.rows[1]
        self.bottom, self.bottom2 = self.bottom_stack.rows[0], self.bottom_stack.rows[1]
        self.stirrup = SizeBox(m, k, u)
        self.legs = CountBox()
        self.legs.setRange(2, 8)
        self.legs.setSuffix(" legs")
        self.spacing = LengthBox(m, k, u, 0.05, 0.40, 0.025)
        if compact:  # (two rows: size and legs, then the spacing - each wide enough to read)
            g = QtWidgets.QGridLayout()
            g.setHorizontalSpacing(4)
            g.setVerticalSpacing(2)
            stl = QtWidgets.QLabel("Stirrups")
            stl.setStyleSheet("font-weight: bold;")
            g.addWidget(stl, 0, 0)
            g.addWidget(self.stirrup, 0, 1)
            g.addWidget(self.legs, 0, 2)
            g.addWidget(QtWidgets.QLabel("@"), 1, 0, QtCore.Qt.AlignRight)
            g.addWidget(self.spacing, 1, 1, 1, 2)
            g.setColumnStretch(1, 1)
            g.setColumnStretch(2, 1)
            form.addLayout(g)
            form.addStretch(1)
        else:
            form = QtWidgets.QFormLayout()
            form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
            form.addRow("Stirrups", self.stirrup)
            sp = QtWidgets.QHBoxLayout()
            sp.addWidget(self.legs)
            sp.addWidget(QtWidgets.QLabel("@"))
            sp.addWidget(self.spacing, 1)
            form.addRow("", sp)
            lay.addLayout(form)
        # copy every value of another section of the schedule
        self.copy_from = QtWidgets.QComboBox()
        self.copy_from.setToolTip("Copy bars from another section")
        lay.addWidget(self.copy_from)
        if compact:
            self.copy_from.setVisible(False)
        else:
            lay.addStretch(1)
        for w in (self.top_stack, self.bottom_stack):
            w.changed.connect(self.changed.emit)
        self.stirrup.currentIndexChanged.connect(lambda *_: self.changed.emit())
        self.legs.valueChanged.connect(lambda *_: self.changed.emit())
        self.spacing.valueChanged.connect(lambda *_: self.changed.emit())

    def value(self) -> BeamZone:
        z = BeamZone()
        z.set_layers(self.top_stack.value(), self.bottom_stack.value())
        z.stirrup_size, z.stirrup_legs, z.stirrup_spacing = self.stirrup.size(), self.legs.value(), \
            self.spacing.model_value()
        return z

    def set_value(self, z: BeamZone, long_default: str, tie_default: str, spacing_default: float):
        self.top_stack.set_value(z.top_layers() or [z.top], long_default)
        self.bottom_stack.set_value(z.bottom_layers() or [z.bottom], long_default)
        self.stirrup.set_size(z.stirrup_size or tie_default)
        self.legs.setValue(max(2, z.stirrup_legs))
        self.spacing.set_model_value(z.stirrup_spacing or spacing_default)


class BeamScheduleDialog(_ScheduleDialog):
    """(Not on the menus since 2026-12-09: a beam's bars are a property of the beam, span by span -
    :mod:`structstudio.app.beam_rebar_dialog`; kept with the column window's shared base until the
    columns move too.)  The beam rebar sets window: the elevation of a beam
    line with the length each section's bars cover, and a column for each of the sections of the
    typical beam details its beams have (1 midspan of an end span, 2 interior support, 3 midspan
    of an interior span, 4 support next to a cantilever with the cantilever, 5 end support) -
    never more."""

    kind, prefix, _attr = "Beam", BEAM_SET_PREFIX, "beam_reinforcement"

    def __init__(self, doc, parent=None, select: Optional[str] = None):
        super().__init__(doc, parent, select)
        self.setWindowTitle("Beam Rebar Sets")
        _fit_to_screen(self, 1360, 940)

    def _source(self):
        return self.model.design.beam_reinforcement

    def lines(self):
        if getattr(self, "_lines", None) is None:
            self._lines = beam_lines(self.model)
        return self._lines

    def new_mark(self, name):
        return default_set(self.model, "Beam", name)

    def _position_sections(self) -> Dict[str, str]:
        """The section each section card draws: that of the set's own beams at the position (the
        line shown first; several sizes there - the narrowest, which the fit governs)."""
        users = set(self._users(self._current)) if self._current else set()
        if not users:
            return {}
        orig = self.original(self._current)
        key = self.line_box.currentData() if hasattr(self, "line_box") else None
        lines = [ln for ln in self.lines() if users & set(ln.frames)]
        lines.sort(key=lambda ln: ln.frames[0] != key)
        out: Dict[str, List[str]] = {}
        m = self.model
        for ln in lines:
            st = segment_tags(m.frames, ln)
            for p, a, b, k in ln.zones_of(lambda _i: (0.25, 1 / 3)):
                if st[k] != orig:
                    continue
                for f in ln.segment_frames(k):
                    if f in users:
                        out.setdefault(p, []).append(self._section_of(f))
            if out and ln.frames[0] == key:
                break

        def width(sn):
            s = m.frame_sections.get(sn)
            return (s.t2 or s.t3 or 0) if s is not None else 0
        return {p: min(v, key=width) for p, v in out.items()}

    def sections_for(self, name):
        cands = _concrete_sections(self.model, ("Rectangular", "Concrete Tee"))
        return _users_first(self.model, self._users(name), cands, self.kind)

    def build_body(self):
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Beam line shown"))
        self.line_box = QtWidgets.QComboBox()
        top.addWidget(self.line_box, 1)
        top.addSpacing(16)
        top.addWidget(QtWidgets.QLabel("Top bars reach from an end support"))
        self.end_zone = QtWidgets.QComboBox()
        for v, t in END_REACH:
            self.end_zone.addItem(t, v)
        top.addWidget(self.end_zone)
        top.addWidget(QtWidgets.QLabel("  from an interior support"))
        self.support_zone = QtWidgets.QComboBox()
        for v, t in SUPPORT_REACH:
            self.support_zone.addItem(t + " (longer span)", v)
        top.addWidget(self.support_zone)
        self.body.addLayout(top)
        info = QtWidgets.QHBoxLayout()
        self.summary = QtWidgets.QLabel("")
        self.summary.setWordWrap(True)
        info.addWidget(self.summary, 1)
        self.fit_line = QtWidgets.QCheckBox("Fit whole line")
        self.fit_line.setToolTip("Draw the whole beam line in the width of the window (a long line gets small); "
                                 "off: a long line keeps a readable scale and scrolls sideways")
        info.addWidget(self.fit_line)
        self.body.addLayout(info)
        # the section of the set's beams: shown, changed here (on OK - a change of the model), or
        # a new one made here for a size the project lacks
        srow = QtWidgets.QHBoxLayout()
        srow.addWidget(QtWidgets.QLabel("Section of its beams"))
        self.beam_section = QtWidgets.QComboBox()
        self.beam_section.setMinimumWidth(180)
        self.beam_section.setToolTip("The frame section of every beam of this rebar set: another one given here "
                                     "changes the model on OK (the analysis is run again)")
        srow.addWidget(self.beam_section)
        self.new_section_btn = QtWidgets.QPushButton("New Section...")
        self.new_section_btn.setToolTip("Make a frame section the project lacks (starting from the one shown) and "
                                        "give it to the beams of this rebar set")
        srow.addWidget(self.new_section_btn)
        self.beam_section_note = QtWidgets.QLabel("")
        self.beam_section_note.setWordWrap(True)
        srow.addWidget(self.beam_section_note, 1)
        self.body.addLayout(srow)
        self.beam_section.activated.connect(self._beam_section_chosen)
        self.new_section_btn.clicked.connect(self._beam_new_section)
        corners = QtWidgets.QHBoxLayout()
        corners.addWidget(QtWidgets.QLabel("Corner bars, the same along the whole set (they hold the stirrups):"
                                           "   top 2 ×"))
        self.corner_top = SizeBox(self.model, self.k, self.ulen)
        self.corner_bottom = SizeBox(self.model, self.k, self.ulen)
        corners.addWidget(self.corner_top)
        corners.addWidget(QtWidgets.QLabel("   bottom 2 ×"))
        corners.addWidget(self.corner_bottom)
        corners.addStretch(1)
        self.body.addLayout(corners)
        self.corner_top.currentIndexChanged.connect(self._corners_changed)
        self.corner_bottom.currentIndexChanged.connect(self._corners_changed)
        self.elev = BeamElevationView()
        self.elev_scroll = _ElevationScroll(self.elev)
        self.body.addWidget(self.elev_scroll)
        self.fit_line.toggled.connect(self._fit_toggled)
        # the sections side by side, scrolling when they are many (sizes with sections of their
        # own) or tall (many layers): each keeps a readable width
        panel_host = QtWidgets.QWidget()
        self.panel_row = QtWidgets.QHBoxLayout(panel_host)
        self.panel_row.setContentsMargins(0, 0, 0, 0)
        self.panel_scroll = QtWidgets.QScrollArea()
        self.panel_scroll.setWidgetResizable(True)
        self.panel_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.panel_scroll.setMinimumHeight(220)
        self.panel_scroll.setWidget(panel_host)
        self.panels: Dict[str, PositionPanel] = {}
        self.keyinfo: Dict[str, tuple] = {}  # key -> (position, section or None, number)
        self._make_panels([])  # (made for the set shown)
        self.body.addWidget(self.panel_scroll, 1)
        self.absent = QtWidgets.QLabel("")
        self.absent.setWordWrap(True)
        self.body.addWidget(self.absent)
        self.fit_note = QtWidgets.QLabel("")
        self.fit_note.setWordWrap(True)
        self.fit_note.setStyleSheet("color: #c0392b")
        self.body.addWidget(self.fit_note)
        self.shown = []
        for cb in (self.end_zone, self.support_zone, self.line_box):
            cb.currentIndexChanged.connect(self.redraw)
        self.tie_mat.currentIndexChanged.connect(self.redraw)

    def set_editable(self, on):
        super().set_editable(on)
        for w in [getattr(self, n, None) for n in ("line_box", "end_zone", "support_zone", "beam_section",
                                                   "new_section_btn")] + \
                list(getattr(self, "panels", {}).values()):
            if w is not None:
                w.setEnabled(on)

    def enable_bars(self, on):
        for w in [self.end_zone, self.support_zone, self.corner_top, self.corner_bottom] + list(self.panels.values()):
            w.setEnabled(on)

    def _make_panels(self, keys, groups=None):
        """The sections: ``keys`` [(key, position, None)] - one per position the set's beams
        have, numbered as the typical beam details (1-5), never more.  The cards of the
        sections kept are reused (a set switched to opens at once)."""
        info = {k: (p_, s_, POSITION_NUMBER[p_]) for k, p_, s_ in keys}
        groups = [[k] for k, _p, _s in keys]
        if groups == getattr(self, "groups", None) and info == self.keyinfo:
            return
        old = dict(getattr(self, "cards", {}))
        for k, pn in old.items():
            self.panel_row.removeWidget(pn)
            if k not in info:
                pn.setParent(None)
                pn.deleteLater()
        self.panels, self.cards, self.keyinfo, self.groups = {}, {}, info, groups
        self.lead_of = {k: k for k in info}
        for k, pos, _sec in keys:
            pn = old.get(k)
            if pn is None:
                pn = PositionPanel(pos, self, key=k)
                pn.setMinimumWidth(300)
                pn.changed.connect(self.redraw)
                pn.copy_from.activated.connect(lambda idx, kk=k: self._copy_chosen(kk, idx))
            self.cards[k] = pn
            self.panels[k] = pn
            self.panel_row.addWidget(pn, 1)
            pn.show()
        for pn in self.cards.values():
            pn.view.group = [q.view for q in self.cards.values()]

    def _fill_cards(self, values: dict):
        """The cards' bars from ``values`` {key: BeamZone} and their "same as" choices."""
        for lead, pn in self.cards.items():
            pos, sec, num = self.keyinfo[lead]
            z = values.get(lead) or BeamZone()
            pn.set_value(z, self._long_default, self._tie_default, self._sp_default)
            pn.top_stack.set_corner(self.corner_top.size())
            pn.bottom_stack.set_corner(self.corner_bottom.size())
            pn.copy_from.blockSignals(True)
            pn.copy_from.clear()
            pn.copy_from.addItem("Same bars as section ...", None)
            for other in self.cards:
                if other == lead:
                    continue
                qp, _qs, qn = self.keyinfo[other]
                pn.copy_from.addItem(f"Same bars as section {qn}  ({POSITION_TITLES[qp]})", ("copy", other))
            pn.copy_from.setEnabled(pn.copy_from.count() > 1)
            pn.copy_from.blockSignals(False)

    def _values(self) -> dict:
        return {k: self.panels[k].value() for k in self.shown}

    def merge(self, key: str, into: str):
        """Section ``key`` takes every value of section ``into`` (the two stay two sections: a
        change to one later is its own)."""
        if key == into or key not in self.cards or into not in self.cards:
            return
        src = self.cards[into].value()
        pn = self.cards[key]
        self._loading = True
        try:
            pn.set_value(copy.deepcopy(src), self._long_default, self._tie_default, self._sp_default)
            pn.top_stack.set_corner(self.corner_top.size())
            pn.bottom_stack.set_corner(self.corner_bottom.size())
        finally:
            self._loading = False
        self._mode_changed()
        self.redraw()

    def _corners_changed(self, *_):
        """Every section's 1st layers take the set's corner bars."""
        for pn in self.panels.values():
            pn.top_stack.set_corner(self.corner_top.size())
            pn.bottom_stack.set_corner(self.corner_bottom.size())
        self.redraw()

    def _fit_toggled(self, on):
        self.elev.fit = bool(on)
        self.elev_scroll.update_width()

    def _mark_lines(self, name):
        users = set(self._users(name))
        return [ln for ln in self.lines() if users & set(ln.frames)] if users else []

    def _len_text(self, v: float) -> str:
        """A length of the model shown in the display units."""
        return f"{float(format(v * self.du.factor(None, 'length'), '.3g')):g}"

    def show_mark(self, r: BeamReinforcement):
        lines = self._mark_lines(r.name)
        orig = self.original(r.name)
        frames = self.model.frames
        ul = self.du.label(None, "length")
        self.line_box.blockSignals(True)
        self.line_box.clear()
        all_spans, all_secs = [], set()
        for ln in lines:
            t = ln.frames[0] if len(ln.frames) == 1 else f"{ln.frames[0]} ... {ln.frames[-1]}"
            st = segment_tags(frames, ln)
            mine = [i for i in range(len(ln.segments)) if st[i] == orig]
            spans = [ln.segments[i].length for i in mine if ln.segments[i].kind == "span"]
            ns_all = sum(1 for g in ln.segments if g.kind == "span")
            nc = sum(1 for i in mine if ln.segments[i].kind == "cantilever")
            what = f"{len(spans)} span{'s' if len(spans) != 1 else ''}"
            if len(mine) < len(ln.segments):
                what = f"{len(spans)} of {ns_all} spans"
            if nc:
                what += f" + {nc} cantilever{'s' if nc > 1 else ''}"
            if spans:
                lo, hi = min(spans), max(spans)
                what += f", L {self._len_text(lo)}" + (f"-{self._len_text(hi)}" if hi - lo > 1e-9 else "") + f" {ul}"
            secs = sorted({self._section_of(f) for i in mine for f in ln.segment_frames(i)}, key=_natural)
            what += (", " + ", ".join(secs)) if secs else ""
            self.line_box.addItem(f"{t}  ({ln.story or ''}: {what})", ln.frames[0])
            all_spans += spans
            all_secs |= set(secs)
        if not lines:
            self.line_box.addItem("a typical line (the rebar set has no place yet)", "")
        self.line_box.blockSignals(False)
        notes, warn = [], False
        if lines:
            txt = f"{len(lines)} beam line{'s' if len(lines) != 1 else ''}, {len(all_spans)} span" + \
                  ("s" if len(all_spans) != 1 else "")
            if all_spans:
                lo, hi = min(all_spans), max(all_spans)
                txt += f" of {self._len_text(lo)}" + (f" to {self._len_text(hi)}" if hi - lo > 1e-9 else "") + f" {ul}"
                if lo > 0 and hi / lo > SPAN_RATIO_NOTE + 1e-9:
                    txt += f" - the longest is {hi / lo:.2g} times the shortest: the same bars in each"
                    warn = True
            notes.append(txt)
            if len(all_secs) > 1:
                notes.append(f"{len(all_secs)} section sizes ({', '.join(sorted(all_secs, key=_natural))}): "
                             f"the same bars in each - the bars are checked in every size")
        self.summary.setText("This rebar set: " + "; ".join(notes) + "." if notes else "")
        self.summary.setStyleSheet("color: #b9770e" if warn else "")
        self._tag_sections = sorted(all_secs, key=_natural)
        # only the sections the beams of the set have (all five while it has no place); over
        # spans of several sizes each size its own sections
        keys = set_zone_keys(self.model, lines, orig) if lines else []
        if not keys:
            keys = [(p, p, None) for p in BEAM_POSITIONS]
        self._keys = keys
        self.keyed = False  # (sections 1-5 only: one for all the sizes of the set)
        self.section_box.setEnabled(True)
        self.section_box.setToolTip("The section the columns below are drawn in")
        self.shown = [k for k, _p, _s in keys]
        self._long_default = _first(self.model, "DB16", "#5", "H16", "D16")
        self._tie_default = _first(self.model, "RB9", "DB10", "#3", "H10")
        self._sp_default = 0.15 / self.model.units.factor("length")
        rc = copy.deepcopy(r)  # (the 1st layers as the set's corner bars - kept when OK)
        apply_corners(rc)
        for box, size in ((self.corner_top, rc.corner_top or self._long_default),
                          (self.corner_bottom, rc.corner_bottom or self._long_default)):
            box.blockSignals(True)
            box.set_size(size)
            box.blockSignals(False)
        # the positions with the same size and bars are one section (cut once, as in the drawings)
        values = {k: zone_for(rc, pos, sec) or BeamZone() for k, pos, sec in keys}
        self._make_panels(keys)
        self._fill_cards(values)
        have = {self.keyinfo[k][0] for k in self.shown}
        missing = [POSITION_TITLES[p] for p in BEAM_POSITIONS if p not in have]
        self.absent.setText("The beams of this rebar set have no " + ", ".join(m.lower() for m in missing) +
                            ": those sections are not asked." if missing else "")
        for box, v in ((self.end_zone, r.end_zone), (self.support_zone, r.support_zone)):
            i = min(range(box.count()), key=lambda j: abs(box.itemData(j) - v))
            box.setCurrentIndex(i)
        self._fill_beam_section(r.name)

    def _fill_beam_section(self, name: str):
        """The section of the set's beams (as edited here): one - shown and changeable; several -
        named, one may be given to all; no beam yet - nothing to change."""
        users = self._users(name)
        now = sorted({self._section_of(u) for u in users}, key=_natural)
        cb = self.beam_section
        cb.blockSignals(True)
        cb.clear()
        if len(now) > 1:
            cb.addItem(f"(several: {', '.join(now)})", None)
        for sn in sorted(set(self.sections_for(name)) | set(now), key=_natural):
            cb.addItem(sn, sn)
        if len(now) == 1:
            cb.setCurrentIndex(cb.findData(now[0]))
        cb.blockSignals(False)
        on = bool(users) and self.lock.isEnabled()
        cb.setEnabled(on)
        self.new_section_btn.setEnabled(on)
        changed = [u for u in users if u in self.section_changes]
        if not users:
            note = "the rebar set has no beam yet: its section is that of the beams it is given to"
        elif changed:
            was = sorted({self.model.frames[u].section for u in changed}, key=_natural)
            note = (f"changed here from {', '.join(was)} ({len(changed)} beam(s)): on OK the model changes and "
                    f"the analysis is run again")
        else:
            note = f"{len(users)} beam(s) now" + (" - choosing one gives it to all of them" if len(now) > 1 else "")
        self.beam_section_note.setText(note)
        self.beam_section_note.setStyleSheet("color: #b9770e" if changed else "")

    def _beam_section_chosen(self, _i=None):
        sec = self.beam_section.currentData()
        if not sec or self._current is None:
            return
        self._give_beam_section(sec)

    def _give_beam_section(self, sec: str):
        """Every beam of the set shown gets frame section ``sec`` (on OK); the window redrawn."""
        if self._current is None or sec not in self.model.frame_sections or not self._commit_form():
            return
        for u in self._users(self._current):
            if sec == self.model.frames[u].section:
                self.section_changes.pop(u, None)
            else:
                self.section_changes[u] = sec
        name, self._current = self._current, None
        self._select(name)

    def _beam_new_section(self):
        users = self._users(self._current) if self._current else []
        base = self.beam_section.currentData() or (self._section_of(users[0]) if users else None)
        key = "Concrete Tee" if getattr(self.model.frame_sections.get(base), "shape", "") == "Concrete Tee" \
            else "Rectangular"
        sec = self._new_section(base, key)
        if sec:
            self._give_beam_section(sec)

    def _copy_chosen(self, lead, index):
        pn = self.cards.get(lead)
        if pn is None:
            return
        what = pn.copy_from.itemData(index)
        pn.copy_from.setCurrentIndex(0)
        if what:
            QtCore.QTimer.singleShot(0, lambda: self.merge(lead, what[1]))  # (cards are rebuilt: after the click)

    def copy_section(self, p, src):
        """Section ``p`` takes every value of section ``src``."""
        self.merge(p, src)

    def _shape(self, section: str = None):
        s = self.model.frame_sections.get(section or self.section_box.currentText())
        if s is None or not s.t3:
            return None
        L = self.model.units.factor("length")
        if s.shape == "Concrete Tee" and s.tw:
            return {"b": s.tw * L, "h": s.t3 * L, "bf": (s.t2 or s.tw) * L, "tf": (s.tf or 0) * L}
        return {"b": (s.t2 or 0) * L, "h": s.t3 * L}

    def redraw(self, *_):
        if self._loading or not hasattr(self, "panels"):
            return
        L = self.model.units.factor("length")
        kl, ul = self.du.factor(None, "length"), self.du.label(None, "length")
        key = self.line_box.currentData()
        line = next((ln for ln in self.lines() if ln.frames[0] == key), None) if key else None
        cap = "" if line is not None else "A typical line - the rebar set has no place yet; the reaches are those chosen"
        shape = self._shape()
        if line is None:
            line, kl_draw, to_m = typical_line(), 1.0 / L * kl, 1.0  # (drawn in metres)
        else:
            kl_draw, to_m = kl, L
        geom = self._geometry(line, shape, to_m, typical=key == "" or key is None)
        self.elev.set_data(line, self.end_zone.currentData() or 0.25, self.support_zone.currentData() or 1 / 3,
                           kl_draw, ul, cap, geom, to_m)
        self.elev_scroll.update_width()
        self._show_fit()
        cover = self.cover.model_value() * L
        sizes = self.model.rebar_sizes
        km = self.k / L  # m -> shown
        pos_secs = self._position_sections()
        for key, pn in self.cards.items():
            pos, sec, _num = self.keyinfo[key]
            sec = sec or pos_secs.get(pos)  # (the members' own section at the position)
            z = pn.value()
            tie = sizes.get(z.stirrup_size)

            def dia(b):
                return sizes[b.size].diameter * L if b.size in sizes else 0.0
            def dmap(size):
                return sizes[size].diameter * L if size in sizes else 0.0
            layers = [((side if i == 0 else f"{side}{i + 1}"), b.total(), max(b.diameters(dmap) or [0.0]),
                       b.diameters(dmap))
                      for side, lst in (("top", z.top_layers()), ("bottom", z.bottom_layers()))
                      for i, b in enumerate(lst)]
            shp = self._shape(sec) if sec else shape
            td = tie.diameter * L if tie else 0.0
            pn.view.agg = self.aggregate.model_value() * L
            pn.view.set_data(shp, layers, cover, td, km, self.ulen, POSITION_COLORS[pos], z.stirrup_legs)
            if shp:  # how many layers fit this depth, each side with the other side's layers
                tl = [max(b.diameters(dmap)) for b in z.top_layers() if b.total()]
                bl = [max(b.diameters(dmap)) for b in z.bottom_layers() if b.total()]
                # (the layers as they are, each its own size, and more of the smallest: a mix that
                # fits is never barred - the depth check's own count)
                pn.top_stack.set_limit(max_layers(shp["h"], cover, td, tl or [0.02], bl))
                pn.bottom_stack.set_limit(max_layers(shp["h"], cover, td, bl or [0.02], tl))
        self._show_laps()

    def _show_fit(self):
        """Where the bars do not fit, in every section the beams of the tag have (not only the
        one shown)."""
        if self._current is None:
            self.fit_note.setText("")
            return
        r = copy.deepcopy(self.table[self._current])
        r.cover = self.cover.model_value()
        r.zones = {p: pn.value() for p, pn in self.cards.items()}  # (a section once, whatever positions share it)
        secs = list(getattr(self, "_tag_sections", []) or [])
        shown = self.section_box.currentText()
        if shown in self.model.frame_sections and shown not in secs:
            secs.append(shown)
        probs = fit_problems(self.model, r, secs, list(self.cards))
        self.fit_note.setText(("The bars do not fit in " + "; ".join(probs[:4]) +
                               (f"; and {len(probs) - 4} more" if len(probs) > 4 else "")) if probs else "")

    def _other_tag(self, tag):
        """The schedule entry of a tag of the model (by its name in the model) as edited here."""
        if not tag:
            return None
        return self.table.get(self.renamed.get(tag, tag))

    def _geometry(self, line, shape, to_m, typical=False) -> dict:
        """What the elevation draws to scale: the depth of each span, the width of each support
        along the line, the bars of each part with the tag of its span (metres)."""
        import math
        m = self.model
        L = m.units.factor("length")
        depth = (shape or {}).get("h", 0.6)
        depths = []
        if not typical:
            for f in line.frames:
                sec = m.frame_sections.get(self._section_of(f)) if f in m.frames else None
                d = sec.t3 * L if sec is not None and sec.t3 else depth
                a, b = line.frame_stations(f)
                depths.append((a, b, d))
        sups = support_geometry(m, line)
        zones = {p: self.panels[p].value() for p in self.shown}
        diam = {n: rs.diameter * L for n, rs in m.rebar_sizes.items()}
        # the tag of each span: this tag (as edited), another one (as kept) or none
        orig = self.original(self._current) if self._current else None
        st = [orig] * len(line.segments) if typical else segment_tags(m.frames, line)
        cur = (self.end_zone.currentData() or 0.25, self.support_zone.currentData() or 1 / 3)

        def ratios(i):
            if st[i] == orig:
                return cur
            o = self._other_tag(st[i])
            return (o.end_zone, o.support_zone) if o is not None else (0.25, 1 / 3)
        parts = []
        keyed = getattr(self, "keyed", False)
        for pos, a, b, i in line.zones_of(ratios):
            sec = None if typical else section_at(m, line, (a + b) / 2)
            if st[i] == orig:
                key = zone_key(pos, sec) if keyed else pos
                z = copy.deepcopy(zones.get(key) or zones.get(pos))
                num = self.keyinfo.get(key, (pos, None, POSITION_NUMBER[pos]))[2]
                lead_pos = self.keyinfo.get(self.lead_of.get(key, key), (pos,))[0]
            else:
                o = self._other_tag(st[i])
                zz = zone_for(o, pos, sec) if o is not None else None
                z = copy.deepcopy(zz) if zz is not None else None
                num, lead_pos = POSITION_NUMBER[pos], pos
            parts.append((pos, a, b, z, st[i], st[i] == orig, num, lead_pos))
        span_tags = [(g.start, g.end, self.renamed.get(st[i], st[i]) if st[i] else None, st[i] == orig)
                     for i, g in enumerate(line.segments)]
        # the cover of each part's own set (the set open: as edited; the others: as kept)
        covers = []
        for pos, a, b, z, tag, mine, _n, _l in parts:
            if mine:
                covers.append(self.cover.model_value() * L)
            else:
                o = self._other_tag(tag) if tag else None
                covers.append(o.cover * L if o is not None and o.cover else self.cover.model_value() * L)
        # (the zone spacings are in model units: the view multiplies by to_m)
        if to_m != L:
            for part in parts:
                if part[3] is not None:
                    part[3].stirrup_spacing = part[3].stirrup_spacing * L / to_m
        return {"depth": depth, "depths": depths, "supports": sups, "parts": parts, "span_tags": span_tags,
                "diam": diam, "cover": self.cover.model_value() * L, "covers": covers}

    def read_mark(self, r: BeamReinforcement):
        self._read_common(r)
        # (the sections not shown are kept - but not a position's of one size once its sizes have
        # sections of their own, nor the sizes' ones once it is of one size)
        placed = bool(self._mark_lines(r.name))
        zones = {}
        for k_, z in r.zones.items():
            if k_ in self.shown:
                continue
            pos_, sec_ = split_key(k_)
            if placed and getattr(self, "keyed", False) and sec_ is None and \
                    any(self.keyinfo[k][0] == pos_ for k in self.shown):
                continue
            if placed and not getattr(self, "keyed", False) and sec_ is not None:
                continue
            zones[k_] = z
        for p in self.shown:
            pn = self.panels[p]
            z = pn.value()
            for side, lst in (("top", pn.top_stack.value()), ("bottom", pn.bottom_stack.value())):
                for i in range(1, len(lst)):
                    if lst[i].total() and not lst[i - 1].total():
                        raise ValueError(f"{POSITION_TITLES[self.keyinfo[p][0]]}: a {_ordinal(i + 1)} layer of {side} "
                                         f"bars without a {_ordinal(i)} layer")
            if not z.stirrup_size:
                raise ValueError("define the bar sizes first (Define > Reinforcing Bar Sizes)")
            zones[p] = z
        r.zones = zones
        r.end_zone = float(self.end_zone.currentData())
        r.support_zone = float(self.support_zone.currentData())
        r.corner_top, r.corner_bottom = self.corner_top.size(), self.corner_bottom.size()
        apply_corners(r)  # (the sections not shown too)


# ----------------------------------------------------------------------------- columns
class ColumnScheduleDialog(_ScheduleDialog):
    """Design > Concrete Frame Design > Column Reinforcement Schedule: the bars and ties of
    each column mark, with its cross-section."""

    kind, prefix, _attr = "Column", COLUMN_SET_PREFIX, "column_reinforcement"

    def __init__(self, doc, parent=None, select: Optional[str] = None):
        self._stack_frame: Optional[str] = None  # the storey picked in the column stack
        super().__init__(doc, parent, select)
        self.setWindowTitle("Column Rebar Sets")
        _fit_to_screen(self, 1360, 900)

    def _source(self):
        return self.model.design.column_reinforcement

    def new_mark(self, name):
        return default_set(self.model, "Column", name)

    def sections_for(self, name):
        cands = _concrete_sections(self.model, ("Rectangular", "Circular"))
        return _users_first(self.model, self._users(name), cands, self.kind)

    def build_body(self):
        m, k, u = self.model, self.k, self.ulen
        row = QtWidgets.QHBoxLayout()
        # the whole column, base to top: each storey's size and set; a storey picked can take
        # another size, bars of its own, or the set of the storey below / above
        sbox = QtWidgets.QGroupBox("Column stack, base to top")
        sl = QtWidgets.QVBoxLayout(sbox)
        self.stack_view = ColumnStackView()
        self.stack_scroll = QtWidgets.QScrollArea()
        self.stack_scroll.setWidgetResizable(True)
        self.stack_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.stack_scroll.setWidget(self.stack_view)
        self.stack_scroll.setMinimumHeight(300)
        sl.addWidget(self.stack_scroll, 1)
        self.storey_label = QtWidgets.QLabel("")
        self.storey_label.setWordWrap(True)
        f = self.storey_label.font()
        f.setBold(True)
        self.storey_label.setFont(f)
        sl.addWidget(self.storey_label)
        sf = QtWidgets.QFormLayout()
        self.storey_section = QtWidgets.QComboBox()
        self.storey_section.setToolTip("The column size of this storey (a change of the model: the analysis is "
                                       "run again)")
        self.storey_set = QtWidgets.QComboBox()
        self.storey_set.setToolTip("The rebar set of this storey: its own (a new set, starting from the bars "
                                   "shown), the set of the storey below or above, or none (to be designed)")
        srow = QtWidgets.QHBoxLayout()
        srow.addWidget(self.storey_section, 1)
        self.new_section_btn = QtWidgets.QPushButton("New Section...")
        self.new_section_btn.setToolTip("Make a column section the project lacks (starting from this storey's) and "
                                        "give it to this storey")
        srow.addWidget(self.new_section_btn)
        sf.addRow("Section", srow)
        sf.addRow("Rebar set", self.storey_set)
        sl.addLayout(sf)
        self.stack_note = QtWidgets.QLabel("")
        self.stack_note.setWordWrap(True)
        self.stack_note.setStyleSheet("color: #b9770e")
        sl.addWidget(self.stack_note)
        row.addWidget(sbox, 1)
        self.stack_view.picked.connect(self._storey_picked)
        self.storey_section.activated.connect(self._storey_section_chosen)
        self.new_section_btn.clicked.connect(self._storey_new_section)
        self.storey_set.activated.connect(self._storey_set_chosen)
        left = QtWidgets.QVBoxLayout()
        box = QtWidgets.QGroupBox("Longitudinal bars")
        fl = QtWidgets.QFormLayout(box)
        self.bar_size = SizeBox(m, k, u)
        self.bars_2 = CountBox()
        self.bars_3 = CountBox()
        for sp in (self.bars_2, self.bars_3):
            sp.setRange(2, 20)
        self.bars_total = CountBox()
        self.bars_total.setRange(4, 60)
        fl.addRow("Bar size", self.bar_size)
        fl.addRow("Rectangular: bars on each face along local 2", self.bars_2)
        fl.addRow("Rectangular: bars on each face along local 3", self.bars_3)
        fl.addRow("Circular: bars around", self.bars_total)
        self.total = QtWidgets.QLabel("")
        fl.addRow("Bars in all (rectangular)", self.total)
        left.addWidget(box)
        tb = QtWidgets.QGroupBox("Ties")
        tl = QtWidgets.QFormLayout(tb)
        self.tie_size = SizeBox(m, k, u)
        self.legs_2 = CountBox()
        self.legs_3 = CountBox()
        for sp in (self.legs_2, self.legs_3):
            sp.setRange(2, 12)
        self.tie_spacing = LengthBox(m, k, u, 0.05, 0.40, 0.025)
        self.closer = QtWidgets.QCheckBox("Closer spacing at the ends")
        self.tie_spacing_end = LengthBox(m, k, u, 0.05, 0.40, 0.025)
        self.end_length = LengthBox(m, k, u, 0.10, 3.0, 0.05)
        tl.addRow("Tie size", self.tie_size)
        tl.addRow("Legs along local 2", self.legs_2)
        tl.addRow("Legs along local 3", self.legs_3)
        tl.addRow("Spacing", self.tie_spacing)
        tl.addRow(self.closer)
        tl.addRow("  spacing at the ends", self.tie_spacing_end)
        tl.addRow("  over a length at each end", self.end_length)
        left.addWidget(tb)
        left.addStretch(1)
        row.addLayout(left, 1)
        self.view = ColumnSectionView()
        row.addWidget(self.view, 1)
        row.setStretch(0, 5)
        row.setStretch(1, 4)
        row.setStretch(2, 4)
        self.body.addLayout(row, 1)
        for sp in (self.bars_2, self.bars_3, self.bars_total, self.legs_2, self.legs_3):
            sp.valueChanged.connect(self.redraw)
        for cb in (self.bar_size, self.tie_size):
            cb.currentIndexChanged.connect(self.redraw)
        self.closer.toggled.connect(self._closer)

    def _closer(self, on):
        self.tie_spacing_end.setEnabled(on and self.closer.isEnabled())
        self.end_length.setEnabled(on and self.closer.isEnabled())

    def set_editable(self, on):
        super().set_editable(on)
        for name in ("bar_size", "tie_size", "bars_2", "bars_3", "bars_total", "legs_2", "legs_3", "tie_spacing",
                     "closer", "view"):
            w = getattr(self, name, None)
            if w is not None:
                w.setEnabled(on)
        if hasattr(self, "closer"):
            self._closer(self.closer.isChecked())

    def enable_bars(self, on):
        for name in ("bar_size", "tie_size", "bars_2", "bars_3", "bars_total", "legs_2", "legs_3", "tie_spacing",
                     "closer"):
            getattr(self, name).setEnabled(on)
        self._closer(self.closer.isChecked())
        self.redraw()

    def show_mark(self, r: ColumnReinforcement):
        self.bar_size.set_size(r.bar_size)
        self.tie_size.set_size(r.tie_size)
        self.bars_2.setValue(max(2, r.bars_2 or 2))
        self.bars_3.setValue(max(2, r.bars_3 or 2))
        self.bars_total.setValue(max(4, r.bars_total or 4))
        self.legs_2.setValue(max(2, r.tie_legs_2))
        self.legs_3.setValue(max(2, r.tie_legs_3))
        L = self.model.units.factor("length")
        self.tie_spacing.set_model_value(r.tie_spacing or 0.15 / L)
        self.closer.setChecked(bool(r.tie_spacing_end))
        self.tie_spacing_end.set_model_value(r.tie_spacing_end or 0.10 / L)
        self.end_length.set_model_value(r.end_length or 0.5 / L)
        self._closer(self.closer.isChecked())

    def redraw(self, *_):
        if self._loading or not hasattr(self, "view"):
            return
        self.total.setText(str(2 * self.bars_2.value() + 2 * self.bars_3.value() - 4))
        L = self.model.units.factor("length")
        s = self.model.frame_sections.get(self.section_box.currentText())
        shape = None
        if s is not None and s.t3:
            shape = {"d": s.t3 * L} if is_round(s) else {"b": (s.t2 or 0) * L, "h": s.t3 * L}
        circular = shape is not None and "d" in shape
        if self.bars_2.isEnabled() or self.bars_total.isEnabled():  # (only the fields of the shape shown)
            for w in (self.bars_2, self.bars_3, self.legs_2, self.legs_3):
                w.setEnabled(not circular)
            self.bars_total.setEnabled(circular or shape is None)
        sizes = self.model.rebar_sizes
        db = sizes[self.bar_size.size()].diameter * L if self.bar_size.size() in sizes else 0.0
        td = sizes[self.tie_size.size()].diameter * L if self.tie_size.size() in sizes else 0.0
        self.view.agg = self.aggregate.model_value() * L
        self.view.set_data(shape, self.bars_2.value(), self.bars_3.value(), self.bars_total.value(), db, td,
                           self.cover.model_value() * L, self.legs_2.value(), self.legs_3.value(), self.k / L, self.ulen)
        self._draw_stack()
        self._show_laps()

    # --- the column stack ------------------------------------------------------------
    def _stack(self) -> List[str]:
        """The stack shown: the one through the storey picked, else through the set's columns."""
        users = self._users(self._current) if self._current else []
        pick = self._stack_frame if self._stack_frame in self.model.frames else None
        through = [pick] if pick else users
        if not through:
            return []
        stacks = column_stacks(self.model, through)
        if not stacks:
            return [n for n in through if n in self.model.frames]
        if pick:
            return next((g for g in stacks if pick in g), stacks[0])
        return max(stacks, key=lambda g: len(set(g) & set(users)))

    def _storey_data(self, stack: List[str]) -> List[dict]:
        m = self.model
        L = m.units.factor("length")
        sizes = m.rebar_sizes
        out, colors = [], {}
        live = copy.deepcopy(self.table[self._current]) if self._current in self.table else None
        if live is not None:  # (the bars as being edited)
            try:
                self.read_mark(live)
            except ValueError:
                live = self.table[self._current]
        for n in stack:
            fr = m.frames[n]
            a, b = m.points[fr.point_i], m.points[fr.point_j]
            z0, z1 = sorted((a.z * L, b.z * L))
            secname = self._section_of(n)
            sec = m.frame_sections.get(secname)
            circ = sec is not None and is_round(sec)
            width = ((sec.t3 if circ else (sec.t2 or sec.t3)) * L) if sec is not None and sec.t3 else 0.4
            setname = self.set_of(n)
            r = live if setname == self._current and live is not None else self.table.get(setname) if setname else None
            if setname and setname not in colors:
                colors[setname] = STACK_COLORS[len(colors) % len(STACK_COLORS)]
            bars = ties = ""
            db = sp = se = le = td = 0.0
            if r is not None:
                nb = r.bars_total if circ else r.bar_count()
                bars = f"{nb}-{r.bar_size}" + ("" if r.locked else "  (unlocked: kept aside)")
                db = sizes[r.bar_size].diameter * L if r.bar_size in sizes else 0.02
                td = sizes[r.tie_size].diameter * L if r.tie_size in sizes else 0.0
                sp, se, le = r.tie_spacing * L, r.tie_spacing_end * L, r.end_length * L
                kk = self.k / L  # (m -> the section units shown)
                ties = f"ties {r.tie_size} @ {_num(sp * kk)}" + (f", ends @ {_num(se * kk)}" if se else "") + \
                    f" {self.ulen}"
            out.append({"frame": n, "story": fr.story, "z0": z0, "z1": z1, "width": width, "section": secname,
                        "set": setname or "", "label": r.label if r is not None else "", "bars": bars, "ties": ties,
                        "mine": bool(setname) and setname == self._current,
                        "color": colors.get(setname, "#7f8c8d"), "db": db,
                        "cover": (r.cover if r is not None else 0.04 / L) * L, "tie_sp": sp, "tie_sp_end": se,
                        "end_len": le, "tie_d": td})
        return out

    def _draw_stack(self):
        if not hasattr(self, "stack_view"):
            return
        stack = self._stack() if self._current else []
        self._stack_frames = stack
        data = self._storey_data(stack) if stack else []
        if self._stack_frame not in stack:
            mine = [i for i, d in enumerate(data) if d["mine"]]
            self._stack_frame = stack[mine[0]] if mine else (stack[0] if stack else None)
        cur = stack.index(self._stack_frame) if self._stack_frame in stack else -1
        L = self.model.units.factor("length")
        self.stack_view.set_data(data, cur, self.du.label(None, "length"), self.du.factor(None, "length") / L)
        self._fill_storey(data, cur)

    def _fill_storey(self, data, cur):
        on = 0 <= cur < len(data) and self.lock.isEnabled()
        for w in (self.storey_section, self.storey_set, self.new_section_btn):
            w.setEnabled(on)
        self.storey_section.blockSignals(True)
        self.storey_set.blockSignals(True)
        self.storey_section.clear()
        self.storey_set.clear()
        if not (0 <= cur < len(data)):
            self.storey_label.setText("" if self._current is None else "No column of this set yet")
            self.storey_section.blockSignals(False)
            self.storey_set.blockSignals(False)
            return
        d = data[cur]
        was = self.model.frames[d["frame"]].section if d["frame"] in self.model.frames else d["section"]
        self.storey_label.setText(f"Storey {d['story'] or '?'}: column {d['frame']}, section {d['section']}" +
                                  (f" (changed here from {was})" if d["section"] != was else ""))
        cands = _concrete_sections(self.model, ("Rectangular", "Circular"))
        for sname in sorted(set(cands) | {d["section"]}, key=_natural):
            self.storey_section.addItem(sname)
        self.storey_section.setCurrentText(d["section"])
        own = d["set"]
        self.storey_set.addItem(f"{own} (as now)" if own else NONE_MARK + " (as now)", ("keep", own))
        for j, word in ((cur - 1, "below"), (cur + 1, "above")):
            if 0 <= j < len(data) and data[j]["set"] and data[j]["set"] != own:
                self.storey_set.addItem(f"{data[j]['set']} - the set of the storey {word}", ("set", data[j]["set"]))
        self.storey_set.addItem("A set of its own (starting from these bars)", ("new", ""))
        if own:
            self.storey_set.addItem(NONE_MARK, ("none", ""))
        self.storey_section.blockSignals(False)
        self.storey_set.blockSignals(False)
        notes = []
        if self.section_changes:
            notes.append(f"{len(self.section_changes)} column size(s) changed here: on OK the model changes and the "
                         "analysis is run again")
        self.stack_note.setText("; ".join(notes))

    def _storey_picked(self, i: int):
        stack = getattr(self, "_stack_frames", [])
        if not (0 <= i < len(stack)):
            return
        self._stack_frame = stack[i]
        name = self.set_of(stack[i])
        if name and name != self._current:  # (another set's storey: that set shown)
            self._select_in_list(name)
        sec = self._section_of(stack[i])  # (its section drawn, when the set's)
        if self.section_box.findText(sec) >= 0:
            self.section_box.setCurrentText(sec)
        self._draw_stack()

    def _select_in_list(self, name: str):
        lst = self.marks.list
        for j in range(lst.count()):
            if lst.item(j).data(QtCore.Qt.UserRole) == name:
                lst.setCurrentRow(j)
                return

    def _storey_section_chosen(self, _i=None):
        n = self._stack_frame
        if not n or n not in self.model.frames:
            return
        sec = self.storey_section.currentText()
        if sec == self.model.frames[n].section:
            self.section_changes.pop(n, None)
        else:
            self.section_changes[n] = sec
        if self.section_box.findText(sec) < 0:
            self.section_box.addItem(sec)
        self.section_box.setCurrentText(sec)  # (the section drawn: the storey's new size)
        self.redraw()

    def _storey_new_section(self):
        n = getattr(self, "_stack_frame", None)
        if not n or n not in self.model.frames:
            return
        base = self._section_of(n)
        key = "Circular" if is_round(self.model.frame_sections.get(base)) else "Rectangular"
        sec = self._new_section(base, key)
        if not sec:
            return
        if self.storey_section.findText(sec) < 0:
            self.storey_section.addItem(sec)
        self.storey_section.setCurrentText(sec)
        self._storey_section_chosen()

    def _storey_set_chosen(self, _i=None):
        n = self._stack_frame
        what = self.storey_set.currentData()
        if not n or not what or what[0] == "keep" or not self._commit_form():
            return
        kind, name = what
        if kind == "new":
            src = self.table.get(self.set_of(n) or self._current)
            name = free_mark(self.table, self.prefix)
            r = copy.deepcopy(src) if src is not None else self.new_mark(name)
            r.name, r.auto_name, r.label, r.tag_locked = name, True, "", False
            self.table[name] = r
            self.added.add(name)
            self.reassigned[n] = name
        elif kind == "set":
            self.reassigned[n] = name
        else:
            self.reassigned[n] = None
        # (the set that had the storey and the one given: their list entries told)
        target = name if kind != "none" else self._current
        self._current = None
        self._fill_list(target if target in self.table else None)

    def read_mark(self, r: ColumnReinforcement):
        self._read_common(r)
        if not self.bar_size.size() or not self.tie_size.size():
            raise ValueError("define the bar sizes first (Define > Reinforcing Bar Sizes)")
        r.bar_size, r.tie_size = self.bar_size.size(), self.tie_size.size()
        r.bars_2, r.bars_3, r.bars_total = self.bars_2.value(), self.bars_3.value(), self.bars_total.value()
        r.tie_legs_2, r.tie_legs_3 = self.legs_2.value(), self.legs_3.value()
        r.tie_spacing = self.tie_spacing.model_value()
        if self.closer.isChecked():
            if self.tie_spacing_end.model_value() > r.tie_spacing + 1e-12:
                raise ValueError("the spacing at the ends should not be wider than the spacing elsewhere")
            r.tie_spacing_end, r.end_length = self.tie_spacing_end.model_value(), self.end_length.model_value()
        else:
            r.tie_spacing_end = r.end_length = 0.0



# --------------------------------------------------------------------------- beam lines
_KIND_WORD = {"column": "column", "wall": "wall", "restraint": "support", "beam": "girder"}


class BeamLinesDialog(QtWidgets.QDialog):
    """Design > Concrete Frame Design > Show Beam Lines and Positions: the continuous beams
    the program finds, their supports, spans, schedule positions and marks.  Clicking a row
    selects the beams of the line in the model."""

    def __init__(self, window, parent=None):
        super().__init__(parent or window)
        self.window_ = window
        self.model = window.doc.model
        self.setWindowTitle("Beam Lines and Positions")
        _fit_to_screen(self, 1180, 560)
        lay = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel(
            "A beam line is a straight chain of beams joined end to end. Its supports are columns, walls, "
            "restrained joints, the beams it frames into at its ends, and deeper beams crossing it; between "
            "them are spans, beyond the last support a cantilever. The positions decide which sections a "
            "beam rebar set has. Click a row to select its beams.")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        self.du = DisplayUnits.of(self.model)
        kl, ul = self.du.factor(None, "length"), self.du.label(None, "length")
        self.lines = sorted(beam_lines(self.model), key=lambda ln: (str(ln.story or ""), _natural(ln.frames[0])))
        cols = ["Story", "Beams", f"Length [{ul}]", "Supports", f"Spans / cantilevers [{ul}]", "Positions", "Rebar set of each span"]
        self.table = QtWidgets.QTableWidget(len(self.lines), len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setTabKeyNavigation(False)  # (read only: Tab goes on to the next field, the arrows move in it)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        for r, ln in enumerate(self.lines):
            bt = self.model.design.beam_reinforcement

            def word(mk):
                return (mk or "-") + (" (unlocked)" if mk in bt and not bt[mk].locked else "")
            fr = self.model.frames
            st = segment_tags(fr, ln)
            inside = [i for i in range(len(ln.segments))
                      if len({fr[n].reinforcement for n in ln.segment_frames(i)}) > 1]
            if ln.segments:
                marks = " | ".join(word(t) + (" (mixed)" if i in inside else "") for i, t in enumerate(st))
            else:
                marks = ", ".join(sorted({word(fr[n].reinforcement) for n in ln.frames}))
            beams = ln.frames[0] if len(ln.frames) == 1 else f"{ln.frames[0]} ... {ln.frames[-1]} ({len(ln.frames)})"
            sups = ", ".join(f"{_KIND_WORD.get(s.kind, s.kind)} {s.point}" for s in ln.supports) or "NONE"
            segs = " | ".join(("cant. " if g.kind == "cantilever" else "") + _num(g.length * kl) for g in ln.segments)
            pos = ", ".join(POSITION_TITLES[p] for p in ln.positions())
            vals = [str(ln.story or ""), beams, _num(ln.length * kl), sups, segs or "-", pos or "-", marks]
            for c, v in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(v)
                if (c == 3 and not ln.supports) or (c == 6 and inside):
                    it.setForeground(QtGui.QColor("#c0392b"))
                self.table.setItem(r, c, it)
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self._pick)
        lay.addWidget(self.table, 1)
        lay.addWidget(QtWidgets.QLabel(f"{len(self.lines)} beam line(s)"))
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def _pick(self):
        rows = sorted({i.row() for i in self.table.selectedItems()})
        names = [n for r in rows for n in self.lines[r].frames]
        try:
            self.window_.state.set_selection(frames=names)
        except Exception:
            pass


# ------------------------------------------------------------------------------ assign
SPREAD_CHOICES = {"line": "The whole beam line (every span and cantilever)",
                  "span": "The whole spans of the picked beams (sets change at the supports)",
                  "beam": "Only the picked beams"}


def expand_to_lines(model, names: List[str], spread: str = "line") -> List[str]:
    """The beams picked and every beam of their beam lines (``spread`` "line") or of their
    spans and cantilevers ("span": a tag changes only at a support)."""
    beams = [n for n in names if n in model.frames and model.frames[n].type == "Beam"]
    out = set(beams)
    for ln in beam_lines(model, beams):
        if spread == "span":
            for n in beams:
                if n in ln.frames:
                    i = ln.segment_index(n)
                    if i >= 0:
                        out |= set(ln.segment_frames(i))
        else:
            out |= set(ln.frames)
    return sorted(out, key=_natural)


COLUMN_SPREAD_CHOICES = {"stack": "The whole column stack (every story of the column)",
                         "column": "Only the picked columns"}
NEW_SET = "(new rebar set)"


def default_set(model, kind: str, name: str):
    """A rebar set with the bars a schedule starts from (the project's usual sizes)."""
    from ..model.project_settings import default_material
    from ..model.rebar_defaults import default_cover
    mats = rebar_materials(model)
    L = model.units.factor("length")
    long_mat = default_material(model, "rebar")  # (the project's: Define > Project Settings)
    tie_mat = default_material(model, "tie")
    mats = ([long_mat] + [m_ for m_ in mats if m_ != long_mat]) if long_mat else mats
    if kind == "Column":
        return ColumnReinforcement(name, long_material=mats[0] if mats else "", tie_material=tie_mat,
                                   cover=default_cover(model, "Column"), bar_size=_first(model, "DB20", "#6", "H20", "D19"),
                                   bars_2=3, bars_3=3, bars_total=8,
                                   tie_size=_first(model, "RB9", "DB10", "#3", "H10", "D10"),
                                   tie_spacing=0.15 / L)
    long_, tie = _first(model, "DB16", "#5", "H16", "D16"), _first(model, "RB9", "DB10", "#3", "H10")
    zones = {p: BeamZone(top=BarLayer(2, long_), bottom=BarLayer(2, long_), stirrup_size=tie, stirrup_legs=2,
                         stirrup_spacing=0.15 / L) for p in BEAM_POSITIONS}
    return BeamReinforcement(name, long_material=mats[0] if mats else "", tie_material=tie_mat,
                             cover=default_cover(model, "Beam"), zones=zones, corner_top=long_, corner_bottom=long_)


def column_targets(model, names: List[str], spread: str = "stack") -> List[str]:
    cols = [n for n in names if n in model.frames and model.frames[n].type == "Column"]
    if spread != "stack":
        return cols
    out = set(cols)
    for g in column_stacks(model, cols):
        out |= set(g)
    return sorted(out, key=_natural)


def assign_sets(doc, names: List[str], kind: str, mark: Optional[str], whole_line=True,
                bars_from: Optional[str] = None):
    """Give the beams (``kind`` Beam) or columns of ``names`` a rebar set; (frames, the sets
    made).  ``mark``: a set's name, NEW_SET (a new set for each place, with the bars of
    ``bars_from`` or the usual ones) or None (designed).  ``whole_line`` (beams): "line" (or
    True) - their whole beam lines; "span" - their whole spans and cantilevers; "beam" (or
    False) - only those; (columns): "stack" - their whole column stacks; "column" - only those.
    A set is one place - a run of spans along a line, of columns in a stack: each further place
    gets a copy.  Design data: the analysis results are kept."""
    from ..model import ModelError
    from ..model.reinforcement import is_concrete_frame, missing_data
    m = doc.model
    table_attr = "beam_reinforcement" if kind == "Beam" else "column_reinforcement"
    if mark not in (None, NEW_SET) and mark not in getattr(m.design, table_attr):
        # (a name the form offered once - deleted since, or of another project: never assigned)
        raise ModelError("UNKNOWN_REBAR_SET", f"Rebar set {mark} is not in this project (deleted, or the form "
                                              f"was of another project): nothing assigned - pick a set again")
    if bars_from and bars_from not in getattr(m.design, table_attr):
        raise ModelError("UNKNOWN_REBAR_SET", f"Rebar set {bars_from} (bars of a new set) is not in this project: "
                                              f"nothing assigned - pick again")
    spread = {True: "line", False: "beam"}.get(whole_line, whole_line) if isinstance(whole_line, bool) else whole_line
    # (concrete members only - before and after the spread along spans / lines / stacks; a set
    # taken off - none - from any member)
    def usable(n):
        return mark is None or is_concrete_frame(m, n)
    names = [n for n in names if usable(n)]
    if kind == "Beam":
        targets = expand_to_lines(m, names, spread) if spread in ("line", "span") else \
            [n for n in names if n in m.frames and m.frames[n].type == "Beam"]
        prefix = BEAM_SET_PREFIX
    else:
        targets = column_targets(m, names, "column" if spread in ("column", "beam", False) else "stack")
        prefix = COLUMN_SET_PREFIX
    skipped = [n for n in targets if not usable(n)]
    targets = [n for n in targets if usable(n)]
    if skipped:
        doc.note(f"Rebar sets are for concrete members: {len(skipped)} {kind.lower()}(s) of another material "
                 f"left as they were ({', '.join(skipped[:8])}{' ...' if len(skipped) > 8 else ''})", "info")
    if not targets:
        return 0, []
    made: List[str] = []

    def change(model):
        table = getattr(model.design, table_attr)
        before = {n: model.frames[n].reinforcement for n in targets}
        name = mark
        if mark == NEW_SET:
            name = free_mark(table, prefix)
            src = table.get(bars_from) if bars_from else None
            r = copy.deepcopy(src) if src is not None else default_set(model, kind, name)
            # (a set without its grade or sizes is not locked: it is not bars to give yet)
            r.name, r.locked = name, not missing_data(kind, r, model.materials)
            if not r.locked:
                incomplete.append(name)
            if src is not None:  # (the bars copied - not the drawings' name: it may change apart)
                r.notes, r.label, r.tag_locked = "", "", False
            table[name] = r
            made.append(name)
        for n in targets:
            model.frames[n].reinforcement = name
        # one place each: the sets now at several places (the one given and those cut in two)
        touched = {(kind, name)} if name else set()
        touched |= {(kind, b) for b in before.values() if b}
        keep = {}
        for n, f in model.frames.items():
            if f.reinforcement and n not in targets:
                keep.setdefault(f.reinforcement, []).append(n)
        for k, old, new, _fr in split_shared_sets(model, touched, keep=keep, label_old=False):
            made.append(new)
        # a set that lost its place to this is gone with it (a set is the bars of a place)
        for old in sorted({b for b in before.values() if b and b != name}):
            if old in table and not mark_users(model.frames, old, kind):
                del table[old]
                removed.append(old)
    removed: List[str] = []
    incomplete: List[str] = []
    doc.edit_design(change, "design")
    if incomplete:
        from ..model.reinforcement import missing_data as _md
        r0 = getattr(doc.model.design, table_attr).get(incomplete[0])
        doc.note(f"Rebar set{'s' if len(incomplete) > 1 else ''} {', '.join(incomplete)}: not complete - no "
                 f"{', no '.join(_md(kind, r0, doc.model.materials)) if r0 else 'data'}; left unlocked until it is "
                 f"(Define > Materials / Reinforcing Bar Sizes, then the set's window)", "warning")
    if removed:
        doc.note(f"Rebar set{'s' if len(removed) > 1 else ''} {', '.join(removed)}: no place left - removed "
                 f"(Undo brings {'them' if len(removed) > 1 else 'it'} back)", "info")
    return len(targets), made


def assign_marks(doc, names: List[str], kind: str, mark: Optional[str], whole_line=True,
                 bars_from: Optional[str] = None) -> int:
    """As :func:`assign_sets`; the number of frames."""
    return assign_sets(doc, names, kind, mark, whole_line, bars_from)[0]


# ------------------------------------------------------------------------ the sets table
TABLE_COLUMNS = [("kind", "Kind"), ("set", "Rebar set / span"), ("tag", "Tag"), ("status", "Status"),
                 ("check", "Strength check"),
                 ("stories", "Stories"), ("members", "Members"), ("sections", "Sections")] + \
                [("length", "Span"), ("ends", "Ends (start / end)"), ("start", "Start support"), ("mid", "Midspan"),
                 ("end", "End support")] + \
                [(f"s{i + 1}", f"{i + 1} {POSITION_TITLES[p]}") for i, p in enumerate(BEAM_POSITIONS)] + \
                [("bars", "Column bars / ties"), ("lap", "Development / class B lap (ACI 318-19), controlling")]


def rebar_table_rows(model, frames_out: Optional[list] = None) -> List[List[str]]:
    """The rebar table as text rows (the columns of :data:`TABLE_COLUMNS`): each beam span with
    bars (a beam's own bars, 2026-12-09), then each rebar set.  ``frames_out``: filled with the
    frames of each row (a span's) or None (a set's)."""
    from ..model.beam_rebar import span_rows
    from ..model.reinforcement import rebar_set_rows
    out = []
    du = DisplayUnits.of(model)
    kl, ul = du.factor(None, "length"), du.label(None, "length")
    L = model.units.factor("length")
    for r in span_rows(model):
        r = dict(r)
        r["set"] = r["span"]
        r["status"] = "locked - bars given" if r["locked"] else "unlocked - bars kept aside, to be designed"
        r["check"] = "not run"
        r["stories"] = r["story"]
        r["members"] = str(len(r["frames"]))
        r["length"] = f"{_num(r['length'] / L * kl)} {ul}"
        if frames_out is not None:
            frames_out.append(list(r["frames"]))
        out.append([str(r.get(k, "")) for k, _t in TABLE_COLUMNS])
    from ..model.column_rebar import column_rows
    for r in column_rows(model):
        r = dict(r)
        r["set"] = f"Column {r['column']}"
        r["status"] = "locked - bars given" if r["locked"] else "unlocked - bars kept aside, to be designed"
        r["check"] = "not run"
        r["stories"] = r["story"]
        r["members"] = "1"
        if frames_out is not None:
            frames_out.append(list(r["frames"]))
        out.append([str(r.get(k, "")) for k, _t in TABLE_COLUMNS])
    for r in rebar_set_rows(model):
        if frames_out is not None:
            frames_out.append(None)
        r = dict(r)
        r["status"] = "locked - bars given" if r["locked"] else "unlocked - bars kept aside, to be designed"
        r["check"] = "not run"  # (no concrete frame design yet: nothing is checked)
        r["members"] = str(r["members"]) if r["members"] else "no place"
        out.append([str(r.get(k, "")) for k, _t in TABLE_COLUMNS])
    return out


def export_rebar_table(model, path: str, info: Optional[dict] = None) -> int:
    """The rebar sets table to ``path``: .xlsx (when openpyxl is there) or .csv; rows written.
    ``info`` (structstudio.provenance): a sheet "About" of the workbook / ``<path>.meta.json``
    beside the CSV - the build, the model, the units (P-N)."""
    from ..provenance import atomic_export
    with atomic_export(path, csv_metadata=not str(path).lower().endswith(".xlsx")) as temp:
        return _write_rebar_table(model, temp, info)


def _write_rebar_table(model, path: str, info: Optional[dict]) -> int:
    rows = rebar_table_rows(model)
    head = [t for _k, t in TABLE_COLUMNS]
    if path.lower().endswith(".xlsx"):
        from openpyxl import Workbook
        from openpyxl.styles import Font
        wb = Workbook()
        ws = wb.active
        ws.title = "Rebar sets"
        ws.append(head)
        for c in ws[1]:
            c.font = Font(bold=True)
        # (a number only where the column is a count; names and tags - "001", "1", "²" - text)
        num_cols = {i for i, (k, _t) in enumerate(TABLE_COLUMNS) if k == "members"}
        for ri, row in enumerate(rows, start=2):
            for i, v in enumerate(row):
                if i in num_cols and v.isascii() and v.isdigit():
                    val = int(v)
                else:
                    val = v
                cell = ws.cell(row=ri, column=i + 1, value=val)
                if not isinstance(val, int):
                    cell.number_format = "@"
                    cell.data_type = "s"
        for i, _ in enumerate(head):
            letter = ws.cell(row=1, column=i + 1).column_letter
            ws.column_dimensions[letter].width = min(60, max(10, max(len(str(r[i])) for r in [head] + rows) + 2))
        ws.freeze_panes = "C2"
        if info is not None:
            from ..provenance import provenance_rows
            about = wb.create_sheet("About")
            about.append(["Key", "Value"])
            for k, v in provenance_rows(dict(info, columns=head)):
                about.append([k, v])
                # A name or a warning is text, including "=..." and "#N/A".
                for cell in about[about.max_row]:
                    if isinstance(cell.value, str):
                        cell.data_type = "s"
        try:
            wb.save(path)
        finally:
            wb.close()
    else:
        import csv
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(head)
            w.writerows(rows)
        if info is not None:
            from ..provenance import write_sidecar
            write_sidecar(path, dict(info, columns=head))
    return len(rows)


class RebarSetsTableDialog(QtWidgets.QDialog):
    """Design > Concrete Frame Design > Rebar Sets Table: every rebar set in one table - its
    tag, status, place, sizes and bars (beam sections 1-5, column bars and ties) and the lap
    of its largest bar; double-click opens the set; Export to Excel / CSV."""

    def __init__(self, window, parent=None):
        super().__init__(parent or window)
        self.window_ = window
        self.model = window.doc.model
        self.setWindowTitle("Rebar Table")
        _fit_to_screen(self, 1320, 600)
        lay = QtWidgets.QVBoxLayout(self)
        self.table = QtWidgets.QTableWidget(0, len(TABLE_COLUMNS))
        self.table.setHorizontalHeaderLabels([t for _k, t in TABLE_COLUMNS])
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setTabKeyNavigation(False)  # (read only: Tab goes on to the next field, the arrows move in it)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSortingEnabled(False)
        self.row_frames: list = []
        self.rows = rebar_table_rows(self.model, self.row_frames)
        self.table.setRowCount(len(self.rows))
        unlocked = QtGui.QColor("#d35400")
        from ..model.reinforcement import label_conflicts
        clash = {(k, t): ns for k, t, ns in label_conflicts(self.model.design, self.model)}
        for i, row in enumerate(self.rows):
            for j, v in enumerate(row):
                it = QtWidgets.QTableWidgetItem(v)
                if TABLE_COLUMNS[j][0] == "status" and not v.startswith("locked"):
                    it.setForeground(QtGui.QBrush(unlocked))
                if TABLE_COLUMNS[j][0] == "tag" and (row[0], v) in clash:  # (one tag, other bars)
                    it.setForeground(QtGui.QBrush(QtGui.QColor("#c0392b")))
                    it.setToolTip(f"Tag {v} is on sets with different bars: {', '.join(clash[(row[0], v)])}")
                self.table.setItem(i, j, it)
        self.table.resizeColumnsToContents()
        for j in range(self.table.columnCount()):
            self.table.setColumnWidth(j, min(self.table.columnWidth(j), 320))
        lay.addWidget(self.table, 1)
        note = QtWidgets.QLabel(f"{len(self.rows)} row(s): each beam span and each column with bars. Bars: T "
                                "top, B bottom (layers / , groups +), stirrups legs-size@spacing (mm). Double-click a "
                                "row to open it.")
        note.setWordWrap(True)
        lay.addWidget(note)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        self.export_btn = bb.addButton("Export...", QtWidgets.QDialogButtonBox.ActionRole)
        self.export_btn.setEnabled(bool(self.rows))
        self.export_btn.clicked.connect(self.export)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.table.cellDoubleClicked.connect(self._open)

    def export(self):
        import os
        from ..model.reinforcement import label_conflicts
        clash = label_conflicts(self.model.design, self.model)
        if clash:  # (one tag on two details: told before the table leaves the program)
            ok = QtWidgets.QMessageBox.question(
                self, "Export", "These tags stand for rebar sets with different bars:\n" +
                "\n".join(f"  {k} {t}: {', '.join(ns)}" for k, t, ns in clash) +
                "\n\nThe drawings would show one detail for both. Export anyway?")
            if ok != QtWidgets.QMessageBox.Yes:
                return
        try:
            import openpyxl  # noqa: F401
            filt = "Excel workbook (*.xlsx);;CSV (*.csv)"
        except ImportError:
            filt = "CSV (*.csv)"
        base = os.path.splitext(getattr(self.window_.doc, "path", None) or "rebar sets")[0]
        path, chosen = QtWidgets.QFileDialog.getSaveFileName(self, "Export Rebar Table",
                                                             base + " - rebar" + (".xlsx" if "xlsx" in filt else ".csv"),
                                                             filt)
        if not path:
            return
        from . import file_guard
        if not os.path.splitext(path)[1]:
            path += ".xlsx" if "xlsx" in chosen else ".csv"
        if file_guard.refuse(self, path, "Export Rebar Table", sidecar=not path.lower().endswith(".xlsx")):
            return
        try:
            from ..provenance import provenance
            doc = self.window_.doc
            n = export_rebar_table(self.model, path, provenance(self.model, path=getattr(doc, "path", None),
                                                               table="Rebar sets"))
        except Exception as exc:  # (a file open elsewhere ...)
            QtWidgets.QMessageBox.warning(self, "Export", f"Could not write {path}: {exc}")
            return
        QtWidgets.QMessageBox.information(self, "Export", f"{n} row(s) written to {path}")

    def _open(self, row, _col):
        frames = self.row_frames[row] if row < len(self.row_frames) else None
        if frames:  # (a beam span or a column: its window)
            from .beam_rebar_dialog import BeamRebarDialog
            from .column_rebar_dialog import ColumnRebarDialog
            self.accept()
            kind = BeamRebarDialog if self.rows[row][0] == "Beam" else ColumnRebarDialog
            try:
                kind(self.window_.doc, frames, self.window_).exec()
            except ValueError as exc:
                QtWidgets.QMessageBox.information(self.window_, "Beam Rebar", str(exc))
            return
        kind, name = self.rows[row][0], self.rows[row][1]
        hook = getattr(self.window_, "beam_reinforcement_schedule" if kind == "Beam" else
                       "column_reinforcement_schedule", None)
        if hook is not None:
            self.accept()
            hook(select=name)

