"""Design > Concrete Frame Design: the beam and column reinforcement schedules (the marks
B1, B2 ... / C1, C2 ... with their bars, as in the schedules of the drawings) and the
assignment of a mark to beam lines / columns.  A frame with a mark is checked with its bars;
a frame without one is designed.  See :mod:`structstudio.model.reinforcement`."""
from __future__ import annotations

import copy
import re
from typing import Dict, List, Optional

from PySide6 import QtCore, QtGui, QtWidgets

from ..display_units import DisplayUnits
from ..model.beam_lines import beam_lines
from ..model.reinforcement import (BEAM_POSITIONS, POSITION_TITLES, BarLayer, BeamReinforcement, BeamZone,
                                   ColumnReinforcement, free_mark, mark_users)

_BAR_RE = re.compile(r"^\s*(\d+)\s*[-xX×]\s*([A-Za-z0-9._#φΦ]+)\s*$")
_STIRRUP_RE = re.compile(r"^\s*([A-Za-z0-9._#φΦ]+)\s*@\s*([0-9.,]+)\s*$")
NONE_MARK = "(none - designed)"


def parse_bars(text: str, sizes) -> BarLayer:
    """'3-DB20' -> 3 bars DB20 ('' = none).  ValueError in words."""
    t = (text or "").strip()
    if not t:
        return BarLayer()
    m = _BAR_RE.match(t)
    if not m:
        raise ValueError(f"'{t}': write the bars as number-size, e.g. 3-DB20")
    n, size = int(m.group(1)), m.group(2)
    if n < 1:
        raise ValueError(f"'{t}': the number of bars must be 1 or more")
    if size not in sizes:
        raise ValueError(f"'{t}': bar size {size} is not defined (Define > Reinforcing Bar Sizes)")
    return BarLayer(n, size)


def parse_stirrup(text: str, sizes, k: float):
    """'RB9@150' -> (size, spacing in model units); '' -> ('', 0).  ``k``: model -> shown."""
    from .numbers import parse_number
    t = (text or "").strip()
    if not t:
        return "", 0.0
    m = _STIRRUP_RE.match(t)
    if not m:
        raise ValueError(f"'{t}': write the stirrups as size@spacing, e.g. RB9@150")
    size = m.group(1)
    if size not in sizes:
        raise ValueError(f"'{t}': bar size {size} is not defined (Define > Reinforcing Bar Sizes)")
    s = parse_number(m.group(2))
    if s <= 0:
        raise ValueError(f"'{t}': the spacing must be more than zero")
    return size, s / k


def check_length(model, value: float, what: str, low_m: float, high_m: float, unit: str, k: float):
    """A spacing / cover / length that is out of the range of real members (a unit slip:
    150 typed in metres) - ValueError in words."""
    si = value * model.units.factor("length")
    if not low_m <= si <= high_m:
        raise ValueError(f"{what} {_num(value * k)} {unit} is out of the usual range "
                         f"({_num(low_m / model.units.factor('length') * k)} to "
                         f"{_num(high_m / model.units.factor('length') * k)} {unit}) - check the unit")


def _num(v: float) -> str:
    v = float(f"{v:.6g}")
    return f"{v:g}"


def rebar_materials(model) -> List[str]:
    return [n for n, m in model.materials.items() if m.type == "Rebar"]


class _MarkList(QtWidgets.QWidget):
    """The marks on the left: list, Add / Copy / Rename / Delete."""

    def __init__(self, parent):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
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


class _ScheduleDialog(QtWidgets.QDialog):
    """What the beam and column schedules share: the marks, their materials and cover,
    OK (one undo step, the analysis results kept) / Cancel."""

    kind = "Beam"
    prefix = "B"

    def __init__(self, doc, parent=None):
        super().__init__(parent)
        self.doc, self.model = doc, doc.model
        self.du = DisplayUnits.of(self.model)
        self.k = self.du.factor("section_dim")
        self.ulen = self.du.label("section_dim")
        self.table: Dict[str, object] = copy.deepcopy(self._source())
        self.renamed: Dict[str, str] = {}  # old -> new (frames follow on OK)
        self.deleted: List[str] = []
        self._current: Optional[str] = None
        lay = QtWidgets.QHBoxLayout(self)
        self.marks = _MarkList(self)
        self.marks.setMaximumWidth(190)
        lay.addWidget(self.marks)
        right = QtWidgets.QVBoxLayout()
        lay.addLayout(right, 1)
        head = QtWidgets.QFormLayout()
        self.name_label = QtWidgets.QLabel("")
        f = self.name_label.font()
        f.setBold(True)
        self.name_label.setFont(f)
        head.addRow("Mark", self.name_label)
        mats = rebar_materials(self.model)
        self.long_mat = QtWidgets.QComboBox()
        self.tie_mat = QtWidgets.QComboBox()
        for cb in (self.long_mat, self.tie_mat):
            cb.addItems(mats or ["(no Rebar material - Define > Materials)"])
            cb.setEnabled(bool(mats))
        head.addRow("Longitudinal bars, material", self.long_mat)
        head.addRow("Stirrups / ties, material", self.tie_mat)
        self.cover = QtWidgets.QLineEdit()
        head.addRow(f"Clear cover to the stirrups [{self.ulen}]", self.cover)
        right.addLayout(head)
        self.body = QtWidgets.QVBoxLayout()
        right.addLayout(self.body, 1)
        self.usage = QtWidgets.QLabel("")
        self.usage.setWordWrap(True)
        right.addWidget(self.usage)
        self.error = QtWidgets.QLabel("")
        self.error.setStyleSheet("color: #c0392b")
        self.error.setWordWrap(True)
        right.addWidget(self.error)
        note = QtWidgets.QLabel(
            "A frame with a mark is checked with these bars; a frame without one is designed. "
            "Assign the marks with Design > Concrete Frame Design > Assign "
            f"{self.kind} Reinforcement. Changing the schedule keeps the analysis results.")
        note.setWordWrap(True)
        right.addWidget(note)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        right.addWidget(bb)
        self.build_body()
        self.marks.list.currentTextChanged.connect(self._select)
        self.marks.add.clicked.connect(self.add)
        self.marks.copy.clicked.connect(self.copy_mark)
        self.marks.rename.clicked.connect(self.rename_mark)
        self.marks.delete.clicked.connect(self.delete_mark)
        self._fill_list()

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
        """Copy the form into ``r`` (ValueError in words)."""
        raise NotImplementedError

    # --- marks -----------------------------------------------------------------------
    def _fill_list(self, select: Optional[str] = None):
        lst = self.marks.list
        lst.blockSignals(True)
        lst.clear()
        lst.addItems(sorted(self.table, key=_natural))
        lst.blockSignals(False)
        names = [lst.item(i).text() for i in range(lst.count())]
        has = bool(names)
        for w in (self.marks.copy, self.marks.rename, self.marks.delete):
            w.setEnabled(has)
        self._set_editable(has)
        if has:
            pick = select if select in names else names[0]
            lst.setCurrentRow(names.index(pick))
            self._select(pick)
        else:
            self._current = None
            self.name_label.setText("(add a mark)")
            self.usage.setText("")

    def _set_editable(self, on: bool):
        for w in (self.long_mat, self.tie_mat, self.cover):
            w.setEnabled(on and (w is self.cover or bool(rebar_materials(self.model))))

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
            items = lst.findItems(self._current, QtCore.Qt.MatchExactly)
            if items:
                lst.setCurrentItem(items[0])
            lst.blockSignals(False)
            return
        self._current = name
        r = self.table[name]
        self.name_label.setText(name)
        for cb, v in ((self.long_mat, r.long_material), (self.tie_mat, r.tie_material)):
            i = cb.findText(v) if v else 0
            cb.setCurrentIndex(max(0, i))
        self.cover.setText(_num(r.cover * self.k) if r.cover else "")
        self.show_mark(r)
        self._show_usage(name)

    def _read_common(self, r):
        from .numbers import parse_number
        mats = rebar_materials(self.model)
        r.long_material = self.long_mat.currentText() if mats else ""
        r.tie_material = self.tie_mat.currentText() if mats else ""
        t = self.cover.text().strip()
        if not t:
            raise ValueError("enter the clear cover to the stirrups")
        c = parse_number(t)
        if c <= 0:
            raise ValueError("the cover must be more than zero")
        r.cover = c / self.k
        check_length(self.model, r.cover, "the cover", 0.01, 0.15, self.ulen, self.k)

    def _users(self, name: str) -> List[str]:
        old = {v: k for k, v in self.renamed.items()}.get(name, name)
        return mark_users(self.model.frames, old)

    def _show_usage(self, name: str):
        n = len(self._users(name))
        self.usage.setText(f"Assigned to {n} {self.kind.lower()}(s)." if n else "Not assigned yet.")

    def _ask_name(self, title: str, default: str) -> Optional[str]:
        while True:
            name, ok = QtWidgets.QInputDialog.getText(self, title, "Mark (as in the schedule of the drawings)",
                                                      text=default)
            if not ok:
                return None
            name = name.strip()
            if not name:
                continue
            if name in self.table:
                QtWidgets.QMessageBox.information(self, title, f"There is already a mark {name}: type another")
                default = name
                continue
            return name

    def add(self):
        if not self._commit_form():
            return
        name = self._ask_name(f"Add {self.kind} Mark", free_mark(self.table, self.prefix))
        if name:
            self.table[name] = self.new_mark(name)
            self._current = None
            self._fill_list(name)

    def copy_mark(self):
        if self._current is None or not self._commit_form():
            return
        name = self._ask_name(f"Copy {self._current}", free_mark(self.table, self.prefix))
        if name:
            r = copy.deepcopy(self.table[self._current])
            r.name = name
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
        self.table[name] = r
        orig = {v: k for k, v in self.renamed.items()}.get(old, old)
        self.renamed[orig] = name
        self._current = None
        self._fill_list(name)

    def delete_mark(self):
        if self._current is None:
            return
        name = self._current
        n = len(self._users(name))
        text = f"Delete mark {name}?"
        if n:
            text += f"\n\nIt is assigned to {n} {self.kind.lower()}(s): they will be designed instead."
        if QtWidgets.QMessageBox.question(self, "Delete", text) != QtWidgets.QMessageBox.Yes:
            return
        orig = {v: k for k, v in self.renamed.items()}.get(name, name)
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

        def change(model):
            setattr(model.design, attr, copy.deepcopy(table))
            for f in model.frames.values():
                if f.reinforcement in deleted:
                    f.reinforcement = None
                elif f.reinforcement in renamed:
                    f.reinforcement = renamed[f.reinforcement]
        try:
            self.doc.edit_design(change, "design")
        except Exception as exc:  # (a locked reference, the analysis running ...)
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), str(exc))
            return
        super().accept()


def _header(p: str) -> str:
    return {"cant_supp": "Support next to\ncantilever", "interior": "Interior\nsupport",
            "end": "End\nsupport"}.get(p, POSITION_TITLES[p])


def _natural(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


# ------------------------------------------------------------------------------- beams
_ROWS = [("top", "Top bars"), ("top2", "Top bars, 2nd layer"), ("bottom", "Bottom bars"),
         ("bottom2", "Bottom bars, 2nd layer"), ("stirrup", "Stirrups size@spacing"), ("legs", "Stirrup legs")]


class BeamScheduleDialog(_ScheduleDialog):
    """Design > Concrete Frame Design > Beam Reinforcement Schedule: one column for each
    position of a beam line (end support, midspan, interior support, support next to a
    cantilever, cantilever) - the positions the beams of the mark do not have are greyed."""

    kind, prefix, _attr = "Beam", "B", "beam_reinforcement"

    def __init__(self, doc, parent=None):
        super().__init__(doc, parent)
        self.setWindowTitle("Beam Reinforcement Schedule")
        self.resize(1080, 560)

    def _source(self):
        return self.model.design.beam_reinforcement

    def new_mark(self, name):
        mats = rebar_materials(self.model)
        return BeamReinforcement(name, long_material=mats[0] if mats else "", tie_material=mats[0] if mats else "",
                                 cover=0.03 / self.model.units.factor("length"))

    def build_body(self):
        self.grid = QtWidgets.QTableWidget(len(_ROWS), len(BEAM_POSITIONS))
        self.grid.setHorizontalHeaderLabels([_header(p) for p in BEAM_POSITIONS])
        self.grid.setVerticalHeaderLabels([t if k != "stirrup" else f"{t} [{self.ulen}]" for k, t in _ROWS])
        self.grid.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.grid.verticalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.grid.horizontalHeader().setMinimumHeight(40)
        h = self.grid.horizontalHeader().height() + sum(self.grid.rowHeight(i) for i in range(len(_ROWS))) + 30
        self.grid.setFixedHeight(max(h, 220))
        self.body.addWidget(self.grid)
        ex = _num(0.15 / self.model.units.factor("length") * self.k)
        tips = QtWidgets.QLabel("Bars: number-size, e.g. 3-DB20 (blank = none).  Stirrups: size@spacing, e.g. "
                                f"RB9@{ex} (spacing in {self.ulen}).  Positions the beams of this mark do not have "
                                "are grey: they may stay blank.")
        tips.setWordWrap(True)
        self.body.addWidget(tips)
        zl = QtWidgets.QFormLayout()
        self.end_zone = QtWidgets.QLineEdit()
        self.support_zone = QtWidgets.QLineEdit()
        zl.addRow("Support bars at an end support reach  [x span]", self.end_zone)
        zl.addRow("Support bars at an interior support reach  [x longer span]", self.support_zone)
        self.body.addLayout(zl)

    def _set_editable(self, on):
        super()._set_editable(on)
        for w in (getattr(self, "grid", None), getattr(self, "end_zone", None), getattr(self, "support_zone", None)):
            if w is not None:
                w.setEnabled(on)

    def positions_used(self, name: str) -> set:
        users = self._users(name)
        if not users:
            return set()
        out = set()
        for ln in beam_lines(self.model, users):
            out |= set(ln.positions())
        return out

    def show_mark(self, r: BeamReinforcement):
        used = self.positions_used(r.name)
        grey = QtGui.QColor(self.palette().color(QtGui.QPalette.Mid))
        grey.setAlpha(70)
        for c, p in enumerate(BEAM_POSITIONS):
            z = r.zones.get(p) or BeamZone()
            vals = {"top": z.top.text(), "top2": z.top2.text(), "bottom": z.bottom.text(),
                    "bottom2": z.bottom2.text(),
                    "stirrup": f"{z.stirrup_size}@{_num(z.stirrup_spacing * self.k)}" if z.stirrup_size else "",
                    "legs": str(z.stirrup_legs) if z.stirrup_size else ""}
            for rr, (key, _) in enumerate(_ROWS):
                it = QtWidgets.QTableWidgetItem(vals[key])
                if used and p not in used:
                    it.setBackground(grey)
                    it.setToolTip("The beams of this mark have no such position")
                self.grid.setItem(rr, c, it)
        self.end_zone.setText(_num(r.end_zone))
        self.support_zone.setText(_num(r.support_zone))
        hdr = [_header(p) + ("" if not used or p in used else "\n(none)") for p in BEAM_POSITIONS]
        self.grid.setHorizontalHeaderLabels(hdr)

    def read_mark(self, r: BeamReinforcement):
        from .numbers import parse_number
        self._read_common(r)
        sizes = self.model.rebar_sizes
        zones: Dict[str, BeamZone] = {}
        for c, p in enumerate(BEAM_POSITIONS):
            def cell(key):
                it = self.grid.item([k for k, _ in _ROWS].index(key), c)
                return it.text() if it is not None else ""
            try:
                z = BeamZone(top=parse_bars(cell("top"), sizes), top2=parse_bars(cell("top2"), sizes),
                             bottom=parse_bars(cell("bottom"), sizes), bottom2=parse_bars(cell("bottom2"), sizes))
                z.stirrup_size, z.stirrup_spacing = parse_stirrup(cell("stirrup"), sizes, self.k)
                if z.stirrup_size:
                    check_length(self.model, z.stirrup_spacing, "the stirrup spacing", 0.025, 0.6, self.ulen, self.k)
                legs = cell("legs").strip()
                if legs:
                    n = int(parse_number(legs))
                    if n < 1:
                        raise ValueError("stirrup legs: 1 or more")
                    z.stirrup_legs = n
                if (z.top2.count and not z.top.count) or (z.bottom2.count and not z.bottom.count):
                    raise ValueError("a 2nd layer without a 1st layer")
            except ValueError as exc:
                raise ValueError(f"{POSITION_TITLES[p]}: {exc}") from None
            if not z.is_empty():
                zones[p] = z
        r.zones = zones
        for box, attr in ((self.end_zone, "end_zone"), (self.support_zone, "support_zone")):
            v = parse_number(box.text())
            if not 0.0 < v <= 0.5:
                raise ValueError("the reach of the support bars is a fraction of the span between 0 and 0.5")
            setattr(r, attr, v)


# ----------------------------------------------------------------------------- columns
class ColumnScheduleDialog(_ScheduleDialog):
    """Design > Concrete Frame Design > Column Reinforcement Schedule."""

    kind, prefix, _attr = "Column", "C", "column_reinforcement"

    def __init__(self, doc, parent=None):
        super().__init__(doc, parent)
        self.setWindowTitle("Column Reinforcement Schedule")
        self.resize(760, 560)

    def _source(self):
        return self.model.design.column_reinforcement

    def new_mark(self, name):
        mats = rebar_materials(self.model)
        sizes = self.model.rebar_sizes

        def first(*names):
            return next((n for n in names if n in sizes), next(iter(sizes), ""))
        L = self.model.units.factor("length")
        return ColumnReinforcement(name, long_material=mats[0] if mats else "",
                                   tie_material=(mats[1] if len(mats) > 1 and "SR" in mats[1] else
                                                 mats[0] if mats else ""),
                                   cover=0.04 / L, bar_size=first("DB20", "#6", "H20", "D19"), bars_2=3, bars_3=3,
                                   bars_total=8, tie_size=first("RB9", "DB10", "#3", "H10", "D10"),
                                   tie_spacing=0.15 / L)

    def build_body(self):
        box = QtWidgets.QGroupBox("Bars")
        fl = QtWidgets.QFormLayout(box)
        sizes = list(self.model.rebar_sizes)
        self.bar_size = QtWidgets.QComboBox()
        self.tie_size = QtWidgets.QComboBox()
        for cb in (self.bar_size, self.tie_size):
            cb.addItems(sizes or ["(no bar sizes - Define > Reinforcing Bar Sizes)"])
        self.bars_2 = QtWidgets.QSpinBox()
        self.bars_3 = QtWidgets.QSpinBox()
        self.bars_total = QtWidgets.QSpinBox()
        for sp in (self.bars_2, self.bars_3):
            sp.setRange(2, 40)
        self.bars_total.setRange(4, 80)
        fl.addRow("Longitudinal bar size", self.bar_size)
        fl.addRow("Rectangular: bars on each face along local 2 (corners included)", self.bars_2)
        fl.addRow("Rectangular: bars on each face along local 3 (corners included)", self.bars_3)
        fl.addRow("Circular: bars around", self.bars_total)
        self.total = QtWidgets.QLabel("")
        fl.addRow("Bars in a rectangular section", self.total)
        for sp in (self.bars_2, self.bars_3):
            sp.valueChanged.connect(self._total)
        self.body.addWidget(box)
        tb = QtWidgets.QGroupBox("Ties")
        tl = QtWidgets.QFormLayout(tb)
        self.legs_2 = QtWidgets.QSpinBox()
        self.legs_3 = QtWidgets.QSpinBox()
        for sp in (self.legs_2, self.legs_3):
            sp.setRange(2, 12)
        self.tie_spacing = QtWidgets.QLineEdit()
        self.tie_spacing_end = QtWidgets.QLineEdit()
        self.end_length = QtWidgets.QLineEdit()
        tl.addRow("Tie size", self.tie_size)
        tl.addRow("Legs along local 2", self.legs_2)
        tl.addRow("Legs along local 3", self.legs_3)
        tl.addRow(f"Spacing [{self.ulen}]", self.tie_spacing)
        tl.addRow(f"Closer spacing at the ends [{self.ulen}] (blank = the same)", self.tie_spacing_end)
        tl.addRow(f"over a length at each end [{self.ulen}]", self.end_length)
        self.body.addWidget(tb)
        self.body.addStretch(1)

    def _total(self, *_):
        self.total.setText(str(2 * self.bars_2.value() + 2 * self.bars_3.value() - 4))

    def _set_editable(self, on):
        super()._set_editable(on)
        for name in ("bar_size", "tie_size", "bars_2", "bars_3", "bars_total", "legs_2", "legs_3", "tie_spacing",
                     "tie_spacing_end", "end_length"):
            w = getattr(self, name, None)
            if w is not None:
                w.setEnabled(on)

    def show_mark(self, r: ColumnReinforcement):
        for cb, v in ((self.bar_size, r.bar_size), (self.tie_size, r.tie_size)):
            i = cb.findText(v) if v else -1
            cb.setCurrentIndex(max(0, i))
        self.bars_2.setValue(max(2, r.bars_2 or 2))
        self.bars_3.setValue(max(2, r.bars_3 or 2))
        self.bars_total.setValue(max(4, r.bars_total or 4))
        self.legs_2.setValue(max(2, r.tie_legs_2))
        self.legs_3.setValue(max(2, r.tie_legs_3))
        for box, v in ((self.tie_spacing, r.tie_spacing), (self.tie_spacing_end, r.tie_spacing_end),
                       (self.end_length, r.end_length)):
            box.setText(_num(v * self.k) if v else "")
        self._total()

    def read_mark(self, r: ColumnReinforcement):
        from .numbers import parse_number
        self._read_common(r)
        if not self.model.rebar_sizes:
            raise ValueError("define the bar sizes first (Define > Reinforcing Bar Sizes)")
        r.bar_size, r.tie_size = self.bar_size.currentText(), self.tie_size.currentText()
        r.bars_2, r.bars_3, r.bars_total = self.bars_2.value(), self.bars_3.value(), self.bars_total.value()
        r.tie_legs_2, r.tie_legs_3 = self.legs_2.value(), self.legs_3.value()
        vals = {}
        for key, box, need in (("tie_spacing", self.tie_spacing, True), ("tie_spacing_end", self.tie_spacing_end, False),
                               ("end_length", self.end_length, False)):
            t = box.text().strip()
            if not t:
                if need:
                    raise ValueError("enter the tie spacing")
                vals[key] = 0.0
                continue
            v = parse_number(t)
            if v <= 0:
                raise ValueError("spacings and lengths must be more than zero")
            vals[key] = v / self.k
            lim = (0.025, 0.6) if key != "end_length" else (0.05, 5.0)
            check_length(self.model, vals[key], {"tie_spacing": "the tie spacing", "tie_spacing_end":
                                                 "the spacing at the ends", "end_length": "the end length"}[key],
                         lim[0], lim[1], self.ulen, self.k)
        if vals["tie_spacing_end"] and not vals["end_length"]:
            raise ValueError("give the length at each end over which the closer spacing is")
        if vals["tie_spacing_end"] and vals["tie_spacing_end"] > vals["tie_spacing"]:
            raise ValueError("the spacing at the ends should not be wider than the spacing elsewhere")
        r.tie_spacing, r.tie_spacing_end, r.end_length = vals["tie_spacing"], vals["tie_spacing_end"], vals["end_length"]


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
        self.resize(1000, 520)
        lay = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel(
            "A beam line is a straight chain of beams joined end to end. Its supports are columns, walls, "
            "restrained joints, the beams it frames into at its ends, and deeper beams crossing it; between "
            "them are spans, beyond the last support a cantilever. The positions decide which columns of "
            "the beam schedule apply. Click a row to select its beams.")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        self.du = DisplayUnits.of(self.model)
        kl, ul = self.du.factor(None, "length"), self.du.label(None, "length")
        self.lines = sorted(beam_lines(self.model), key=lambda ln: (str(ln.story or ""), _natural(ln.frames[0])))
        cols = ["Story", "Beams", f"Length [{ul}]", "Supports", f"Spans / cantilevers [{ul}]", "Positions", "Mark"]
        self.table = QtWidgets.QTableWidget(len(self.lines), len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        for r, ln in enumerate(self.lines):
            marks = sorted({self.model.frames[n].reinforcement or "-" for n in ln.frames})
            beams = ln.frames[0] if len(ln.frames) == 1 else f"{ln.frames[0]} ... {ln.frames[-1]} ({len(ln.frames)})"
            sups = ", ".join(f"{_KIND_WORD.get(s.kind, s.kind)} {s.point}" for s in ln.supports) or "NONE"
            segs = " | ".join(("cant. " if g.kind == "cantilever" else "") + _num(g.length * kl) for g in ln.segments)
            pos = ", ".join(POSITION_TITLES[p] for p in ln.positions())
            vals = [str(ln.story or ""), beams, _num(ln.length * kl), sups, segs or "-", pos or "-",
                    ", ".join(marks) + (" (mixed)" if len(marks) > 1 else "")]
            for c, v in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(v)
                if (c == 3 and not ln.supports) or (c == 6 and len(marks) > 1):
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
def expand_to_lines(model, names: List[str]) -> List[str]:
    """The beams picked and every beam of their beam lines."""
    beams = [n for n in names if n in model.frames and model.frames[n].type == "Beam"]
    out = set(beams)
    for ln in beam_lines(model, beams):
        out |= set(ln.frames)
    return sorted(out, key=_natural)


def assign_marks(doc, names: List[str], kind: str, mark: Optional[str], whole_line: bool = True) -> int:
    """Give the beams (``kind`` Beam, with their whole lines) or columns of ``names`` the
    reinforcement ``mark`` (None: designed).  Design data: the analysis results are kept."""
    m = doc.model
    if kind == "Beam":
        targets = expand_to_lines(m, names) if whole_line else \
            [n for n in names if n in m.frames and m.frames[n].type == "Beam"]
    else:
        targets = [n for n in names if n in m.frames and m.frames[n].type == "Column"]
    if not targets:
        return 0

    def change(model):
        for n in targets:
            model.frames[n].reinforcement = mark
    doc.edit_design(change, "design")
    return len(targets)
