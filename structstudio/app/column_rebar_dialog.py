"""Design > Concrete Frame Design > Add/Edit Column Rebar (2026-12-09): the bars of the selected
columns, as a property of each column - one above the other in one column stack.

The whole stack is drawn beside, base to top (the columns shown strong, the others faded with
their tag or N.A); a tab for each column shown holds its section (changeable, New Section...),
bars, ties (closer at the ends over a length - lo of ACI 318-19 18.7.5.1 at a click) and
section drawing.  What the columns shown share (materials, cover, aggregate, status, and one tag
for the column base to top) is above; the storeys are named by storey (2026-12-11).
A column without bars starts from the bars of the column below it."""
from __future__ import annotations

import copy
from typing import Dict, List, Optional

from PySide6 import QtCore, QtWidgets

from ..display_units import DisplayUnits
from ..model.column_rebar import (ColumnRebar, column_splice, end_length_lo, offset_notes, own_bars, pick_columns,
                                   splice_detail_lines, splice_details, splice_text, whole_stack)
from ..model.rebar_defaults import default_cover
from .reinforcement_dialogs import cover_warning
from .checks_panel import INFO, WARNING, ChecksPanel, item as check_item
from ..model.seismic import column_end_ties, column_limits, column_seismic_problems, round_down, seismic_on
from ..model.reinforcement import is_round, section_shape  # (2026-12-16)
from ..model.reinforcement import (column_bars_text, column_layout_problems, column_unheld_bars, fit_problems,
                                   is_concrete_frame, lengths_text, set_lengths)
from .reinforcement_dialogs import (NO_CHECK, CountBox, LengthBox, SizeBox, _concrete_sections, _fit_to_screen, _natural, _num,
                                    default_set, rebar_materials, watch_edits)
from .reinforcement_views import STACK_COLORS, ColumnSectionView, ColumnStackView, StackOverview


def default_column(model) -> ColumnRebar:
    d = default_set(model, "Column", "x")
    return ColumnRebar(**{k: copy.deepcopy(getattr(d, k)) for k in d.__dataclass_fields__
                          if k not in ("name", "auto_name", "notes")})


def _as_own(r) -> ColumnRebar:
    return ColumnRebar(**{k: copy.deepcopy(getattr(r, k)) for k in r.__dataclass_fields__
                          if k not in ("name", "auto_name", "notes")})


SPIRAL_FIELDS = ("spiral_end_turns", "spiral_splice", "spiral_lap", "spiral_lap_hooked", "spiral_epoxy",
                 "spiral_wire")


def edit_spiral(parent, v: dict, model):
    """(2026-12-16) Spiral Details: {field: value} or None (cancelled)."""
    L = model.units.factor("length")
    d = QtWidgets.QDialog(parent)
    d.setWindowTitle("Spiral Details")
    f = QtWidgets.QFormLayout(d)
    turns = QtWidgets.QDoubleSpinBox()
    turns.setRange(0.0, 5.0)
    turns.setSingleStep(0.5)
    turns.setValue(v.get("spiral_end_turns", 1.5))
    f.addRow("Extra turns at each end", turns)
    splice = QtWidgets.QComboBox()
    for text, key in (("None (one length)", ""), ("Lap", "lap"), ("Mechanical", "mechanical"), ("Welded", "welded")):
        splice.addItem(text, key)
    splice.setCurrentIndex(max(0, splice.findData(v.get("spiral_splice", ""))))
    f.addRow("Splice", splice)
    lap = QtWidgets.QDoubleSpinBox()
    lap.setRange(0.0, 5000.0)
    lap.setDecimals(0)
    lap.setSuffix(" mm")
    lap.setValue((v.get("spiral_lap", 0.0) or 0.0) * L * 1000)
    f.addRow("Lap length", lap)
    hooked = QtWidgets.QCheckBox("Standard hooks at the lap's ends")
    hooked.setChecked(bool(v.get("spiral_lap_hooked")))
    epoxy = QtWidgets.QCheckBox("Epoxy-coated")
    epoxy.setChecked(bool(v.get("spiral_epoxy")))
    wire = QtWidgets.QCheckBox("Wire (not bar)")
    wire.setChecked(bool(v.get("spiral_wire")))
    for w in (hooked, epoxy, wire):
        f.addRow("", w)

    def on_splice(*_):
        is_lap = splice.currentData() == "lap"
        for w in (lap, hooked, epoxy):
            w.setEnabled(is_lap)
    splice.currentIndexChanged.connect(on_splice)
    on_splice()
    bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
    bb.accepted.connect(d.accept)
    bb.rejected.connect(d.reject)
    f.addRow(bb)
    d._widgets = (turns, splice, lap, hooked, epoxy, wire)  # (for tests)
    if not d.exec():
        return None
    return {"spiral_end_turns": turns.value(), "spiral_splice": splice.currentData() or "",
            "spiral_lap": lap.value() / 1000 / L, "spiral_lap_hooked": hooked.isChecked(),
            "spiral_epoxy": epoxy.isChecked(), "spiral_wire": wire.isChecked()}


class _ColumnTab(QtWidgets.QWidget):
    """One column (a storey of the stack): its section, bars, ties and drawing."""

    def __init__(self, dialog, frame: str, r: ColumnRebar):
        super().__init__()
        self.dialog, self.frame = dialog, frame
        m, k, u = dialog.model, dialog.k, dialog.ulen
        lay = QtWidgets.QHBoxLayout(self)
        left = QtWidgets.QVBoxLayout()
        srow = QtWidgets.QHBoxLayout()
        self.section = QtWidgets.QComboBox()
        self.section.setToolTip("Changes the model on OK")
        self.new_section_btn = QtWidgets.QPushButton("New Section...")
        self.new_section_btn.setToolTip("New section from this one, for this column")
        srow.addWidget(QtWidgets.QLabel("Section"))
        srow.addWidget(self.section, 1)
        srow.addWidget(self.new_section_btn)
        # (2026-12-15) this storey given no bars on OK (Restore: as before)
        self.remove_btn = QtWidgets.QPushButton("Remove Bars")
        self.remove_btn.setToolTip("No bars for this storey on OK")
        self.remove_btn.clicked.connect(lambda: dialog._remove_bars(self))
        srow.addWidget(self.remove_btn)
        left.addLayout(srow)
        box = QtWidgets.QGroupBox("Longitudinal bars")
        fl = QtWidgets.QFormLayout(box)
        self.bar_size = SizeBox(m, k, u)
        self.bars_2, self.bars_3 = CountBox(), CountBox()
        for sp in (self.bars_2, self.bars_3):
            sp.setRange(2, 20)
        self.bars_total = CountBox()
        self.bars_total.setRange(4, 60)
        self.total = QtWidgets.QLabel("")
        # (2026-12-09: kept short - the two faces on one row, the circular row only for one)
        fl.setVerticalSpacing(4)
        fl.addRow("Bar size", self.bar_size)
        self.bars_2.setToolTip("Bars on each face along local 2")
        self.bars_3.setToolTip("Bars on each face along local 3")
        fr = QtWidgets.QHBoxLayout()
        fr.addWidget(QtWidgets.QLabel("2:"))
        fr.addWidget(self.bars_2, 1)
        fr.addWidget(QtWidgets.QLabel("3:"))
        fr.addWidget(self.bars_3, 1)
        fr.addWidget(QtWidgets.QLabel("  Total:"))
        fr.addWidget(self.total)
        fl.addRow("Bars per face", fr)
        fl.addRow("Bars around", self.bars_total)
        # (2026-12-13) bars placed by hand - with the bars on the faces or instead of them
        self.pattern, self.free_bars, self.free_ties = True, [], []
        self.free_text = QtWidgets.QLabel("none")
        self.edit_bars = QtWidgets.QPushButton("Edit Bars...")
        self.edit_bars.setToolTip("Place bars by hand: by coordinates or by clicking, with grid and snaps")
        hr = QtWidgets.QHBoxLayout()
        hr.addWidget(self.free_text, 1)
        hr.addWidget(self.edit_bars)
        fl.addRow("By hand", hr)
        self._form_bars = fl
        left.addWidget(box)
        tb = QtWidgets.QGroupBox("Ties")
        tl = QtWidgets.QFormLayout(tb)
        self.tie_size = SizeBox(m, k, u)
        self.legs_2, self.legs_3 = CountBox(), CountBox()
        for sp in (self.legs_2, self.legs_3):
            sp.setRange(2, 12)
        self.tie_spacing = LengthBox(m, k, u, 0.05, 0.40, 0.025)
        self.closer = QtWidgets.QCheckBox("Closer at ends (seismic)")
        self.tie_spacing_end = LengthBox(m, k, u, 0.05, 0.40, 0.025)
        self.end_length = LengthBox(m, k, u, 0.10, 3.0, 0.05)
        self.lo_btn = QtWidgets.QPushButton("= lo", self)  # (in no layout: never without a window it goes with)
        self.lo_btn.setToolTip("lo = max(h, clear height/6, 450 mm) (ACI 318-19 18.7.5.1)")
        tl.setVerticalSpacing(4)
        tie = QtWidgets.QHBoxLayout()
        tie.addWidget(self.tie_size, 2)
        tie.addWidget(QtWidgets.QLabel("@"))
        tie.addWidget(self.tie_spacing, 1)
        tl.addRow("Ties", tie)
        # (2026-12-16) ties / hoops, a spiral (round sections; @ its pitch), deformed wire / welded wire
        self.ties_kind = QtWidgets.QComboBox()
        for text, key in (("Ties / hoops", ""), ("Spiral", "spiral"), ("Deformed / welded wire", "wire")):
            self.ties_kind.addItem(text, key)
        self.ties_kind.setToolTip("Spiral: round sections, @ is its pitch")
        self.spiral_btn = QtWidgets.QPushButton("Spiral...")
        self.spiral_btn.setToolTip("Extra turns at the ends, splices (ACI 318-19 25.7.3.4-6)")
        self.spiral_btn.clicked.connect(self._edit_spiral)
        self.ties_kind.currentIndexChanged.connect(
            lambda *_: self.spiral_btn.setEnabled(self.ties_kind.currentData() == "spiral"))
        kr = QtWidgets.QHBoxLayout()
        kr.addWidget(self.ties_kind, 1)
        kr.addWidget(self.spiral_btn)
        tl.addRow("Kind", kr)
        # (2026-12-16) the P-M capacity of these bars, with the analysis forces when there are any
        self.ia_btn = QtWidgets.QPushButton("Interaction Diagram...")
        self.ia_btn.setToolTip("P-M2-M3 capacity of this storey with the bars shown (ACI 318-19)")
        self.ia_btn.clicked.connect(self._interaction)
        tl.addRow("Capacity", self.ia_btn)
        self.spiral = {}
        self.legs_2.setToolTip("Legs along local 2")
        self.legs_3.setToolTip("Legs along local 3")
        lg = QtWidgets.QHBoxLayout()
        lg.addWidget(QtWidgets.QLabel("2:"))
        lg.addWidget(self.legs_2, 1)
        lg.addWidget(QtWidgets.QLabel("3:"))
        lg.addWidget(self.legs_3, 1)
        tl.addRow("Legs", lg)
        er = QtWidgets.QHBoxLayout()
        er.addWidget(self.closer)
        er.addWidget(QtWidgets.QLabel("@"))
        er.addWidget(self.tie_spacing_end, 1)
        self.tie_spacing_end.setToolTip("Tie spacing at the ends")
        tl.addRow("Ends", er)
        # (2026-12-09: the closer ties' length at the bottom and at the top - lo, the standard, or
        # each one's own)
        self.end_length_top = LengthBox(m, k, u, 0.10, 3.0, 0.05)
        self.end_std = QtWidgets.QCheckBox("Standard (lo)")
        self.lo_btn.setVisible(False)
        lr = QtWidgets.QHBoxLayout()
        lr.addWidget(QtWidgets.QLabel("bottom"))
        lr.addWidget(self.end_length, 1)
        lr.addWidget(QtWidgets.QLabel("top"))
        lr.addWidget(self.end_length_top, 1)
        lr.addWidget(self.end_std)
        self.end_length.setToolTip("Closer ties from the bottom")
        self.end_length_top.setToolTip("Closer ties from the top")
        tl.addRow("Over", lr)
        left.addWidget(tb)
        # (the tag: one for the whole stack - above, 2026-12-11)
        self.same_below = QtWidgets.QPushButton("Same as below")
        self.same_below.setToolTip("Bars (by hand too) and ties of the column below")
        # (2026-12-15) the same as any other storey of the column, chosen from a list
        self.same_as = QtWidgets.QToolButton()
        self.same_as.setText("Same as")
        self.same_as.setToolTip("Bars (by hand too) and ties of a storey you choose")
        self.same_as.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.same_as.setMenu(QtWidgets.QMenu(self.same_as))
        self.same_as.menu().aboutToShow.connect(lambda: dialog._fill_same_as(self))
        self.copy_up = QtWidgets.QPushButton("Copy to Above")
        self.copy_up.setToolTip("These bars (by hand too) and ties to every storey above")
        cr = QtWidgets.QHBoxLayout()
        cr.addWidget(self.same_below)
        cr.addWidget(self.same_as)
        cr.addWidget(self.copy_up)
        left.addLayout(cr)
        self.laps = QtWidgets.QLabel("")  # (the problems: the window's Checks panel)
        self.laps.setWordWrap(True)
        left.addWidget(self.laps)
        # the joint with the column below: its splice in a line; pressed, the bars on one line
        # below and above are ringed in both sections, those with no partner crossed (P-I)
        self.joint = QtWidgets.QPushButton("")
        self.joint.setCheckable(True)
        self.joint.setFlat(True)
        self.joint.setStyleSheet("text-align: left;")
        self.joint.setVisible(False)
        self.joint.clicked.connect(lambda on: dialog._joint_pressed(self, on))
        left.addWidget(self.joint)
        self.joint_review = QtWidgets.QLabel()
        self.joint_review.setTextFormat(QtCore.Qt.PlainText)
        self.joint_review.setWordWrap(True)
        self.joint_review.hide()
        left.addWidget(self.joint_review)
        left.addStretch(1)
        lay.addLayout(left, 3)
        self.view = ColumnSectionView()
        lay.addWidget(self.view, 2)
        self.set_value(r)
        for sp in (self.bars_2, self.bars_3, self.bars_total, self.legs_2, self.legs_3):
            sp.valueChanged.connect(dialog.redraw)
        for cb in (self.bar_size, self.tie_size, self.ties_kind):
            cb.currentIndexChanged.connect(dialog.redraw)
        for w in (self.tie_spacing, self.tie_spacing_end, self.end_length, self.end_length_top):
            w.valueChanged.connect(dialog.redraw)
        self.end_std.toggled.connect(self._std)
        self.lo_btn.clicked.connect(self._lo)
        self.section.activated.connect(lambda *_: dialog._section_chosen(self))
        self.new_section_btn.clicked.connect(lambda: dialog._new_section(self))
        self.same_below.clicked.connect(lambda: dialog._same_below(self))
        self.copy_up.clicked.connect(lambda: dialog._copy_up(self))
        self.edit_bars.clicked.connect(lambda: dialog._edit_bars(self))

    def _lo(self):
        self.end_length.set_model_value(end_length_lo(self.dialog.section_model(), self.frame))

    def _std(self, on: bool):
        """Standard: both ends over lo (shown, not edited); else each end's own length."""
        lo = end_length_lo(self.dialog.section_model(), self.frame)
        if on:
            for w in (self.end_length, self.end_length_top):
                w.blockSignals(True)
                w.set_model_value(lo)
                w.blockSignals(False)
        live = seismic_on(self.dialog.model)
        for w in (self.end_length, self.end_length_top):
            w.setEnabled(live and not on)
        self.end_std.setToolTip(f"lo = {lo * self.dialog.k:.0f} {self.dialog.ulen}" if self.dialog.ulen == "mm"
                                else f"lo = {lo * self.dialog.k:.3g} {self.dialog.ulen}")
        if not getattr(self, "_setting", False):
            self.dialog.redraw()

    def set_value(self, r: ColumnRebar):
        L = self.dialog.model.units.factor("length")
        self.bar_size.set_size(r.bar_size)
        self.tie_size.set_size(r.tie_size)
        self.bars_2.setValue(max(2, r.bars_2 or 2))
        self.bars_3.setValue(max(2, r.bars_3 or 2))
        self.bars_total.setValue(max(4, r.bars_total or 4))
        self.set_free(getattr(r, "pattern", True), getattr(r, "free_bars", []), getattr(r, "free_ties", []))
        self.legs_2.setValue(max(2, r.tie_legs_2))
        self.legs_3.setValue(max(2, r.tie_legs_3))
        self.tie_spacing.set_model_value(r.tie_spacing or 0.15 / L)
        self.ties_kind.setCurrentIndex(max(0, self.ties_kind.findData(getattr(r, "ties_kind", "") or "")))
        self.spiral = {k: getattr(r, k) for k in SPIRAL_FIELDS}
        self.spiral_btn.setEnabled(self.ties_kind.currentData() == "spiral")
        # (closer ties at the ends: the project's seismic detailing - on, at its spacing over lo
        # where not given; off, none - Design > Concrete Frame Design > Preferences)
        m = self.dialog.section_model()  # (lo is of the section chosen here)
        on = seismic_on(m)
        se, lb, lt = column_end_ties(m, self.frame, r)
        lo = end_length_lo(m, self.frame)
        self.closer.setChecked(on)
        self.closer.setEnabled(False)
        self.closer.setToolTip("Seismic detailing: Define > Project Settings")
        self.tie_spacing_end.set_model_value(se or 0.10 / L)
        self.end_length.set_model_value(lb or lo)
        self.end_length_top.set_model_value(lt or lo)
        self.tie_spacing_end.setEnabled(on)
        self.end_std.setEnabled(on)
        self._setting = True
        self.end_std.setChecked(not r.end_length and not getattr(r, "end_length_top", 0.0))
        self._std(self.end_std.isChecked())
        self._setting = False

    def set_free(self, pattern: bool, free, ties=()):
        """The pattern on / off, the bars placed by hand (shown as "2-DB16") and the ties drawn by
        hand - edited in Edit Bars."""
        self.pattern, self.free_bars = bool(pattern), copy.deepcopy(list(free or []))
        self.free_ties = copy.deepcopy(list(ties or []))
        counts = {}
        for b in self.free_bars:
            sz = b.size or self.bar_size.size()
            counts[sz] = counts.get(sz, 0) + 1
        text = " + ".join(f"{n}-{sz}" for sz, n in counts.items()) or "none"
        nt = len(self.free_ties)
        self.free_text.setText(text + (f", {nt} tie{'s' if nt != 1 else ''}" if nt else "") +
                               ("" if self.pattern else "  (no face bars)"))
        for w in (self.bars_2, self.bars_3, self.bars_total):
            w.setToolTip(w.toolTip().split(" (off")[0] + ("" if self.pattern else " (off: Edit Bars)"))

    def _interaction(self):
        from .interaction_dialog import InteractionDialog
        r = self.dialog.column_value(self.frame)
        InteractionDialog(self.dialog.section_model(), [self.frame], getattr(self.dialog.doc, "results", None),
                          self, rebar=r, doc=getattr(self.dialog, "doc", None)).exec()

    def _edit_spiral(self):
        """(2026-12-16) The spiral's details: extra turns at the ends, its splice."""
        v = edit_spiral(self, self.spiral, self.dialog.model)
        if v is not None:
            self.spiral = v
            self.dialog.redraw()

    def read(self, r: ColumnRebar):
        """The bars of this tab into ``r``."""
        r.bar_size, r.tie_size = self.bar_size.size(), self.tie_size.size()
        r.bars_2, r.bars_3, r.bars_total = self.bars_2.value(), self.bars_3.value(), self.bars_total.value()
        r.pattern, r.free_bars = self.pattern, copy.deepcopy(self.free_bars)
        r.free_ties = copy.deepcopy(self.free_ties)
        r.tie_legs_2, r.tie_legs_3 = self.legs_2.value(), self.legs_3.value()
        r.tie_spacing = self.tie_spacing.model_value()
        r.ties_kind = self.ties_kind.currentData() or ""
        for k, v in self.spiral.items():
            setattr(r, k, v)
        if seismic_on(self.dialog.model):
            r.tie_spacing_end = self.tie_spacing_end.model_value()
            if self.end_std.isChecked():  # (lo at both ends: kept as the standard, not a length)
                r.end_length = r.end_length_top = 0.0
            else:
                r.end_length, r.end_length_top = self.end_length.model_value(), self.end_length_top.model_value()
        else:
            r.tie_spacing_end, r.end_length, r.end_length_top = 0.0, 0.0, 0.0
        r.label, r.tag_locked = self.dialog.stack_tag()


class ColumnRebarDialog(QtWidgets.QDialog):
    """The bars of the selected columns (one above the other in one stack)."""

    def __init__(self, doc, frames: List[str], parent=None):
        super().__init__(parent)
        self.doc, self.model = doc, doc.model
        m = self.model
        # (2026-12-11) the whole column, base to top, however many of its storeys were selected -
        # the window opens at those selected; a storey without bars gets them only when edited
        self.stack, picked, self.left_out = pick_columns(m, list(frames), gaps_ok=True)
        self.picked = list(picked)
        self.columns = whole_stack(m, self.stack, picked)
        self.edited: set = set()
        self.cleared: set = set()  # (2026-12-15) the storeys given no bars on OK (Remove Bars)
        self.had = {n for n in self.columns if own_bars(m.frames[n]) is not None}
        self.du = DisplayUnits.of(m)
        self.k = self.du.factor("section_dim")
        self.ulen = self.du.label("section_dim")
        self.section_changes: Dict[str, str] = {}
        self._loading = True
        self.start: Dict[str, ColumnRebar] = {}
        for n in self.columns:  # (bottom up: a column without bars starts from the one below)
            r = own_bars(m.frames[n])
            if r is None:
                i = self.stack.index(n)
                below = self.start.get(self.stack[i - 1]) if i > 0 else None
                below = below or (own_bars(m.frames[self.stack[i - 1]]) if i > 0 else None)
                r = _as_own(below) if below is not None else default_column(m)
                r.label, r.tag_locked = "", False
                if below is None:
                    # (the bars offered first do not start with a warning: ties no farther apart
                    # than seismic detailing allows this column beyond lo)
                    lim = column_limits(m, n, r) if seismic_on(m) else None
                    L_ = m.units.factor("length")
                    if lim and lim[1] and r.tie_spacing * L_ > lim[1][0] + 1e-6:
                        r.tie_spacing = round_down(lim[1][0]) / L_
            self.start[n] = _as_own(r)
        lead = next((n for n in self.picked if n in self.had),
                    next((n for n in self.columns if n in self.had), self.picked[0]))
        self._lead = lead
        first = self.start[lead]  # (what the storeys share: from one selected, with bars)
        self.setWindowTitle("Column Rebar")
        lay = QtWidgets.QVBoxLayout(self)
        # (2026-12-11: named by storey - the frames' names, V0 / C12 ..., read like tags)
        self._titles = self._storey_titles()
        span = self.title(self.stack[0]) + (f" - {self.title(self.stack[-1])}" if len(self.stack) > 1 else "")
        head = QtWidgets.QLabel(f"Column stack {span}")
        head.setToolTip("Frames: " + ", ".join(f"{self.title(n)} = {n}" for n in self.stack))
        f = head.font()
        f.setBold(True)
        f.setPointSizeF(f.pointSizeF() + 1)
        head.setFont(f)
        head.setWordWrap(True)
        lay.addWidget(head)
        if self.left_out:
            note = QtWidgets.QLabel(f"Skipped (not a concrete column of the stack): {', '.join(self.left_out[:8])}")
            note.setWordWrap(True)
            lay.addWidget(note)
        grid = QtWidgets.QGridLayout()
        mats = rebar_materials(m)
        self.long_mat, self.tie_mat = QtWidgets.QComboBox(), QtWidgets.QComboBox()
        for cb, v in ((self.long_mat, first.long_material), (self.tie_mat, first.tie_material)):
            cb.addItems(mats or ["(no Rebar material - Define > Materials)"])
            if v and cb.findText(v) >= 0:
                cb.setCurrentText(v)
            cb.setEnabled(bool(mats))
        self.cover = LengthBox(m, self.k, self.ulen, 0.015, 0.10, 0.005)
        # (the project's cover unless overridden: Design > Concrete Frame Design > Preferences)
        self._project_cover = default_cover(m, "Column")
        self.cover_own = QtWidgets.QCheckBox("Override")
        self.cover_own.setToolTip("Off: the project cover (Define > Project Settings)")
        self.cover_own.setChecked(bool(first.cover_own))
        # An imported cover can differ from the project even with Override off.
        # Match the 3D drawing and keep it until the user explicitly changes the cover.
        self._cover_touched = False
        self.cover.set_model_value(first.cover if (first.cover_own or lead in self.had) and first.cover
                                   else self._project_cover)
        self.cover.setEnabled(bool(first.cover_own))
        self.cover_w = QtWidgets.QWidget()
        cl = QtWidgets.QHBoxLayout(self.cover_w)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.addWidget(self.cover)
        cl.addWidget(self.cover_own)
        self.aggregate = LengthBox(m, self.k, self.ulen, 0.0, 0.05, 0.005)
        self.aggregate.setSpecialValueText("20 (assumed)" if self.ulen == "mm" else "20 mm (assumed)")
        self.aggregate.set_model_value(first.aggregate)
        self.lock = QtWidgets.QRadioButton("Locked")
        self.unlock = QtWidgets.QRadioButton("Unlocked (to be designed)")
        self.cover.setToolTip("Clear cover to the ties")
        self.aggregate.setToolTip("Max aggregate size")
        (self.lock if first.locked else self.unlock).setChecked(True)
        grid.addWidget(QtWidgets.QLabel("Longitudinal bars"), 0, 0)
        grid.addWidget(self.long_mat, 0, 1)
        grid.addWidget(QtWidgets.QLabel("Ties"), 1, 0)
        grid.addWidget(self.tie_mat, 1, 1)
        grid.addWidget(QtWidgets.QLabel("Cover"), 0, 2)
        grid.addWidget(self.cover_w, 0, 3)
        grid.addWidget(QtWidgets.QLabel("Aggregate"), 1, 2)
        grid.addWidget(self.aggregate, 1, 3)
        st = QtWidgets.QHBoxLayout()
        st.addWidget(self.lock)
        st.addWidget(self.unlock)
        st.addStretch(1)
        grid.addWidget(QtWidgets.QLabel("Status"), 0, 4)
        grid.addLayout(st, 0, 5)
        # (2026-12-11) the tag: one column base to top - one name for all its storeys
        tag0, lock0 = self._first_tag()
        self.tag = QtWidgets.QLineEdit(tag0)
        self.tag.setMaxLength(20)
        self.tag.setPlaceholderText("Auto Tag")
        self.tag.setMaximumWidth(120)
        self.tag.setToolTip("One tag for the whole column, base to top")
        self.tag_lock = QtWidgets.QCheckBox("Lock tag")
        self.tag_lock.setChecked(lock0)
        self.tag.textEdited.connect(lambda t: self.tag_lock.setChecked(bool(t)))
        self.tag.textChanged.connect(self.redraw)
        tr = QtWidgets.QHBoxLayout()
        tr.addWidget(self.tag)
        tr.addWidget(self.tag_lock)
        tr.addStretch(1)
        grid.addWidget(QtWidgets.QLabel("Tag"), 1, 4)
        grid.addLayout(tr, 1, 5)
        grid.setColumnStretch(5, 1)
        lay.addLayout(grid)
        body = QtWidgets.QHBoxLayout()
        sbox = QtWidgets.QGroupBox("Stack (click a storey)")
        sl = QtWidgets.QVBoxLayout(sbox)
        self.stack_view = ColumnStackView()
        sc = QtWidgets.QScrollArea()
        sc.setWidgetResizable(True)
        sc.setFrameShape(QtWidgets.QFrame.NoFrame)
        sc.setWidget(self.stack_view)
        # (2026-12-15) never sideways: the box is as wide as the picture's labels need
        sc.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.stack_scroll = sc
        # (2026-12-11) a tall stack: the whole of it small beside, a box where the view is
        self.overview = StackOverview()
        self.overview.setVisible(False)
        srow = QtWidgets.QHBoxLayout()
        srow.setContentsMargins(0, 0, 0, 0)
        srow.addWidget(self.overview)
        srow.addWidget(sc, 1)
        sl.addLayout(srow)
        vb = sc.verticalScrollBar()
        vb.valueChanged.connect(self._window_moved)
        vb.rangeChanged.connect(lambda *_: self._window_moved())
        self.overview.moved.connect(self._go_to)
        # (2026-12-11) the view kept on the storey selected while the window settles - till moved
        self._focus_pending = True
        vb.actionTriggered.connect(self._focus_done)
        self.overview.moved.connect(self._focus_done)
        vb.rangeChanged.connect(lambda *_: QtCore.QTimer.singleShot(0, self._settle))
        body.addWidget(sbox, 2)
        self.tabs = QtWidgets.QTabWidget()
        self.tab_of: Dict[str, _ColumnTab] = {}
        for n in self.columns:  # (2026-12-15: the bottom storey first, on the left - as asked)
            t = _ColumnTab(self, n, self.start[n])
            self.tab_of[n] = t
            i = self.tabs.addTab(t, self.title(n))
            self.tabs.setTabToolTip(i, f"Frame {n}")

            def edit(n=n):
                if not self._loading and (n not in self.edited or n in self.cleared):
                    self.cleared.discard(n)  # (changed after Remove Bars: given bars again)
                    self.edited.add(n)
                    self.redraw()  # (its bars drawn now: the change was drawn before this)
            # Reviewing a joint must not opt a storey into common edits.
            watch_edits(t, edit, skip=(t.section, t.new_section_btn, t.joint, t.remove_btn))
        body.addWidget(self.tabs, 5)
        # (2026-12-09) the checks: what is wrong, where, and the clause - one line folded
        store = getattr(parent, "settings_store", None)
        self._store = store() if callable(store) else None
        open_ = self._store is not None and str(self._store.value("column_rebar/checks_open", "false")).lower() \
            in ("1", "true")
        self.checks = ChecksPanel(open_=open_)
        self.checks.picked.connect(lambda n: self.tabs.setCurrentWidget(self.tab_of[n]) if n in self.tab_of else None)
        self.checks.picked_item.connect(self._mark_joint)
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        body_w = QtWidgets.QWidget()
        body_w.setLayout(body)
        body.setContentsMargins(0, 0, 0, 0)
        from .fit import install, scroll_page
        split.addWidget(scroll_page(body_w))  # (a small screen: the body scrolls, OK / Cancel stay - U07)
        split.addWidget(self.checks)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 0)
        split.setChildrenCollapsible(False)
        def fit_checks(*_):
            if sum(split.sizes()) > 0:
                h = self.checks.preferred_height()
                split.setSizes([max(200, sum(split.sizes()) - h), h])
        self.checks.toggled.connect(fit_checks)
        self.checks.height_changed.connect(fit_checks)
        lay.addWidget(split, 1)
        self.joint_details = QtWidgets.QPlainTextEdit()
        self.joint_details.setAccessibleName("Joint details")
        self.joint_details.setReadOnly(True)
        self.joint_details.setTabChangesFocus(True)
        self.joint_details.setFixedHeight(5 * self.joint_details.fontMetrics().height() + 12)
        self.joint_details.hide()
        lay.addWidget(self.joint_details)
        foot = QtWidgets.QLabel(f"{NO_CHECK[0].upper()}{NO_CHECK[1:]}.")
        foot.setEnabled(False)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        bottom = QtWidgets.QHBoxLayout()  # (the note beside the buttons: one line)
        foot.setWordWrap(True)
        bottom.addWidget(foot, 1)
        bottom.addWidget(bb)
        lay.addLayout(bottom)
        for t in self.tab_of.values():
            self._fill_section(t)
        self.stack_view.picked.connect(self._picked)
        self.tabs.currentChanged.connect(lambda *_: self.redraw())
        self.tabs.currentChanged.connect(lambda *_: QtCore.QTimer.singleShot(0, self._show_current))
        for w in (self.cover, self.aggregate):
            w.valueChanged.connect(self.redraw)
        self.cover_own.toggled.connect(self._cover_own_toggled)
        self.cover_own.toggled.connect(self.redraw)
        self._first = self._common()
        self.tabs.setCurrentWidget(self.tab_of[self.picked[0]])  # (the storey selected - the lowest)
        self._loading = False
        # (the storeys only shown, as they are: written on OK only if changed here)
        self._as_was = {n: self.column_value(n) for n in self.columns if n in self.had and n not in self.picked}
        _fit_to_screen(self, 1300, 760)
        install(self, grow=False)
        self.redraw()

    # ------------------------------------------------------------------- values
    def _cover_own_toggled(self, on: bool):
        self._cover_touched = True
        self.cover.setEnabled(on)
        if not on:
            self.cover.set_model_value(self._project_cover)

    def _common(self) -> dict:
        return {"long_material": self.long_mat.currentText(), "tie_material": self.tie_mat.currentText(),
                "cover": self.cover.model_value(), "aggregate": self.aggregate.model_value(),
                "cover_own": self.cover_own.isChecked(), "locked": self.lock.isChecked()}

    def _storey_titles(self) -> Dict[str, str]:
        """The storeys' names for the stack (the frame's name where a storey is not known or
        holds two of its columns)."""
        m = self.model
        stories = [m.frames[n].story or "" for n in self.stack]
        return {n: (st if st and stories.count(st) == 1 else (f"{st} ({n})" if st else n))
                for n, st in zip(self.stack, stories)}

    def title(self, n: str) -> str:
        return self._titles.get(n, n)

    def _first_tag(self):
        """(tag, locked) of the stack as it is: the first tag from its base up (locked if a
        storey holds it locked)."""
        rs = [r for r in (self.start.get(n) or own_bars(self.model.frames[n]) for n in self.stack) if r is not None]
        tag = next((r.label for r in rs if r.label), "")
        return tag, bool(tag) and any(r.tag_locked and r.label == tag for r in rs)

    def gets_bars(self, n: str) -> bool:
        """A storey shown is given its bars on OK: selected, with bars, or edited here - unless
        its bars were removed here."""
        return n not in self.cleared and (n in self.picked or n in self.had or n in self.edited)

    def _remove_bars(self, t):
        """(2026-12-15) Remove Bars / Restore Bars: the storey given no bars on OK, or back."""
        n = t.frame
        if n in self.cleared:
            self.cleared.discard(n)
        else:
            self.cleared.add(n)
        t.remove_btn.setText("Restore Bars" if n in self.cleared else "Remove Bars")
        t.remove_btn.setToolTip("Bars for this storey again" if n in self.cleared else "No bars for this storey on OK")
        self.redraw()

    def stack_tag(self):
        """(tag, locked) given to every storey of the stack."""
        t = self.tag.text().strip()
        return t, bool(t) and self.tag_lock.isChecked()

    def _window_moved(self, *_):
        vb = self.stack_scroll.verticalScrollBar()
        H = max(1, self.stack_view.height())
        tall = vb.maximum() > 0
        self.overview.setVisible(tall)
        if tall:
            self.overview.set_window(vb.value() / H, (vb.value() + self.stack_scroll.viewport().height()) / H)

    def showEvent(self, ev):
        super().showEvent(ev)
        QtCore.QTimer.singleShot(0, self._show_current)  # (a tall stack: the storey open in view)

    def _focus_done(self, *_):
        self._focus_pending = False

    def _settle(self):
        if self._focus_pending:
            self._show_current()

    def _show_current(self):
        t = self.tabs.currentWidget()
        if t is None or t.frame not in self.stack:
            return
        ys, _sx, _x = self.stack_view._layout()
        i = self.stack.index(t.frame)
        if len(ys) > i + 1:
            y0, y1 = ys[i + 1], ys[i]
            self.stack_scroll.ensureVisible(0, int((y0 + y1) / 2), 0, int((y1 - y0) / 2) + 8)
        self._window_moved()

    def _go_to(self, f: float):
        vb = self.stack_scroll.verticalScrollBar()
        vb.setValue(int(f * self.stack_view.height() - self.stack_scroll.viewport().height() / 2))

    def _feed_overview(self, cur: int, problems):
        ys, sx, _x = self.stack_view._layout()
        if not ys:
            return
        H = max(1, self.stack_view.height())
        wmax = max((s["width"] for s in self.stack_view.storeys), default=1.0) or 1.0
        self.overview.set_data([y / H for y in ys], [s["width"] / wmax for s in self.stack_view.storeys],
                               [self.title(n) for n in self.stack], cur,
                               [self.stack.index(n) for n in problems if n in self.stack])
        self._window_moved()

    def _section_of(self, frame: str) -> str:
        return self.section_changes.get(frame, self.model.frames[frame].section)

    def section_model(self):
        """The model with the sections chosen in this window on the columns of the stack (their
        bars as saved): what lo, the clear height and the ties' limits are worked out on."""
        changes = getattr(self, "section_changes", None)
        if not changes:
            return self.model
        m = copy.copy(self.model)
        m.frames = dict(self.model.frames)
        for n, sec in changes.items():
            if n in m.frames:
                f = copy.copy(m.frames[n])
                f.section = sec
                m.frames[n] = f
        return m

    def preview_model(self):
        """The model as OK would leave it, for everything this window works out before OK: the
        columns of the stack with the section chosen here and the bars as edited (a copy of
        those members only - the rest is the model's own, nothing is written).  One state for
        the lengths, the splices, the checks and the notes (RD02, 2026-12-12: the section of
        the column above changed to one of C14 and the checks still said the lap of C28)."""
        m = copy.copy(self.model)
        m.frames = dict(self.model.frames)
        for n in self.stack:
            f = copy.copy(self.model.frames[n])
            f.section = self._section_of(n)
            if n in self.tab_of and self.gets_bars(n):
                f.rebar = self.column_value(n)
                f.reinforcement = None
            m.frames[n] = f
        return m

    def column_value(self, n: str) -> ColumnRebar:
        """The bars of column ``n`` as edited here: what the columns share - from the fields above
        where they were changed (or one column shown), else its own -, then its tab."""
        r = copy.deepcopy(self.start[n])
        cur, first = self._common(), getattr(self, "_first", None) or self._common()
        has_mats = bool(rebar_materials(self.model))
        for key, v in cur.items():
            if key in ("long_material", "tie_material") and not has_mats:
                continue
            # (changed above: given to the storeys selected and those edited - 2026-12-11, the
            # rest of the column is shown, not changed; one storey shown: its own)
            if (v != first[key] and (n in self.picked or n in self.edited)) or (len(self.picked) == 1 and n == self.picked[0]):
                setattr(r, key, v)
        if self._cover_touched and (n in self.picked or n in self.edited):
            r.cover_own = cur["cover_own"]
            r.cover = cur["cover"] if r.cover_own else self._project_cover
        elif not r.cover_own and (n not in self.had or not r.cover):
            r.cover = self._project_cover
        self.tab_of[n].read(r)
        from ..model.reinforcement import hand_only_section
        if hand_only_section(self.model, self._section_of(n)):  # (2026-12-15: by hand only - no face bars)
            r.pattern = False
        return r

    # ------------------------------------------------------------------- section
    def _fill_section(self, t: _ColumnTab):
        cb = t.section
        cb.blockSignals(True)
        cb.clear()
        now = self._section_of(t.frame)
        beams = {f.section for f in self.model.frames.values() if f.type == "Beam"}
        cands = [s for s in _concrete_sections(self.model, ("Rectangular", "Circular")) if s not in beams]
        for sn in sorted(set(cands) | {now}, key=_natural):
            cb.addItem(sn)
        cb.setCurrentText(now)
        cb.blockSignals(False)

    def _give_section(self, t: _ColumnTab, sec: str):
        if sec not in self.model.frame_sections:
            return
        if sec == self.model.frames[t.frame].section:
            self.section_changes.pop(t.frame, None)
        else:
            self.section_changes[t.frame] = sec
        self._fill_section(t)
        t._setting = True  # (lo of the new section into the ends' lengths, where they are the standard's)
        t._std(t.end_std.isChecked())
        t._setting = False
        self.redraw()

    def _section_chosen(self, t: _ColumnTab):
        self._give_section(t, t.section.currentText())

    def _new_section(self, t: _ColumnTab):
        from .section_manager import new_section_like
        base = self._section_of(t.frame)
        key = "Circular" if is_round(self.model.frame_sections.get(base)) else "Rectangular"
        try:
            sec = new_section_like(self.doc, self, base, key)
        except Exception as exc:  # (a locked reference, the analysis running ...)
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), str(exc))
            return
        if sec:
            self._give_section(t, sec)

    def _same_below(self, t: _ColumnTab):
        i = self.stack.index(t.frame)
        if i == 0:
            return
        self._same_as(t, self.stack[i - 1], "below")

    def _bars_of(self, n: str):
        """The bars storey ``n`` has now (as shown here), or None."""
        return self.column_value(n) if n in self.tab_of and self.gets_bars(n) else own_bars(self.model.frames[n])

    def _fill_same_as(self, t: _ColumnTab):
        """(2026-12-15) The other storeys of the column, top storey first; those without bars off."""
        menu = t.same_as.menu()
        menu.clear()
        for n in reversed(self.stack):
            if n == t.frame:
                continue
            has = self._bars_of(n) is not None
            act = menu.addAction(self.title(n) + ("" if has else " · no bars"))
            act.setEnabled(has)
            act.triggered.connect(lambda _=False, n=n: self._same_as(t, n))

    def _same_as(self, t: _ColumnTab, other: str, word: str = ""):
        """This storey's bars and ties made those of storey ``other``."""
        r = self._bars_of(other)
        if r is None:
            QtWidgets.QMessageBox.information(self, self.windowTitle(),
                                              f"{self.title(other)}{' below' if word else ''} has no bars")
            return
        t.set_value(r)
        self.edited.add(t.frame)
        self.redraw()

    def _hand_ties(self, r, secname: str) -> list:
        """The ties drawn by hand of ``r`` for the section drawing: [(pts m, closed, bar radii m)]."""
        from .rebar_3d import column_bars
        from ..model.reinforcement import TIE_ON_BAR
        m = self.model
        sec = m.frame_sections.get(secname)
        if not r.free_ties or sec is None or not sec.t3:
            return []
        L, sizes = m.units.factor("length"), m.rebar_sizes
        bars = column_bars(m, r, sec)
        out = []
        for tie in r.free_ties:
            pts = [(a * L, b * L) for a, b in zip(tie.y2, tie.y3)]
            radii = []
            for a, b in pts:
                near = [sizes[sz].diameter * L for y2, y3, sz in bars
                        if sz in sizes and abs(y2 - a) <= TIE_ON_BAR and abs(y3 - b) <= TIE_ON_BAR]
                radii.append((max(near) if near else 0.0) / 2)
            out.append((pts, tie.closed, radii))
        return out

    def _copy_up(self, t: _ColumnTab):
        """(2026-12-13) This storey's bars and ties to every storey shown above it."""
        r = self.column_value(t.frame)
        i = self.stack.index(t.frame)
        above = [n for n in self.stack[i + 1:] if n in self.tab_of]
        if not above:
            QtWidgets.QMessageBox.information(self, self.windowTitle(), "No storey above")
            return
        for n in above:
            self.tab_of[n].set_value(r)
            self.edited.add(n)
        self.redraw()

    def _edit_bars(self, t: _ColumnTab):
        """(2026-12-13) Edit Bars: the bars of this storey placed by hand."""
        from .column_bar_editor import ColumnBarEditor
        from .rebar_3d import column_bars
        r = self.column_value(t.frame)
        sec_name = self._section_of(t.frame)
        sec = self.model.frame_sections.get(sec_name)
        from ..model.reinforcement import hand_only_section
        hand_only = sec is not None and hand_only_section(self.model, sec_name)
        if sec is None or not sec.t3 or (sec.shape not in ("Rectangular", "Circular", "Composite") and not hand_only):
            QtWidgets.QMessageBox.information(self, self.windowTitle(), "Bars by hand need a rectangular or circular "
                                                                        "section, or a Section Designer section "
                                                                        "with Rebar placed by hand on")
            return
        pat = copy.deepcopy(r)
        pat.pattern, pat.free_bars, pat.free_ties = True, [], []
        L = self.model.units.factor("length")
        ed = ColumnBarEditor(self.model, r, sec_name, column_bars(self.model, pat, sec), self.k / L, self.ulen,
                             self.du.decimals("section_dim"), self.title(t.frame), self)
        if not ed.exec():
            return
        pattern, free = ed.result_bars()
        t.set_free(pattern, free, ed.result_ties())
        self.edited.add(t.frame)
        self.redraw()

    def _picked(self, i: int):
        if 0 <= i < len(self.stack) and self.stack[i] in self.tab_of:
            self.tabs.setCurrentWidget(self.tab_of[self.stack[i]])

    # ------------------------------------------------------------------- drawing
    def redraw(self, *_):
        if self._loading:
            return
        from .rebar_3d import _pattern_xy
        m = self.model
        pm = self.section_model()  # (the sections chosen here: lo and the ties follow them)
        L = m.units.factor("length")
        sizes = m.rebar_sizes
        kk = self.k / L
        data, colors = [], {}
        for n in self.stack:
            fr = m.frames[n]
            a, b = m.points[fr.point_i], m.points[fr.point_j]
            z0, z1 = sorted((a.z * L, b.z * L))
            secname = self._section_of(n)
            sec = m.frame_sections.get(secname)
            circ = sec is not None and is_round(sec)
            width = ((sec.t3 if circ else (sec.t2 or sec.t3)) * L) if sec is not None and sec.t3 else 0.4
            mine = n in self.tab_of and self.gets_bars(n)  # (a storey shown without bars: N.A)
            r = self.column_value(n) if mine else own_bars(fr)
            bars = ties = ""
            db = sp = se = le = le_top = td = 0.0
            name = ""
            if r is not None:
                bars = column_bars_text(r, circ) + ("" if r.locked else "  (unlocked)")
                db = sizes[r.bar_size].diameter * L if r.bar_size in sizes else 0.02
                td = sizes[r.tie_size].diameter * L if r.tie_size in sizes else 0.0
                se_, lb_, lt_ = column_end_ties(pm, n, r)  # (the closer ties at the ends: seismic detailing)
                sp, se, le, le_top = r.tie_spacing * L, se_ * L, lb_ * L, lt_ * L
                ties = f"ties {r.tie_size} @ {_num(sp * kk)}" + (f", ends @ {_num(se * kk)}" if se else "") + \
                    f" {self.ulen}"
                name = r.label or "no tag"
            key = (name, bars)
            if r is not None and key not in colors:
                colors[key] = STACK_COLORS[len(colors) % len(STACK_COLORS)]
            data.append({"frame": n, "story": fr.story, "title": self.title(n), "z0": z0, "z1": z1, "width": width, "section": secname,
                         "set": name, "label": "", "bars": bars, "ties": ties, "mine": mine,
                         "color": colors.get(key, "#7f8c8d"), "db": db,
                         "cover": (r.cover if r is not None else 0.04 / L) * L, "tie_sp": sp, "tie_sp_end": se,
                         "end_len": le, "end_len_top": le_top, "tie_d": td})
        cur_tab = self.tabs.currentWidget()
        cur = self.stack.index(cur_tab.frame) if cur_tab is not None else -1
        for n, t in self.tab_of.items():  # (a storey shown without bars: told on its tab)
            i = self.tabs.indexOf(t)
            self.tabs.setTabText(i, self.title(n) + ("" if self.gets_bars(n) else " · no bars"))
        # (2026-12-11: the levels in the unit of the coordinates - they were in the model's)
        self.stack_view.set_data(data, cur, self.du.label("coordinates"), self.du.factor("coordinates") / L)
        sc = self.stack_scroll
        need = self.stack_view.minimumWidth() + sc.verticalScrollBar().sizeHint().width() + 2 * sc.frameWidth() + 2
        if sc.minimumWidth() != need:
            sc.setMinimumWidth(need)
        for n, t in self.tab_of.items():
            r = self.column_value(n)
            secname = self._section_of(n)
            s = m.frame_sections.get(secname)
            shape = None
            if s is not None and s.t3:
                shape = section_shape(m, secname)  # (2026-12-16: round composites too; the steel in one)
            from ..model.reinforcement import hand_only_section
            hand_only = s is not None and hand_only_section(m, secname)
            if hand_only:  # (2026-12-15: a Section Designer outline - bars and ties by hand only)
                shape = section_shape(m, secname)
            circular = shape is not None and "d" in shape
            for w in (t.bars_2, t.bars_3, t.legs_2, t.legs_3):
                w.setEnabled(not circular and not hand_only)
            t.bars_total.setEnabled(circular or shape is None)
            t._form_bars.setRowVisible(t.bars_total, circular or shape is None)  # (only for a circle)
            t.ties_kind.model().item(1).setEnabled(circular)  # (2026-12-16: a spiral - round sections only)
            t.total.setText(str(r.bar_count(circular)))
            db = sizes[r.bar_size].diameter * L if r.bar_size in sizes else 0.0
            td = sizes[r.tie_size].diameter * L if r.tie_size in sizes else 0.0
            t.view.agg = r.aggregate * L
            t.view.set_free(r.pattern, [(b.y2 * L, b.y3 * L, sizes[b.size or r.bar_size].diameter * L
                                         if (b.size or r.bar_size) in sizes else 0.0) for b in r.free_bars],
                            next(iter(column_layout_problems(m, r, secname)), "").split(": ", 1)[-1],
                            self._hand_ties(r, secname))
            centres = _pattern_xy(m, r, s) if shape and r.pattern else []
            t.view.set_data(shape, r.bars_2, r.bars_3, r.bars_total, db, td, r.cover * L, r.tie_legs_2, r.tie_legs_3,
                            kk, self.ulen, pattern_xy=centres)
            for w in (t.bars_2, t.bars_3, t.bars_total):  # (face bars off: the counts are not used)
                w.setEnabled(w.isEnabled() and r.pattern)
            t.laps.setText("ld / lap class B (ACI 318-19 25.4, 25.5): " +
                           lengths_text(set_lengths(m, "Column", r, [secname]), kk, self.ulen, "Column"))

        self._show_problems(self._check_items())
        self._fill_joints()

    def _fill_joints(self):
        """Each tab's line of its joint with the column below (as the window has it now), and
        the rings of the joint shown redrawn from it."""
        pm = self.preview_model()
        kk = self.k / pm.units.factor("length")
        marked = getattr(self, "_marked", None)
        again = None
        for n, t in self.tab_of.items():
            i = self.stack.index(n)
            b_ = self.stack[i - 1] if i > 0 else None
            d = splice_details(pm, b_, n) if (b_ is not None and self.gets_bars(n)
                                              and own_bars(pm.frames[b_]) is not None) else None
            t.joint_item = None
            if d is None or (d["kind"] not in ("lap", "mechanical") and not d["problems"]):
                t.joint.hide()
                t.joint.setChecked(False)
                t.joint_review.hide()
                continue
            t.joint_item = {"joint": (b_, n), "data": d, "detail": splice_detail_lines(d, kk, self.ulen)}
            summary = splice_text(d, kk, self.ulen) if d["kind"] != "none" else "unresolved"
            t.joint.setText(f"Joint with {b_}: {summary}")
            t.joint.setToolTip("\n".join(t.joint_item["detail"] + ["Click: show its bars in both sections"]))
            t.joint.setVisible(True)
            if d["kind"] == "none":
                review = "Joint unresolved. Check bar sizes and development data in Checks."
            elif d["kind"] == "lap":
                review = "Lap is schematic. Verify offsets and clearance between the bars."
            elif d["problems"]:
                review = (f"Unmatched ends: {len(d['lower_alone'])} below, {len(d['upper_alone'])} above. "
                          "No sleeve at unmatched ends. See Checks for the joint.")
            else:
                review = "Alignment only. Verify splice size, strength and location."
            if d.get("inclined"):
                review += " Inclined bars. Check orientation and clearance."
            t.joint_review.setText(review)
            t.joint_review.setToolTip("\n".join(t.joint_item["detail"]))
            t.joint_review.show()
            if marked == (b_, n):
                again = t.joint_item
        if marked is not None:
            self._mark_joint(again)

    @staticmethod
    def problem_spots(text: str) -> list:
        """Where in its storey a problem is: "bottom" | "top" | "mid" | "all" (the whole column)."""
        t = text.lower()
        if "at the ends" in t:
            return ["bottom", "top"]
        if "at the bottom" in t:
            return ["bottom"]
        if "at the top" in t:
            return ["top"]
        if "beyond lo" in t:
            return ["mid"]
        return ["all"]

    def _show_problems(self, items):
        """The checks listed, and (2026-12-11) a red ring where each problem is: at the storey's
        end / middle / over it in the stack (only there - not on the section)."""
        self.checks.set_items(items)
        spots = {}
        for it in items:
            n = it.get("target")
            if it.get("severity") != WARNING or n not in self.tab_of:
                continue
            spots.setdefault(n, []).extend(self.problem_spots(it["text"]))
        self.stack_view.set_problems(spots)
        cur_tab = self.tabs.currentWidget()
        self._feed_overview(self.stack.index(cur_tab.frame) if cur_tab is not None else -1, spots)

    def _check_items(self) -> list:
        """The columns' problems (warnings) and the detailing notes at their floors (notes) -
        all of them worked out on :meth:`preview_model`: the sections and bars as they are in
        this window, not as they were saved."""
        m = self.preview_model()
        kk = self.k / m.units.factor("length")  # (m -> the unit shown)
        out = []
        for n in self.columns:  # (the bottom storey first, as the tabs read)
            if n not in self.tab_of or not self.gets_bars(n):
                continue
            r = own_bars(m.frames[n])
            where = self.title(n)
            conflict = cover_warning(r, self._project_cover, self.k, self.ulen)
            if conflict:
                out.append(check_item(where, conflict, n))
            for p in fit_problems(m, r, [m.frames[n].section]):
                out.append(check_item(where, f"do not fit - {p}", n))
            for p in column_seismic_problems(m, n, r):  # (seismic detailing: the spacing, lo)
                out.append(check_item(where, p, n))
            from ..model.reinforcement import column_spiral_problems, composite_column_problems
            for p in composite_column_problems(m, r, m.frames[n].section):  # (2026-12-16: AISC 360)
                out.append(check_item(where, p, n))
            for p in column_spiral_problems(m, r, m.frames[n].section):  # (a spiral: ACI 318-19 25.7.3)
                out.append(check_item(where, p, n))
            unheld = column_unheld_bars(m, r, m.frames[n].section) if r.free_bars else []
            if unheld:  # (2026-12-13: bars by hand at no corner of a tie drawn by hand)
                out.append(check_item(where, f"bars by hand at no tie: {', '.join(map(str, unheld[:10]))}" +
                                      (" ..." if len(unheld) > 10 else "") +
                                      " - check their lateral support (ACI 318-19 25.7.2.3)", n, INFO))
            i = self.stack.index(n)
            if i > 0:  # (the bars of the column below: how they go on into these)
                b_ = self.stack[i - 1]
                below = own_bars(m.frames[b_])
                if below is not None:
                    sp = splice_details(m, b_, n)
                    joint = {"joint": (b_, n), "detail": splice_detail_lines(sp, kk, self.ulen), "data": sp}
                    for p in sp["problems"]:
                        out.append(dict(check_item(where, f"splice with {b_} below: {p}", n), **joint))
                    if sp["kind"] == "mechanical" or (sp["kind"] == "lap" and (sp["sizes"][0] != sp["sizes"][1]
                                                                            or sp.get("governs"))):
                        out.append(dict(check_item(where, f"{sp['sizes'][0]} below, {sp['sizes'][1]} here: "
                                                          f"{splice_text(sp, kk, self.ulen)}", n, INFO), **joint))
            if i + 1 < len(self.stack):
                up_ = self.stack[i + 1]
                if own_bars(m.frames[up_]) is None or not is_concrete_frame(m, up_):
                    # (nothing above to go on with - a steel column, one without bars: said)
                    for line in column_splice(m, n, up_)["notes"]:
                        out.append(check_item(where, line, n, INFO))
                # (the column above another size: ACI 318-19 10.7.4 - a concrete one with bars)
                for line in offset_notes(m, n, up_, m.frames[n].section, m.frames[up_].section, self.k, self.ulen):
                    out.append(check_item(where, line, n, INFO))
        return out

    def _joint_pressed(self, t, on: bool):
        for other in self.tab_of.values():
            if other is not t:
                other.joint.setChecked(False)
        self._mark_joint(getattr(t, "joint_item", None) if on else None)

    def _mark_joint(self, item: Optional[dict]):
        """A row of a joint clicked: the bars below and above that are on one line ringed in
        the sections of both storeys, a cross on each bar that has no partner (P-I)."""
        joint = (item or {}).get("joint")
        self._marked = joint
        self.joint_details.setVisible(bool(joint))
        for t in self.tab_of.values():
            t.view.set_marks([])
            t.joint.setChecked(bool(joint and t.frame == joint[1]))
        w3 = getattr(self.parent(), "_rebar_3d", None) if self.parent() is not None else None
        pending = False
        if w3 is not None:
            try:
                # The section preview is live. Never mark a previous design
                # in a separate 3-D view as if it showed the pending edits.
                pending = bool(joint and item["data"] != splice_details(self.model, *joint))
                w3.mark_joint(*(joint if joint and not pending else (None, None)))
            except RuntimeError:  # (the 3-D window has closed)
                pending = False
        if not joint:
            self.joint_details.clear()
            return
        d = item["data"]
        lower, upper = joint
        caption = (f"{lower} / {upper}   |   {len(d['in_line'])} in line   |   "
                   f"Unpaired (x): {len(d['lower_alone'])} below, {len(d['upper_alone'])} above")
        if pending:
            caption += "   |   Preview only. Rebar 3D shows the model before edits."
        lines = item["detail"]
        # Put the governing length and room first. Keep the complete,
        # selectable record accessible without hovering a tooltip.
        first = [s for s in lines if "before rounding" in s or s.startswith("room ")]
        text = "\n".join([caption] + first + [s for s in lines if s not in first])
        if self.joint_details.toPlainText() != text:
            self.joint_details.setPlainText(text)
        marks = {lower: [(a[0], a[1], "paired") for a, _b in d["in_line"]] + [(y2, y3, "alone") for y2, y3 in d["lower_alone"]],
                 upper: [(b[0], b[1], "paired") for _a, b in d["in_line"]] + [(y2, y3, "alone") for y2, y3 in d["upper_alone"]]}
        for n, other in ((lower, upper), (upper, lower)):
            if n in self.tab_of:
                alone = sum(1 for _y2, _y3, k in marks[n] if k == "alone")
                self.tab_of[n].view.set_marks(marks[n], f"joint with {other}: {len(d['in_line'])} in line" +
                                              (f", {alone} alone (x)" if alone else ""))

    def joint_items(self) -> list:
        """The rows of the checks that are about a joint (each with its lower and upper column)."""
        return [it for it in self.checks.items if it.get("joint")]

    def done(self, r):
        if getattr(self, "_marked", None):
            self._mark_joint(None)
        if self._store is not None:
            self._store.setValue("column_rebar/checks_open", bool(self.checks.is_open()))
        super().done(r)

    # ------------------------------------------------------------------- OK
    def accept(self):
        values = {n: self.column_value(n) for n in self.columns if self.gets_bars(n)}
        values = {n: v for n, v in values.items()  # (a storey only shown, unchanged: left as it is)
                  if n in self.picked or n in self.edited or self._as_was.get(n) != v}
        sections = dict(self.section_changes)
        tag, locked = self.stack_tag()
        removed = [n for n in self.columns if n in self.cleared and own_bars(self.model.frames[n]) is not None]
        others = [n for n in self.stack if n not in values and n not in removed]

        def change(model):
            for n, r in values.items():
                model.frames[n].rebar = r
                model.frames[n].reinforcement = None  # (a column's own bars: no rebar set)
            for n in removed:  # (Remove Bars: none - to be designed)
                model.frames[n].rebar = None
                model.frames[n].reinforcement = None
            if tag:  # (one tag for the column: its other storeys with bars too)
                for n in others:
                    r = own_bars(model.frames[n])
                    if r is not None and model.frames[n].rebar is r:
                        r.label, r.tag_locked = tag, locked
            for n, sec in sections.items():
                if n in model.frames and sec in model.frame_sections:
                    model.frames[n].section = sec
        try:
            if sections:
                with self.doc.named("Column Rebar"):
                    self.doc.edit(change, "model")
            else:
                with self.doc.named("Column Rebar"):
                    self.doc.edit_design(change, "design")
        except Exception as exc:  # (a locked reference, the analysis running ...)
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), str(exc))
            return
        super().accept()
