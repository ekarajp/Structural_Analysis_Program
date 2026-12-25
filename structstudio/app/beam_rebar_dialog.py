"""Design > Concrete Frame Design > Add/Edit Beam Rebar (2026-12-09): the bars of the selected
beams, as a property of the beams - span by span along one beam line.

The whole beam line is shown (2026-12-11), opened at the spans of the beams selected (a span
drawn in pieces: all of them selected, else told; one beam line).  Each span has a tab with
its section, tag, what its two ends are (from the model - its supports, end releases and
restraints: changed there, not here), how far its top bars reach from each support, where its
extra bottom bars stop, how far its closer stirrups go, and a card for each section (numbered
along the spans shown: start support, midspan, end support; a cantilever one).  Over a support
that takes moment the top bars of the two sides are one set of bars: edited on one side, the
other follows - a span beyond the ones shown too (on OK).  What all the spans share
(materials, cover, aggregate, status) is above; the elevation (to scale, the supports and grid
lines as they are, the span picked shaded) between."""
from __future__ import annotations

import copy
from typing import Dict, List, Optional

from PySide6 import QtCore, QtGui, QtWidgets

from ..display_units import DisplayUnits
from ..model.beam_lines import beam_lines
from ..model.beam_rebar import (hand_bar_problems, BOTTOM_CUT_RULES, CANTILEVER_TITLE, KIND_TITLES, MOMENT, PINNED, REACH_RULES,
                                SPAN_ZONES, STIRRUP_ZONES, ZONE_TITLES, Span, SpanRebar, bottom_into_support,
                                bottom_layout, end_info, facing_zone, follow_masters, read_span, resolve_ref,
                                span_fit_problems, span_leg_problems, span_title, spans_of, stirrup_layout, write_span, zone_keys,
                                zone_layout, zone_ref)
from ..model.rebar_defaults import default_cover
from .reinforcement_dialogs import cover_warning
from .checks_panel import INFO, WARNING, ChecksPanel, item as check_item
from ..model.seismic import beam_zone_limits, frame_kind, round_down, seismic_on, span_seismic_problems
from ..model.reinforcement import BeamZone, leg_bars, apply_corners, is_concrete_frame, lengths_text, max_layers, set_lengths
from .beam_elevation import ElevationScroll, SpanElevationView, build_drawing, zone_color
from .reinforcement_dialogs import (NO_CHECK, LengthBox, PositionPanel, _concrete_sections, _first, _fit_to_screen,
                                    _natural, default_set, rebar_materials, support_geometry, watch_edits)


def default_span(model) -> SpanRebar:
    """The bars a span starts from: the project's usual sizes."""
    d = default_set(model, "Beam", "x")
    z = d.zones.get("mid") or BeamZone()
    return SpanRebar(long_material=d.long_material, tie_material=d.tie_material, cover=d.cover,
                     corner_top=d.corner_top, corner_bottom=d.corner_bottom,
                     zones={k: copy.deepcopy(z) for k in SPAN_ZONES}, locked=bool(d.long_material))


def pick_spans(model, frames: List[str], gaps_ok: bool = False):
    """(spans, frames left out) for the selected ``frames``: the concrete beams' spans along one
    beam line, one after the other (``gaps_ok``: or not), each span whole (a span drawn in
    pieces: all of them) - ValueError saying why not."""
    beams = [f for f in frames if f in model.frames and model.frames[f].type == "Beam"]
    other = [f for f in beams if not is_concrete_frame(model, f)]
    beams = [f for f in beams if f not in other]
    if not beams:
        raise ValueError("No concrete beam selected")
    lines = beam_lines(model, beams)
    spans, lost = spans_of(model, beams, lines)
    if not spans:
        raise ValueError(f"Selected beams are in no span (no support on their line): {', '.join(lost[:8])}")
    if len({id(s.line) for s in spans}) > 1:
        firsts = sorted({s.line.frames[0] for s in spans}, key=_natural)
        raise ValueError(f"Selected beams are on {len(firsts)} beam lines ({', '.join(firsts[:6])}): "
                         f"select one line")
    chosen = set(beams)
    for sp in spans:
        missing = [f for f in sp.frames if f not in chosen]
        if missing:
            raise ValueError(f"{span_title(model, sp)} is one span drawn in {len(sp.frames)} pieces "
                             f"({', '.join(sp.frames)}): select {', '.join(missing)} too")
    idx = sorted(s.index for s in spans)
    gap = [i for i in range(idx[0], idx[-1] + 1) if i not in idx]
    if gap and not gaps_ok:
        miss = Span(spans[0].line, gap[0])
        raise ValueError(f"Selected spans are not one after the other: select {span_title(model, miss)} too")
    return spans, lost + other


def whole_line(model, picked: List[Span]) -> List[Span]:
    """(2026-12-11) The spans of the beam line ``picked`` is on - all of it, as far as its spans
    are concrete beams on either side of those picked."""
    line = picked[0].line

    def concrete(i):
        fs = line.segment_frames(i)
        return bool(fs) and all(f in model.frames and model.frames[f].type == "Beam" and is_concrete_frame(model, f)
                                for f in fs)
    lo, hi = min(sp.index for sp in picked), max(sp.index for sp in picked)
    while lo > 0 and concrete(lo - 1):
        lo -= 1
    while hi < len(line.segments) - 1 and concrete(hi + 1):
        hi += 1
    return [Span(line, i) for i in range(lo, hi + 1)
            if i in {sp.index for sp in picked} or concrete(i)]


class LineOverview(QtWidgets.QWidget):
    """The whole of the spans shown, small, with a box round the part the elevation shows -
    there only when the elevation (to scale) is longer than the window; a click or a drag moves
    the elevation there."""

    moved = QtCore.Signal(float)  # (the station to centre the elevation on)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(66)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.length = 0.0
        self.spans: List[tuple] = []  # (start, end, title, depth m)
        self.supports: List[tuple] = []  # (station, kind)
        self.grids: List[tuple] = []  # (station, name)
        self.window = (0.0, 0.0)
        self.setToolTip("Click or drag to move the view")

    def set_data(self, length, spans, supports, grids=()):
        self.length, self.spans, self.supports, self.grids = length, spans, supports, list(grids)
        self.update()

    def set_window(self, a, b):
        self.window = (a, b)
        self.update()

    def _x(self, st):
        m = 14
        return m + (self.width() - 2 * m) * (st / self.length if self.length else 0.0)

    def _st(self, x):
        m = 14
        return (x - m) / max(1.0, self.width() - 2 * m) * self.length

    def mousePressEvent(self, ev):
        self.moved.emit(self._st(ev.position().x()))

    def mouseMoveEvent(self, ev):
        if ev.buttons() & QtCore.Qt.LeftButton:
            self.moved.emit(self._st(ev.position().x()))

    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        pal = self.palette()
        fg = pal.color(QtGui.QPalette.WindowText)
        p.fillRect(self.rect(), pal.color(QtGui.QPalette.Base))
        if self.length <= 0:
            return
        hmax = max([d for *_r, d in self.spans] or [0.5]) or 0.5
        y0, hpx = 36, 16
        f = p.font()
        f.setPointSizeF(max(7.0, f.pointSizeF() - 1.5))
        p.setFont(f)
        fm = p.fontMetrics()
        # the grid lines: a bubble over a dash-dot line through the beam
        dim = QtGui.QColor(fg)
        dim.setAlpha(150)
        for st, name in self.grids:
            x = self._x(st)
            p.setPen(QtGui.QPen(dim, 0.8, QtCore.Qt.DashDotLine))
            p.drawLine(QtCore.QPointF(x, 16), QtCore.QPointF(x, y0 + hpx + 6))
            p.setPen(QtGui.QPen(fg, 0.9))
            p.setBrush(pal.color(QtGui.QPalette.Base))
            p.drawEllipse(QtCore.QPointF(x, 9), 7.5, 7.5)
            p.setBrush(QtCore.Qt.NoBrush)
            p.drawText(QtCore.QRectF(x - 7.5, 1.5, 15, 15), QtCore.Qt.AlignCenter,
                       fm.elidedText(str(name), QtCore.Qt.ElideRight, 14))
        for a, b, title, d in self.spans:
            rc = QtCore.QRectF(self._x(a), y0, self._x(b) - self._x(a), max(4.0, hpx * d / hmax))
            p.fillRect(rc, QtGui.QColor(200, 200, 200))
            p.setPen(QtGui.QPen(fg, 0.8))
            p.drawRect(rc)
            t = fm.elidedText(title, QtCore.Qt.ElideRight, int(max(8, rc.width() - 4)))
            p.drawText(QtCore.QRectF(rc.left(), y0 - 17, rc.width(), 15), QtCore.Qt.AlignCenter, t)
        for st, kind in self.supports:
            x = self._x(st)
            p.fillRect(QtCore.QRectF(x - 2, y0 - 4, 4, hpx + 10), QtGui.QColor(110, 110, 110))
        a, b = self.window
        if b > a:
            box = QtCore.QRectF(self._x(max(0.0, a)), 1, self._x(min(self.length, b)) - self._x(max(0.0, a)),
                                self.height() - 2)
            p.setPen(QtGui.QPen(QtGui.QColor("#c0392b"), 2.0))
            p.setBrush(QtGui.QColor(192, 57, 43, 30))
            p.drawRect(box)


def _rule_box(rules, value):
    cb = QtWidgets.QComboBox()
    for key, t in rules:
        cb.addItem(t, key)
    cb.setCurrentIndex(max(0, cb.findData(value)))
    return cb


class _SpanTab(QtWidgets.QWidget):
    """One span: its section and tag, its ends (from the model), its lengths, a card for each of
    its sections (numbered along the spans shown), its notes."""

    def __init__(self, dialog, span: Span, r: SpanRebar, numbers: Dict[str, int]):
        super().__init__()
        self.dialog, self.span = dialog, span
        m, k, u = dialog.model, dialog.k, dialog.ulen
        self._loading = True
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.setSpacing(4)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Section"))
        self.section = QtWidgets.QComboBox()
        self.section.setMinimumWidth(130)
        self.section.setToolTip("Changes the model on OK")
        row.addWidget(self.section)
        self.new_section_btn = QtWidgets.QPushButton("New Section...")
        self.new_section_btn.setToolTip("New section from this one, for this span")
        row.addWidget(self.new_section_btn)
        # (2026-12-15) this span given no bars on OK (Restore: as before)
        self.remove_btn = QtWidgets.QPushButton("Remove Bars")
        self.remove_btn.setToolTip("No bars for this span on OK")
        self.remove_btn.clicked.connect(lambda: dialog._remove_bars(self))
        row.addWidget(self.remove_btn)
        # (2026-12-15) bars placed by hand, each with its own length (a cut anywhere)
        self.length_btn = QtWidgets.QPushButton("Manual Rebar...")
        self.length_btn.setToolTip("Bars and stirrups placed by hand: where, how long, hooks, @")
        self.length_btn.clicked.connect(lambda: dialog._edit_hand(self, None))
        row.addWidget(self.length_btn)
        self.section_note = QtWidgets.QLabel("")
        row.addWidget(self.section_note)
        self.hand_note = QtWidgets.QLabel("By hand only")
        self.hand_note.setToolTip("Section Designer section: bars and stirrups placed by hand (Manual Rebar...)")
        self.hand_note.setStyleSheet("color: #8e44ad; font-weight: bold;")
        self.hand_note.setVisible(False)
        row.addWidget(self.hand_note)
        row.addSpacing(18)
        row.addWidget(QtWidgets.QLabel("Tag"))
        self.tag = QtWidgets.QLineEdit(r.label or "")
        self.tag.setMaxLength(20)
        self.tag.setPlaceholderText("Auto Tag")
        self.tag.setMaximumWidth(120)
        row.addWidget(self.tag)
        self.tag_lock = QtWidgets.QCheckBox("Lock tag")
        self.tag_lock.setChecked(bool(r.tag_locked))
        self.tag.textEdited.connect(lambda t: self.tag_lock.setChecked(bool(t)))
        row.addWidget(self.tag_lock)
        row.addSpacing(18)
        # (the ends from the model: short here, their reasons in the tooltip)
        self.ends = QtWidgets.QLabel("")
        row.addWidget(self.ends)
        row.addStretch(1)
        lay.addLayout(row)
        # (the lengths: one line folded, the rules when opened - most spans keep the typical ones)
        self.lengths_btn = QtWidgets.QToolButton()
        self.lengths_btn.setCheckable(True)
        self.lengths_btn.setAutoRaise(True)
        self.lengths_btn.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.lengths_btn.setArrowType(QtCore.Qt.RightArrow)
        self.lengths_box = QtWidgets.QWidget(self)  # (in its window before it is shown)
        grid = QtWidgets.QGridLayout(self.lengths_box)
        grid.setContentsMargins(16, 0, 0, 0)
        self.reach_start = _rule_box(REACH_RULES, r.start_reach)
        self.reach_start_len = LengthBox(m, k, u, 0.10, 20.0, 0.05)
        self.reach_start_len.set_model_value(r.start_reach_len or 1.5 / m.units.factor("length"))
        self.reach_end = _rule_box(REACH_RULES, r.end_reach)
        self.reach_end_len = LengthBox(m, k, u, 0.10, 20.0, 0.05)
        self.reach_end_len.set_model_value(r.end_reach_len or 1.5 / m.units.factor("length"))
        self.bottom_cut = _rule_box(BOTTOM_CUT_RULES, r.bottom_cut)
        self.bottom_cut_len = LengthBox(m, k, u, 0.05, 10.0, 0.05)
        self.bottom_cut_len.set_model_value(r.bottom_cut_len or 0.75 / m.units.factor("length"))
        self.stirrup_zone = _rule_box(STIRRUP_ZONES, r.stirrup_zone)
        self.stirrup_len = LengthBox(m, k, u, 0.10, 10.0, 0.05)
        self.stirrup_len.set_model_value(r.stirrup_len or 1.2 / m.units.factor("length"))
        rows = [("Top bars, start", self.reach_start, self.reach_start_len),
                ("Top bars, end", self.reach_end, self.reach_end_len),
                ("Bottom extra bars cut", self.bottom_cut, self.bottom_cut_len),
                ("Support stirrups", self.stirrup_zone, self.stirrup_len)]
        self._seismic = seismic_on(m)
        if not self._seismic:  # (no closer zone: each section's stirrups over its own zone)
            rows = rows[:3]
        if span.kind == "cantilever":
            rows = []  # (one zone, its whole length: no reach, cut-off or closer stirrups to set)
        for i, (t, cb, box) in enumerate(rows):
            grid.addWidget(QtWidgets.QLabel(t), i // 2, (i % 2) * 3)
            grid.addWidget(cb, i // 2, (i % 2) * 3 + 1)
            grid.addWidget(box, i // 2, (i % 2) * 3 + 2)
            box.setToolTip("From support centre (stirrups: from face)")
            cb.currentIndexChanged.connect(self._rules)
            box.valueChanged.connect(dialog.schedule_redraw)
            box.valueChanged.connect(lambda *_a: self._summary())
        grid.setColumnStretch(6, 1)
        if rows:
            lay.addWidget(self.lengths_btn)
            lay.addWidget(self.lengths_box)
        self.lengths_btn.toggled.connect(self._fold)
        self._fold(dialog._lengths_open)
        self.lengths_btn.setChecked(dialog._lengths_open)
        host = QtWidgets.QWidget()
        col = QtWidgets.QVBoxLayout(host)
        col.setContentsMargins(0, 0, 0, 0)
        cards = QtWidgets.QHBoxLayout()
        col.addLayout(cards)
        self.panels: Dict[str, PositionPanel] = {}
        for zk in zone_keys(span):
            pos = "cant_supp" if span.kind == "cantilever" else {"start": "end", "mid": "mid", "end": "interior"}[zk]
            title = f"Section {numbers.get(zk, 0)} · " + (CANTILEVER_TITLE if span.kind == "cantilever"
                                                            else ZONE_TITLES[zk])
            pn = PositionPanel(pos, dialog, title=title, key=zk, compact=True)
            pn.setTitle("")  # (the title on the Master line: a line less)
            pn.title_label = QtWidgets.QLabel(title)
            pn.title_label.setStyleSheet(f"color: {zone_color(span, zk)}; font-weight: bold;")
            pn.setMinimumWidth(380)
            pn.copy_from.setVisible(False)
            pn.top_stack.lock_corner_count(bool(getattr(r, "corners", True)))
            pn.bottom_stack.lock_corner_count(bool(getattr(r, "corners", True)))
            pn.set_value(r.zones.get(zk) or BeamZone(), dialog._long_default, dialog._tie_default,
                         dialog._sp_default)
            pn.changed.connect(lambda zk=zk: dialog._panel_changed(self, zk))
            link = QtWidgets.QHBoxLayout()
            link.addWidget(pn.title_label)
            link.addSpacing(8)
            pn.master_box = QtWidgets.QCheckBox("Master")
            pn.master_box.setToolTip("Other sections can be the same as this one")
            pn.same_box = QtWidgets.QComboBox()
            pn.same_box.setToolTip("Same bars as a master section (follows it)")
            link.addWidget(pn.master_box)
            link.addWidget(pn.same_box, 1)
            # (2026-12-15) the bars placed by hand at this section
            pn.hand_btn = QtWidgets.QPushButton("Edit Bars...")
            pn.hand_btn.setToolTip("Bars placed by hand at this section (as far as its bars run)")
            pn.hand_btn.clicked.connect(lambda _=False, zk=zk: dialog._edit_hand(self, zk))
            link.addWidget(pn.hand_btn)
            pn.layout().insertLayout(0, link)
            pn.master_box.toggled.connect(lambda on, zk=zk: dialog._master_toggled(self, zk, on))
            pn.same_box.activated.connect(lambda *_a, zk=zk: dialog._same_chosen(self, zk))
            cards.addWidget(pn, 1)
            self.panels[zk] = pn
        for pn in self.panels.values():
            pn.view.group = [q.view for q in self.panels.values()]
        self.stirrup_info = QtWidgets.QLabel("")
        self.stirrup_info.setWordWrap(True)
        self.laps = QtWidgets.QLabel("")  # (the problems: the window's Checks panel)
        self.laps.setWordWrap(True)
        self.stirrup_info.setVisible(False)  # (the lengths: on the Lengths line's tooltip - the chains show them)
        for w in (self.stirrup_info, self.laps):
            col.addWidget(w)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setWidget(host)
        lay.addWidget(scroll, 1)
        self.section.activated.connect(lambda *_: dialog._section_chosen(self))
        self.new_section_btn.clicked.connect(lambda: dialog._new_section(self))
        self.tag.textChanged.connect(dialog.schedule_redraw)
        self._rules()
        self._loading = False

    def _fold(self, open_: bool):
        self.lengths_box.setVisible(bool(open_))
        self.lengths_btn.setArrowType(QtCore.Qt.DownArrow if open_ else QtCore.Qt.RightArrow)
        self.dialog._lengths_open = bool(open_)
        self._summary()

    def _summary(self):
        """The folded line: each rule as chosen (a length of one's own: its value)."""
        def txt(cb, box):
            if cb.currentData() == "custom":
                return box.text().strip()
            return cb.currentText().split(" (")[0]
        parts = [txt(self.reach_start, self.reach_start_len), txt(self.reach_end, self.reach_end_len)]
        top = parts[0] if parts[0] == parts[1] else f"{parts[0]} / {parts[1]}"
        stir = f" · stirrups {txt(self.stirrup_zone, self.stirrup_len)}" if getattr(self, "_seismic", True) else ""
        self.lengths_btn.setText(f"Lengths: top {top} · bottom cut {txt(self.bottom_cut, self.bottom_cut_len)}{stir}")

    def _rules(self, *_):
        for cb, box in ((self.reach_start, self.reach_start_len), (self.reach_end, self.reach_end_len),
                        (self.bottom_cut, self.bottom_cut_len), (self.stirrup_zone, self.stirrup_len)):
            box.setVisible(cb.currentData() == "custom")
        if hasattr(self, "lengths_btn"):
            self._summary()
        if not getattr(self, "_loading", True):
            self.dialog.schedule_redraw()

    def read(self, r: SpanRebar):
        """This tab's values into ``r`` (along the line)."""
        r.zones = {zk: pn.value() for zk, pn in self.panels.items()}
        mid = r.zones.get("mid") if self.dialog.corners.get(self.span.key(), True) else None
        if mid is not None:  # (the corner sizes: the midspan's)
            if mid.top.count and mid.top.size:
                r.corner_top = mid.top.size
            if mid.bottom.count and mid.bottom.size:
                r.corner_bottom = mid.bottom.size
        r.start_reach, r.end_reach = self.reach_start.currentData(), self.reach_end.currentData()
        r.start_reach_len, r.end_reach_len = self.reach_start_len.model_value(), self.reach_end_len.model_value()
        r.bottom_cut, r.bottom_cut_len = self.bottom_cut.currentData(), self.bottom_cut_len.model_value()
        r.stirrup_zone, r.stirrup_len = self.stirrup_zone.currentData(), self.stirrup_len.model_value()
        r.start_kind = r.end_kind = ""
        r.label = self.tag.text().strip()
        r.tag_locked = bool(r.label) and self.tag_lock.isChecked()


class BeamRebarDialog(QtWidgets.QDialog):
    """The bars of the spans of the selected beams (one line, one after the other)."""

    def __init__(self, doc, frames: List[str], parent=None):
        super().__init__(parent)
        self.doc, self.model = doc, doc.model
        m = self.model
        # (2026-12-11) the whole beam line, however many of its spans were selected - the
        # window opens at those selected; a span shown without bars gets them only when edited
        picked, self.left_out = pick_spans(m, list(frames), gaps_ok=True)
        self.picked = [sp.key() for sp in picked]
        self.spans = whole_line(m, picked)
        self.line = self.spans[0].line
        self.edited: set = set()
        self.cleared: set = set()  # (2026-12-15) the spans given no bars on OK (Remove Bars)
        self.du = DisplayUnits.of(m)
        self.k = self.du.factor("section_dim")
        self.ulen = self.du.label("section_dim")
        self.section_changes: Dict[str, str] = {}
        self._loading = True
        self._syncing = False
        self._redraw_due = False
        self._long_default = _first(m, "DB16", "#5", "H16", "D16")
        self._tie_default = _first(m, "RB9", "DB10", "#3", "H10")
        self._sp_default = 0.15 / m.units.factor("length")
        self.supports = support_geometry(m, self.line)
        # the bars being edited, along the line, by span (a tab reads into these)
        self.work: Dict[tuple, SpanRebar] = {}
        fresh = []
        for sp in self.spans:
            r = read_span(m, sp)
            if r is None:
                fresh.append(sp.key())
            r = copy.deepcopy(r) if r is not None else default_span(m)
            r.start_kind = r.end_kind = ""  # (the ends: from the model only)
            apply_corners(r)
            self.work[sp.key()] = r
        self.had = {sp.key() for sp in self.spans if sp.key() not in fresh}  # (spans with bars)
        # (2026-12-15) the bars placed by hand of each span (along the line), as edited here
        self.hand: Dict[tuple, list] = {sp.key(): copy.deepcopy(self.work[sp.key()].hand_bars) for sp in self.spans}
        self.hand_ties: Dict[tuple, list] = {sp.key(): copy.deepcopy(self.work[sp.key()].hand_ties)
                                             for sp in self.spans}
        # (2026-12-15) each span's corner bars: in its sections' 1st layers, or off
        self.corners: Dict[tuple, bool] = {sp.key(): bool(getattr(self.work[sp.key()], "corners", True))
                                           for sp in self.spans}
        self.ends = {sp.key(): end_info(m, sp) for sp in self.spans}
        # master sections and the sections the same as one (by the master's name: zone_ref)
        self._span_of = {sp.key(): sp for sp in self.spans}
        self._ref_of = {(sp.key(), zk): zone_ref(m, sp, zk) for sp in self.spans for zk in zone_keys(sp)}
        self._key_of_ref = {v: k for k, v in self._ref_of.items()}
        self.masters = {(sp.key(), zk) for sp in self.spans for zk in self.work[sp.key()].masters
                        if (sp.key(), zk) in self._ref_of}
        self.links: Dict[tuple, str] = {}
        for sp in self.spans:
            for zk, ref in self.work[sp.key()].same_as.items():
                tgt = self._key_of_ref.get(ref)
                if (sp.key(), zk) in self._ref_of and (tgt is None or tgt in self.masters) and \
                        (sp.key(), zk) not in self.masters:
                    self.links[(sp.key(), zk)] = ref
        self._unlinked: List[tuple] = []
        # a span without bars starts, over a support that takes moment, from the top bars the
        # span beyond has there (one set of bars over a support)
        for sp in self.spans:
            if sp.key() not in fresh:
                continue
            r = self.work[sp.key()]
            for side, e in enumerate(self.ends[sp.key()]):
                nxt = e["next"]
                if e["kind"] != MOMENT or nxt is None or nxt.key() in fresh:
                    continue
                o = self.work.get(nxt.key()) or read_span(m, nxt)
                theirs = o.zones.get(facing_zone(nxt, 1 - side)) if o is not None else None
                if theirs is not None and theirs.top_layers():
                    z = r.zone(facing_zone(sp, side))
                    z.set_layers(copy.deepcopy(theirs.top_layers()), z.bottom_layers())
            apply_corners(r)
        # the sections, numbered along the spans shown
        # a new span with seismic detailing on: its support stirrups at the frame's limit
        # (rounded down to 25 mm) - the midspan's as usual
        if seismic_on(m):
            Lm = m.units.factor("length")
            for sp in self.spans:
                if sp.key() not in fresh:
                    continue
                r = self.work[sp.key()]
                for zk in [k for k in zone_keys(sp) if k != "mid" or sp.kind == "cantilever"]:
                    lim = beam_zone_limits(m, r, m.frames[sp.frames[0]].section, zk)
                    if lim is not None and r.zones.get(zk) is not None:
                        r.zones[zk].stirrup_spacing = min(r.zones[zk].stirrup_spacing or 1e9,
                                                          round_down(lim[0]) / Lm)
        self.numbers: Dict[tuple, int] = {}
        n = 0
        for sp in self.spans:
            for zk in zone_keys(sp):
                n += 1
                self.numbers[(sp.key(), zk)] = n
        lead = next((k for k in self.picked if k in self.had),
                    next((sp.key() for sp in self.spans if sp.key() in self.had), self.picked[0]))
        self._lead = lead
        first = self.work[lead]  # (what the spans share: from a span selected, with bars)
        self.setWindowTitle("Beam Rebar")
        # (2026-12-09: the window kept small - room for the design to come; what the user set
        # here - the elevation's height, the lengths open - kept in the program settings)
        store = getattr(parent, "settings_store", None)
        self._store = store() if callable(store) else None
        self._lengths_open = self._setting("lengths_open", False, bool)
        from .fit import scroll_page
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(8, 6, 8, 6)
        outer.setSpacing(4)
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.page_scroll = scroll_page(page)
        outer.addWidget(self.page_scroll, 1)
        ln = self.line
        head = QtWidgets.QLabel(f"Beam line {ln.frames[0]}{' ... ' + ln.frames[-1] if len(ln.frames) > 1 else ''}"
                                f"{' (' + str(ln.story) + ')' if ln.story else ''}: "
                                + ", ".join(span_title(m, s) for s in self.spans))
        f = head.font()
        f.setBold(True)
        f.setPointSizeF(f.pointSizeF() + 1)
        head.setFont(f)
        head.setWordWrap(True)
        head_row = QtWidgets.QHBoxLayout()
        head_row.addWidget(head, 1)
        seis = QtWidgets.QLabel(f"Seismic: {frame_kind(m)} frame" if seismic_on(m) else "Non-seismic")
        seis.setEnabled(False)
        seis.setToolTip("Define > Project Settings")
        head_row.addWidget(seis)
        head_row.addSpacing(12)
        self.fit_line = QtWidgets.QCheckBox("Fit width")
        self.fit_line.setToolTip("The elevation fitted to the window's width")
        head_row.addWidget(self.fit_line)
        lay.addLayout(head_row)
        if self.left_out:
            note = QtWidgets.QLabel(f"Not shown (another beam line, or not concrete): {', '.join(self.left_out[:8])}")
            note.setWordWrap(True)
            lay.addWidget(note)
        # what the spans shown share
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
        self._project_cover = default_cover(m, "Beam")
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
        self.cover.setToolTip("Clear cover to the stirrups")
        self.aggregate.setToolTip("Max aggregate size")
        (self.lock if first.locked else self.unlock).setChecked(True)
        fields = (("Longitudinal bars", self.long_mat), ("Stirrups", self.tie_mat),
                  ("Cover", self.cover_w), ("Aggregate", self.aggregate))
        for index, (label, field) in enumerate(fields):
            row, col = divmod(index, 2)
            grid.addWidget(QtWidgets.QLabel(label), row, col * 2)
            grid.addWidget(field, row, col * 2 + 1)
        grid.addWidget(self.lock, 0, 4)
        grid.addWidget(self.unlock, 1, 4)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        lay.addLayout(grid)
        self.split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        top_w = QtWidgets.QWidget()
        top_l = QtWidgets.QVBoxLayout(top_w)
        top_l.setContentsMargins(0, 0, 0, 0)
        self.overview = LineOverview()
        self.overview.setVisible(False)
        top_l.addWidget(self.overview)
        self.elev = SpanElevationView()
        self.elev_scroll = ElevationScroll(self.elev)
        # The elevation has a minimum drawing height of its own. Leave room
        # for the long-line scrollbar even with the checks expanded.
        min_height = self.elev.minimumHeight() + self.elev_scroll.horizontalScrollBar().sizeHint().height() + 12
        self.elev_scroll.setMinimumHeight(max(min_height, 12 * self.fontMetrics().height()))
        self.elev.setToolTip("To scale - click a span to edit it")
        top_l.addWidget(self.elev_scroll, 1)
        self.split.addWidget(top_w)
        self.tabs = QtWidgets.QTabWidget()
        self.tab_of: Dict[tuple, _SpanTab] = {}
        self._holders: Dict[tuple, QtWidgets.QWidget] = {}
        for sp in self.spans:
            holder = QtWidgets.QWidget()
            QtWidgets.QVBoxLayout(holder).setContentsMargins(0, 0, 0, 0)
            self._holders[sp.key()] = holder
            secs = sorted({m.frames[f_].section for f_ in sp.frames}, key=_natural)
            self.tabs.addTab(holder, f"{span_title(m, sp)} ({', '.join(secs)})")
        self._tab_titles = [self.tabs.tabText(i) for i in range(self.tabs.count())]
        self.tabs.setMinimumHeight(max(240, 12 * self.fontMetrics().height()))
        self.split.addWidget(self.tabs)
        # (2026-12-09) the checks: what is wrong, where, and the clause - one line folded
        self.checks = ChecksPanel(open_=self._setting("checks_open", False, bool))
        self.checks.picked.connect(self._check_picked)
        self.split.setStretchFactor(0, 0)
        self.split.setStretchFactor(1, 1)
        self.split.setChildrenCollapsible(False)
        lay.addWidget(self.split, 1)
        # Keep the check verdict visible when the elevation and editors need scrolling.
        outer.addWidget(self.checks)
        foot = QtWidgets.QLabel(f"{NO_CHECK[0].upper()}{NO_CHECK[1:]}.")
        foot.setEnabled(False)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        bottom = QtWidgets.QHBoxLayout()  # (the note beside the buttons: one line)
        bottom.addWidget(foot, 1)
        bottom.addWidget(bb)
        foot.setWordWrap(True)
        outer.addLayout(bottom)
        for w in (self.cover, self.aggregate):
            w.valueChanged.connect(self.schedule_redraw)
        self.cover_own.toggled.connect(self._cover_own_toggled)
        self.cover_own.toggled.connect(self.schedule_redraw)
        self.fit_line.toggled.connect(self._fit_toggled)
        bar = self.elev_scroll.horizontalScrollBar()
        bar.valueChanged.connect(self._window_moved)
        bar.rangeChanged.connect(lambda *_: self._window_moved())
        self.overview.moved.connect(self._go_to)
        self.elev.picked.connect(self._picked_at)
        self.elev.resized.connect(lambda: QtCore.QTimer.singleShot(0, self._window_moved))
        # (2026-12-11) the view kept on the spans selected while the window settles - till the
        # user moves it
        self._focus_pending = True
        bar.actionTriggered.connect(self._focus_done)
        self.overview.moved.connect(self._focus_done)
        self.elev.resized.connect(lambda: QtCore.QTimer.singleShot(0, self._focus_picked))
        self.tabs.currentChanged.connect(self._tab_changed)
        self._first = self._common()
        self._loading = False
        # (the spans only shown, as they are: written on OK only if changed here - over a support)
        self._as_was = {sp.key(): self.span_value(sp) for sp in self.spans
                        if sp.key() in self.had and sp.key() not in self.picked}
        i0 = next(i for i, sp in enumerate(self.spans) if sp.key() == self.picked[0])
        self.tabs.blockSignals(True)
        self.tabs.setCurrentIndex(i0)
        self.tabs.blockSignals(False)
        self._tab_changed(i0)
        _fit_to_screen(self, 1340, 760)
        QtCore.QTimer.singleShot(0, self._first_sizes)
        self.redraw()
        QtCore.QTimer.singleShot(0, self._focus_picked)

    # ------------------------------------------------------------------- tabs
    def _tab(self, sp: Span) -> _SpanTab:
        """The tab of ``sp`` - made when first wanted (a window of many spans opens quickly)."""
        t = self.tab_of.get(sp.key())
        if t is None:
            nums = {zk: self.numbers[(sp.key(), zk)] for zk in zone_keys(sp)}
            t = _SpanTab(self, sp, self.work[sp.key()], nums)
            self.tab_of[sp.key()] = t
            self._holders[sp.key()].layout().addWidget(t)
            self._fill_section(t)
            self._refresh_links([t])
            key = sp.key()

            def edit():
                if not (self._loading or self._syncing or getattr(t, "_loading", False)):
                    if key in self.cleared:  # (changed after Remove Bars: given bars again)
                        self.cleared.discard(key)
                        self._remove_text(t)
                    self.edited.add(key)
            watch_edits(t, edit, skip=(t.section, t.new_section_btn, t.remove_btn, t.length_btn)
                        + tuple(pn.hand_btn for pn in t.panels.values()))
        return t

    def gets_bars(self, key) -> bool:
        """A span shown is given its bars on OK: selected, with bars, or edited here - unless its
        bars were removed here."""
        return key not in self.cleared and (key in self.picked or key in self.had or key in self.edited)

    def _remove_text(self, t):
        gone = t.span.key() in self.cleared
        t.remove_btn.setText("Restore Bars" if gone else "Remove Bars")
        t.remove_btn.setToolTip("Bars for this span again" if gone else "No bars for this span on OK")

    def _remove_bars(self, t):
        """(2026-12-15) Remove Bars / Restore Bars: the span given no bars on OK, or back."""
        key = t.span.key()
        if key in self.cleared:
            self.cleared.discard(key)
        else:
            self.cleared.add(key)
        self._remove_text(t)
        self.schedule_redraw()

    def _focus_done(self, *_):
        self._focus_pending = False

    def showEvent(self, ev):
        super().showEvent(ev)
        QtCore.QTimer.singleShot(0, self._focus_picked)

    def _focus_picked(self):
        """The elevation scrolled to the spans selected (while the window settles)."""
        if not self._focus_pending:
            return
        sel = [sp for sp in self.spans if sp.key() in self.picked]
        if sel:
            self._go_to((sel[0].segment.start + sel[-1].segment.end) / 2 - self.spans[0].segment.start)

    def _tab_changed(self, i: int):
        if 0 <= i < len(self.spans):
            self._tab(self.spans[i])
        if not self._loading:
            self.schedule_redraw()
            if 0 <= i < len(self.spans):
                QtCore.QTimer.singleShot(0, lambda sp=self.spans[i]: self._into_view(sp))

    def _into_view(self, sp: Span):
        """(2026-12-11) The span opened brought into the elevation's view, if it is out of it."""
        bar = self.elev_scroll.horizontalScrollBar()
        x0, k = self.elev.current_map()
        if bar.maximum() <= 0 or k <= 0:
            return
        xa, xb = x0 + sp.segment.start * k, x0 + sp.segment.end * k
        vw = self.elev_scroll.viewport().width()
        if xb < bar.value() + 20 or xa > bar.value() + vw - 20:
            bar.setValue(int((xa + xb) / 2 - vw / 2))

    def current_span(self) -> Optional[Span]:
        i = self.tabs.currentIndex()
        return self.spans[i] if 0 <= i < len(self.spans) else None

    def _picked_at(self, station: float):
        for i, sp in enumerate(self.spans):
            if sp.segment.start - 1e-9 <= station <= sp.segment.end + 1e-9:
                self.tabs.setCurrentIndex(i)
                return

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

    def _section_of(self, frame: str) -> str:
        return self.section_changes.get(frame, self.model.frames[frame].section)

    def span_value(self, sp: Span) -> SpanRebar:
        """The bars of ``sp`` as edited here (along its line): what the spans share - from the
        fields above where they were changed (or one span shown), else the span's own -, then
        its tab (or, a tab not opened, its bars as they were)."""
        r = copy.deepcopy(self.work[sp.key()])
        cur, first = self._common(), getattr(self, "_first", None) or self._common()
        has_mats = bool(rebar_materials(self.model))
        for key, v in cur.items():
            if key in ("long_material", "tie_material") and not has_mats:
                continue
            # (changed above: given to the spans selected and those edited - 2026-12-11, the rest
            # of the line is shown, not changed; one span selected, the window's: its own)
            given = sp.key() in self.picked or sp.key() in self.edited
            if (v != first[key] and given) or (len(self.picked) == 1 and sp.key() == self.picked[0]):
                setattr(r, key, v)
        if self._cover_touched and (sp.key() in self.picked or sp.key() in self.edited):
            r.cover_own = cur["cover_own"]
            r.cover = cur["cover"] if r.cover_own else self._project_cover
        elif not r.cover_own and (sp.key() not in self.had or not r.cover):
            r.cover = self._project_cover
        t = self.tab_of.get(sp.key())
        if t is not None:
            t.read(r)
        r.masters = [zk for zk in zone_keys(sp) if (sp.key(), zk) in self.masters]
        r.same_as = {zk: ref for (k, zk), ref in self.links.items() if k == sp.key()}
        r.hand_bars = self.hand_of(sp.key())
        r.hand_ties = copy.deepcopy(self.hand_ties.get(sp.key(), []))
        r.corners = self.corners.get(sp.key(), True)
        if self.hand_only(sp):  # (2026-12-15: a Section Designer section - bars and stirrups by hand only)
            r.zones = {zk: BeamZone() for zk in zone_keys(sp)}
            r.corners = False
        if not r.corners:
            r.corner_top = r.corner_bottom = ""
        return r

    def hand_only(self, sp: Span) -> bool:
        """(2026-12-15) A span of a Section Designer section (as chosen here): its bars and stirrups
        placed by hand only."""
        from ..model.reinforcement import hand_only_section
        return any(hand_only_section(self.model, self._section_of(f)) for f in sp.frames if f in self.model.frames)

    def _show_hand_only(self, t):
        """The cards of a span placed by hand only: their layers and stirrups off (Edit Bars and
        the picture kept), said beside the section."""
        on = self.hand_only(t.span)
        if not on and not getattr(t, "_hand_only", False):  # (left as the cards set themselves)
            return
        t._hand_only = on
        for pn in t.panels.values():
            for w in pn.findChildren(QtWidgets.QWidget, options=QtCore.Qt.FindDirectChildrenOnly):
                if w in (pn.hand_btn, pn.view, pn.title_label):
                    continue
                w.setEnabled(not on)
        t.hand_note.setVisible(on)

    # ------------------------------------------------------------------- bars placed by hand
    def hand_of(self, key) -> list:
        """(2026-12-15) The bars placed by hand of span ``key`` (along the line): its own, those of
        a section the same as a master the master's (placed at that section)."""
        own = [b for b in self.hand.get(key, []) if not (b.zone and (key, b.zone) in self.links)]
        for (k, zk), ref in self.links.items():
            if k != key:
                continue
            tgt = self._key_of_ref.get(ref)
            if tgt is None:
                continue
            for b in self.hand.get(tgt[0], []):
                if b.zone == tgt[1]:
                    c = copy.deepcopy(b)
                    c.zone = zk
                    own.append(c)
        return copy.deepcopy(own)

    def _set_corners(self, t, on: bool, sizes):
        """(2026-12-15) The span's corner bars on / off: the 2 corner bars of each card's 1st top
        and bottom layers put back / taken out; the count of those bars locked at 2 / free."""
        from ..model.beam_rebar import SpanRebar, add_corners, drop_corners
        key = t.span.key()
        r = SpanRebar(zones={zk: pn.value() for zk, pn in t.panels.items()}, corners=not on)
        if on:
            add_corners(r, *sizes)
        else:
            drop_corners(r)
        was, self._syncing = self._syncing, True
        try:
            for zk, pn in t.panels.items():
                for stack in (pn.top_stack, pn.bottom_stack):
                    stack.lock_corner_count(on)
                pn.set_value(r.zones[zk], self._long_default, self._tie_default, self._sp_default)
        finally:
            self._syncing = was
        self.corners[key] = on

    def edit_values(self) -> dict:
        """The bars of the spans shown as edited here (None: a span given no bars)."""
        return {sp.key(): (self.span_value(sp) if self.gets_bars(sp.key()) else None) for sp in self.spans}

    def span_name(self, sp: Span) -> str:
        return span_title(self.model, sp)

    def _edit_hand(self, t, zk=None):
        """Edit Bars (at section ``zk``) / Manual Rebar (``zk`` None): the span's bars placed by
        hand."""
        from .beam_bar_editor import BeamBarEditor
        key = t.span.key()
        ed = BeamBarEditor(self, t.span, zk)
        if not ed.exec():
            return
        bars = ed.result_bars()
        on = ed.result_corners()
        if on != self.corners.get(key, True):  # (the corner bars on / off: the cards follow)
            self._set_corners(t, on, ed._corner_sizes)
        # a section the same as a master: its bars placed by hand changed - its own now (told)
        for (k, z), ref in list(self.links.items()):
            if k != key:
                continue
            mine = sorted(b.signature() for b in bars if b.zone == z)
            theirs = sorted(b.signature() for b in self.hand_of(key) if b.zone == z)
            if mine != theirs:
                del self.links[(k, z)]
                self._unlinked.append((k, z))
        self.hand[key] = bars
        self.hand_ties[key] = ed.result_ties()
        self.edited.add(key)
        if key in self.cleared:
            self.cleared.discard(key)
            self._remove_text(t)
        self._refresh_links()
        self.schedule_redraw()

    # ------------------------------------------------------------------- one set of bars over a support
    # ------------------------------------------------------------------- a section's bars changed
    def _zone_get(self, key) -> BeamZone:
        spk, zk = key
        t = self.tab_of.get(spk)
        if t is not None:
            return t.panels[zk].value()
        return copy.deepcopy(self.work[spk].zones.get(zk) or BeamZone())

    def _zone_set(self, key, z: BeamZone, top_only: bool = False):
        spk, zk = key
        t = self.tab_of.get(spk)
        was, self._syncing = self._syncing, True
        try:
            if t is not None:
                pn = t.panels[zk]
                if top_only:
                    pn.top_stack.set_value(copy.deepcopy(z.top_layers()), self._long_default)
                else:
                    pn.set_value(copy.deepcopy(z), self._long_default, self._tie_default, self._sp_default)
            else:
                zz = self.work[spk].zone(zk)
                if top_only:
                    zz.set_layers(copy.deepcopy(z.top_layers()), zz.bottom_layers())
                else:
                    self.work[spk].zones[zk] = copy.deepcopy(z)
        finally:
            self._syncing = was

    def _panel_changed(self, tab: _SpanTab, zk: str):
        if self._loading or self._syncing or getattr(tab, "_loading", False):
            return
        self._changed((tab.span.key(), zk), set(), True)
        self._refresh_links()
        self.schedule_redraw()

    def _changed(self, key, seen: set, direct: bool = False):
        """Section ``key`` changed: the sections the same as it (a master) follow; over a support
        that takes moment the other side's top bars follow (one set of bars) - a section the same
        as a master whose bars that changes is no longer the same (told)."""
        if key in seen:
            return
        seen.add(key)
        spk, zk = key
        z = self._zone_get(key)
        if not direct and key in self.links:
            tgt = self._key_of_ref.get(self.links[key])
            if tgt is None or self._zone_get(tgt).signature() != z.signature():
                del self.links[key]
                self._unlinked.append(key)
        if key in self.masters:
            ref = self._ref_of[key]
            for k2, r2 in list(self.links.items()):
                if r2 == ref and k2 not in seen:
                    self._zone_set(k2, z)
                    self._changed(k2, seen)
        sp = self._span_of[spk]
        ends = self.ends[spk]
        sides = [s_ for s_ in (0, 1) if ends[s_]["kind"] == MOMENT and
                 (sp.kind != "span" or facing_zone(sp, s_) == zk)]
        src = [b.signature() for b in z.top_layers()]
        for side in sides:
            nxt = ends[side]["next"]
            if nxt is None or nxt.key() not in self.work:
                continue  # (a span beyond the ones shown: on OK)
            ok = (nxt.key(), facing_zone(nxt, 1 - side))
            if [b.signature() for b in self._zone_get(ok).top_layers()] != src:
                self._zone_set(ok, z, top_only=True)
                self._changed(ok, seen)

    # ------------------------------------------------------------------- master sections
    def _refresh_links(self, tabs=None):
        """The Master boxes and Same as lists of the cards (the masters shown by their numbers)."""
        m = self.model
        masters = sorted(self.masters, key=lambda k: self.numbers[k])
        was, self._syncing = self._syncing, True
        try:
            for t in (tabs or list(self.tab_of.values())):
                for zk, pn in t.panels.items():
                    key = (t.span.key(), zk)
                    linked, master = key in self.links, key in self.masters
                    pn.master_box.blockSignals(True)
                    pn.master_box.setChecked(master)
                    pn.master_box.setEnabled(not linked)
                    pn.master_box.blockSignals(False)
                    cb = pn.same_box
                    cb.blockSignals(True)
                    cb.clear()
                    cb.addItem("Own bars", None)
                    for mk in masters:
                        if mk != key:
                            cb.addItem(f"Same as {self.numbers[mk]}", self._ref_of[mk])
                    ref = self.links.get(key)
                    if ref and cb.findData(ref) < 0:  # (a master on a span not shown)
                        got = resolve_ref(m, self.line, ref)
                        cb.addItem(f"Same as {span_title(m, got[0])} {got[1]}" if got else f"Same as {ref}", ref)
                    cb.setCurrentIndex(cb.findData(ref) if ref else 0)
                    cb.setEnabled(not master and cb.count() > 1)
                    cb.blockSignals(False)
                    for w in (pn.top_stack, pn.bottom_stack, pn.stirrup, pn.legs, pn.spacing):
                        w.setEnabled(not linked)
        finally:
            self._syncing = was

    def _master_toggled(self, tab: _SpanTab, zk: str, on: bool):
        if self._loading or self._syncing:
            return
        key = (tab.span.key(), zk)
        if on:
            self.masters.add(key)
        else:
            self.masters.discard(key)
            ref = self._ref_of[key]
            for k2 in [k for k, r in self.links.items() if r == ref]:
                del self.links[k2]  # (their bars kept, their own again)
        self._refresh_links()
        self.schedule_redraw()

    def _same_chosen(self, tab: _SpanTab, zk: str):
        if self._loading or self._syncing:
            return
        key = (tab.span.key(), zk)
        ref = tab.panels[zk].same_box.currentData()
        if not ref:
            self.links.pop(key, None)
        else:
            self.links[key] = ref
            tgt = self._key_of_ref.get(ref)
            if tgt is not None:
                self._zone_set(key, self._zone_get(tgt))
                self._changed(key, {tgt}, True)
            if key in self._unlinked:
                self._unlinked.remove(key)
        self._refresh_links()
        self.schedule_redraw()

    def _beyond(self, values) -> List[tuple]:
        """[(span beyond the ones shown, its zone, the top bars it takes)] over the supports that
        take moment at the two ends of the spans shown, where they differ."""
        out = []
        for sp in (self.spans[0], self.spans[-1]):
            r = values.get(sp.key())
            if r is None:
                continue
            for side, e in enumerate(self.ends[sp.key()]):
                nxt = e["next"]
                if e["kind"] != MOMENT or nxt is None or nxt.key() in self._span_of:
                    continue
                o = read_span(self.model, nxt)
                src = r.zones.get(facing_zone(sp, side))
                if o is None or src is None:
                    continue
                theirs = o.zones.get(facing_zone(nxt, 1 - side))
                if [b.signature() for b in (theirs.top_layers() if theirs else [])] != \
                        [b.signature() for b in src.top_layers()]:
                    out.append((nxt, facing_zone(nxt, 1 - side), src.top_layers(), theirs))
        return out

    # ------------------------------------------------------------------- section (per span)
    def _fill_section(self, t: _SpanTab):
        frames = t.span.frames
        now = sorted({self._section_of(f) for f in frames}, key=_natural)
        cb = t.section
        cb.blockSignals(True)
        cb.clear()
        if len(now) > 1:
            cb.addItem(f"(several: {', '.join(now)})", None)
        other = {f.section for f in self.model.frames.values() if f.type == "Column"}
        cands = [s for s in _concrete_sections(self.model, ("Rectangular", "Concrete Tee")) if s not in other]
        for sn in sorted(set(cands) | set(now), key=_natural):
            cb.addItem(sn, sn)
        if len(now) == 1:
            cb.setCurrentIndex(cb.findData(now[0]))
        cb.blockSignals(False)
        changed = [f for f in frames if f in self.section_changes]
        if changed:
            was = sorted({self.model.frames[f].section for f in changed}, key=_natural)
            t.section_note.setText(f"(was {', '.join(was)})")
            t.section_note.setToolTip("The model changes on OK")
            t.section_note.setStyleSheet("color: #b9770e")
        else:
            t.section_note.setText("")
        i = self.spans.index(t.span)
        self.tabs.setTabText(i, f"{span_title(self.model, t.span)} ({', '.join(now)})")

    def _give_section(self, t: _SpanTab, sec: str):
        if sec not in self.model.frame_sections:
            return
        for f in t.span.frames:
            if sec == self.model.frames[f].section:
                self.section_changes.pop(f, None)
            else:
                self.section_changes[f] = sec
        self._fill_section(t)
        self.schedule_redraw()

    def _section_chosen(self, t: _SpanTab):
        sec = t.section.currentData()
        if sec:
            self._give_section(t, sec)

    def _new_section(self, t: _SpanTab):
        from .section_manager import new_section_like
        base = t.section.currentData() or self._section_of(t.span.frames[0])
        key = "Concrete Tee" if getattr(self.model.frame_sections.get(base), "shape", "") == "Concrete Tee" \
            else "Rectangular"
        try:
            sec = new_section_like(self.doc, self, base, key)
        except Exception as exc:  # (a locked reference, the analysis running ...)
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), str(exc))
            return
        if sec:
            self._give_section(t, sec)

    # ------------------------------------------------------------------- the elevation
    def _fit_toggled(self, on):
        self.elev.fit = on
        self.elev_scroll.update_width()
        QtCore.QTimer.singleShot(0, self._window_moved)  # (once the view has its new width)

    def _setting(self, key: str, default, kind=float):
        if self._store is None:
            return default
        v = self._store.value(f"beam_rebar/{key}", None)
        if v is None:
            return default
        try:
            return (str(v).lower() in ("1", "true")) if kind is bool else kind(v)
        except (TypeError, ValueError):
            return default

    def _keep_settings(self):
        if self._store is None:
            return
        sizes = self.split.sizes()
        if sum(sizes) > 0:
            self._store.setValue("beam_rebar/elevation_share", sizes[0] / sum(sizes))
        self._store.setValue("beam_rebar/lengths_open", bool(self._lengths_open))
        self._store.setValue("beam_rebar/checks_open", bool(self.checks.is_open()))

    def done(self, r):
        self._keep_settings()
        super().done(r)

    def _first_sizes(self):
        """The elevation about 40 % of the height (or as the user left it), at least 200 px."""
        total = sum(self.split.sizes())
        if total > 0:
            share = min(0.75, max(0.2, self._setting("elevation_share", 0.45)))
            top = max(240, int(total * share))
            self.split.setSizes([top, max(1, total - top)])

    def _check_picked(self, target):
        """A check's row clicked: its span's tab, its section card in view."""
        key, zk = target if isinstance(target, tuple) and len(target) == 2 else (target, None)
        idx = next((i for i, sp in enumerate(self.spans) if sp.key() == key), None)
        if idx is None:
            return
        self.tabs.setCurrentIndex(idx)
        t = self._tab(self.spans[idx])
        pn = t.panels.get(zk) if zk else None
        if pn is not None:
            pn.setFocus()
            pn.spacing.setFocus()
            self.page_scroll.ensureWidgetVisible(pn.spacing)

    def _check_items(self, values) -> list:
        """Every span's problems (not only the tabs opened), each tied to its section card."""
        m = self.model
        L = m.units.factor("length")
        kl, ul = self.du.factor(None, "length"), self.du.label(None, "length")
        half = {round(st, 9): (w / 2 / L if kind != "restraint" else 0.0)
                for st, (kind, w, _gd) in self.supports.items()}
        by_title = {ZONE_TITLES[k].lower(): k for k in ZONE_TITLES}
        out = []
        for sp in self.spans:
            if not self.gets_bars(sp.key()):  # (shown without bars: nothing to check)
                continue
            r = values[sp.key()]
            ends = self.ends[sp.key()]
            secs = sorted({self._section_of(f) for f in sp.frames}, key=_natural)
            name = span_title(m, sp).replace("Span ", "")
            conflict = cover_warning(r, self._project_cover, self.k, self.ulen)
            if conflict:
                out.append(check_item(name, conflict, (sp.key(), None)))

            def where(zk):
                n = self.numbers.get((sp.key(), zk))
                return f"{name} · {n}" if n else name
            if self.hand_only(sp):  # (2026-12-15: placed by hand only - the bars' own checks, below)
                continue
            for zk in zone_keys(sp):
                for sec in secs:
                    pre = f"{sec}: "
                    for p in (span_fit_problems(m, r, sec, [zk]) + span_leg_problems(m, r, sec, [zk]) +
                              span_seismic_problems(m, sp, r, sec, [zk])):
                        out.append(check_item(where(zk), p[len(pre):] if p.startswith(pre) else p, (sp.key(), zk)))
            if sp.kind == "span":
                for p in bottom_into_support(m, r, ends):
                    zk = next((k for t_, k in by_title.items() if p.startswith(t_)), "mid")
                    out.append(check_item(where(zk), p, (sp.key(), zk)))
                shp = self._shape(secs[0]) if secs else None
                g = sp.segment
                faces = (half.get(round(g.start, 9), 0.0), half.get(round(g.end, 9), 0.0))
                if seismic_on(m) and shp and not self.hand_only(sp):  # (the closer stirrups over at least 2h)
                    h2 = 2 * shp["h"] / L
                    for zk, a, b in stirrup_layout(m, sp, r, faces, ends):
                        face = faces[0] if zk == "start" else faces[1] if zk == "end" else None
                        if face is not None and (b - a) - face + 1e-9 < h2:
                            clause = "18.4.2.4" if frame_kind(m) == "intermediate" else "18.6.4.1"
                            out.append(check_item(where(zk), f"closer stirrups over {(b - a - face) * kl:.3g} < "
                                                  f"2h = {h2 * kl:.3g} {ul} (ACI 318-19 {clause})", (sp.key(), zk)))
        # (2026-12-15) the bars placed by hand: each with its span (the spans shown as edited here)
        vals = {sp.key(): (values.get(sp.key()) if self.gets_bars(sp.key()) else None) for sp in self.spans}
        from ..model.beam_rebar import hand_tie_problems
        for key, _fr, msg in hand_bar_problems(m, self.line, vals) + hand_tie_problems(m, self.line, vals):
            if key in self._span_of:
                title, _sep, text = msg.partition(": ")
                out.append(check_item(title.replace("Span ", "").replace("Cantilever ", ""), text, (key, None)))
        for nxt, zk, _src, theirs in self._beyond(values):
            out.append(check_item(span_title(m, nxt).replace("Span ", ""),
                                  f"support top bars also given on OK (now {theirs.top_text() if theirs else '-'})",
                                  None, INFO))
        for k in self._unlinked:
            if k not in self.links:
                out.append(check_item(f"{span_title(m, self._span_of[k[0]]).replace('Span ', '')} · "
                                      f"{self.numbers[k]}", "no longer same as master (support bars)", k, INFO))
        return out

    def _window_moved(self, *_):
        bar = self.elev_scroll.horizontalScrollBar()
        x0, k = self.elev.current_map()
        vw = self.elev_scroll.viewport().width()
        # (the overview only when the spans selected do not all fit in the view)
        extent = (self.spans[-1].segment.end - self.spans[0].segment.start) * k
        long_ = bar.maximum() > 0 and k > 0 and extent > vw - 8
        self.overview.setVisible(long_)
        if not long_:
            if bar.maximum() > 0 and k > 0:  # (they fit: keep them all in view)
                xa = x0 + self.spans[0].segment.start * k
                xb = x0 + self.spans[-1].segment.end * k
                if xa < bar.value() - 1 or xb > bar.value() + vw + 1:
                    bar.setValue(int((xa + xb) / 2 - vw / 2))
            return
        a0 = self.spans[0].segment.start
        self.overview.set_window((bar.value() - x0) / k - a0, (bar.value() + vw - x0) / k - a0)

    def _go_to(self, station: float):
        x0, k = self.elev.current_map()
        bar = self.elev_scroll.horizontalScrollBar()
        bar.setValue(int(x0 + (station + self.spans[0].segment.start) * k - self.elev_scroll.viewport().width() / 2))

    def schedule_redraw(self, *_):
        """A redraw once the changes in hand are in (many at a time: one)."""
        if self._loading or self._redraw_due:
            return
        self._redraw_due = True
        QtCore.QTimer.singleShot(0, self.redraw)

    def _shape(self, section: str):
        s = self.model.frame_sections.get(section)
        if s is None or not s.t3:
            return None
        if s.shape == "Section Designer":  # (2026-12-15: its outline, when it takes bars)
            from ..model.reinforcement import section_shape
            return section_shape(self.model, section)
        L = self.model.units.factor("length")
        if s.shape == "Concrete Tee" and s.tw:
            return {"b": s.tw * L, "h": s.t3 * L, "bf": (s.t2 or s.tw) * L, "tf": (s.tf or 0) * L}
        return {"b": (s.t2 or 0) * L, "h": s.t3 * L}

    def redraw(self, *_):
        self._redraw_due = False
        if self._loading:
            return
        m = self.model
        L = m.units.factor("length")
        kl, ul = self.du.factor(None, "length"), self.du.label(None, "length")
        values = {sp.key(): self.span_value(sp) for sp in self.spans}
        cur = self.current_span()
        drawn = {k: (v if self.gets_bars(k) else None) for k, v in values.items()}  # (no bars: none drawn)
        for i, sp in enumerate(self.spans):
            self.tabs.setTabText(i, self._tab_titles[i] + ("" if drawn[sp.key()] is not None else " · no bars"))
            self.tabs.setTabToolTip(i, "" if drawn[sp.key()] is not None else "No bars yet: a change here gives them")
        d = build_drawing(m, self.line, self.spans, drawn, self._section_of, cur.key() if cur else None,
                          self.numbers, self.supports)
        self.elev.set_data(d, kl, ul)
        self.elev_scroll.update_width()
        a0 = self.spans[0].segment.start
        self.overview.set_data(self.spans[-1].segment.end - a0,
                               [(sp.segment.start - a0, sp.segment.end - a0, span_title(m, sp),
                                 next((dd for a, b, dd in d["depths"] if a <= sp.segment.start + 1e-9 <= b), 0.5))
                                for sp in self.spans],
                               [(st - a0, kind) for st, (kind, _w, _g) in self.supports.items()
                                if a0 - 1e-9 <= st <= self.spans[-1].segment.end + 1e-9],
                               [(st - a0, name) for st, name in d["grids"]
                                if a0 - 1e-9 <= st <= self.spans[-1].segment.end + 1e-9])
        QtCore.QTimer.singleShot(0, self._window_moved)
        sizes = m.rebar_sizes
        km = self.k / L
        from ..model.beam_rebar import line_hand_bars, line_hand_ties, ties_at
        from .beam_bar_editor import cut_station
        hands = line_hand_bars(m, self.line, drawn)
        hand_ties = line_hand_ties(m, self.line, drawn)

        def dmap(size):
            return sizes[size].diameter * L if size in sizes else 0.0
        half = {round(st, 9): (w / 2 / L if kind != "restraint" else 0.0)
                for st, (kind, w, _gd) in self.supports.items()}
        for sp in self.spans:
            t = self.tab_of.get(sp.key())
            if t is None:
                continue
            r = values[sp.key()]
            ends = self.ends[sp.key()]
            g = sp.segment
            self._show_hand_only(t)
            t.ends.setText("Ends: " + " · ".join(KIND_TITLES[e["kind"]] for e in ends))
            t.ends.setToolTip("From the model:\n" + "\n".join(
                f"{'start' if i == 0 else 'end'} {KIND_TITLES[e['kind']]} ({e['why']})" for i, e in enumerate(ends)))
            secs = sorted({self._section_of(f) for f in sp.frames}, key=_natural)
            shp = self._shape(secs[0]) if secs else None
            cover = r.cover * L
            for zk, pn in t.panels.items():
                z = r.zones.get(zk) or BeamZone()
                tie = sizes.get(z.stirrup_size)
                td = tie.diameter * L if tie else 0.0
                layers = [((side if i == 0 else f"{side}{i + 1}"), b.total(), max(b.diameters(dmap) or [0.0]),
                           b.diameters(dmap))
                          for side, lst in (("top", z.top_layers()), ("bottom", z.bottom_layers()))
                          for i, b in enumerate(lst)]
                pn.view.agg = r.aggregate * L
                pn.view.empty = drawn[sp.key()] is None  # (no bars yet: not the form's starting values)
                if not pn.view.empty:  # (2026-12-15: the bars placed by hand there, with the layers)
                    st_c = cut_station(m, sp, r, zk, self.supports)
                    pn.view.hand = [(e["bar"].y2 * L, e["bar"].y3 * L, dmap(e["bar"].size)) for e in hands
                                    if e["a"] - 1e-9 <= st_c <= e["b"] + 1e-9]
                    n_own = sum(1 for e in hands if e["span"].key() == sp.key() and e["a"] - 1e-9 <= st_c <= e["b"] + 1e-9)
                    pn.hand_btn.setText(f"Edit Bars ({n_own})..." if n_own else "Edit Bars...")
                    pn.view.hand_ties = [(e["pts"], e["tie"].closed, e["radii"], dmap(e["tie"].size))
                                         for e in ties_at(m, self.line, st_c, drawn, hands, hand_ties)]
                else:
                    pn.view.hand = []
                    pn.view.hand_ties = []
                pn.view.set_data(shp, layers, cover, td, km, self.ulen, zone_color(sp, zk), z.stirrup_legs)
                if shp:  # (inner legs only where middle bars top and bottom can take them)
                    room = 2 + len(leg_bars(shp["b"], cover, td, pn.view._first_dias("top"),
                                            pn.view._first_dias("bottom")))
                    pn.legs.setMaximum(max(room, pn.legs.value()))
                    pn.legs.setToolTip("More than 2: a middle bar top and bottom for each extra leg")
                if shp:
                    tl = [max(b.diameters(dmap)) for b in z.top_layers() if b.total()]
                    bl = [max(b.diameters(dmap)) for b in z.bottom_layers() if b.total()]
                    pn.top_stack.set_limit(max_layers(shp["h"], cover, td, tl or [0.02], bl))
                    pn.bottom_stack.set_limit(max_layers(shp["h"], cover, td, bl or [0.02], tl))
            faces = (half.get(round(g.start, 9), 0.0), half.get(round(g.end, 9), 0.0))
            zs = stirrup_layout(m, sp, r, faces, ends)
            for zk, pn in t.panels.items():  # (the limit beside each spacing)
                lim = beam_zone_limits(m, r, secs[0], zk) if secs and seismic_on(m) else None
                pn.spacing.setToolTip(f"Seismic: at most {lim[0] * 1000:.0f} mm ({lim[1]})" if lim else "")
            tops = zone_layout(m, sp, r, ends)
            bots = bottom_layout(m, sp, r, ends)

            def lens(parts):
                return ", ".join(f"{self.numbers[(sp.key(), zk)]}: {(b - a) * kl:.3g}" for zk, a, b in parts)
            t.stirrup_info.setText(f"Lengths [{ul}] (section: length) · top {lens(tops)} · bottom {lens(bots)} · "
                                   f"stirrups {lens(zs)}")
            t.lengths_btn.setToolTip(t.stirrup_info.text())
            t.laps.setText(("ld / lap class B (ACI 318-19 25.4, 25.5): " +
                            lengths_text(set_lengths(m, "Beam", r, secs), km, self.ulen, "Beam")) if r.zones else "")
        self._show_problems(self._check_items(values))

    def _show_problems(self, items):
        """The checks listed, and (2026-12-11) a red ring where each problem is: round its
        section's cut in the elevation (only there - not on the section cards)."""
        self.checks.set_items(items)
        where = {}
        for it in items:
            tg = it.get("target")
            if it.get("severity") != WARNING or not (isinstance(tg, tuple) and len(tg) == 2):
                continue
            where.setdefault(tg, []).append(it["text"] + (f" ({it['clause']})" if it.get("clause") else ""))
        self.elev.set_problems(where)

    # ------------------------------------------------------------------- OK
    def accept(self):
        values = {sp.key(): self.span_value(sp) for sp in self.spans if self.gets_bars(sp.key())}
        values = {k: v for k, v in values.items()  # (a span only shown, unchanged: left as it is)
                  if k in self.picked or k in self.edited or self._as_was.get(k) != v}
        spans = [sp for sp in self.spans if sp.key() in values]
        removed = [sp for sp in self.spans if sp.key() in self.cleared and read_span(self.model, sp) is not None]
        sections = dict(self.section_changes)
        beyond = self._beyond(values)
        line = self.line
        followed = []

        def change(model):
            for sp in spans:
                write_span(model, sp, values[sp.key()])
                for f in sp.frames:
                    model.frames[f].reinforcement = None  # (a beam's own bars: no rebar set)
            for sp in removed:  # (Remove Bars: none - to be designed)
                write_span(model, sp, None)
                for f in sp.frames:
                    model.frames[f].reinforcement = None
            for f, sec in sections.items():
                if f in model.frames and sec in model.frame_sections:
                    model.frames[f].section = sec
            for nxt, zk, src, _theirs in beyond:  # (one set of bars over a support)
                o = read_span(model, nxt)
                if o is None:
                    continue
                z = o.zone(zk)
                z.set_layers(copy.deepcopy(src), z.bottom_layers())
                write_span(model, nxt, o)
            followed[:] = follow_masters(model, line)  # (spans not shown the same as a master here)
        try:
            if sections:
                with self.doc.named("Beam Rebar"):
                    self.doc.edit(change, "model")
            else:
                with self.doc.named("Beam Rebar"):
                    self.doc.edit_design(change, "design")
        except Exception as exc:  # (a locked reference, the analysis running ...)
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), str(exc))
            return
        self.carried = [span_title(self.model, nxt) for nxt, *_r in beyond]
        if self.carried:
            self.doc.note(f"Beam rebar: support top bars also given to {', '.join(self.carried)}", "info")
        shown = {span_title(self.model, sp) for sp in spans}
        if [t for t in followed if t not in shown]:
            self.doc.note(f"Beam rebar: same as master - {', '.join(t for t in followed if t not in shown)}", "info")
        super().accept()
