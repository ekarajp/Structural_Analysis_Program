"""Design > Concrete Frame Design > Add/Edit Beam Rebar (2026-12-09): the bars of the selected
beams, as a property of the beams - span by span along one beam line.

One beam selected: its span.  Several: the spans they are in - along one beam line, one after
the other.  Each span has a tab with what its two ends are (from the structure: a support that
takes moment, a pinned end, the free end of a cantilever - changeable), its tag, and a card for
each zone (start support, midspan, end support; a cantilever: one).  Over a support that takes
moment the top bars are one set of bars for the two spans: edited on one side, the other side
follows; a span beyond the selection may take them too (on OK).  What all the spans share
(materials, cover, aggregate, corner bars, reaches, status, section) is above."""
from __future__ import annotations

import copy
from typing import Dict, List, Optional

from PySide6 import QtCore, QtGui, QtWidgets

from ..display_units import DisplayUnits
from ..model.beam_lines import BeamLine, Segment, Support, beam_lines
from ..model.beam_rebar import (CANTILEVER_TITLE, FREE, KIND_TITLES, MOMENT, PINNED, SPAN_ZONES, STIRRUP_ZONES,
                                ZONE_TITLES, Span, SpanRebar, bottom_into_support, end_info, facing_zone, read_span,
                                span_fit_problems, span_title, spans_of, stirrup_layout, write_span, zone_keys,
                                zone_layout)
from ..model.reinforcement import (BeamZone, apply_corners, is_concrete_frame, lengths_text, max_layers, set_lengths)
from .reinforcement_dialogs import (END_REACH, NO_CHECK, SUPPORT_REACH, LengthBox, PositionPanel, SizeBox,
                                    _ElevationScroll, _concrete_sections, _first, _fit_to_screen, _natural,
                                    default_set, rebar_materials, support_geometry)
from .reinforcement_views import BeamElevationView

# the colour (of the typical details' sections) each zone is drawn in
ZONE_COLOR = {"start": "end", "mid": "mid", "end": "interior"}
ZONE_NUMBER = {"start": 1, "mid": 2, "end": 3}


def default_span(model) -> SpanRebar:
    """The bars a span starts from: the project's usual sizes."""
    d = default_set(model, "Beam", "x")
    z = d.zones.get("mid") or BeamZone()
    return SpanRebar(long_material=d.long_material, tie_material=d.tie_material, cover=d.cover,
                     corner_top=d.corner_top, corner_bottom=d.corner_bottom,
                     zones={k: copy.deepcopy(z) for k in SPAN_ZONES}, locked=bool(d.long_material))


def pick_spans(model, frames: List[str]):
    """(spans, frames left out) for the selected ``frames``: the concrete beams' spans along one
    beam line, one after the other - ValueError saying why not."""
    beams = [f for f in frames if f in model.frames and model.frames[f].type == "Beam"]
    other = [f for f in beams if not is_concrete_frame(model, f)]
    beams = [f for f in beams if f not in other]
    if not beams:
        raise ValueError("No concrete beam is selected: select a beam (or beams along one line), then "
                         "Add/Edit Beam Rebar")
    lines = beam_lines(model, beams)
    spans, lost = spans_of(model, beams, lines)
    if not spans:
        raise ValueError(f"The beams selected are in no span (their beam line has no support): {', '.join(lost[:8])}")
    if len({id(s.line) for s in spans}) > 1:
        firsts = sorted({s.line.frames[0] for s in spans}, key=_natural)
        raise ValueError(f"The beams selected are on {len(firsts)} beam lines (starting {', '.join(firsts[:6])}): "
                         f"select beams along one line, one after the other")
    idx = sorted(s.index for s in spans)
    gap = [i for i in range(idx[0], idx[-1] + 1) if i not in idx]
    if gap:
        miss = Span(spans[0].line, gap[0])
        raise ValueError(f"The spans selected are not one after the other: {span_title(model, miss)} between them "
                         f"is not selected - select it too, or the spans on one side only")
    return spans, lost + other


def sub_line(line, spans: List[Span]):
    """(the part of ``line`` over ``spans`` - one after the other - as a line of its own from
    station 0, the station it starts at)."""
    a0, b0 = spans[0].segment.start, spans[-1].segment.end
    frames = [f for f in line.frames if line.frame_stations(f)[0] >= a0 - 1e-9 and line.frame_stations(f)[1] <= b0 + 1e-9]
    i0 = line.frames.index(frames[0])
    out = BeamLine(frames=frames, points=line.points[i0:i0 + len(frames) + 1],
                   stations=[st - a0 for st in line.stations[i0:i0 + len(frames) + 1]], story=line.story)
    out.supports = [Support(sp.point, sp.station - a0, sp.kind, sp.position) for sp in line.supports
                    if a0 - 1e-9 <= sp.station <= b0 + 1e-9]
    out.segments = [Segment(sp.segment.start - a0, sp.segment.end - a0, sp.kind) for sp in spans]
    return out, a0


class LineOverview(QtWidgets.QWidget):
    """The whole of the spans shown, small, with a box round the part the elevation shows -
    there only when the elevation (to scale) is longer than the window; a click or a drag moves
    the elevation there."""

    moved = QtCore.Signal(float)  # (the station to centre the elevation on)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(54)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.length = 0.0
        self.spans: List[tuple] = []  # (start, end, title, depth m)
        self.supports: List[tuple] = []  # (station, kind)
        self.window = (0.0, 0.0)
        self.setToolTip("All the spans shown: the box is the part the elevation shows - click or drag to move it")

    def set_data(self, length, spans, supports):
        self.length, self.spans, self.supports = length, spans, supports
        self.update()

    def set_window(self, a, b):
        self.window = (a, b)
        self.update()

    def _x(self, st):
        m = 10
        return m + (self.width() - 2 * m) * (st / self.length if self.length else 0.0)

    def _st(self, x):
        m = 10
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
        y0, hpx = 20, 16
        f = p.font()
        f.setPointSizeF(max(7.0, f.pointSizeF() - 1.5))
        p.setFont(f)
        fm = p.fontMetrics()
        for a, b, title, d in self.spans:
            rc = QtCore.QRectF(self._x(a), y0, self._x(b) - self._x(a), max(4.0, hpx * d / hmax))
            p.fillRect(rc, QtGui.QColor(200, 200, 200))
            p.setPen(QtGui.QPen(fg, 0.8))
            p.drawRect(rc)
            t = fm.elidedText(title, QtCore.Qt.ElideRight, int(max(8, rc.width() - 4)))
            p.drawText(QtCore.QRectF(rc.left(), 2, rc.width(), 16), QtCore.Qt.AlignCenter, t)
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


class _SpanTab(QtWidgets.QWidget):
    """One span: its ends, its tag, a card for each zone, its notes."""

    def __init__(self, dialog, span: Span, r: SpanRebar):
        super().__init__()
        self.dialog, self.span = dialog, span
        lay = QtWidgets.QVBoxLayout(self)
        top = QtWidgets.QGridLayout()
        self.kind_boxes, self.kind_why = [], []
        auto = end_info(dialog.model, span)
        for side, word in ((0, "Start"), (1, "End")):
            cb = QtWidgets.QComboBox()
            why = QtWidgets.QLabel("")
            why.setWordWrap(True)
            a = auto[side]
            if a["kind"] == FREE or span.kind == "cantilever":
                cb.addItem(KIND_TITLES[a["kind"]].capitalize(), "")
                cb.setEnabled(False)
            else:
                cb.addItem(f"As the structure gives it: {KIND_TITLES[a['auto']]}", "")
                cb.addItem("Takes moment (top bars over the support)", MOMENT)
                cb.addItem("Pinned (no moment: corner bars at the top)", PINNED)
                own = r.start_kind if side == 0 else r.end_kind
                i = cb.findData(own) if own in (MOMENT, PINNED) and own != a["auto"] else 0
                cb.setCurrentIndex(max(0, i))
            cb.setToolTip("What this end of the span is: found from the supports, the end releases and the "
                          "restraints of the model; another choice is yours to make")
            top.addWidget(QtWidgets.QLabel(f"{word} end"), side, 0)
            top.addWidget(cb, side, 1)
            top.addWidget(why, side, 2)
            cb.currentIndexChanged.connect(dialog._ends_changed)
            self.kind_boxes.append(cb)
            self.kind_why.append(why)
        top.setColumnStretch(2, 1)
        tag_row = QtWidgets.QHBoxLayout()
        self.tag = QtWidgets.QLineEdit(r.label or "")
        self.tag.setMaxLength(20)
        self.tag.setPlaceholderText("none - Auto Tag can name it")
        self.tag.setToolTip("The beam's name in the drawings and reports (not used by the analysis or design)")
        self.tag_lock = QtWidgets.QCheckBox("Lock tag")
        self.tag_lock.setChecked(bool(r.tag_locked))
        self.tag_lock.setToolTip("Auto Tag keeps a locked tag (and gives it to the spans with the same details)")
        self.tag.textEdited.connect(lambda t: self.tag_lock.setChecked(bool(t)))
        tag_row.addWidget(QtWidgets.QLabel("Tag (drawings)"))
        tag_row.addWidget(self.tag, 1)
        tag_row.addWidget(self.tag_lock)
        top.addLayout(tag_row, 2, 0, 1, 3)
        lay.addLayout(top)
        host = QtWidgets.QWidget()
        col = QtWidgets.QVBoxLayout(host)
        col.setContentsMargins(0, 0, 0, 0)
        row = QtWidgets.QHBoxLayout()
        col.addLayout(row)
        self.panels: Dict[str, PositionPanel] = {}
        for zk in zone_keys(span):
            pos = "cant_supp" if span.kind == "cantilever" else ZONE_COLOR[zk]
            title = CANTILEVER_TITLE if span.kind == "cantilever" else f"{ZONE_NUMBER[zk]}  {ZONE_TITLES[zk]}"
            pn = PositionPanel(pos, dialog, title=title, key=zk)
            pn.setMinimumWidth(300)
            pn.copy_from.setVisible(False)
            pn.changed.connect(lambda zk=zk: dialog._panel_changed(self, zk))
            row.addWidget(pn, 1)
            self.panels[zk] = pn
        for pn in self.panels.values():
            pn.view.group = [q.view for q in self.panels.values()]
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setWidget(host)
        scroll.setMinimumHeight(180)
        lay.addWidget(scroll, 1)
        # (the notes under the cards, scrolled with them)
        self.stirrup_info = QtWidgets.QLabel("")
        self.stirrup_info.setWordWrap(True)
        self.notes = QtWidgets.QLabel("")
        self.notes.setWordWrap(True)
        self.notes.setStyleSheet("color: #b9770e")
        self.laps = QtWidgets.QLabel("")
        self.laps.setWordWrap(True)
        for w in (self.stirrup_info, self.notes, self.laps):
            col.addWidget(w)

    def kinds(self):
        return [cb.currentData() or "" for cb in self.kind_boxes]


class BeamRebarDialog(QtWidgets.QDialog):
    """The bars of the spans of the selected beams (one line, one after the other)."""

    def __init__(self, doc, frames: List[str], parent=None):
        super().__init__(parent)
        self.doc, self.model = doc, doc.model
        m = self.model
        self.spans, self.left_out = pick_spans(m, list(frames))
        self.line = self.spans[0].line
        self.du = DisplayUnits.of(m)
        self.k = self.du.factor("section_dim")
        self.ulen = self.du.label("section_dim")
        self.section_changes: Dict[str, str] = {}
        self._loading = True
        self._syncing = False
        self.start: Dict[tuple, SpanRebar] = {}
        fresh = []
        for sp in self.spans:
            r = read_span(m, sp)
            if r is None:
                fresh.append(sp)
            r = copy.deepcopy(r) if r is not None else default_span(m)
            apply_corners(r)
            self.start[sp.key()] = r
        # a span without bars yet starts, over a support that takes moment, from the top bars the
        # span beyond has there (one set of bars over a support)
        for sp in fresh:
            r = self.start[sp.key()]
            for side, e in enumerate(end_info(m, sp, r)):
                nxt = e["next"]
                if e["kind"] != MOMENT or nxt is None:
                    continue
                if nxt.key() in {f.key() for f in fresh}:
                    continue
                o = self.start.get(nxt.key()) or read_span(m, nxt)
                theirs = o.zones.get(facing_zone(nxt, 1 - side)) if o is not None else None
                if theirs is not None and theirs.top_layers():
                    z = r.zone(facing_zone(sp, side))
                    z.set_layers(copy.deepcopy(theirs.top_layers()), z.bottom_layers())
                    apply_corners(r)  # (the 1st layer as the 2 corner bars and the rest)
        # (the top bars at each support as they started: only those changed here go on beyond)
        self._top_start = {(sp.key(), zk): [b.signature() for b in z.top_layers()]
                           for sp in self.spans for zk, z in self.start[sp.key()].zones.items()}
        first = self.start[self.spans[0].key()]
        self.setWindowTitle("Beam Rebar")
        lay = QtWidgets.QVBoxLayout(self)
        ln = self.line
        head = QtWidgets.QLabel(f"Beam line {ln.frames[0]}{' ... ' + ln.frames[-1] if len(ln.frames) > 1 else ''}"
                                f"{' (' + str(ln.story) + ')' if ln.story else ''}: "
                                + ", ".join(span_title(m, s) for s in self.spans))
        f = head.font()
        f.setBold(True)
        f.setPointSizeF(f.pointSizeF() + 1)
        head.setFont(f)
        head.setWordWrap(True)
        lay.addWidget(head)
        info = []
        if self.left_out:
            info.append(f"left out (not a concrete beam in a span): {', '.join(self.left_out[:8])}")
        if len({(r.corner_top, r.corner_bottom) for r in self.start.values()}) > 1:
            info.append("the spans have different corner bars: those chosen here go to all of them")
        self.info = QtWidgets.QLabel("; ".join(info).capitalize())
        self.info.setWordWrap(True)
        self.info.setVisible(bool(info))
        lay.addWidget(self.info)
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
        self.cover.set_model_value(first.cover or 0.03 / m.units.factor("length"))
        self.aggregate = LengthBox(m, self.k, self.ulen, 0.0, 0.05, 0.005)
        self.aggregate.setSpecialValueText("20 (assumed)" if self.ulen == "mm" else "not given (20 mm)")
        self.aggregate.set_model_value(first.aggregate)
        self.corner_top, self.corner_bottom = SizeBox(m, self.k, self.ulen), SizeBox(m, self.k, self.ulen)
        self._long_default = _first(m, "DB16", "#5", "H16", "D16")
        self._tie_default = _first(m, "RB9", "DB10", "#3", "H10")
        self._sp_default = 0.15 / m.units.factor("length")
        self.corner_top.set_size(first.corner_top or self._long_default)
        self.corner_bottom.set_size(first.corner_bottom or self._long_default)
        self.end_zone, self.support_zone = QtWidgets.QComboBox(), QtWidgets.QComboBox()
        for box, items, v in ((self.end_zone, END_REACH, first.end_zone),
                              (self.support_zone, SUPPORT_REACH, first.support_zone)):
            for val, t in items:
                box.addItem(t, val)
            box.setCurrentIndex(min(range(box.count()), key=lambda j: abs(box.itemData(j) - v)))
        grid.addWidget(QtWidgets.QLabel("Longitudinal bars"), 0, 0)
        grid.addWidget(self.long_mat, 0, 1)
        grid.addWidget(QtWidgets.QLabel("Stirrups"), 1, 0)
        grid.addWidget(self.tie_mat, 1, 1)
        grid.addWidget(QtWidgets.QLabel("Clear cover to the stirrups"), 0, 2)
        grid.addWidget(self.cover, 0, 3)
        grid.addWidget(QtWidgets.QLabel("Max aggregate"), 1, 2)
        grid.addWidget(self.aggregate, 1, 3)
        corners = QtWidgets.QHBoxLayout()
        corners.addWidget(QtWidgets.QLabel("top 2 ×"))
        corners.addWidget(self.corner_top)
        corners.addWidget(QtWidgets.QLabel("bottom 2 ×"))
        corners.addWidget(self.corner_bottom)
        grid.addWidget(QtWidgets.QLabel("Corner bars (hold the stirrups)"), 0, 4)
        grid.addLayout(corners, 0, 5)
        reach = QtWidgets.QHBoxLayout()
        reach.addWidget(self.end_zone)
        reach.addWidget(QtWidgets.QLabel("from an end or pinned support,"))
        reach.addWidget(self.support_zone)
        reach.addWidget(QtWidgets.QLabel("of the longer span where the beam goes on"))
        grid.addWidget(QtWidgets.QLabel("Top bars reach"), 1, 4)
        grid.addLayout(reach, 1, 5)
        self.stirrup_zone = QtWidgets.QComboBox()
        for key, t in STIRRUP_ZONES:
            self.stirrup_zone.addItem(t, key)
        self.stirrup_zone.setCurrentIndex(max(0, self.stirrup_zone.findData(first.stirrup_zone)))
        self.stirrup_zone.setToolTip("How far the closer stirrups at a support reach - a zone of its own, apart from "
                                     "the top bars' reach: 2h from the face of the support (ACI 318-19 18.6.4.1 "
                                     "for the beams of special moment frames), or a part of the span")
        grid.addWidget(QtWidgets.QLabel("Closer stirrups at the supports over"), 3, 4)
        grid.addWidget(self.stirrup_zone, 3, 5)
        self.lock, self.unlock = QtWidgets.QRadioButton("Locked (bars given)"), \
            QtWidgets.QRadioButton("Unlocked (to be designed, bars kept aside)")
        (self.lock if first.locked else self.unlock).setChecked(True)
        for b in (self.lock, self.unlock):
            b.setToolTip(f"Locked: these bars are the beams' ({NO_CHECK}); unlocked: the beams are to be designed")
        st = QtWidgets.QHBoxLayout()
        st.addWidget(self.lock)
        st.addWidget(self.unlock)
        st.addStretch(1)
        grid.addWidget(QtWidgets.QLabel("Status"), 2, 0)
        grid.addLayout(st, 2, 1, 1, 3)
        srow = QtWidgets.QHBoxLayout()
        self.beam_section = QtWidgets.QComboBox()
        self.beam_section.setMinimumWidth(160)
        self.beam_section.setToolTip("The frame section of the beams shown: another one given here changes the model "
                                     "on OK (the analysis is run again)")
        self.new_section_btn = QtWidgets.QPushButton("New Section...")
        self.new_section_btn.setToolTip("Make a frame section the project lacks (starting from the one shown) and give "
                                        "it to the beams shown")
        self.section_note = QtWidgets.QLabel("")
        srow.addWidget(self.beam_section)
        srow.addWidget(self.new_section_btn)
        srow.addWidget(self.section_note, 1)
        grid.addWidget(QtWidgets.QLabel("Section of the beams"), 2, 4)
        grid.addLayout(srow, 2, 5)
        grid.setColumnStretch(5, 1)
        lay.addLayout(grid)
        # the elevation of the whole line: the spans shown in colour, the others faded
        self.sub, self.offset = sub_line(self.line, self.spans)  # (the spans shown only)
        self.elev = BeamElevationView()
        self.elev.min_px_per_m = None  # (to scale both ways, as large as the height allows: scrolls)
        self.elev.setMaximumHeight(800)  # (taller - the bar between the elevation and the tabs moved: larger)
        self.elev_scroll = _ElevationScroll(self.elev)
        self.elev_scroll.setMinimumHeight(230)
        self.elev_scroll.setMaximumHeight(16777215)
        fit_row = QtWidgets.QHBoxLayout()
        self.fit_line = QtWidgets.QCheckBox("Fit all in the width")
        self.fit_line.setToolTip("Draw all the spans shown in the window's width (smaller); off: to scale as large as "
                                 "the height allows, moved sideways")
        fit_row.addWidget(QtWidgets.QLabel("Elevation of the spans shown, to scale"))
        fit_row.addStretch(1)
        fit_row.addWidget(self.fit_line)
        lay.addLayout(fit_row)
        # the elevation and the spans' tabs share the height (the bar between them moves)
        self.split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        top_w = QtWidgets.QWidget()
        top_l = QtWidgets.QVBoxLayout(top_w)
        top_l.setContentsMargins(0, 0, 0, 0)
        self.overview = LineOverview()
        self.overview.setVisible(False)
        top_l.addWidget(self.overview)
        top_l.addWidget(self.elev_scroll, 1)
        self.split.addWidget(top_w)
        lay.addWidget(self.split, 1)
        bar = self.elev_scroll.horizontalScrollBar()
        bar.valueChanged.connect(self._window_moved)
        bar.rangeChanged.connect(lambda *_: self._window_moved())
        self.overview.moved.connect(self._go_to)
        self.tabs = QtWidgets.QTabWidget()
        self.tab_of: Dict[tuple, _SpanTab] = {}
        for sp in self.spans:
            t = _SpanTab(self, sp, self.start[sp.key()])
            self.tab_of[sp.key()] = t
            secs = sorted({m.frames[f_].section for f_ in sp.frames}, key=_natural)
            self.tabs.addTab(t, f"{span_title(m, sp)} ({', '.join(secs)})")
        self.split.addWidget(self.tabs)
        self.split.setStretchFactor(0, 0)
        self.split.setStretchFactor(1, 1)
        self.split.setChildrenCollapsible(False)
        QtCore.QTimer.singleShot(0, self._first_sizes)
        self.carry = QtWidgets.QCheckBox("Top bars over a support changed here go on into the span beyond it (not "
                                         "shown here) - the two sides are one set of bars")
        self.carry.setChecked(True)
        lay.addWidget(self.carry)
        self.notes = QtWidgets.QLabel("")
        self.notes.setWordWrap(True)
        self.notes.setStyleSheet("color: #b9770e")
        lay.addWidget(self.notes)
        foot = QtWidgets.QLabel(f"Locked: these bars are given to the beams; unlocked: to be designed. {NO_CHECK[0].upper()}"
                                f"{NO_CHECK[1:]}. Changing the bars keeps the analysis results.")
        foot.setWordWrap(True)
        lay.addWidget(foot)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        # fill the cards
        for sp in self.spans:
            r = self.start[sp.key()]
            for zk, pn in self.tab_of[sp.key()].panels.items():
                pn.set_value(r.zones.get(zk) or BeamZone(), self._long_default, self._tie_default, self._sp_default)
        self._corners_changed()
        self._fill_section()
        for w in (self.cover, self.aggregate):
            w.valueChanged.connect(self.redraw)
        for w in (self.end_zone, self.support_zone):
            w.currentIndexChanged.connect(self.redraw)
        self.corner_top.currentIndexChanged.connect(self._corners_changed)
        self.corner_bottom.currentIndexChanged.connect(self._corners_changed)
        self.fit_line.toggled.connect(self._fit_toggled)
        self.beam_section.activated.connect(self._section_chosen)
        self.new_section_btn.clicked.connect(self._new_section)
        self.stirrup_zone.currentIndexChanged.connect(self.redraw)
        self._first = {"long": self.long_mat.currentText(), "tie": self.tie_mat.currentText(),
                       "cover": self.cover.model_value(), "aggregate": self.aggregate.model_value(),
                       "end_zone": self.end_zone.currentData(), "support_zone": self.support_zone.currentData(),
                       "stirrup_zone": self.stirrup_zone.currentData(), "locked": self.lock.isChecked()}
        self._loading = False
        _fit_to_screen(self, 1360, 960)
        self.redraw()

    # ------------------------------------------------------------------- values
    def _section_of(self, frame: str) -> str:
        return self.section_changes.get(frame, self.model.frames[frame].section)

    def span_value(self, sp: Span) -> SpanRebar:
        """The bars of ``sp`` as edited here (along its line): what the spans share - from the
        fields above where they were changed, else the span's own -, its ends, tag and zones."""
        r = copy.deepcopy(self.start[sp.key()])
        t = self.tab_of[sp.key()]
        cur = {"long": self.long_mat.currentText(), "tie": self.tie_mat.currentText(),
               "cover": self.cover.model_value(), "aggregate": self.aggregate.model_value(),
               "end_zone": self.end_zone.currentData(), "support_zone": self.support_zone.currentData(),
               "stirrup_zone": self.stirrup_zone.currentData(), "locked": self.lock.isChecked()}
        first = getattr(self, "_first", cur)
        has_mats = bool(rebar_materials(self.model))
        for key, attr in (("long", "long_material"), ("tie", "tie_material"), ("cover", "cover"),
                          ("aggregate", "aggregate"), ("end_zone", "end_zone"), ("support_zone", "support_zone"),
                          ("stirrup_zone", "stirrup_zone"), ("locked", "locked")):
            if key in ("long", "tie") and not has_mats:
                continue
            if cur[key] != first[key] or len(self.spans) == 1:
                setattr(r, attr, cur[key])
        r.corner_top, r.corner_bottom = self.corner_top.size(), self.corner_bottom.size()
        r.zones = {zk: pn.value() for zk, pn in t.panels.items()}
        kinds = t.kinds()
        r.start_kind, r.end_kind = kinds[0], kinds[1]
        r.label = t.tag.text().strip()
        r.tag_locked = bool(r.label) and t.tag_lock.isChecked()
        return r

    # ------------------------------------------------------------------- the links
    def _neighbour(self, sp: Span, side: int) -> Optional[Span]:
        """The span shown beyond ``sp``'s end ``side`` over a support that takes moment."""
        ends = end_info(self.model, sp, self.span_value(sp))
        nxt = ends[side]["next"]
        if ends[side]["kind"] != MOMENT or nxt is None or nxt.key() not in self.tab_of:
            return None
        return nxt

    def _panel_changed(self, tab: _SpanTab, zk: str):
        if self._loading or self._syncing:
            return
        sp = tab.span
        sides = [0, 1] if sp.kind == "cantilever" else ([0] if zk == "start" else [1] if zk == "end" else [])
        self._syncing = True
        try:
            for side in sides:
                nxt = self._neighbour(sp, side)
                if nxt is None:
                    continue
                other = self.tab_of[nxt.key()].panels[facing_zone(nxt, 1 - side)]
                src = tab.panels[zk].top_stack.value()
                if [b.signature() for b in other.top_stack.value()] != [b.signature() for b in src]:
                    other.top_stack.set_value(src, self._long_default)
        finally:
            self._syncing = False
        self.redraw()

    def _ends_changed(self, *_):
        if not self._loading:
            self.redraw()

    def _corners_changed(self, *_):
        for t in self.tab_of.values():
            for pn in t.panels.values():
                pn.top_stack.set_corner(self.corner_top.size())
                pn.bottom_stack.set_corner(self.corner_bottom.size())
        if not self._loading:
            self.redraw()

    def _fit_toggled(self, on):
        self.elev.fit = on
        self.elev_scroll.update_width()
        self.elev.update()
        self._window_moved()

    def _first_sizes(self):
        """The elevation as tall as it reads well (to scale, it scrolls sideways); the tabs the rest."""
        total = sum(self.split.sizes())
        if total > 0:
            top = min(380, max(260, total - 330))
            self.split.setSizes([top, total - top])

    def _window_moved(self, *_):
        """The overview's box: the part of the spans the elevation shows (the overview only when
        they do not all fit)."""
        bar = self.elev_scroll.horizontalScrollBar()
        long_ = bar.maximum() > 0
        self.overview.setVisible(long_)
        if not long_:
            return
        x0, k = self.elev.x_map
        if k <= 0:
            return
        vw = self.elev_scroll.viewport().width()
        self.overview.set_window((bar.value() - x0) / k, (bar.value() + vw - x0) / k)

    def _go_to(self, station: float):
        x0, k = self.elev.x_map
        bar = self.elev_scroll.horizontalScrollBar()
        bar.setValue(int(x0 + station * k - self.elev_scroll.viewport().width() / 2))

    # ------------------------------------------------------------------- section
    def _frames(self) -> List[str]:
        return [f for sp in self.spans for f in sp.frames]

    def _fill_section(self):
        frames = self._frames()
        now = sorted({self._section_of(f) for f in frames}, key=_natural)
        cb = self.beam_section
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
            self.section_note.setText(f"changed here from {', '.join(was)} ({len(changed)} beam(s)): on OK the model "
                                      f"changes and the analysis is run again")
            self.section_note.setStyleSheet("color: #b9770e")
        else:
            self.section_note.setText(f"{len(frames)} beam(s)" + (" - choosing one gives it to all of them"
                                                                  if len(now) > 1 else ""))
            self.section_note.setStyleSheet("")

    def _give_section(self, sec: str):
        if sec not in self.model.frame_sections:
            return
        for f in self._frames():
            if sec == self.model.frames[f].section:
                self.section_changes.pop(f, None)
            else:
                self.section_changes[f] = sec
        self._fill_section()
        self.redraw()

    def _section_chosen(self, _i=None):
        sec = self.beam_section.currentData()
        if sec:
            self._give_section(sec)

    def _new_section(self):
        from .section_manager import new_section_like
        base = self.beam_section.currentData() or self._section_of(self._frames()[0])
        key = "Concrete Tee" if getattr(self.model.frame_sections.get(base), "shape", "") == "Concrete Tee" \
            else "Rectangular"
        try:
            sec = new_section_like(self.doc, self, base, key)
        except Exception as exc:  # (a locked reference, the analysis running ...)
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), str(exc))
            return
        if sec:
            self._fill_section()
            self._give_section(sec)

    # ------------------------------------------------------------------- drawing
    def _shape(self, section: str):
        s = self.model.frame_sections.get(section)
        if s is None or not s.t3:
            return None
        L = self.model.units.factor("length")
        if s.shape == "Concrete Tee" and s.tw:
            return {"b": s.tw * L, "h": s.t3 * L, "bf": (s.t2 or s.tw) * L, "tf": (s.tf or 0) * L}
        return {"b": (s.t2 or 0) * L, "h": s.t3 * L}

    def redraw(self, *_):
        if self._loading:
            return
        m = self.model
        L = m.units.factor("length")
        ln, sub, a0 = self.line, self.sub, self.offset
        kl, ul = self.du.factor(None, "length"), self.du.label(None, "length")
        depths = []
        for f in sub.frames:
            sec = m.frame_sections.get(self._section_of(f))
            a, b = sub.frame_stations(f)
            depths.append((a, b, sec.t3 * L if sec is not None and sec.t3 else 0.5))
        sups = support_geometry(m, sub)
        half = {round(st + a0, 9): (w / 2 / L if kind != "restraint" else 0.0) for st, (kind, w, _gd) in sups.items()}
        parts, covers, sparts, scovers, span_tags = [], [], [], [], []
        values = {sp.key(): self.span_value(sp) for sp in self.spans}
        self.stirrup_zones = {}
        for sp in self.spans:
            g = sp.segment
            r = values[sp.key()]
            span_tags.append((g.start - a0, g.end - a0, r.label or "rebar (no tag)", True))
            for zk, a, b in zone_layout(m, sp, r):
                z = copy.deepcopy(r.zones.get(zk)) if r.zones.get(zk) is not None else None
                pos = "cant_supp" if sp.kind == "cantilever" else ZONE_COLOR[zk]
                parts.append((pos, a - a0, b - a0, z, r.label, True, 1 if sp.kind == "cantilever" else ZONE_NUMBER[zk],
                              pos))
                covers.append(r.cover * L)
            faces = (half.get(round(g.start, 9), 0.0), half.get(round(g.end, 9), 0.0))
            lay_s = stirrup_layout(m, sp, r, faces)
            self.stirrup_zones[sp.key()] = lay_s
            for zk, a, b in lay_s:
                z = copy.deepcopy(r.zones.get(zk)) if r.zones.get(zk) is not None else None
                pos = "cant_supp" if sp.kind == "cantilever" else ZONE_COLOR[zk]
                sparts.append((pos, a - a0, b - a0, z, r.label, True, 1, pos))
                scovers.append(r.cover * L)
        geom = {"depths": depths, "supports": sups, "parts": parts, "span_tags": span_tags,
                "diam": {n: rs.diameter * L for n, rs in m.rebar_sizes.items()}, "cover": self.cover.model_value() * L,
                "covers": covers, "stirrup_parts": sparts, "stirrup_covers": scovers}
        self.elev.set_data(sub, 0.25, 1 / 3, kl, ul, "", geom, L)
        self.elev_scroll.update_width()
        self.overview.set_data(sub.length, [(sp.segment.start - a0, sp.segment.end - a0, span_title(m, sp),
                                             next((d for a, b, d in depths if a <= sp.segment.start - a0 + 1e-9 <= b),
                                                  0.5)) for sp in self.spans],
                               [(st, kind) for st, (kind, _w, _g) in sups.items()])
        QtCore.QTimer.singleShot(0, self._window_moved)
        sizes = m.rebar_sizes
        km = self.k / L

        def dmap(size):
            return sizes[size].diameter * L if size in sizes else 0.0
        notes = []
        for sp in self.spans:
            t = self.tab_of[sp.key()]
            r = values[sp.key()]
            ends = end_info(m, sp, r)
            for side in (0, 1):
                t.kind_why[side].setText(ends[side]["why"])
            for zk, pn in t.panels.items():
                if sp.kind == "span":
                    pn.setTitle(f"{ZONE_NUMBER[zk]}  {ZONE_TITLES[zk]}" +
                                ("" if zk == "mid" else f" - {KIND_TITLES[ends[0 if zk == 'start' else 1]['kind']]}"))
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
                color = "#7d3c98" if sp.kind == "cantilever" else \
                    {"start": "#d35400", "mid": "#2471a3", "end": "#c0392b"}[zk]
                pn.view.set_data(shp, layers, cover, td, km, self.ulen, color, z.stirrup_legs)
                if shp:
                    tl = [max(b.diameters(dmap)) for b in z.top_layers() if b.total()]
                    bl = [max(b.diameters(dmap)) for b in z.bottom_layers() if b.total()]
                    pn.top_stack.set_limit(max_layers(shp["h"], cover, td, tl or [0.02], bl))
                    pn.bottom_stack.set_limit(max_layers(shp["h"], cover, td, bl or [0.02], tl))
            probs = []
            for sec in secs:
                probs += [f"do not fit - {p}" for p in span_fit_problems(m, r, sec, zone_keys(sp))]
            if sp.kind == "span":
                probs += bottom_into_support(m, r, ends)
            for side in (0, 1):
                e = ends[side]
                own = r.zones.get(facing_zone(sp, side))
                if sp.kind == "span" and e["kind"] == PINNED and own is not None and \
                        (own.top.total() > 2 or any(b.total() for b in own.top_layers()[1:])):
                    probs.append(f"{'start' if side == 0 else 'end'}: more top bars than the corners at a pinned end "
                                 f"(no moment there by the model) - kept as given")
            t.notes.setText("; ".join(probs))
            zs = self.stirrup_zones.get(sp.key(), [])
            rule = dict(STIRRUP_ZONES).get(r.stirrup_zone, r.stirrup_zone)
            t.stirrup_info.setText("Stirrup zones (" + rule + "): " + ", ".join(
                f"{ZONE_TITLES[zk].lower() if sp.kind == 'span' else 'cantilever'} {(b - a) * kl:.3g} {ul}"
                for zk, a, b in zs) + " - the stirrups of each card over its zone; the top bars over theirs (above)")
            t.laps.setText(("Development / class B tension lap lengths (ACI 318-19 25.4.2, 25.5): " +
                            lengths_text(set_lengths(m, "Beam", r, secs), self.k / L, self.ulen, "Beam"))
                           if r.zones else "")
            # the spans beyond the selection over a support that takes moment
            for side in (0, 1):
                e = ends[side]
                nxt = e["next"]
                if e["kind"] != MOMENT or nxt is None or nxt.key() in values:
                    continue
                o = read_span(m, nxt)
                if o is None:
                    continue
                mine_z, theirs = r.zones.get(facing_zone(sp, side)), o.zones.get(facing_zone(nxt, 1 - side))
                a_ = [b.signature() for b in mine_z.top_layers()] if mine_z else []
                b_ = [b.signature() for b in theirs.top_layers()] if theirs else []
                if a_ != b_:
                    edited = a_ != self._top_start.get((sp.key(), facing_zone(sp, side)))
                    notes.append(f"{span_title(m, nxt)} (not shown) has top bars {theirs.top_text() if theirs else '-'} "
                                 f"over its support with {span_title(m, sp)} ({mine_z.top_text() if mine_z else '-'} "
                                 f"here)" + (" - changed here: on OK it takes these" if edited and self.carry.isChecked()
                                             else " - not changed here: left as they are"))
        self.notes.setText(("Over a support the top bars are one set of bars: " + "; ".join(notes)) if notes else "")

    # ------------------------------------------------------------------- OK
    def accept(self):
        values = {sp.key(): self.span_value(sp) for sp in self.spans}
        sections = dict(self.section_changes)
        carry = self.carry.isChecked()
        spans = list(self.spans)
        top_start = dict(self._top_start)
        carried: List[str] = []

        def change(model):
            for sp in spans:
                write_span(model, sp, values[sp.key()])
                for f in sp.frames:
                    model.frames[f].reinforcement = None  # (a beam's own bars: no rebar set)
            for f, sec in sections.items():
                if f in model.frames and sec in model.frame_sections:
                    model.frames[f].section = sec
            if not carry:
                return
            shown = {sp.key() for sp in spans}
            for sp in spans:
                r = values[sp.key()]
                for side, e in enumerate(end_info(model, sp, r)):
                    nxt = e["next"]
                    if e["kind"] != MOMENT or nxt is None or nxt.key() in shown:
                        continue
                    o = read_span(model, nxt)
                    src = r.zones.get(facing_zone(sp, side))
                    if o is None or src is None or \
                            [b.signature() for b in src.top_layers()] == top_start.get((sp.key(), facing_zone(sp, side))):
                        continue  # (not changed here: the span beyond is left as it is)
                    z = o.zone(facing_zone(nxt, 1 - side))
                    if [b.signature() for b in z.top_layers()] != [b.signature() for b in src.top_layers()]:
                        z.set_layers(copy.deepcopy(src.top_layers()), z.bottom_layers())
                        write_span(model, nxt, o)
                        carried.append(span_title(model, nxt))
        try:
            if sections:
                self.doc.edit(change, "model")
            else:
                self.doc.edit_design(change, "design")
        except Exception as exc:  # (a locked reference, the analysis running ...)
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), str(exc))
            return
        self.carried = carried
        if carried:
            self.doc.note(f"Beam rebar: the top bars over the support went on into {', '.join(carried)} too (one set "
                          f"of bars over a support)", "info")
        super().accept()
