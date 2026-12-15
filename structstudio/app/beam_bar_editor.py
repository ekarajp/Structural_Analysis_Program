"""Beam Rebar > Edit Bars... / Bars by Length... (2026-12-15): a beam's longitudinal bars placed by
hand, as a column's - each with its own place in the section, its own length and its ends.

The window shows the section at a cut and, under it, the span along the beam line.  The cut is at
one of the span's sections (a bar placed there runs as far as that section's bars: its top bars,
or its bottom bars) or anywhere along the span (a bar placed there has a length of its own - the
span from support to support at first).  The length of a bar is set in the table (from the
centre of the span's start support) or by dragging its ends in the strip below; each end is
straight or hooked 90 / 180 degrees down, up or in.

Coordinates in the section: from mid-depth up (2) and from the web's centre line across (3) - to
the right seen from the start of the beam line.  What does not fit (outside the stirrups, closer
than ACI 318-19 25.2.1 to another bar, a hook that does not fit in the beam) is ringed red and
listed below.
"""
from __future__ import annotations

import copy
import re
from typing import Dict, List, Optional

from PySide6 import QtCore, QtGui, QtWidgets

from ..model.beam_rebar import (BeamBar, Span, ZONE_TITLES, CANTILEVER_TITLE, bottom_layout, end_info,
                                hand_bar_problems, hand_extent, line_hand_bars, section_at, zone_keys, zone_layout)
from ..model.reinforcement import section_shape
from .beam_elevation import HAND_COLOR
from .column_bar_editor import BarCanvas
from .reinforcement_dialogs import sizes_by_diameter
from .reinforcement_views import _pen

SNAP_PX = 8.0
END_PICK_PX = 8.0
# the ends of a bar, as offered: (hook, direction)
END_CHOICES = [("", "", "Straight"), ("90", "down", "90° down"), ("90", "up", "90° up"), ("90", "in", "90° in"),
               ("180", "down", "180° down"), ("180", "up", "180° up"), ("180", "in", "180° in")]


def _end_index(kind: str, dirn: str) -> int:
    for i, (k, d, _t) in enumerate(END_CHOICES):
        if k == kind and (not k or d == dirn):
            return i
    return 0


def cut_station(model, sp: Span, r, zk: str, supports: dict) -> float:
    """Where section ``zk`` of span ``sp`` is cut (station): in its zone, inside both its top and
    its bottom bars' reach - as the elevation draws the cut.  ``supports``: {station: (kind,
    width m, girder depth m)}."""
    g = sp.segment
    if sp.kind == "cantilever" or zk == "mid":
        return (g.start + g.end) / 2
    L = model.units.factor("length")
    ends = end_info(model, sp, r)
    tp = next((b - a for k, a, b in zone_layout(model, sp, r, ends) if k == zk), g.length / 4)
    bp = next((b - a for k, a, b in bottom_layout(model, sp, r, ends) if k == zk), g.length / 4)
    w = supports.get(round(g.start if zk == "start" else g.end, 9), ("", 0.0, 0.0))
    face = (w[1] / 2 / L) if w[0] != "restraint" else 0.0
    d_ = face + max(min(tp, bp) - face, 0.0) / 2
    return g.start + d_ if zk == "start" else g.end - d_


class HandStrip(QtWidgets.QWidget):
    """The span along the beam line (a little of the spans beyond): the beam, its supports, where
    its sections' bars stop, the bars placed by hand (this span's strong), the cut.  A click
    moves the cut there (or picks a bar of this span); the ends of the bar picked can be dragged."""

    cut_moved = QtCore.Signal(float)
    picked = QtCore.Signal(object)  # (the bar's number - 1 in this span, or None)
    end_pressed = QtCore.Signal()
    end_dragged = QtCore.Signal(int, int, float)  # (bar, side 0 start / 1 end, station)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(170)
        self.setMouseTracking(True)
        self.d: Optional[dict] = None
        self.selected: Optional[int] = None
        self._drag: Optional[tuple] = None
        self.grid = 0.05  # (model units: set by the editor)

    def set_data(self, d: dict):
        self.d = d
        self.update()

    # ------------------------------------------------------------------ geometry
    def _map(self):
        d = self.d
        r = self.rect().adjusted(14, 26, -14, -36)
        lo, hi = d["range"]
        sx = r.width() / max(hi - lo, 1e-9)
        return r, lo, sx

    def X(self, st: float) -> float:
        r, lo, sx = self._map()
        return r.left() + (st - lo) * sx

    def st_of(self, x: float) -> float:
        r, lo, sx = self._map()
        return lo + (x - r.left()) / sx

    def Y(self, y2_m: float) -> float:
        """px of a height y2 (m up from mid-depth) - the depth drawn 80 px, whatever it is."""
        r, _lo, _sx = self._map()
        h = max(self.d["h"], 1e-6)
        top = r.top() + 12
        return top + (h / 2 - y2_m) / h * 80.0

    def snap(self, st: float) -> float:
        r, _lo, sx = self._map()
        tol = SNAP_PX / max(sx, 1e-9)
        best = None
        for c in self.d["snaps"]:
            if abs(st - c) <= tol and (best is None or abs(st - c) < abs(st - best)):
                best = c
        if best is not None:
            return best
        return round(st / self.grid) * self.grid if self.grid > 0 else st

    # ------------------------------------------------------------------ mouse
    def _end_at(self, p: QtCore.QPointF):
        if self.selected is None or not self.d:
            return None
        for bar in self.d["bars"]:
            if bar["own"] != self.selected:
                continue
            y = self.Y(bar["y2"])
            for side, st in ((0, bar["a"]), (1, bar["b"])):
                if abs(p.x() - self.X(st)) <= END_PICK_PX and abs(p.y() - y) <= END_PICK_PX:
                    return side
        return None

    def _bar_at(self, p: QtCore.QPointF):
        best, bd = None, None
        for bar in self.d["bars"]:
            if bar["own"] is None:
                continue
            xa, xb, y = self.X(bar["a"]), self.X(bar["b"]), self.Y(bar["y2"])
            if xa - 4 <= p.x() <= xb + 4 and abs(p.y() - y) <= 6 and (bd is None or abs(p.y() - y) < bd):
                best, bd = bar["own"], abs(p.y() - y)
        return best

    def mousePressEvent(self, ev):
        if not self.d:
            return
        p = ev.position()
        side = self._end_at(p)
        if side is not None:
            self._drag = (self.selected, side)
            self.end_pressed.emit()
            return
        b = self._bar_at(p)
        if b is not None:
            self.picked.emit(b)
            return
        self.cut_moved.emit(self.snap(self.st_of(p.x())))

    def mouseMoveEvent(self, ev):
        if not self.d:
            return
        p = ev.position()
        if self._drag is not None:
            i, side = self._drag
            self.end_dragged.emit(i, side, self.snap(self.st_of(p.x())))
            return
        self.setCursor(QtCore.Qt.SizeHorCursor if self._end_at(p) is not None else QtCore.Qt.ArrowCursor)

    def mouseReleaseEvent(self, ev):
        self._drag = None

    # ------------------------------------------------------------------ drawing
    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        pal = self.palette()
        fg, bg = pal.color(QtGui.QPalette.WindowText), pal.color(QtGui.QPalette.Base)
        p.fillRect(self.rect(), bg)
        d = self.d
        if not d:
            return
        dark = bg.lightness() < 128
        concrete = QtGui.QColor("#4a4f57") if dark else QtGui.QColor("#e3e1dc")
        r, lo, sx = self._map()
        top, bot = self.Y(d["h"] / 2), self.Y(-d["h"] / 2)
        # the beam: this span strong, the spans beyond faint
        for a, b, mine in d["spans"]:
            col = QtGui.QColor(concrete)
            col.setAlpha(255 if mine else 120)
            p.fillRect(QtCore.QRectF(self.X(max(a, lo)), top, self.X(min(b, d["range"][1])) - self.X(max(a, lo)),
                                     bot - top), col)
        p.setPen(_pen(fg, 1.0))
        p.drawLine(QtCore.QPointF(r.left(), top), QtCore.QPointF(r.right(), top))
        p.drawLine(QtCore.QPointF(r.left(), bot), QtCore.QPointF(r.right(), bot))
        # supports: their width, above and below
        for st, w in d["supports"]:
            if not (lo - 1e-9 <= st <= d["range"][1] + 1e-9):
                continue
            xa, xb = self.X(st - w), self.X(st + w)
            sup = QtGui.QColor(fg)
            sup.setAlpha(60)
            p.fillRect(QtCore.QRectF(xa, top - 14, max(xb - xa, 2.0), bot - top + 28), sup)
            p.setPen(_pen(fg, 0.8, QtCore.Qt.DashDotLine))
            p.drawLine(QtCore.QPointF(self.X(st), top - 18), QtCore.QPointF(self.X(st), bot + 18))
        # where this span's sections' bars stop (ticks over and under the beam)
        p.setPen(_pen(fg, 0.8))
        for st in d["ticks_top"]:
            p.drawLine(QtCore.QPointF(self.X(st), top - 6), QtCore.QPointF(self.X(st), top))
        for st in d["ticks_bottom"]:
            p.drawLine(QtCore.QPointF(self.X(st), bot), QtCore.QPointF(self.X(st), bot + 6))
        # the sections' outer bars (faint): top and bottom
        grey = QtGui.QColor(fg)
        grey.setAlpha(70)
        p.setPen(_pen(grey, 1.2))
        for a, b, y2 in d["pattern"]:
            p.drawLine(QtCore.QPointF(self.X(a), self.Y(y2)), QtCore.QPointF(self.X(b), self.Y(y2)))
        # the bars placed by hand
        for bar in d["bars"]:
            col = QtGui.QColor(HAND_COLOR)
            if bar["own"] is None:
                col.setAlpha(80)
            strong = bar["own"] is not None and bar["own"] == self.selected
            p.setPen(_pen(col, 3.4 if strong else 1.8))
            y = self.Y(bar["y2"])
            xa, xb = self.X(bar["a"]), self.X(bar["b"])
            p.drawLine(QtCore.QPointF(xa, y), QtCore.QPointF(xb, y))
            for x, (kind, dirn), side in ((xa, bar["hooks"][0], -1), (xb, bar["hooks"][1], 1)):
                if kind not in ("90", "180"):
                    continue
                if dirn == "in":
                    p.drawEllipse(QtCore.QPointF(x, y), 3.5, 3.5)
                    continue
                v = 12.0 if dirn == "down" else -12.0
                if kind == "90":
                    p.drawLine(QtCore.QPointF(x, y), QtCore.QPointF(x, y + v))
                else:
                    p.drawLine(QtCore.QPointF(x, y), QtCore.QPointF(x, y + v * 0.6))
                    p.drawLine(QtCore.QPointF(x, y + v * 0.6), QtCore.QPointF(x - side * 9, y + v * 0.6))
            if strong:  # (its ends: handles to drag)
                p.setBrush(QtGui.QColor(HAND_COLOR))
                for x in (xa, xb):
                    p.drawRect(QtCore.QRectF(x - 4, y - 4, 8, 8))
                p.setBrush(QtCore.Qt.NoBrush)
        # the cut
        xc = self.X(d["cut"])
        p.setPen(_pen(QtGui.QColor("#e74c3c"), 1.6, QtCore.Qt.DashLine))
        p.drawLine(QtCore.QPointF(xc, top - 22), QtCore.QPointF(xc, bot + 22))
        p.setPen(fg)
        f = p.font()
        f.setPointSizeF(max(7.0, f.pointSizeF() - 1))
        p.setFont(f)
        p.drawText(QtCore.QPointF(xc + 4, top - 10), d.get("cut_text", ""))
        p.drawText(QtCore.QRectF(r.left(), self.height() - 18, r.width(), 16), QtCore.Qt.AlignLeft,
                   "Click: cut there · click a bar: pick it · drag its square ends: its length")


class BeamBarEditor(QtWidgets.QDialog):
    """The bars placed by hand of one span (``span``) of the Beam Rebar window ``dialog``; opened
    at its section ``zone`` (None: the middle of the span, anywhere).  The result:
    :meth:`result_bars` (along the line)."""

    def __init__(self, dialog, span: Span, zone: Optional[str] = None, parent=None):
        super().__init__(parent or dialog)
        self.dialog, self.span = dialog, span
        m = self.model = dialog.model
        self.line = span.line
        self.key = span.key()
        self.L = L = m.units.factor("length")
        self.bars: List[BeamBar] = copy.deepcopy(dialog.hand_of(self.key))
        self._undo: List[List[BeamBar]] = []
        self.k, self.ulen = dialog.k / L, dialog.ulen  # (m -> shown in the section; its unit)
        self.kl, self.ul = dialog.du.factor(None, "length"), dialog.du.label(None, "length")  # (model -> shown)
        # (places in the section: to the millimetre whatever the unit - m 3, cm 1, mm 0)
        import math as _math
        self.places = max(dialog.du.decimals("section_dim"), int(round(_math.log10(max(1000.0 / self.k, 1.0)))))
        sizes = m.rebar_sizes
        self.diam = lambda sz: sizes[sz].diameter * L if sz in sizes else 0.0
        self.setWindowTitle(f"Bars by Hand - {dialog.span_name(span)}")
        lay = QtWidgets.QVBoxLayout(self)
        # the cut: a section of the span, or anywhere
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Section at"))
        self.cut_box = QtWidgets.QComboBox()
        for zk in zone_keys(span):
            n = dialog.numbers.get((self.key, zk), 0)
            t = CANTILEVER_TITLE if span.kind == "cantilever" else ZONE_TITLES[zk]
            self.cut_box.addItem(f"Section {n} · {t}", zk)
        self.cut_box.addItem("Anywhere", "")
        self.cut_box.setToolTip("A bar placed at a section runs as far as that section's bars; placed "
                                "anywhere, it has its own length")
        row.addWidget(self.cut_box)
        self.cut_x = QtWidgets.QDoubleSpinBox()
        self.cut_x.setDecimals(3)
        self.cut_x.setRange(-0.5 * span.length * self.kl, 1.5 * span.length * self.kl)
        self.cut_x.setSingleStep(0.05 * self.kl / L if L else 0.05)
        self.cut_x.setSuffix(f" {self.ul}")
        self.cut_x.setKeyboardTracking(False)
        self.cut_x.setToolTip("From the centre of the span's start support")
        row.addWidget(self.cut_x)
        row.addSpacing(10)
        self.copy_btn = QtWidgets.QToolButton()
        self.copy_btn.setText("Same as")
        self.copy_btn.setToolTip("The bars placed by hand at another section, put at this section")
        self.copy_btn.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.copy_btn.setMenu(QtWidgets.QMenu(self.copy_btn))
        self.copy_btn.menu().aboutToShow.connect(self._fill_copy)
        row.addWidget(self.copy_btn)
        row.addStretch(1)
        lay.addLayout(row)
        # tools
        tools = QtWidgets.QHBoxLayout()
        self.sel_btn, self.add_btn = QtWidgets.QToolButton(), QtWidgets.QToolButton()
        self.sel_btn.setText("Select")
        self.add_btn.setText("Add Bar")
        modes = QtWidgets.QButtonGroup(self)
        for b in (self.sel_btn, self.add_btn):
            b.setCheckable(True)
            modes.addButton(b)
            tools.addWidget(b)
        self.sel_btn.setChecked(True)
        self.sel_btn.setToolTip("Click or drag a box to select; drag to move; arrows to nudge; Delete")
        self.add_btn.setToolTip("Click to place a bar; right click or Esc when done")
        tools.addSpacing(8)
        tools.addWidget(QtWidgets.QLabel("Size"))
        self.size = QtWidgets.QComboBox()
        for n in sizes_by_diameter(m):
            self.size.addItem(n, n)
        first = next((b.size for b in self.bars if b.size), dialog._long_default)
        if self.size.findData(first) >= 0:
            self.size.setCurrentIndex(self.size.findData(first))
        self.size.setToolTip("Size of new bars; with bars selected, changes theirs")
        tools.addWidget(self.size)
        self.mirror = QtWidgets.QCheckBox("Mirror ↔")
        self.mirror.setToolTip("Add a mirror bar across the web's centre line")
        tools.addWidget(self.mirror)
        self.del_btn = QtWidgets.QToolButton()
        self.del_btn.setText("Delete")
        tools.addWidget(self.del_btn)
        tools.addSpacing(8)
        tools.addWidget(QtWidgets.QLabel("Grid"))
        self.grid = QtWidgets.QDoubleSpinBox()
        self.grid.setDecimals(max(0, self.places))
        self.grid.setRange(0.005 * self.k, 0.2 * self.k)
        self.grid.setSingleStep(0.005 * self.k)
        self.grid.setValue(0.025 * self.k)
        self.grid.setSuffix(f" {self.ulen}")
        tools.addWidget(self.grid)
        tools.addStretch(1)
        self.undo_btn = QtWidgets.QToolButton()
        self.undo_btn.setText("Undo")
        self.undo_btn.setShortcut(QtGui.QKeySequence.Undo)
        tools.addWidget(self.undo_btn)
        lay.addLayout(tools)
        # section | table
        body = QtWidgets.QHBoxLayout()
        self.canvas = BarCanvas()
        self.canvas.setMinimumSize(300, 300)
        self.canvas.diam = self.diam
        self.canvas.k, self.canvas.unit, self.canvas.places = self.k, self.ulen, self.places
        body.addWidget(self.canvas, 2)
        self.table = QtWidgets.QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(["Size", f"Across [{self.ulen}]", f"Up [{self.ulen}]", "Length",
                                              f"Start [{self.ul}]", f"End [{self.ul}]", "Start end", "End end"])
        self.table.verticalHeader().setDefaultSectionSize(26)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.table.setToolTip("The bars placed by hand in this span: across from the web's centre line, up from "
                              "mid-depth; start and end from the centre of the span's start support")
        body.addWidget(self.table, 3)
        lay.addLayout(body, 1)
        self.strip = HandStrip()
        self.strip.grid = 0.05 / L
        lay.addWidget(self.strip)
        self.status = QtWidgets.QLabel("")
        lay.addWidget(self.status)
        self.problems = QtWidgets.QLabel("")
        self.problems.setWordWrap(True)
        self.problems.setStyleSheet("color: #c0392b;")
        lay.addWidget(self.problems)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        # signals
        self.sel_btn.toggled.connect(lambda on: on and self.canvas.set_mode("select"))
        self.add_btn.toggled.connect(lambda on: on and self.canvas.set_mode("add"))
        self.size.activated.connect(self._size_chosen)
        self.size.currentIndexChanged.connect(lambda *_: setattr(self.canvas, "new_size", self.size.currentData()))
        self.mirror.toggled.connect(lambda on: setattr(self.canvas, "mirror_2", bool(on)))
        self.grid.valueChanged.connect(self._grid_changed)
        self.del_btn.clicked.connect(self.canvas.delete_selected)
        self.undo_btn.clicked.connect(self.undo)
        self.canvas.about_to_change.connect(self._push_undo)
        self.canvas.changed.connect(self._from_canvas)
        self.canvas.selection_changed.connect(self._canvas_selected)
        self.table.itemSelectionChanged.connect(self._rows_selected)
        self.cut_box.currentIndexChanged.connect(self._cut_chosen)
        self.cut_x.valueChanged.connect(self._cut_typed)
        self.strip.cut_moved.connect(self._cut_at)
        self.strip.picked.connect(self._pick)
        self.strip.end_pressed.connect(self._push_undo)
        self.strip.end_dragged.connect(self._end_dragged)
        self.canvas.new_size = self.size.currentData()
        self._grid_changed()
        self._selected: set = set()
        self._shown: List[int] = []
        if zone:
            self._zone, self._cut = zone, self._section_station(zone)
        else:
            self._zone, self._cut = "", (span.segment.start + span.segment.end) / 2
        self.cut_box.blockSignals(True)
        self.cut_box.setCurrentIndex(self.cut_box.findData(self._zone))
        self.cut_box.blockSignals(False)
        self._fill_table()
        self._refresh()
        self.resize(1100, 760)

    # ------------------------------------------------------------------ data
    def _values(self) -> Dict[tuple, object]:
        """The bars of the spans shown, as edited in the Beam Rebar window - this span's bars placed
        by hand as they are here."""
        vals = self.dialog.edit_values()
        r = vals.get(self.key)
        if r is None:
            r = self.dialog.span_value(self.span)
        r = copy.deepcopy(r)
        r.hand_bars = copy.deepcopy(self.bars)
        vals[self.key] = r
        return vals

    def _r(self):
        return self._values()[self.key]

    def extent(self, bar: BeamBar, r=None):
        r = r or self._r()
        return hand_extent(self.model, self.span, r, bar)

    def _section_station(self, zk: str) -> float:
        return cut_station(self.model, self.span, self._r(), zk, self.dialog.supports)

    def _push_undo(self):
        self._undo.append(copy.deepcopy(self.bars))
        del self._undo[:-50]

    def undo(self):
        if self._undo:
            self.bars = self._undo.pop()
            self._fill_table()
            self._refresh()

    def result_bars(self) -> List[BeamBar]:
        return copy.deepcopy(self.bars)

    # ------------------------------------------------------------------ the cut
    def _cut_chosen(self, *_):
        zk = self.cut_box.currentData()
        self._zone = zk or ""
        if zk:
            self._cut = self._section_station(zk)
        self._refresh()

    def _cut_typed(self, v: float):
        if getattr(self, "_setting_cut", False):
            return
        self._cut_at(self.span.segment.start + v / self.kl)

    def _cut_at(self, st: float):
        self._zone = ""
        self.cut_box.blockSignals(True)
        self.cut_box.setCurrentIndex(self.cut_box.findData(""))
        self.cut_box.blockSignals(False)
        self._cut = st
        self._refresh()

    # ------------------------------------------------------------------ the canvas
    def _grid_changed(self, *_):
        self.canvas.grid_step = self.grid.value() / self.k
        self.canvas.update()

    def _from_canvas(self):
        """The canvas's bars back into the bars of the span: moved, resized, deleted, added."""
        L = self.L
        shown = {cb.get("key") for cb in self.canvas.bars if cb.get("key") is not None}
        gone = set(self._shown) - shown
        keep_sel = set()
        for j, cb in enumerate(self.canvas.bars):
            i = cb.get("key")
            if i is None:
                g = self.span.segment
                bar = BeamBar(cb["y2"] / L, cb["y3"] / L, cb["size"], zone=self._zone,
                              start=-(g.length / 2) if not self._zone else 0.0,
                              end=(g.length / 2) if not self._zone else 0.0)
                self.bars.append(bar)
                cb["key"] = len(self.bars) - 1
            else:
                b = self.bars[i]
                b.y2, b.y3, b.size = cb["y2"] / L, cb["y3"] / L, cb["size"]
            if j in self.canvas.sel:
                keep_sel.add(cb["key"])
        if gone:
            self.bars = [b for i, b in enumerate(self.bars) if i not in gone]
            renum = {}
            k = 0
            for i in range(len(self.bars) + len(gone)):
                if i not in gone:
                    renum[i] = k
                    k += 1
            keep_sel = {renum[i] for i in keep_sel if i in renum}
        self._selected = keep_sel
        self._fill_table()
        self._refresh()

    def _canvas_selected(self):
        self._selected = {self.canvas.bars[j]["key"] for j in self.canvas.sel if j < len(self.canvas.bars)}
        self._select_rows()
        self.strip.selected = next(iter(self._selected)) if len(self._selected) == 1 else None
        self.strip.update()

    def _size_chosen(self, *_):
        sz = self.size.currentData()
        sel = getattr(self, "_selected", set())
        if sel and sz:
            self._push_undo()
            for i in sel:
                self.bars[i].size = sz
            self._fill_table()
            self._refresh()

    # ------------------------------------------------------------------ the strip
    def _pick(self, i):
        self._selected = {i} if i is not None else set()
        a, b = self.extent(self.bars[i]) if i is not None else (0, 0)
        if i is not None and not (a - 1e-9 <= self._cut <= b + 1e-9):
            self._cut_at((a + b) / 2)  # (the cut moved onto it: it shows in the section)
        else:
            self._refresh()
        self._select_rows()

    def _end_dragged(self, i: int, side: int, st: float):
        """An end dragged: the bar takes a length of its own."""
        if not (0 <= i < len(self.bars)):
            return
        bar = self.bars[i]
        a, b = self.extent(bar)
        mid = (self.span.segment.start + self.span.segment.end) / 2
        if side == 0:
            a = min(st, b - 0.05 / self.L)
        else:
            b = max(st, a + 0.05 / self.L)
        bar.zone, bar.start, bar.end = "", a - mid, b - mid
        self._fill_table()
        self._refresh()

    # ------------------------------------------------------------------ the table
    def _fill_table(self):
        t = self.table
        t.blockSignals(True)
        t.setRowCount(len(self.bars))
        r = self._r()
        g = self.span.segment
        for i, bar in enumerate(self.bars):
            size = QtWidgets.QComboBox()
            for n in sizes_by_diameter(self.model):
                size.addItem(n, n)
            if size.findData(bar.size) < 0:
                size.addItem(bar.size or "-", bar.size)
            size.setCurrentIndex(size.findData(bar.size))
            size.activated.connect(lambda _x, i=i, w=size: self._set(i, "size", w.currentData()))
            t.setCellWidget(i, 0, size)
            for col, attr in ((1, "y3"), (2, "y2")):
                box = QtWidgets.QDoubleSpinBox()
                box.setDecimals(max(0, self.places))
                box.setRange(-2.0 * self.k, 2.0 * self.k)
                box.setSingleStep(self.grid.value())
                box.setKeyboardTracking(False)
                box.setValue(getattr(bar, attr) * self.L * self.k)
                box.valueChanged.connect(lambda v, i=i, attr=attr: self._set(i, attr, v / self.k / self.L))
                t.setCellWidget(i, col, box)
            length = QtWidgets.QComboBox()
            for zk in zone_keys(self.span):
                n = self.dialog.numbers.get((self.key, zk), 0)
                length.addItem(f"Section {n}", zk)
            length.addItem("Own", "")
            length.setCurrentIndex(max(length.findData(bar.zone), 0))
            length.setToolTip("Section N: as far as that section's bars; Own: its own start and end")
            length.activated.connect(lambda _x, i=i, w=length: self._set_zone(i, w.currentData()))
            t.setCellWidget(i, 3, length)
            a, b = hand_extent(self.model, self.span, r, bar)
            for col, st, side in ((4, a, 0), (5, b, 1)):
                box = QtWidgets.QDoubleSpinBox()
                box.setDecimals(3)
                box.setRange(-100.0 * self.kl, 1000.0 * self.kl)
                box.setSingleStep(0.05 * self.kl / self.L)
                box.setKeyboardTracking(False)
                box.setValue((st - g.start) * self.kl)
                box.setEnabled(not bar.zone)
                box.setToolTip("" if not bar.zone else "As the section's bars - choose Own to set it")
                box.valueChanged.connect(lambda v, i=i, side=side: self._set_end(i, side, g.start + v / self.kl))
                t.setCellWidget(i, col, box)
            for col, side in ((6, 0), (7, 1)):
                cb = QtWidgets.QComboBox()
                for _k, _d, text in END_CHOICES:
                    cb.addItem(text)
                kind = bar.start_hook if side == 0 else bar.end_hook
                cb.setCurrentIndex(_end_index(kind, bar.hook_dir(side)))
                cb.activated.connect(lambda ix, i=i, side=side: self._set_hook(i, side, ix))
                t.setCellWidget(i, col, cb)
            t.setVerticalHeaderItem(i, QtWidgets.QTableWidgetItem(str(i + 1)))
        t.blockSignals(False)
        self._select_rows()

    def _set(self, i: int, attr: str, v):
        if 0 <= i < len(self.bars) and getattr(self.bars[i], attr) != v:
            self._push_undo()
            setattr(self.bars[i], attr, v)
            self._refresh()

    def _set_zone(self, i: int, zk: str):
        bar = self.bars[i]
        if bar.zone == zk:
            return
        self._push_undo()
        if not zk:  # (its own length: from where it ran)
            a, b = self.extent(bar)
            mid = (self.span.segment.start + self.span.segment.end) / 2
            bar.start, bar.end = a - mid, b - mid
        bar.zone = zk
        self._fill_table()
        self._refresh()

    def _set_end(self, i: int, side: int, st: float):
        bar = self.bars[i]
        if bar.zone:
            return
        mid = (self.span.segment.start + self.span.segment.end) / 2
        self._push_undo()
        if side == 0:
            bar.start = st - mid
        else:
            bar.end = st - mid
        self._refresh()

    def _set_hook(self, i: int, side: int, ix: int):
        kind, dirn, _t = END_CHOICES[ix]
        bar = self.bars[i]
        self._push_undo()
        if side == 0:
            bar.start_hook, bar.start_dir = kind, dirn
        else:
            bar.end_hook, bar.end_dir = kind, dirn
        self._refresh()

    def _select_rows(self):
        t = self.table
        t.blockSignals(True)
        t.clearSelection()
        mode = t.selectionMode()
        t.setSelectionMode(QtWidgets.QAbstractItemView.MultiSelection)
        for i in sorted(getattr(self, "_selected", set())):
            if i < t.rowCount():
                t.selectRow(i)
        t.setSelectionMode(mode)
        t.blockSignals(False)
        self.canvas.sel = {j for j, cb in enumerate(self.canvas.bars) if cb.get("key") in getattr(self, "_selected", set())}
        self.canvas.update()

    def _rows_selected(self):
        self._selected = {ix.row() for ix in self.table.selectionModel().selectedRows()}
        if len(self._selected) == 1:
            self._pick(next(iter(self._selected)))
            return
        self.canvas.sel = {j for j, cb in enumerate(self.canvas.bars) if cb.get("key") in self._selected}
        self.strip.selected = None
        self.canvas.update()
        self.strip.update()

    # ------------------------------------------------------------------ same as
    def _fill_copy(self):
        menu = self.copy_btn.menu()
        menu.clear()
        if not self._zone:
            act = menu.addAction("Choose a section above first")
            act.setEnabled(False)
            return
        d = self.dialog
        for (spk, zk), n in sorted(d.numbers.items(), key=lambda kv: kv[1]):
            if spk == self.key and zk == self._zone:
                continue
            src = self.bars if spk == self.key else d.hand_of(spk)
            have = [b for b in src if b.zone == zk]
            act = menu.addAction(f"Section {n}" + ("" if have else " · none by hand"))
            act.setEnabled(bool(have))
            act.triggered.connect(lambda _=False, spk=spk, zk=zk: self.copy_from(spk, zk))

    def copy_from(self, spk, zk: str):
        """The bars placed by hand at section ``zk`` of span ``spk`` put at this section (those
        placed here before replaced)."""
        src = self.bars if spk == self.key else self.dialog.hand_of(spk)
        new = [copy.deepcopy(b) for b in src if b.zone == zk]
        if not new or not self._zone:
            return
        self._push_undo()
        for b in new:
            b.zone = self._zone
        self.bars = [b for b in self.bars if b.zone != self._zone] + new
        self._fill_table()
        self._refresh()

    # ------------------------------------------------------------------ redraw
    def _refresh(self, *_):
        m, L = self.model, self.L
        vals = self._values()
        hands = line_hand_bars(m, self.line, vals)
        cut = section_at(m, self.line, self._cut, vals, hands)
        r = vals[self.key]
        cv = self.canvas
        shape = section_shape(m, cut["section"])
        if shape and "b" in shape:
            cv.shape = {"b": shape["b"], "h": shape["h"]}
        else:
            cv.shape = None
        rr = cut["r"] or r
        cv.cover = rr.cover * L
        cv.tie_d = self.diam(cut["tie"])
        cv.aggregate = rr.aggregate * L
        mine = [e for e in cut["hand"] if e["span"].key() == self.key]
        others = [e for e in cut["hand"] if e["span"].key() != self.key]
        cv.pattern_bars = [(y2, y3, db) for y2, y3, db, _sz in cut["pattern"]] + \
            [(e["bar"].y2 * L, e["bar"].y3 * L, self.diam(e["bar"].size)) for e in others]
        cv.pattern_on = True
        sel = getattr(self, "_selected", set())
        cv.bars = [{"y2": e["bar"].y2 * L, "y3": e["bar"].y3 * L, "size": e["bar"].size, "key": e["i"]}
                   for e in mine]
        self._shown = [e["i"] for e in mine]
        cv.sel = {j for j, cb in enumerate(cv.bars) if cb["key"] in sel}
        # the problems of this span's bars: listed, and ringed in the section
        probs = [msg for k, _fr, msg in hand_bar_problems(m, self.line, vals) if k == self.key]
        bad = set()
        for msg in probs:
            hit = re.search(r"bar by hand (\d+) - ", msg)
            if hit:
                bad.add(int(hit.group(1)) - 1)
        cv.bad = {j for j, cb in enumerate(cv.bars) if cb["key"] in bad}
        cv.update()
        short = [msg.split(": ", 1)[-1] for msg in probs]
        self.problems.setText("\n".join(short[:6]) + (f"\n... {len(short) - 6} more" if len(short) > 6 else ""))
        g = self.span.segment
        self._setting_cut = True
        self.cut_x.setValue((self._cut - g.start) * self.kl)
        self._setting_cut = False
        n_here = len(mine)
        self.status.setText(f"{len(self.bars)} bar{'s' if len(self.bars) != 1 else ''} by hand in this span · "
                            f"{n_here} at this cut" + (f" · {len(others)} of the next spans" if others else ""))
        self.copy_btn.setEnabled(bool(self._zone))
        self._strip_data(vals, hands, r)

    def _strip_data(self, vals, hands, r):
        m, L, line, sp = self.model, self.L, self.line, self.span
        g = sp.segment
        segs = line.segments
        ctx = 1.5 / L
        lo = g.start - (min(ctx, segs[sp.index - 1].length * 0.4) if sp.index > 0 else 0.4 / L)
        hi = g.end + (min(ctx, segs[sp.index + 1].length * 0.4) if sp.index < len(segs) - 1 else 0.4 / L)
        for e in hands:
            if e["span"].key() == self.key:
                lo, hi = min(lo, e["a"] - 0.2 / L), max(hi, e["b"] + 0.2 / L)
        shape = section_shape(m, m.frames[sp.frames[0]].section) or {"h": 0.5}
        h = shape.get("h") or 0.5
        ends = end_info(m, sp, r)
        tops = zone_layout(m, sp, r, ends)
        bots = bottom_layout(m, sp, r, ends)
        inner = r.cover * L + 0.012
        d = {"range": (lo, hi), "h": h, "cut": self._cut,
             "spans": [(s.start, s.end, k == sp.index) for k, s in enumerate(segs) if s.end > lo and s.start < hi],
             "supports": [(st, (w / 2 / L) if kind != "restraint" else 0.0)
                          for st, (kind, w, _gd) in self.dialog.supports.items()],
             "ticks_top": sorted({round(x, 9) for _k, a, b in tops for x in (a, b)}),
             "ticks_bottom": sorted({round(x, 9) for _k, a, b in bots for x in (a, b)}),
             "pattern": [(g.start, g.end, h / 2 - inner), (g.start, g.end, -h / 2 + inner)],
             "bars": [], "snaps": []}
        for e in hands:
            if e["b"] < lo or e["a"] > hi:
                continue
            b = e["bar"]
            d["bars"].append({"a": e["a"], "b": e["b"], "y2": b.y2 * L,
                              "own": e["i"] if e["span"].key() == self.key else None,
                              "hooks": [(b.start_hook, b.hook_dir(0)), (b.end_hook, b.hook_dir(1))]})
        snaps = {g.start, g.end, (g.start + g.end) / 2}
        for st, w in d["supports"]:
            snaps |= {st, st - w, st + w}
        snaps |= set(d["ticks_top"]) | set(d["ticks_bottom"])
        snaps |= {x for e in hands for x in (e["a"], e["b"])}
        d["snaps"] = sorted(snaps)
        zk = self._zone
        d["cut_text"] = (self.cut_box.currentText().split(" · ")[0] if zk else "cut")
        self.strip.selected = next(iter(self._selected)) if len(getattr(self, "_selected", set())) == 1 else None
        self.strip.set_data(d)
