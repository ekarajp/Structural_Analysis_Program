"""Beam Rebar > Edit Bars... / Manual Rebar... (2026-12-15): a beam's longitudinal bars placed by
hand, as a column's - each with its own place in the section, its own length and its ends.

The window shows the section at a cut and, under it, the span along the beam line.  The cut is at
one of the span's sections (a bar placed there runs as far as that section's bars: its top bars,
or its bottom bars) or anywhere along the span (a bar placed there has a length of its own - the
span from support to support at first).  The length of a bar is set in the table (from the
centre of the span's start support) or by dragging its ends in the strip below; each end is
straight or hooked 90 / 180 degrees down, up or in.

Stirrups can be placed by hand too ("Draw Stirrup"): round bars in the section (click them, then
the first again) or a cross tie (drag bar to bar), each with its size and spacing, placed at a
section (as far as its stirrups) or with its own start and end (typed, or dragged in the row under
the beam in the strip).  A corner with no bar in it somewhere along the run is listed.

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

from ..model.beam_rebar import (BeamBar, BeamTie, Span, ZONE_TITLES, CANTILEVER_TITLE, add_corners, bottom_layout,
                                corner_hold_problems, corner_spots, drop_corners, end_info, hand_bar_problems,
                                hand_extent, hand_tie_problems, line_hand_bars, line_hand_ties, mid_depth_offset,
                                section_at, tie_extent, tie_stations, ties_at, zone_keys, zone_layout)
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
    # (2026-12-15) a whole bar dragged along the beam (Ctrl: a copy of it): started, then moved by
    drag_started = QtCore.Signal(int, bool)  # (bar, a copy)
    bar_moved = QtCore.Signal(float)  # (how far from where it was, along the line)
    # (2026-12-15) the stirrups placed by hand: in a row under the beam - picked, an end dragged,
    # the whole run dragged (Ctrl: a copy)
    tie_picked = QtCore.Signal(object)
    tie_end_dragged = QtCore.Signal(int, int, float)
    tie_drag_started = QtCore.Signal(int, bool)
    tie_moved = QtCore.Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(190)
        self.setMouseTracking(True)
        self.d: Optional[dict] = None
        self.selected: Optional[int] = None
        self.selected_tie: Optional[int] = None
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

    def tie_y(self, k: int = 0) -> float:
        """px of the row of the stirrups placed by hand (under the beam; one row each, up to 3)."""
        return self.Y(-self.d["h"] / 2) + 14 + 7 * min(k, 2)

    # ------------------------------------------------------------------ mouse
    def _tie_end_at(self, p: QtCore.QPointF):
        if self.selected_tie is None or not self.d:
            return None
        for t in self.d.get("ties", ()):
            if t["own"] != self.selected_tie:
                continue
            y = self.tie_y(t["row"])
            for side, st in ((0, t["a"]), (1, t["b"])):
                if abs(p.x() - self.X(st)) <= END_PICK_PX and abs(p.y() - y) <= END_PICK_PX:
                    return side
        return None

    def _tie_at(self, p: QtCore.QPointF):
        for t in self.d.get("ties", ()):
            if t["own"] is None:
                continue
            if self.X(t["a"]) - 4 <= p.x() <= self.X(t["b"]) + 4 and abs(p.y() - self.tie_y(t["row"])) <= 4:
                return t["own"]
        return None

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
        if not self.d or ev.button() != QtCore.Qt.LeftButton:
            return
        p = ev.position()
        side = self._end_at(p)
        if side is not None:
            self._drag = (self.selected, side)
            self.end_pressed.emit()
            return
        side = self._tie_end_at(p)
        if side is not None:
            self._drag = ("tie", self.selected_tie, side)
            self.end_pressed.emit()
            return
        j = self._tie_at(p)
        if j is not None:
            self.tie_picked.emit(j)
            t = next(x for x in self.d["ties"] if x["own"] == j)
            self._move = {"i": j, "x0": p.x(), "a": t["a"], "b": t["b"], "started": False, "tie": True,
                          "copy": bool(ev.modifiers() & QtCore.Qt.ControlModifier)}
            return
        b = self._bar_at(p)
        if b is not None:
            self.picked.emit(b)
            bar = next(x for x in self.d["bars"] if x["own"] == b)
            # (the whole bar: dragged along once the mouse moves - Ctrl: a copy)
            self._move = {"i": b, "x0": p.x(), "a": bar["a"], "b": bar["b"], "started": False,
                          "copy": bool(ev.modifiers() & QtCore.Qt.ControlModifier)}
            return
        self.cut_moved.emit(self.snap(self.st_of(p.x())))

    def _shift(self, d: float) -> float:
        """How far a bar from a to b is moved for a drag of ``d``: either end onto a snap near
        it, else ``d`` to the grid."""
        mv = self._move
        r, _lo, sx = self._map()
        tol = SNAP_PX / max(sx, 1e-9)
        best = None
        for end in (mv["a"], mv["b"]):
            for c in self.d["snaps"]:
                dd = c - end
                if abs(dd - d) <= tol and (best is None or abs(dd - d) < abs(best - d)):
                    best = dd
        if best is not None:
            return best
        return round(d / self.grid) * self.grid if self.grid > 0 else d

    def mouseMoveEvent(self, ev):
        if not self.d:
            return
        p = ev.position()
        if self._drag is not None:
            if self._drag[0] == "tie":
                self.tie_end_dragged.emit(self._drag[1], self._drag[2], self.snap(self.st_of(p.x())))
                return
            i, side = self._drag
            self.end_dragged.emit(i, side, self.snap(self.st_of(p.x())))
            return
        mv = getattr(self, "_move", None)
        if mv is not None and ev.buttons() & QtCore.Qt.LeftButton:
            tie = mv.get("tie", False)
            if not mv["started"]:
                if abs(p.x() - mv["x0"]) < 3:
                    return
                mv["started"] = True
                (self.tie_drag_started if tie else self.drag_started).emit(mv["i"], mv["copy"])
            r, _lo, sx = self._map()
            (self.tie_moved if tie else self.bar_moved).emit(self._shift((p.x() - mv["x0"]) / max(sx, 1e-9)))
            return
        if self._end_at(p) is not None or self._tie_end_at(p) is not None:
            self.setCursor(QtCore.Qt.SizeHorCursor)
        elif self._bar_at(p) is not None or self._tie_at(p) is not None:
            self.setCursor(QtCore.Qt.SizeAllCursor)
        else:
            self.setCursor(QtCore.Qt.ArrowCursor)

    def mouseReleaseEvent(self, ev):
        self._drag = None
        self._move = None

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
        # (2026-12-15) the stirrups placed by hand: a line at each, in the beam; their run in a row under it
        for t in d.get("ties", ()):
            col = QtGui.QColor(HAND_COLOR)
            col.setAlpha(120 if t["own"] is not None else 50)
            p.setPen(_pen(col, 1.0))
            ya, yb = self.Y(t["y_hi"] + 0.01), self.Y(t["y_lo"] - 0.01)
            for st in t["stations"][:400]:
                x = self.X(st)
                p.drawLine(QtCore.QPointF(x, ya), QtCore.QPointF(x, yb))
            col.setAlpha(255 if t["own"] is not None else 90)
            strong = t["own"] is not None and t["own"] == self.selected_tie
            y = self.tie_y(t["row"])
            p.setPen(_pen(col, 3.0 if strong else 1.6))
            xa, xb = self.X(t["a"]), self.X(t["b"])
            p.drawLine(QtCore.QPointF(xa, y), QtCore.QPointF(xb, y))
            for x in (xa, xb):
                p.drawLine(QtCore.QPointF(x, y - 3), QtCore.QPointF(x, y + 3))
            if strong:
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
                   "Click: cut there · drag a bar or a stirrup run (under the beam): move it (Ctrl: a copy) · "
                   "drag its square ends: its length")


class BeamCanvas(BarCanvas):
    """(2026-12-15) The section of :class:`BeamBarEditor`: as a column's, and - Ctrl + drag on a
    selected bar: a copy of the bars selected there; Paste: the bars copied follow the cursor, a
    click puts them there (Esc / right click: none)."""

    copy_dragged = QtCore.Signal(float, float)  # (the copies' move from the bars selected, m)
    paste_at = QtCore.Signal(float, float)  # (where the first bar copied goes, m)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._copy_drag: Optional[dict] = None
        self.paste: Optional[list] = None  # [(dy2, dy3, db)] from the first bar copied
        self._ghost: list = []

    def tie_drawn(self, t: dict):
        """(2026-12-15) A stirrup placed by hand stays where it was drawn ("pts"); one being drawn
        follows its bars."""
        if "pts" in t:
            return t["pts"], t["closed"] and len(t["pts"]) >= 3, t["radii"]
        return super().tie_drawn(t)

    def start_paste(self, offsets: list):
        self.paste = list(offsets)
        self._ghost = []
        self.setCursor(QtCore.Qt.CrossCursor)
        self.setFocus()
        self.update()

    def stop_paste(self):
        self.paste, self._ghost = None, []
        self.setCursor(QtCore.Qt.ArrowCursor)
        self.update()

    def mousePressEvent(self, ev):
        p = ev.position()
        if self.paste is not None:
            if ev.button() == QtCore.Qt.LeftButton:
                y2, y3 = self.to_m(p)
                db0 = self.paste[0][2] if self.paste else 0.02
                y2, y3, _g = self.snap(y2, y3, db0)
                self.paste_at.emit(y2, y3)
            self.stop_paste()
            return
        if (ev.button() == QtCore.Qt.LeftButton and self.mode == "select"
                and ev.modifiers() & QtCore.Qt.ControlModifier):
            i = self.bar_at(p)
            if i is not None and i in self.sel:
                b = self.bars[i]
                self._copy_drag = {"i": i, "p0": p, "from": (b["y2"], b["y3"]), "moved": False, "d": (0.0, 0.0)}
                return
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        p = ev.position()
        if self.paste is not None:
            y2, y3 = self.to_m(p)
            db0 = self.paste[0][2] if self.paste else 0.02
            y2, y3, _g = self.snap(y2, y3, db0)
            self._ghost = [(y2 + a, y3 + b, d) for a, b, d in self.paste]
            self.update()
            return
        cd = self._copy_drag
        if cd is not None:
            if not cd["moved"] and abs(p.x() - cd["p0"].x()) + abs(p.y() - cd["p0"].y()) < 3:
                return
            cd["moved"] = True
            q2, q3 = self.to_m(p)
            o2, o3 = self.to_m(cd["p0"])
            g = self.bars[cd["i"]]
            y2, y3, _gd = self.snap(cd["from"][0] + q2 - o2, cd["from"][1] + q3 - o3, self.diam(g["size"]))
            cd["d"] = (y2 - cd["from"][0], y3 - cd["from"][1])
            self._ghost = [(self.bars[j]["y2"] + cd["d"][0], self.bars[j]["y3"] + cd["d"][1],
                            self.diam(self.bars[j]["size"])) for j in sorted(self.sel)]
            self.update()
            return
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        cd = self._copy_drag
        if cd is not None:
            self._copy_drag, self._ghost = None, []
            if cd["moved"]:
                self.copy_dragged.emit(*cd["d"])
            else:  # (Ctrl + click without a drag: out of the selection, as before)
                self.sel ^= {cd["i"]}
                self.selection_changed.emit()
            self.update()
            return
        super().mouseReleaseEvent(ev)

    def keyPressEvent(self, ev):
        if self.paste is not None and ev.key() == QtCore.Qt.Key_Escape:
            self.stop_paste()
            ev.accept()
            return
        super().keyPressEvent(ev)

    def paintEvent(self, ev):
        super().paintEvent(ev)
        if not self._ghost:
            return
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        s, _cx, _cy = self._frame()
        p.setPen(_pen(QtGui.QColor(HAND_COLOR), 1.4, QtCore.Qt.DashLine))
        for y2, y3, db in self._ghost:
            r = max(3.0, db / 2 * s)
            p.drawEllipse(self.to_px(y2, y3), r, r)
        p.end()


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
        self.ties: List[BeamTie] = copy.deepcopy(getattr(dialog, "hand_ties", {}).get(self.key, []))
        self._undo: list = []
        self.k, self.ulen = dialog.k / L, dialog.ulen  # (m -> shown in the section; its unit)
        self.kl, self.ul = dialog.du.factor(None, "length"), dialog.du.label(None, "length")  # (model -> shown)
        # (places in the section: to the millimetre whatever the unit - m 3, cm 1, mm 0)
        import math as _math
        self.places = max(dialog.du.decimals("section_dim"), int(round(_math.log10(max(1000.0 / self.k, 1.0)))))
        sizes = m.rebar_sizes
        self.diam = lambda sz: sizes[sz].diameter * L if sz in sizes else 0.0
        self.setWindowTitle(f"Manual Rebar - {dialog.span_name(span)}")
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
        self.tie_btn = QtWidgets.QToolButton()
        self.tie_btn.setText("Draw Stirrup")
        self.tie_btn.setToolTip("Click bars, then the first again (or Enter): a stirrup round them; drag bar to "
                                "bar: a cross tie.  Placed at a section: as far as its stirrups; anywhere: face "
                                "to face")
        modes = QtWidgets.QButtonGroup(self)
        for b in (self.sel_btn, self.add_btn, self.tie_btn):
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
        # (2026-12-15) copy / paste: a copy keeps its size, length and ends - placed by a click
        self.copy_bars_btn, self.paste_btn = QtWidgets.QToolButton(), QtWidgets.QToolButton()
        self.copy_bars_btn.setText("Copy")
        self.paste_btn.setText("Paste")
        self.copy_bars_btn.setToolTip("Copy the bars selected (Ctrl+C) - or Ctrl + drag them")
        self.paste_btn.setToolTip("Paste (Ctrl+V): click where the first bar copied goes")
        tools.addWidget(self.copy_bars_btn)
        tools.addWidget(self.paste_btn)
        tools.addSpacing(8)
        # (2026-12-15) the 4 corner bars of the sections: with them, or without (placed by hand)
        self.corners_box = QtWidgets.QCheckBox("Corner bars")
        self.corners_box.setToolTip("The 2 top and 2 bottom corner bars through the span, in the sections' 1st "
                                    "layers - off: none (place them by hand)")
        self.free_corners_btn = QtWidgets.QToolButton()
        self.free_corners_btn.setText("Make Corner Bars Free")
        self.free_corners_btn.setToolTip("The 4 corner bars as bars placed by hand (support to support), to move "
                                         "or change; the corner bars off")
        tools.addWidget(self.corners_box)
        tools.addWidget(self.free_corners_btn)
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
        # (2026-12-15) stirrups placed by hand: the size and spacing of new ones (selected: theirs)
        tools2 = QtWidgets.QHBoxLayout()
        tools2.addWidget(QtWidgets.QLabel("Stirrup"))
        self.tie_size = QtWidgets.QComboBox()
        for n in sizes_by_diameter(m):
            self.tie_size.addItem(n, n)
        first_t = next((t.size for t in self.ties if t.size), getattr(dialog, "_tie_default", "") or "")
        if self.tie_size.findData(first_t) >= 0:
            self.tie_size.setCurrentIndex(self.tie_size.findData(first_t))
        self.tie_size.setToolTip("Size of new stirrups; with stirrups selected, changes theirs")
        tools2.addWidget(self.tie_size)
        tools2.addWidget(QtWidgets.QLabel("@"))
        self.tie_sp = QtWidgets.QDoubleSpinBox()
        self.tie_sp.setDecimals(max(0, self.places))
        self.tie_sp.setRange(0.025 * self.k, 1.0 * self.k)
        self.tie_sp.setSingleStep(0.025 * self.k)
        self.tie_sp.setValue(next((t.spacing * L for t in self.ties), 0.15) * self.k)
        self.tie_sp.setSuffix(f" {self.ulen}")
        self.tie_sp.setKeyboardTracking(False)
        self.tie_sp.setToolTip("Spacing of new stirrups; with stirrups selected, changes theirs")
        tools2.addWidget(self.tie_sp)
        tools2.addStretch(1)
        lay.addLayout(tools2)
        # section | table
        body = QtWidgets.QHBoxLayout()
        self.canvas = BeamCanvas()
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
        self.tie_table = QtWidgets.QTableWidget(0, 6)
        self.tie_table.setHorizontalHeaderLabels(["Shape", "Size", f"@ [{self.ulen}]", "Length", f"Start [{self.ul}]",
                                                  f"End [{self.ul}]"])
        self.tie_table.verticalHeader().setDefaultSectionSize(26)
        self.tie_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.tie_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.tie_table.setToolTip("The stirrups placed by hand in this span (drawn in the section); start and end "
                                  "from the centre of the span's start support")
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self.table, "Bars")
        self.tabs.addTab(self.tie_table, "Stirrups")
        body.addWidget(self.tabs, 3)
        lay.addLayout(body, 1)
        self.strip = HandStrip()
        self.strip.grid = 0.05 / L
        lay.addWidget(self.strip)
        # (the lines under it keep their height: the section does not jump as they change)
        self.status = QtWidgets.QLabel("")
        self.status.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        lay.addWidget(self.status)
        self.problems = QtWidgets.QLabel("")
        self.problems.setStyleSheet("color: #c0392b;")
        self.problems.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        self.problems.setFixedHeight(3 * self.problems.fontMetrics().height() + 4)
        self.problems.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)
        lay.addWidget(self.problems)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        # signals
        self.sel_btn.toggled.connect(lambda on: on and self.canvas.set_mode("select"))
        self.add_btn.toggled.connect(lambda on: on and self.canvas.set_mode("add"))
        self.tie_btn.toggled.connect(lambda on: on and self.canvas.set_mode("tie"))
        self.tie_size.activated.connect(self._tie_size_chosen)
        self.tie_sp.valueChanged.connect(self._tie_sp_typed)
        self.tie_table.itemSelectionChanged.connect(self._tie_rows_selected)
        self.strip.tie_picked.connect(self._pick_tie)
        self.strip.tie_end_dragged.connect(self._tie_end_dragged)
        self.strip.tie_drag_started.connect(self._tie_drag_started)
        self.strip.tie_moved.connect(self._tie_moved)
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
        self.copy_bars_btn.clicked.connect(self.copy_selected)
        self.paste_btn.clicked.connect(self.paste)
        QtGui.QShortcut(QtGui.QKeySequence.Copy, self, activated=self.copy_selected)
        QtGui.QShortcut(QtGui.QKeySequence.Paste, self, activated=self.paste)
        self.canvas.copy_dragged.connect(self._copy_dragged)
        self.canvas.paste_at.connect(self._paste_at)
        self.strip.drag_started.connect(self._drag_started)
        self.strip.bar_moved.connect(self._bar_moved)
        self._clip: List[BeamBar] = []
        self._drag_i: Optional[int] = None
        r0 = dialog.span_value(span)
        self.corners_on = bool(getattr(r0, "corners", True))
        self._corner_sizes = (r0.corner_top or dialog._long_default, r0.corner_bottom or dialog._long_default)
        self._corners_were = self.corners_on
        self.corners_box.setChecked(self.corners_on)
        self.corners_box.toggled.connect(self._corners_toggled)
        # (2026-12-15) a Section Designer section: bars and stirrups placed by hand only
        from ..model.reinforcement import hand_only_section
        self.hand_only = any(hand_only_section(m, dialog._section_of(f)) for f in span.frames)
        if self.hand_only:
            self.corners_on = False
            self.corners_box.setChecked(False)
            for w in (self.corners_box, self.free_corners_btn):
                w.setEnabled(False)
                w.setToolTip("Section Designer section: bars placed by hand only")
        self.free_corners_btn.clicked.connect(self.make_corner_bars_free)
        self._grid_changed()
        self._selected: set = set()
        self._tie_selected: set = set()
        self._shown: List[int] = []
        self._shown_ties: List[int] = []
        self._tie_drag: Optional[dict] = None
        if zone:
            self._zone, self._cut = zone, self._section_station(zone)
        else:
            self._zone, self._cut = "", (span.segment.start + span.segment.end) / 2
        self.cut_box.blockSignals(True)
        self.cut_box.setCurrentIndex(self.cut_box.findData(self._zone))
        self.cut_box.blockSignals(False)
        self._fill_table()
        self._fill_tie_table()
        self._refresh()
        self.resize(1100, 800)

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
        r.hand_ties = copy.deepcopy(getattr(self, "ties", []))
        # (the corner bars as chosen here)
        on = getattr(self, "corners_on", True)
        if getattr(r, "corners", True) and not on:
            drop_corners(r)
        elif not getattr(r, "corners", True) and on:
            add_corners(r, *self._corner_sizes)
        vals[self.key] = r
        return vals

    def result_corners(self) -> bool:
        return bool(self.corners_on)

    # ------------------------------------------------------------------ the corner bars
    def _corners_toggled(self, on: bool):
        self._push_undo()
        self.corners_on = bool(on)
        self._refresh()

    def make_corner_bars_free(self):
        """The 4 corner bars made bars placed by hand: at the corners of the stirrup at
        midspan, from support to support (into the support's far face at the end of the line,
        hooked down / up into it; a cantilever's tip: the cover off, the top bars hooked down);
        the corner bars off."""
        m, L, sp = self.model, self.L, self.span
        r = self.dialog.span_value(sp)
        if not getattr(r, "corners", True) or not self.corners_on:
            QtWidgets.QMessageBox.information(self, self.windowTitle(), "The corner bars are off already")
            return
        top, bottom = self._corner_sizes
        g = sp.segment
        z = r.zones.get("mid") or next(iter(r.zones.values()), None)
        sec = m.frames[sp.frames[0]].section
        if z is None:
            return
        ends = end_info(m, sp, r)
        new = []
        for size, is_top in ((top, True), (bottom, False)):
            db = self.diam(size)
            spots = corner_spots(m, r, z, sec, db)
            if not spots:
                QtWidgets.QMessageBox.information(self, self.windowTitle(), "No rectangular or T section here")
                return
            for y2, y3, _n in (spots[:2] if is_top else spots[2:]):
                a, b = -g.length / 2, g.length / 2
                hooks = ["", ""]
                for side, e in enumerate(ends):
                    if e["kind"] == "free":  # (a cantilever's tip: the cover off; top bars hooked down)
                        d = -(r.cover) if side == 1 else r.cover
                        if side == 0:
                            a += d
                        else:
                            b += d
                        hooks[side] = "90" if is_top else ""
                    elif e["next"] is None:  # (the end of the line: into the far face, hooked)
                        w = self.dialog.supports.get(round(g.start if side == 0 else g.end, 9), ("", 0.0, 0.0))
                        reach = max(w[1] / 2 / L - r.cover, 0.0) if w[0] != "restraint" else 0.0
                        if side == 0:
                            a -= reach
                        else:
                            b += reach
                        hooks[side] = "90"
                new.append(BeamBar(y2 / L, y3 / L, size, "", a, b, hooks[0], hooks[1],
                                   "down" if (is_top and hooks[0]) else ("up" if hooks[0] else ""),
                                   "down" if (is_top and hooks[1]) else ("up" if hooks[1] else "")))
        self._push_undo()
        self.bars += new
        self.corners_on = False
        self.corners_box.blockSignals(True)
        self.corners_box.setChecked(False)
        self.corners_box.blockSignals(False)
        self._selected = set(range(len(self.bars) - len(new), len(self.bars)))
        self._fill_table()
        self._refresh()

    # ------------------------------------------------------------------ move / copy
    def _drag_started(self, i: int, copy_: bool):
        """A whole bar dragged along the beam (a copy of it, with Ctrl)."""
        if not (0 <= i < len(self.bars)):
            return
        self._push_undo()
        bar = self.bars[i]
        a, b = self.extent(bar)
        if copy_:
            self.bars.append(copy.deepcopy(bar))
            i = len(self.bars) - 1
        self._drag_i, self._drag_base = i, (a, b)
        self._selected = {i}
        if copy_:
            self._fill_table()

    def _bar_moved(self, d: float):
        i = self._drag_i
        if i is None or not (0 <= i < len(self.bars)):
            return
        a, b = self._drag_base
        mid = (self.span.segment.start + self.span.segment.end) / 2
        bar = self.bars[i]
        bar.zone, bar.start, bar.end = "", a + d - mid, b + d - mid
        self._fill_table()
        self._refresh()

    def copy_selected(self):
        sel = sorted(getattr(self, "_selected", set()))
        self._clip = [copy.deepcopy(self.bars[i]) for i in sel if 0 <= i < len(self.bars)]
        self.status.setText(f"{len(self._clip)} bar{'s' if len(self._clip) != 1 else ''} copied - Paste, then click "
                            f"where the first goes" if self._clip else "Select bars to copy")

    def paste(self):
        if not self._clip:
            self.status.setText("Copy bars first (select them, Copy)")
            return
        L = self.L
        c0 = self._clip[0]
        self.canvas.start_paste([((b.y2 - c0.y2) * L, (b.y3 - c0.y3) * L, self.diam(b.size)) for b in self._clip])

    def _paste_at(self, y2: float, y3: float):
        """The bars copied put with the first at (y2, y3) m - each with its size, length and ends."""
        L = self.L
        c0 = self._clip[0]
        self._push_undo()
        n0 = len(self.bars)
        for b in self._clip:
            c = copy.deepcopy(b)
            c.y2, c.y3 = y2 / L + (b.y2 - c0.y2), y3 / L + (b.y3 - c0.y3)
            self.bars.append(c)
        self._selected = set(range(n0, len(self.bars)))
        self._fill_table()
        self._refresh()

    def _copy_dragged(self, d2: float, d3: float):
        """Ctrl + drag in the section: copies of the bars selected there, moved by (d2, d3) m."""
        sel = sorted(getattr(self, "_selected", set()))
        if not sel:
            return
        self._push_undo()
        n0 = len(self.bars)
        for i in sel:
            c = copy.deepcopy(self.bars[i])
            c.y2 += d2 / self.L
            c.y3 += d3 / self.L
            self.bars.append(c)
        self._selected = set(range(n0, len(self.bars)))
        self._fill_table()
        self._refresh()

    def _r(self):
        return self._values()[self.key]

    def extent(self, bar: BeamBar, r=None):
        r = r or self._r()
        return hand_extent(self.model, self.span, r, bar)

    def _section_station(self, zk: str) -> float:
        return cut_station(self.model, self.span, self._r(), zk, self.dialog.supports)

    def _push_undo(self):
        self._undo.append((copy.deepcopy(self.bars), getattr(self, "corners_on", True), copy.deepcopy(self.ties)))
        del self._undo[:-50]

    def undo(self):
        if self._undo:
            self.bars, on, self.ties = self._undo.pop()
            self._tie_selected = {j for j in self._tie_selected if j < len(self.ties)}
            self._fill_tie_table()
            if on != self.corners_on:
                self.corners_on = on
                self.corners_box.blockSignals(True)
                self.corners_box.setChecked(on)
                self.corners_box.blockSignals(False)
            self._fill_table()
            self._refresh()

    def result_bars(self) -> List[BeamBar]:
        return copy.deepcopy(self.bars)

    def result_ties(self) -> List[BeamTie]:
        return copy.deepcopy(self.ties)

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
        self._ties_from_canvas()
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
                if abs(b.y2 - cb["y2"] / L) > 1e-12 or abs(b.y3 - cb["y3"] / L) > 1e-12:
                    self._ties_follow((b.y2 * L, b.y3 * L), (cb["y2"], cb["y3"]))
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
        self._fill_tie_table()
        self._refresh()

    def _ties_from_canvas(self):
        """(2026-12-15) The canvas's stirrups back into the span's: one drawn (round bars there) -
        a new stirrup of the size and spacing chosen, placed at the section (or anywhere: face to
        face of the span); one deleted - gone."""
        cv, L = self.canvas, self.L
        shown = {t.get("key") for t in cv.ties if t.get("key") is not None}
        gone = set(self._shown_ties) - shown
        g = self.span.segment
        for t in cv.ties:
            if "pts" in t or t.get("key") is not None:
                continue
            got = [cv.point_of(ref) for ref in t["refs"]]
            if any(q is None for q in got) or len(got) < 2:
                continue
            if self._zone:
                a = b = 0.0
            else:
                fa, fb = self._face(g.start), self._face(g.end)
                a = -g.length / 2 + fa + 0.05 / L
                b = g.length / 2 - fb - 0.05 / L
            self.ties.append(BeamTie([q[0] / L for q in got], [q[1] / L for q in got], bool(t["closed"]),
                                     self.tie_size.currentData() or "", self.tie_sp.value() / self.k / L,
                                     self._zone, a, b))
            self._tie_selected = {len(self.ties) - 1}
            self.tabs.setCurrentWidget(self.tie_table)
        if gone:
            self.ties = [t for j, t in enumerate(self.ties) if j not in gone]
            self._tie_selected = set()

    def _face(self, st: float) -> float:
        """Half the width of the support at station ``st`` (model units; 0 none / a restraint)."""
        kind, w, _gd = self.dialog.supports.get(round(st, 9), ("", 0.0, 0.0))
        return (w / 2 / self.L) if kind and kind != "restraint" else 0.0

    def _ties_follow(self, old, new):
        """A bar of this span moved in the section: the corners of the stirrups at the cut on it
        (within 3 mm) go with it."""
        L = self.L
        for j in self._shown_ties:
            t = self.ties[j]
            for k in range(len(t.y2)):
                if abs(t.y2[k] * L - old[0]) <= 0.003 and abs(t.y3[k] * L - old[1]) <= 0.003:
                    t.y2[k], t.y3[k] = new[0] / L, new[1] / L

    def _canvas_selected(self):
        cv = self.canvas
        self._tie_selected = {cv.ties[j]["key"] for j in cv.tie_sel
                              if j < len(cv.ties) and cv.ties[j].get("key") is not None}
        self._select_tie_rows()
        if self._tie_selected:
            self.tabs.setCurrentWidget(self.tie_table)
        self.strip.selected_tie = next(iter(self._tie_selected)) if len(self._tie_selected) == 1 else None
        self.strip.update()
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

    # ------------------------------------------------------------------ the stirrups placed by hand
    def tie_span(self, t: BeamTie, r=None):
        return tie_extent(self.model, self.span, r or self._r(), t)

    def _fill_tie_table(self):
        t = self.tie_table
        t.blockSignals(True)
        t.setRowCount(len(self.ties))
        r = self._r()
        g = self.span.segment
        for j, tie in enumerate(self.ties):
            n = len(tie.y2)
            item = QtWidgets.QTableWidgetItem(f"Stirrup round {n}" if tie.closed and n >= 3 else "Cross tie")
            item.setFlags(item.flags() & ~QtCore.Qt.ItemIsEditable)
            t.setItem(j, 0, item)
            size = QtWidgets.QComboBox()
            for nm in sizes_by_diameter(self.model):
                size.addItem(nm, nm)
            if size.findData(tie.size) < 0:
                size.addItem(tie.size or "-", tie.size)
            size.setCurrentIndex(size.findData(tie.size))
            size.activated.connect(lambda _x, j=j, w=size: self._tie_set(j, "size", w.currentData()))
            t.setCellWidget(j, 1, size)
            sp = QtWidgets.QDoubleSpinBox()
            sp.setDecimals(max(0, self.places))
            sp.setRange(0.0, 2.0 * self.k)
            sp.setSingleStep(0.025 * self.k)
            sp.setKeyboardTracking(False)
            sp.setValue(tie.spacing * self.L * self.k)
            sp.valueChanged.connect(lambda v, j=j: self._tie_set(j, "spacing", v / self.k / self.L))
            t.setCellWidget(j, 2, sp)
            length = QtWidgets.QComboBox()
            for zk in zone_keys(self.span):
                nn = self.dialog.numbers.get((self.key, zk), 0)
                length.addItem(f"Section {nn}", zk)
            length.addItem("Own", "")
            length.setCurrentIndex(max(length.findData(tie.zone), 0))
            length.setToolTip("Section N: as far as that section's stirrups; Own: its own start and end")
            length.activated.connect(lambda _x, j=j, w=length: self._tie_set_zone(j, w.currentData()))
            t.setCellWidget(j, 3, length)
            a, b = tie_extent(self.model, self.span, r, tie)
            for col, st, side in ((4, a, 0), (5, b, 1)):
                box = QtWidgets.QDoubleSpinBox()
                box.setDecimals(3)
                box.setRange(-100.0 * self.kl, 1000.0 * self.kl)
                box.setSingleStep(0.05 * self.kl / self.L)
                box.setKeyboardTracking(False)
                box.setValue((st - g.start) * self.kl)
                box.setEnabled(not tie.zone)
                box.setToolTip("" if not tie.zone else "As the section's stirrups - choose Own to set it")
                box.valueChanged.connect(lambda v, j=j, side=side: self._tie_set_end(j, side, g.start + v / self.kl))
                t.setCellWidget(j, col, box)
            t.setVerticalHeaderItem(j, QtWidgets.QTableWidgetItem(str(j + 1)))
        t.blockSignals(False)
        self._select_tie_rows()

    def _select_tie_rows(self):
        t = self.tie_table
        t.blockSignals(True)
        t.clearSelection()
        mode = t.selectionMode()
        t.setSelectionMode(QtWidgets.QAbstractItemView.MultiSelection)
        for j in sorted(getattr(self, "_tie_selected", set())):
            if j < t.rowCount():
                t.selectRow(j)
        t.setSelectionMode(mode)
        t.blockSignals(False)

    def _tie_rows_selected(self):
        self._tie_selected = {ix.row() for ix in self.tie_table.selectionModel().selectedRows()}
        if len(self._tie_selected) == 1:
            self._pick_tie(next(iter(self._tie_selected)))
            return
        self._refresh()

    def _pick_tie(self, j):
        """A stirrup picked (table / strip): the cut moved onto it when it is not there."""
        self._tie_selected = {j} if j is not None else set()
        self.tabs.setCurrentWidget(self.tie_table)
        if j is not None and 0 <= j < len(self.ties):
            a, b = self.tie_span(self.ties[j])
            if not (a - 1e-9 <= self._cut <= b + 1e-9):
                self._cut_at((a + b) / 2)
                self._select_tie_rows()
                return
        self._refresh()
        self._select_tie_rows()

    def _tie_own(self, t: BeamTie):
        """The stirrup given a run of its own (where it ran)."""
        if t.zone:
            a, b = self.tie_span(t)
            mid = (self.span.segment.start + self.span.segment.end) / 2
            t.zone, t.start, t.end = "", a - mid, b - mid

    def _tie_end_dragged(self, j: int, side: int, st: float):
        if not (0 <= j < len(self.ties)):
            return
        t = self.ties[j]
        self._tie_own(t)
        mid = (self.span.segment.start + self.span.segment.end) / 2
        if side == 0:
            t.start = min(st - mid, t.end - 0.05 / self.L)
        else:
            t.end = max(st - mid, t.start + 0.05 / self.L)
        self._fill_tie_table()
        self._refresh()

    def _tie_drag_started(self, j: int, copy_: bool):
        if not (0 <= j < len(self.ties)):
            return
        self._push_undo()
        if copy_:
            self.ties.append(copy.deepcopy(self.ties[j]))
            j = len(self.ties) - 1
        t = self.ties[j]
        self._tie_own(t)
        self._tie_drag = {"j": j, "start": t.start, "end": t.end}
        self._tie_selected = {j}

    def _tie_moved(self, d: float):
        td = self._tie_drag
        if td is None:
            return
        t = self.ties[td["j"]]
        t.start, t.end = td["start"] + d, td["end"] + d
        self._fill_tie_table()
        self._refresh()

    def _tie_size_chosen(self, *_):
        sz = self.tie_size.currentData()
        if self._tie_selected and sz:
            self._push_undo()
            for j in self._tie_selected:
                self.ties[j].size = sz
            self._fill_tie_table()
            self._refresh()

    def _tie_sp_typed(self, v: float):
        if self._tie_selected and v > 0:
            self._push_undo()
            for j in self._tie_selected:
                self.ties[j].spacing = v / self.k / self.L
            self._fill_tie_table()
            self._refresh()

    def _tie_set(self, j: int, attr: str, v):
        if 0 <= j < len(self.ties) and getattr(self.ties[j], attr) != v:
            self._push_undo()
            setattr(self.ties[j], attr, v)
            self._refresh()

    def _tie_set_zone(self, j: int, zk: str):
        t = self.ties[j]
        if t.zone == zk:
            return
        self._push_undo()
        if not zk:
            self._tie_own(t)
        t.zone = zk
        self._fill_tie_table()
        self._refresh()

    def _tie_set_end(self, j: int, side: int, st: float):
        t = self.ties[j]
        if t.zone:
            return
        mid = (self.span.segment.start + self.span.segment.end) / 2
        self._push_undo()
        if side == 0:
            t.start = st - mid
        else:
            t.end = st - mid
        self._refresh()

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
            srct = self.ties if spk == self.key else getattr(d, "hand_ties", {}).get(spk, [])
            have = [b for b in src if b.zone == zk] + [t for t in srct if t.zone == zk]
            act = menu.addAction(f"Section {n}" + ("" if have else " · none by hand"))
            act.setEnabled(bool(have))
            act.triggered.connect(lambda _=False, spk=spk, zk=zk: self.copy_from(spk, zk))

    def copy_from(self, spk, zk: str):
        """The bars placed by hand at section ``zk`` of span ``spk`` put at this section (those
        placed here before replaced)."""
        src = self.bars if spk == self.key else self.dialog.hand_of(spk)
        srct = self.ties if spk == self.key else getattr(self.dialog, "hand_ties", {}).get(spk, [])
        new = [copy.deepcopy(b) for b in src if b.zone == zk]
        new_t = [copy.deepcopy(t) for t in srct if t.zone == zk]
        if not (new or new_t) or not self._zone:
            return
        self._push_undo()
        for b in new + new_t:
            b.zone = self._zone
        self.bars = [b for b in self.bars if b.zone != self._zone] + new
        self.ties = [t for t in self.ties if t.zone != self._zone] + new_t
        self._tie_selected = set()
        self._fill_table()
        self._fill_tie_table()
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
            cv.shape = {k_: v for k_, v in shape.items() if k_ in ("b", "h", "outline", "holes")}
        else:
            cv.shape = None
        rr = cut["r"] or r
        cv.cover = rr.cover * L
        cv.tie_d = self.diam(cut["tie"]) or (self.diam(self.tie_size.currentData()) if self.hand_only else 0.0)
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
        # (2026-12-15) the stirrups placed by hand at the cut (those of the next spans: faint, fixed)
        all_ties = line_hand_ties(m, self.line, vals)
        here = ties_at(m, self.line, self._cut, vals, hands, all_ties)
        cv.ties = [{"refs": [], "pts": e["pts"], "radii": e["radii"], "closed": e["tie"].closed,
                    "key": e["i"] if e["span"].key() == self.key else None} for e in here]
        self._shown_ties = [e["i"] for e in here if e["span"].key() == self.key]
        tsel = getattr(self, "_tie_selected", set())
        cv.tie_sel = {j for j, t in enumerate(cv.ties) if t.get("key") is not None and t["key"] in tsel}
        # the problems of this span's bars: listed, and ringed in the section
        probs = [msg for k, _fr, msg in hand_bar_problems(m, self.line, vals) if k == self.key]
        probs += [msg for k, _fr, msg in hand_tie_problems(m, self.line, vals) if k == self.key]
        probs += [f"{self.dialog.span_name(self.span)}: {p}" for p in corner_hold_problems(m, self.span, r, vals)]
        bad = set()
        for msg in probs:
            hit = re.search(r"bar by hand (\d+) - ", msg)
            if hit:
                bad.add(int(hit.group(1)) - 1)
        cv.bad = {j for j, cb in enumerate(cv.bars) if cb["key"] in bad}
        cv.update()
        short = [msg.split(": ", 1)[-1] for msg in probs]
        self.problems.setText("\n".join(short[:2] if len(short) > 3 else short) +
                              (f"\n... {len(short) - 2} more (point here)" if len(short) > 3 else ""))
        self.problems.setToolTip("\n".join(short))
        g = self.span.segment
        self._setting_cut = True
        self.cut_x.setValue((self._cut - g.start) * self.kl)
        self._setting_cut = False
        n_here = len(mine)
        nt = len(self.ties)
        self.status.setText(f"{len(self.bars)} bar{'s' if len(self.bars) != 1 else ''} by hand in this span · "
                            f"{n_here} at this cut" + (f" · {len(others)} of the next spans" if others else "") +
                            (f" · {nt} stirrup{'s' if nt != 1 else ''} by hand ({len(self._shown_ties)} here)"
                             if nt else ""))
        self.copy_btn.setEnabled(bool(self._zone))
        self._strip_data(vals, hands, r, all_ties)

    def _strip_data(self, vals, hands, r, all_ties=()):
        m, L, line, sp = self.model, self.L, self.line, self.span
        g = sp.segment
        segs = line.segments
        ctx = 1.5 / L
        lo = g.start - (min(ctx, segs[sp.index - 1].length * 0.4) if sp.index > 0 else 0.4 / L)
        hi = g.end + (min(ctx, segs[sp.index + 1].length * 0.4) if sp.index < len(segs) - 1 else 0.4 / L)
        for e in list(hands) + list(all_ties):
            if e["span"].key() == self.key:
                lo, hi = min(lo, e["a"] - 0.2 / L), max(hi, e["b"] + 0.2 / L)
        shape = section_shape(m, m.frames[sp.frames[0]].section) or {"h": 0.5}
        h = shape.get("h") or 0.5
        ends = end_info(m, sp, r)
        tops = zone_layout(m, sp, r, ends)
        bots = bottom_layout(m, sp, r, ends)
        inner = r.cover * L + 0.012
        off = mid_depth_offset(m, sp)  # (a Section Designer section: bars from its centroid)
        d = {"range": (lo, hi), "h": h, "cut": self._cut,
             "spans": [(s.start, s.end, k == sp.index) for k, s in enumerate(segs) if s.end > lo and s.start < hi],
             "supports": [(st, (w / 2 / L) if kind != "restraint" else 0.0)
                          for st, (kind, w, _gd) in self.dialog.supports.items()],
             "ticks_top": sorted({round(x, 9) for _k, a, b in tops for x in (a, b)}),
             "ticks_bottom": sorted({round(x, 9) for _k, a, b in bots for x in (a, b)}),
             "pattern": [] if self.hand_only else [(g.start, g.end, h / 2 - inner), (g.start, g.end, -h / 2 + inner)],
             "bars": [], "snaps": []}
        for e in hands:
            if e["b"] < lo or e["a"] > hi:
                continue
            b = e["bar"]
            d["bars"].append({"a": e["a"], "b": e["b"], "y2": b.y2 * L - mid_depth_offset(m, e["span"]),
                              "own": e["i"] if e["span"].key() == self.key else None,
                              "hooks": [(b.start_hook, b.hook_dir(0)), (b.end_hook, b.hook_dir(1))]})
        d["ties"] = []
        for k, e in enumerate(e_ for e_ in all_ties if not (e_["b"] < lo or e_["a"] > hi)):
            t = e["tie"]
            if len(t.y2) < 2:
                continue
            d["ties"].append({"a": e["a"], "b": e["b"], "row": k, "stations": tie_stations(e["a"], e["b"], t.spacing),
                              "y_hi": max(t.y2) * L - off, "y_lo": min(t.y2) * L - off,
                              "own": e["i"] if e["span"].key() == self.key else None})
        snaps = {g.start, g.end, (g.start + g.end) / 2}
        for st, w in d["supports"]:
            snaps |= {st, st - w, st + w}
        snaps |= set(d["ticks_top"]) | set(d["ticks_bottom"])
        snaps |= {x for e in hands for x in (e["a"], e["b"])}
        snaps |= {x for e in all_ties for x in (e["a"], e["b"])}
        d["snaps"] = sorted(snaps)
        zk = self._zone
        d["cut_text"] = (self.cut_box.currentText().split(" · ")[0] if zk else "cut")
        self.strip.selected = next(iter(self._selected)) if len(getattr(self, "_selected", set())) == 1 else None
        ts = getattr(self, "_tie_selected", set())
        self.strip.selected_tie = next(iter(ts)) if len(ts) == 1 else None
        self.strip.set_data(d)
