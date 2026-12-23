"""Column Rebar > Edit Bars... (2026-12-13): the longitudinal bars of a column placed by hand.

The pattern (bars on the faces / around, set in the Column Rebar window) is drawn and can be
kept, turned off, or made into bars placed by hand ("Make Face Bars Free").  Bars placed by hand
are added by a click on the section or by their coordinates, moved by dragging, by the arrow
keys or in the table, lined up and spaced evenly, mirrored about the axes as they are added.

Ties can be drawn by hand too ("Draw Tie"): drag from one bar to another for a cross tie, or
click bar after bar and the first again for a tie round them (right click / Enter ends a tie of
two bars as a cross tie, of three or more as a closed tie; Esc drops it).

Coordinates: from the centre of the section, local 3 across (to the right) and local 2 up - as
the section is drawn in the Column Rebar window.  The grid, the snaps (grid, in line with the
other bars, the axes and the farthest a bar can go inside the ties) and the guide lines make the
places exact; what does not fit (beyond the ties, closer than the least clear gap of ACI 318-19
25.2.3, fewer than 4 bars) is ringed in red and listed below.
"""
from __future__ import annotations

import copy
import math
from typing import Callable, List, Optional, Sequence, Tuple

from PySide6 import QtCore, QtGui, QtWidgets

from ..model.column_rebar import ColumnRebar, FreeBar, FreeTie
from ..model.reinforcement import (TIE_ON_BAR, clear_need, column_layout_problems, column_steel_area,
                                   column_unheld_bars, outline_clearance, section_shape, steel_clearance)
from .numbers import parse_number
from .reinforcement_dialogs import sizes_by_diameter
from .reinforcement_views import draw_hand_ties

SNAP_PX = 8.0  # how near (px) the cursor must come to a line to be put on it
PICK_PX = 7.0  # how near (px) a click picks a bar (or its circle, if larger)


def _fmt(v: float, places: int) -> str:
    t = f"{v:.{places}f}"
    return "0" if t.strip("-0.") == "" else t


class BarCanvas(QtWidgets.QWidget):
    """The section with its bars: click to add (Add mode), click / drag / box to select and move
    (Select mode).  All places in metres from the centre: (y2 up, y3 across)."""

    changed = QtCore.Signal()  # the bars placed by hand changed (an undo step was taken first)
    selection_changed = QtCore.Signal()
    cursor_text = QtCore.Signal(str)
    about_to_change = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(360, 360)
        self.setMouseTracking(True)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.shape: Optional[dict] = None  # {"b", "h"} (local 3, local 2) or {"d"} in m
        self.cover = 0.04
        self.tie_d = 0.009
        self.aggregate = 0.0
        self.pattern_bars: List[Tuple[float, float, float]] = []  # (y2, y3, db) - the pattern's
        self.pattern_on = True
        self.bars: List[dict] = []  # {"y2", "y3", "size"} - placed by hand
        self.diam: Callable[[str], float] = lambda s: 0.02
        self.sel: set = set()
        self.mode = "select"
        self.new_size = ""
        self.grid_on, self.grid_step = True, 0.025
        self.snap_grid, self.snap_align, self.snap_edges = True, True, True
        self.mirror_2 = self.mirror_3 = False  # (as added: mirrored about the local-2 / local-3 axis)
        self.k, self.unit, self.places = 1000.0, "mm", 0
        self.bad: set = set()  # bars placed by hand that do not fit (ringed red)
        self._hover: Optional[tuple] = None  # (y2, y3, guides) snapped, in Add mode
        self._press: Optional[QtCore.QPointF] = None
        self._drag: Optional[dict] = None
        self._band: Optional[QtCore.QRectF] = None
        # ties drawn by hand: {"refs": [("p", i) pattern bar | ("f", i) bar by hand], "closed"}
        self.ties: List[dict] = []
        self.tie_sel: set = set()
        self.drawing: Optional[list] = None  # the tie being drawn: its bars so far
        self._tie_press: Optional[QtCore.QPointF] = None
        self._mouse: Optional[QtCore.QPointF] = None

    # ------------------------------------------------------------------ ties
    def point_of(self, ref) -> Optional[Tuple[float, float, float]]:
        """(y2, y3, db) of the bar a tie holds; None when it is not there (the pattern off)."""
        kind, i = ref
        if kind == "p":
            return self.pattern_bars[i] if self.pattern_on and i < len(self.pattern_bars) else None
        if i < len(self.bars):
            b = self.bars[i]
            return b["y2"], b["y3"], self.diam(b["size"])
        return None

    def bar_ref_at(self, p: QtCore.QPointF):
        s, _cx, _cy = self._frame()
        best, bd = None, None
        cands = [(("p", i), b) for i, b in enumerate(self.pattern_bars)] if self.pattern_on else []
        cands += [(("f", i), (b["y2"], b["y3"], self.diam(b["size"]))) for i, b in enumerate(self.bars)]
        for ref, (y2, y3, db) in cands:
            q = self.to_px(y2, y3)
            d = math.hypot(q.x() - p.x(), q.y() - p.y())
            if d <= max(PICK_PX, db / 2 * s) and (bd is None or d < bd):
                best, bd = ref, d
        return best

    def tie_drawn(self, t: dict):
        """(pts, closed, radii) of a tie for drawing - None if a bar it holds is not there."""
        got = [self.point_of(ref) for ref in t["refs"]]
        if any(g is None for g in got) or len(got) < 2:
            return None
        return [(g[0], g[1]) for g in got], t["closed"] and len(got) >= 3, [g[2] / 2 for g in got]

    def finish_tie(self, closed: Optional[bool] = None):
        refs = self.drawing or []
        self.drawing = None
        if closed is None:
            closed = len(refs) >= 3
        if len(refs) < 2 or (not closed and len(refs) != 2):
            self.update()
            return
        self.about_to_change.emit()
        self.ties.append({"refs": list(refs), "closed": bool(closed)})
        self.tie_sel = {len(self.ties) - 1}
        self.changed.emit()
        self.update()

    def tie_at(self, p: QtCore.QPointF) -> Optional[int]:
        best, bd = None, None
        for j, t in enumerate(self.ties):
            got = self.tie_drawn(t)
            if got is None:
                continue
            pts = [self.to_px(a, b) for a, b in got[0]]
            segs = list(zip(pts, pts[1:])) + ([(pts[-1], pts[0])] if got[1] else [])
            s, _cx, _cy = self._frame()
            tol = PICK_PX + (max(got[2]) + self.tie_d) * s  # (the tie runs beside the bars' centre line)
            for a, b in segs:
                d = _seg_dist(p, a, b)
                if d <= tol and (bd is None or d < bd):
                    best, bd = j, d
        return best

    # ------------------------------------------------------------------ geometry
    def _frame(self):
        r = self.rect().adjusted(30, 24, -30, -30)
        if not self.shape:
            return 1.0, r.center().x(), r.center().y()
        w = self.shape.get("d") or self.shape["b"] + 2 * abs(self.shape.get("c3", 0.0))
        h = self.shape.get("d") or self.shape["h"] + 2 * abs(self.shape.get("c2", 0.0))
        s = min(r.width() / w, r.height() / h)
        return s, r.center().x(), r.center().y()

    def to_px(self, y2: float, y3: float) -> QtCore.QPointF:
        s, cx, cy = self._frame()
        return QtCore.QPointF(cx + y3 * s, cy - y2 * s)

    def to_m(self, p: QtCore.QPointF) -> Tuple[float, float]:
        s, cx, cy = self._frame()
        return (cy - p.y()) / s, (p.x() - cx) / s

    def reach(self, db: float) -> Tuple[float, float]:
        """The farthest a bar of diameter ``db`` can be from the centre and stay inside the ties,
        (along local 2, along local 3); a circle: its radius twice."""
        if not self.shape:
            return 0.0, 0.0
        inner = self.cover + self.tie_d + db / 2
        if "d" in self.shape:
            rr = self.shape["d"] / 2 - inner
            return rr, rr
        return self.shape["h"] / 2 - inner, self.shape["b"] / 2 - inner

    def all_bars(self, skip=()) -> List[Tuple[float, float, float]]:
        out = list(self.pattern_bars) if self.pattern_on else []
        out += [(b["y2"], b["y3"], self.diam(b["size"])) for i, b in enumerate(self.bars) if i not in skip]
        return out

    # ------------------------------------------------------------------ snapping
    def snap(self, y2: float, y3: float, db: float, skip=()) -> Tuple[float, float, list]:
        """The point put on the grid, in line with another bar, on an axis or at the farthest a
        bar can go inside the ties - whichever is within SNAP_PX of the cursor (in line, the axes
        and the ties' limit before the grid).  Guides: [("2", value)] a line across at y2 = value,
        [("3", value)] a line up at y3 = value."""
        s, _cx, _cy = self._frame()
        tol = SNAP_PX / max(s, 1e-9)
        guides = []
        e2, e3 = self.reach(db)
        others = self.all_bars(skip)

        def one(v: float, axis: str, edge: float) -> float:
            best, why = None, None
            cands = []
            if self.snap_align:
                cands += [(b[0] if axis == "2" else b[1], "align") for b in others]
            if self.snap_edges:
                cands += [(0.0, "axis")]
                if "d" not in (self.shape or {}) and "outline" not in (self.shape or {}):
                    cands += [(edge, "edge"), (-edge, "edge")]
            for c, kind in cands:
                d = abs(v - c)
                if d <= tol and (best is None or d < abs(v - best) - 1e-12):
                    best, why = c, kind
            if best is not None:
                guides.append((axis, best, why))
                return best
            if self.snap_grid and self.grid_step > 0:
                return round(v / self.grid_step) * self.grid_step
            return v
        return one(y2, "2", e2), one(y3, "3", e3), guides

    # ------------------------------------------------------------------ editing
    def bar_at(self, p: QtCore.QPointF) -> Optional[int]:
        s, _cx, _cy = self._frame()
        best, bd = None, None
        for i, b in enumerate(self.bars):
            q = self.to_px(b["y2"], b["y3"])
            d = math.hypot(q.x() - p.x(), q.y() - p.y())
            if d <= max(PICK_PX, self.diam(b["size"]) / 2 * s) and (bd is None or d < bd):
                best, bd = i, d
        return best

    def add_at(self, y2: float, y3: float, size: str = None) -> List[int]:
        """A bar at (y2, y3) - and its mirrors, as asked - unless one is there already."""
        size = size or self.new_size
        spots = [(y2, y3)]
        if self.mirror_3:  # (about the local-3 axis: y2 -> -y2)
            spots += [(-y2, y3) for y2, y3 in spots]
        if self.mirror_2:  # (about the local-2 axis: y3 -> -y3)
            spots += [(y2, -y3) for y2, y3 in spots]
        new = []
        self.about_to_change.emit()
        for a, b in spots:
            if any(abs(a - c["y2"]) < 1e-6 and abs(b - c["y3"]) < 1e-6 for c in self.bars):
                continue
            if any(abs(a - c[0]) < 1e-6 and abs(b - c[1]) < 1e-6 for c in (self.pattern_bars if self.pattern_on else [])):
                continue
            self.bars.append({"y2": a, "y3": b, "size": size})
            new.append(len(self.bars) - 1)
        if new:
            self.sel = set(new)
            self.changed.emit()
            self.selection_changed.emit()
        self.update()
        return new

    def delete_selected(self):
        if not self.sel and not self.tie_sel:
            return
        self.about_to_change.emit()
        gone = set(self.sel)
        keep = [i for i in range(len(self.bars)) if i not in gone]
        new_index = {old: new for new, old in enumerate(keep)}
        ties = []
        for j, t in enumerate(self.ties):  # (a tie goes with a bar it held, or when picked)
            if j in self.tie_sel or any(k == "f" and i in gone for k, i in t["refs"]):
                continue
            ties.append(dict(t, refs=[(k, new_index[i] if k == "f" else i) for k, i in t["refs"]]))
        self.ties, self.tie_sel = ties, set()
        self.bars = [self.bars[i] for i in keep]
        self.sel = set()
        self.changed.emit()
        self.selection_changed.emit()
        self.update()

    def move_selected(self, d2: float, d3: float):
        if not self.sel:
            return
        self.about_to_change.emit()
        for i in self.sel:
            self.bars[i]["y2"] += d2
            self.bars[i]["y3"] += d3
        self.changed.emit()
        self.update()

    def set_mode(self, mode: str):
        self.mode = mode
        self._hover = None
        self.drawing = None
        self.setCursor(QtCore.Qt.CrossCursor if mode in ("add", "tie") else QtCore.Qt.ArrowCursor)
        self.update()

    # ------------------------------------------------------------------ mouse / keys
    def mousePressEvent(self, ev):
        p = ev.position()
        if ev.button() == QtCore.Qt.RightButton:  # (right click: done adding / the tie ended)
            if self.mode == "tie" and self.drawing:
                self.finish_tie()
                return
            self.set_mode("select")
            return
        if ev.button() != QtCore.Qt.LeftButton:
            return
        self.setFocus()
        if self.mode == "tie":
            ref = self.bar_ref_at(p)
            if ref is None:
                return
            if self.drawing is None:
                self.drawing, self._tie_press = [ref], p
            elif ref == self.drawing[0] and len(self.drawing) >= 3:
                self.finish_tie(closed=True)
            elif ref not in self.drawing:
                self.drawing.append(ref)
            self.update()
            return
        if self.mode == "add":
            y2, y3 = self.to_m(p)
            y2, y3, _g = self.snap(y2, y3, self.diam(self.new_size))
            self.add_at(y2, y3)
            return
        i = self.bar_at(p)
        add = bool(ev.modifiers() & (QtCore.Qt.ShiftModifier | QtCore.Qt.ControlModifier))
        if i is None:
            j = self.tie_at(p)
            if j is not None:  # (a tie picked: Delete removes it)
                self.tie_sel = (self.tie_sel ^ {j}) if add else {j}
                if not add:
                    self.sel = set()
                self.selection_changed.emit()
                self.update()
                return
            if not add:
                self.sel = set()
                self.tie_sel = set()
                self.selection_changed.emit()
            self._band = QtCore.QRectF(p, p)
            self._press = p
            self.update()
            return
        if add:
            self.sel ^= {i}
        else:
            self.tie_sel = set()
            if i not in self.sel:
                self.sel = {i}
        self.selection_changed.emit()
        if i in self.sel:
            b = self.bars[i]
            self._drag = {"grab": i, "from": (b["y2"], b["y3"]), "start": copy.deepcopy(self.bars), "moved": False,
                          "p0": p}
        self.update()

    def mouseMoveEvent(self, ev):
        p = ev.position()
        self._mouse = p
        y2, y3 = self.to_m(p)
        if self.mode == "tie":
            self._say(y2, y3, [])
            self.update()
            return
        if self._drag is not None:
            dr = self._drag
            if not dr["moved"] and math.hypot(p.x() - dr["p0"].x(), p.y() - dr["p0"].y()) < 3:
                return
            if not dr["moved"]:
                self.about_to_change.emit()
                dr["moved"] = True
            g = dr["grab"]
            gy2, gy3, guides = self.snap(dr["from"][0] + (y2 - self.to_m(dr["p0"])[0]),
                                         dr["from"][1] + (y3 - self.to_m(dr["p0"])[1]),
                                         self.diam(self.bars[g]["size"]), skip=self.sel)
            d2, d3 = gy2 - dr["from"][0], gy3 - dr["from"][1]
            for i in self.sel:
                self.bars[i]["y2"] = dr["start"][i]["y2"] + d2
                self.bars[i]["y3"] = dr["start"][i]["y3"] + d3
            self._hover = (gy2, gy3, guides)
            self.changed.emit()
            self._say(gy2, gy3, guides)
            self.update()
            return
        if self._band is not None:
            self._band = QtCore.QRectF(self._press, p).normalized()
            self.update()
            return
        if self.mode == "add":
            sy2, sy3, guides = self.snap(y2, y3, self.diam(self.new_size))
            self._hover = (sy2, sy3, guides)
            self._say(sy2, sy3, guides)
            self.update()
        else:
            self._say(y2, y3, [])

    def mouseReleaseEvent(self, ev):
        if self.mode == "tie" and self.drawing and len(self.drawing) == 1 and self._tie_press is not None:
            p = ev.position()
            if math.hypot(p.x() - self._tie_press.x(), p.y() - self._tie_press.y()) > 4:  # (dragged bar to bar)
                ref = self.bar_ref_at(p)
                if ref is not None and ref != self.drawing[0]:
                    self.drawing.append(ref)
                    self.finish_tie(closed=False)
            self._tie_press = None
            return
        if self._band is not None:
            band = self._band
            got = {i for i, b in enumerate(self.bars) if band.contains(self.to_px(b["y2"], b["y3"]))}
            if band.width() > 3 or band.height() > 3:
                if ev.modifiers() & (QtCore.Qt.ShiftModifier | QtCore.Qt.ControlModifier):
                    self.sel |= got
                else:
                    self.sel = got
                self.selection_changed.emit()
            self._band = None
        if self._drag is not None:
            self._drag = None
            self._hover = None
        self.update()

    def leaveEvent(self, _):
        if self.mode == "add":
            self._hover = None
            self.update()

    def keyPressEvent(self, ev):
        key = ev.key()
        step = self.grid_step if self.grid_step > 0 else 0.005
        if ev.modifiers() & QtCore.Qt.ShiftModifier:
            step *= 4
        moves = {QtCore.Qt.Key_Left: (0.0, -step), QtCore.Qt.Key_Right: (0.0, step),
                 QtCore.Qt.Key_Up: (step, 0.0), QtCore.Qt.Key_Down: (-step, 0.0)}
        if self.mode == "tie" and key in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
            self.finish_tie()
        elif self.mode == "tie" and key == QtCore.Qt.Key_Escape and self.drawing:
            self.drawing = None
            self.update()
        elif key in (QtCore.Qt.Key_Delete, QtCore.Qt.Key_Backspace):
            self.delete_selected()
        elif key in moves:
            self.move_selected(*moves[key])
        elif key == QtCore.Qt.Key_Escape:  # (kept here: Esc does not close the window and lose the bars)
            self.set_mode("select")
            self.sel, self.tie_sel = set(), set()
            self.selection_changed.emit()
            self.update()
        elif key == QtCore.Qt.Key_A and ev.modifiers() & QtCore.Qt.ControlModifier:
            self.sel = set(range(len(self.bars)))
            self.selection_changed.emit()
            self.update()
        else:
            super().keyPressEvent(ev)
            return
        ev.accept()

    def _say(self, y2: float, y3: float, guides):
        k = self.k
        why = {"align": "in line", "axis": "axis", "edge": "ties"}
        snapped = ", ".join(sorted({why.get(g[2], g[2]) for g in guides}))
        self.cursor_text.emit(f"3: {_fmt(y3 * k, self.places)}   2: {_fmt(y2 * k, self.places)} {self.unit}" +
                              (f"   ({snapped})" if snapped else ""))

    # ------------------------------------------------------------------ drawing
    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        pal = self.palette()
        bg = pal.color(QtGui.QPalette.Base)
        fg = pal.color(QtGui.QPalette.Text)
        dark = bg.lightness() < 128
        p.fillRect(self.rect(), bg)
        if not self.shape:
            p.setPen(fg)
            p.drawText(self.rect(), QtCore.Qt.AlignCenter, "No rectangular or circular section")
            return
        s, cx, cy = self._frame()
        circle = "d" in self.shape
        drawn = "outline" in self.shape  # (2026-12-15: a Section Designer outline)
        concrete = QtGui.QColor("#4a4f57" if dark else "#e3e3e0")
        p.setPen(QtGui.QPen(fg, 1.2))
        p.setBrush(concrete)
        if drawn:
            clip = outline_path(self.shape, s, cx, cy)
            p.drawPath(clip)
        elif circle:
            R = self.shape["d"] / 2 * s
            p.drawEllipse(QtCore.QPointF(cx, cy), R, R)
            clip = QtGui.QPainterPath()
            clip.addEllipse(QtCore.QPointF(cx, cy), R, R)
        else:
            w, h = self.shape["b"] * s, self.shape["h"] * s
            rect = QtCore.QRectF(cx - w / 2, cy - h / 2, w, h)
            p.drawRect(rect)
            clip = QtGui.QPainterPath()
            clip.addRect(rect)
        if self.shape.get("steel"):  # (2026-12-16: the steel of a composite section)
            draw_steel(p, self.shape["steel"], s, cx, cy, dark)
        # grid (inside the section)
        if self.grid_on and self.grid_step > 0 and self.grid_step * s >= 5:
            p.save()
            p.setClipPath(clip)
            gc = QtGui.QColor(fg)
            gc.setAlpha(40)
            p.setPen(QtGui.QPen(gc, 1))
            half = (self.shape.get("d") or max(self.shape["b"], self.shape["h"])) / 2 + \
                max(abs(self.shape.get("c2", 0.0)), abs(self.shape.get("c3", 0.0)))
            n = int(half / self.grid_step) + 1
            for i in range(-n, n + 1):
                x = cx + i * self.grid_step * s
                y = cy - i * self.grid_step * s
                p.drawLine(QtCore.QPointF(x, cy - half * s), QtCore.QPointF(x, cy + half * s))
                p.drawLine(QtCore.QPointF(cx - half * s, y), QtCore.QPointF(cx + half * s, y))
            p.restore()
        # the axes (centre lines)
        ac = QtGui.QColor(fg)
        ac.setAlpha(110)
        pen = QtGui.QPen(ac, 1, QtCore.Qt.DashDotLine)
        p.setPen(pen)
        ext = ((self.shape.get("d") or max(self.shape["b"], self.shape["h"])) / 2 +
               max(abs(self.shape.get("c2", 0.0)), abs(self.shape.get("c3", 0.0)))) * s + 14
        p.drawLine(QtCore.QPointF(cx - ext, cy), QtCore.QPointF(cx + ext, cy))
        p.drawLine(QtCore.QPointF(cx, cy - ext), QtCore.QPointF(cx, cy + ext))
        p.setPen(fg)
        p.drawText(QtCore.QPointF(cx + ext - 4, cy - 4), "3")
        p.drawText(QtCore.QPointF(cx + 4, cy - ext + 10), "2")
        # the ties (centre line) and how far a bar's centre can go (dashed)
        tie = QtGui.QColor("#bbb" if dark else "#555")
        p.setBrush(QtCore.Qt.NoBrush)
        p.setPen(QtGui.QPen(tie, max(1.0, self.tie_d * s)))
        c = self.cover + self.tie_d / 2
        if drawn:  # (no ties of its own: those drawn by hand only - the cover dashed)
            lim = QtGui.QColor(tie)
            lim.setAlpha(120)
            p.setPen(QtGui.QPen(lim, 1, QtCore.Qt.DashLine))
            p.drawText(QtCore.QPointF(6, self.height() - 8), f"cover {self.cover * 1000:.0f} mm from each face")
        elif circle:
            rr = (self.shape["d"] / 2 - c) * s
            p.drawEllipse(QtCore.QPointF(cx, cy), rr, rr)
        else:
            p.drawRoundedRect(QtCore.QRectF(cx - (self.shape["b"] / 2 - c) * s, cy - (self.shape["h"] / 2 - c) * s,
                                            (self.shape["b"] - 2 * c) * s, (self.shape["h"] - 2 * c) * s), 4, 4)
        e2, e3 = self.reach(self.diam(self.new_size))
        lim = QtGui.QColor(tie)
        lim.setAlpha(120)
        p.setPen(QtGui.QPen(lim, 1, QtCore.Qt.DashLine))
        if drawn:
            pass
        elif circle:
            p.drawEllipse(QtCore.QPointF(cx, cy), e2 * s, e2 * s)
        elif e2 > 0 and e3 > 0:
            p.drawRect(QtCore.QRectF(cx - e3 * s, cy - e2 * s, 2 * e3 * s, 2 * e2 * s))
        # the pattern's bars
        pat = QtGui.QColor("#c0392b")
        if self.pattern_on:
            p.setPen(QtGui.QPen(fg, 0.8))
            p.setBrush(pat)
            for y2, y3, db in self.pattern_bars:
                p.drawEllipse(self.to_px(y2, y3), max(2.0, db * s / 2), max(2.0, db * s / 2))
        # ties drawn by hand (picked: blue), and the one being drawn
        for j, t in enumerate(self.ties):
            got = self.tie_drawn(t)
            if got is None:
                continue
            p.setBrush(QtCore.Qt.NoBrush)
            p.setPen(QtGui.QPen(QtGui.QColor("#2e86de") if j in self.tie_sel else tie, max(1.5, self.tie_d * s)))
            draw_hand_ties(p, [got], s, cx, cy, self.tie_d, max(3.0, 4 * self.tie_d * s))
        if self.drawing:
            pts = [self.point_of(r_) for r_ in self.drawing]
            pts = [self.to_px(g[0], g[1]) for g in pts if g is not None]
            if self._mouse is not None:
                pts.append(self._mouse)
            p.setPen(QtGui.QPen(QtGui.QColor("#2e86de"), 1.5, QtCore.Qt.DashLine))
            p.drawPolyline(QtGui.QPolygonF(pts))
        # bars placed by hand
        free = QtGui.QColor("#e67e22")
        f = p.font()
        f.setPointSizeF(max(7.0, f.pointSizeF() - 1.5))
        p.setFont(f)
        for i, b in enumerate(self.bars):
            q = self.to_px(b["y2"], b["y3"])
            rad = max(2.5, self.diam(b["size"]) * s / 2)
            p.setPen(QtGui.QPen(fg, 0.8))
            p.setBrush(free)
            p.drawEllipse(q, rad, rad)
            p.setBrush(QtCore.Qt.NoBrush)
            if i in self.bad:
                p.setPen(QtGui.QPen(QtGui.QColor("#e74c3c"), 2.0))
                p.drawEllipse(q, rad + 4, rad + 4)
            if i in self.sel:
                p.setPen(QtGui.QPen(QtGui.QColor("#2e86de"), 2.0))
                p.drawEllipse(q, rad + 2.5, rad + 2.5)
            p.setPen(fg)
            p.drawText(QtCore.QPointF(q.x() + rad + 2, q.y() - rad - 1), str(i + 1))
        # while moving / adding: the least clear gap round the bar, the guide lines, the ghost
        if self._hover is not None:
            y2, y3, guides = self._hover
            gp = QtGui.QPen(QtGui.QColor("#2e86de"), 1, QtCore.Qt.DashLine)
            p.setPen(gp)
            for axis, v, _why in guides:
                if axis == "2":
                    y = cy - v * s
                    p.drawLine(QtCore.QPointF(cx - ext, y), QtCore.QPointF(cx + ext, y))
                else:
                    x = cx + v * s
                    p.drawLine(QtCore.QPointF(x, cy - ext), QtCore.QPointF(x, cy + ext))
            size = self.new_size if self._drag is None else self.bars[self._drag["grab"]]["size"]
            db = self.diam(size)
            q = self.to_px(y2, y3)
            if self._drag is None:
                ghost = QtGui.QColor(free)
                ghost.setAlpha(140)
                p.setBrush(ghost)
                p.setPen(QtCore.Qt.NoPen)
                p.drawEllipse(q, max(2.5, db * s / 2), max(2.5, db * s / 2))
            p.setBrush(QtCore.Qt.NoBrush)
            p.setPen(QtGui.QPen(QtGui.QColor("#2e86de"), 1, QtCore.Qt.DotLine))
            rr = (db / 2 + clear_need(db, "Column", self.aggregate)) * s
            p.drawEllipse(q, rr, rr)
        if self._band is not None:
            p.setPen(QtGui.QPen(QtGui.QColor("#2e86de"), 1, QtCore.Qt.DashLine))
            band = QtGui.QColor("#2e86de")
            band.setAlpha(30)
            p.setBrush(band)
            p.drawRect(self._band)


STEEL_FILL, STEEL_FILL_DARK = "#7fa3c7", "#4f7396"


def draw_steel(p: QtGui.QPainter, steel, s: float, cx: float, cy: float, dark: bool = False):
    """(2026-12-16) The steel shapes of a composite section [[(y2, y3)] m] at scale ``s`` about
    (cx, cy) - filled in the steel colour of the section forms."""
    p.save()
    p.setBrush(QtGui.QColor(STEEL_FILL_DARK if dark else STEEL_FILL))
    p.setPen(QtGui.QPen(QtGui.QColor("#2b4a6a" if not dark else "#a9c4e0"), 1.0))
    for P in steel:
        p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(cx + y3 * s, cy - y2 * s) for y2, y3 in P]))
    p.restore()


def outline_path(shape: dict, s: float, cx: float, cy: float) -> QtGui.QPainterPath:
    """(2026-12-15) The concrete of a Section Designer outline (:func:`designer_outline`) as a
    path at scale ``s`` px/m about (cx, cy): its solids less its holes."""
    path = QtGui.QPainterPath()
    path.setFillRule(QtCore.Qt.OddEvenFill)
    for P in list(shape.get("outline") or []) + list(shape.get("holes") or []):
        if len(P) < 3:
            continue
        path.addPolygon(QtGui.QPolygonF([QtCore.QPointF(cx + y3 * s, cy - y2 * s) for y2, y3 in P] +
                                        [QtCore.QPointF(cx + P[0][1] * s, cy - P[0][0] * s)]))
    return path


def _seg_dist(p: QtCore.QPointF, a: QtCore.QPointF, b: QtCore.QPointF) -> float:
    dx, dy = b.x() - a.x(), b.y() - a.y()
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 <= 0 else max(0.0, min(1.0, ((p.x() - a.x()) * dx + (p.y() - a.y()) * dy) / L2))
    return math.hypot(p.x() - a.x() - t * dx, p.y() - a.y() - t * dy)


class ColumnBarEditor(QtWidgets.QDialog):
    """Edit Bars: the bars of one column placed by hand, with or without the pattern."""

    def __init__(self, model, r: ColumnRebar, section: str, pattern_bars: Sequence[tuple], k: float, unit: str,
                 places: int = 0, title: str = "", parent=None):
        """``r``: the column's bars as the Column Rebar window has them (not changed here: read
        the result from :meth:`result_bars`); ``pattern_bars``: [(y2, y3, size)] of the pattern
        in m; ``k``: the shown unit per metre."""
        super().__init__(parent)
        self.model, self.r, self.section = model, copy.deepcopy(r), section
        self.setWindowTitle("Edit Bars" + (f" - {title}" if title else ""))
        L = model.units.factor("length")
        self.L = L
        sizes = model.rebar_sizes

        def diam(sz):
            sz = sz or r.bar_size
            return sizes[sz].diameter * L if sz in sizes else 0.0
        self.diam = diam
        self.k, self.unit, self.places = k, unit, places
        self._undo: List[tuple] = []
        lay = QtWidgets.QVBoxLayout(self)
        # tools: mode, size, mirrors
        row = QtWidgets.QHBoxLayout()
        self.sel_btn = QtWidgets.QToolButton()
        self.sel_btn.setText("Select")
        self.add_btn = QtWidgets.QToolButton()
        self.add_btn.setText("Add Bar")
        for b in (self.sel_btn, self.add_btn):
            b.setCheckable(True)
            b.setToolButtonStyle(QtCore.Qt.ToolButtonTextOnly)
        self.sel_btn.setToolTip("Click or drag a box to select; drag to move; arrows to nudge; Delete")
        self.add_btn.setToolTip("Click to place a bar; right click or Esc when done")
        self.tie_btn = QtWidgets.QToolButton()
        self.tie_btn.setText("Draw Tie")
        self.tie_btn.setCheckable(True)
        self.tie_btn.setToolTip("Drag bar to bar: a cross tie. Click bars, then the first: a tie round them "
                                "(right click / Enter: end, Esc: drop)")
        modes = QtWidgets.QButtonGroup(self)
        modes.addButton(self.sel_btn)
        modes.addButton(self.add_btn)
        modes.addButton(self.tie_btn)
        self.sel_btn.setChecked(True)
        row.addWidget(self.sel_btn)
        row.addWidget(self.add_btn)
        row.addWidget(self.tie_btn)
        row.addSpacing(10)
        row.addWidget(QtWidgets.QLabel("Size"))
        self.size = QtWidgets.QComboBox()
        for n in sizes_by_diameter(model):
            self.size.addItem(n, n)
        if r.bar_size and self.size.findData(r.bar_size) >= 0:
            self.size.setCurrentIndex(self.size.findData(r.bar_size))
        self.size.setToolTip("Size of new bars; with bars selected, changes theirs")
        row.addWidget(self.size)
        row.addSpacing(10)
        row.addWidget(QtWidgets.QLabel("Mirror"))
        self.mirror_2 = QtWidgets.QCheckBox("↔")
        self.mirror_3 = QtWidgets.QCheckBox("↕")
        self.mirror_2.setToolTip("Add a mirror bar about the local-2 axis (left / right)")
        self.mirror_3.setToolTip("Add a mirror bar about the local-3 axis (up / down)")
        row.addWidget(self.mirror_2)
        row.addWidget(self.mirror_3)
        row.addStretch(1)
        self.undo_btn = QtWidgets.QToolButton()
        self.undo_btn.setText("Undo")
        self.undo_btn.setShortcut(QtGui.QKeySequence.Undo)
        self.undo_btn.setToolTip("Undo (Ctrl+Z)")
        row.addWidget(self.undo_btn)
        lay.addLayout(row)
        # grid and snaps
        row2 = QtWidgets.QHBoxLayout()
        self.grid_on = QtWidgets.QCheckBox("Grid")
        self.grid_on.setChecked(True)
        self.grid_step = QtWidgets.QDoubleSpinBox()
        self.grid_step.setDecimals(max(0, places))
        self.grid_step.setRange(0.001 * k, 0.5 * k)
        self.grid_step.setSingleStep(0.005 * k)
        self.grid_step.setValue(0.025 * k)
        self.grid_step.setSuffix(f" {unit}")
        self.grid_step.setToolTip("Grid spacing (also the arrow-key step; Shift: x4)")
        row2.addWidget(self.grid_on)
        row2.addWidget(self.grid_step)
        row2.addSpacing(10)
        row2.addWidget(QtWidgets.QLabel("Snap"))
        self.snap_grid = QtWidgets.QCheckBox("Grid")
        self.snap_align = QtWidgets.QCheckBox("In line")
        self.snap_edges = QtWidgets.QCheckBox("Axes / ties")
        self.snap_align.setToolTip("In line with another bar (a guide line shows)")
        self.snap_edges.setToolTip("On a centre line, or as far out as the ties allow")
        for c in (self.snap_grid, self.snap_align, self.snap_edges):
            c.setChecked(True)
            row2.addWidget(c)
        row2.addStretch(1)
        lay.addLayout(row2)
        # canvas | table
        body = QtWidgets.QHBoxLayout()
        self.canvas = BarCanvas()
        body.addWidget(self.canvas, 3)
        side = QtWidgets.QVBoxLayout()
        self.table = QtWidgets.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Size", f"3 [{unit}]", f"2 [{unit}]"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setToolTip("Bars placed by hand: from the centre, 3 across, 2 up")
        side.addWidget(self.table, 1)
        at = QtWidgets.QHBoxLayout()
        self.at3, self.at2 = QtWidgets.QLineEdit(), QtWidgets.QLineEdit()
        for e, t in ((self.at3, "3"), (self.at2, "2")):
            e.setPlaceholderText(t)
            e.setValidator(QtGui.QDoubleValidator())
            e.setMaximumWidth(70)
        self.at_btn = QtWidgets.QPushButton("Add")
        self.at_btn.setToolTip(f"Add a bar at these coordinates ({unit}, from the centre)")
        at.addWidget(QtWidgets.QLabel("At"))
        at.addWidget(self.at3)
        at.addWidget(self.at2)
        at.addWidget(self.at_btn)
        side.addLayout(at)
        ops = QtWidgets.QGridLayout()
        self.align_row = QtWidgets.QPushButton("Align Row")
        self.align_col = QtWidgets.QPushButton("Align Column")
        self.space = QtWidgets.QPushButton("Space Evenly")
        self.delete = QtWidgets.QPushButton("Delete")
        self.align_row.setToolTip("Selected bars on one line across (same 2)")
        self.align_col.setToolTip("Selected bars on one line up (same 3)")
        self.space.setToolTip("Selected bars evenly spaced between the two at the ends")
        ops.addWidget(self.align_row, 0, 0)
        ops.addWidget(self.align_col, 0, 1)
        ops.addWidget(self.space, 1, 0)
        ops.addWidget(self.delete, 1, 1)
        side.addLayout(ops)
        pg = QtWidgets.QGroupBox("Pattern")
        pl = QtWidgets.QVBoxLayout(pg)
        self.pattern_on = QtWidgets.QCheckBox("Bars on the faces")
        self.pattern_on.setToolTip("The bars per face set in the Column Rebar window")
        self.make_free = QtWidgets.QPushButton("Make Face Bars Free")
        self.make_free.setToolTip("Turn the face bars into bars placed by hand, to move or delete one by one")
        pl.addWidget(self.pattern_on)
        pl.addWidget(self.make_free)
        side.addWidget(pg)
        from ..model.reinforcement import hand_only_section
        self.hand_only = hand_only_section(model, section)  # (2026-12-15: a Section Designer section)
        if self.hand_only:
            pg.setEnabled(False)
            pg.setToolTip("Section Designer section: bars placed by hand only")
        body.addLayout(side, 2)
        lay.addLayout(body, 1)
        self.cursor = QtWidgets.QLabel(" ")
        self.status = QtWidgets.QLabel("")
        self.problems = QtWidgets.QLabel("")
        self.problems.setWordWrap(True)
        self.problems.setStyleSheet("color: #c0392b;")
        lay.addWidget(self.cursor)
        lay.addWidget(self.status)
        lay.addWidget(self.problems)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        # the section and the bars
        cv = self.canvas
        cv.shape = section_shape(model, section)
        cv.cover = (r.cover or 0.0) * L
        cv.tie_d = diam(r.tie_size) if r.tie_size else 0.0
        cv.aggregate = (r.aggregate or 0.0) * L
        cv.diam = diam
        cv.k, cv.unit, cv.places = k, unit, places
        cv.pattern_bars = [(y2, y3, diam(sz)) for y2, y3, sz in pattern_bars]
        cv.pattern_on = bool(getattr(r, "pattern", True)) and not self.hand_only
        cv.bars = [{"y2": b.y2 * L, "y3": b.y3 * L, "size": b.size or r.bar_size}
                   for b in getattr(r, "free_bars", [])]
        cv.ties = []
        for t in getattr(r, "free_ties", []):  # (each corner on the bar there: kept with it)
            refs = [self._ref_near(a * L, b * L) for a, b in zip(t.y2, t.y3)]
            if refs and all(x is not None for x in refs):
                cv.ties.append({"refs": refs, "closed": bool(t.closed)})
        self.pattern_on.setChecked(cv.pattern_on)
        self._sync_canvas()
        # wiring
        self.sel_btn.toggled.connect(lambda on: on and cv.set_mode("select"))
        self.add_btn.toggled.connect(lambda on: on and cv.set_mode("add"))
        self.tie_btn.toggled.connect(lambda on: on and cv.set_mode("tie"))
        self.size.currentIndexChanged.connect(self._size_chosen)
        for c in (self.mirror_2, self.mirror_3, self.grid_on, self.snap_grid, self.snap_align, self.snap_edges):
            c.toggled.connect(self._sync_canvas)
        self.grid_step.valueChanged.connect(self._sync_canvas)
        cv.about_to_change.connect(self._push_undo)
        cv.changed.connect(self._refresh)
        cv.selection_changed.connect(self._select_rows)
        cv.cursor_text.connect(self.cursor.setText)
        self.undo_btn.clicked.connect(self.undo)
        self.table.itemChanged.connect(self._cell_edited)
        self.table.itemSelectionChanged.connect(self._rows_selected)
        self.at_btn.clicked.connect(self._add_at)
        self.at2.returnPressed.connect(self._add_at)
        self.align_row.clicked.connect(lambda: self._align("2"))
        self.align_col.clicked.connect(lambda: self._align("3"))
        self.space.clicked.connect(self.space_evenly)
        self.delete.clicked.connect(cv.delete_selected)
        self.pattern_on.toggled.connect(self._pattern_toggled)
        self.make_free.clicked.connect(self.make_face_bars_free)
        self._refresh()
        self.resize(940, 640)

    # ------------------------------------------------------------------ state
    def _sync_canvas(self, *_):
        cv = self.canvas
        cv.new_size = self.size.currentData() or self.r.bar_size
        cv.mirror_2, cv.mirror_3 = self.mirror_2.isChecked(), self.mirror_3.isChecked()
        cv.grid_on, cv.grid_step = self.grid_on.isChecked(), self.grid_step.value() / self.k
        cv.snap_grid, cv.snap_align, cv.snap_edges = (self.snap_grid.isChecked(), self.snap_align.isChecked(),
                                                       self.snap_edges.isChecked())
        cv.update()

    def _ref_near(self, y2: float, y3: float):
        cv = self.canvas
        if cv.pattern_on:
            for i, b in enumerate(cv.pattern_bars):
                if math.hypot(b[0] - y2, b[1] - y3) <= TIE_ON_BAR:
                    return ("p", i)
        for i, b in enumerate(cv.bars):
            if math.hypot(b["y2"] - y2, b["y3"] - y3) <= TIE_ON_BAR:
                return ("f", i)
        return None

    def _push_undo(self):
        cv = self.canvas
        self._undo.append((copy.deepcopy(cv.bars), cv.pattern_on, copy.deepcopy(cv.ties)))
        del self._undo[:-100]

    def undo(self):
        if not self._undo:
            return
        bars, pat, ties = self._undo.pop()
        self.canvas.bars, self.canvas.pattern_on, self.canvas.ties = bars, pat, ties
        self.canvas.sel, self.canvas.tie_sel = set(), set()
        self.pattern_on.blockSignals(True)
        self.pattern_on.setChecked(pat)
        self.pattern_on.blockSignals(False)
        self._refresh()

    def result_bars(self) -> Tuple[bool, List[FreeBar]]:
        """(pattern on, the bars placed by hand in model units)."""
        L = self.L
        return self.canvas.pattern_on, [FreeBar(round(b["y2"] / L, 9), round(b["y3"] / L, 9),
                                                "" if b["size"] == self.r.bar_size else b["size"])
                                        for b in self.canvas.bars]

    def result_ties(self) -> List[FreeTie]:
        """The ties drawn by hand (model units) - those round bars that are there."""
        L = self.L
        out = []
        for t in self.canvas.ties:
            got = self.canvas.tie_drawn(t)
            if got is None:
                continue
            pts, closed, _r = got
            out.append(FreeTie([round(a / L, 9) for a, _b in pts], [round(b / L, 9) for _a, b in pts], closed))
        return out

    def trial(self) -> ColumnRebar:
        r = copy.deepcopy(self.r)
        r.pattern, r.free_bars = self.result_bars()
        r.free_ties = self.result_ties()
        return r

    def _refresh(self, *_):
        """Table, totals and what does not fit, from the bars."""
        cv = self.canvas
        t = self.table
        t.blockSignals(True)
        t.setRowCount(len(cv.bars))
        for i, b in enumerate(cv.bars):
            for col, text in enumerate((b["size"], _fmt(b["y3"] * self.k, self.places),
                                        _fmt(b["y2"] * self.k, self.places))):
                it = QtWidgets.QTableWidgetItem(text)
                if col == 0:
                    it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
                    it.setToolTip("Select the bar and choose a Size above to change it")
                t.setItem(i, col, it)
            t.setVerticalHeaderItem(i, QtWidgets.QTableWidgetItem(str(i + 1)))
        t.blockSignals(False)
        self._select_rows()
        r = self.trial()
        circ = self.canvas.shape is not None and "d" in self.canvas.shape
        n = r.bar_count(circ)
        steel = column_steel_area(r, self.model.rebar_sizes, circ) * self.L ** 2
        gross = 0.0
        if cv.shape:
            gross = math.pi * cv.shape["d"] ** 2 / 4 if circ else cv.shape["b"] * cv.shape["h"]
        rho = steel / gross * 100 if gross else 0.0
        nt = len(r.free_ties)
        unheld = column_unheld_bars(self.model, r, self.section)
        self.status.setText(f"{n} bars ({len(cv.bars)} placed by hand)   As {_fmt(steel * 1e6, 0)} mm²   "
                            f"ρ {rho:.2f} %   {nt} tie{'s' if nt != 1 else ''} by hand" +
                            (f"   not at a tie: bar {', '.join(map(str, unheld[:8]))}"
                             + (" ..." if len(unheld) > 8 else "") if unheld and cv.bars else ""))
        probs = column_layout_problems(self.model, r, self.section)
        self.problems.setText("\n".join(p.split(": ", 1)[-1] for p in probs[:5]))
        cv.bad = self._bad_bars()
        cv.update()

    def _bad_bars(self) -> set:
        """Bars placed by hand beyond the ties or too close to another bar."""
        cv = self.canvas
        out = set()
        others = cv.all_bars(skip=set(range(len(cv.bars))))
        for i, b in enumerate(cv.bars):
            db = self.diam(b["size"])
            e2, e3 = cv.reach(db)
            if cv.shape and "outline" in cv.shape:
                if outline_clearance(cv.shape, b["y2"], b["y3"]) < cv.cover + cv.tie_d + db / 2 - 1e-4:
                    out.add(i)
            elif cv.shape and "d" in cv.shape:
                if math.hypot(b["y2"], b["y3"]) > e2 + 1e-4:
                    out.add(i)
            elif abs(b["y2"]) > e2 + 1e-4 or abs(b["y3"]) > e3 + 1e-4:
                out.add(i)
            if cv.shape and cv.shape.get("steel") and steel_clearance(cv.shape["steel"], b["y2"], b["y3"]) < db / 2:
                out.add(i)  # (2026-12-16: in or into the steel of a composite section)
            near = others + [(c["y2"], c["y3"], self.diam(c["size"])) for j, c in enumerate(cv.bars) if j != i]
            for y2, y3, d in near:
                gap = math.hypot(b["y2"] - y2, b["y3"] - y3) - (db + d) / 2
                if gap < clear_need(max(db, d), "Column", cv.aggregate) - 1e-9:
                    out.add(i)
                    break
        return out

    # ------------------------------------------------------------------ table
    def _cell_edited(self, it: QtWidgets.QTableWidgetItem):
        i, col = it.row(), it.column()
        if col == 0 or i >= len(self.canvas.bars):
            return
        try:
            v = parse_number(it.text(), ".") / self.k
        except ValueError:
            self._refresh()
            return
        self._push_undo()
        self.canvas.bars[i]["y3" if col == 1 else "y2"] = v
        self._refresh()

    def _select_rows(self):
        t = self.table
        t.blockSignals(True)
        t.clearSelection()
        mode = t.selectionMode()
        t.setSelectionMode(QtWidgets.QAbstractItemView.MultiSelection)
        for i in sorted(self.canvas.sel):
            if i < t.rowCount():
                t.selectRow(i)
        t.setSelectionMode(mode)
        t.blockSignals(False)

    def _rows_selected(self):
        self.canvas.sel = {ix.row() for ix in self.table.selectionModel().selectedRows()}
        self.canvas.update()

    def _add_at(self):
        try:
            y3 = float(self.at3.text() or 0) / self.k
            y2 = float(self.at2.text() or 0) / self.k
        except ValueError:
            return
        self.canvas.add_at(y2, y3)

    def _size_chosen(self, *_):
        self._sync_canvas()
        cv = self.canvas
        sz = self.size.currentData()
        if cv.sel and sz:
            self._push_undo()
            for i in cv.sel:
                cv.bars[i]["size"] = sz
            self._refresh()

    # ------------------------------------------------------------------ operations
    def _align(self, axis: str):
        cv = self.canvas
        if len(cv.sel) < 2:
            return
        key = "y2" if axis == "2" else "y3"
        v = sum(cv.bars[i][key] for i in cv.sel) / len(cv.sel)
        if cv.snap_grid and cv.grid_step > 0:
            v = round(v / cv.grid_step) * cv.grid_step
        self._push_undo()
        for i in cv.sel:
            cv.bars[i][key] = v
        self._refresh()

    def space_evenly(self):
        cv = self.canvas
        idx = sorted(cv.sel)
        if len(idx) < 3:
            return
        pts = [(cv.bars[i]["y2"], cv.bars[i]["y3"]) for i in idx]
        spread2 = max(p[0] for p in pts) - min(p[0] for p in pts)
        spread3 = max(p[1] for p in pts) - min(p[1] for p in pts)
        along = 1 if spread3 >= spread2 else 0
        idx.sort(key=lambda i: (cv.bars[i]["y3"], cv.bars[i]["y2"]) if along else (cv.bars[i]["y2"], cv.bars[i]["y3"]))
        a, b = cv.bars[idx[0]], cv.bars[idx[-1]]
        self._push_undo()
        n = len(idx) - 1
        for k, i in enumerate(idx):
            cv.bars[i]["y2"] = a["y2"] + (b["y2"] - a["y2"]) * k / n
            cv.bars[i]["y3"] = a["y3"] + (b["y3"] - a["y3"]) * k / n
        self._refresh()

    def _pattern_toggled(self, on: bool):
        self._push_undo()
        self.canvas.pattern_on = on
        self._refresh()

    def make_face_bars_free(self):
        cv = self.canvas
        if not cv.pattern_on or not cv.pattern_bars:
            return
        self._push_undo()
        have = cv.bars
        size = self.r.bar_size
        n_pat = len(cv.pattern_bars)
        cv.bars = [{"y2": y2, "y3": y3, "size": size} for y2, y3, _db in cv.pattern_bars] + have
        for t in cv.ties:  # (the ties stay on the same bars, now placed by hand)
            t["refs"] = [("f", i) if k == "p" else ("f", i + n_pat) for k, i in t["refs"]]
        cv.pattern_on = False
        cv.sel = set()
        self.pattern_on.blockSignals(True)
        self.pattern_on.setChecked(False)
        self.pattern_on.blockSignals(False)
        self._refresh()

    def accept(self):
        if self.canvas.drawing:
            self.canvas.finish_tie()
        pattern, free = self.result_bars()
        if not pattern and not free:
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), "No bars: turn the face bars on or place bars")
            return
        super().accept()
