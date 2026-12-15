"""Drawings of the reinforcement schedules: the cross-section of a beam at one position and
of a column (bars, stirrups / ties, cover, dimensions, whether the bars fit), and the
elevation of a beam line (supports, spans, cantilevers and how far each position's bars
reach).  Lengths are drawn from model values; labels use the display units."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from PySide6 import QtCore, QtGui, QtWidgets

from ..model.beam_lines import BeamLine, Segment, Support
from ..model.reinforcement import (BEAM_POSITIONS, MIN_CLEAR, POSITION_TITLES, bar_fit, clear_rule,  # noqa: F401
                                   layer_fit, layer_gap, layer_xs, layers_room, leg_bars, legs_problem, pick_legs,
                                   ring_fit, spread_legs)

# a colour for each schedule position (the same in the elevation and the section titles)
POSITION_COLORS = {"end": "#d35400", "mid": "#2471a3", "interior": "#c0392b", "cant_supp": "#7d3c98",
                   "mid_int": "#1e8449"}
POSITION_NUMBER = {p: i + 1 for i, p in enumerate(BEAM_POSITIONS)}


def _layer_of(name: str):
    """("top" | "bottom", row from the face: 0 the 1st) of a layer name: top, top2, top3 ..."""
    side = "top" if name.startswith("top") else "bottom"
    rest = name[len(side):]
    return side, (int(rest) - 1 if rest.isdigit() else 0)


def _fmt(v: float) -> str:
    v = float(f"{v:.4g}")
    return f"{v:g}"


def length_text(shown: float, unit: str, typed: bool = False) -> str:
    """(2026-12-11) A length already in ``unit``, with the decimals of that unit (Options >
    Display Units: m 2, cm 1, mm 0 unless given).  ``typed``: a size given - not rounded."""
    from ..display_units import decimals_text, default_decimals, _plain
    from .forms import display_units
    du = display_units()
    n = None
    if du is not None:
        for item in ("section_dim", "coordinates"):
            if _plain(du.label(item)) == _plain(unit):
                n = du.decimals(item)
                break
    if n is None:
        n = default_decimals("length", _plain(unit))
    return decimals_text(shown, n, typed)


def _overlay(ink: QtGui.QColor, background: QtGui.QColor) -> QtGui.QColor:
    """Opaque colour of a translucent pen or selected-storey band over its base."""
    a = ink.alphaF()
    return QtGui.QColor(*(round(a * x + (1 - a) * y)
                          for x, y in zip(ink.getRgb()[:3], background.getRgb()[:3])))


def _readable(ink: QtGui.QColor, background: QtGui.QColor, minimum: float = 4.5) -> QtGui.QColor:
    """Keep the tag hue, adjusting its lightness only where it lacks contrast."""
    def luminance(colour):
        rgb = colour.getRgbF()[:3]
        linear = (v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in rgb)
        return sum(c * w for c, w in zip(linear, (.2126, .7152, .0722)))

    base = luminance(background) + .05
    target = 255 if 1.05 / base > base / .05 else 0
    colour = _overlay(ink, background)
    channels = colour.getRgb()[:3]
    for step in range(1, 17):
        value = luminance(colour) + .05
        if max(value / base, base / value) >= minimum:
            break
        colour = QtGui.QColor(*(round(c + (target - c) * step / 16) for c in channels))
    return colour


def _pen(color, w=1.0, style=QtCore.Qt.SolidLine):
    p = QtGui.QPen(QtGui.QColor(color))
    p.setWidthF(w)
    p.setStyle(style)
    return p


PROBLEM_RED = QtGui.QColor(225, 40, 40)


def problem_ring(p: QtGui.QPainter, rect: QtCore.QRectF):
    """(2026-12-11) A red ring round a spot a check found wrong - drawn over the drawing."""
    p.save()
    halo = QtGui.QColor(PROBLEM_RED)
    halo.setAlpha(45)
    p.setPen(QtCore.Qt.NoPen)
    p.setBrush(halo)
    p.drawEllipse(rect)
    p.setBrush(QtCore.Qt.NoBrush)
    p.setPen(_pen(PROBLEM_RED, 2.2))
    p.drawEllipse(rect)
    p.restore()


class _View(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

    def _colors(self):
        pal = self.palette()
        fg = pal.color(QtGui.QPalette.WindowText)
        bg = pal.color(QtGui.QPalette.Base)
        dark = bg.lightness() < 128
        concrete = QtGui.QColor("#4a4f57") if dark else QtGui.QColor("#e3e1dc")
        return fg, bg, concrete


# ----------------------------------------------------------------------------- sections
class BeamSectionView(_View):
    """The cross-section of a beam at one position: concrete outline (rectangle or T),
    stirrup, top and bottom bars in their layers, b x h, and a warning when a layer does not
    fit (clear gap < max(db, 25 mm))."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(170, 170)
        self.shape: Optional[dict] = None  # b, h (m); bf, tf for a T
        self.layers: List[Tuple[str, int, float]] = []  # (top | top2 | bottom | bottom2, n, db m)
        self.cover = 0.03
        self.tie_d = 0.009
        self.k, self.unit = 1000.0, "mm"
        self.color = "#c0392b"
        self.problem = ""
        self.agg = 0.0  # nominal maximum aggregate (m; 0: 20 mm assumed)
        self.group: List["BeamSectionView"] = []  # views drawn at one scale (the columns of a schedule)
        # (2026-12-15) the member has no bars yet: the concrete only, said so - not the
        # values the form starts from (they become its bars when one is changed)
        self.empty = False
        self.hand: List[Tuple[float, float, float]] = []  # (2026-12-15) bars placed by hand: (y2 up, y3 m, db m)
        self.hand_ties: list = []  # (2026-12-15) stirrups placed by hand: (pts [(y2, y3)] m, closed, radii m, td m)

    def _fit_scale(self) -> float:
        if not self.shape:
            return float("inf")
        r = self.rect().adjusted(4, 4, -4, -4)
        W = max(self.shape["b"], self.shape.get("bf") or 0.0)
        return min((r.width() - 50) / W, (r.height() - 34 - 26) / self.shape["h"])

    def set_data(self, shape, layers, cover, tie_d, k, unit, color, legs: int = 2):
        self.legs = max(int(legs or 0), 0)
        self.shape, self.layers, self.cover, self.tie_d = shape, layers, cover, tie_d
        self.k, self.unit, self.color = k, unit, color
        self.problem = self._check()
        self.update()

    def _first_dias(self, side: str) -> List[float]:
        e = next((e for e in self.layers if e[0] == side and e[1] and e[2]), None)
        if e is None:
            return []
        return list(e[3]) if len(e) > 3 else [e[2]] * e[1]

    def _check(self) -> str:
        if not self.shape or self.empty:
            return ""
        b = self.shape["b"]
        for entry in self.layers:
            name, n, db = entry[:3]
            if n and db:
                dias = entry[3] if len(entry) > 3 else [db] * n
                ok, gap, need = layer_fit(b, self.cover, self.tie_d, dias, self.agg)
                if not ok:
                    side, row = _layer_of(name)
                    where = side if row == 0 else f"{side} {'2nd' if row == 1 else str(row + 1) + 'th'} layer"
                    return (f"{where}: {n} bars do not fit (clear gap {_fmt(max(gap, 0) * 1000)} mm < "
                            f"{_fmt(need * 1000)} mm, {clear_rule('Beam', self.agg)})")
        tops = [e[2] for e in self.layers if e[1] and e[2] and _layer_of(e[0])[0] == "top"]
        bots = [e[2] for e in self.layers if e[1] and e[2] and _layer_of(e[0])[0] == "bottom"]
        ok, room = layers_room(self.shape["h"], self.cover, self.tie_d, tops, bots)
        if not ok:
            return f"layers do not fit in the depth ({_fmt(-room * 1000)} mm over)"
        t1 = self._first_dias("top")
        xs1 = layer_xs(b, self.cover, self.tie_d, t1) if t1 else [0.0]
        return legs_problem(getattr(self, "legs", 2), leg_bars(b, self.cover, self.tie_d, t1, self._first_dias("bottom")),
                            xs1[0], xs1[-1])

    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        fg, bg, concrete = self._colors()
        r = self.rect().adjusted(4, 4, -4, -4)
        p.fillRect(r, bg)
        if not self.shape:
            p.setPen(fg)
            p.drawText(r, QtCore.Qt.AlignCenter | QtCore.Qt.TextWordWrap,
                       "No rectangular or T concrete section to draw:\nchoose one in 'Section shown'")
            return
        b, h = self.shape["b"], self.shape["h"]
        bf, tf = self.shape.get("bf") or b, self.shape.get("tf") or 0.0
        W = max(b, bf)
        text_h = 34
        s = min([v._fit_scale() for v in self.group if v.shape] + [self._fit_scale()])
        cx = r.center().x() + 10
        top = r.top() + 8

        def X(x):  # x from the centre line (m)
            return cx + x * s

        def Y(y):  # y down from the top (m)
            return top + y * s
        # concrete
        path = QtGui.QPainterPath()
        if "outline" in self.shape:  # (2026-12-15: a Section Designer outline, about its centroid)
            from .column_bar_editor import outline_path
            path = outline_path(self.shape, s, *self._origin(X, Y, h))
            pts = []
        elif tf and bf > b:
            pts = [(-bf / 2, 0), (bf / 2, 0), (bf / 2, tf), (b / 2, tf), (b / 2, h), (-b / 2, h), (-b / 2, tf),
                   (-bf / 2, tf)]
        else:
            pts = [(-b / 2, 0), (b / 2, 0), (b / 2, h), (-b / 2, h)]
        if pts:
            path.moveTo(X(pts[0][0]), Y(pts[0][1]))
            for x, y in pts[1:]:
                path.lineTo(X(x), Y(y))
            path.closeSubpath()
        p.fillPath(path, concrete)
        p.setPen(_pen(fg, 1.2))
        p.drawPath(path)
        if self.empty:
            p.setPen(fg)
            p.drawText(QtCore.QRectF(X(-W / 2), Y(0), W * s, h * s), QtCore.Qt.AlignCenter | QtCore.Qt.TextWordWrap,
                       "No bars")
        else:
            self._paint_bars(p, fg, bg, X, Y, s, b, h)
        self._paint_dims(p, fg, bg, r, X, Y, s, b, h, W, bf, tf, text_h)

    def _paint_bars(self, p, fg, bg, X, Y, s, b, h):
        if "outline" in (self.shape or {}):  # (2026-12-15: placed by hand only - no layers or stirrup)
            self._paint_hand(p, fg, X, Y, s, h)
            return
        # stirrup
        c, td = self.cover, self.tie_d
        p.setPen(_pen("#555" if bg.lightness() > 128 else "#bbb", max(1.0, td * s)))
        t1 = self._first_dias("top")
        b1 = self._first_dias("bottom")
        rc = _bend_px(min((t1 or [0.02])[0], (b1 or [0.02])[0]) / 2 + td / 2, td, s)  # (round the corner bars)
        x_l, y_t = X(-b / 2 + c + td / 2), Y(c + td / 2)
        p.drawRoundedRect(QtCore.QRectF(x_l, y_t, (b - 2 * c - td) * s, (h - 2 * c - td) * s), rc, rc)
        _hoop_hook(p, x_l + rc, y_t + rc, rc, _tail_px(td, s))  # (the stirrup's 135-degree hooks)
        # the stirrup's inner legs (legs - 2), as they are bent: a single leg hooked 135 degrees
        # around a middle bar of the 1st top layer and one of the 1st bottom layer below it
        # (leg_bars) - none drawn where there are no such bars (said under the section)
        inner = max(getattr(self, "legs", 2) - 2, 0)
        if inner:
            t1, b1 = self._first_dias("top"), self._first_dias("bottom")
            xs1 = layer_xs(b, c, td, t1) if t1 else [0.0]
            for xt, xb, dt, db_ in pick_legs(leg_bars(b, c, td, t1, b1), inner, xs1[0], xs1[-1]):
                _crosstie(p, X(xt), Y(c + td + dt / 2), X(xb), Y(h - c - td - db_ / 2),
                          (dt / 2 + td / 2) * s, (db_ / 2 + td / 2) * s,
                          _bend_px(max(dt, db_) / 2 + td / 2, td, s), _tail_px(td, s))
        # bars
        p.setPen(_pen(fg, 0.8))
        p.setBrush(QtGui.QColor(self.color))
        reach = {"top": c + td, "bottom": c + td}  # (each side's layers from the face, in turn)
        last = {"top": 0.0, "bottom": 0.0}  # (the largest bar of the layer before, each side)
        for entry in self.layers:
            name, n, db = entry[:3]
            if not n or not db:
                continue
            dias = entry[3] if len(entry) > 3 else [db] * n
            side, row = _layer_of(name)
            if last[side]:  # (the clear gap between layers: the one the depth check uses)
                reach[side] += layer_gap(last[side], db)
            y = reach[side] + db / 2  # (the layer's largest bar sets its row)
            reach[side] += db
            last[side] = db
            if side == "bottom":
                y = h - y
            xs = layer_xs(b, c, td, dias)  # (equal clear gaps: as the fit check)
            for x, dd in zip(xs, dias):
                rad = max(2.0, dd * s / 2)
                yy = y + ((db - dd) / 2 if side == "top" else -(db - dd) / 2)  # (a smaller bar sits on the stirrup side)
                p.drawEllipse(QtCore.QPointF(X(x), Y(yy)), rad, rad)
        self._paint_hand(p, fg, X, Y, s, h)

    def _origin(self, X, Y, h):
        """px of the point the bars placed by hand are placed from: mid-depth on the web's centre
        line; a Section Designer outline's centroid (its middle c2, c3 from it)."""
        c2, c3 = (self.shape or {}).get("c2", 0.0), (self.shape or {}).get("c3", 0.0)
        return X(-c3), Y(h / 2 + c2)

    def _paint_hand(self, p, fg, X, Y, s, h):
        p.setPen(_pen(fg, 0.8))
        ox, oy = self._origin(X, Y, h)
        if self.hand:  # (2026-12-15) the bars placed by hand: from mid-depth, in their own colour
            from .beam_elevation import HAND_COLOR
            p.setBrush(QtGui.QColor(HAND_COLOR))
            for y2, y3, dd in self.hand:
                rad = max(2.0, dd * s / 2)
                p.drawEllipse(QtCore.QPointF(ox + y3 * s, oy - y2 * s), rad, rad)
        p.setBrush(QtCore.Qt.NoBrush)
        if self.hand_ties:  # (2026-12-15) the stirrups placed by hand there
            from .beam_elevation import HAND_COLOR
            for pts, closed, radii, td_ in self.hand_ties:
                p.setPen(_pen(HAND_COLOR, max(1.2, td_ * s)))
                draw_hand_ties(p, [(pts, closed, radii)], s, ox, oy, td_, _tail_px(td_, s))

    def _paint_dims(self, p, fg, bg, r, X, Y, s, b, h, W, bf, tf, text_h):
        f = p.font()
        f.setPointSizeF(max(7.0, f.pointSizeF() - 1))
        p.setFont(f)
        p.setPen(fg)
        p.drawText(QtCore.QRectF(X(-W / 2), Y(h) + 2, W * s, 16), QtCore.Qt.AlignCenter,
                   f"{length_text(b * self.k, self.unit, True)} {self.unit}"
                   + (f" (flange {length_text(bf * self.k, self.unit, True)})" if tf and bf > b else ""))
        p.save()
        p.translate(X(-W / 2) - 6, Y(h / 2))
        p.rotate(-90)
        p.drawText(QtCore.QRectF(-60, -14, 120, 14), QtCore.Qt.AlignCenter,
                   length_text(h * self.k, self.unit, True))
        p.restore()
        if self.problem:
            p.setPen(_readable(QtGui.QColor("#c0392b"), bg))
            p.drawText(QtCore.QRectF(r.left(), Y(h) + 18, r.width(), text_h), QtCore.Qt.AlignCenter |
                       QtCore.Qt.TextWordWrap, self.problem)
        # (2026-12-09: no line under the section otherwise - the cover and the legs are in their
        # own boxes; the unit is on the width)


class ColumnSectionView(_View):
    """The cross-section of a column: rectangle (bars on each face) or circle (bars around),
    ties with their legs, dimensions, and whether the bars fit."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(240, 240)
        self.shape: Optional[dict] = None  # b (local 3 width t2), h (local 2 depth t3) or d (circle)
        self.n2 = self.n3 = 3
        self.n_round = 8
        self.db, self.tie_d, self.cover = 0.02, 0.009, 0.04
        self.legs2 = self.legs3 = 2
        self.k, self.unit = 1000.0, "mm"
        self.problem = ""
        self.agg = 0.0  # nominal maximum aggregate (m; 0: 20 mm assumed)
        # the bars of a joint picked in the checks: [(y2, y3, "paired" | "alone")] in metres
        # from the section's centre - a ring on each, a cross too on one with no partner
        self.marks: List[tuple] = []
        self.marks_note = ""
        self.pattern_xy = None  # actual pattern centres from rebar_3d, when available
        # (2026-12-13) the pattern on / off and the bars placed by hand: [(y2, y3, db)] in m
        self.pattern = True
        self.free: List[tuple] = []
        self.free_problem = ""
        self.hand_ties: List[tuple] = []  # [(pts [(y2, y3)] m, closed, bar radii m)]

    def set_free(self, pattern: bool, free, problem: str = "", ties=()):
        self.pattern, self.free, self.free_problem = bool(pattern), list(free or []), problem
        self.hand_ties = list(ties or [])
        self.problem = self._check()
        self._fit_labels()
        self.update()

    def set_marks(self, marks, note: str = ""):
        self.marks, self.marks_note = list(marks or []), note
        self._fit_labels()
        self.update()

    def set_data(self, shape, n2, n3, n_round, db, tie_d, cover, legs2, legs3, k, unit, *, pattern_xy=None):
        self.pattern_xy = pattern_xy
        self.shape, self.n2, self.n3, self.n_round = shape, n2, n3, n_round
        self.db, self.tie_d, self.cover, self.legs2, self.legs3 = db, tie_d, cover, legs2, legs3
        self.k, self.unit = k, unit
        self.problem = self._check()
        self._fit_labels()
        self.update()

    def _labels(self, width):
        """Wrap dimensions, joint information and warnings in their own measured rows."""
        circle = "d" in self.shape
        W = self.shape["d"] if circle else self.shape["b"]
        H = self.shape["d"] if circle else self.shape["h"]
        if circle:
            n_all = (self.n_round if self.pattern else 0) + len(self.free)
            txt = f"D {length_text(W * self.k, self.unit, True)} {self.unit},  {n_all} bars"
        else:
            txt = f"{length_text(W * self.k, self.unit, True)} (local 3) x " \
                  f"{length_text(H * self.k, self.unit, True)} (local 2) {self.unit},  " \
                  f"{(2 * self.n2 + 2 * self.n3 - 4 if self.pattern else 0) + len(self.free)} bars"
        font = self.font()
        font.setPointSizeF(max(7.0, font.pointSizeF() - 1))
        fm = QtGui.QFontMetrics(font)
        flags = QtCore.Qt.AlignCenter | QtCore.Qt.TextWordWrap
        bounds = QtCore.QRect(0, 0, width - 4, 10000)
        if any(fm.horizontalAdvance(word) > bounds.width()
               for line in (txt, self.marks_note, self.problem) for word in line.split()):
            flags |= QtCore.Qt.TextWrapAnywhere

        def height(line):
            return fm.boundingRect(bounds, int(flags), line).height() + 4 if line else 0
        return txt, font, flags, height(self.marks_note), height(txt), height(self.problem)

    def _fit_labels(self):
        if self.shape:
            *_, top, title, warning = self._labels(self.minimumWidth() - 8)
            self.setMinimumHeight(max(240, 156 + top + title + warning))

    def _check(self) -> str:
        if not self.shape:
            return ""
        if getattr(self, "free_problem", ""):
            return self.free_problem
        if not getattr(self, "pattern", True) or "outline" in self.shape:
            return ""
        rule = clear_rule("Column", self.agg)
        if "d" in self.shape:  # (the straight gap between neighbouring bars: as the model check)
            ok, gap, need = ring_fit(self.shape["d"], self.cover, self.tie_d, self.n_round, self.db, self.agg)
            return "" if ok else (f"{self.n_round} bars do not fit around (clear gap {_fmt(max(gap, 0) * 1000)} mm"
                                  f" < {_fmt(need * 1000)} mm, {rule})")
        for n, w, face in ((self.n2, self.shape["h"], "local 2 faces"), (self.n3, self.shape["b"], "local 3 faces")):
            ok, gap, need = bar_fit(w, self.cover, self.tie_d, n, self.db, "Column", self.agg)
            if not ok:
                return (f"{face}: {n} bars do not fit (clear gap {_fmt(max(gap, 0) * 1000)} mm < "
                        f"{_fmt(need * 1000)} mm, {rule})")
        if self.legs2 > self.n3 or self.legs3 > self.n2:
            return "more tie legs than bars on a face"
        for n, legs, axis in ((self.n3, self.legs2, "local 2"), (self.n2, self.legs3, "local 3")):
            if not _inner_symmetric(n, legs):
                return f"{legs} legs along {axis} not symmetric (no middle bar)"
        return ""

    def _steel(self, p, s, cx, cy, bg):
        """(2026-12-16) The steel of a composite section, on the concrete."""
        if self.shape.get("steel"):
            from .column_bar_editor import draw_steel
            draw_steel(p, self.shape["steel"], s, cx, cy, bg.lightness() < 128)

    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        fg, bg, concrete = self._colors()
        r = self.rect().adjusted(4, 4, -4, -4)
        p.fillRect(r, bg)
        if not self.shape:
            p.setPen(fg)
            p.drawText(r, QtCore.Qt.AlignCenter | QtCore.Qt.TextWordWrap,
                       "No rectangular or circular concrete column section to draw:\nchoose one in 'Section shown'")
            return
        c, td, db = self.cover, self.tie_d, self.db
        circle = "d" in self.shape
        W = self.shape["d"] if circle else self.shape["b"]
        H = self.shape["d"] if circle else self.shape["h"]
        txt, font, flags, note_h, title_h, problem_h = self._labels(r.width())
        drawing = r.adjusted(0, note_h + 6, 0, -title_h - problem_h - 8)
        s = min((drawing.width() - 64) / W, (drawing.height() - 12) / H)
        cx, cy = drawing.center().x() + 16, drawing.center().y()
        p.setPen(_pen(fg, 1.2))
        p.setBrush(concrete)
        tie_pen = _pen("#555" if bg.lightness() > 128 else "#bbb", max(1.0, td * s))
        bars = []
        if "outline" in self.shape:  # (2026-12-15: a Section Designer outline - by hand only)
            from .column_bar_editor import outline_path
            cx, cy = cx - self.shape.get("c3", 0.0) * s, cy + self.shape.get("c2", 0.0) * s  # (the centroid)
            p.drawPath(outline_path(self.shape, s, cx, cy))
            p.setBrush(QtCore.Qt.NoBrush)
        elif circle:
            p.drawEllipse(QtCore.QPointF(cx, cy), W * s / 2, W * s / 2)
            p.setBrush(QtCore.Qt.NoBrush)
            self._steel(p, s, cx, cy, bg)
            p.setPen(tie_pen)
            rt = (W / 2 - c - td / 2) * s
            p.drawEllipse(QtCore.QPointF(cx, cy), rt, rt)
            rb = W / 2 - c - td - db / 2
            for i in range(self.n_round if self.pattern else 0):
                a = 2 * math.pi * i / max(self.n_round, 1) - math.pi / 2
                bars.append((cx + rb * s * math.cos(a), cy + rb * s * math.sin(a)))
        else:
            b, h = W, H
            p.drawRect(QtCore.QRectF(cx - b * s / 2, cy - h * s / 2, b * s, h * s))
            p.setBrush(QtCore.Qt.NoBrush)
            self._steel(p, s, cx, cy, bg)
            p.setPen(tie_pen)
            rcol = _bend_px(db / 2 + td / 2, td, s)  # (bent round the corner bars)
            x_l, y_t = cx - (b / 2 - c - td / 2) * s, cy - (h / 2 - c - td / 2) * s
            p.drawRoundedRect(QtCore.QRectF(x_l, y_t, (b - 2 * c - td) * s, (h - 2 * c - td) * s), rcol, rcol)
            x0, y0 = b / 2 - c - td - db / 2, h / 2 - c - td - db / 2
            R, tail = (db / 2 + td / 2) * s, _tail_px(td, s)
            _hoop_hook(p, x_l + rcol, y_t + rcol, rcol, tail)
            valid = self.n2 >= 2 and self.n3 >= 2
            xs = [-x0 + 2 * x0 * i / (self.n3 - 1) for i in range(self.n3)] if valid else []
            ys = [-y0 + 2 * y0 * i / (self.n2 - 1) for i in range(self.n2)] if valid else []
            pts = set()
            for x in xs:
                pts |= {(round(x, 9), round(-y0, 9)), (round(x, 9), round(y0, 9))}
            for y in ys:
                pts |= {(round(-x0, 9), round(y, 9)), (round(x0, 9), round(y, 9))}
            bars = [(cx + x * s, cy + y * s) for x, y in sorted(pts)] if self.pattern else []
            # inner tie legs: crossties hooked 135 degrees around a bar on each face, placed
            # symmetrically (spread_legs) - on the pattern's bars only
            for i in (_inner(self.n3, self.legs2) if self.pattern and valid else []):  # legs across the depth, at bars along the width
                x = cx + xs[i] * s
                _crosstie(p, x, cy - y0 * s, x, cy + y0 * s, R, R, rcol, tail)
            for i in (_inner(self.n2, self.legs3) if self.pattern and valid else []):  # legs across the width
                y = cy + ys[i] * s
                _crosstie(p, cx - x0 * s, y, cx + x0 * s, y, R, R, rcol, tail)
        if not circle:  # the local axes: 2 up the depth, 3 across the width
            ax, ay = r.left() + 10, cy + H * s / 2 - 8
            p.setPen(_pen(fg, 1.2))
            p.drawLine(QtCore.QPointF(ax, ay), QtCore.QPointF(ax, ay - 30))
            p.drawLine(QtCore.QPointF(ax, ay), QtCore.QPointF(ax + 18, ay))
            p.drawText(QtCore.QPointF(ax - 4, ay - 34), "2")
            p.drawText(QtCore.QPointF(ax + 20, ay + 4), "3")
        p.setPen(_pen(fg, 0.8))
        p.setBrush(QtGui.QColor("#c0392b"))
        rad = max(2.0, db * s / 2)
        if self.pattern_xy is not None:
            # The tie bend can move a corner bar inward. Draw it at the
            # same coordinates as the 3-D bar and its joint ring.
            bars = [(cx + y3 * s, cy - y2 * s) for y2, y3 in self.pattern_xy] if self.pattern else []
        for x, y in bars:
            p.drawEllipse(QtCore.QPointF(x, y), rad, rad)
        if self.hand_ties:  # (ties drawn by hand, under the bars)
            p.setBrush(QtCore.Qt.NoBrush)
            p.setPen(tie_pen)
            draw_hand_ties(p, self.hand_ties, s, cx, cy, td, _tail_px(td, s))
            p.setPen(_pen(fg, 0.8))
        p.setBrush(QtGui.QColor("#e67e22"))  # (bars placed by hand: local 3 across, local 2 up)
        for y2, y3, d in self.free:
            r_ = max(2.0, d * s / 2)
            p.drawEllipse(QtCore.QPointF(cx + y3 * s, cy - y2 * s), r_, r_)
        p.setBrush(QtCore.Qt.NoBrush)
        free_radii = {(y2, y3): max(2., d * s / 2) for y2, y3, d in self.free}
        for y2, y3, kind in self.marks:  # (local 3 across, local 2 up)
            mx, my, mr = cx + y3 * s, cy - y2 * s, free_radii.get((y2, y3), rad) + 4.0
            p.setPen(_pen("#1e8449" if kind == "paired" else "#c0392b", 2.0))
            p.drawEllipse(QtCore.QPointF(mx, my), mr, mr)
            if kind != "paired":  # (not by colour alone: a cross on a bar with no partner)
                p.drawLine(QtCore.QPointF(mx - mr, my - mr), QtCore.QPointF(mx + mr, my + mr))
                p.drawLine(QtCore.QPointF(mx - mr, my + mr), QtCore.QPointF(mx + mr, my - mr))
        p.setPen(fg)
        p.setFont(font)
        if self.marks_note:
            p.drawText(QtCore.QRectF(r.left(), r.top(), r.width(), note_h), flags, self.marks_note)
        title_y = cy + H * s / 2 + 6
        p.drawText(QtCore.QRectF(r.left(), title_y, r.width(), title_h), flags, txt)
        if self.problem:
            p.setPen(_readable(QtGui.QColor("#c0392b"), bg))
            p.drawText(QtCore.QRectF(r.left(), title_y + title_h, r.width(), problem_h),
                       flags, self.problem)


def _inner(n_bars: int, legs: int) -> List[int]:
    """Indices of the middle bars that inner tie legs hold (legs - 2 of them), spread
    symmetrically (`spread_legs` on the bar indices)."""
    extra = max(0, min(legs, n_bars) - 2)
    if extra <= 0 or n_bars <= 2:
        return []
    idx, _sym = spread_legs([float(i) for i in range(1, n_bars - 1)], 0.0, float(n_bars - 1), extra)
    return [i + 1 for i in idx]


def _inner_symmetric(n_bars: int, legs: int) -> bool:
    extra = max(0, min(legs, n_bars) - 2)
    if extra <= 0 or n_bars <= 2:
        return True
    return spread_legs([float(i) for i in range(1, n_bars - 1)], 0.0, float(n_bars - 1), extra)[1]


def _tail_px(td: float, s: float) -> float:
    """A hook's straight end as drawn: short (4 tie diameters, at least 3 px) - it shows the hook
    without crowding the section."""
    return max(3.0, 4 * td * s)


def _bend_px(r0: float, td: float, s: float) -> float:
    """A tie's bend radius to its centre line (px): the bar it holds (``r0`` = db/2 + td/2) or the
    least bend - inside diameter 4 tie diameters (ACI 318-19 Table 25.3.2) - the larger."""
    return max(r0, 2.5 * td) * s


def _crosstie(p, ax, ay, bx, by, ra, rb, R, tail):
    """A single leg from bar A to bar B (bar centres, screen px), hooked 135 degrees around each:
    the bar inside the bend (``ra`` / ``rb``: its radius + half the tie's; ``R`` the bend's), the leg
    down the bars' side, the hook's end turned back into the core at 45 degrees (the pen as set)."""
    dx, dy = bx - ax, by - ay
    L = math.hypot(dx, dy)
    if L <= 0:
        return
    p.save()
    p.translate(ax, ay)
    p.rotate(math.degrees(math.atan2(-dx, dy)))  # (local y from A to B)
    ya, yb = R - ra, L - (R - rb)  # (the bends' centres: each bar against the inside of its bend)
    p.drawLine(QtCore.QPointF(-R, ya), QtCore.QPointF(-R, yb))
    k = 0.7071
    for yc, span, sgn in ((ya, -135, 1), (yb, 135, -1)):
        p.drawArc(QtCore.QRectF(-R, yc - R, 2 * R, 2 * R), 180 * 16, span * 16)
        ex, ey = R * k, yc - sgn * R * k
        p.drawLine(QtCore.QPointF(ex, ey), QtCore.QPointF(ex + tail * k, ey + sgn * tail * k))
    p.restore()


def _ccw_from_first(pts) -> list:
    """``pts`` going round counter-clockwise, still starting at its first point."""
    n = len(pts)
    area = sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n))
    return list(pts) if area > 0 else [pts[0]] + list(reversed(pts[1:]))


def _out_normal(a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    d = math.hypot(dx, dy) or 1.0
    return dy / d, -dx / d  # (outward for a counter-clockwise outline)


def _corner(pts, i: int, r: float, arc: int) -> List[tuple]:
    """The tie's centre line round bar ``i`` of a counter-clockwise outline: an arc where it turns
    outwards, a mitre where it turns in."""
    n = len(pts)
    q = pts[i]
    n1, n2 = _out_normal(pts[i - 1], q), _out_normal(q, pts[(i + 1) % n])
    a1, a2 = math.atan2(n1[1], n1[0]), math.atan2(n2[1], n2[0])
    sweep = (a2 - a1 + math.pi) % (2 * math.pi) - math.pi
    if sweep >= 0:
        return [(q[0] + r * math.cos(a1 + sweep * k / arc), q[1] + r * math.sin(a1 + sweep * k / arc))
                for k in range(arc + 1)]
    mx, my = n1[0] + n2[0], n1[1] + n2[1]
    f = r / max(1.0 + n1[0] * n2[0] + n1[1] * n2[1], 1e-6)
    return [(q[0] + mx * f, q[1] + my * f)]


def hoop_outline(pts, r: float, arc: int = 6) -> List[tuple]:
    """(2026-12-13) A tie round bars drawn by hand: the centre line of a tie wrapped round the bars
    at ``pts`` [(x, y)] (in order) at ``r`` (bar radius + half the tie's) - straight along the outer
    sides, round each bar where it turns outwards, a mitre where it turns in; closed.  Any unit."""
    if len(pts) < 3:
        return list(pts)
    pts = _ccw_from_first(pts)
    out = []
    for i in range(len(pts)):
        out += _corner(pts, i, r, arc)
    out.append(out[0])
    return out


def hoop_with_hooks(pts, r: float, ext: float, arc: int = 6):
    """The same tie with its two ends at the first bar, each bent 135 degrees round it and run on
    ``ext`` into the core (a standard tie hook, ACI 318-19 25.3.2): (points from the end of one
    hook round the bars to the end of the other, the number of points of the closing hook - the
    3-D tie lifts them by a tie diameter, the two ends side by side).  Closed with no hooks
    (:func:`hoop_outline`, 0) where the first bar is at a corner turning in."""
    if len(pts) < 3:
        return list(pts), 0
    pts = _ccw_from_first(pts)
    n = len(pts)
    q = pts[0]
    n1, n2 = _out_normal(pts[-1], q), _out_normal(q, pts[1])
    a1, a2 = math.atan2(n1[1], n1[0]), math.atan2(n2[1], n2[0])
    sweep = (a2 - a1 + math.pi) % (2 * math.pi) - math.pi
    if sweep < 0:
        return hoop_outline(pts, r, arc), 0
    turn = math.radians(135.0)
    b0 = a2 - max(turn, sweep)  # (the opening end: round the bar up to the side it leaves by)
    start = [(q[0] + r * math.cos(b0 + (a2 - b0) * k / arc), q[1] + r * math.sin(b0 + (a2 - b0) * k / arc))
             for k in range(arc + 1)]
    tail0 = (start[0][0] - math.sin(b0) * -ext, start[0][1] + math.cos(b0) * -ext)  # (back along the tangent)
    out = [tail0] + start
    for i in range(1, n):
        out += _corner(pts, i, r, arc)
    e1 = a1 + max(turn, sweep)  # (the closing end: on round the bar, then into the core)
    close = [(q[0] + r * math.cos(a1 + (e1 - a1) * k / arc), q[1] + r * math.sin(a1 + (e1 - a1) * k / arc))
             for k in range(arc + 1)]
    close.append((close[-1][0] - math.sin(e1) * ext, close[-1][1] + math.cos(e1) * ext))
    return out + close, len(close)


def draw_hand_ties(p, ties, s: float, cx: float, cy: float, td: float, tail: float):
    """Ties drawn by hand on a section drawn at scale ``s`` (px/m) about (cx, cy): ``ties``
    [(pts [(y2, y3)] m, closed, bar radii [m])], local 3 across, local 2 up (the pen as set)."""
    for pts, closed, radii in ties:
        if len(pts) < 2:
            continue
        px = [(cx + y3 * s, cy - y2 * s) for y2, y3 in pts]
        rr = [(rb + td / 2) * s for rb in radii]
        if closed and len(px) >= 3:
            out, _n = hoop_with_hooks(px, max(rr), tail)
            p.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(x, y) for x, y in out]))
        else:
            R = max(max(rr), 2.5 * td * s)
            _crosstie(p, px[0][0], px[0][1], px[1][0], px[1][1], rr[0], rr[1], R, tail)


def _hoop_hook(p, x, y, R, tail):
    """A closed hoop's two 135-degree hooks at its top-left corner (x, y: the centre of the corner's
    bend, px; R the bend's radius to the tie's centre line): the end along the top bent round the bar's far side, the
    end up the side bent over its top - each through 135 degrees, then straight on into the core
    at 45 degrees, the two ends side by side."""
    k = 0.7071
    rect = QtCore.QRectF(x - R, y - R, 2 * R, 2 * R)
    p.drawArc(rect, 90 * 16, 135 * 16)  # (the top end: over the left, down to 225 degrees)
    p.drawLine(QtCore.QPointF(x - R * k, y + R * k), QtCore.QPointF(x - R * k + tail * k, y + R * k + tail * k))
    p.drawArc(rect, 180 * 16, -135 * 16)  # (the side end: over the top, round to 45 degrees)
    p.drawLine(QtCore.QPointF(x + R * k, y - R * k), QtCore.QPointF(x + R * k + tail * k, y - R * k + tail * k))


# ---------------------------------------------------------------------------- elevation
def typical_line() -> BeamLine:
    """A line to draw when the mark is not assigned yet: three spans of 6 m and a 2 m
    cantilever on columns."""
    st = [0.0, 6.0, 12.0, 18.0, 20.0]
    sups = [Support("A", 0.0, "column", "end"), Support("B", 6.0, "column", "interior"),
            Support("C", 12.0, "column", "interior"), Support("D", 18.0, "column", "cant_supp")]
    segs = [Segment(0, 6, "span"), Segment(6, 12, "span"), Segment(12, 18, "span"), Segment(18, 20, "cantilever")]
    return BeamLine(frames=["1", "2", "3", "4"], points=["A", "B", "C", "D", "E"], stations=st, supports=sups,
                    segments=segs)


class BeamElevationView(_View):
    """The elevation of a beam line drawn to scale, as on the beam details of the drawings:
    each span at its real depth (tops level), the columns at their real width (with break
    lines), girders cut, the top and bottom bars of each part of the line with their hooks at
    the end supports, the stirrups at their spacing, a numbered cut mark in each part (the
    schedule columns), a chain of dimensions above for the parts and one below for the spans,
    and a scale bar.  The spans of the line with another tag (or none) are drawn grey with
    their tag.

    ``geom``: ``depths`` [(start, end, depth m)] along the line (or ``depth`` one depth),
    ``supports`` {station: (kind, width m, girder depth m)}, ``parts`` [(position, start, end,
    BeamZone or None, tag, this tag?[, section number, the position its section is drawn as])]
    (or ``zones`` {position: BeamZone}
    for one tag),
    ``span_tags`` [(start, end, tag, this tag?)], ``diam`` {bar size: diameter m}, ``cover``
    (m); the line's stations times ``to_m`` are metres.

    A long line keeps at least ``MIN_PX_PER_M`` (its width grows: shown in a scroll area)
    unless ``fit`` draws it whole in the width there is."""

    MIN_PX_PER_M = 55.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(260)
        self.setMaximumHeight(320)
        self.line: Optional[BeamLine] = None
        self.end_zone, self.support_zone = 0.25, 1.0 / 3.0
        self.kl, self.ul = 1.0, "m"  # line stations -> shown
        self.to_m = 1.0
        self.geom: dict = {}
        self.caption = ""
        self.fit = False
        self.min_px_per_m = self.MIN_PX_PER_M  # (None: the scale the height gives - the drawing fills it)
        self.x_map = (0.0, 1.0)  # (x of station 0, px per station: for an overview of the line)

    def set_data(self, line, end_zone, support_zone, kl, ul, caption="", geom=None, to_m=1.0):
        self.line, self.end_zone, self.support_zone = line, end_zone, support_zone
        self.kl, self.ul, self.caption = kl, ul, caption
        self.geom, self.to_m = geom or {}, to_m
        self.update()

    # --- geometry ----------------------------------------------------------------------
    def _depths(self):
        g = self.geom
        if g.get("depths"):
            return list(g["depths"])
        L = self.line.length if self.line is not None else 0.0
        return [(0.0, L, g.get("depth") or 0.5)]

    def _parts(self):
        g = self.geom
        if "parts" in g:
            return list(g["parts"])
        zinfo = g.get("zones", {})
        return [(pos, a, b, zinfo.get(pos), "", True) for pos, a, b in self.line.zones(self.end_zone, self.support_zone)]

    def _frame(self, height: float, rows=(1, 2)):
        """(rows top, beam-geometry top, room below, available height) for a widget ``height``
        with ``rows`` (label lines above the beam, below it)."""
        top = 2 + (14 if self.caption else 0)
        geo_top = top + 64 + 13 * (rows[0] - 1)
        below = 92 + 13 * (rows[1] - 2) + (20 if self.geom.get("stirrup_parts") else 0)
        return top, geo_top, below, (height - 2) - below - geo_top

    def _label_font(self):
        f = QtGui.QFont(self.font())
        f.setPointSizeF(max(7.0, f.pointSizeF() - 1))
        return f

    @staticmethod
    def _label_lines(fm, single: str, layers: List[str], w: float, limit: int) -> List[str]:
        """The label of a part ``w`` wide: on one line when it fits, else a line for each layer
        (at most ``limit``; a line still too long is cut with an ellipsis) - never left out."""
        if fm.horizontalAdvance(single) + 4 < w or len(layers) <= 1 and limit <= 1:
            lines = [single]
        else:
            lines = list(layers) or [single]
            if len(lines) > limit:
                lines = lines[:limit - 1] + [" / ".join(lines[limit - 1:])]
        return [fm.elidedText(t, QtCore.Qt.ElideRight, max(8, int(w - 2))) for t in lines]

    def _rows(self, width: float, height: float):
        """(label lines above the beam, below it) the parts need: 1 and 2 (bars, stirrups), more
        when a part is too narrow for its layers on one line."""
        if self.line is None or self.line.length <= 0:
            return (1, 2)
        s = min(self._scales(width, height))
        fm = QtGui.QFontMetrics(self._label_font())
        top, bot = 1, 2
        for part in self._parts():
            a, b, z, mine = part[1], part[2], part[3], part[5]
            if z is None or not mine:
                continue
            w = (b - a) * self.to_m * s
            if fm.horizontalAdvance(z.top_text() or "-") + 4 >= w:
                top = max(top, len(z.top_layers()) or 1)
            if fm.horizontalAdvance(z.bottom_text() or "-") + 4 >= w:
                bot = max(bot, (len(z.bottom_layers()) or 1) + 1)
        return (min(top, 4), min(bot, 5))

    def _scales(self, width: float, height: float, rows=(1, 2)):
        """(scale fitting the width, scale fitting the height) in px per metre."""
        ln = self.line
        Lm = ln.length * self.to_m
        hmax = max(d for _, _, d in self._depths())
        stub = max(0.25, 0.4 * hmax)
        half_w = max((w for _, w, _ in self.geom.get("supports", {}).values()), default=0.0) / 2
        _, _, _, avail_h = self._frame(height, rows)
        return (width - 4 - 70) / (Lm + 2 * half_w), avail_h / (hmax + 2 * stub)

    def content_width(self, viewport_w: int, height: int) -> int:
        """The width to draw at in a viewport ``viewport_w`` wide: the viewport, or more for a
        long line (at least MIN_PX_PER_M) unless ``fit``."""
        if self.fit or self.line is None or self.line.length <= 0:
            return viewport_w
        s_w, s_h = self._scales(viewport_w, height)
        want = s_h if self.min_px_per_m is None else min(s_h, self.min_px_per_m)
        if s_w >= 0.85 * want:  # (nearly fits: no scrolling for a little)
            return viewport_w
        ln = self.line
        half_w = max((w for _, w, _ in self.geom.get("supports", {}).values()), default=0.0) / 2
        return int((ln.length * self.to_m + 2 * half_w) * want + 70 + 4 + 1)

    @staticmethod
    def _chain(p, X, y, stations, texts, color, above=True):
        """A chain of dimensions at height ``y``: ticks at ``stations``, a text over each part."""
        p.setPen(_pen(color, 0.8))
        p.drawLine(QtCore.QPointF(X(stations[0]) - 6, y), QtCore.QPointF(X(stations[-1]) + 6, y))
        for st in stations:
            x = X(st)
            p.drawLine(QtCore.QPointF(x - 3.5, y + 3.5), QtCore.QPointF(x + 3.5, y - 3.5))
            p.drawLine(QtCore.QPointF(x, y - 6), QtCore.QPointF(x, y + 6))
        fm = p.fontMetrics()
        for (a, b), t in zip(zip(stations, stations[1:]), texts):
            w = X(b) - X(a)
            if fm.horizontalAdvance(t) + 4 > w:
                continue  # (no room: the ticks still show the part)
            p.drawText(QtCore.QRectF(X(a), y - 17 if above else y + 3, w, 14), QtCore.Qt.AlignCenter, t)

    @staticmethod
    def _nice(v: float) -> float:
        """A round length (1, 2, 5 x 10^n) not above ``v``."""
        if v <= 0:
            return 0.0
        e = 10 ** math.floor(math.log10(v))
        for k in (5, 2, 1):
            if k * e <= v:
                return k * e
        return e

    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        fg, bg, concrete = self._colors()
        dark = bg.lightness() < 128
        dim = QtGui.QColor(fg)
        dim.setAlpha(185)
        grey = QtGui.QColor(fg)
        grey.setAlpha(95)
        r = self.rect().adjusted(2, 2, -2, -2)
        p.fillRect(r, bg)
        f = p.font()
        f.setPointSizeF(max(7.0, f.pointSizeF() - 1))
        p.setFont(f)
        fm = p.fontMetrics()
        ln = self.line
        if ln is None or ln.length <= 0:
            p.setPen(fg)
            p.drawText(r, QtCore.Qt.AlignCenter, "No beam line to draw")
            return
        g = self.geom
        tm = self.to_m
        Lm = ln.length * tm
        depths = self._depths()
        hmax = max(d for _, _, d in depths)
        cover = g.get("cover", 0.03)
        diam = g.get("diam", {})
        sups = g.get("supports", {})
        parts = self._parts()
        span_tags = g.get("span_tags", [])

        def depth_at(st):
            for a, b, d in depths:
                if a - 1e-9 <= st <= b + 1e-9:
                    return d
            return hmax

        def pieces(a, b):  # the depth pieces of the stretch a..b
            out = []
            for da, db_, d in depths:
                lo, hi = max(a, da), min(b, db_)
                if hi > lo + 1e-12:
                    out.append((lo, hi, d))
            return out or [(a, b, hmax)]
        stub = max(0.25, 0.4 * hmax)  # column length drawn above and below the beam
        rows = self._rows(self.width(), self.height())
        top, geo_top, geo_bottom_room, avail_h = self._frame(self.height(), rows)
        top += r.top() - 2
        geo_top += r.top() - 2
        if self.caption:
            p.setPen(dim)
            p.drawText(QtCore.QRectF(r.left() + 6, top - 14, r.width() - 12, 14), QtCore.Qt.AlignLeft, self.caption)
        y_dim1, y_mark = top + 18, top + 40
        half_w = max((w for _, w, _ in sups.values()), default=0.0) / 2
        s_w, s_h = self._scales(self.width(), self.height(), rows)
        s = min(s_w, s_h)
        draw_w = (Lm + 2 * half_w) * s
        x0 = r.left() + (r.width() - draw_w) / 2 + half_w * s
        spare = avail_h - (hmax + 2 * stub) * s
        if spare > 0:  # the whole drawing centred in the height left over
            shift = spare / 2
            y_dim1, y_mark, geo_top = y_dim1 + shift, y_mark + shift, geo_top + shift

        def X(st):  # station (line units) -> x
            return x0 + st * tm * s
        self.x_map = (x0, tm * s)
        yb0 = geo_top + stub * s  # beam top (level for every span)
        yB = yb0 + hmax * s  # under the deepest span

        def Y1(st):  # beam bottom at a station
            return yb0 + depth_at(st) * s
        # concrete: the beam (each piece at its depth) and the columns as one outline; girders cut
        body = QtGui.QPainterPath()
        for a, b, d in depths:
            piece = QtGui.QPainterPath()
            piece.addRect(QtCore.QRectF(X(a), yb0, (b - a) * tm * s, d * s))
            body = body.united(piece)
        breaks = []
        for st, (kind, w, gd) in sups.items():
            x = X(st)
            if kind in ("column", "wall"):
                col = QtGui.QPainterPath()
                col.addRect(QtCore.QRectF(x - w * s / 2, yb0 - stub * s, w * s, (hmax + 2 * stub) * s))
                body = body.united(col)
                breaks.append((x, w * s))
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(concrete)
        p.drawPath(body)
        p.setBrush(QtCore.Qt.NoBrush)
        p.setPen(_pen(fg, 1.3))
        p.drawPath(body)
        p.setPen(_pen(bg, 3.0))
        for x, w in breaks:  # break lines across the column ends (the column goes on)
            for y in (yb0 - stub * s, yB + stub * s):
                p.drawLine(QtCore.QPointF(x - w / 2 + 1, y), QtCore.QPointF(x + w / 2 - 1, y))
        p.setPen(_pen(fg, 1.0))
        for x, w in breaks:
            for y in (yb0 - stub * s, yB + stub * s):
                z = QtGui.QPolygonF([QtCore.QPointF(x - w / 2 - 5, y), QtCore.QPointF(x - 3, y),
                                     QtCore.QPointF(x - 1, y - 4), QtCore.QPointF(x + 1, y + 4),
                                     QtCore.QPointF(x + 3, y), QtCore.QPointF(x + w / 2 + 5, y)])
                p.drawPolyline(z)
        for st, (kind, w, gd) in sups.items():
            x = X(st)
            if kind == "beam":  # a girder carrying the line, cut: hatched
                rc = QtCore.QRectF(x - w * s / 2, yb0, w * s, max(gd, depth_at(st)) * s)
                p.setBrush(QtGui.QBrush(dim, QtCore.Qt.BDiagPattern))
                p.setPen(_pen(fg, 1.2))
                p.drawRect(rc)
                p.setBrush(QtCore.Qt.NoBrush)
            elif kind == "restraint":
                yy = Y1(st)
                p.setPen(_pen(fg, 1.2))
                p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(x, yy), QtCore.QPointF(x - 9, yy + 14),
                                               QtCore.QPointF(x + 9, yy + 14)]))
        # stirrups: along each span from 50 mm off a support's face (as the typical details) to
        # 50 mm off the other, each step the spacing of the part it starts in - so no gap is
        # wider than the spacing where it lies, at the junction of two parts too; the last one
        # 50 mm off the face (a closer gap where the length does not divide)
        covers = g.get("covers") or [cover] * len(parts)
        # (the stirrups by their own zones when given - apart from the bars' reaches)
        sparts = g.get("stirrup_parts") or parts
        scovers = g.get("stirrup_covers") or covers
        sup_spans = [(X(st) - w * s / 2, X(st) + w * s / 2) for st, (k, w, _) in sups.items() if k != "restraint"]
        tie_col = QtGui.QColor("#9aa3ab" if dark else "#7f8790")
        self.stirrup_xs = []  # (station of each stirrup drawn, line units: for checks)
        for g_ in ln.segments:
            sa, sb = sups.get(round(g_.start, 9)), sups.get(round(g_.end, 9))
            lo = g_.start + ((sa[1] / 2 + 0.05) / tm if sa is not None and sa[0] != "restraint" else 0.05 / tm)
            hi = g_.end - ((sb[1] / 2 + 0.05) / tm if sb is not None and sb[0] != "restraint" else 0.05 / tm)
            mine_parts = [(i, pt) for i, pt in enumerate(sparts) if pt[1] < g_.end - 1e-9 and pt[2] > g_.start + 1e-9]

            def part_at(st):
                for i, pt in mine_parts:
                    if pt[1] - 1e-9 <= st <= pt[2] + 1e-9:
                        return i, pt
                return None, None
            st = lo
            xs_ = []
            while st <= hi + 1e-9:
                i, pt = part_at(st)
                z = pt[3] if pt is not None else None
                if z is None or not z.stirrup_size or z.stirrup_spacing <= 0:
                    # (no stirrups here: on to the next part)
                    nxt = min([q_[1][1] for q_ in mine_parts if q_[1][1] > st + 1e-9] or [hi + 1])
                    st = nxt
                    continue
                xs_.append((st, i))
                st += z.stirrup_spacing
            if xs_ and hi - xs_[-1][0] > 1e-6:
                i, pt = part_at(hi)
                if pt is not None and pt[3] is not None and pt[3].stirrup_size and pt[3].stirrup_spacing > 0:
                    xs_.append((hi, i))  # (the last one 50 mm off the face)
            for st, i in xs_:
                z, mine = sparts[i][3], sparts[i][5]
                dt = diam.get(z.stirrup_size, 0.009)
                xx = X(st)
                if z.stirrup_spacing * tm * s < 2.5 and xs_ and (st, i) not in (xs_[0], xs_[-1]):
                    continue  # (closer than the screen can show)
                self.stirrup_xs.append(st)
                cv = scovers[i]
                if any(lo_ + 0.5 < xx < hi_ - 0.5 for lo_, hi_ in sup_spans):
                    continue
                p.setPen(_pen(tie_col if mine else grey, max(0.7, dt * s)))
                p.drawLine(QtCore.QPointF(xx, yb0 + (cv + dt / 2) * s),
                           QtCore.QPointF(xx, Y1(st) - (cv + dt / 2) * s))
        # bars: top and bottom of each part (1st layers), hooked down / up at the end supports
        bar_col = QtGui.QColor("#e74c3c" if dark else "#c0392b")
        bar_other = QtGui.QColor(bar_col)  # (the bars of another tag: faded)
        bar_other.setAlpha(80)
        end_sup = {round(sp.station, 9) for sp in ln.supports if sp.position == "end"}
        # as drawn in beam details: each layer at its own depth (the 1st at the cover, the next a
        # clear gap max(db, 25 mm) further in); the 1st layer's first group (the corner bars, the
        # same along the set) on the line, its further groups as a second line just inside it
        # over their part; every line hooked at an end support
        def bar_line(a_, b_, depth_off, top_side, db, col, inset_px=0.0, cover=cover):
            for pa, pb, d in (pieces(a_, b_) if not top_side else [(a_, b_, None)]):
                y = (yb0 + depth_off * s + inset_px) if top_side else (yb0 + d * s - depth_off * s - inset_px)
                xa, xb = X(pa), X(pb)
                p.setPen(_pen(col, max(1.4, db * s)))
                for st, sign in ((pa, -1), (pb, 1)):
                    at_end = abs(st) < 1e-9 or abs(st - ln.length) < 1e-9  # (an end support at a line end)
                    if round(st, 9) in end_sup and at_end:
                        kind, w, _ = sups.get(round(st, 9), ("column", 0.3, 0.0))
                        if kind in ("column", "wall"):
                            xe = X(st) + sign * (w / 2 - cover) * s - sign * inset_px
                            hook = 12 * db * s
                            p.drawLine(QtCore.QPointF(xe, y), QtCore.QPointF(xe, y + (hook if top_side else -hook)))
                            if sign < 0:
                                xa = xe
                            else:
                                xb = xe
                p.drawLine(QtCore.QPointF(xa, y), QtCore.QPointF(xb, y))
                if inset_px:  # (the ends of bars that stop in the span: short ticks)
                    for xx in (xa, xb):
                        p.drawLine(QtCore.QPointF(xx, y - 2.5), QtCore.QPointF(xx, y + 2.5))
        self.bar_offsets = []  # (part index, top?, layer, depth of the axis from the face m: for checks)
        for pi, (pos, a, b, z, _tag, mine, *num) in enumerate(parts):
            if z is None:
                continue
            col = bar_col if mine else bar_other
            dt = diam.get(z.stirrup_size, 0.009)
            cv = covers[pi]  # (the part's own set's cover)
            for layers, top_side in ((z.top_layers(), True), (z.bottom_layers(), False)):
                reach = cv + dt
                last = 0.0
                for li, layer in enumerate(layers):
                    gs = layer.groups()
                    if not gs:
                        continue
                    dmax = max(diam.get(sz, 0.016) for _n, sz in gs)
                    if last:  # (the gap between layers: the one the depth check uses)
                        reach += layer_gap(last, dmax)
                    off = reach + dmax / 2
                    reach += dmax
                    last = dmax
                    self.bar_offsets.append((pi, top_side, li, off))
                    if li == 0:
                        bar_line(a, b, off, top_side, diam.get(gs[0][1], 0.016), col, cover=cv)
                        if len(gs) > 1:  # (the bars beside the corners: a line just inside)
                            bar_line(a, b, off, top_side, max(diam.get(sz, 0.016) for _n, sz in gs[1:]), col,
                                     inset_px=max(3.0, 0.5 * dmax * s + 2), cover=cv)
                    else:
                        bar_line(a, b, off, top_side, dmax, col, cover=cv)
        # labels of each part of this tag: top bars above the beam, bottom bars and stirrups below
        for pos, a, b, z, _tag, mine, *num in parts:
            w = X(b) - X(a)
            if z is None or not mine:
                continue
            col = QtGui.QColor(POSITION_COLORS[num[1] if len(num) > 1 else pos])  # (its section's colour)
            p.setPen(col)
            # (a part too narrow for its layers on one line: a line each; never left out)
            tops = self._label_lines(fm, z.top_text() or "-", [b_.text() for b_ in z.top_layers()], w, rows[0])
            for k, t in enumerate(tops):
                p.drawText(QtCore.QRectF(X(a), y_mark + 11 + 13 * k, w, 13), QtCore.Qt.AlignCenter, t)
            lines = self._label_lines(fm, z.bottom_text() or "-", [b_.text() for b_ in z.bottom_layers()], w,
                                      rows[1] - 1)
            if z.stirrup_size and not g.get("stirrup_parts"):
                legs = f"{z.stirrup_legs}L-" if z.stirrup_legs and z.stirrup_legs != 2 else ""
                lines += self._label_lines(fm, f"{legs}{z.stirrup_size}@{_fmt(z.stirrup_spacing * tm * 1000)}", [],
                                           w, 1)
            for k, t in enumerate(lines):
                p.drawText(QtCore.QRectF(X(a), yB + stub * s + 4 + 13 * k, w, 13), QtCore.Qt.AlignCenter, t)
        if g.get("stirrup_parts"):  # (the stirrups' own zones: their label in the last row)
            for pos, a, b, z, _tag, mine, *num in sparts:
                if z is None or not mine or not z.stirrup_size:
                    continue
                w = X(b) - X(a)
                col = QtGui.QColor(POSITION_COLORS[num[1] if len(num) > 1 else pos])
                p.setPen(col)
                legs = f"{z.stirrup_legs}L-" if z.stirrup_legs and z.stirrup_legs != 2 else ""
                t = self._label_lines(fm, f"{legs}{z.stirrup_size}@{_fmt(z.stirrup_spacing * tm * 1000)}", [], w, 1)[0]
                p.drawText(QtCore.QRectF(X(a), yB + stub * s + 4 + 13 * (rows[1] - 1), w, 13),
                           QtCore.Qt.AlignCenter, t)
        # cut marks of this tag: a numbered diamond over a dashed cut line
        for pos, a, b, z, _tag, mine, *num in parts:
            if not mine:
                continue
            xm = X((a + b) / 2)
            col = QtGui.QColor(POSITION_COLORS[num[1] if len(num) > 1 else pos])  # (its section's colour)
            p.setPen(_pen(col, 0.9, QtCore.Qt.DashLine))
            p.drawLine(QtCore.QPointF(xm, y_mark + 25 + 13 * (rows[0] - 1)), QtCore.QPointF(xm, Y1((a + b) / 2) + 4))
            p.setPen(_pen(col, 1.3))
            p.setBrush(QtGui.QColor(bg))
            p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(xm, y_mark - 9), QtCore.QPointF(xm + 9, y_mark),
                                           QtCore.QPointF(xm, y_mark + 9), QtCore.QPointF(xm - 9, y_mark)]))
            p.setBrush(QtCore.Qt.NoBrush)
            p.drawText(QtCore.QRectF(xm - 9, y_mark - 9, 18, 18), QtCore.Qt.AlignCenter,
                       str(num[0] if num else POSITION_NUMBER[pos]))
        # the spans with another tag (or none): their tag in a box over them
        for a, b, tag, mine in span_tags:
            if mine:
                continue
            w = X(b) - X(a)
            t = str(tag) if tag else "N.A (to be designed)"
            if fm.horizontalAdvance(t) + 14 > w:
                t = tag or "-"
            bw = min(w - 4, fm.horizontalAdvance(t) + 12)
            if bw <= 8:
                continue
            rc = QtCore.QRectF(X((a + b) / 2) - bw / 2, y_mark - 9, bw, 18)
            p.setPen(_pen(dim, 1.0, QtCore.Qt.DashLine))
            p.drawRoundedRect(rc, 4, 4)
            p.setPen(dim)
            p.drawText(rc, QtCore.Qt.AlignCenter, t)
        # dimensions: the parts above, the spans (centre to centre of supports) below
        bounds = sorted({round(a, 9) for _, a, *_ in parts} | {round(b, 9) for _, _, b, *_ in parts})
        if len(bounds) > 1:
            self._chain(p, X, y_dim1, bounds, [length_text((b - a) * self.kl, self.ul) for a, b in zip(bounds, bounds[1:])], dim)
        y_dim2 = yB + stub * s + 34 + 13 * (rows[1] - 2)
        sb = sorted({round(g_.start, 9) for g_ in ln.segments} | {round(g_.end, 9) for g_ in ln.segments})
        texts = []
        for a, b in zip(sb, sb[1:]):
            seg = next((g_ for g_ in ln.segments if abs(g_.start - a) < 1e-9), None)
            texts.append(("cantilever " if seg is not None and seg.kind == "cantilever" else "L = ")
                         + length_text((b - a) * self.kl, self.ul))
        if len(sb) > 1:
            self._chain(p, X, y_dim2, sb, texts, dim, above=False)
        y_last = y_dim2
        if g.get("stirrup_parts"):  # (the stirrup zones: a chain of their own under the spans)
            mp = [pt for pt in sparts if pt[5]]
            sbounds = sorted({round(pt[1], 9) for pt in mp} | {round(pt[2], 9) for pt in mp})
            if len(sbounds) > 1:
                y_last = y_dim2 + 20
                self._chain(p, X, y_last, sbounds, [length_text((b - a) * self.kl, self.ul) for a, b in zip(sbounds, sbounds[1:])],
                            QtGui.QColor(tie_col), above=False)
        # legend and a scale bar (the drawing is to scale in both directions)
        y_leg = min(r.bottom() - 14, y_last + 22)
        legend = f"[{self.ul}]"
        p.setPen(dim)
        p.drawText(QtCore.QRectF(r.left() + 6, y_leg, r.width() - 12, 14), QtCore.Qt.AlignLeft, legend)
        px_per_unit = tm * s / self.kl if self.kl else 0.0  # px per shown length unit
        bar_m = self._nice(110.0 / px_per_unit) if px_per_unit > 0 else 0.0
        if bar_m > 0:
            xs = r.left() + 6 + fm.horizontalAdvance(legend) + 24
            L_px = bar_m * px_per_unit
            if xs + L_px + 60 < r.right():
                yy = y_leg + 7
                p.setPen(_pen(dim, 1.0))
                half = L_px / 2
                p.fillRect(QtCore.QRectF(xs, yy - 2, half, 4), dim)
                p.drawRect(QtCore.QRectF(xs, yy - 2, L_px, 4))
                lab = f"{_fmt(bar_m)} {self.ul}"
                p.drawText(QtCore.QRectF(xs + L_px + 6, y_leg, 60, 14), QtCore.Qt.AlignLeft, lab)


# ------------------------------------------------------------------------ column stack
# a colour for each rebar set of a stack, in turn (the storeys of one set the same colour)
STACK_COLORS = ("#2471a3", "#c0392b", "#1e8449", "#7d3c98", "#d35400", "#117a65", "#a04000", "#2e4053")


class ColumnStackView(_View):
    """A column stack from its base to its top, as in a column schedule: each storey's column
    at its own width (the widths to one scale, the heights to another), the floor levels with
    their storey names, the bars of each storey running on through the floor above (a lap)
    and the ties at their spacing (closer at the ends); beside each storey its section, rebar
    set (tag), bars and ties.  The storeys of the rebar set being edited are drawn strong,
    the others faded; a click picks a storey (``picked``)."""

    picked = QtCore.Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(330)
        self.storeys: List[dict] = []  # bottom up: frame, story, z0, z1, width (m), section, set, label,
        #                                bars, ties, mine, color, db, cover, tie spacing (m), end spacing, end length
        self.current = -1
        self.unit = "m"
        self.k = 1.0  # m -> shown levels
        self.problems: Dict[str, List[str]] = {}  # frame -> spots ("bottom" | "top" | "mid" | "all")
        self.setMouseTracking(False)

    def set_problems(self, problems: Dict[str, List[str]]):
        """(2026-12-11) The storeys a check found wrong: a red ring at each spot."""
        self.problems = {k: list(v) for k, v in problems.items() if v}
        self.update()

    def set_data(self, storeys: List[dict], current: int = -1, unit: str = "m", k: float = 1.0):
        self.storeys, self.current, self.unit, self.k = storeys, current, unit, k
        self.setMinimumHeight(max(260, 34 + 92 * len(storeys)))
        # (2026-12-15) wide enough for every storey's lines - none cut off at the right
        self.setMinimumWidth(self.needed_width())
        self.update()

    @staticmethod
    def label_lines(s: dict) -> List[tuple]:
        """[(text, bold)] beside a storey: storey and section, tag, bars, ties."""
        return [(f"{s.get('title') or s['story'] or s['frame']}  ·  {s['section']}", True),
                ((f"{s['set']}" + (f"  ·  {s['label']}" if s["label"] else "")) if s["set"]
                 else "N.A (to be designed)", False),
                (s["bars"], False), (s["ties"], False)]

    def _labels_x(self) -> float:
        """x of the labels from the left of the view (as :meth:`paintEvent` places them)."""
        wmax = max((s["width"] for s in self.storeys), default=0.4) or 0.4
        return 6 + 120 + (wmax * 70.0 / wmax) / 2 + 14

    def needed_width(self) -> int:
        """(2026-12-15) The width that shows every storey's lines whole: a line with commas may
        go on at its commas (as drawn), no line is cut."""
        if not self.storeys:
            return 330
        fm = self.fontMetrics()
        bold = QtGui.QFont(self.font())
        bold.setBold(True)
        fb = QtGui.QFontMetrics(bold)
        need = 0
        for s in self.storeys:
            for t, b in self.label_lines(s):
                if not t:
                    continue
                parts = [t] if b or ", " not in t else t.split(", ")
                need = max(need, max((fb if b else fm).horizontalAdvance(x) for x in parts))
        return max(330, int(math.ceil(self._labels_x() + need + 12)))

    def _layout(self):
        """(y of each level bottom up, px per m of width, x of the column axis)."""
        r = self.rect().adjusted(6, 14, -6, -30)
        if not self.storeys:
            return [], 1.0, r.left()
        z0, z1 = self.storeys[0]["z0"], self.storeys[-1]["z1"]
        H = max(z1 - z0, 1e-6)
        # each storey at least 80 px; the rest by height
        n = len(self.storeys)
        free = max(r.height() - 80 * n, 0)
        ys = [float(r.bottom())]
        for s in self.storeys:
            ys.append(ys[-1] - 80 - free * (s["z1"] - s["z0"]) / H)
        wmax = max((s["width"] for s in self.storeys), default=0.4) or 0.4
        sx = 70.0 / wmax
        return ys, sx, r.left() + 120

    def storey_at(self, y: float) -> int:
        ys, _sx, _x = self._layout()
        for i in range(len(self.storeys)):
            if ys[i + 1] <= y <= ys[i]:
                return i
        return -1

    def mousePressEvent(self, ev):
        i = self.storey_at(ev.position().y())
        if i >= 0:
            self.picked.emit(i)
        super().mousePressEvent(ev)

    def event(self, ev):
        if ev.type() == QtCore.QEvent.ToolTip:
            i = self.storey_at(ev.pos().y())
            if 0 <= i < len(self.storeys):
                s = self.storeys[i]
                QtWidgets.QToolTip.showText(ev.globalPos(), f"{s['story'] or '-'}: frame {s['frame']}", self)
            else:
                QtWidgets.QToolTip.hideText()
            return True
        return super().event(ev)

    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        fg, bg, concrete = self._colors()
        r = self.rect()
        p.fillRect(r, bg)
        if not self.storeys:
            p.setPen(fg)
            p.drawText(r.adjusted(8, 8, -8, -8), QtCore.Qt.AlignCenter | QtCore.Qt.TextWordWrap,
                       "This rebar set has no column yet: assign it to columns to see their stack")
            p.end()
            return
        ys, sx, xc = self._layout()
        fm = p.fontMetrics()
        dim = QtGui.QColor(fg)
        dim.setAlpha(120)
        # the picked storey's band
        selected_bg = bg
        if 0 <= self.current < len(self.storeys):
            band = QtGui.QColor(self.palette().color(QtGui.QPalette.Highlight))
            band.setAlpha(45)
            selected_bg = _overlay(band, bg)
            p.fillRect(QtCore.QRectF(r.left(), ys[self.current + 1], r.width(), ys[self.current] - ys[self.current + 1]),
                       band)
        # the ground at the base
        p.setPen(_pen(fg, 1.0))
        yb = ys[0]
        p.drawLine(QtCore.QPointF(xc - 60, yb), QtCore.QPointF(xc + 60, yb))
        for i in range(12):
            x = xc - 60 + i * 10
            p.drawLine(QtCore.QPointF(x, yb + 8), QtCore.QPointF(x + 8, yb))
        wmax_px = max(s["width"] for s in self.storeys) * sx
        for i, s in enumerate(self.storeys):
            ya, yb_ = ys[i], ys[i + 1]  # bottom, top (px)
            w = s["width"] * sx
            col = QtGui.QColor(s["color"])
            alpha = 255 if s["mine"] else 110
            fill = QtGui.QColor(concrete)
            fill.setAlpha(255 if s["mine"] else 150)
            rect = QtCore.QRectF(xc - w / 2, yb_, w, ya - yb_)
            p.fillRect(rect, fill)
            edge = QtGui.QColor(fg)
            edge.setAlpha(alpha)
            p.setPen(_pen(edge, 1.0))
            p.drawLine(rect.topLeft(), rect.bottomLeft())
            p.drawLine(rect.topRight(), rect.bottomRight())
            # the bars: inside each face at the cover, on through the floor above (a lap)
            backdrop = selected_bg if i == self.current else bg
            col.setAlpha(alpha)
            ink = _readable(col, backdrop)
            title_ink = _readable(fg if s["mine"] else dim, backdrop)
            c = _readable(col, _overlay(fill, backdrop), minimum=3.0)
            off = min((s["cover"] + s.get("tie_d", 0.0) + s["db"] / 2) * sx, w / 3)  # (to the bar's axis)
            lap = 0.0 if i == len(self.storeys) - 1 else min(18.0, (ys[i + 1] - ys[i + 2]) * 0.25)
            up = self.storeys[i + 1] if i + 1 < len(self.storeys) else None
            if s["bars"]:
                p.setPen(_pen(c, 2.0))
                # where the column above is smaller (ACI 318-19 10.7.4): a face set back less than
                # 75 mm - the bars bent over at 1 in 6 below the floor into the column above; 75 mm
                # or more - the bars stop at the floor (hooked in) and separate dowels lap with
                # those above.  Where the column above is larger: dowels for its bars.
                setback = (s["width"] - up["width"]) / 2 if up is not None else 0.0
                pxm_v = (ya - yb_) / max(s["z1"] - s["z0"], 1e-9)
                for side, x in ((-1, xc - w / 2 + off), (1, xc + w / 2 - off)):
                    if up is None or abs(setback) < 1e-6:
                        p.drawLine(QtCore.QPointF(x, ya), QtCore.QPointF(x, yb_ - lap))
                    elif 0 < setback < 0.075 - 1e-9:  # (offset bent)
                        dx = setback * sx
                        rise = min(6 * setback * pxm_v, (ya - yb_) * 0.45)
                        xu = x - side * dx
                        p.drawLine(QtCore.QPointF(x, ya), QtCore.QPointF(x, yb_ + rise))
                        p.drawLine(QtCore.QPointF(x, yb_ + rise), QtCore.QPointF(xu, yb_))
                        p.drawLine(QtCore.QPointF(xu, yb_), QtCore.QPointF(xu, yb_ - lap))
                    else:  # (stops at the floor, hooked in; separate dowels)
                        p.drawLine(QtCore.QPointF(x, ya), QtCore.QPointF(x, yb_ + 2))
                        p.drawLine(QtCore.QPointF(x, yb_ + 2), QtCore.QPointF(x - side * min(10.0, w / 4), yb_ + 2))
                        xu = xc + side * (up["width"] * sx / 2 - min((up["cover"] + up.get("tie_d", 0.0) +
                                                                       up["db"] / 2) * sx, up["width"] * sx / 3))
                        dl = QtGui.QColor(c)
                        dl.setAlpha(min(255, c.alpha()))
                        p.setPen(_pen(dl, 1.6, QtCore.Qt.DashLine))
                        p.drawLine(QtCore.QPointF(xu, yb_ + lap * 1.6), QtCore.QPointF(xu, yb_ - lap))
                        p.setPen(_pen(c, 2.0))
                # the ties: at their spacing, closer over the ends (thinned to stay legible)
                p.setPen(_pen(c, 0.8))
                hgt = s["z1"] - s["z0"]
                pxm = (ya - yb_) / max(hgt, 1e-9)
                stations = []
                sp, se, le = s["tie_sp"], s["tie_sp_end"], s["end_len"]
                lt = s.get("end_len_top", le)  # (the closer ties at the top: their own length)
                if sp > 0:
                    z = 0.05
                    while z < hgt - 1e-9:
                        near_end = se > 0 and (z < le or z > hgt - lt)
                        stations.append(z)
                        z += se if near_end else sp
                step = max(1, math.ceil(len(stations) / max((ya - yb_) / 4.0, 1)))
                for z in stations[::step]:
                    y = ya - z * pxm
                    p.drawLine(QtCore.QPointF(xc - w / 2 + off - 2, y), QtCore.QPointF(xc + w / 2 - off + 2, y))
                if se > 0:  # (the closer zones' lengths: a dimension beside each end)
                    xd = xc + w / 2 + 6  # (right of the column: the levels are written on the left)
                    p.setPen(_pen(ink, 0.9))
                    for y0, y1, ln in ((ya, ya - le * pxm, le), (yb_ + lt * pxm, yb_, lt)):
                        p.drawLine(QtCore.QPointF(xd, y0), QtCore.QPointF(xd, y1))
                        for yy in (y0, y1):
                            p.drawLine(QtCore.QPointF(xd - 3, yy), QtCore.QPointF(xd + 3, yy))
                        t = length_text(ln * self.k, self.unit)
                        tw = fm.horizontalAdvance(t)
                        p.drawText(QtCore.QRectF(xd + 5, (y0 + y1) / 2 - 7, tw + 2, 14),
                                   QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter, t)
            else:
                p.setPen(_pen(dim, 1.0, QtCore.Qt.DashLine))
                p.drawLine(QtCore.QPointF(xc, ya), QtCore.QPointF(xc, yb_))
            # the labels beside the storey
            x0 = xc + wmax_px / 2 + 14
            # (2026-12-11: by storey - the frame's name only in the tooltip, it read as a tag)
            lines = self.label_lines(s)
            # a line too long for its room goes on at its commas ("ties RB9 @ 0.10 m" / "ends @
            # 0.075 m") rather than being cut with "..." (13 Dec 2026)
            room = int(r.right() - x0 - 4)
            fitted = []
            for t, bold in lines:
                if t and not bold and ", " in t and fm.horizontalAdvance(t) > room:
                    fitted += [(part, False) for part in t.split(", ")]
                else:
                    fitted.append((t, bold))
            lines = fitted
            n_lines = sum(1 for t, _b in lines if t)
            y = yb_ + (ya - yb_) / 2 - (n_lines / 2.0) * (fm.height() + 1) + fm.ascent()
            for t, bold in lines:
                if not t:
                    continue
                f = p.font()
                f.setBold(bold)
                p.setFont(f)
                p.setPen(title_ink if bold else ink)
                p.drawText(QtCore.QPointF(x0, y), p.fontMetrics().elidedText(t, QtCore.Qt.ElideRight,
                                                                             int(r.right() - x0 - 2)))
                y += fm.height() + 1
            f = p.font()
            f.setBold(False)
            p.setFont(f)
        # the floor levels with their storeys
        p.setPen(_pen(dim, 0.8, QtCore.Qt.DashLine))
        for i, y in enumerate(ys):
            p.drawLine(QtCore.QPointF(r.left() + 4, y), QtCore.QPointF(xc - wmax_px / 2 - 6, y))
        p.setPen(fg)
        for i, y in enumerate(ys):
            z = self.storeys[0]["z0"] if i == 0 else self.storeys[i - 1]["z1"]
            name = "base" if i == 0 else (self.storeys[i - 1]["story"] or "")
            p.drawText(QtCore.QPointF(r.left() + 6, y - 3), f"{name}  {'+' if z >= 0 else ''}{length_text(z * self.k, self.unit)}")
        # (2026-12-09) each storey's height: a dimension left of the columns, the value beside it
        xh = xc - wmax_px / 2 - 16
        for i, s in enumerate(self.storeys):
            ya, yb_ = ys[i], ys[i + 1]
            p.setPen(_pen(fg, 0.9))
            p.drawLine(QtCore.QPointF(xh, ya), QtCore.QPointF(xh, yb_))
            for yy in (ya, yb_):
                p.drawLine(QtCore.QPointF(xh - 4, yy + 4), QtCore.QPointF(xh + 4, yy - 4))
            t = f"H {length_text((s['z1'] - s['z0']) * self.k, self.unit)}"
            tw = fm.horizontalAdvance(t)
            p.drawText(QtCore.QRectF(xh - tw - 6, (ya + yb_) / 2 - 7, tw + 2, 14),
                       QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter, t)
        p.setPen(_readable(dim, bg))
        p.drawText(QtCore.QRectF(r.left() + 4, r.bottom() - 16, r.width() - 8, 14), QtCore.Qt.AlignLeft,
                   f"[{self.unit}]")
        # the spots a check found wrong: a red ring at the storey's end / middle / over it
        for i, s in enumerate(self.storeys):
            spots = self.problems.get(s["frame"])
            if not spots:
                continue
            ya, yb_ = ys[i], ys[i + 1]
            w = s["width"] * sx
            rx = w / 2 + 8
            hgt = ya - yb_
            for spot in dict.fromkeys(spots):
                if spot == "bottom":
                    cy, ry = ya - min(16.0, hgt / 4), min(18.0, hgt / 3)
                elif spot == "top":
                    cy, ry = yb_ + min(16.0, hgt / 4), min(18.0, hgt / 3)
                elif spot == "mid":
                    cy, ry = (ya + yb_) / 2, hgt / 4
                else:
                    cy, ry = (ya + yb_) / 2, hgt / 2 + 6
                problem_ring(p, QtCore.QRectF(xc - rx, cy - ry, 2 * rx, 2 * ry))
        p.end()


class StackOverview(QtWidgets.QWidget):
    """(2026-12-11) The whole column stack, small, beside its drawing - with a box round the part
    the drawing shows; there only when the stack is taller than its window.  A click or a drag
    moves the drawing there (as the beams' overview does along a line)."""

    moved = QtCore.Signal(float)  # (the fraction of the stack's height, from the top, to centre on)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedWidth(58)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setToolTip("Click or drag to move the view")
        self.levels: List[float] = []  # (the floor levels as fractions of the drawing's height, base first)
        self.widths: List[float] = []  # (each storey's width, 0..1)
        self.names: List[str] = []
        self.current = -1
        self.problems: set = set()  # (the storeys with a problem: their index)
        self.window = (0.0, 1.0)  # (the part shown: fractions of the drawing's height)

    def set_data(self, levels, widths, names, current=-1, problems=()):
        self.levels, self.widths, self.names = list(levels), list(widths), list(names)
        self.current, self.problems = current, set(problems)
        self.update()

    def set_window(self, a, b):
        self.window = (a, b)
        self.update()

    def _y(self, f):
        return 6 + (self.height() - 12) * f

    def _f(self, y):
        return (y - 6) / max(1.0, self.height() - 12)

    def mousePressEvent(self, ev):
        self.moved.emit(self._f(ev.position().y()))

    def mouseMoveEvent(self, ev):
        if ev.buttons() & QtCore.Qt.LeftButton:
            self.moved.emit(self._f(ev.position().y()))

    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        pal = self.palette()
        fg = pal.color(QtGui.QPalette.WindowText)
        p.fillRect(self.rect(), pal.color(QtGui.QPalette.Base))
        if len(self.levels) < 2:
            return
        f = p.font()
        f.setPointSizeF(max(6.5, f.pointSizeF() - 2))
        p.setFont(f)
        fm = p.fontMetrics()
        xc = self.width() - 18
        for i in range(len(self.levels) - 1):
            ya, yb = self._y(self.levels[i]), self._y(self.levels[i + 1])
            w = max(4.0, 14 * (self.widths[i] if i < len(self.widths) else 1.0))
            rc = QtCore.QRectF(xc - w / 2, yb, w, ya - yb)
            p.fillRect(rc, pal.color(QtGui.QPalette.Highlight) if i == self.current else QtGui.QColor(200, 200, 200))
            p.setPen(_pen(fg, 0.6))
            p.drawRect(rc)
            if i in self.problems:  # (a check found it wrong: a red dot beside it)
                p.setPen(QtCore.Qt.NoPen)
                p.setBrush(PROBLEM_RED)
                p.drawEllipse(QtCore.QPointF(xc + w / 2 + 5, (ya + yb) / 2), 3.2, 3.2)
                p.setBrush(QtCore.Qt.NoBrush)
            if ya - yb >= fm.height() and i < len(self.names):
                p.setPen(fg)
                p.drawText(QtCore.QRectF(1, yb, xc - w / 2 - 3, ya - yb), QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter,
                           fm.elidedText(self.names[i], QtCore.Qt.ElideRight, int(xc - w / 2 - 4)))
        a, b = self.window
        box = QtCore.QRectF(1, self._y(max(0.0, a)), self.width() - 2, self._y(min(1.0, b)) - self._y(max(0.0, a)))
        p.setPen(_pen("#c0392b", 2.0))
        p.setBrush(QtGui.QColor(192, 57, 43, 30))
        p.drawRect(box)
        p.end()
