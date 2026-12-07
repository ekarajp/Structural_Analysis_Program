"""Drawings of the reinforcement schedules: the cross-section of a beam at one position and
of a column (bars, stirrups / ties, cover, dimensions, whether the bars fit), and the
elevation of a beam line (supports, spans, cantilevers and how far each position's bars
reach).  Lengths are drawn from model values; labels use the display units."""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

from PySide6 import QtCore, QtGui, QtWidgets

from ..model.beam_lines import BeamLine, Segment, Support
from ..model.reinforcement import BEAM_POSITIONS, POSITION_TITLES

# a colour for each schedule position (the same in the elevation and the section titles)
POSITION_COLORS = {"end": "#d35400", "mid": "#2471a3", "interior": "#c0392b", "cant_supp": "#7d3c98",
                   "cantilever": "#1e8449"}
POSITION_NUMBER = {p: i + 1 for i, p in enumerate(BEAM_POSITIONS)}
MIN_CLEAR = 0.025  # m: least clear gap between bars (ACI 318 25.2.1: max(db, 25 mm))


def _fmt(v: float) -> str:
    v = float(f"{v:.4g}")
    return f"{v:g}"


def _pen(color, w=1.0, style=QtCore.Qt.SolidLine):
    p = QtGui.QPen(QtGui.QColor(color))
    p.setWidthF(w)
    p.setStyle(style)
    return p


def bar_fit(width: float, cover: float, tie_d: float, n: int, db: float) -> Tuple[bool, float, float]:
    """(fits, clear gap, least gap) of ``n`` bars of diameter ``db`` in one layer across
    ``width`` (all in metres)."""
    if n <= 1:
        return True, 0.0, max(db, MIN_CLEAR)
    gap = (width - 2 * (cover + tie_d) - n * db) / (n - 1)
    need = max(db, MIN_CLEAR)
    return gap >= need - 1e-9, gap, need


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
        self.group: List["BeamSectionView"] = []  # views drawn at one scale (the columns of a schedule)

    def _fit_scale(self) -> float:
        if not self.shape:
            return float("inf")
        r = self.rect().adjusted(4, 4, -4, -4)
        W = max(self.shape["b"], self.shape.get("bf") or 0.0)
        return min((r.width() - 50) / W, (r.height() - 34 - 26) / self.shape["h"])

    def set_data(self, shape, layers, cover, tie_d, k, unit, color):
        self.shape, self.layers, self.cover, self.tie_d = shape, layers, cover, tie_d
        self.k, self.unit, self.color = k, unit, color
        self.problem = self._check()
        self.update()

    def _check(self) -> str:
        if not self.shape:
            return ""
        b = self.shape["b"]
        for name, n, db in self.layers:
            if n and db:
                ok, gap, need = bar_fit(b, self.cover, self.tie_d, n, db)
                if not ok:
                    where = {"top": "top", "top2": "top 2nd layer", "bottom": "bottom",
                             "bottom2": "bottom 2nd layer"}[name]
                    return (f"{where}: {n} bars do not fit - clear gap {_fmt(max(gap, 0) * 1000)} mm < "
                            f"{_fmt(need * 1000)} mm")
        return ""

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
        if tf and bf > b:
            pts = [(-bf / 2, 0), (bf / 2, 0), (bf / 2, tf), (b / 2, tf), (b / 2, h), (-b / 2, h), (-b / 2, tf),
                   (-bf / 2, tf)]
        else:
            pts = [(-b / 2, 0), (b / 2, 0), (b / 2, h), (-b / 2, h)]
        path.moveTo(X(pts[0][0]), Y(pts[0][1]))
        for x, y in pts[1:]:
            path.lineTo(X(x), Y(y))
        path.closeSubpath()
        p.fillPath(path, concrete)
        p.setPen(_pen(fg, 1.2))
        p.drawPath(path)
        # stirrup
        c, td = self.cover, self.tie_d
        p.setPen(_pen("#555" if bg.lightness() > 128 else "#bbb", max(1.0, td * s)))
        p.drawRoundedRect(QtCore.QRectF(X(-b / 2 + c + td / 2), Y(c + td / 2), (b - 2 * c - td) * s,
                                        (h - 2 * c - td) * s), 3, 3)
        # bars
        p.setPen(_pen(fg, 0.8))
        p.setBrush(QtGui.QColor(self.color))
        for name, n, db in self.layers:
            if not n or not db:
                continue
            row = 0 if name in ("top", "bottom") else 1
            first = {"top": True, "top2": True}.get(name, False)
            d1 = c + td + db / 2
            y = d1 + row * (db + MIN_CLEAR)
            if not first:
                y = h - y
            x0, x1 = -b / 2 + c + td + db / 2, b / 2 - c - td - db / 2
            xs = [0.0] if n == 1 else [x0 + (x1 - x0) * i / (n - 1) for i in range(n)]
            rad = max(2.0, db * s / 2)
            for x in xs:
                p.drawEllipse(QtCore.QPointF(X(x), Y(y)), rad, rad)
        p.setBrush(QtCore.Qt.NoBrush)
        # dimensions
        f = p.font()
        f.setPointSizeF(max(7.0, f.pointSizeF() - 1))
        p.setFont(f)
        p.setPen(fg)
        p.drawText(QtCore.QRectF(X(-W / 2), Y(h) + 2, W * s, 16), QtCore.Qt.AlignCenter,
                   f"{_fmt(b * self.k)}" + (f" (flange {_fmt(bf * self.k)})" if tf and bf > b else ""))
        p.save()
        p.translate(X(-W / 2) - 6, Y(h / 2))
        p.rotate(-90)
        p.drawText(QtCore.QRectF(-60, -14, 120, 14), QtCore.Qt.AlignCenter, f"{_fmt(h * self.k)}")
        p.restore()
        if self.problem:
            p.setPen(QtGui.QColor("#c0392b"))
            p.drawText(QtCore.QRectF(r.left(), Y(h) + 18, r.width(), text_h), QtCore.Qt.AlignCenter |
                       QtCore.Qt.TextWordWrap, self.problem)
        else:
            p.drawText(QtCore.QRectF(r.left(), Y(h) + 18, r.width(), 16), QtCore.Qt.AlignCenter,
                       f"[{self.unit}]  cover {_fmt(self.cover * self.k)}")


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

    def set_data(self, shape, n2, n3, n_round, db, tie_d, cover, legs2, legs3, k, unit):
        self.shape, self.n2, self.n3, self.n_round = shape, n2, n3, n_round
        self.db, self.tie_d, self.cover, self.legs2, self.legs3 = db, tie_d, cover, legs2, legs3
        self.k, self.unit = k, unit
        self.problem = self._check()
        self.update()

    def _check(self) -> str:
        if not self.shape:
            return ""
        if "d" in self.shape:
            d = self.shape["d"]
            ring = math.pi * (d - 2 * (self.cover + self.tie_d) - self.db)
            gap = ring / max(self.n_round, 1) - self.db
            need = max(self.db, MIN_CLEAR)
            return "" if gap >= need - 1e-9 else \
                f"{self.n_round} bars do not fit around - clear gap {_fmt(max(gap, 0) * 1000)} mm < {_fmt(need * 1000)} mm"
        for n, w, face in ((self.n2, self.shape["h"], "local 2 faces"), (self.n3, self.shape["b"], "local 3 faces")):
            ok, gap, need = bar_fit(w, self.cover, self.tie_d, n, self.db)
            if not ok:
                return f"{face}: {n} bars do not fit - clear gap {_fmt(max(gap, 0) * 1000)} mm < {_fmt(need * 1000)} mm"
        if self.legs2 > self.n3 or self.legs3 > self.n2:
            return "more tie legs than bars to hold on that face"
        return ""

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
        s = min((r.width() - 60) / W, (r.height() - 60) / H)
        cx, cy = r.center().x() + 10, r.center().y() - 12
        p.setPen(_pen(fg, 1.2))
        p.setBrush(concrete)
        tie_pen = _pen("#555" if bg.lightness() > 128 else "#bbb", max(1.0, td * s))
        bars = []
        if circle:
            p.drawEllipse(QtCore.QPointF(cx, cy), W * s / 2, W * s / 2)
            p.setBrush(QtCore.Qt.NoBrush)
            p.setPen(tie_pen)
            rt = (W / 2 - c - td / 2) * s
            p.drawEllipse(QtCore.QPointF(cx, cy), rt, rt)
            rb = W / 2 - c - td - db / 2
            for i in range(self.n_round):
                a = 2 * math.pi * i / max(self.n_round, 1) - math.pi / 2
                bars.append((cx + rb * s * math.cos(a), cy + rb * s * math.sin(a)))
        else:
            b, h = W, H
            p.drawRect(QtCore.QRectF(cx - b * s / 2, cy - h * s / 2, b * s, h * s))
            p.setBrush(QtCore.Qt.NoBrush)
            p.setPen(tie_pen)
            p.drawRoundedRect(QtCore.QRectF(cx - (b / 2 - c - td / 2) * s, cy - (h / 2 - c - td / 2) * s,
                                            (b - 2 * c - td) * s, (h - 2 * c - td) * s), 3, 3)
            x0, y0 = b / 2 - c - td - db / 2, h / 2 - c - td - db / 2
            xs = [-x0 + 2 * x0 * i / (self.n3 - 1) for i in range(self.n3)]  # along local 3 (width)
            ys = [-y0 + 2 * y0 * i / (self.n2 - 1) for i in range(self.n2)]  # along local 2 (depth)
            pts = set()
            for x in xs:
                pts |= {(round(x, 9), round(-y0, 9)), (round(x, 9), round(y0, 9))}
            for y in ys:
                pts |= {(round(-x0, 9), round(y, 9)), (round(x0, 9), round(y, 9))}
            bars = [(cx + x * s, cy + y * s) for x, y in sorted(pts)]
            # inner tie legs (straight cross ties through the middle bars)
            p.setPen(_pen(tie_pen.color(), max(1.0, td * s * 0.8), QtCore.Qt.DashLine))
            for i in _inner(self.n3, self.legs2):  # legs across the depth, at bars along the width
                x = cx + xs[i] * s
                p.drawLine(QtCore.QPointF(x, cy - y0 * s), QtCore.QPointF(x, cy + y0 * s))
            for i in _inner(self.n2, self.legs3):
                y = cy + ys[i] * s
                p.drawLine(QtCore.QPointF(cx - x0 * s, y), QtCore.QPointF(cx + x0 * s, y))
        if not circle:  # the local axes: 2 up the depth, 3 across the width
            ax, ay = r.left() + 14, r.bottom() - 54
            p.setPen(_pen(fg, 1.2))
            p.drawLine(QtCore.QPointF(ax, ay), QtCore.QPointF(ax, ay - 30))
            p.drawLine(QtCore.QPointF(ax, ay), QtCore.QPointF(ax + 30, ay))
            p.drawText(QtCore.QPointF(ax - 4, ay - 34), "2")
            p.drawText(QtCore.QPointF(ax + 33, ay + 4), "3")
        p.setPen(_pen(fg, 0.8))
        p.setBrush(QtGui.QColor("#c0392b"))
        rad = max(2.0, db * s / 2)
        for x, y in bars:
            p.drawEllipse(QtCore.QPointF(x, y), rad, rad)
        p.setBrush(QtCore.Qt.NoBrush)
        p.setPen(fg)
        f = p.font()
        f.setPointSizeF(max(7.0, f.pointSizeF() - 1))
        p.setFont(f)
        bottom = cy + H * s / 2
        if circle:
            txt = f"D {_fmt(W * self.k)} {self.unit},  {self.n_round} bars"
        else:
            txt = f"{_fmt(W * self.k)} (local 3) x {_fmt(H * self.k)} (local 2) {self.unit},  " \
                  f"{2 * self.n2 + 2 * self.n3 - 4} bars"
        p.drawText(QtCore.QRectF(r.left(), bottom + 4, r.width(), 16), QtCore.Qt.AlignCenter, txt)
        if self.problem:
            p.setPen(QtGui.QColor("#c0392b"))
            p.drawText(QtCore.QRectF(r.left(), bottom + 20, r.width(), 32), QtCore.Qt.AlignCenter |
                       QtCore.Qt.TextWordWrap, self.problem)


def _inner(n_bars: int, legs: int) -> List[int]:
    """Indices of the middle bars that inner tie legs hold (legs - 2 of them, spread out)."""
    extra = max(0, min(legs, n_bars) - 2)
    if extra <= 0 or n_bars <= 2:
        return []
    inner = list(range(1, n_bars - 1))
    if extra >= len(inner):
        return inner
    return [inner[round((len(inner) - 1) * (i + 0.5) / extra - 0.5)] for i in range(extra)]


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
    the beam at its real depth, the columns at their real width (with break lines), girders
    cut, the top and bottom bars of each part of the line with their hooks at the end
    supports, the stirrups at their spacing, a numbered cut mark in each part (the schedule
    columns), a chain of dimensions above for the parts and one below for the spans.

    ``geom``: ``depth`` (m), ``supports`` {station: (kind, width m, girder depth m)},
    ``zones`` {position: BeamZone}, ``diam`` {bar size: diameter m}, ``cover`` (m); the line's
    stations times ``to_m`` are metres."""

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

    def set_data(self, line, end_zone, support_zone, kl, ul, caption="", geom=None, to_m=1.0):
        self.line, self.end_zone, self.support_zone = line, end_zone, support_zone
        self.kl, self.ul, self.caption = kl, ul, caption
        self.geom, self.to_m = geom or {}, to_m
        self.update()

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

    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        fg, bg, concrete = self._colors()
        dark = bg.lightness() < 128
        dim = QtGui.QColor(fg)
        dim.setAlpha(185)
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
        h = g.get("depth") or 0.5
        cover = g.get("cover", 0.03)
        diam = g.get("diam", {})
        zinfo = g.get("zones", {})
        sups = g.get("supports", {})
        stub = max(0.25, 0.4 * h)  # column length drawn above and below the beam
        top = r.top() + 2
        if self.caption:
            p.setPen(dim)
            p.drawText(QtCore.QRectF(r.left() + 6, top, r.width() - 12, 14), QtCore.Qt.AlignLeft, self.caption)
            top += 14
        # rows: part dimensions, cut marks, top labels | drawing | bottom labels, span dimensions, legend
        y_dim1, y_mark = top + 18, top + 40
        geo_top = top + 64
        geo_bottom_room = 92
        avail_h = r.bottom() - geo_bottom_room - geo_top
        half_w = max((w for _, w, _ in sups.values()), default=0.0) / 2
        s = min((r.width() - 70) / (Lm + 2 * half_w), avail_h / (h + 2 * stub))
        draw_w = (Lm + 2 * half_w) * s
        x0 = r.left() + (r.width() - draw_w) / 2 + half_w * s
        # the whole drawing centred in the height left over
        spare = avail_h - (h + 2 * stub) * s
        if spare > 0:
            shift = spare / 2
            y_dim1, y_mark, geo_top = y_dim1 + shift, y_mark + shift, geo_top + shift

        def X(st):  # station (line units) -> x
            return x0 + st * tm * s
        yb0 = geo_top + stub * s  # beam top
        yb1 = yb0 + h * s
        zones = ln.zones(self.end_zone, self.support_zone)
        # concrete: the beam and the columns as one outline; girders cut
        body = QtGui.QPainterPath()
        body.addRect(QtCore.QRectF(X(0), yb0, Lm * s, h * s))
        breaks = []
        for st, (kind, w, gd) in sups.items():
            x = X(st)
            if kind in ("column", "wall"):
                col = QtGui.QPainterPath()
                col.addRect(QtCore.QRectF(x - w * s / 2, yb0 - stub * s, w * s, (h + 2 * stub) * s))
                body = body.united(col)
                breaks.append((x, w * s))
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(concrete)
        p.drawPath(body)
        p.setBrush(QtCore.Qt.NoBrush)
        p.setPen(_pen(fg, 1.3))
        p.drawPath(body)
        # break lines across the column ends (the column goes on)
        p.setPen(_pen(bg, 3.0))
        for x, w in breaks:
            for y in (yb0 - stub * s, yb1 + stub * s):
                p.drawLine(QtCore.QPointF(x - w / 2 + 1, y), QtCore.QPointF(x + w / 2 - 1, y))
        p.setPen(_pen(fg, 1.0))
        for x, w in breaks:
            for y in (yb0 - stub * s, yb1 + stub * s):
                z = QtGui.QPolygonF([QtCore.QPointF(x - w / 2 - 5, y), QtCore.QPointF(x - 3, y),
                                     QtCore.QPointF(x - 1, y - 4), QtCore.QPointF(x + 1, y + 4),
                                     QtCore.QPointF(x + 3, y), QtCore.QPointF(x + w / 2 + 5, y)])
                p.drawPolyline(z)
        for st, (kind, w, gd) in sups.items():
            x = X(st)
            if kind == "beam":  # a girder carrying the line, cut: hatched
                rc = QtCore.QRectF(x - w * s / 2, yb0, w * s, max(gd, h) * s)
                p.setBrush(QtGui.QBrush(dim, QtCore.Qt.BDiagPattern))
                p.setPen(_pen(fg, 1.2))
                p.drawRect(rc)
                p.setBrush(QtCore.Qt.NoBrush)
            elif kind == "restraint":
                yy = yb1
                p.setPen(_pen(fg, 1.2))
                p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(x, yy), QtCore.QPointF(x - 9, yy + 14),
                                               QtCore.QPointF(x + 9, yy + 14)]))
        # stirrups at their spacing in each part (not inside the supports)
        sup_spans = [(X(st) - w * s / 2, X(st) + w * s / 2) for st, (k, w, _) in sups.items() if k != "restraint"]
        tie_col = QtGui.QColor("#9aa3ab" if dark else "#7f8790")
        for pos, a, b in zones:
            z = zinfo.get(pos)
            if z is None or not z.stirrup_size or z.stirrup_spacing <= 0:
                continue
            sp = z.stirrup_spacing * tm * s
            if sp < 2.5:
                continue  # (closer than the screen can show)
            dt = diam.get(z.stirrup_size, 0.009)
            ya, yb = yb0 + (cover + dt / 2) * s, yb1 - (cover + dt / 2) * s
            p.setPen(_pen(tie_col, max(0.7, dt * s)))
            xx = X(a) + sp / 2
            while xx <= X(b) + 1e-6:
                if not any(lo - 1 <= xx <= hi + 1 for lo, hi in sup_spans) and X(0) + cover * s < xx < X(ln.length) - cover * s:
                    p.drawLine(QtCore.QPointF(xx, ya), QtCore.QPointF(xx, yb))
                xx += sp
        # bars: top and bottom of each part (1st layers), hooked down / up at the end supports
        bar_col = QtGui.QColor("#e74c3c" if dark else "#c0392b")
        end_sup = {round(sp.station, 9) for sp in ln.supports if sp.position == "end"}
        for pos, a, b in zones:
            z = zinfo.get(pos)
            if z is None:
                continue
            for layer, top_side in ((z.top, True), (z.bottom, False)):
                if not layer.count:
                    continue
                db = diam.get(layer.size, 0.016)
                dt = diam.get(z.stirrup_size, 0.009)
                off = (cover + dt + db / 2) * s
                y = yb0 + off if top_side else yb1 - off
                xa, xb = X(a), X(b)
                p.setPen(_pen(bar_col, max(1.4, db * s)))
                for st, sign in ((a, -1), (b, 1)):
                    at_end = abs(st) < 1e-9 or abs(st - ln.length) < 1e-9  # (an end support at a line end)
                    if round(st, 9) in end_sup and at_end:
                        kind, w, _ = sups.get(round(st, 9), ("column", 0.3, 0.0))
                        if kind in ("column", "wall"):
                            xe = X(st) + sign * (w / 2 - cover) * s
                            hook = 12 * db * s
                            p.drawLine(QtCore.QPointF(xe, y), QtCore.QPointF(xe, y + (hook if top_side else -hook)))
                            if sign < 0:
                                xa = xe
                            else:
                                xb = xe
                p.drawLine(QtCore.QPointF(xa, y), QtCore.QPointF(xb, y))
        # labels of each part: top bars above the beam, bottom bars and stirrups below
        for pos, a, b in zones:
            z = zinfo.get(pos)
            w = X(b) - X(a)
            if z is None:
                continue
            col = QtGui.QColor(POSITION_COLORS[pos])
            p.setPen(col)
            t = z.top_text() or "-"
            if fm.horizontalAdvance(t) + 4 < w:
                p.drawText(QtCore.QRectF(X(a), y_mark + 11, w, 13), QtCore.Qt.AlignCenter, t)
            lines = [z.bottom_text() or "-"]
            if z.stirrup_size:
                lines.append(f"{z.stirrup_size}@{_fmt(z.stirrup_spacing * tm * 1000)}")
            for k, t in enumerate(lines):
                if fm.horizontalAdvance(t) + 4 < w:
                    p.drawText(QtCore.QRectF(X(a), yb1 + stub * s + 4 + 13 * k, w, 13), QtCore.Qt.AlignCenter, t)
        # cut marks: a numbered diamond over a dashed cut line
        for pos, a, b in zones:
            xm = X((a + b) / 2)
            col = QtGui.QColor(POSITION_COLORS[pos])
            p.setPen(_pen(col, 0.9, QtCore.Qt.DashLine))
            p.drawLine(QtCore.QPointF(xm, y_mark + 25), QtCore.QPointF(xm, yb1 + 4))
            p.setPen(_pen(col, 1.3))
            p.setBrush(QtGui.QColor(bg))
            p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(xm, y_mark - 9), QtCore.QPointF(xm + 9, y_mark),
                                           QtCore.QPointF(xm, y_mark + 9), QtCore.QPointF(xm - 9, y_mark)]))
            p.setBrush(QtCore.Qt.NoBrush)
            p.drawText(QtCore.QRectF(xm - 9, y_mark - 9, 18, 18), QtCore.Qt.AlignCenter, str(POSITION_NUMBER[pos]))
        # dimensions: the parts above, the spans (centre to centre of supports) below
        bounds = sorted({round(a, 9) for _, a, _ in zones} | {round(b, 9) for _, _, b in zones})
        self._chain(p, X, y_dim1, bounds, [_fmt((b - a) * self.kl) for a, b in zip(bounds, bounds[1:])], dim)
        y_dim2 = yb1 + stub * s + 34
        sb = sorted({round(g_.start, 9) for g_ in ln.segments} | {round(g_.end, 9) for g_ in ln.segments})
        texts = []
        for a, b in zip(sb, sb[1:]):
            seg = next((g_ for g_ in ln.segments if abs(g_.start - a) < 1e-9), None)
            texts.append(("cantilever " if seg is not None and seg.kind == "cantilever" else "L = ")
                         + _fmt((b - a) * self.kl))
        self._chain(p, X, y_dim2, sb, texts, dim, above=False)
        p.setPen(dim)
        p.drawText(QtCore.QRectF(r.left() + 6, min(r.bottom() - 14, y_dim2 + 22), r.width() - 12, 14),
                   QtCore.Qt.AlignLeft,
                   f"Lengths in {self.ul}; bar sizes and stirrup spacings (mm) of each part above and below; "
                   f"drawn to scale")
