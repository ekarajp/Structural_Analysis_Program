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
        s = min((r.width() - 50) / W, (r.height() - text_h - 26) / h)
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
    """The elevation of a beam line: the beam, its supports (columns / walls below, girders as
    circles), span lengths, and for each position the length its bars cover - top bands for
    the support positions, a bottom band for midspan, numbered as the schedule columns."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(190)
        self.line: Optional[BeamLine] = None
        self.end_zone, self.support_zone = 0.25, 1.0 / 3.0
        self.kl, self.ul = 1.0, "m"  # model length -> shown
        self.L = 1.0  # model length -> m
        self.caption = ""

    def set_data(self, line, end_zone, support_zone, kl, ul, caption=""):
        self.line, self.end_zone, self.support_zone = line, end_zone, support_zone
        self.kl, self.ul, self.caption = kl, ul, caption
        self.update()

    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        fg, bg, concrete = self._colors()
        r = self.rect().adjusted(4, 4, -4, -4)
        p.fillRect(r, bg)
        ln = self.line
        f = p.font()
        f.setPointSizeF(max(7.0, f.pointSizeF() - 1))
        p.setFont(f)
        if ln is None or ln.length <= 0:
            p.setPen(fg)
            p.drawText(r, QtCore.Qt.AlignCenter, "No beam line to draw")
            return
        if self.caption:
            p.setPen(fg)
            p.drawText(QtCore.QRectF(r.left() + 6, r.top(), r.width() - 12, 16), QtCore.Qt.AlignLeft, self.caption)
        x0, x1 = r.left() + 30, r.right() - 30
        s = (x1 - x0) / ln.length

        def X(st):
            return x0 + st * s
        yb = r.top() + 70  # beam top
        bh = 14
        # zones: top bars of the support positions above, midspan / cantilever bands below
        zones = ln.zones(self.end_zone, self.support_zone)
        for pos, a, b in zones:
            col = QtGui.QColor(POSITION_COLORS[pos])
            band = QtGui.QColor(col)
            band.setAlpha(60)
            if pos == "mid":
                y = yb + bh + 6
            else:
                y = yb - 14
            p.fillRect(QtCore.QRectF(X(a), y, (b - a) * s, 8), band)
            p.setPen(_pen(col, 2.0))
            p.drawLine(QtCore.QPointF(X(a), y + 4), QtCore.QPointF(X(b), y + 4))
            # the number of the position (as the schedule columns) and the length it covers
            cxp = X((a + b) / 2)
            cyp = y - 13 if pos != "mid" else y + 22
            p.setBrush(QtGui.QColor(bg))
            p.drawEllipse(QtCore.QPointF(cxp, cyp), 8, 8)
            p.setPen(col)
            p.drawText(QtCore.QRectF(cxp - 8, cyp - 8, 16, 16), QtCore.Qt.AlignCenter, str(POSITION_NUMBER[pos]))
            p.setBrush(QtCore.Qt.NoBrush)
            if (b - a) * s > 46:
                ty = cyp - 24 if pos != "mid" else cyp + 10
                txt = _fmt((b - a) * self.kl)
                if (b - a) * s > 70:
                    txt += f" {self.ul}"
                p.drawText(QtCore.QRectF(X(a), ty, (b - a) * s, 14), QtCore.Qt.AlignCenter, txt)
        # the beam
        p.setPen(_pen(fg, 1.2))
        p.setBrush(concrete)
        p.drawRect(QtCore.QRectF(X(0), yb, ln.length * s, bh))
        p.setBrush(QtCore.Qt.NoBrush)
        # supports
        for sp in ln.supports:
            x = X(sp.station)
            if sp.kind in ("column", "wall", "restraint"):
                p.setPen(_pen(fg, 1.0))
                p.setBrush(QtGui.QColor(fg.red(), fg.green(), fg.blue(), 60))
                p.drawRect(QtCore.QRectF(x - 6, yb + bh, 12, 36))
                p.drawRect(QtCore.QRectF(x - 6, yb - 30, 12, 30)) if sp.kind == "column" else None
            else:  # a girder carrying the line
                p.setBrush(QtGui.QColor(bg))
                p.setPen(_pen(fg, 1.2))
                p.drawEllipse(QtCore.QPointF(x, yb + bh / 2), 9, 9)
            p.setBrush(QtCore.Qt.NoBrush)
        # span lengths
        ydim = yb + bh + 62
        p.setPen(_pen(fg, 0.8))
        for g in ln.segments:
            a, b = X(g.start), X(g.end)
            p.drawLine(QtCore.QPointF(a, ydim), QtCore.QPointF(b, ydim))
            for xx in (a, b):
                p.drawLine(QtCore.QPointF(xx, ydim - 4), QtCore.QPointF(xx, ydim + 4))
            label = ("cantilever " if g.kind == "cantilever" else "L = ") + f"{_fmt(g.length * self.kl)} {self.ul}"
            p.drawText(QtCore.QRectF(a, ydim + 2, b - a, 14), QtCore.Qt.AlignCenter, label)
        # legend
        lx = r.left() + 6
        ly = r.bottom() - 16
        for pos in BEAM_POSITIONS:
            if pos not in ln.positions():
                continue
            col = QtGui.QColor(POSITION_COLORS[pos])
            p.setPen(col)
            t = f"{POSITION_NUMBER[pos]} {POSITION_TITLES[pos]}"
            w = p.fontMetrics().horizontalAdvance(t) + 16
            p.drawText(QtCore.QRectF(lx, ly, w, 14), QtCore.Qt.AlignLeft, t)
            lx += w
