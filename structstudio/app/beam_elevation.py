"""The elevation of the spans shown in the Beam Rebar window (2026-12-09): drawn to one scale
both ways, as a beam detail in a drawing.

:func:`build_drawing` works out what to draw from the model and the bars being edited - the
beam and the supports as they are (a column below and / or above, a wall, a girder cut, a
restraint; a column standing on the beam), the grid lines crossing it, the spans beyond the
ones shown (faded, cut off with break lines), every bar as it runs (the corner bars through the
span, the top bars over a support reaching their own length into each side, the midspan's
bottom bars between their cut-offs, hooks at the end supports and the tip of a cantilever),
the stirrups at their spacing over their own zones, numbered sections and dimension chains.
:class:`SpanElevationView` draws it."""
from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional

from PySide6 import QtCore, QtGui, QtWidgets

from ..model.beam_rebar import (FREE, MOMENT, Span, bottom_layout, end_info, grid_crossings, read_span,
                                stirrup_layout, zone_layout)
from ..model.reinforcement import layer_gap
from .reinforcement_views import _fmt, _pen, length_text

ZONE_COLORS = {"start": "#d35400", "mid": "#2471a3", "end": "#c0392b", "cant": "#7d3c98"}


def zone_color(span: Span, zk: str) -> str:
    return ZONE_COLORS["cant"] if span.kind == "cantilever" else ZONE_COLORS[zk]


def _layers_offsets(layers, diam, cover, dt):
    """[(layer, depth of its axis from the face m, largest bar m)] at the least clear gaps."""
    out, reach, last = [], cover + dt, 0.0
    for layer in layers:
        gs = layer.groups()
        if not gs:
            continue
        dmax = max(diam.get(sz, 0.016) for _n, sz in gs)
        if last:
            reach += layer_gap(last, dmax)
        out.append((layer, reach + dmax / 2, dmax))
        reach += dmax
        last = dmax
    return out


def build_drawing(model, line, shown: List[Span], values: Dict[tuple, object], section_of, current_key=None,
                  numbers: Optional[Dict[tuple, int]] = None, supports=None) -> dict:
    """What the elevation draws (stations in line units; sizes in m).  ``values``: the bars of
    the spans shown, by span key (the others' from the model); ``section_of``: a frame's
    section as edited; ``numbers``: (span key, zone) -> section number; ``supports``: the
    support geometry {station: (kind, width m, girder depth m)}."""
    from .rebar_3d import hooks_of  # (the hooks' bends and extensions: the code's or by hand)
    m = model
    L = m.units.factor("length")
    diam = {n: rs.diameter * L for n, rs in m.rebar_sizes.items()}
    numbers = numbers or {}
    keys = {sp.key() for sp in shown}
    a0, b0 = shown[0].segment.start, shown[-1].segment.end
    segs = line.segments
    i0, i1 = shown[0].index, shown[-1].index
    lo, hi = a0, b0
    ctx = 2.5 / L  # (the spans beyond: at most 2.5 m of them, 45 % of a shorter one)
    if i0 > 0:
        lo = max(segs[i0 - 1].start, a0 - min(ctx, segs[i0 - 1].length * 0.45))
    elif a0 > 1e-9:
        lo = 0.0
    if i1 < len(segs) - 1:
        hi = min(segs[i1 + 1].end, b0 + min(ctx, segs[i1 + 1].length * 0.45))
    elif line.length - b0 > 1e-9:
        hi = line.length
    out = {"range": (lo, hi), "to_m": L, "depths": [], "supports": [], "planted": [], "grids": [], "spans": [],
           "bars": [], "stirrups": [], "cuts": [], "labels": [], "chains": []}
    # the beam, piece by piece (each frame at its depth)
    for f in line.frames:
        fa, fb = line.frame_stations(f)
        if fb < lo - 1e-9 or fa > hi + 1e-9:
            continue
        sec = m.frame_sections.get(section_of(f))
        out["depths"].append((max(fa, lo), min(fb, hi), (sec.t3 * L) if sec is not None and sec.t3 else 0.5))
    # the supports as they are: a column below and / or above, a wall, a girder, a restraint
    sups = supports or {}
    upper, lower = {}, {}
    for f in m.frames.values():
        if f.type != "Column":
            continue
        pa, pb = m.points.get(f.point_i), m.points.get(f.point_j)
        if pa is None or pb is None:
            continue
        top, bot = (f.point_j, f.point_i) if pb.z >= pa.z else (f.point_i, f.point_j)
        sec = m.frame_sections.get(f.section)
        w = ((sec.t3 if getattr(sec, "shape", "") == "Circular" else (sec.t2 or sec.t3)) or 0.4) * L if sec else 0.4
        upper.setdefault(top, w)  # (a column ending here from below)
        lower.setdefault(bot, w)  # (a column starting here, going up)
    walls_above = set()
    for a in m.areas.values():
        if a.type == "Wall":
            zs = [m.points[p].z for p in a.points if p in m.points]
            for p in a.points:
                if p in m.points and zs and max(zs) > m.points[p].z + 1e-9:
                    walls_above.add(p)
    sup_at = {round(s.station, 9): s for s in line.supports}
    for st, (kind, w, gd) in sups.items():
        if st < lo - 1e-9 or st > hi + 1e-9:
            continue
        p = sup_at.get(round(st, 9))
        pt = p.point if p is not None else None
        below = kind in ("column", "wall") and (pt in upper or kind == "wall")
        above = (pt in lower) or (kind == "wall" and pt in walls_above)
        out["supports"].append({"st": st, "kind": kind, "w": w, "gd": gd, "below": below, "above": above,
                                "w_above": lower.get(pt, w)})
    # columns standing on the beam (not supports: loads on it)
    sup_pts = {s.point for s in line.supports}
    for k, pt in enumerate(line.points):
        st = line.stations[k]
        if pt in lower and pt not in sup_pts and lo - 1e-9 <= st <= hi + 1e-9:
            out["planted"].append({"st": st, "w": lower[pt]})
    out["grids"] = [(st, name) for st, name in grid_crossings(m, line) if lo - 1e-9 <= st <= hi + 1e-9]
    # the spans: theirs, the ones shown, the one picked
    faces = {round(st, 9): (w / 2 / L if kind != "restraint" else 0.0) for st, (kind, w, _gd) in sups.items()}
    top_bounds, bot_bounds, sti_bounds = set(), set(), set()
    for k, g in enumerate(segs):
        if g.end < lo - 1e-9 or g.start > hi + 1e-9:
            continue
        sp = Span(line, k)
        mine = sp.key() in keys
        r = values.get(sp.key()) if mine else read_span(m, sp)
        out["spans"].append({"a": g.start, "b": g.end, "mine": mine, "current": sp.key() == current_key,
                             "label": (r.label or "") if r is not None else None, "kind": g.kind})
        if r is None:
            continue
        ends = end_info(m, sp, r)
        L_ = g.length
        cover = r.cover * L
        sec = m.frame_sections.get(section_of(sp.frames[0]))
        top_parts = zone_layout(m, sp, r, ends)
        bot_parts = bottom_layout(m, sp, r, ends)
        sti_parts = stirrup_layout(m, sp, r, (faces.get(round(g.start, 9), 0.0), faces.get(round(g.end, 9), 0.0)),
                                   ends)

        def end_of(st, side, top_side):
            """(the station a bar ends at, hooked?) at the span end ``st``: into the far face of
            an end support (less the cover) with a hook; at the tip of a cantilever, the cover
            off the end (top bars hooked down); else on at the support's centre."""
            info = ends[0] if abs(st - g.start) < 1e-9 else ends[1] if abs(st - g.end) < 1e-9 else None
            if info is None:
                return st, False
            if info["kind"] == FREE:
                return st + side * (-cover / L), top_side
            at_line_end = abs(st) < 1e-9 or abs(st - line.length) < 1e-9
            if at_line_end or (info["next"] is None):
                w = sups.get(round(st, 9), ("", 0.0, 0.0))[1]
                return st + side * max(w / 2 - cover, 0.0) / L, True
            return st, False

        for top_side, parts, layers_of in ((True, top_parts, lambda z: z.top_layers()),
                                           (False, bot_parts, lambda z: z.bottom_layers())):
            for zk, a, b in parts:
                z = r.zones.get(zk)
                if z is None:
                    continue
                dt = diam.get(z.stirrup_size, 0.009)
                for li, (layer, off, dmax) in enumerate(_layers_offsets(layers_of(z), diam, cover, dt)):
                    gs = layer.groups()
                    a_, hook_a = end_of(a, -1, top_side)
                    b_, hook_b = end_of(b, 1, top_side)
                    def hook_of(size):  # (a standard 90-degree hook: its bend's centre-line radius, extension)
                        dbs = diam.get(size, 0.016)
                        hk = hooks_of(m, size, dbs)
                        return {"R": (hk["bend"] + dbs) / 2, "ext": hk["ext90"]}
                    if li == 0:
                        out["bars"].append({"a": a_, "b": b_, "top": top_side, "off": off,
                                            "db": diam.get(gs[0][1], 0.016), "inset": False, "mine": mine,
                                            "hook_a": hook_a, "hook_b": hook_b, "zone": zk, **hook_of(gs[0][1])})
                        if len(gs) > 1:
                            big = max((sz for _n, sz in gs[1:]), key=lambda sz: diam.get(sz, 0.016))
                            out["bars"].append({"a": a_, "b": b_, "top": top_side, "off": off,
                                                "db": diam.get(big, 0.016), "inset": True,
                                                "mine": mine, "hook_a": hook_a, "hook_b": hook_b, "zone": zk,
                                                **hook_of(big)})
                    else:
                        big = max((sz for _n, sz in gs), key=lambda sz: diam.get(sz, 0.016))
                        out["bars"].append({"a": a_, "b": b_, "top": top_side, "off": off, "db": dmax,
                                            "inset": False, "mine": mine, "hook_a": hook_a, "hook_b": hook_b,
                                            "zone": zk, **hook_of(big)})
                if mine:
                    text = (z.top_text() if top_side else z.bottom_text()) or "-"
                    out["labels"].append({"a": a, "b": b, "row": "top" if top_side else "bottom", "text": text,
                                          "color": zone_color(sp, zk)})
                    (top_bounds if top_side else bot_bounds).update({round(a, 9), round(b, 9)})
        # the stirrups: from 50 mm off a support's face to 50 mm off the other, each at the
        # spacing of the zone it starts in (the last one 50 mm off the face)
        s_lo = g.start + (faces.get(round(g.start, 9), 0.0) + 0.05 / L if ends[0]["kind"] != FREE else 0.05 / L)
        s_hi = g.end - (faces.get(round(g.end, 9), 0.0) + 0.05 / L if ends[1]["kind"] != FREE else 0.05 / L)

        def zone_at(st):
            for zk, a, b in sti_parts:
                if a - 1e-9 <= st <= b + 1e-9:
                    return zk, r.zones.get(zk)
            return None, None
        st = s_lo
        stations = []
        guard = 0
        while st <= s_hi + 1e-9 and guard < 5000:
            guard += 1
            zk, z = zone_at(st)
            if z is None or not z.stirrup_size or z.stirrup_spacing <= 0:
                nxt = min([a for _k, a, _b in sti_parts if a > st + 1e-9] or [s_hi + 1])
                st = nxt
                continue
            stations.append((st, z))
            st += z.stirrup_spacing
        if stations and s_hi - stations[-1][0] > 1e-6:
            zk, z = zone_at(s_hi)
            if z is not None and z.stirrup_size and z.stirrup_spacing > 0:
                stations.append((s_hi, z))
        for st_, z in stations:
            out["stirrups"].append({"st": st_, "mine": mine, "cover": cover, "dt": diam.get(z.stirrup_size, 0.009),
                                    "spacing": z.stirrup_spacing})
        if mine:
            for zk, a, b in sti_parts:
                z = r.zones.get(zk)
                if z is not None and z.stirrup_size:
                    legs = f"{z.stirrup_legs}L-" if z.stirrup_legs and z.stirrup_legs != 2 else ""
                    out["labels"].append({"a": a, "b": b, "row": "stirrup", "color": zone_color(sp, zk),
                                          "text": f"{legs}{z.stirrup_size}@{_fmt(z.stirrup_spacing * L * 1000)}"})
                sti_bounds.update({round(a, 9), round(b, 9)})
            # the sections: a cut in each zone (at a support: between it and where its bars stop)
            for zk in ([("mid")] if sp.kind == "cantilever" else ["start", "mid", "end"]):
                if sp.kind == "cantilever":
                    st_c = (g.start + g.end) / 2
                elif zk == "mid":
                    st_c = (g.start + g.end) / 2
                else:
                    tp = next(b - a for k_, a, b in top_parts if k_ == zk)
                    bp = next(b - a for k_, a, b in bot_parts if k_ == zk)
                    face = faces.get(round(g.start if zk == "start" else g.end, 9), 0.0)
                    d_ = face + max(min(tp, bp) - face, 0.0) / 2
                    st_c = g.start + d_ if zk == "start" else g.end - d_
                out["cuts"].append({"st": st_c, "num": numbers.get((sp.key(), zk), 0), "color": zone_color(sp, zk),
                                    "key": (sp.key(), zk)})
    # (2026-12-15) the bars placed by hand: each at its height, from its start to its end, its
    # hooks (90 / 180 degrees down or up; "in" - across: a mark at its end)
    from ..model.beam_rebar import line_hand_bars, mid_depth_offset
    shown_values = {k: values.get(k) for k in keys}
    out["hand"] = []
    for e in line_hand_bars(m, line, shown_values):
        if e["b"] < lo - 1e-9 or e["a"] > hi + 1e-9:
            continue
        bar = e["bar"]
        dbs = diam.get(bar.size, 0.0)
        if dbs <= 0:
            continue
        hk = hooks_of(m, bar.size, dbs)
        off = mid_depth_offset(m, e["span"])  # (a Section Designer section: placed from its centroid)
        out["hand"].append({"a": e["a"], "b": e["b"], "y2": bar.y2 * L - off, "db": dbs, "mine": e["span"].key() in keys,
                            "R": (hk["bend"] + dbs) / 2, "ext": hk["ext90"], "ext180": hk["ext180"],
                            "hooks": [(bar.start_hook, bar.hook_dir(0)), (bar.end_hook, bar.hook_dir(1))],
                            "key": (e["span"].key(), e["i"])})
    # (2026-12-15) the stirrups / ties placed by hand: each at its spacing, as high as its corners go
    from ..model.beam_rebar import line_hand_ties, tie_stations
    out["hand_ties"] = []
    for e in line_hand_ties(m, line, shown_values):
        if e["b"] < lo - 1e-9 or e["a"] > hi + 1e-9:
            continue
        tie = e["tie"]
        dt = diam.get(tie.size, 0.0)
        if dt <= 0 or len(tie.y2) < 2:
            continue
        off = mid_depth_offset(m, e["span"])
        out["hand_ties"].append({"stations": tie_stations(e["a"], e["b"], tie.spacing), "dt": dt,
                                 "y_hi": max(tie.y2) * L - off, "y_lo": min(tie.y2) * L - off,
                                 "mine": e["span"].key() in keys, "key": (e["span"].key(), e["i"])})
    # the dimension chains: the top bars' reaches, the spans, the bottom bars, the stirrups
    def chain(bounds, where, color):
        b = sorted(bounds)
        if len(b) > 1:
            out["chains"].append({"stations": b, "texts": [(y - x) for x, y in zip(b, b[1:])], "where": where,
                                  "color": color})
    chain(top_bounds, "top", None)
    sb = sorted({round(s["a"], 9) for s in out["spans"]} | {round(s["b"], 9) for s in out["spans"]})
    if len(sb) > 1:
        out["chains"].append({"stations": sb, "texts": [(y - x) for x, y in zip(sb, sb[1:])], "where": "spans",
                              "color": None})
    chain(bot_bounds, "bottom", None)
    chain(sti_bounds, "stirrups", "#7f8790")
    return out


HAND_COLOR = "#8e44ad"  # (2026-12-15) the bars placed by hand


def draw_hand_bars(p: QtGui.QPainter, bars, X, depth_at, y_top: float, s: float, color, selected=None):
    """(2026-12-15) The bars placed by hand in an elevation: ``X`` station -> px, ``depth_at``
    station -> the beam's depth there (m), ``y_top`` the px of the beam's top, ``s`` px per m;
    ``selected``: the key of a bar drawn stronger."""
    for bar in bars:
        col = QtGui.QColor(color)
        if not bar["mine"]:
            col.setAlpha(90)
        strong = selected is not None and bar.get("key") == selected
        p.setPen(_pen(col, max(1.6, bar["db"] * s) + (2.0 if strong else 0.0)))
        mid = (bar["a"] + bar["b"]) / 2
        y = y_top + (depth_at(mid) / 2 - bar["y2"]) * s
        R, ext = bar["R"] * s, bar["ext"] * s
        xa, xb = X(bar["a"]), X(bar["b"])
        cut_a = R if bar["hooks"][0][0] in ("90", "180") and bar["hooks"][0][1] != "in" else 0.0
        cut_b = R if bar["hooks"][1][0] in ("90", "180") and bar["hooks"][1][1] != "in" else 0.0
        p.drawLine(QtCore.QPointF(xa + cut_a, y), QtCore.QPointF(xb - cut_b, y))
        for x, (kind, dirn), side in ((xa, bar["hooks"][0], -1), (xb, bar["hooks"][1], 1)):
            if kind not in ("90", "180"):
                continue
            if dirn == "in":  # (across: seen end-on - a ring at the end)
                p.drawEllipse(QtCore.QPointF(x, y), max(3.0, R * 0.6), max(3.0, R * 0.6))
                continue
            down = dirn == "down"
            if kind == "90":
                _hook(p, x, y, R, ext, side, down)
            else:  # (180: a half circle and its extension back along the bar)
                v = 1.0 if down else -1.0
                rect = QtCore.QRectF(x - side * R - R, y + v * R - R, 2 * R, 2 * R)
                path = QtGui.QPainterPath()
                path.moveTo(x - side * R, y)
                path.arcTo(rect, 90.0 if down else 270.0, (-180.0 if side > 0 else 180.0) * (1.0 if down else -1.0))
                path.lineTo(x - side * R - side * bar["ext180"] * s, y + v * 2 * R)
                p.save()
                p.setBrush(QtCore.Qt.NoBrush)
                p.drawPath(path)
                p.restore()


def draw_hand_ties(p: QtGui.QPainter, ties, X, depth_at, y_top: float, s: float, color):
    """(2026-12-15) The stirrups / ties placed by hand in an elevation: a line at each station, from
    its highest corner to its lowest (each a bar's half and the tie's half beyond)."""
    for t in ties:
        col = QtGui.QColor(color)
        if not t["mine"]:
            col.setAlpha(90)
        p.setPen(_pen(col, max(0.9, t["dt"] * s)))
        ext = 0.008 + t["dt"] / 2  # (round the bars: about a bar's half and the tie's)
        for st in t["stations"]:
            half = depth_at(st) / 2
            ya, yb = y_top + (half - t["y_hi"] - ext) * s, y_top + (half - t["y_lo"] + ext) * s
            p.drawLine(QtCore.QPointF(X(st), ya), QtCore.QPointF(X(st), yb))


def _hook(p: QtGui.QPainter, x: float, y: float, R: float, ext: float, side: int, down: bool):
    """A bar's 90-degree hook drawn at its end ``x`` (the bend's outside line there): the arc of
    centre-line radius R from the bar at height y, turned down (or up), then the extension."""
    path = QtGui.QPainterPath()
    v = 1.0 if down else -1.0  # (screen y grows downwards)
    cx, cy = x - side * R, y + v * R
    rect = QtCore.QRectF(cx - R, cy - R, 2 * R, 2 * R)
    # (Qt angles: 0 at 3 o'clock, counter-clockwise; the bar meets the circle at 12 or 6 o'clock)
    start = 90.0 if down else 270.0
    sweep = (-90.0 if side > 0 else 90.0) * (1.0 if down else -1.0)
    path.arcMoveTo(rect, start)
    path.arcTo(rect, start, sweep)
    path.lineTo(x, y + v * (R + ext))
    p.save()
    p.setBrush(QtCore.Qt.NoBrush)
    p.drawPath(path)
    p.restore()


class SpanElevationView(QtWidgets.QWidget):
    """Draws :func:`build_drawing` - to one scale both ways (as large as the height allows, or
    the whole range in the width: ``fit``); a long one is wider than the window (scrolled)."""

    picked = QtCore.Signal(float)  # (a click: the station under it)

    resized = QtCore.Signal()  # (its size changed: the view's place to check)

    ROWS_TOP = 84  # px over the beam's column stubs: grid bubbles, the top bars' chain, the cuts, labels
    ROWS_BOTTOM = 96  # px under them: bottom bars, stirrups, the chains (kept tight: a small window)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(240)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.d: dict = {}
        self.kl, self.ul = 1.0, "m"
        self.fit = False
        self.x_map = (0.0, 1.0)
        self.problems: dict = {}  # (span key, zone) -> problem texts

    def set_problems(self, problems: dict):
        """(2026-12-11) The sections a check found wrong: a red ring round each in the drawing,
        its problems as the tooltip there."""
        self.problems = {k: list(v) for k, v in problems.items() if v}
        self._rings = []
        self.update()

    def event(self, ev):
        if ev.type() == QtCore.QEvent.ToolTip:
            pos = ev.position() if hasattr(ev, "position") else QtCore.QPointF(ev.pos())
            for rect, texts in getattr(self, "_rings", []):
                if rect.contains(pos):
                    QtWidgets.QToolTip.showText(ev.globalPos(), "\n".join(texts), self)
                    return True
            QtWidgets.QToolTip.hideText()
            ev.ignore()
            return True
        return super().event(ev)

    def set_data(self, d: dict, kl: float, ul: str):
        self.d, self.kl, self.ul = d, kl, ul
        self.update()

    # --- scale
    def _ends(self):
        """(m) the room past the range's ends: half the support there - the bars run into it
        and are hooked in it (2026-12-11: a wide column's far half was off the view)."""
        d = self.d
        lo, hi = d.get("range", (0.0, 1.0))
        sus = d.get("supports", [])
        pl = max([su["w"] / 2 for su in sus if abs(su["st"] - lo) < 1e-9] or [0.0])
        ph = max([su["w"] / 2 for su in sus if abs(su["st"] - hi) < 1e-9] or [0.0])
        return pl, ph

    def _metrics(self, width, height):
        d = self.d
        lo, hi = d.get("range", (0.0, 1.0))
        tm = d.get("to_m", 1.0)
        pl, ph = self._ends()
        Lm = max((hi - lo) * tm + pl + ph, 1e-6)
        hmax = max([dd for *_x, dd in d.get("depths", [])] or [0.5])
        stub = max(0.4, 0.6 * hmax)
        avail_h = height - self.ROWS_TOP - self.ROWS_BOTTOM - 8
        s_h = max(avail_h / (hmax + 2 * stub), 5.0)
        s_w = (width - 60) / Lm
        return Lm, hmax, stub, s_w, s_h

    def content_width(self, viewport_w: int, height: int) -> int:
        if not self.d or self.fit:
            return viewport_w
        Lm, _h, _s, s_w, s_h = self._metrics(viewport_w, height)
        if s_w >= 0.9 * s_h:
            return viewport_w
        return int(Lm * s_h + 60)

    def current_map(self):
        """(x of station 0, px per station) at the view's present size - what the next paint
        draws (``x_map`` is the last paint's)."""
        if not self.d:
            return self.x_map
        lo = self.d["range"][0]
        tm = self.d["to_m"]
        Lm, _h, _s, s_w, s_h = self._metrics(self.width(), self.height())
        s = min(s_w, s_h)
        return 30 + (self.width() - 60 - Lm * s) / 2 + self._ends()[0] * s - lo * tm * s, tm * s

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self.resized.emit()

    def mousePressEvent(self, ev):
        x0, k = self.x_map
        if k > 0:
            self.picked.emit((ev.position().x() - x0) / k)
        super().mousePressEvent(ev)

    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        pal = self.palette()
        bg = pal.color(QtGui.QPalette.Base)
        fg = pal.color(QtGui.QPalette.Text)
        dark = bg.lightness() < 128
        concrete = QtGui.QColor(70, 74, 80) if dark else QtGui.QColor(226, 226, 220)
        r = self.rect()
        p.fillRect(r, bg)
        d = self.d
        if not d:
            return
        f = p.font()
        f.setPointSizeF(max(7.0, f.pointSizeF() - 1))
        p.setFont(f)
        fm = p.fontMetrics()
        dim = QtGui.QColor(fg)
        dim.setAlpha(170)
        faint = QtGui.QColor(fg)
        faint.setAlpha(70)
        lo, hi = d["range"]
        tm = d["to_m"]
        Lm, hmax, stub, s_w, s_h = self._metrics(self.width(), self.height())
        s = min(s_w, s_h)
        x0 = 30 + (self.width() - 60 - Lm * s) / 2 + self._ends()[0] * s - lo * tm * s

        def X(st):
            return x0 + st * tm * s
        self.x_map = (x0, tm * s)
        yb0 = self.ROWS_TOP + stub * s
        depths = d["depths"]

        def depth_at(st):
            for a, b, dd in depths:
                if a - 1e-9 <= st <= b + 1e-9:
                    return dd
            return hmax

        def Y1(st):
            return yb0 + depth_at(st) * s
        yB = yb0 + hmax * s
        # the span picked: a band behind it
        for sp in d["spans"]:
            if sp["current"]:
                band = QtGui.QColor(pal.color(QtGui.QPalette.Highlight))
                band.setAlpha(40)
                p.fillRect(QtCore.QRectF(X(max(sp["a"], lo)), yb0 - stub * s - 26, X(min(sp["b"], hi)) -
                                         X(max(sp["a"], lo)), (hmax + 2 * stub) * s + 52), band)
        # the grid lines: across the drawing, their bubbles at the top
        for st, name in d["grids"]:
            x = X(st)
            p.setPen(_pen(dim, 0.8, QtCore.Qt.DashDotLine))
            p.drawLine(QtCore.QPointF(x, 22), QtCore.QPointF(x, yB + stub * s + 6))
            rad = max(9.0, fm.horizontalAdvance(name) / 2 + 4)
            p.setPen(_pen(fg, 1.0))
            p.setBrush(bg)
            p.drawEllipse(QtCore.QPointF(x, 12), rad, 10)
            p.setBrush(QtCore.Qt.NoBrush)
            p.drawText(QtCore.QRectF(x - rad, 2, 2 * rad, 20), QtCore.Qt.AlignCenter, name)
        # concrete: the beam pieces, the columns below / above, walls; a column on the beam
        body = QtGui.QPainterPath()
        body.setFillRule(QtCore.Qt.WindingFill)  # (overlaps filled, not cut out)
        for a, b, dd in depths:
            body.addRect(QtCore.QRectF(X(a), yb0, (b - a) * tm * s, dd * s))
        breaks = []
        for su in d["supports"]:
            x, w = X(su["st"]), su["w"] * s
            if su["kind"] in ("column", "wall"):
                if su["below"]:
                    body.addRect(QtCore.QRectF(x - w / 2, yb0, w, (hmax + stub) * s))
                    breaks.append((x, w, yB + stub * s))
                if su["above"]:
                    wa = su["w_above"] * s
                    body.addRect(QtCore.QRectF(x - wa / 2, yb0 - stub * s, wa, stub * s + 1))
                    breaks.append((x, wa, yb0 - stub * s))
        for pl in d["planted"]:
            x, w = X(pl["st"]), pl["w"] * s
            body.addRect(QtCore.QRectF(x - w / 2, yb0 - stub * s, w, stub * s + 1))
            breaks.append((x, w, yb0 - stub * s))
        body = body.simplified()
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(concrete)
        p.drawPath(body)
        p.setBrush(QtCore.Qt.NoBrush)
        p.setPen(_pen(fg, 1.3))
        p.drawPath(body)
        for x, w, y in breaks:  # (the column goes on: a break line across it)
            p.setPen(_pen(bg, 3.0))
            p.drawLine(QtCore.QPointF(x - w / 2 + 1, y), QtCore.QPointF(x + w / 2 - 1, y))
            p.setPen(_pen(fg, 1.0))
            p.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(x - w / 2 - 5, y), QtCore.QPointF(x - 3, y),
                                            QtCore.QPointF(x - 1, y - 4), QtCore.QPointF(x + 1, y + 4),
                                            QtCore.QPointF(x + 3, y), QtCore.QPointF(x + w / 2 + 5, y)]))
        for su in d["supports"]:
            x = X(su["st"])
            if su["kind"] == "beam":  # (a girder carrying the line, cut: hatched)
                rc = QtCore.QRectF(x - su["w"] * s / 2, yb0, su["w"] * s, max(su["gd"], depth_at(su["st"])) * s)
                p.setBrush(QtGui.QBrush(dim, QtCore.Qt.BDiagPattern))
                p.setPen(_pen(fg, 1.2))
                p.drawRect(rc)
                p.setBrush(QtCore.Qt.NoBrush)
            elif su["kind"] == "restraint":
                yy = Y1(su["st"])
                p.setPen(_pen(fg, 1.2))
                p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(x, yy), QtCore.QPointF(x - 9, yy + 14),
                                               QtCore.QPointF(x + 9, yy + 14)]))
        # the beam cut off where the drawing stops (the spans beyond go on)
        for st, edge in ((lo, -1), (hi, 1)):
            cut = any(sp["a"] < st - 1e-9 for sp in d["spans"]) if edge < 0 else \
                any(sp["b"] > st + 1e-9 for sp in d["spans"])
            if cut:
                x = X(st)
                p.setPen(_pen(bg, 3.0))
                p.drawLine(QtCore.QPointF(x, yb0 - 1), QtCore.QPointF(x, Y1(st) + 1))
                p.setPen(_pen(fg, 1.0))
                yy, hh = yb0, Y1(st) - yb0
                p.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(x, yy - 5), QtCore.QPointF(x, yy + hh * 0.4),
                                                QtCore.QPointF(x - 4, yy + hh * 0.45), QtCore.QPointF(x + 4, yy + hh * 0.55),
                                                QtCore.QPointF(x, yy + hh * 0.6), QtCore.QPointF(x, yy + hh + 5)]))
        # the stirrups
        tie_col = QtGui.QColor("#9aa3ab" if dark else "#7f8790")
        for t in d["stirrups"]:
            if not (lo - 1e-9 <= t["st"] <= hi + 1e-9):
                continue
            if t["spacing"] * tm * s < 2.5 and t["mine"]:
                if int(round((t["st"] - lo) * tm * s)) % 3:
                    continue  # (closer than the screen can show: thinned)
            xx = X(t["st"])
            p.setPen(_pen(tie_col if t["mine"] else faint, max(0.7, t["dt"] * s)))
            p.drawLine(QtCore.QPointF(xx, yb0 + (t["cover"] + t["dt"] / 2) * s),
                       QtCore.QPointF(xx, Y1(t["st"]) - (t["cover"] + t["dt"] / 2) * s))
        # the bars as they run
        bar_col = QtGui.QColor("#e74c3c" if dark else "#c0392b")
        bar_other = QtGui.QColor(bar_col)
        bar_other.setAlpha(80)
        p.save()
        # (clipped to the range shown - and, at the line's ends, the support there: the bars run
        # into its far face and are hooked in it - 2026-12-11, the hooks were cut off)
        pad_lo = max([su["w"] / 2 for su in d["supports"] if abs(su["st"] - lo) < 1e-9] or [0.0]) * s
        pad_hi = max([su["w"] / 2 for su in d["supports"] if abs(su["st"] - hi) < 1e-9] or [0.0]) * s
        p.setClipRect(QtCore.QRectF(X(lo) - pad_lo - 2, 0, X(hi) - X(lo) + pad_lo + pad_hi + 4, self.height()))
        for bar in d["bars"]:
            col = bar_col if bar["mine"] else bar_other
            inset = max(3.0, 0.5 * bar["db"] * s + 2) if bar["inset"] else 0.0
            p.setPen(_pen(col, max(1.4, bar["db"] * s)))
            a, b = bar["a"], bar["b"]
            # a standard 90-degree hook at a hooked end: bent at its least inside diameter (centre
            # line radius R), then its extension past the bend - top bars turned down, bottom up
            R = bar.get("R", 3.5 * bar["db"]) * s
            ext = bar.get("ext", 12 * bar["db"]) * s
            cut_a, cut_b = (R if bar["hook_a"] else 0.0), (R if bar["hook_b"] else 0.0)
            if bar["top"]:
                y = yb0 + bar["off"] * s + inset
                p.drawLine(QtCore.QPointF(X(a) + cut_a, y), QtCore.QPointF(X(b) - cut_b, y))
                for st, h, side in ((a, bar["hook_a"], -1), (b, bar["hook_b"], 1)):
                    if h:
                        _hook(p, X(st), y, R, ext, side, down=True)
            else:
                # (along the soffit: each depth piece - the end ones on into the supports there;
                # a hooked bottom bar bent inside the top bar's hook: two bars in)
                ia = 2 * bar["db"] * s if bar["hook_a"] else 0.0
                ib = 2 * bar["db"] * s if bar["hook_b"] else 0.0
                for i, (pa, pb, dd) in enumerate(depths):
                    pa = a if i == 0 and a < pa else pa
                    pb = b if i == len(depths) - 1 and b > pb else pb
                    qa, qb = max(a, pa), min(b, pb)
                    if qb <= qa + 1e-12:
                        continue
                    y = yb0 + dd * s - bar["off"] * s - inset
                    xa = X(qa) + (cut_a + ia if abs(qa - a) < 1e-12 else 0.0)
                    xb = X(qb) - (cut_b + ib if abs(qb - b) < 1e-12 else 0.0)
                    p.drawLine(QtCore.QPointF(xa, y), QtCore.QPointF(xb, y))
                for st, h, side, i_ in ((a, bar["hook_a"], -1, ia), (b, bar["hook_b"], 1, ib)):
                    if h:
                        y = Y1(min(max(st, lo), hi)) - bar["off"] * s - inset
                        _hook(p, X(st) - side * i_, y, R, ext, side, down=False)
            # (a straight bar that stops in the span: its line simply ends - no tick or stroke)
        draw_hand_ties(p, d.get("hand_ties", ()), X, depth_at, yb0, s, HAND_COLOR)
        draw_hand_bars(p, d.get("hand", ()), X, depth_at, yb0, s, HAND_COLOR, getattr(self, "hand_selected", None))
        p.restore()
        # the labels: top bars over the beam, bottom bars and stirrups under it
        y_top_lab = self.ROWS_TOP - 18
        y_bot_lab = yB + stub * s + 4
        base = p.font()
        for lab in d["labels"]:
            w = X(lab["b"]) - X(lab["a"])
            # (a narrow part: a smaller font before anything is cut - cut last, never silently)
            fnt, t = QtGui.QFont(base), lab["text"]
            while QtGui.QFontMetricsF(fnt).horizontalAdvance(t) > w - 2 and fnt.pointSizeF() > 6.5:
                fnt.setPointSizeF(fnt.pointSizeF() - 0.5)
            p.setFont(fnt)
            fmx = QtGui.QFontMetrics(fnt)
            if fmx.horizontalAdvance(t) > w - 2:
                t = fmx.elidedText(t, QtCore.Qt.ElideRight, max(8, int(w - 2)))
            p.setPen(QtGui.QColor(lab["color"]))
            y = {"top": y_top_lab, "bottom": y_bot_lab, "stirrup": y_bot_lab + 14}[lab["row"]]
            p.drawText(QtCore.QRectF(X(lab["a"]), y, w, 14), QtCore.Qt.AlignCenter, t)
        p.setFont(base)
        # the sections: a numbered diamond over a dashed cut
        y_mark = y_top_lab - 14
        for c in d["cuts"]:
            xm = X(c["st"])
            col = QtGui.QColor(c["color"])
            p.setPen(_pen(col, 0.9, QtCore.Qt.DashLine))
            p.drawLine(QtCore.QPointF(xm, y_mark + 9), QtCore.QPointF(xm, Y1(c["st"]) + 4))
            p.setPen(_pen(col, 1.3))
            p.setBrush(QtGui.QColor(bg))
            p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(xm, y_mark - 9), QtCore.QPointF(xm + 10, y_mark),
                                           QtCore.QPointF(xm, y_mark + 9), QtCore.QPointF(xm - 10, y_mark)]))
            p.setBrush(QtCore.Qt.NoBrush)
            p.drawText(QtCore.QRectF(xm - 10, y_mark - 9, 20, 18), QtCore.Qt.AlignCenter, str(c["num"]))
        # the spans beyond: their tag (or N.A) in a box
        for sp in d["spans"]:
            if sp["mine"]:
                continue
            a, b = max(sp["a"], lo), min(sp["b"], hi)
            w = X(b) - X(a)
            t = sp["label"] if sp["label"] else ("no tag" if sp["label"] == "" else "N.A")
            bw = min(w - 4, fm.horizontalAdvance(t) + 12)
            if bw > 10:
                rc = QtCore.QRectF(X((a + b) / 2) - bw / 2, y_mark - 8, bw, 16)
                p.setPen(_pen(dim, 1.0, QtCore.Qt.DashLine))
                p.drawRoundedRect(rc, 4, 4)
                p.setPen(dim)
                p.drawText(rc, QtCore.Qt.AlignCenter, fm.elidedText(t, QtCore.Qt.ElideRight, int(bw - 4)))
        # the dimension chains
        rows = {"top": y_mark - 16, "spans": y_bot_lab + 46, "bottom": y_bot_lab + 66, "stirrups": y_bot_lab + 86}
        for ch in d["chains"]:
            y = rows[ch["where"]]
            col = QtGui.QColor(ch["color"]) if ch["color"] else dim
            st_ = [min(max(x, lo), hi) for x in ch["stations"]]
            p.setPen(_pen(col, 0.8))
            p.drawLine(QtCore.QPointF(X(st_[0]) - 6, y), QtCore.QPointF(X(st_[-1]) + 6, y))
            for x in st_:
                p.drawLine(QtCore.QPointF(X(x) - 3.5, y + 3.5), QtCore.QPointF(X(x) + 3.5, y - 3.5))
                p.drawLine(QtCore.QPointF(X(x), y - 6), QtCore.QPointF(X(x), y + 6))
            for (a, b), v in zip(zip(st_, st_[1:]), ch["texts"]):
                w = X(b) - X(a)
                t = ("L = " if ch["where"] == "spans" else "") + length_text(v * self.kl, self.ul)
                if fm.horizontalAdvance(t) + 4 <= w:
                    p.drawText(QtCore.QRectF(X(a), y - 16, w, 14), QtCore.Qt.AlignCenter, t)
        p.setPen(dim)
        legend = f"[{self.ul}]"
        p.drawText(QtCore.QRectF(6, 2, 60, 14), QtCore.Qt.AlignLeft, legend)  # (the unit, top left)
        # the sections a check found wrong: a red ring round the cut, over the beam's depth
        from .reinforcement_views import problem_ring
        self._rings = []
        for c in d["cuts"]:
            texts = self.problems.get(c.get("key"))
            if not texts or not (lo - 1e-9 <= c["st"] <= hi + 1e-9):
                continue
            xm = X(c["st"])
            yt, yb_ = yb0, Y1(c["st"])
            ry = (yb_ - yt) / 2 + 14
            rx = max(22.0, ry * 0.8)
            ring = QtCore.QRectF(xm - rx, (yt + yb_) / 2 - ry, 2 * rx, 2 * ry)
            problem_ring(p, ring)
            self._rings.append((ring, texts))


class ElevationScroll(QtWidgets.QScrollArea):
    """The elevation in a sideways scroll: wider than the window when it is long."""

    def __init__(self, view: SpanElevationView, parent=None):
        super().__init__(parent)
        self.view = view
        self.setWidget(view)
        self.setWidgetResizable(True)
        self.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.setFrameShape(QtWidgets.QFrame.NoFrame)

    def update_width(self):
        vw = self.viewport().width()
        vh = self.height() - self.horizontalScrollBar().sizeHint().height() - 2
        need = self.view.content_width(vw, vh)
        self.view.setMinimumWidth(need if need > vw else 0)
        self.view.update()

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self.update_width()
