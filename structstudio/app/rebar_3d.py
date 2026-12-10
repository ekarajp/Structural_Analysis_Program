"""The bars of the model in 3-D (2026-12-10): where each bar and each stirrup / tie of the beams'
spans and of the columns lies, in model coordinates - for the 3-D rebar view (Design > Concrete
Frame Design > Show Rebar in 3D).

The same layout as the Rebar windows draw: the beams' top bars over their reach from each
support, the bottom bars between their cut-offs, the bars of a layer across the width at the
same clear gaps (``layer_xs``), the layers at their least gaps, hooks into the far face at the
ends of a line (a 90-degree hook of 12 db, drawn), the stirrups from 50 mm off a support's face at
each zone's spacing with their inner legs on the middle bars; the columns' bars around their
faces over the storey and their ties at the closer spacing over each end (seismic detailing) and
the column's own spacing between.  A drawing to look at the bars - not a bar bending schedule:
laps, bends and anchorage lengths beyond a member are not drawn."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..mesh.geometry import frame_axes
from .extrude import cardinal_offset, frame_ends, section_profile

HOOK_DB = 12.0  # a standard 90-degree hook's extension (ACI 318-19 Table 25.3.1), x db


class Bars:
    """Polylines in model coordinates by kind: "long" (longitudinal bars), "tie" (stirrups and
    ties) - each (points (n, 3), diameter m, the frame it belongs to: a span's first frame);
    and the frames drawn."""

    def __init__(self):
        self.long: List[tuple] = []
        self.tie: List[tuple] = []
        self.frames: List[str] = []

    def count(self) -> int:
        return len(self.long) + len(self.tie)


class _Place:
    """A frame's section frame: the point at a fraction t of its length, then (y2, y3) of the
    section (from the profile's centre; y3 by the beam line's direction when ``sign`` -1)."""

    def __init__(self, model, name: str, sign: float = 1.0):
        f = model.frames[name]
        self.a, self.b = frame_ends(model, f)
        self.ax = frame_axes(self.a, self.b, f.angle)
        sec = model.frame_sections.get(f.section)
        self.pieces = section_profile(sec)
        cp = f.display_cardinal
        if cp is None:
            cp = 8 if (f.type == "Beam" and model.grid_mode == "story") else f.cardinal_point
        self.off = cardinal_offset(self.pieces, cp) if self.pieces else np.zeros(2)
        if self.pieces:
            allp = np.vstack(self.pieces)
            self.lo, self.hi = allp.min(axis=0), allp.max(axis=0)
        else:
            self.lo = self.hi = np.zeros(2)
        self.sign = sign

    def at(self, t: float, y2: float, y3: float) -> np.ndarray:
        p = self.a + t * (self.b - self.a)
        return p + (y2 - self.off[0]) * self.ax[1] + (y3 * self.sign - self.off[1]) * self.ax[2]


def _sizes(model) -> Dict[str, float]:
    L = model.units.factor("length")
    return {n: rs.diameter * L for n, rs in model.rebar_sizes.items()}


# ------------------------------------------------------------------------------- beams
def _beam_line_bars(model, line, out: Bars, only: Optional[set]):
    from ..model.beam_rebar import FREE, Span, bottom_layout, end_info, read_span, stirrup_layout, zone_layout
    from ..model.reinforcement import layer_xs, leg_bars, spread_legs
    from .beam_elevation import _layers_offsets
    from .reinforcement_dialogs import support_geometry
    m = model
    L = m.units.factor("length")
    diam = _sizes(m)
    sups = support_geometry(m, line)
    faces = {round(st, 9): (w / 2 / L if kind != "restraint" else 0.0) for st, (kind, w, _gd) in sups.items()}
    places = {}
    for k, f in enumerate(line.frames):
        fr = m.frames[f]
        fwd = fr.point_i == line.points[k]
        try:
            places[f] = (_Place(m, f, 1.0 if fwd else -1.0), fwd, line.stations[k], line.stations[k + 1])
        except (ValueError, KeyError):
            continue

    def where(st: float):
        """(place, t) of station ``st`` (beyond the line's ends: its first / last frame, on)."""
        best = None
        for f in line.frames:
            if f not in places:
                continue
            pl, fwd, s0, s1 = places[f]
            if s0 - 1e-9 <= st <= s1 + 1e-9:
                best = places[f]
                break
        if best is None:
            ends = [places[f] for f in line.frames if f in places]
            if not ends:
                return None, 0.0
            best = ends[0] if st < ends[0][2] else ends[-1]
        pl, fwd, s0, s1 = best
        t = (st - s0) / ((s1 - s0) or 1.0)
        return pl, (t if fwd else 1.0 - t)

    def run(a: float, b: float, y2_of, y3: float) -> List[np.ndarray]:
        """The points of a bar from station a to b (a corner at each frame end between)."""
        sts = [a] + [s for s in line.stations[1:-1] if a + 1e-9 < s < b - 1e-9] + [b]
        pts = []
        for st in sts:
            pl, t = where(st)
            if pl is not None:
                pts.append(pl.at(t, y2_of(pl), y3))
        return pts

    for k, g in enumerate(line.segments):
        sp = Span(line, k)
        if only is not None and not (set(sp.frames) & only):
            continue
        r = read_span(m, sp)
        if r is None or not sp.frames or sp.frames[0] not in places:
            continue
        out.frames.extend(f for f in sp.frames if f not in out.frames)
        owner = sp.frames[0]
        sec = m.frame_sections.get(m.frames[sp.frames[0]].section)
        width = (sec.t2 or 0.0) * L if sec is not None else 0.3
        ends = end_info(m, sp, r)
        cover = r.cover * L
        top_parts = zone_layout(m, sp, r, ends)
        bot_parts = bottom_layout(m, sp, r, ends)
        sti_parts = stirrup_layout(m, sp, r, (faces.get(round(g.start, 9), 0.0), faces.get(round(g.end, 9), 0.0)),
                                   ends)

        def end_of(st, side, top_side):
            info = ends[0] if abs(st - g.start) < 1e-9 else ends[1] if abs(st - g.end) < 1e-9 else None
            if info is None:
                return st, False
            if info["kind"] == FREE:
                return st + side * (-cover / L), top_side
            if abs(st) < 1e-9 or abs(st - line.length) < 1e-9 or info["next"] is None:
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
                for layer, off, _dmax in _layers_offsets(layers_of(z), diam, cover, dt):
                    dias = layer.diameters(lambda s: diam.get(s, 0.016))
                    a_, hook_a = end_of(a, -1, top_side)
                    b_, hook_b = end_of(b, 1, top_side)
                    y2 = (lambda pl, o=off: pl.hi[0] - o / L) if top_side else (lambda pl, o=off: pl.lo[0] + o / L)
                    for x, db in zip(layer_xs(width, cover, dt, dias), dias):
                        pts = run(a_, b_, y2, x / L)
                        if len(pts) < 2:
                            continue
                        turn = -1.0 if top_side else 1.0  # (top bars hooked down, bottom bars up)
                        hook = HOOK_DB * db / L
                        if hook_a:
                            pl, _t = where(a_)
                            pts.insert(0, pts[0] + turn * hook * pl.ax[1])
                        if hook_b:
                            pl, _t = where(b_)
                            pts.append(pts[-1] + turn * hook * pl.ax[1])
                        out.long.append((np.array(pts), db, owner))

        # the stirrups: from 50 mm off a support's face to 50 mm off the other, each at the
        # spacing of the zone it starts in (as the elevation draws them)
        s_lo = g.start + (faces.get(round(g.start, 9), 0.0) + 0.05 / L if ends[0]["kind"] != FREE else 0.05 / L)
        s_hi = g.end - (faces.get(round(g.end, 9), 0.0) + 0.05 / L if ends[1]["kind"] != FREE else 0.05 / L)

        def zone_at(st):
            for zk, a, b in sti_parts:
                if a - 1e-9 <= st <= b + 1e-9:
                    return r.zones.get(zk)
            return None
        stations, st, guard = [], s_lo, 0
        while st <= s_hi + 1e-9 and guard < 5000:
            guard += 1
            z = zone_at(st)
            if z is None or not z.stirrup_size or z.stirrup_spacing <= 0:
                st = min([a for _k, a, _b in sti_parts if a > st + 1e-9] or [s_hi + 1])
                continue
            stations.append((st, z))
            st += z.stirrup_spacing
        if stations and s_hi - stations[-1][0] > 1e-6:
            z = zone_at(s_hi)
            if z is not None and z.stirrup_size and z.stirrup_spacing > 0:
                stations.append((s_hi, z))
        for st, z in stations:
            pl, t = where(st)
            if pl is None:
                continue
            dt = diam.get(z.stirrup_size, 0.009)
            c = (cover + dt / 2) / L
            y_t, y_b = pl.hi[0] - c, pl.lo[0] + c
            h3 = width / 2 / L - c
            ring = [pl.at(t, y_t, -h3), pl.at(t, y_t, h3), pl.at(t, y_b, h3), pl.at(t, y_b, -h3), pl.at(t, y_t, -h3)]
            out.tie.append((np.array(ring), dt, owner))
            inner = max(0, (z.stirrup_legs or 2) - 2)
            if inner:
                top1 = z.top_layers()[0].diameters(lambda s: diam.get(s, 0.016)) if z.top_layers() else []
                bot1 = z.bottom_layers()[0].diameters(lambda s: diam.get(s, 0.016)) if z.bottom_layers() else []
                cands = leg_bars(width, cover, dt, top1, bot1)
                xs = [(c_[0] + c_[1]) / 2 for c_ in cands]
                idx, _sym = spread_legs(xs, -width / 2 + cover, width / 2 - cover, inner)
                for i in idx:
                    out.tie.append((np.array([pl.at(t, y_t, xs[i] / L), pl.at(t, y_b, xs[i] / L)]), dt, owner))


# ------------------------------------------------------------------------------- columns
def _column_bars(model, name: str, out: Bars):
    from ..model.column_rebar import own_bars
    from ..model.seismic import column_end_ties
    m = model
    f = m.frames[name]
    r = own_bars(f)
    if r is None:
        return
    try:
        pl = _Place(m, name)
    except (ValueError, KeyError):
        return
    L = m.units.factor("length")
    sec = m.frame_sections.get(f.section)
    if sec is None or not sec.t3:
        return
    diam = _sizes(m)
    db = diam.get(r.bar_size, 0.0)
    td = diam.get(r.tie_size, 0.0)
    cover = (r.cover or 0.0) * L
    length = float(np.linalg.norm(pl.b - pl.a))  # (model units)
    if length <= 0:
        return
    out.frames.append(name)
    circular = (sec.shape or "").lower().startswith("circ")
    d2, d3 = sec.t3 * L, (sec.t2 or sec.t3) * L  # (along local 2, local 3; m)
    if circular:
        rc = d2 / 2 - cover - td - db / 2
        n = max(r.bars_total, 0)
        xy = [(rc * math.cos(2 * math.pi * i / n), rc * math.sin(2 * math.pi * i / n)) for i in range(n)]
    else:
        e2, e3 = d2 / 2 - cover - td - db / 2, d3 / 2 - cover - td - db / 2
        xy = []
        n2, n3 = max(r.bars_2, 2), max(r.bars_3, 2)
        for i in range(n2):  # (the faces parallel to local 2, corners included)
            y = -e2 + 2 * e2 * i / (n2 - 1)
            xy += [(y, -e3), (y, e3)]
        for j in range(1, n3 - 1):  # (the faces parallel to local 3, between the corners)
            x = -e3 + 2 * e3 * j / (n3 - 1)
            xy += [(-e2, x), (e2, x)]
    if db > 0:
        for y2, y3 in xy:
            out.long.append((np.array([pl.at(0.0, y2 / L, y3 / L), pl.at(1.0, y2 / L, y3 / L)]), db, name))
    if td <= 0 or not (r.tie_spacing or 0) > 0:
        return
    se, lb, lt = column_end_ties(m, name, r)
    if pl.a[2] > pl.b[2]:  # (drawn from the top down: its I end is the top)
        lb, lt = lt, lb
    s_mid = r.tie_spacing
    first, last = 0.05 / L, length - 0.05 / L
    sts, st, guard = [], first, 0
    while st <= last + 1e-9 and guard < 5000:
        guard += 1
        sts.append(st)
        in_end = se > 0 and (st < lb - 1e-9 or st > length - lt + 1e-9)
        st += se if in_end else s_mid
    if sts and last - sts[-1] > 1e-6:
        sts.append(last)
    c = (cover + td / 2)
    for st in sts:
        t = st / length
        if circular:
            rr = (d2 / 2 - c) / L
            ring = [pl.at(t, rr * math.cos(a), rr * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 25)]
            out.tie.append((np.array(ring), td, name))
            continue
        h2, h3 = (d2 / 2 - c) / L, (d3 / 2 - c) / L
        out.tie.append((np.array([pl.at(t, -h2, -h3), pl.at(t, h2, -h3), pl.at(t, h2, h3), pl.at(t, -h2, h3),
                                  pl.at(t, -h2, -h3)]), td, name))
        # cross ties: legs beyond 2 in each direction, on the bars between the corners
        for legs, n, across in ((r.tie_legs_2, max(r.bars_3, 2), True), (r.tie_legs_3, max(r.bars_2, 2), False)):
            inner = max(0, (legs or 2) - 2)
            if inner <= 0 or n < 3:
                continue
            e = (d3 / 2 - cover - td - db / 2) if across else (d2 / 2 - cover - td - db / 2)
            spots = [-e + 2 * e * j / (n - 1) for j in range(1, n - 1)]
            for j in range(1, inner + 1):
                want = -e + 2 * e * j / (inner + 1)
                x = min(spots, key=lambda s: abs(s - want)) / L
                if across:  # (a leg along local 2, at y3 = x)
                    out.tie.append((np.array([pl.at(t, -h2, x), pl.at(t, h2, x)]), td, name))
                else:
                    out.tie.append((np.array([pl.at(t, x, -h3), pl.at(t, x, h3)]), td, name))


# ------------------------------------------------------------------------------- all
def model_bars(model, frames: Optional[Sequence[str]] = None) -> Bars:
    """The bars of ``frames`` (None: every member with bars) - beams by their whole spans,
    columns one by one."""
    from ..model.beam_lines import beam_lines
    from ..model.beam_rebar import SpanRebar
    from ..model.column_rebar import ColumnRebar
    m = model
    names = list(m.frames) if frames is None else [n for n in frames if n in m.frames]
    beams = [n for n in names if m.frames[n].type != "Column" and isinstance(getattr(m.frames[n], "rebar", None),
                                                                              SpanRebar)]
    cols = [n for n in names if m.frames[n].type == "Column" and isinstance(getattr(m.frames[n], "rebar", None),
                                                                             ColumnRebar)]
    out = Bars()
    if beams:
        only = set(beams)
        for line in beam_lines(m, beams):
            _beam_line_bars(m, line, out, only)
    for n in cols:
        _column_bars(m, n, out)
    return out
