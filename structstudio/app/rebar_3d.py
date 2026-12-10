"""The bars of the model in 3-D (2026-12-10): where each bar and each stirrup / tie of the beams'
spans and of the columns lies, in model coordinates - for the 3-D rebar view (Design > Concrete
Frame Design > Show Rebar in 3D).

The same layout as the Rebar windows draw: the beams' top bars over their reach from each
support, the bottom bars between their cut-offs, the bars of a layer across the width at the
same clear gaps (``layer_xs``), the layers at their least gaps, a standard 90-degree hook into
the far face at the ends of a line; the stirrups from 50 mm off a support's face at each zone's
spacing, closed with 135-degree hooks at a top corner, with their inner legs (cross ties) on the
middle bars; the columns' bars around their faces over the storey, lapped into the column above
by their class B lap (``set_lengths``: the project's standard and the lengths given by hand), or
at the top of a stack turned into the floor with a standard hook; their ties at the closer
spacing over each end (seismic detailing) and the column's own between, cross ties with a 135
and a 90-degree hook.  Every bend at its least inside diameter and every hook with its
extension by ACI 318-19 Tables 25.3.1 / 25.3.2 (or the values given by hand in Project
Settings), each bar its own diameter.  Not drawn: the bars of a footing, cranks at laps."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..mesh.geometry import frame_axes
from .extrude import cardinal_offset, frame_ends, section_profile

class Bars:
    """Bar centre lines in model coordinates by kind: "long" (longitudinal bars), "tie"
    (stirrups and ties) - each (points (n, 3), diameter m, the frame it belongs to: a span's
    first frame, its bar size); and the frames drawn."""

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


def hooks_of(model, size: str, db: float) -> Dict[str, float]:
    """The bends and hook extensions of bar ``size`` (m): ACI 318-19 Tables 25.3.1 / 25.3.2,
    or the values given by hand in Project Settings > Rebar."""
    from ..model.project_settings import own_lengths, standard_hook, tie_hook
    h, t = standard_hook(db), tie_hook(db)
    own = own_lengths(model).get(size) or {}
    return {"bend": own.get("hook_bend") or h["bend"], "ext90": own.get("ext90") or h["ext90"],
            "tie_bend": own.get("tie_bend") or t["bend"], "tie_ext90": t["ext90"],
            "ext135": own.get("ext135") or t["ext135"]}


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-15 else v * 0.0


def fillet(pts: Sequence[np.ndarray], radius, arc_points: int = 5) -> np.ndarray:
    """A bar's centre line with its corners bent: each inner vertex replaced by an arc of
    ``radius`` (one for all, or one per vertex; the bend's centre-line radius) tangent to both
    legs - limited to half a leg where a leg is short."""
    P = [np.asarray(p, float) for p in pts]
    if len(P) < 3:
        return np.array(P)
    out = [P[0]]
    for i in range(1, len(P) - 1):
        a, c, b = P[i - 1], P[i], P[i + 1]
        R = radius[i] if isinstance(radius, (list, tuple)) else radius
        u, v = _unit(c - a), _unit(b - c)
        cosv = float(np.clip(np.dot(u, v), -1.0, 1.0))
        th = math.acos(cosv)  # (the turn)
        if th < 1e-3 or R <= 0 or th > math.pi - 1e-3:
            out.append(c)
            continue
        t = R * math.tan(th / 2)
        # (a leg shared with another bend: half of it each; the first / last leg: all of it)
        lim = min(np.linalg.norm(c - a) * (1.0 if i == 1 else 0.5),
                  np.linalg.norm(b - c) * (1.0 if i == len(P) - 2 else 0.5))
        if t > lim:
            t = lim
            R = t / math.tan(th / 2)
        nrm = _unit(v - cosv * u)
        p1 = c - u * t
        centre = p1 + R * nrm
        for k in range(arc_points + 1):
            ph = th * k / arc_points
            out.append(centre + R * (-nrm * math.cos(ph) + u * math.sin(ph)))
    out.append(P[-1])
    return np.array(out)


def _arc(c, R: float, a0: float, a1: float, step_deg: float = 15.0) -> List[np.ndarray]:
    """Points of a circle about ``c`` (2-D) from angle a0 to a1 (degrees)."""
    n = max(2, int(math.ceil(abs(a1 - a0) / step_deg)) + 1)
    return [np.array([c[0] + R * math.cos(math.radians(a)), c[1] + R * math.sin(math.radians(a))])
            for a in np.linspace(a0, a1, n)]


_D = math.sqrt(0.5)


def hoop_2d(a: float, b: float, R: float, ext: float):
    """A closed stirrup / tie in its plane (2-D: u across, v up): its centre line a rectangle of
    half sizes a, b bent round each corner bar at centre-line radius R, closed at the corner
    (-a, b) by two 135-degree hooks that wrap that corner's bar and run ``ext`` straight past
    the bend into the core.  Returns (points, n_close): the last n_close points are the
    closing end (set beside the start along the member)."""
    tl, tr = (-a + R, b - R), (a - R, b - R)
    br, bl = (a - R, -b + R), (-a + R, -b + R)
    into = np.array([_D, -_D])
    first = _arc(tl, R, 225, 90)
    pts = [first[0] + into * ext] + first + _arc(tr, R, 90, 0) + _arc(br, R, 0, -90) + _arc(bl, R, -90, -180)
    close = _arc(tl, R, 180, 45)
    close.append(close[-1] + into * ext)
    return pts + close, len(close)


def cross_tie_2d(top, bottom, R: float, ext135: float, ext90: float, rest: float = 0.0):
    """A cross tie (an inner leg, ACI 318-19 25.7.2.3) in its plane (2-D): its leg beside the
    bars it holds at ``top`` and ``bottom`` (their centres), wrapped round the top bar by a
    135-degree hook into the core and round the bottom bar by a 90-degree hook along the face;
    each bar resting against the outer side of its bend (``rest``: the bend's centre-line radius
    less the tie's and the bar's radii - how far each bend's centre sits in from the bar's)."""
    rest = max(0.0, rest)
    head = _arc((top[0], top[1] - rest), R, 135, 0)
    tail = _arc((bottom[0], bottom[1] + rest), R, 0, -90)
    return [head[0] - np.array([_D, _D]) * ext135] + head + tail + [tail[-1] + np.array([-1.0, 0.0]) * ext90]


def hug(R: float, td: float, db: float) -> float:
    """How far a corner bar sits in from where it would touch both straight legs, resting in
    the bend (centre-line radius R) of a tie of diameter td: (R - td/2 - db/2)(1 - 1/sqrt 2)."""
    return max(0.0, R - td / 2 - db / 2) * (1 - _D)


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
                Rt = zone_tie_R(m, z, diam)  # (the stirrup's corner bends: the corner bars rest in them)
                for li, (layer, off, _dmax) in enumerate(_layers_offsets(layers_of(z), diam, cover, dt)):
                    dias = layer.diameters(lambda s: diam.get(s, 0.016))
                    a_, hook_a = end_of(a, -1, top_side)
                    b_, hook_b = end_of(b, 1, top_side)
                    names = layer.diameters(lambda sz: sz)
                    xs = layer_xs(width, cover, dt, dias)
                    for j, (x, db, size) in enumerate(zip(xs, dias, names)):
                        k = hug(Rt, dt, db) if (li == 0 and z.stirrup_size and j in (0, len(xs) - 1)
                                                and len(xs) > 1) else 0.0
                        x = x - math.copysign(k, x)
                        o = off + k
                        y2 = (lambda pl, o=o: pl.hi[0] - o / L) if top_side else (lambda pl, o=o: pl.lo[0] + o / L)
                        pts = run(a_, b_, y2, x / L)
                        if len(pts) < 2:
                            continue
                        # a standard 90-degree hook at an end in the far face: top bars turned
                        # down, bottom bars up - its bend and its extension past the bend
                        turn = -1.0 if top_side else 1.0
                        hk = hooks_of(m, size, db)
                        R = (hk["bend"] + db) / 2 / L  # (the bend's centre line)
                        tail = (hk["ext90"] / L) + R
                        if hook_a:
                            pl, _t = where(a_)
                            pts.insert(0, pts[0] + turn * tail * pl.ax[1])
                        if hook_b:
                            pl, _t = where(b_)
                            pts.append(pts[-1] + turn * tail * pl.ax[1])
                        out.long.append((fillet(pts, R) if (hook_a or hook_b) else np.array(pts), db, owner, size))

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
            hk = hooks_of(m, z.stirrup_size, dt)
            R = zone_tie_R(m, z, diam) / L
            c = (cover + dt / 2) / L
            y_t, y_b = pl.hi[0] - c, pl.lo[0] + c
            vmid, hb = (y_t + y_b) / 2, (y_t - y_b) / 2
            h3 = width / 2 / L - c
            pts2, n_close = hoop_2d(h3, hb, R, hk["ext135"] / L)
            ring = np.array([pl.at(t, vmid + v, u) for u, v in pts2])
            ring[-n_close:] += pl.ax[0] * (dt / L)  # (the closing hook beside the first)
            out.tie.append((ring, dt, owner, z.stirrup_size))
            inner = max(0, (z.stirrup_legs or 2) - 2)
            if inner:
                top1 = z.top_layers()[0].diameters(lambda s: diam.get(s, 0.016)) if z.top_layers() else []
                bot1 = z.bottom_layers()[0].diameters(lambda s: diam.get(s, 0.016)) if z.bottom_layers() else []
                cands = leg_bars(width, cover, dt, top1, bot1)
                xs = [(c_[0] + c_[1]) / 2 for c_ in cands]
                idx, _sym = spread_legs(xs, -width / 2 + cover, width / 2 - cover, inner)
                for i in idx:
                    xt, xb, dbt, dbb = cands[i]
                    Rc = max(R, (max(dbt, dbb) + dt) / 2 / L)
                    top_c = (xt / L, pl.hi[0] - (cover + dt + dbt / 2) / L - vmid)
                    bot_c = (xb / L, pl.lo[0] + (cover + dt + dbb / 2) / L - vmid)
                    p2 = cross_tie_2d(top_c, bot_c, Rc, hk["ext135"] / L, hk["tie_ext90"] / L,
                                      Rc - (dt + max(dbt, dbb)) / 2 / L)
                    leg = np.array([pl.at(t, vmid + v, u) for u, v in p2]) + pl.ax[0] * (2 * dt / L)
                    out.tie.append((leg, dt, owner, z.stirrup_size))


def zone_tie_R(model, z, diam) -> float:
    """A zone's stirrup bend (centre-line radius, m): its least (ACI 318-19 Table 25.3.2, or by
    hand), and round its corner bars at least."""
    dt = diam.get(z.stirrup_size, 0.009)
    hk = hooks_of(model, z.stirrup_size, dt)
    corner = 0.0
    for layers in (z.top_layers(), z.bottom_layers()):
        if layers:
            ds = layers[0].diameters(lambda s: diam.get(s, 0.016))
            if ds:
                corner = max(corner, ds[0], ds[-1])
    return max((hk["tie_bend"] + dt) / 2, (corner + dt) / 2)


# ------------------------------------------------------------------------------- columns
def _column_bars(model, name: str, out: Bars, above: Optional[str]):
    """A column's bars and ties; ``above``: the column on it (its bars lapped into it), None
    at the top of a stack (its bars hooked into the floor)."""
    from ..model.column_rebar import own_bars
    from ..model.reinforcement import set_lengths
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
    up = 1.0 if pl.b[2] >= pl.a[2] else -1.0  # (t = 0 at the bottom when +1)
    t_bot, t_top = (0.0, 1.0) if up > 0 else (1.0, 0.0)
    axis = _unit(pl.b - pl.a) * up  # (upwards)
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
        k = hug(_col_tie_R(m, r, td, db), td, db) if td > 0 else 0.0  # (corner bars rest in the ties' bends)
        for i in range(n2):  # (the faces parallel to local 2, corners included)
            y = -e2 + 2 * e2 * i / (n2 - 1)
            if i in (0, n2 - 1):
                y_c = y - math.copysign(k, y)
                xy += [(y_c, -e3 + k), (y_c, e3 - k)]
            else:
                xy += [(y, -e3), (y, e3)]
        for j in range(1, n3 - 1):  # (the faces parallel to local 3, between the corners)
            x = -e3 + 2 * e3 * j / (n3 - 1)
            xy += [(-e2, x), (e2, x)]
    if db > 0:
        lap = 0.0
        if above is not None:
            rows = [row for row in set_lengths(m, "Column", r, [f.section]) if row["size"] == r.bar_size]
            lap = (rows[0]["bottom"].get("lap") or rows[0]["bottom"].get("ld") or 0.0) if rows else 0.0
        hk = hooks_of(m, r.bar_size, db)
        R = (hk["bend"] + db) / 2 / L
        for y2, y3 in xy:
            p0 = pl.at(t_bot, y2 / L, y3 / L)
            p1 = pl.at(t_top, y2 / L, y3 / L)
            if above is not None:  # (lapped into the column above)
                pts = np.array([p0, p1 + axis * (lap / L)])
            else:  # (the top of the stack: up to under the floor's top bars, turned inwards)
                top = p1 - axis * ((cover + 2 * db) / L)
                inward = (-np.sign(y2) * pl.ax[1]) if abs(y2) >= abs(y3) else (-np.sign(y3) * pl.ax[2])
                if not np.any(inward):
                    inward = -pl.ax[1]
                pts = fillet([p0, top, top + inward * (hk["ext90"] / L + R)], R)
            out.long.append((pts, db, name, r.bar_size))
    if td <= 0 or not (r.tie_spacing or 0) > 0:
        return
    se, lb, lt = column_end_ties(m, name, r)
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
    hk = hooks_of(m, r.tie_size, td)
    R = _col_tie_R(m, r, td, db) / L
    c = (cover + td / 2)
    for st in sts:
        t = st / length if up > 0 else 1.0 - st / length
        if circular:  # (a hoop: round, its ends lapped past each other and hooked in)
            rr = (d2 / 2 - c) / L
            ring = [pl.at(t, rr * math.cos(a), rr * math.sin(a)) for a in np.linspace(0, 2.2 * math.pi, 28)]
            ring = [p + axis * (td / L) * k / 27 for k, p in enumerate(ring)]
            out.tie.append((np.array(ring), td, name, r.tie_size))
            continue
        h2, h3 = (d2 / 2 - c) / L, (d3 / 2 - c) / L
        pts2, n_close = hoop_2d(h3, h2, R, hk["ext135"] / L)  # (u along local 3, v along local 2)
        ring = np.array([pl.at(t, v, u) for u, v in pts2])
        ring[-n_close:] += axis * (td / L)
        out.tie.append((ring, td, name, r.tie_size))
        # cross ties: legs beyond 2 in each direction, wrapped round the bars between the corners
        e2b, e3b = (d2 / 2 - cover - td - db / 2) / L, (d3 / 2 - cover - td - db / 2) / L
        Rc = max(R, (db + td) / 2 / L)
        rest = Rc - (db + td) / 2 / L
        for legs, n, across in ((r.tie_legs_2, max(r.bars_3, 2), True), (r.tie_legs_3, max(r.bars_2, 2), False)):
            inner = max(0, (legs or 2) - 2)
            if inner <= 0 or n < 3:
                continue
            e = e3b if across else e2b
            spots = [-e + 2 * e * j / (n - 1) for j in range(1, n - 1)]
            for j in range(1, inner + 1):
                want = -e + 2 * e * j / (inner + 1)
                x = min(spots, key=lambda s_: abs(s_ - want))
                if across:  # (a leg along local 2 at y3 = x, holding the bars at y2 = +-e2)
                    p2 = cross_tie_2d((x, e2b), (x, -e2b), Rc, hk["ext135"] / L, hk["tie_ext90"] / L, rest)
                    leg = np.array([pl.at(t, v, u) for u, v in p2])
                else:  # (a leg along local 3 at y2 = x, holding the bars at y3 = +-e3)
                    p2 = cross_tie_2d((x, e3b), (x, -e3b), Rc, hk["ext135"] / L, hk["tie_ext90"] / L, rest)
                    leg = np.array([pl.at(t, u, v) for u, v in p2])
                out.tie.append((leg + axis * (2 * td / L), td, name, r.tie_size))


def _col_tie_R(model, r, td: float, db: float) -> float:
    """A column's tie bend (centre-line radius, m): its least, and round the corner bars."""
    hk = hooks_of(model, r.tie_size, td)
    return max((hk["tie_bend"] + td) / 2, (db + td) / 2)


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
    if cols:
        from ..model.reinforcement import column_stacks
        above = {}
        for stack in column_stacks(m, cols):
            for lo, hi in zip(stack, stack[1:]):
                above[lo] = hi
        for n in cols:
            _column_bars(m, n, out, above.get(n))
    return out
