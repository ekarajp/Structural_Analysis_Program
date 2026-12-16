"""The bars of the model in 3-D (2026-12-10): where each bar and each stirrup / tie of the beams'
spans and of the columns lies, in model coordinates - for the 3-D rebar view (Design > Concrete
Frame Design > Show Rebar in 3D).

The same layout as the Rebar windows draw: the beams' top bars over their reach from each
support, the bottom bars between their cut-offs, the bars of a layer across the width at the
same clear gaps (``layer_xs``), the layers at their least gaps, a standard 90-degree hook into
the far face at the ends of a line; the stirrups from 50 mm off a support's face at each zone's
spacing, closed with 135-degree hooks at a top corner, with their inner legs (cross ties) on the
middle bars; the columns' bars around their faces over the storey, spliced with the column above
as ``column_splice`` says (a tension lap - of two sizes the greater of ld of the larger bar and
the lap of the smaller, in a special frame about the middle of the storey above; sleeves of
mechanical splices at the floor where no lap is permitted), or - nothing above to go on with -
turned into the floor with a standard hook; their ties at the closer spacing over each end
(seismic detailing; over a lap in a special frame's storey too) and the column's own between,
their hooks staggered from tie to tie, cross ties with a 135 and a 90-degree hook alternated
end for end, circular hoops lapped 150 mm with a 90-degree hook at each end.  Every bend at its least inside diameter and every hook with its
extension by ACI 318-19 Tables 25.3.1 / 25.3.2 (or the values given by hand in Project
Settings), each bar its own diameter.  Not drawn: the bars of a footing, cranks at laps of columns of one
size (a column of another size above: bars bent over at 1 in 6, or stopped with dowels)."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..mesh.geometry import frame_axes
from .extrude import cardinal_offset, frame_ends, section_profile

class Bars:
    """Bar centre lines in model coordinates by kind: "long" (longitudinal bars), "tie"
    (stirrups and ties), "splice" (the sleeves of mechanical splices) - each (points (n, 3),
    diameter m, the frame it belongs to: a span's first frame, its bar size); and the frames
    drawn."""

    def __init__(self):
        self.long: List[tuple] = []
        self.tie: List[tuple] = []
        # mechanical / welded splices (where no lap is permitted): a short sleeve on each bar -
        # (points (2, 3), the sleeve's diameter m, the frame, the bar size)
        self.splice: List[tuple] = []
        # Warning points, not reinforcement: (bar end in model units, diameter m, owner).
        self.unmatched: List[tuple] = []
        self.frames: List[str] = []
        self.joints: Dict[tuple, dict] = {}  # schematic splices, including those without a sleeve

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

    def at_many(self, t: float, y2: np.ndarray, y3: np.ndarray) -> np.ndarray:
        """:meth:`at` for many (y2, y3) at one t - (n, 3) (a tie's ring in one go)."""
        p = self.a + t * (self.b - self.a)
        return p + np.outer(np.asarray(y2, float) - self.off[0], self.ax[1]) + \
            np.outer(np.asarray(y3, float) * self.sign - self.off[1], self.ax[2])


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
            "ext180": own.get("ext180") or h["ext180"],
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


_HOOPS: Dict[tuple, tuple] = {}


def hoop_2d(a: float, b: float, R: float, ext: float):
    """:func:`_hoop_2d` as an array (n, 2) and n_close - kept by its sizes (the ties of a member
    are one shape: worked out once, not at every tie)."""
    key = (round(a, 9), round(b, 9), round(R, 9), round(ext, 9))
    hit = _HOOPS.get(key)
    if hit is None:
        if len(_HOOPS) > 4096:
            _HOOPS.clear()
        pts, n_close = _hoop_2d(a, b, R, ext)
        arr = np.array(pts, float)
        arr.setflags(write=False)
        hit = _HOOPS[key] = (arr, n_close)
    return hit


def _hoop_2d(a: float, b: float, R: float, ext: float):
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
def _beam_line_bars(model, line, out: Bars, only: Optional[set], cols_at: Optional[Dict[str, List[str]]] = None):
    """``cols_at``: the columns at each joint (their bars: the beams' end hooks go inside them)."""
    from ..model.beam_rebar import FREE, Span, bottom_layout, end_info, read_span, stirrup_layout, zone_layout
    from ..model.column_rebar import own_bars
    from ..model.reinforcement import cage_width, layer_xs, leg_bars, spread_legs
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

    widths = {}
    for f_, (pl_, _fwd, _s0, _s1) in places.items():
        # (the web of a T, not its flange: the cage and every bar in it lie in the web)
        widths[id(pl_)] = cage_width(m, m.frames[f_].section)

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

    def width_at(st: float) -> float:
        """The width (m) of the frame at station ``st`` (a span may be of frames of several
        widths: each stirrup is its own frame's)."""
        pl, _t = where(st)
        return widths.get(id(pl), 0.3)

    def width_over(a: float, b: float) -> float:
        """The least width (m) of the frames between stations a and b: a bar that runs
        through them lies inside the narrowest."""
        ws = [widths[id(places[f][0])] for f in line.frames
              if f in places and places[f][2] < b - 1e-9 and places[f][3] > a + 1e-9]
        return min(ws) if ws else width_at((a + b) / 2)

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
        from ..model.reinforcement import hand_only_section
        if any(hand_only_section(m, m.frames[f].section) for f in sp.frames if f in m.frames):
            continue  # (2026-12-15: a Section Designer section - its bars and stirrups placed by hand, below)
        owner = sp.frames[0]
        width = width_over(g.start, g.end)  # (the span's least width: its through bars fit every frame)
        ends = end_info(m, sp, r)
        cover = r.cover * L
        top_parts = zone_layout(m, sp, r, ends)
        bot_parts = bottom_layout(m, sp, r, ends)
        sti_parts = stirrup_layout(m, sp, r, (faces.get(round(g.start, 9), 0.0), faces.get(round(g.end, 9), 0.0)),
                                   ends)

        def far_inset(st) -> float:
            """How far in from the support's far face a hooked bar's outer side lies (m): inside
            the far-face bars of the column there (its cover + tie + bar), so the hook's tail runs
            in the column's core; no column bars known: the beam's cover."""
            i = min(range(len(line.stations)), key=lambda q: abs(line.stations[q] - st))
            best = 0.0
            for cn in (cols_at or {}).get(line.points[i], ()):
                cr = own_bars(m.frames[cn])
                if cr is not None:
                    best = max(best, cr.cover * L + diam.get(cr.tie_size, 0.0) + diam.get(cr.bar_size, 0.0))
            return best or cover

        def end_of(st, side, top_side):
            """(the station a bar's outer side reaches, hooked?) at an end of its run."""
            info = ends[0] if abs(st - g.start) < 1e-9 else ends[1] if abs(st - g.end) < 1e-9 else None
            if info is None:
                return st, False
            if info["kind"] == FREE:
                return st + side * (-cover / L), top_side
            if abs(st) < 1e-9 or abs(st - line.length) < 1e-9 or info["next"] is None:
                w = sups.get(round(st, 9), ("", 0.0, 0.0))[1]
                return st + side * max(w / 2 - far_inset(st), 0.0) / L, True
            return st, False

        # the top bars' hooks and the bottom bars' at one end: the bottom ones one bar further in
        # (their tails pass, not meet in one plane)
        top_d = max((d_ for z_ in r.zones.values() for lay_ in z_.top_layers()[:1]
                     for d_ in lay_.diameters(lambda s_: diam.get(s_, 0.016))), default=0.0)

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
                    # the span's least width for every piece of its bars: a bar that runs on
                    # from one zone into the next keeps its line where the beam changes width
                    # (the stirrups follow each frame's own width; the bars do not jump)
                    xs = layer_xs(width, cover, dt, dias)
                    for j, (x, db, size) in enumerate(zip(xs, dias, names)):
                        k = hug(Rt, dt, db) if (li == 0 and z.stirrup_size and j in (0, len(xs) - 1)
                                                and len(xs) > 1) else 0.0
                        x = x - math.copysign(k, x)
                        o = off + k
                        y2 = (lambda pl, o=o: pl.hi[0] - o / L) if top_side else (lambda pl, o=o: pl.lo[0] + o / L)
                        # (a hooked end: the bar's centre half a bar in from where its outer side lies)
                        back = db / 2 + (0.0 if top_side else top_d)
                        pts = run(a_ + (back / L if hook_a else 0.0), b_ - (back / L if hook_b else 0.0), y2, x / L)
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
        tie_of = {}
        for st, z in stations:
            pl, t = where(st)
            if pl is None:
                continue
            dt = diam.get(z.stirrup_size, 0.009)
            if id(z) not in tie_of:  # (the zone's hooks and bend: once, not at every stirrup)
                tie_of[id(z)] = (hooks_of(m, z.stirrup_size, dt), zone_tie_R(m, z, diam) / L)
            hk, R = tie_of[id(z)]
            c = (cover + dt / 2) / L
            y_t, y_b = pl.hi[0] - c, pl.lo[0] + c
            vmid, hb = (y_t + y_b) / 2, (y_t - y_b) / 2
            h3 = width_at(st) / 2 / L - c  # (this frame's width: the cover kept in each)
            pts2, n_close = hoop_2d(h3, hb, R, hk["ext135"] / L)
            ring = pl.at_many(t, vmid + pts2[:, 1], pts2[:, 0])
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

    # (2026-12-15) the bars placed by hand - each with the span it belongs to
    from ..model.beam_rebar import line_hand_bars
    for e in line_hand_bars(m, line):
        sp = e["span"]
        if (only is not None and not (set(sp.frames) & only)) or not sp.frames or sp.frames[0] not in places:
            continue
        pts = hand_bar_points(m, e, where, run, L)
        if pts is not None:
            out.long.append((pts, diam.get(e["bar"].size, 0.0), sp.frames[0], e["bar"].size))
            out.frames.extend(f for f in sp.frames if f not in out.frames)
    # (2026-12-15) the stirrups / ties placed by hand: at their spacing from their start to their end
    from ..model.beam_rebar import line_hand_ties, tie_stations, ties_at
    hands_all = None
    for e in line_hand_ties(m, line):
        sp, tie = e["span"], e["tie"]
        if (only is not None and not (set(sp.frames) & only)) or not sp.frames or sp.frames[0] not in places:
            continue
        td = diam.get(tie.size, 0.0)
        if td <= 0 or len(tie.y2) < 2:
            continue
        if hands_all is None:
            hands_all = line_hand_bars(m, line)
        got = ties_at(m, line, (e["a"] + e["b"]) / 2, None, hands_all, [e])
        if not got:
            continue
        line2 = free_tie_line(got[0]["pts"], got[0]["radii"], tie.closed, td, hooks_of(m, tie.size, td))
        if line2 is None:
            continue
        ring2, n_close = line2
        from ..model.reinforcement import hand_only_section
        centroid = hand_only_section(m, m.frames[sp.frames[0]].section)
        for st in tie_stations(e["a"], e["b"], tie.spacing):
            pl, t = where(st)
            if pl is None:
                continue
            vmid = 0.0 if centroid else (pl.hi[0] + pl.lo[0]) / 2
            ring = pl.at_many(t, vmid + ring2[:, 0] / L, ring2[:, 1] / L)
            if n_close:
                ring[-n_close:] += pl.ax[0] * (td / L)  # (the closing hook beside the first)
            out.tie.append((ring, td, sp.frames[0], tie.size))
        out.frames.extend(f for f in sp.frames if f not in out.frames)


def hand_bar_points(model, e: dict, where, run, L: float) -> Optional[np.ndarray]:
    """(2026-12-15) The centre line of a bar placed by hand (an entry of
    :func:`structstudio.model.beam_rebar.line_hand_bars`): straight from its start to its end
    (along the line, through each frame at mid-depth + y2), each end straight or hooked 90 / 180
    degrees down, up or in (across, towards the web's centre line).  ``where`` / ``run``: of
    :func:`_beam_line_bars`."""
    bar = e["bar"]
    db = _sizes(model).get(bar.size, 0.0)
    if db <= 0 or e["b"] - e["a"] <= 1e-9:
        return None
    from ..model.reinforcement import hand_only_section
    sec0 = model.frames[e["span"].frames[0]].section if e["span"].frames else ""
    if hand_only_section(model, sec0):  # (2026-12-15: a Section Designer section - from its centroid)
        pts = run(e["a"], e["b"], lambda pl: bar.y2, bar.y3)
    else:
        pts = run(e["a"], e["b"], lambda pl: (pl.hi[0] + pl.lo[0]) / 2 + bar.y2, bar.y3)
    if len(pts) < 2:
        return None
    hk = hooks_of(model, bar.size, db)
    R = (hk["bend"] + db) / 2 / L
    hooked = False
    for side, kind, st in ((0, bar.start_hook, e["a"]), (1, bar.end_hook, e["b"])):
        if kind not in ("90", "180"):
            continue
        pl, _t = where(st)
        if pl is None:
            continue
        end, nxt = (pts[0], pts[1]) if side == 0 else (pts[-1], pts[-2])
        t = _unit(end - nxt)  # (outwards along the bar)
        dirn = bar.hook_dir(side)
        if dirn == "in":
            n = -pl.ax[2] * pl.sign * (1.0 if bar.y3 >= 0 else -1.0)
        else:
            n = pl.ax[1] * (-1.0 if dirn == "down" else 1.0)
        corner = end - t * (db / 2 / L)
        if kind == "90":
            tail = [corner, corner + n * (R + hk["ext90"] / L)]
        else:
            tail = [corner, corner + n * 2 * R, corner + n * 2 * R - t * (hk["ext180"] / L)]
        if side == 0:
            pts = tail[::-1] + pts[1:]
        else:
            pts = pts[:-1] + tail
        hooked = True
    return fillet(pts, R) if hooked else np.array(pts)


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
def column_bar_xy(model, r, sec) -> List[tuple]:
    """Where the longitudinal bars of a column lie in its section: [(y2, y3)] in metres from
    the section's centre - around a circle, or along the faces of a rectangle with the corner
    bars resting in the bends of the ties, then the bars placed by hand.  One list for the 3-D
    bars and for the pairing of the bars of two storeys at a floor (:func:`column_joint`)."""
    return [(y2, y3) for y2, y3, _sz in column_bars(model, r, sec)]


def column_bars(model, r, sec) -> List[tuple]:
    """[(y2, y3, size)] of every longitudinal bar of a column (m from the section's centre): the
    pattern (when on), then the bars placed by hand (2026-12-13), each with its size."""
    from ..model.reinforcement import column_free_bars, column_pattern_on, hand_only_section
    L = model.units.factor("length")
    on = column_pattern_on(r) and not (sec is not None and hand_only_section(model, sec.name))
    out = [(y2, y3, r.bar_size) for y2, y3 in (_pattern_xy(model, r, sec) if on else [])]
    out += [(b.y2 * L, b.y3 * L, b.size or r.bar_size) for b in column_free_bars(r)]
    return out


def _pattern_xy(model, r, sec) -> List[tuple]:
    L = model.units.factor("length")
    diam = _sizes(model)
    db = diam.get(r.bar_size, 0.0)
    td = diam.get(r.tie_size, 0.0)
    cover = (r.cover or 0.0) * L
    circular = (sec.shape or "").lower().startswith("circ") or _round(sec)
    d2, d3 = sec.t3 * L, (sec.t2 or sec.t3) * L  # (along local 2, local 3; m)
    if circular:
        rc = d2 / 2 - cover - td - db / 2
        n = max(r.bars_total, 0)
        return [(rc * math.cos(2 * math.pi * i / n), rc * math.sin(2 * math.pi * i / n)) for i in range(n)]
    e2, e3 = d2 / 2 - cover - td - db / 2, d3 / 2 - cover - td - db / 2
    xy = []
    n2, n3 = r.bars_2, r.bars_3
    if n2 < 2 or n3 < 2:
        return []  # same as ColumnReinforcement.bar_count, never invent four corner bars
    k = hug(_col_tie_R(model, r, td, db), td, db) if td > 0 else 0.0  # (corner bars rest in the ties' bends)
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
    return xy


# The old near-miss band is retained for diagnostic wording only. It is neither
# a manufacturer's allowable offset nor an acceptance limit for a straight sleeve.
JOINT_TOL = 0.005  # m


def column_joint(model, lower: str, upper: str, r_lower=None, r_upper=None, *,
                 mechanical: Optional[bool] = None) -> Optional[dict]:
    """The bars of column ``lower`` against those of ``upper`` at the floor between them, by
    where they really lie (section, cover, ties, angle, cardinal point and offsets of each):
    {"pairs": [(i, j)] - uniquely coincident bar ends with parallel axes,
     "lower_only": [i] - bars below with no bar above in line, "upper_only": [j],
     "lower": (n, 3) points of the bars below at the floor, "upper": (m, 3), "gap": [m] - how
     far each bar below is from the nearest bar above}.  None when either has no bars or no
    place (CD02, 2026-12-12: 8 bars below and 4 above were drawn with 8 sleeves, 4 of them
    254.5 mm from any bar above).  ``r_lower`` / ``r_upper``: bars other than the columns' own."""
    from ..model.column_rebar import mechanical_needed, own_bars
    m = model
    ends = []
    cages = []
    for n, given in ((lower, r_lower), (upper, r_upper)):
        f = m.frames.get(n)
        r = given if given is not None else (own_bars(f) if f is not None else None)
        sec = m.frame_sections.get(f.section) if f is not None else None
        if r is None or sec is None or not sec.t3:
            return None
        try:
            pl = _Place(m, n)
        except (ValueError, KeyError):
            return None
        ends.append((pl, column_bars(m, r, sec)))
        cages.append(r)
    if mechanical is None:
        mechanical = mechanical_needed(m, lower, upper, *cages)
    L = m.units.factor("length")
    sizes = _sizes(m)

    def at_floor(pl, bars, below):
        forward = pl.b[2] >= pl.a[2]
        origin = pl.b if below == forward else pl.a
        axis = _unit(pl.b - pl.a) * (1 if forward else -1)
        rel = np.array([(u - pl.off[0] * L) * pl.ax[1] + (v - pl.off[1] * L) * pl.ax[2]
                        for u, v, _ in bars]).reshape(-1, 3)
        ok = np.array([0 < sizes.get(s, 0.) < math.inf for _, _, s in bars], dtype=bool)
        return origin, rel, axis, ok

    a, x, axis_a, ok_a = at_floor(*ends[0], True)
    b, y, axis_b, ok_b = at_floor(*ends[1], False)
    lo, up = a * L + x, b * L + y
    # Subtract the frame origins first, so shifting a survey origin never
    # increases the permitted difference between nominal bar coordinates.
    delta = x[:, None, :] - y[None, :, :] + (a - b) * L
    dist = np.linalg.norm(delta, axis=2)
    # Allow only roundoff from unit conversion and local-axis rotation. Exact
    # coordinates in plan alone cannot establish a straight mechanical splice.
    eps = 64 * np.finfo(float).eps
    scale = max(1., np.max(np.abs(x), initial=0.), np.max(np.abs(y), initial=0.))
    parallel = bool(np.linalg.norm(axis_a - axis_b) <= eps)
    inclined = bool(max(np.linalg.norm(axis_a[:2]), np.linalg.norm(axis_b[:2])) > eps)
    # Count all coincident axes first. Discarding an unknown diameter first
    # could turn a duplicate into a plausible-looking, unique connection.
    mask = (dist <= eps * scale) & parallel
    rows, cols = mask.sum(axis=1), mask.sum(axis=0)
    ii, jj = np.nonzero(mask & (rows[:, None] == 1) & (cols == 1) & ok_a[:, None] & ok_b)
    # The model has no specification for a reducer. Don't depict a normal
    # sleeve on different diameters. A lap may have two different bar sizes.
    pairs, size_conflicts = [], []
    for i, k in zip(ii.tolist(), jj.tolist()):
        da = sizes[ends[0][1][i][2]]
        db = sizes[ends[1][1][k][2]]
        if mechanical and not math.isclose(da, db, rel_tol=eps):
            size_conflicts.append((i, k))
        else:
            pairs.append((i, k))
    paired, taken = {i for i, _ in pairs}, {k for _, k in pairs}
    lower_only = [i for i in range(len(lo)) if i not in paired]
    upper_only = [j for j in range(len(up)) if j not in taken]
    # Nearest gaps of the unpaired ends in either direction, in metres. Zero
    # may indicate a duplicate or a change of direction. It is never a match
    # by itself, and an empty cage has no nearest distance.
    # Reuse the same coordinate test for labels. Roundoff of an aligned
    # diameter transition is not a second offset of another unpaired bar.
    display_dist = np.where(dist <= eps * scale, 0., dist)
    gaps = []
    if len(lo) and len(up):
        gaps = display_dist[lower_only, :].min(axis=1).tolist() + display_dist[:, upper_only].min(axis=0).tolist()
    return {"pairs": pairs, "size_conflicts": size_conflicts,
            "lower_only": lower_only, "upper_only": upper_only,
            "lower": lo, "upper": up, "parallel": parallel, "unpaired_gaps": gaps,
            "inclined": inclined, "ambiguous": bool(np.any(rows > 1) or np.any(cols > 1)),
            "invalid_sizes": not (ok_a.all() and ok_b.all()),
            "gap": dist.min(axis=1).tolist() if len(up) else [float("inf")] * len(lo)}


def _column_bars(model, name: str, out: Bars, above: Optional[str], below: Optional[str] = None, level: int = 0):
    """A column's bars and ties; ``above`` / ``below``: the columns on it and under it in its
    stack (:func:`structstudio.model.column_rebar.column_splice` says how the bars go on: a
    lap, mechanical splices at the floor, or - nothing to go on with - a hook into the
    floor); ``level``: the column's place in its stack (the hooks of its ties are staggered
    on from the column below)."""
    from ..model.column_rebar import column_splice, face_setbacks, own_bars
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
    circular = (sec.shape or "").lower().startswith("circ") or _round(sec)
    d2, d3 = sec.t3 * L, (sec.t2 or sec.t3) * L  # (along local 2, local 3; m)
    up_sp = column_splice(m, name, above)
    dn_sp = column_splice(m, below, name) if below is not None else None
    # a lap in the storey (special frames: about its middle): these bars start where it starts
    lap_lo = dn_sp["start"] / L if dn_sp is not None and dn_sp["kind"] == "lap" else 0.0
    lap_hi = lap_lo + (dn_sp["length"] / L if dn_sp is not None and dn_sp["kind"] == "lap" else 0.0)
    # Use exactly the same verified pairs as the Checks panel. Missing
    # geometry is never permission to draw all sleeves.
    if above is not None and (up_sp["kind"] in ("lap", "mechanical") or up_sp["problems"]):
        out.joints[(name, above)] = up_sp
    if below is not None and (dn_sp["kind"] in ("lap", "mechanical") or dn_sp["problems"]):
        out.joints[(below, name)] = dn_sp
    sleeved = set(up_sp.get("paired_lower", ()))
    top_warnings = set(up_sp.get("unpaired_lower", ()))
    bottom_warnings = set((dn_sp or {}).get("unpaired_upper", ()))
    bars = column_bars(m, r, sec)
    # The column above of another size (the two on one axis; ACI 318-19 10.7.4, as the notes of
    # the splice say it): its faces set back less than 75 mm - the bars are bent over to it at
    # 1 in 6 under the floor; 75 mm or more, or the column above larger - the bars stop in the
    # floor and separate dowels, on the lines of the bars above, lap with them.  (DS03: the bars
    # went straight up, 50 mm outside a column 600 -> 400.)
    step, k2, k3 = None, 1.0, 1.0
    f_up = m.frames.get(above) if above is not None else None
    sec_up = m.frame_sections.get(f_up.section) if f_up is not None else None
    changed_section = up_sp["kind"] == "lap" and sec_up is not None and sec_up.t3
    if changed_section and circular and ((sec_up.shape or "").lower().startswith("circ") or _round(sec_up)):
        # For concentric rings the face setback is a change of radius. Use the same
        # decision as offset_notes, including its comparison in millimetres.
        setback, _ = face_setbacks(m, f.section, f_up.section)
        if abs(setback) >= 1e-6:
            if setback < 0 or setback * 1000 >= 75 - 1e-6:
                step = "dowel"
            else:
                step = "bend"
                # The extrema along local 2 and 3 need not reach the ring radius.
                # Scale both coordinates equally to keep each bar's polar angle.
                radius = max((math.hypot(y2, y3) for y2, y3, _size in bars), default=0.0)
                if radius > 0:
                    k2 = k3 = max(0.0, radius - setback) / radius
    elif changed_section and not circular and not ((sec_up.shape or "").lower().startswith("circ") or _round(sec_up)):
        u2, u3 = sec_up.t3 * L, (sec_up.t2 or sec_up.t3) * L
        s2, s3 = (d2 - u2) / 2, (d3 - u3) / 2  # (how far the faces above are set back; m)
        if max(abs(s2), abs(s3)) > 1e-6:
            step = "dowel" if (max(s2, s3) >= 0.075 - 1e-6 or min(s2, s3) < -1e-6) else "bend"
            e2 = max([abs(b[0]) for b in bars] or [0.0])
            e3 = max([abs(b[1]) for b in bars] or [0.0])
            k2 = (e2 - s2) / e2 if e2 > 1e-9 else 1.0  # (the cage drawn in to the column above)
            k3 = (e3 - s3) / e3 if e3 > 1e-9 else 1.0
    if bars:
        for i_bar, (y2, y3, size_b) in enumerate(bars):
            db = diam.get(size_b, 0.0)
            if not 0 < db < math.inf:
                continue
            hk = hooks_of(m, size_b, db)
            R = (hk["bend"] + db) / 2 / L
            p0 = pl.at(t_bot, y2 / L, y3 / L) + axis * min(lap_lo, length)
            p1 = pl.at(t_top, y2 / L, y3 / L)
            if i_bar in top_warnings:
                out.unmatched.append((p1, db, name))
            if i_bar in bottom_warnings:
                out.unmatched.append((p0, db, name))
            if up_sp["kind"] == "lap" and step == "bend":
                q1 = pl.at(t_top, k2 * y2 / L, k3 * y3 / L)  # (its place in the column above)
                rise = 6.0 * float(np.linalg.norm(q1 - p1))
                low = p1 - axis * min(rise, max(length - min(lap_lo, length) - 1e-9, 0.0))
                pts = np.array([p0, low, q1, q1 + axis * ((up_sp["start"] + up_sp["length"]) / L)]) \
                    if rise > 1e-9 else np.array([p0, p1 + axis * ((up_sp["start"] + up_sp["length"]) / L)])
            elif up_sp["kind"] == "lap" and step == "dowel":
                # (the bar stops under the floor's top bars, turned inwards; the dowels: below)
                top = p1 - axis * ((cover + 2 * db) / L)
                if circular:
                    inward = -_unit(y2 * pl.ax[1] + y3 * pl.ax[2])
                else:
                    inward = (-np.sign(y2) * pl.ax[1]) if abs(y2) >= abs(y3) else (-np.sign(y3) * pl.ax[2])
                if not np.any(inward):
                    inward = -pl.ax[1]
                pts = fillet([p0, top, top + inward * (hk["ext90"] / L + R)], R)
            elif up_sp["kind"] == "lap":  # (lapped into the column above)
                pts = np.array([p0, p1 + axis * ((up_sp["start"] + up_sp["length"]) / L)])
            elif up_sp["kind"] in ("mechanical", "none"):
                # (no lap permitted - a mechanical / welded splice at the floor, a sleeve on
                # each bar; or lengths not known: the bars to the floor)
                pts = np.array([p0, p1])
                if up_sp["kind"] == "mechanical" and i_bar in sleeved:
                    half = axis * (2.5 * db / L)
                    out.splice.append((np.array([p1 - half, p1 + half]), 1.6 * db, name, size_b))
            else:  # (nothing to go on with: up to under the floor's top bars, turned inwards)
                top = p1 - axis * ((cover + 2 * db) / L)
                inward = (-np.sign(y2) * pl.ax[1]) if abs(y2) >= abs(y3) else (-np.sign(y3) * pl.ax[2])
                if not np.any(inward):
                    inward = -pl.ax[1]
                pts = fillet([p0, top, top + inward * (hk["ext90"] / L + R)], R)
            out.long.append((pts, db, name, size_b))
    if step == "dowel":
        # dowels for the bars of the column above (they are its bars' continuation: its own, by
        # name): from a lap length down in this column to the end of the lap above
        r_up = own_bars(f_up)
        try:
            pu = _Place(m, above) if r_up is not None else None
        except (ValueError, KeyError):
            pu = None
        if pu is not None:
            t0 = 0.0 if pu.b[2] >= pu.a[2] else 1.0  # (the foot of the column above)
            ax_u = _unit(pu.b - pu.a) * (1.0 if pu.b[2] >= pu.a[2] else -1.0)
            down = min(up_sp["length"] / L, length)
            for y2, y3, size_b in column_bars(m, r_up, sec_up):
                dbu = diam.get(size_b, 0.0)
                if dbu <= 0:
                    continue
                foot = pu.at(t0, y2 / L, y3 / L)
                out.long.append((np.array([foot - ax_u * down, foot + ax_u * ((up_sp["start"] + up_sp["length"]) / L)]),
                                 dbu, above, size_b))
    db = diam.get(r.bar_size, 0.0)
    if td <= 0 or not (r.tie_spacing or 0) > 0:
        return
    se, lb, lt = column_end_ties(m, name, r)
    s_mid = r.tie_spacing
    # a lap in a special frame's storey is enclosed in the ties of the ends (18.7.4.4)
    lapped = se > 0 and lap_lo > 1e-9 and lap_hi > lap_lo
    first, last = 0.05 / L, length - 0.05 / L
    sts, st, guard = [], first, 0
    while st <= last + 1e-9 and guard < 5000:
        guard += 1
        sts.append(st)
        top0 = length - lt  # (where the closer ties of the top end begin)
        in_end = se > 0 and (st < lb - 1e-9 or st > top0 - 1e-9)
        in_lap = lapped and lap_lo - s_mid < st < lap_hi + 1e-9
        if in_end or in_lap:
            st += se
        elif se > 0 and lt > 1e-9 and st + s_mid > top0 + 1e-9:
            # the next space would reach into the top end at the wider spacing (DS04: 120 mm in
            # a zone of 100): a tie where the zone begins - or, within one closer space of it,
            # the closer space from here
            st = top0 if top0 - st > se + 1e-9 else st + se
        else:
            st += s_mid
    if sts and last - sts[-1] > 1e-6:
        sts.append(last)
    hk = hooks_of(m, r.tie_size, td)
    R = _col_tie_R(m, r, td, db) / L
    c = (cover + td / 2)
    hand_ties = hand_tie_lines(m, r, sec, td, hk)
    from ..model.reinforcement import hand_only_section
    hand_only = hand_only_section(m, sec.name)
    spiral = circular and getattr(r, "ties_kind", "") == "spiral" and not hand_only and s_mid > 0 and len(sts) > 1
    if spiral:  # (2026-12-16) a spiral: one bar round the bars at its pitch, from the first tie to the last
        rr = (d2 / 2 - c) / L
        z0, z1 = sts[0], sts[-1]
        # (2026-12-16) the extra turns at each end (25.7.3.4) - close, a bar's width a turn
        extra = max(0.0, getattr(r, "spiral_end_turns", 1.5) or 0.0)
        tight = max(td / L, 1e-6)
        n_x = int(math.ceil(extra * 36))
        pts = [(z0 - tight * extra * k / n_x, -2 * math.pi * extra * k / n_x) for k in range(n_x, 0, -1)]
        n_pts = max(2, int(math.ceil((z1 - z0) / s_mid * 36)) + 1)
        pts += [(z0 + (z1 - z0) * i / (n_pts - 1), 2 * math.pi * (z1 - z0) * i / (n_pts - 1) / s_mid)
                for i in range(n_pts)]
        th_end = pts[-1][1]
        pts += [(z1 + tight * extra * k / n_x, th_end + 2 * math.pi * extra * k / n_x) for k in range(1, n_x + 1)]
        helix = []
        for st_i, th in pts:
            st_i = min(max(st_i, 0.0), length)
            t_i = st_i / length if up > 0 else 1.0 - st_i / length
            helix.append(pl.at(t_i, rr * math.sin(th), rr * math.cos(th)))
        out.tie.append((np.array(helix), td, name, r.tie_size))
    for k_tie, st in enumerate(sts):
        t = st / length if up > 0 else 1.0 - st / length
        turn = k_tie + 2 * level  # (the hooks staggered from one tie to the next, 25.7.2.3.1 / 25.3.5)
        for leg, n_close in hand_ties:  # (2026-12-13: ties drawn by hand, at every tie of the column)
            line = pl.at_many(t, leg[:, 0] / L, leg[:, 1] / L) + axis * (3 * td / L)
            if n_close:  # (the closing hook beside the opening one)
                line[-n_close:] += axis * (td / L)
            out.tie.append((line, td, name, r.tie_size))
        if hand_only:  # (2026-12-15: a Section Designer section - the ties drawn by hand only)
            continue
        if spiral:
            continue
        if circular:
            ring = circular_hoop(pl, t, (d2 / 2 - c) / L, R, hk["tie_ext90"] / L, max(r.bars_total, 0), turn,
                                 axis * (td / L), L)
            out.tie.append((ring, td, name, r.tie_size))
            continue
        h2, h3 = (d2 / 2 - c) / L, (d3 / 2 - c) / L
        pts2, n_close = hoop_2d(h3, h2, R, hk["ext135"] / L)  # (u along local 3, v along local 2)
        su, sv = ((1, 1), (-1, 1), (-1, -1), (1, -1))[turn % 4]  # (the closing corner goes round)
        ring = pl.at_many(t, sv * pts2[:, 1], su * pts2[:, 0])
        ring[-n_close:] += axis * (td / L)
        out.tie.append((ring, td, name, r.tie_size))
        # cross ties: legs beyond 2 in each direction, wrapped round the bars between the corners
        e2b, e3b = (d2 / 2 - cover - td - db / 2) / L, (d3 / 2 - cover - td - db / 2) / L
        Rc = max(R, (db + td) / 2 / L)
        rest = Rc - (db + td) / 2 / L
        for legs, n, across in ((r.tie_legs_2, max(r.bars_3, 2), True), (r.tie_legs_3, max(r.bars_2, 2), False)):
            # (bars placed by hand only: the perimeter tie - no cross ties on the pattern's places)
            inner = max(0, (legs or 2) - 2) if getattr(r, "pattern", True) else 0
            if inner <= 0 or n < 3:
                continue
            e = e3b if across else e2b
            spots = [-e + 2 * e * j / (n - 1) for j in range(1, n - 1)]
            for j in range(1, inner + 1):
                want = -e + 2 * e * j / (inner + 1)
                x = min(spots, key=lambda s_: abs(s_ - want))
                # the 90-degree hooks of successive cross ties on the same bars: alternated end
                # for end (25.3.5(e))
                flip = -1.0 if turn % 2 else 1.0
                if across:  # (a leg along local 2 at y3 = x, holding the bars at y2 = +-e2)
                    p2 = cross_tie_2d((x, e2b), (x, -e2b), Rc, hk["ext135"] / L, hk["tie_ext90"] / L, rest)
                    leg = np.array([pl.at(t, flip * v, u) for u, v in p2])
                else:  # (a leg along local 3 at y2 = x, holding the bars at y3 = +-e3)
                    p2 = cross_tie_2d((x, e3b), (x, -e3b), Rc, hk["ext135"] / L, hk["tie_ext90"] / L, rest)
                    leg = np.array([pl.at(t, u, flip * v) for u, v in p2])
                out.tie.append((leg + axis * (2 * td / L), td, name, r.tie_size))


def hand_tie_lines(model, r, sec, td: float, hk) -> List[tuple]:
    """(2026-12-13) The ties drawn by hand of a column in its section: [((n, 2) array of (y2, y3)
    in m, the number of points of its closing hook)] - a tie round bars: its outline round them,
    its ends hooked 135 degrees round the first bar; a cross tie: its leg with a 135-degree hook
    round one bar and a 90-degree hook round the other (:func:`cross_tie_2d`)."""
    from ..app.reinforcement_views import hoop_with_hooks
    from ..model.reinforcement import TIE_ON_BAR, column_free_ties
    ties = column_free_ties(r)
    if not ties or td <= 0:
        return []
    L = model.units.factor("length")
    diam = _sizes(model)
    bars = column_bars(model, r, sec)

    def radius(y2, y3):
        near = [diam.get(sz, 0.0) for a, b, sz in bars if math.hypot(a - y2, b - y3) <= TIE_ON_BAR]
        return (max(near) if near else diam.get(r.bar_size, 0.0)) / 2
    out = []
    for t in ties:
        pts = [(a * L, b * L) for a, b in zip(t.y2, t.y3)]
        got = free_tie_line(pts, [radius(*q) for q in pts], t.closed, td, hk)
        if got is not None:
            out.append(got)
    return out


def _round(sec) -> bool:
    from ..model.reinforcement import is_round
    return is_round(sec)


def free_tie_line(pts, radii, closed: bool, td: float, hk) -> Optional[tuple]:
    """(2026-12-15) One tie drawn by hand round bars at ``pts`` [(y2, y3)] m of radii ``radii`` m:
    ((n, 2) array of (y2, y3) m, the number of points of its closing hook) - closed (3 or more):
    its outline round them, its ends hooked 135 degrees round the first bar; else a cross tie
    from the first to the second (:func:`cross_tie_2d`); None: nothing to draw."""
    from ..app.reinforcement_views import hoop_with_hooks
    if closed and len(pts) >= 3:
        rr = max(radii) + td / 2
        ring, n_close = hoop_with_hooks([(b, a) for a, b in pts], rr, hk["ext135"], arc=6)  # (x = 3, y = 2)
        return np.array([(y, x) for x, y in ring]), n_close
    if len(pts) < 2:
        return None
    (a2, a3), (b2, b3) = pts[0], pts[1]
    length = math.hypot(b2 - a2, b3 - a3)
    if length <= 0:
        return None
    ra, rb = radii[0] + td / 2, radii[1] + td / 2
    Rc = max(ra, rb, (hk["tie_bend"] + td) / 2)
    p2 = np.array(cross_tie_2d((0.0, length), (0.0, 0.0), Rc, hk["ext135"], hk["tie_ext90"], Rc - max(ra, rb)))
    e = np.array([(b2 - a2) / length, (b3 - a3) / length])  # (A -> B, as (2, 3))
    n = np.array([-e[1], e[0]])
    return np.array([(a2, a3) + e * v + n * u for u, v in p2]), 0


def circular_hoop(pl, t: float, rr: float, R: float, ext: float, n_bars: int, turn: int, rise, L: float) -> np.ndarray:
    """A circular tie / hoop (ACI 318-19 25.7.2.4.1, 25.3.4) at fraction ``t`` of the column: a
    full turn of centre-line radius ``rr``, its ends lapped past each other by at least 150 mm,
    each end bent 90 degrees round a longitudinal bar (bend radius ``R``) with its extension
    ``ext`` running into the core; the lap staggered round the column from one hoop to the
    next (``turn``).  ``rise``: how far the hoop climbs over its length (one tie diameter, so
    the lapped ends lie beside each other).  Lengths in model units (``L``: m per unit)."""
    n = max(int(n_bars), 0)
    step = 2 * math.pi / n if n else 0.0
    lap = (0.150 / L) / max(rr, 1e-9)  # (the angle of 150 mm of lap)
    if n:  # (both hooks at a bar: the lap runs over whole bar spacings)
        lap = math.ceil(lap / step - 1e-9) * step
        a0 = (turn * max(1, n // 4) % n) * step
    else:
        a0 = turn * math.pi / 2
    a1 = a0 + 2 * math.pi + lap

    def on(a):
        return np.array([rr * math.cos(a), rr * math.sin(a)])

    def hook(a, sense):
        # from the point at angle a: on along the tangent, a 90-degree bend of radius R, then
        # ``ext`` straight towards the centre (sense +1 the end of the hoop, -1 its start)
        tang = sense * np.array([-math.sin(a), math.cos(a)])
        inward = -np.array([math.cos(a), math.sin(a)])
        corner = on(a) + tang * R
        return fillet([on(a), corner, corner + inward * (R + ext)], R)[1:]
    arc = [on(a) for a in np.linspace(a0, a1, max(24, int(36 * (a1 - a0) / (2 * math.pi))))]
    pts2 = [q for q in hook(a0, -1.0)[::-1]] + arc + [q for q in hook(a1, 1.0)]
    m_ = len(pts2) - 1
    return np.array([pl.at(t, u, v) + rise * (k / m_) for k, (u, v) in enumerate(pts2)])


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
        cols_at: Dict[str, List[str]] = {}
        for n, f in m.frames.items():
            if f.type == "Column":
                cols_at.setdefault(f.point_i, []).append(n)
                cols_at.setdefault(f.point_j, []).append(n)
        for line in beam_lines(m, beams):
            _beam_line_bars(m, line, out, only, cols_at)
    if cols:
        from ..model.reinforcement import column_stacks
        above, below, level = {}, {}, {}
        for stack in column_stacks(m, cols):
            for i, n in enumerate(stack):
                level[n] = i
            for lo, hi in zip(stack, stack[1:]):
                above[lo] = hi
                below[hi] = lo
        for n in cols:
            _column_bars(m, n, out, above.get(n), below.get(n), level.get(n, 0))
    return out


def joint_marks(model, lower: str, upper: str) -> Optional[dict]:
    """The joint of column ``lower`` with ``upper`` for the 3-D picture (P-I): where its bars
    are at the floor, in the model's length units - "in_line" (n, 3): a bar below with a bar
    above on its line; "lower_alone" / "upper_alone": bars with no partner; "size": the bar
    diameter below (m); "text": the joint in a line.  None when there is no joint to show."""
    from ..model.column_rebar import column_splice, own_bars
    from ..model.reinforcement import longitudinal_sizes
    if lower not in model.frames or upper not in model.frames:
        return None
    sp = column_splice(model, lower, upper)
    j = column_joint(model, lower, upper, mechanical=sp["kind"] == "mechanical")
    if j is None or sp["kind"] == "hook":
        return None
    if sp["kind"] == "none":
        # Nominal axes alone cannot resolve missing bar or development data.
        j.update(pairs=[], lower_only=list(range(len(j["lower"]))),
                 upper_only=list(range(len(j["upper"]))))
    L = model.units.factor("length")
    lo, up = j["lower"] / L, j["upper"] / L
    pairs = [i for i, _k in j["pairs"]]
    r = own_bars(model.frames[lower])
    sizes = _sizes(model)
    db = max((sizes.get(name, 0.0) for name in longitudinal_sizes("Column", r)), default=0.0)
    n, a, b = len(pairs), len(j["lower_only"]), len(j["upper_only"])
    text = f"Joint {lower} / {upper}: {n} {'bar' if n == 1 else 'bars'} in line"
    if a or b:
        text += f"; alone below {a}, above {b} (red)"
    if sp["kind"] == "none":
        text += " · unresolved"
    elif j["size_conflicts"]:
        text += " · different diameters"
    elif sp["kind"] == "lap":
        text += " · nominal axes only"
    return {"in_line": lo[pairs].reshape(-1, 3), "lower_alone": lo[j["lower_only"]].reshape(-1, 3),
            "upper_alone": up[j["upper_only"]].reshape(-1, 3), "size": db, "text": text}
