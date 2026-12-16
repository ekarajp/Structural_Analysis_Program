"""Panel loads: surface loads on a polygon that are carried to the frames (and
shells) under it - the CYPE 3D *load panels / surface loads*, extended with a
two-way option.

A panel is a planar polygon (any orientation).  Its loads per pattern are
uniform or vary linearly with height (wind / earth pressure on a sloping or
vertical panel).  The panel does not add stiffness: the load is converted to
member loads before the analysis, so the model stays the same with or without
panels.  The resulting line loads can be displayed on the members.

Distribution
------------
* ``one_way``: the panel spans in one direction ``span_dir`` (a unit vector in
  the panel plane).  The panel is cut into thin strips parallel to the span.
  Each strip is a simply supported continuous "joist" resting on every receiving
  bar it crosses (bars with a component perpendicular to the span direction,
  CYPE rule); the strip load between two consecutive supports is split half to
  each (statically determinate, as CYPE's *simply supported simulation*).  Load
  outside the outermost supports is cantilevered to the nearest support.
* ``two_way``: ETABS / SAFE style tributary areas: every point of the panel
  loads the nearest supporting bar measured in the panel plane (the 45-degree
  yield-line split for a rectangular panel on four beams, trapezoids and
  triangles).  Implemented by sampling the panel on a fine grid and assigning
  each sample to its nearest receiving bar.
* ``shells``: no bar distribution; the load is applied as pressure to the area
  objects overlapping the panel (the CYPE "shell inside a panel" rule).

The output of :func:`distribute` is, per receiving frame object, a piecewise
linear line load along the member (``stations`` in relative 0..1 and ``values``
force / length) plus the resultant checks, so the caller can compare the total
applied load with the total on the bars.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .geometry import cross3
from . import panel_balance

XYZ = Tuple[float, float, float]


@dataclass
class BarLoad:
    frame: str
    stations: np.ndarray  # relative positions 0..1 along the member (sorted)
    values: np.ndarray  # load per unit length at the stations (sign: along ``direction``)
    direction: np.ndarray  # global unit vector of the load
    total: float = 0.0  # resultant force on the bar (for checks)


@dataclass
class PanelResult:
    bar_loads: List[BarLoad]
    shell_pressures: Dict[str, float]  # area name -> pressure (force / area along the direction)
    applied_total: float  # total load of the panel (force)
    carried_total: float  # sum carried by bars and shells
    # "shells": the panel polygon for an area only partly under the panel (None / absent:
    # the whole area is loaded) and the loaded part of each area (area units)
    shell_regions: Dict[str, Optional[np.ndarray]] = field(default_factory=dict)
    shell_loaded_area: Dict[str, float] = field(default_factory=dict)
    # two-way with ``overhang``: load beyond the bar it goes to with nothing on the far side
    # (a cantilever part of a membrane floor) - its moment about that bar, per station
    overhangs: List["BarOverhang"] = field(default_factory=list)
    uncovered: Optional[float] = 0.0  # unsigned force in unsupported strips; None = no receivers


@dataclass
class BarOverhang:
    """The cantilever part of a two-way load on one bar: per station bin, ``S`` = sum of
    force x lever (force along ``direction``, lever >= 0 from the bar), ``outward`` = the
    (global) unit direction from the bar to that load."""

    frame: str
    stations: np.ndarray
    S: np.ndarray
    outward: np.ndarray  # (n, 3)
    direction: np.ndarray
    F: Optional[np.ndarray] = None  # the cantilever force per bin


@dataclass
class RegionAreaLoad:
    """An area load on the part of an area inside ``region`` (3D polygon in the area's
    plane): a "shells" load panel drawn over part of a floor or wall."""

    pattern: str
    value: float
    direction: str
    region: Optional[np.ndarray]  # None: the whole area
    fraction: float = 1.0  # loaded part of the whole area
    # a load varying with height: (z0, z1, value at z0, value at z1), model units, linear in
    # global Z between them (constant beyond); ``value`` is then only its mean for reports -
    # the mesher integrates the varying value over each element (exact force and moment)
    height: Optional[tuple] = None

    def at(self, z: float) -> float:
        """Intensity at height ``z`` (model units)."""
        if self.height is None:
            return float(self.value)
        z0, z1, v0, v1 = self.height
        if abs(z1 - z0) < 1e-12:
            return 0.5 * (v0 + v1)
        t = min(max((z - z0) / (z1 - z0), 0.0), 1.0)
        return v0 + (v1 - v0) * t


def integral_over(poly3, region3, pfun, holes=()) -> float:
    """Integral of ``pfun(xyz)`` (linear in xyz) over planar polygon ``poly3`` inside
    ``region3`` (None: all of it), less ``holes`` - exact for a linear function."""
    from .polygon2d import clip_convex, signed_area, triangulate
    P = np.asarray(poly3, float)
    o, e1, e2, _ = polygon_frame(P)
    to2 = lambda Q: np.array([[(q - o) @ e1, (q - o) @ e2] for q in np.asarray(Q, float)])  # noqa: E731
    to3 = lambda q: o + q[0] * e1 + q[1] * e2  # noqa: E731

    def over(subject2, region2):
        pieces = [subject2] if region2 is None else \
            [clip_convex(subject2, region2[list(t)]) for t in triangulate(region2)]
        tot = 0.0
        for pc in pieces:
            if len(pc) < 3:
                continue
            for i, j, k in triangulate(pc):
                tri = pc[[i, j, k]]
                tot += abs(signed_area(tri)) * float(pfun(to3(tri.mean(axis=0))))
        return tot
    S = to2(P)
    R = None if region3 is None else to2(region3)
    tot = over(S, R)
    for H in holes:
        H2 = to2(H)
        tot -= over(H2, R) if R is not None else over(H2, None)
    return tot


def _clip3(subject3, region3) -> list:
    """The parts of planar polygon ``subject3`` inside ``region3`` (same plane), as 3-D polygons."""
    from .polygon2d import clip_convex, triangulate
    P = np.asarray(subject3, float)
    o, e1, e2, _ = polygon_frame(P)
    to2 = lambda Q: np.array([[(q - o) @ e1, (q - o) @ e2] for q in np.asarray(Q, float)])  # noqa: E731
    S, R = to2(P), to2(region3)
    out = []
    for t in triangulate(R):
        pc = clip_convex(S, R[list(t)])
        if len(pc) >= 3:
            out.append(np.array([o + q[0] * e1 + q[1] * e2 for q in pc]))
    return out


def overlap_area_2d(subject: np.ndarray, region: np.ndarray) -> float:
    """Area of ``subject`` (any simple polygon) inside ``region`` (any simple polygon), 2D."""
    from .polygon2d import clip_convex, signed_area, triangulate
    R = np.asarray(region, float)
    tot = 0.0
    for i, j, k in triangulate(R):
        piece = clip_convex(np.asarray(subject, float), R[[i, j, k]])
        if len(piece) >= 3:
            tot += abs(signed_area(piece))
    return tot


# --------------------------------------------------------------- geometry
def polygon_frame(poly: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(origin, e1, e2, normal) of a planar polygon (Newell normal)."""
    P = np.asarray(poly, float)
    n = np.zeros(3)
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        n += cross3(a, b)
    ln = np.linalg.norm(n)
    if ln < 1e-12:
        raise ValueError("Panel polygon is degenerate")
    n /= ln
    e1 = P[1] - P[0]
    e1 -= n * (e1 @ n)
    if np.linalg.norm(e1) < 1e-12:
        e1 = cross3(n, (0, 0, 1))
        if np.linalg.norm(e1) < 1e-12:
            e1 = np.array([1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = cross3(n, e1)
    return P[0].copy(), e1, e2, n


def polygon_area(poly2: np.ndarray) -> float:
    x, y = poly2[:, 0], poly2[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def point_in_poly2(p, poly2: np.ndarray, edge_tol: float = 1e-9) -> bool:
    """Inside test; points on (or within ``edge_tol`` of) an edge count as inside,
    so beams along the panel edges receive load."""
    x, y = p
    inside = False
    n = len(poly2)
    for i in range(n):
        x1, y1 = poly2[i]
        x2, y2 = poly2[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xi = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < xi:
                inside = not inside
    if inside or edge_tol <= 0:
        return inside
    for i in range(n):
        a, b = poly2[i], poly2[(i + 1) % n]
        e = b - a
        L2 = float(e @ e)
        if L2 <= 0:
            continue
        t = min(max(float(((x - a[0]) * e[0] + (y - a[1]) * e[1]) / L2), 0.0), 1.0)
        if math.hypot(a[0] + t * e[0] - x, a[1] + t * e[1] - y) <= edge_tol:
            return True
    return False


def _edge_tol(poly2: np.ndarray) -> float:
    ext = float(np.max(poly2.max(axis=0) - poly2.min(axis=0))) or 1.0
    return 1e-6 * ext


def clip_segment_to_polygon(a2, b2, poly2: np.ndarray) -> List[Tuple[float, float]]:
    """Parameter intervals [(t0, t1)] of segment a2->b2 inside a convex or concave
    polygon (crossing count along the segment); the boundary counts as inside."""
    tol = _edge_tol(poly2)
    ts = [0.0, 1.0]
    d = b2 - a2
    n = len(poly2)
    for i in range(n):
        p, q = poly2[i], poly2[(i + 1) % n]
        e = q - p
        den = d[0] * e[1] - d[1] * e[0]
        if abs(den) < 1e-14:
            continue
        r = p - a2
        t = (r[0] * e[1] - r[1] * e[0]) / den
        u = (r[0] * d[1] - r[1] * d[0]) / den
        if 0.0 <= u <= 1.0 and 0.0 < t < 1.0:
            ts.append(float(t))
    ts = sorted(set(ts))
    out = []
    for t0, t1 in zip(ts[:-1], ts[1:]):
        mid = a2 + d * 0.5 * (t0 + t1)
        if point_in_poly2(mid, poly2, tol):
            out.append((t0, t1))
    return out


# ------------------------------------------------------------- receivers
@dataclass
class Receiver:
    name: str
    a: np.ndarray  # 2D in the panel plane
    b: np.ndarray
    a3: np.ndarray
    b3: np.ndarray
    joint_off: Optional[Tuple[np.ndarray, np.ndarray]] = None  # 2D ends of its joint line (an axis moved off it)


class FrameEnds(dict):
    """{frame: (end i, end j)} where the frames take loads, and ``joints`` {frame: (i, j)}:
    the line between their joints, for a frame whose axis is moved off it."""
    joints: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}


def receivers_in_panel(poly2: np.ndarray, frame_ends: Dict[str, Tuple[np.ndarray, np.ndarray]],
                       to2, plane_tol: float, normal: np.ndarray, origin: np.ndarray) -> List[Receiver]:
    """Frames lying in the panel plane (both ends within ``plane_tol`` of it) with
    some part inside the polygon."""
    out = []
    for name, (a3, b3) in frame_ends.items():
        if abs((a3 - origin) @ normal) > plane_tol or abs((b3 - origin) @ normal) > plane_tol:
            continue
        a2, b2 = to2(a3), to2(b3)
        if np.linalg.norm(b2 - a2) < 1e-12:
            continue
        if clip_segment_to_polygon(a2, b2, poly2):
            jt = getattr(frame_ends, "joints", {}).get(name)
            out.append(Receiver(name, a2, b2, a3, b3, None if jt is None else (to2(jt[0]), to2(jt[1]))))
    return out


# ------------------------------------------------------------ distribution
def _height_value(p3: np.ndarray, load) -> float:
    """Load intensity at a point: uniform, or linear in global Z between the
    panel's lowest and highest points."""
    if load.get("varying"):
        z0, z1, v0, v1 = load["z0"], load["z1"], load["value_lower"], load["value_upper"]
        if abs(z1 - z0) < 1e-12:
            return 0.5 * (v0 + v1)
        t = (p3[2] - z0) / (z1 - z0)
        return v0 + (v1 - v0) * min(max(t, 0.0), 1.0)
    return float(load["value"])


def distribute(poly: Sequence[XYZ], distribution: str, span_dir: Optional[XYZ], load: dict,
               direction: XYZ, frame_ends: Dict[str, Tuple[np.ndarray, np.ndarray]],
               receivers_allowed: Optional[set] = None, strips: int = 60, plane_tol: float = 1e-3,
               areas: Optional[Dict[str, np.ndarray]] = None, n_stations: int = 41,
               within: Optional[Sequence[XYZ]] = None, overhang: bool = False,
               supports: Sequence[Tuple[np.ndarray, np.ndarray]] = ()) -> PanelResult:
    """Distribute one load (``load``: {"value"} or {"varying": True, "value_lower",
    "value_upper", "z0", "z1"}) of a panel.  ``direction``: global unit vector of
    the load (e.g. (0, 0, -1) for gravity, the panel normal for wind)."""
    P = np.asarray(poly, float)
    origin, e1, e2, normal = polygon_frame(P)

    def to2(p):
        d = np.asarray(p, float) - origin
        return np.array([d @ e1, d @ e2])

    def to3(q):
        return origin + q[0] * e1 + q[1] * e2

    poly2 = np.array([to2(p) for p in P])
    area = polygon_area(poly2)
    dvec = np.asarray(direction, float)
    dvec = dvec / (np.linalg.norm(dvec) or 1.0)
    # total applied load (numerical integration for the varying case)
    applied = 0.0
    if load.get("varying"):  # exact (linear in z): as the carried part is integrated (recheck CIV-01:
        # a 40 x 40 sample of a triangle gave 217.3 for 213.3 and a false 1.8 % "not carried")
        applied = integral_over(P, None, lambda x: _height_value(x, load))
    else:
        applied = float(load["value"]) * area
    if distribution == "shells":
        # every area in the panel's plane under (part of) the panel: the load acts on the
        # part inside the panel only (an area half under the panel gets half the load)
        pressures, regions, loaded = {}, {}, {}
        if areas:
            for name, apoly in areas.items():
                if not all(abs((np.asarray(p) - origin) @ normal) <= plane_tol for p in apoly):
                    continue
                a2 = np.array([to2(p) for p in apoly])
                full = polygon_area(a2)
                inter = overlap_area_2d(a2, poly2)
                if full <= 0 or inter <= 1e-9 * full:
                    continue
                pressures[name] = _height_value(np.asarray(apoly, float).mean(axis=0), load)
                loaded[name] = inter
                regions[name] = None if inter >= full * (1 - 1e-9) else P.copy()
        carried = sum(pressures[n] * loaded[n] for n in pressures)
        return PanelResult([], pressures, applied, carried, regions, loaded)
    # ``within``: a host polygon (two-way only) - the receivers are the host's and only the
    # part of the panel inside the host counts (an opening taken out of a membrane floor)
    host2 = None if within is None else np.array([to2(p) for p in within])
    recs = receivers_in_panel(poly2 if host2 is None else host2, frame_ends, to2, plane_tol, normal, origin)
    if receivers_allowed is not None:
        recs = [r for r in recs if r.name in receivers_allowed]
    if not recs:
        return PanelResult([], {}, applied, 0.0, uncovered=None)
    # accumulated load per receiver at fixed stations
    stations = np.linspace(0.0, 1.0, n_stations)
    acc: Dict[str, np.ndarray] = {r.name: np.zeros(n_stations) for r in recs}  # force per station bin
    ov_S: Dict[str, np.ndarray] = {}
    ov_o: Dict[str, np.ndarray] = {}
    ov_F: Dict[str, np.ndarray] = {}
    uncovered = 0.0
    if distribution == "one_way":
        if span_dir is None:
            raise ValueError("one-way panel needs a span direction")
        s3 = np.asarray(span_dir, float)
        s2 = np.array([s3 @ e1, s3 @ e2])
        if np.linalg.norm(s2) < 1e-12:
            raise ValueError("span direction must lie in the panel plane")
        s2 /= np.linalg.norm(s2)
        t2 = np.array([-s2[1], s2[0]])  # strip offset direction (perpendicular to the span)
        # receivers that can carry a one-way load: not parallel to the span (CYPE rule)
        carriers = [r for r in recs if abs(np.cross(np.append(r.b - r.a, 0), np.append(s2, 0))[2])
                    > 1e-9 * np.linalg.norm(r.b - r.a)]
        if not carriers:
            if host2 is None:  # (said once per floor / panel, not for its openings or patches)
                NOTES.append(f"one-way floor with no beam across its span anywhere (local 1 = "
                             f"{_vec_text(to3(s2) - origin)}; the beams there run along it): {abs(applied):.4g} "
                             f"not carried - turn the span (local axis angle + 90), add beams across it, or use "
                             f"a two-way floor")
            return PanelResult([], {}, applied, 0.0, uncovered=None)
        spans_ = _carrier_spans(carriers, t2)
        grid = _strip_grid(poly2, t2, strips, [x for sp in spans_ for x in sp])
        # a strip of width w lands on a bar over w / sin(angle): its load is spread over that
        # band (half width in u of the bar), not put at one point - with many line-load
        # stations a point per strip would make a uniform floor load a saw tooth
        bsin = {r.name: abs(float((r.b - r.a)[0] * s2[1] - (r.b - r.a)[1] * s2[0])) for r in carriers}
        along = poly2 @ s2
        a0, a1 = float(along.min()) - 1.0, float(along.max()) + 1.0
        gx = np.array([0.5 - 0.5 / math.sqrt(3.0), 0.5 + 0.5 / math.sqrt(3.0)])  # 2-point Gauss on [0, 1]
        parallel = [r for r in recs if r not in carriers]
        lost_band: Dict[Tuple[float, float], float] = {}  # not carried per strip
        edge_f: Dict[str, float] = {}
        for lo_s, hi_s in grid:
            oc, w = 0.5 * (lo_s + hi_s), hi_s - lo_s
            band = {nm: 0.5 * w / v for nm, v in bsin.items()}
            A = s2 * a0 + t2 * oc
            B = s2 * a1 + t2 * oc
            inside = clip_segment_to_polygon(A, B, poly2)
            if inside and host2 is not None:  # a region on a floor: only its part on that floor
                inside = _intersect_intervals(inside, clip_segment_to_polygon(A, B, host2))
            if not inside:
                continue
            d = B - A
            dl = float(np.linalg.norm(d))
            sup = _strip_supports(A, B, carriers)
            # the strip is cut at its supports; each piece is integrated exactly (2-point
            # Gauss: a load linear along the strip times the linear share of the support)
            ts = sorted({s[0] for s in sup})
            for t0, t1 in inside:
                cuts = [t0] + [t for t in ts if t0 < t < t1] + [t1]
                for ta, tb in zip(cuts[:-1], cuts[1:]):
                    if tb - ta <= 1e-15:
                        continue
                    for g in gx:
                        tm = ta + g * (tb - ta)
                        pm = A + d * tm
                        q = 0.5 * _height_value(to3(pm), load) * w * (tb - ta) * dl
                        if q == 0.0:
                            continue
                        if not sup:  # no bar across the span under this strip
                            cls = strip_class(oc, spans_, parallel, t2)
                            if isinstance(cls, tuple):  # a floor edge outside a bar along the span:
                                # it cantilevers sideways from that bar (force and root moment)
                                rb = cls[1]
                                half = 0.25 * (tb - ta) * dl / (float(np.linalg.norm(rb.b - rb.a)) or 1.0)
                                _edge_overhang(rb, pm, q, stations, e1, e2,
                                               (ov_S, ov_o, ov_F) if overhang else None, acc, half)
                                edge_f[rb.name] = edge_f.get(rb.name, 0.0) + q
                                continue
                            uncovered += abs(q)
                            lost_band[(lo_s, hi_s)] = lost_band.get((lo_s, hi_s), 0.0) + abs(q)
                            continue
                        left = [s_ for s_ in sup if s_[0] <= tm]
                        right = [s_ for s_ in sup if s_[0] > tm]
                        if left and right:
                            sl, sr = left[-1], right[0]
                            span = sr[0] - sl[0]
                            fr = (tm - sl[0]) / span if span > 0 else 0.5
                            _add_band(acc, sl, q * (1 - fr), stations, band[sl[1].name])
                            _add_band(acc, sr, q * fr, stations, band[sr[1].name])
                        else:  # cantilever beyond the last support: the force to it, and (a
                            # membrane floor overhang) its moment about the bar as the two-way rule
                            sp = left[-1] if left else right[0]
                            _add_band(acc, sp, q, stations, band[sp[1].name])
                            if overhang:
                                _one_way_overhang(sp, pm, q, stations, e1, e2, (ov_S, ov_o, ov_F))
        for bname, fq in edge_f.items():
            EDGE_RAW.append((bname, fq, overhang))
        bands: List[List[float]] = []  # adjacent strips not carried, as one band each
        for (lo_s, hi_s) in sorted(lost_band):
            if bands and abs(bands[-1][1] - lo_s) <= 1e-9 * max(1.0, abs(hi_s - lo_s)):
                bands[-1][1] = hi_s
                bands[-1][2] += lost_band[(lo_s, hi_s)]
            else:
                bands.append([lo_s, hi_s, lost_band[(lo_s, hi_s)]])
        for lo_, hi_, fq in bands:
            if fq == 0.0:
                continue
            p_lo, p_hi = to3(t2 * lo_ + s2 * float(along.mean())), to3(t2 * hi_ + s2 * float(along.mean()))
            NOTES.append(f"one-way strips with no beam across the span (local 1 = {_vec_text(to3(s2) - origin)}): "
                         f"{abs(fq):.4g} not carried, between the lines through "
                         f"({_vec_text(p_lo)}) and ({_vec_text(p_hi)}) along the span - add a beam across them, "
                         f"turn the span, or use a two-way floor")
    elif distribution == "two_way":
        sup2 = [(to2(a), to2(b)) for a, b in supports
                if abs((np.asarray(a, float) - origin) @ normal) <= plane_tol
                and abs((np.asarray(b, float) - origin) @ normal) <= plane_tol]
        _two_way(poly2, host2, recs, sup2, load, origin, e1, e2, stations, acc,
                 (ov_S, ov_o, ov_F) if overhang else None)
    else:
        raise ValueError(f"unknown panel distribution {distribution!r}")
    out = []
    carried = 0.0
    for r in recs:
        forces = acc[r.name]
        if not np.any(forces):
            continue
        L = float(np.linalg.norm(r.b3 - r.a3))
        # bin forces -> load per unit length at the stations (bins half-width at the ends)
        widths = np.full(n_stations, L / (n_stations - 1))
        widths[0] *= 0.5
        widths[-1] *= 0.5
        values = forces / widths
        out.append(BarLoad(r.name, stations.copy(), values, dvec, float(forces.sum())))
        carried += float(forces.sum())
    if host2 is not None:
        applied = carried  # the part inside the host
    ovs = []
    for name, S in [(r.name, ov_S[r.name]) for r in recs if r.name in ov_S]:  # (in the bars' order)
        if not np.any(S):
            continue
        O = ov_o[name]
        # a bin with no sample of its own takes the direction of its neighbours
        for k in range(n_stations):
            if np.linalg.norm(O[k]) < 1e-15:
                near = [j for j in range(n_stations) if np.linalg.norm(O[j]) > 1e-15]
                if near:
                    O[k] = O[min(near, key=lambda j: abs(j - k))]
        O = O / np.maximum(np.linalg.norm(O, axis=1), 1e-300)[:, None]
        ovs.append(BarOverhang(name, stations.copy(), S, O, dvec, ov_F[name]))
    return PanelResult(out, {}, applied, carried, overhangs=ovs, uncovered=uncovered)


def _inside_many(Q: np.ndarray, poly2: np.ndarray, edge_tol: float = 1e-9) -> np.ndarray:
    """:func:`point_in_poly2` for many points (N, 2) at once (same rule)."""
    x, y = Q[:, 0], Q[:, 1]
    inside = np.zeros(len(Q), bool)
    n = len(poly2)
    for i in range(n):
        x1, y1 = poly2[i]
        x2, y2 = poly2[(i + 1) % n]
        if y1 == y2:
            continue
        cross = (y1 > y) != (y2 > y)
        xi = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
        inside ^= cross & (x < xi)
    if edge_tol <= 0:
        return inside
    rest = ~inside
    if not rest.any():
        return inside
    near = np.zeros(len(Q), bool)
    for i in range(n):
        a, b = poly2[i], poly2[(i + 1) % n]
        e = b - a
        L2 = float(e @ e)
        if L2 <= 0:
            continue
        t = np.clip(((x - a[0]) * e[0] + (y - a[1]) * e[1]) / L2, 0.0, 1.0)
        near |= np.hypot(a[0] + t * e[0] - x, a[1] + t * e[1] - y) <= edge_tol
    return inside | (rest & near)


def _ray_hits_many(P: np.ndarray, V: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """:func:`_ray_hits` for many rays (N, 2) against one segment: t (inf when none)."""
    e = b - a
    den = V[:, 0] * e[1] - V[:, 1] * e[0]
    ok = np.abs(den) >= 1e-14
    den = np.where(ok, den, 1.0)
    w = a - P
    t = (w[:, 0] * e[1] - w[:, 1] * e[0]) / den
    sp = (w[:, 0] * V[:, 1] - w[:, 1] * V[:, 0]) / den
    hit = ok & (t > 0) & (sp >= -1e-9) & (sp <= 1 + 1e-9)
    return np.where(hit, t, np.inf)


def _two_way(poly2, host2, recs, sup2, load, origin, e1, e2, stations, acc, ov):
    """Two-way (nearest bar) distribution of the load on the polygon: a 128 x 128 grid of
    cells (a cell partly inside counts by 4 x 4 sub-samples), each cell's load to the
    nearest point of the nearest bar.  ``ov`` = (S, outward, F) dicts: the cantilever
    part (nothing beyond the load inside the floor) is collected there too."""
    n_stations = len(stations)
    g = 128
    lo, hi = poly2.min(axis=0), poly2.max(axis=0)
    span = hi - lo
    cell = float(np.prod(span)) / (g * g)
    sub = 4
    ii, jj = np.meshgrid(np.arange(g), np.arange(g), indexing="ij")
    ii, jj = ii.ravel(), jj.ravel()
    corner = [_inside_many(lo + span * np.column_stack(((ii + a) / g, (jj + b) / g)), poly2)
              for a in (0, 1) for b in (0, 1)]
    n_in = sum(c.astype(int) for c in corner)
    centre = lo + span * np.column_stack(((ii + 0.5) / g, (jj + 0.5) / g))
    frac = np.zeros(len(ii))
    frac[n_in == 4] = 1.0
    none = n_in == 0
    if none.any():
        idx = np.nonzero(none)[0]
        frac[idx[_inside_many(centre[idx], poly2)]] = 1.0
    part = (n_in > 0) & (n_in < 4)
    if part.any():
        idx = np.nonzero(part)[0]
        cnt = np.zeros(len(idx))
        for a in range(sub):
            for b in range(sub):
                q = lo + span * np.column_stack(((ii[idx] + (a + 0.5) / sub) / g, (jj[idx] + (b + 0.5) / sub) / g))
                cnt += _inside_many(q, poly2)
        frac[idx] = cnt / (sub * sub)
    keep = frac > 0.0
    if host2 is not None:
        keep &= _inside_many(centre, host2)
    Q = centre[keep]
    frac = frac[keep]
    if load.get("varying"):
        z0, z1, v0, v1 = load["z0"], load["z1"], load["value_lower"], load["value_upper"]
        if abs(z1 - z0) < 1e-12:
            val = np.full(len(Q), 0.5 * (v0 + v1))
        else:
            z = origin[2] + Q[:, 0] * e1[2] + Q[:, 1] * e2[2]
            val = v0 + (v1 - v0) * np.clip((z - z0) / (z1 - z0), 0.0, 1.0)
    else:
        val = np.full(len(Q), float(load["value"]))
    force = val * cell * frac
    Q, force = panel_balance.conserve_signs(
        Q, force, poly2, host2, lambda q: _height_value(origin + q[0] * e1 + q[1] * e2, load))
    if not len(Q):
        return
    # nearest bar; a sample as near to two bars or more (the diagonal of a square bay)
    # is shared equally between them (not all to the first: the result must not depend
    # on the order of the bars)
    nR = len(recs)
    D = np.empty((nR, len(Q)))
    U = np.empty((nR, len(Q)))
    for k, r in enumerate(recs):
        e = r.b - r.a
        L2 = float(e @ e)
        uc = np.clip(((Q - r.a) @ e) / L2, 0.0, 1.0)
        U[k] = uc
        D[k] = np.linalg.norm(r.a + uc[:, None] * e - Q, axis=1)
    dmin = D.min(axis=0)
    scale = float(np.max(span)) if len(span) else 1.0
    tie = D <= dmin * (1.0 + 1e-9) + 1e-12 * scale
    share = 1.0 / tie.sum(axis=0)
    kk, ss = np.nonzero(tie)  # one row per (bar, sample) pair
    best_r, best_u, best_d = kk, U[kk, ss], D[kk, ss]
    force = force[ss] * share[ss]
    Q = Q[ss]
    x = best_u * (n_stations - 1)
    i0 = np.minimum(np.floor(x).astype(int), n_stations - 1)
    f = np.where(i0 >= n_stations - 1, 0.0, x - i0)
    i1 = np.minimum(i0 + 1, n_stations - 1)
    A = np.zeros((len(recs), n_stations))
    np.add.at(A, (best_r, i0), force * (1 - f))
    np.add.at(A, (best_r, i1), force * f)
    for k, r in enumerate(recs):
        acc[r.name] += A[k]
    if ov is None:
        return
    ov_S, ov_o, ov_F = ov
    sel = (best_d > 1e-9) & (force != 0.0)
    if not sel.any():
        return
    idx = np.nonzero(sel)[0]
    ends_a = np.array([recs[k].a for k in best_r[idx]])
    ends_b = np.array([recs[k].b for k in best_r[idx]])
    foot = ends_a + best_u[idx][:, None] * (ends_b - ends_a)
    d0 = best_d[idx]
    V = (Q[idx] - foot) / d0[:, None]
    P = host2 if host2 is not None else poly2
    exit_t = np.full(len(idx), np.inf)
    m = len(P)
    for i in range(m):
        t = _ray_hits_many(foot, V, P[i], P[(i + 1) % m])
        t = np.where(t > d0 * (1 - 1e-9), t, np.inf)
        exit_t = np.minimum(exit_t, t)
    exit_t = np.where(np.isinf(exit_t), d0, exit_t)
    reach = exit_t * (1 + 1e-6) + 1e-9
    supported = np.zeros(len(idx), bool)
    for k, r in enumerate(recs):
        t = _ray_hits_many(foot, V, r.a, r.b)
        supported |= (best_r[idx] != k) & (t > d0 * 0.5) & (t <= reach)
    for a, b in sup2:
        t = _ray_hits_many(foot, V, a, b)
        supported |= (t > d0 * 0.5) & (t <= reach)
    over = ~supported
    if not over.any():
        return
    oi = idx[over]
    Fo = force[oi]
    So = Fo * best_d[oi]
    O3 = V[over][:, :1] * e1 + V[over][:, 1:2] * e2
    k_near = np.rint(best_u[oi] * (n_stations - 1)).astype(int)
    for k in np.unique(best_r[oi]):
        name = recs[k].name
        mk = best_r[oi] == k
        if name not in ov_S:
            ov_S[name] = np.zeros(n_stations)
            ov_o[name] = np.zeros((n_stations, 3))
            ov_F[name] = np.zeros(n_stations)
        np.add.at(ov_S[name], i0[oi][mk], So[mk] * (1 - f[oi][mk]))
        np.add.at(ov_S[name], i1[oi][mk], So[mk] * f[oi][mk])
        np.add.at(ov_F[name], i0[oi][mk], Fo[mk] * (1 - f[oi][mk]))
        np.add.at(ov_F[name], i1[oi][mk], Fo[mk] * f[oi][mk])
        np.add.at(ov_o[name], k_near[mk], O3[mk] * np.abs(So[mk])[:, None])


def _two_way_reference(poly2, host2, recs, sup2, load, origin, e1, e2, stations, acc, ov):
    """The sample-by-sample two-way distribution (kept as the reference of
    :func:`_two_way`, which does the same with arrays)."""
    n_stations = len(stations)

    def to3(q):
        return origin + q[0] * e1 + q[1] * e2
    overhang = ov is not None
    ov_S, ov_o, ov_F = ov if overhang else ({}, {}, {})
    g = 128
    lo, hi = poly2.min(axis=0), poly2.max(axis=0)
    cell = np.prod(hi - lo) / (g * g)
    sub = 4  # sub-samples per cell: the fraction of a boundary cell inside the panel
    offs = [((a + 0.5) / sub, (b + 0.5) / sub) for a in range(sub) for b in range(sub)]
    samples = []
    for i in range(g):
        for j in range(g):
            corners_in = [point_in_poly2(lo + (hi - lo) * ((i + a) / g, (j + b) / g), poly2)
                          for a in (0, 1) for b in (0, 1)]
            if not any(corners_in):
                q2 = lo + (hi - lo) * ((i + 0.5) / g, (j + 0.5) / g)
                if not point_in_poly2(q2, poly2):
                    continue
                frac = 1.0
            elif all(corners_in):
                frac = 1.0
            else:
                frac = sum(point_in_poly2(lo + (hi - lo) * ((i + a) / g, (j + b) / g), poly2)
                           for a, b in offs) / len(offs)
                if frac == 0.0:
                    continue
            q2 = lo + (hi - lo) * ((i + 0.5) / g, (j + 0.5) / g)
            if host2 is not None and not point_in_poly2(q2, host2):
                continue
            samples.append((q2, _height_value(to3(q2), load) * cell * frac))
    Q, F = panel_balance.conserve_signs(
        np.array([q for q, _ in samples]).reshape(-1, 2), np.array([f for _, f in samples]),
        poly2, host2, lambda q: _height_value(to3(q), load))
    for q2, force in zip(Q, F):
        cand = []
        for r in recs:
            e = r.b - r.a
            L2 = float(e @ e)
            u = float((q2 - r.a) @ e) / L2
            uc = min(max(u, 0.0), 1.0)
            cand.append((float(np.linalg.norm(r.a + uc * e - q2)), r, uc))
        dmin = min(c[0] for c in cand)
        scale = float(np.max(hi - lo))
        near = [c for c in cand if c[0] <= dmin * (1.0 + 1e-9) + 1e-12 * scale]  # a tie: shared
        for best in near:
            _ref_one(best, force / len(near), acc, stations, overhang, recs, sup2, host2, poly2, e1, e2,
                     ov_S, ov_o, ov_F, n_stations, q2)


def _ref_one(best, force, acc, stations, overhang, recs, sup2, host2, poly2, e1, e2, ov_S, ov_o, ov_F,
             n_stations, q2):
    """One (bar, share) of a sample of :func:`_two_way_reference`."""
    _add(acc, (0.0, best[1], best[2]), force, stations)
    if overhang and best[0] > 1e-9 and force != 0.0:
        foot = best[1].a + best[2] * (best[1].b - best[1].a)
        v = (q2 - foot) / best[0]
        if _overhangs(foot, v, best[0], best[1].name, recs, sup2, host2 if host2 is not None else poly2):
            o3 = v[0] * e1 + v[1] * e2
            if best[1].name not in ov_S:
                ov_S[best[1].name] = np.zeros(n_stations)
                ov_o[best[1].name] = np.zeros((n_stations, 3))
                ov_F[best[1].name] = np.zeros(n_stations)
            _add(ov_S, (0.0, best[1], best[2]), force * best[0], stations)
            _add(ov_F, (0.0, best[1], best[2]), force, stations)
            k = int(round(best[2] * (n_stations - 1)))
            ov_o[best[1].name][k] += o3 * abs(force * best[0])


def _ray_hits(p, v, a, b) -> Optional[float]:
    """Distance along the ray p + t v (t > 0) to the segment a-b, or None."""
    e = b - a
    den = v[0] * e[1] - v[1] * e[0]
    if abs(den) < 1e-14:
        return None
    w = a - p
    t = (w[0] * e[1] - w[1] * e[0]) / den
    s = (w[0] * v[1] - w[1] * v[0]) / den
    if t > 0 and -1e-9 <= s <= 1 + 1e-9:
        return t
    return None


def _overhangs(foot, v, d0, own, recs, sup2, poly2) -> bool:
    """A load at ``foot + d0 v`` that went to the bar at ``foot``: True when there is no
    bar / support beyond it inside the floor (the floor is cantilevered there)."""
    exit_t = None
    m = len(poly2)
    for i in range(m):
        t = _ray_hits(foot, v, poly2[i], poly2[(i + 1) % m])
        if t is not None and t > d0 * (1 - 1e-9) and (exit_t is None or t < exit_t):
            exit_t = t
    if exit_t is None:
        exit_t = d0
    reach = exit_t * (1 + 1e-6) + 1e-9
    for r in recs:
        if r.name == own:
            continue
        t = _ray_hits(foot, v, r.a, r.b)
        if t is not None and d0 * 0.5 < t <= reach:
            return False
    for a, b in sup2:
        t = _ray_hits(foot, v, a, b)
        if t is not None and d0 * 0.5 < t <= reach:
            return False
    return True


def _one_way_overhang(sup, pm, force: float, stations: np.ndarray, e1, e2, ov) -> None:
    """A one-way strip piece of ``force`` at ``pm`` (panel plane) cantilevered from bar
    ``sup`` = (t, receiver, u): its moment about the bar (lever arm normal to the bar)
    goes to the overhang collection, as :func:`_two_way` does for an overhang."""
    ov_S, ov_o, ov_F = ov
    _, r, u = sup
    e = r.b - r.a
    L = float(np.linalg.norm(e))
    if L <= 0.0 or force == 0.0:
        return
    eh = e / L
    v = pm - (r.a + u * e)
    vp = v - (v @ eh) * eh  # normal to the bar, in the plane
    d = float(np.linalg.norm(vp))
    if d <= 1e-9:
        return
    o3 = (vp[0] * e1 + vp[1] * e2) / d
    n = len(stations)
    if r.name not in ov_S:
        ov_S[r.name] = np.zeros(n)
        ov_o[r.name] = np.zeros((n, 3))
        ov_F[r.name] = np.zeros(n)
    x = u * (n - 1)
    i = min(int(math.floor(x)), n - 1)
    f = 0.0 if i >= n - 1 else x - i
    j = min(i + 1, n - 1)
    S = force * d
    ov_S[r.name][i] += S * (1 - f)
    ov_S[r.name][j] += S * f
    ov_F[r.name][i] += force * (1 - f)
    ov_F[r.name][j] += force * f
    ov_o[r.name][int(round(x))] += o3 * abs(S)


def _strip_grid(poly2: np.ndarray, t2: np.ndarray, strips: int, breaks=()) -> List[Tuple[float, float]]:
    """One-way strips across a floor: [(low offset, high offset)] - ``strips`` equal strips,
    each one with a break line in it (where the bars across the span end) cut there, so a
    strip is carried or not as a whole."""
    offs = poly2 @ t2
    o0, o1 = float(offs.min()), float(offs.max())
    n = max(strips, 4)
    w = (o1 - o0) / n
    out = []
    for k in range(n):
        lo, hi = o0 + k * w, o0 + (k + 1) * w
        cuts = sorted(b for b in breaks if lo + 1e-9 * max(w, 1e-12) < b < hi - 1e-9 * max(w, 1e-12))
        for a, b in zip([lo] + cuts, cuts + [hi]):
            out.append((a, b))
    return out


def _strip_supports(A, B, carriers) -> list:
    """The crossings of the strip line A -> B with the bars across the span:
    [(t along the strip, receiver, u along the receiver)] sorted by t."""
    d = B - A
    sup = []
    for r in carriers:
        e = r.b - r.a
        den = d[0] * e[1] - d[1] * e[0]
        if abs(den) < 1e-14:
            continue
        rr = r.a - A
        t = (rr[0] * e[1] - rr[1] * e[0]) / den
        u = (rr[0] * d[1] - rr[1] * d[0]) / den
        if -1e-9 <= u <= 1 + 1e-9:
            sup.append((t, r, min(max(u, 0.0), 1.0)))
    sup.sort(key=lambda x: x[0])
    return sup


def _carrier_spans(carriers, t2) -> List[Tuple[float, float]]:
    """The offsets (across the span, along t2) reached by the bars across the span:
    merged intervals - a strip at an offset in them has a bar across it."""
    iv = sorted((min(float(r.a @ t2), float(r.b @ t2)), max(float(r.a @ t2), float(r.b @ t2))) for r in carriers)
    out: List[List[float]] = []
    for lo, hi in iv:
        if out and lo <= out[-1][1] + 1e-9:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return [(a, b) for a, b in out]


def strip_class(oc: float, spans, parallel, t2, tol: float = 1e-9):
    """What carries a one-way strip at offset ``oc`` (across the span):
    None - bars across the span (the strip spans between them);
    ("edge", bar) - none, but a bar parallel to the span lies between the strip and the
        part of the floor with bars across (its axis or its joint line): a floor edge cantilevering
        sideways from that bar (its load and root moment go to it);
    "gap" - nothing (inside the floor, no bar across and none along its outer side)."""
    for lo, hi in spans:
        if lo - tol <= oc <= hi + tol:
            return None
    if not spans:
        return "gap"
    lo_all, hi_all = spans[0][0], spans[-1][1]
    if lo_all < oc < hi_all:  # between two parts with bars across: an inner gap
        return "gap"
    low = oc <= lo_all  # outside the part with bars across, on its low / high side
    edge = lo_all if low else hi_all
    best = None
    for r in parallel:  # a bar along the span between the strip and the part with bars across
        # (its axis, or its joint line for an axis moved off it - an edge beam moved out
        # to the face of the columns still frames into the beams across at its joints)
        lines = [(r.a, r.b)] + ([r.joint_off] if r.joint_off is not None else [])
        for pa, pb in lines:
            orr = 0.5 * float(pa @ t2 + pb @ t2)
            if (oc - tol <= orr <= edge + tol) if low else (edge - tol <= orr <= oc + tol):
                if best is None or abs(orr - oc) < abs(best[0] - oc):
                    best = (orr, r)
    return ("edge", best[1]) if best is not None else "gap"


def _edge_overhang(r, pm, force: float, stations: np.ndarray, e1, e2, ov, acc, half: float) -> None:
    """A piece of a sideways-cantilever edge strip: its force to bar ``r`` at the foot of
    the normal from ``pm`` (spread over the piece's length along the bar) and, with ``ov``,
    its moment about the bar (the lever arm from that foot, as the two-way overhang rule)."""
    e = r.b - r.a
    L2 = float(e @ e)
    u = min(max(float((pm - r.a) @ e) / L2, 0.0), 1.0) if L2 > 0 else 0.0
    _add_band(acc, (0.0, r, u), force, stations, half)
    if ov is None:
        return
    ov_S, ov_o, ov_F = ov
    v = pm - (r.a + u * e)
    d = float(np.linalg.norm(v))
    if d <= 1e-9 or force == 0.0:
        return
    o3 = (v[0] * e1 + v[1] * e2) / d
    n = len(stations)
    if r.name not in ov_S:
        ov_S[r.name] = np.zeros(n)
        ov_o[r.name] = np.zeros((n, 3))
        ov_F[r.name] = np.zeros(n)
    x = u * (n - 1)
    i = min(int(math.floor(x)), n - 1)
    f = 0.0 if i >= n - 1 else x - i
    j = min(i + 1, n - 1)
    S = force * d
    ov_S[r.name][i] += S * (1 - f)
    ov_S[r.name][j] += S * f
    ov_F[r.name][i] += force * (1 - f)
    ov_F[r.name][j] += force * f
    ov_o[r.name][int(round(x))] += o3 * abs(S)


EDGE_NOTES: List[str] = []  # sideways-cantilever edge strips of the last panel_loads_to_members (info)
EDGE_RAW: List[tuple] = []  # (bar, force, with its moment) per distribute call, made into EDGE_NOTES


def _name_notes(label: str, pattern: str, n0: int) -> None:
    """The NOTES since NOTES[n0] (one floor / panel and pattern) named after it."""
    for k in range(n0, len(NOTES)):
        if not NOTES[k].startswith(f"{label}, "):
            NOTES[k] = f"{label}, {pattern}: {NOTES[k]}"


def _edge_notes(label: str, pattern: str, n0: int) -> None:
    """The edge strips of the distribute calls since EDGE_RAW[n0] (a floor / panel and its
    openings taken back) as one info note per beam."""
    tot: Dict[str, List] = {}
    for b, f, ovh in EDGE_RAW[n0:]:
        t = tot.setdefault(b, [0.0, ovh])
        t[0] += f
    del EDGE_RAW[n0:]
    for b, (f, ovh) in tot.items():
        if abs(f) <= 1e-12:
            continue
        EDGE_NOTES.append(f"{label}, {pattern}: one-way floor edge cantilevering sideways from beam {b} (no beam "
                          f"across the span under it): {abs(f):.4g} to that beam"
                          + (" with its root moment" if ovh else " (its force; the root moment is not "
                             "applied to a drawn panel - draw the floor as a membrane to have it)"))


NOTES: List[str] = []  # load notes of the last panel_loads_to_members (reported by the mesher)


def _vec_text(v) -> str:
    return ", ".join(f"{float(x):.4g}" for x in v)


def _intersect_intervals(a, b):
    """Intersection of two lists of (t0, t1) intervals."""
    out = []
    for x0, x1 in a:
        for y0, y1 in b:
            lo, hi = max(x0, y0), min(x1, y1)
            if hi > lo + 1e-15:
                out.append((lo, hi))
    return out


def _hat_shares(u0: float, u1: float, n: int) -> np.ndarray:
    """The shares of a load spread uniformly over u0..u1 (0 <= u0 < u1 <= 1) taken by the
    n equally spaced stations (hat functions: linear sharing between neighbours)."""
    h = 1.0 / (n - 1)
    x = np.linspace(0.0, 1.0, n)
    out = np.zeros(n)

    def F(t):  # integral of the rising hat (t - (x_i - h)) / h from x_i - h to t, per station
        return 0.5 * (t - (x - h)) ** 2 / h

    def G(t):  # integral of the falling hat (x_i + h - t) / h from x_i to t
        return (t - x) - 0.5 * (t - x) ** 2 / h
    a, b = np.maximum(u0, x - h), np.minimum(u1, x)
    out += np.where(b > a, F(b) - F(a), 0.0)
    a, b = np.maximum(u0, x), np.minimum(u1, x + h)
    out += np.where(b > a, G(b) - G(a), 0.0)
    tot = out.sum()
    return out / tot if tot > 0 else out


def _add_band(acc: Dict[str, np.ndarray], sup, force: float, stations: np.ndarray, half: float):
    """:func:`_add` with the force spread uniformly over u +- ``half`` (kept on the bar:
    a band past an end is cut there and the force kept whole)."""
    _, r, u = sup
    u0, u1 = max(u - half, 0.0), min(u + half, 1.0)
    if not (u1 - u0 > 1e-12) or len(stations) < 2:
        _add(acc, sup, force, stations)
        return
    acc[r.name] += force * _hat_shares(u0, u1, len(stations))


def _add(acc: Dict[str, np.ndarray], sup, force: float, stations: np.ndarray):
    """Put ``force`` on receiver ``sup[1]`` at relative position ``sup[2]`` (shared
    linearly between the two neighbouring stations)."""
    _, r, u = sup
    n = len(stations)
    x = u * (n - 1)
    i = int(math.floor(x))
    if i >= n - 1:
        acc[r.name][n - 1] += force
        return
    f = x - i
    acc[r.name][i] += force * (1 - f)
    acc[r.name][i + 1] += force * f


def simplify(values: np.ndarray, stations: np.ndarray, tol: float = 1e-9) -> List[Tuple[float, float, float, float]]:
    """Piecewise linear segments (rel_a, rel_b, value_a, value_b) covering the
    stations (one per interval; zero intervals dropped)."""
    out = []
    for k in range(len(stations) - 1):
        va, vb = float(values[k]), float(values[k + 1])
        if abs(va) < tol and abs(vb) < tol:
            continue
        out.append((float(stations[k]), float(stations[k + 1]), va, vb))
    return out


# ----------------------------------------------------------- model bridge
def panel_direction(panel_points, text: str) -> Tuple[np.ndarray, bool]:
    """Global unit vector of a panel load direction ("Gravity", "X", "Normal",
    ...) and whether it is projected (only the area normal to the load counts)."""
    t = str(text).strip().lower()
    projected = t.endswith("projected")
    if projected:
        t = t[: -len("projected")].strip(" _-")
    if t in ("normal", "local 3", "local3", "3"):
        _, _, _, n = polygon_frame(np.asarray(panel_points, float))
        return n, False
    if t.startswith("vec:"):  # a global vector ("vec:x,y,z", as the frame loads write it)
        try:
            v = np.array([float(x) for x in t[4:].split(",")], float)
        except ValueError:
            raise ValueError(f"Unknown panel load direction {text!r}")
        nv = float(np.linalg.norm(v)) if v.shape == (3,) else 0.0
        if nv <= 0:
            raise ValueError(f"Unknown panel load direction {text!r}")
        return v / nv, projected
    dirs = {"gravity": (0, 0, -1), "grav": (0, 0, -1), "-z": (0, 0, -1), "x": (1, 0, 0), "y": (0, 1, 0),
            "z": (0, 0, 1), "-x": (-1, 0, 0), "-y": (0, -1, 0)}
    if t not in dirs:
        raise ValueError(f"Unknown panel load direction {text!r}")
    return np.array(dirs[t], float), projected


def _overlap3(subject, region) -> float:
    """Area of the 3D polygon ``subject`` inside the 3D polygon ``region`` (same plane)."""
    S = np.asarray(subject, float)
    o, e1, e2, _ = polygon_frame(np.asarray(region, float))
    to = lambda Q: np.array([[(q - o) @ e1, (q - o) @ e2] for q in np.asarray(Q, float)])
    return overlap_area_2d(to(S), to(region))


def _poly3_area(P) -> float:
    P = np.asarray(P, float)
    n = np.zeros(3)
    for i in range(len(P)):
        n += cross3(P[i], P[(i + 1) % len(P)])
    return 0.5 * float(np.linalg.norm(n))


def membrane_floors(model) -> Dict[str, float]:
    """Floors / ramps whose shell section is a Membrane -> their self weight per area
    (model units).  A membrane has no bending stiffness: the loads normal to it go
    to the frames that support it (two-way, ETABS), as does its self weight; the
    membrane itself keeps its in-plane stiffness (diaphragm) and its mass."""
    out = {}
    for a in model.areas.values():
        if a.type not in ("Floor", "Ramp") or a.is_opening:
            continue
        sec = model.shell_sections.get(a.section)
        if sec is None or sec.model_type != "Membrane":
            continue
        mat = model.materials.get(sec.material)
        mods = sec.modifiers.combined(a.modifiers)
        wd = float(getattr(mat, "weight_density", 0.0) or 0.0) if mat is not None else 0.0
        out[a.name] = (wd * float(sec.thickness or 0.0) + float(sec.weight_per_area or 0.0)) * float(mods.weight)
    return out


def membrane_span(model, aname: str) -> Optional[np.ndarray]:
    """The span direction (global unit vector, the area's local 1 axis) of a membrane
    floor whose section has one-way load distribution; None for a two-way one."""
    a = model.areas.get(aname)
    sec = model.shell_sections.get(a.section) if a is not None else None
    if sec is None or sec.model_type != "Membrane" or not getattr(sec, "one_way_load", False):
        return None
    from .geometry import shell_axes
    P = np.array([model.points[q].xyz for q in a.points], float)
    try:
        return shell_axes(P, float(a.angle or 0.0))[0]
    except Exception:
        return None


class OneWayLayout:
    """How a one-way membrane floor is carried, as the loads are distributed (the same
    strips and the same rule): ``span`` (global unit vector), ``edges`` [(bar, polygon 3D,
    area, arrow (beam end 3D, free edge 3D))] - floor edges cantilevering sideways from a bar
    along the span, ``gaps`` [(polygon 3D, area)] - parts with no bar across the span (not
    carried; the whole floor with ``no_beam_across``)."""

    def __init__(self, span, edges, gaps, no_beam_across: bool = False, cantilevers=(), spanning: bool = True):
        self.span, self.edges, self.gaps = span, edges, gaps
        self.no_beam_across = no_beam_across  # no beam crosses the span anywhere: all of it is a gap
        # [(bar, [quad 3D], area, (beam point, free end))]: parts past the last beam across the
        # span (a cantilever along the span to that beam)
        self.cantilevers = list(cantilevers)
        self.spanning = spanning  # some part spans between two beams across the span


_LAYOUT_CACHE: Dict[tuple, Optional[OneWayLayout]] = {}


def one_way_layout(model, aname: str, strips: int = 60) -> Optional[OneWayLayout]:
    """The carried / edge / gap bands of one-way membrane floor ``aname`` (None: not a
    one-way membrane floor).  Uses the strips of :func:`distribute`
    (same grid, same supports, same :func:`strip_class`), so what is drawn is what the
    loads do.  Cached per model state."""
    span = membrane_span(model, aname)
    if span is None:
        return None
    a = model.areas[aname]
    P = np.array([model.points[p].xyz for p in a.points], float)
    frame_ends = load_ends_with_walls(model)
    key = (aname, strips, P.tobytes(), span.tobytes(),
           tuple(sorted((k, v[0].tobytes(), v[1].tobytes()) for k, v in frame_ends.items())))
    if key in _LAYOUT_CACHE:
        return _LAYOUT_CACHE[key]
    if len(_LAYOUT_CACHE) > 256:
        _LAYOUT_CACHE.clear()
    out = None
    try:
        out = _one_way_layout(P, span, frame_ends, model, strips)
    except ValueError:
        out = None
    _LAYOUT_CACHE[key] = out
    return out


def panel_one_way_layout(model, pname: str, strips: int = 60) -> Optional[OneWayLayout]:
    """:func:`one_way_layout` for a drawn one-way load panel (Load menu): its polygon, its
    span and the frames it may load (``receivers``), as :func:`panel_loads_to_members`
    distributes it.  None: not a drawn one-way panel."""
    pl = getattr(model, "panel_loads", {}).get(pname)
    if pl is None or pl.distribution != "one_way" or pl.span_dir is None or pl.area:
        return None  # (an area load follows its area: a membrane floor is drawn as the floor)
    P = np.asarray(pl.points, float)
    if len(P) < 3:
        return None
    span = np.asarray(pl.span_dir, float)
    if np.linalg.norm(span) <= 0:
        return None
    span = span / np.linalg.norm(span)
    frame_ends = load_ends_with_walls(model)
    if pl.receivers is not None:
        keep = set(pl.receivers)
        fe = FrameEnds({k: v for k, v in frame_ends.items() if k in keep})
        fe.joints = {k: v for k, v in frame_ends.joints.items() if k in keep}
        frame_ends = fe
    key = ("panel", pname, strips, P.tobytes(), span.tobytes(),
           tuple(sorted((k, v[0].tobytes(), v[1].tobytes()) for k, v in frame_ends.items())))
    if key in _LAYOUT_CACHE:
        return _LAYOUT_CACHE[key]
    if len(_LAYOUT_CACHE) > 256:
        _LAYOUT_CACHE.clear()
    try:
        out = _one_way_layout(P, span, frame_ends, model, strips)
    except ValueError:
        out = None
    _LAYOUT_CACHE[key] = out
    return out


def _one_way_layout(P, span, frame_ends, model, strips):
    from .polygon2d import _half_plane
    origin, e1, e2, normal = polygon_frame(P)

    def to2(p):
        d_ = np.asarray(p, float) - origin
        return np.array([d_ @ e1, d_ @ e2])

    def to3(q):
        return origin + q[0] * e1 + q[1] * e2
    tol = max(getattr(model.options, "merge_tolerance", 1e-3), 1e-6) * 2.0
    poly2 = np.array([to2(p) for p in P])
    recs = receivers_in_panel(poly2, frame_ends, to2, tol, normal, origin)
    s2 = np.array([span @ e1, span @ e2])
    if np.linalg.norm(s2) < 1e-12:
        return None
    s2 = s2 / np.linalg.norm(s2)
    t2 = np.array([-s2[1], s2[0]])
    carriers = [r for r in recs if abs(np.cross(np.append(r.b - r.a, 0), np.append(s2, 0))[2])
                > 1e-9 * np.linalg.norm(r.b - r.a)]
    if not carriers:  # no beam across the span at all: the whole floor carries nothing
        return OneWayLayout(span, [], [(P.copy(), polygon_area(poly2))], no_beam_across=True)
    parallel = [r for r in recs if r not in carriers]
    spans_ = _carrier_spans(carriers, t2)
    grid = _strip_grid(poly2, t2, strips, [x for sp in spans_ for x in sp])
    along = poly2 @ s2
    a0, a1 = float(along.min()) - 1.0, float(along.max()) + 1.0
    runs: List[list] = []  # [class key, lo, hi, bar]
    cant: Dict[tuple, dict] = {}  # (bar, side) -> quads, area, strips
    spanning = False
    for lo, hi in grid:
        oc, w = 0.5 * (lo + hi), hi - lo
        A, B = s2 * a0 + t2 * oc, s2 * a1 + t2 * oc
        inside = clip_segment_to_polygon(A, B, poly2)
        if not inside:
            continue
        sup = _strip_supports(A, B, carriers)
        if sup:
            key, bar = None, None
            ts = [x[0] for x in sup]
            d_ = B - A
            dl = float(np.linalg.norm(d_))
            for t0, t1 in inside:
                eps = 1e-9 * max(1.0, t1 - t0)
                if len([x for x in ts if t0 - eps <= x <= t1 + eps]) >= 2:  # (beams on its edges count)
                    spanning = True
                for side, (ta, tb, sp) in ((-1, (t0, min(ts[0], t1), sup[0])), (1, (max(ts[-1], t0), t1, sup[-1]))):
                    if (tb - ta) * dl <= 1e-6 * max(1.0, dl):
                        continue  # nothing past the beam on that side
                    c = cant.setdefault((sp[1].name, side), {"quads": [], "area": 0.0, "strips": []})
                    pa, pb = A + d_ * ta, A + d_ * tb
                    c["quads"].append(np.array([to3(pa - t2 * 0.5 * w), to3(pb - t2 * 0.5 * w),
                                                to3(pb + t2 * 0.5 * w), to3(pa + t2 * 0.5 * w)]))
                    c["area"] += (tb - ta) * dl * w
                    beam_t = sp[0]
                    free = pa if side < 0 else pb
                    c["strips"].append((oc, to3(A + d_ * beam_t), to3(free)))
        else:
            cls = strip_class(oc, spans_, parallel, t2)
            key, bar = (("edge", cls[1].name), cls[1]) if isinstance(cls, tuple) else ("gap", None)
        if runs and runs[-1][0] == key and abs(runs[-1][2] - lo) <= 1e-9 * max(1.0, abs(w)):
            runs[-1][2] = hi
        else:
            runs.append([key, lo, hi, bar])
    edges, gaps = [], []
    for key, lo, hi, bar in runs:
        if key is None:
            continue
        Q = _half_plane(poly2, t2 * lo, t2 * lo + s2, keep_left=True)  # offset >= lo (t2 is left of s2)
        if len(Q) >= 3:
            Q = _half_plane(Q, t2 * hi, t2 * hi + s2, keep_left=False)  # offset <= hi
        if len(Q) < 3:
            continue
        ar = polygon_area(Q)
        if ar <= 0:
            continue
        Q3 = np.array([to3(q) for q in Q])
        if key == "gap":
            gaps.append((Q3, ar))
            continue
        orr = 0.5 * float(bar.a @ t2 + bar.b @ t2)
        cm = 0.5 * (spans_[0][0] + spans_[-1][1])  # the free edge: the band end away from the carried part
        far = hi if abs(hi - cm) > abs(lo - cm) else lo
        mid = float((Q @ s2).mean())
        edges.append((bar.name, Q3, ar, (to3(s2 * mid + t2 * orr), to3(s2 * mid + t2 * far))))
    cants = []
    for (bname, _), c in cant.items():
        st = sorted(c["strips"], key=lambda x: x[0])
        _, pb, pf = st[len(st) // 2]
        cants.append((bname, c["quads"], c["area"], (pb, pf)))
    return OneWayLayout(span, edges, gaps, cantilevers=cants, spanning=spanning)


class TwoWayLayout:
    """How a two-way membrane floor is carried, from the two-way rule of the loads:
    ``spanning`` - some part goes to bars on more than one side (not only cantilevers);
    ``cantilevers`` [(bar, (beam point 3D, free end 3D), force share)] - its parts cantilevering
    past a bar (their moment goes to that bar), as an arrow from the free end to the bar."""

    def __init__(self, spanning, cantilevers, axes):
        self.spanning, self.cantilevers, self.axes = spanning, list(cantilevers), axes


_LAYOUT2_CACHE: Dict[tuple, Optional[TwoWayLayout]] = {}


def two_way_layout(model, aname: str) -> Optional[TwoWayLayout]:
    """The two-way picture of membrane floor ``aname`` (None: not a two-way membrane floor
    or no bar takes its load).  A unit load is distributed as the loads are (two-way rule,
    overhang moments where the floor may cantilever); a bar's cantilever part is shown when
    it is a large part of the floor (deeper than 10 % of the floor) or the floor only
    cantilevers.  Cached per model state."""
    a = model.areas.get(aname)
    sec = model.shell_sections.get(a.section) if a is not None else None
    if a is None or sec is None or sec.model_type != "Membrane" or a.type not in ("Floor", "Ramp") \
            or a.is_opening or getattr(sec, "one_way_load", False):
        return None
    P = np.array([model.points[q].xyz for q in a.points], float)
    frame_ends = load_ends_with_walls(model)
    walls = []
    for w in model.areas.values():
        if w.type == "Wall" and not w.is_opening and len(w.points) >= 3:
            W = [np.asarray(model.points[q].xyz, float) for q in w.points]
            walls += [(W[k], W[(k + 1) % len(W)]) for k in range(len(W))]
    key = (aname, P.tobytes(), float(a.angle or 0.0),
           tuple(sorted((k, v[0].tobytes(), v[1].tobytes()) for k, v in frame_ends.items())),
           tuple((x.tobytes(), y.tobytes()) for x, y in walls))
    if key in _LAYOUT2_CACHE:
        return _LAYOUT2_CACHE[key]
    if len(_LAYOUT2_CACHE) > 256:
        _LAYOUT2_CACHE.clear()
    out = None
    try:
        out = _two_way_layout(model, P, float(a.angle or 0.0), frame_ends, walls)
    except (ValueError, ZeroDivisionError):
        out = None
    _LAYOUT2_CACHE[key] = out
    return out


def _two_way_layout(model, P, angle, frame_ends, walls):
    from .geometry import shell_axes
    try:
        metre = 1.0 / model.units.factor("length")
    except Exception:
        metre = 1.0
    tol = max(getattr(model.options, "merge_tolerance", 1e-3), 1e-6) * 2.0
    ov = floor_may_cantilever(model, P, frame_ends, walls, 0.15 * metre, tol * 5)
    res = distribute(P, "two_way", None, {"value": 1.0}, (0.0, 0.0, -1.0), frame_ends, None, 60, tol, None,
                     overhang=ov, supports=walls)
    total = float(res.carried_total)
    if total <= 0.0:
        return None
    ax = shell_axes(P, angle)
    ext = float(max(np.ptp(P @ ax[0]), np.ptp(P @ ax[1])))
    cants, ov_f = [], 0.0
    for bo in res.overhangs:
        F = np.abs(bo.F) if bo.F is not None else None
        if F is None or F.sum() <= 0:
            continue
        ov_f += float(F.sum())
        lever = float(np.abs(bo.S).sum() / F.sum())
        o = (np.abs(bo.S)[:, None] * bo.outward).sum(axis=0)
        if np.linalg.norm(o) <= 0:
            continue
        o = o / np.linalg.norm(o)
        u = float((bo.stations * F).sum() / F.sum())
        a3, b3 = frame_ends[bo.frame]
        foot = a3 + u * (b3 - a3)
        cants.append((bo.frame, (foot, foot + o * 2.0 * lever), float(F.sum()) / total))
    spanning = ov_f < 0.98 * total
    if spanning:  # only the big cantilevers of a floor that spans
        cants = [c for c in cants if np.linalg.norm(c[1][1] - c[1][0]) >= 0.1 * ext]
    return TwoWayLayout(spanning, cants, ax)


def load_frame_ends(model) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """The frames that take panel / membrane floor loads -> their ends (model units)."""
    from .geometry import beam_axis_shift
    pts = model.points
    tol_model = max(getattr(model.options, "merge_tolerance", 1e-3), 1e-9)
    frame_ends = FrameEnds()
    frame_ends.joints = {}
    for f in model.frames.values():
        if f.type == "Rigid":
            continue  # a rigid link carries no load
        a, b = np.asarray(pts[f.point_i].xyz, float), np.asarray(pts[f.point_j].xyz, float)
        sh = beam_axis_shift(model, f, tol_model)
        # a beam meshed on its true axis takes loads where that axis is: under the panel /
        # floor or not (its axis outside the floor: not under it - the mesher warns),
        # the same as that beam moved there (Move Beams to Real Axis)
        frame_ends[f.name] = (a + sh[0], b + sh[1]) if sh is not None else (a, b)
        if sh is not None:
            frame_ends.joints[f.name] = (a, b)
    return frame_ends


WALL_PREFIX = "@wall:"
WALL_LOADS: List[tuple] = []  # (pattern, wall, a3, b3, stations, values, direction) of the last panel_loads_to_members


def wall_tops(model) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """The top edges of the walls (an edge at the wall's highest level, the wall reaching below
    it): ``"@wall:<area>:<k>" -> (end, end)`` (model units).  A floor in the plane of such an
    edge rests on the wall there; a wall standing on a floor (its bottom edge in the floor's
    plane) does not carry it."""
    out = {}
    tol = max(getattr(model.options, "merge_tolerance", 1e-3), 1e-9)
    for w in model.areas.values():
        if w.type != "Wall" or w.is_opening or len(w.points) < 3:
            continue
        W = [np.asarray(model.points[q].xyz, float) for q in w.points]
        zs = [q[2] for q in W]
        top, bot = max(zs), min(zs)
        if top - bot <= tol:
            continue
        for k in range(len(W)):
            a, b = W[k], W[(k + 1) % len(W)]
            if abs(a[2] - top) <= tol and abs(b[2] - top) <= tol and np.linalg.norm(b - a) > tol:
                out[f"{WALL_PREFIX}{w.name}:{k}"] = (a, b)
    return out


def load_ends_with_walls(model) -> "FrameEnds":
    """:func:`load_frame_ends` and the walls' top edges (:func:`wall_tops`): what a membrane
    floor or a load panel rests on (2026-12-16: the walls were left out - a floor on a wall
    gave its load to the beams only)."""
    ends = load_frame_ends(model)
    out = FrameEnds(ends)
    out.joints = getattr(ends, "joints", {})
    out.update(wall_tops(model))
    return out


def is_wall_support(name: str) -> bool:
    return str(name).startswith(WALL_PREFIX)


def wall_of_support(name: str) -> str:
    return str(name)[len(WALL_PREFIX):].rsplit(":", 1)[0]


def membrane_floors_without_beams(model) -> List[str]:
    """Membrane floors no frame lies under (in their plane, some part inside them): their
    loads and self weight have nowhere to go (a membrane carries nothing out of its
    plane - a flat slab without beams has to be a shell)."""
    floors = membrane_floors(model)
    if not floors:
        return []
    frame_ends = load_ends_with_walls(model)
    tol = max(getattr(model.options, "merge_tolerance", 1e-3), 1e-6) * 2.0
    out = []
    for name in floors:
        a = model.areas[name]
        P = np.array([model.points[p].xyz for p in a.points], float)
        try:
            o, e1, e2, n = polygon_frame(P)
        except ValueError:
            continue

        def to2(q, o=o, e1=e1, e2=e2):
            d = np.asarray(q, float) - o
            return np.array([d @ e1, d @ e2])
        P2 = np.array([to2(q) for q in P])
        recs = receivers_in_panel(P2, frame_ends, to2, tol, n, o)
        span = membrane_span(model, name)
        if span is not None:  # one way: only the bars crossing the span carry
            s2 = np.array([span @ e1, span @ e2])
            s2 = s2 / (np.linalg.norm(s2) or 1.0)
            recs = [r for r in recs if abs((r.b - r.a)[0] * s2[1] - (r.b - r.a)[1] * s2[0])
                    > 1e-9 * np.linalg.norm(r.b - r.a)]
        if not recs:
            out.append(name)
    return out


def panel_loads_to_members(model, strips: int = 60, notes: Optional[list] = None, checks=None):
    """Convert every load panel of ``model`` into frame loads (model units, object
    relative coordinates) and area loads.  Returns ({frame: [FrameLoad]},
    {area: [AreaLoad]}, report) where report[panel][pattern] = (applied, carried).

    A cantilever part of a membrane floor (load beyond the bar it goes to, nothing on
    the far side) also gives its moment about that bar: with a floor behind the bar
    it is balanced by that floor - a couple of vertical forces on the bar and the next
    support behind it (the span behind as simply supported); with no floor behind it
    the bar takes it as torsion.  ``notes`` (a list) receives one tuple per case:
    (floor, bar, "balanced" | "torsion", support behind or None, moment, pattern, force)."""
    from ..model.area_panels import area_items
    from ..model.objects import AreaLoad, FrameLoad

    frame_loads: Dict[str, List] = {}
    area_loads: Dict[str, List] = {}
    report: Dict[str, Dict[str, Tuple[float, float]]] = {}
    del NOTES[:]
    del EDGE_NOTES[:]
    del WALL_LOADS[:]
    del EDGE_RAW[:]
    membranes = membrane_floors(model)
    if not getattr(model, "panel_loads", None) and not membranes:
        return frame_loads, area_loads, report
    wall_edges = []
    for a in model.areas.values():
        if a.type == "Wall" and not a.is_opening and len(a.points) >= 3:
            W = [np.asarray(model.points[p].xyz, float) for p in a.points]
            wall_edges += [(W[k], W[(k + 1) % len(W)]) for k in range(len(W))]
    try:
        metre = 1.0 / model.units.factor("length")
    except Exception:
        metre = 1.0
    pts = model.points
    frame_ends = load_frame_ends(model)
    ends_walls = load_ends_with_walls(model)  # (what the loads go to: the frames and the walls' tops)

    def ends_for(P):
        return ends_walls
    area_polys = {a.name: np.array([pts[p].xyz for p in a.points], float) for a in model.areas.values()}
    tol = max(getattr(model.options, "merge_tolerance", 1e-3), 1e-6) * 2.0
    def to_frames(res, pattern, dvec):
        for bl in res.bar_loads:
            if is_wall_support(bl.frame):  # on a wall's top edge: nodal loads along it (the mesher)
                a3, b3 = ends_walls[bl.frame]
                WALL_LOADS.append((pattern, wall_of_support(bl.frame), a3, b3, np.asarray(bl.stations, float),
                                   np.asarray(bl.values, float), np.asarray(bl.direction, float)))
                continue
            f = model.frames[bl.frame]
            for ra, rb, va, vb in simplify(bl.values, bl.stations):
                frame_loads.setdefault(f.name, []).append(
                    FrameLoad(pattern, "distributed", _direction_text(dvec), "Force", ra, rb, False, va, vb))

    hole_cache: Dict[str, list] = {}

    def holes_of(aname):
        """The openings in the plane of area ``aname``, as the part of them over the area
        (an opening reaching past its edge counts only where it cuts the floor) and their
        union (overlapping openings count once): convex, non-overlapping 3-D pieces."""
        if aname not in hole_cache:
            from .polygon2d import disjoint_union
            A = area_polys[aname]
            out = []
            try:
                o, e1, e2, n = polygon_frame(A)
                A2 = np.array([[(q - o) @ e1, (q - o) @ e2] for q in A])
                H2s = []
                for op in model.areas.values():
                    if not op.is_opening or op.name == aname or len(op.points) < 3:
                        continue
                    H = area_polys[op.name]
                    if np.max(np.abs((H - o) @ n)) > tol:
                        continue
                    H2s.append(np.array([[(q - o) @ e1, (q - o) @ e2] for q in H]))
                for pc in disjoint_union(H2s, within=A2):
                    out.append(np.array([o + q[0] * e1 + q[1] * e2 for q in pc]))
            except ValueError:
                pass
            hole_cache[aname] = out
        return hole_cache[aname]

    floor_frames = {}
    cant_cache: Dict[str, bool] = {}

    def may_cantilever(aname) -> bool:
        """A corner of the floor away from every frame / wall in its plane (a supported
        floor has its corners on its beams): only such floors are looked at for an
        overhang (the test costs time)."""
        if aname not in cant_cache:
            cant_cache[aname] = floor_may_cantilever(model, area_polys[aname], frame_ends, wall_edges, 0.15 * metre,
                                                     tol * 5)
        return cant_cache[aname]

    def behind_floor(aname, p3, o3) -> bool:
        """A floor (not an opening) just behind the bar, on the side away from the load."""
        probe = p3 - o3 * 0.5 * metre
        for name, P in area_polys.items():
            ar = model.areas[name]
            if ar.is_opening or ar.type == "Wall" or len(P) < 3:
                continue
            if name not in floor_frames:
                try:
                    floor_frames[name] = polygon_frame(P)
                except ValueError:
                    floor_frames[name] = None
            fr = floor_frames[name]
            if fr is None:
                continue
            o, e1, e2, n = fr
            if abs(float((probe - o) @ n)) > tol * 5:
                continue
            P2 = np.array([[(q - o) @ e1, (q - o) @ e2] for q in P])
            d = probe - o
            if point_in_poly2(np.array([d @ e1, d @ e2]), P2):
                return True
        return False

    def support_behind(own, p3, o3, n):
        """The nearest bar behind ``p3`` (direction -o3, in the plane of normal n):
        (frame, u, distance) or None."""
        best = None
        v = -o3
        for name, (a3, b3) in frame_ends.items():
            if name == own or model.frames[name].type == "Rigid":
                continue
            if abs(float((a3 - p3) @ n)) > tol * 5 or abs(float((b3 - p3) @ n)) > tol * 5:
                continue
            e = b3 - a3
            w = a3 - p3
            # p3 + t v = a3 + s e  (in the plane): least squares on the 3D vectors
            M = np.column_stack([v, -e])
            sol, *_ = np.linalg.lstsq(M, w, rcond=None)
            t, sv = float(sol[0]), float(sol[1])
            if t <= 0.25 * metre or not (-1e-6 <= sv <= 1 + 1e-6):
                continue
            if np.linalg.norm(p3 + t * v - (a3 + sv * e)) > tol * 5:
                continue
            if best is None or t < best[2]:
                best = (name, min(max(sv, 0.0), 1.0), t)
        return best

    def overhang_loads(aname, ovs, pattern):
        if not ovs:
            return
        _, _, _, n = polygon_frame(area_polys[aname])
        forces: Dict[str, np.ndarray] = {}
        torques: Dict[str, np.ndarray] = {}
        dvec = None
        for ov in ovs:
            dvec = ov.direction
            if is_wall_support(ov.frame):
                continue  # (a part cantilevering past a wall: its force goes to the wall, its moment is not followed)
            a3, b3 = frame_ends[ov.frame]
            ns = len(ov.stations)
            eh = (b3 - a3) / (np.linalg.norm(b3 - a3) or 1.0)
            for k in range(ns):
                S = float(ov.S[k])
                if S == 0.0:
                    continue
                u = float(ov.stations[k])
                p3 = a3 + u * (b3 - a3)
                o3 = ov.outward[k]
                sup = support_behind(ov.frame, p3, o3, n) if behind_floor(aname, p3, o3) else None
                if sup is not None:
                    far, uf, Lb = sup
                    forces.setdefault(ov.frame, np.zeros(ns))[k] += S / Lb
                    x = uf * (ns - 1)
                    i = min(int(math.floor(x)), ns - 2)
                    f = x - i
                    arr = forces.setdefault(far, np.zeros(ns))
                    arr[i] -= S / Lb * (1 - f)
                    arr[i + 1] -= S / Lb * f
                    mode = ("balanced", far)
                else:
                    torques.setdefault(ov.frame, np.zeros(ns))[k] += S * float(np.cross(o3, ov.direction) @ eh)
                    mode = ("torsion", None)
                if notes is not None:
                    notes.append((aname, ov.frame, mode[0], mode[1], S, pattern,
                                  float(ov.F[k]) if ov.F is not None else 0.0))
        for name, arr in forces.items():
            a3, b3 = frame_ends[name]
            L = float(np.linalg.norm(b3 - a3))
            ns = len(arr)
            widths = np.full(ns, L / (ns - 1))
            widths[0] *= 0.5
            widths[-1] *= 0.5
            st = np.linspace(0.0, 1.0, ns)
            for ra, rb, va, vb in simplify(arr / widths, st):
                frame_loads.setdefault(name, []).append(
                    FrameLoad(pattern, "distributed", _direction_text(dvec), "Force", ra, rb, False, va, vb))
        for name, arr in torques.items():
            a3, b3 = frame_ends[name]
            L = float(np.linalg.norm(b3 - a3))
            ns = len(arr)
            eh = (b3 - a3) / (L or 1.0)
            widths = np.full(ns, L / (ns - 1))
            widths[0] *= 0.5
            widths[-1] *= 0.5
            st = np.linspace(0.0, 1.0, ns)
            for ra, rb, va, vb in simplify(arr / widths, st):
                frame_loads.setdefault(name, []).append(
                    FrameLoad(pattern, "distributed", _direction_text(eh), "Moment", ra, rb, False, va, vb))

    def check(panel, pattern, direction, applied, carried, P, load, uncovered=0., receivers=None,
              region=None, holes=()):
        # The legacy signed pair remains available. Keep coverage and each
        # vector independently so cancellations cannot turn a gap into OK.
        gross, lost, excess, bounds = panel_balance.coverage(
            polygon_frame(P), P, lambda x: _height_value(x, load), receivers, region, holes)
        if uncovered is None:
            lost = gross
        else:
            lost += max(0., uncovered)
        if lost and not bounds:
            xyz = np.asarray(P if region is None else region, float)
            bounds = [xyz.min(axis=0).tolist(), xyz.max(axis=0).tolist()]
        panel_balance.record(checks, panel, pattern, direction, applied, carried,
                             gross, lost, excess, bounds, model.units.factor("force"))
        return lost

    def membrane_load(aname, pattern, value, direction, rep, region=None, height=None, label=None):
        """A load on a membrane floor: its part normal to the floor goes two-way to
        the frames (the membrane cannot carry it); a load in its plane stays on it.
        ``region``: the part of the floor loaded (a panel over part of it; None: all of it);
        ``height``: (z0, z1, value at z0, value at z1) for a value varying with height - the
        load is distributed as it is, not as its mean over the whole floor (recheck CIV-01 /
        CIV-02: a 1 m2 patch on a 16 m2 membrane floor gave 16 times its load)."""
        A = area_polys[aname]
        dvec, projected = panel_direction(A, "Normal" if str(direction).strip() == "3" else direction)
        _, _, _, n = polygon_frame(A)
        if projected:  # per unit of the area seen along the load: per unit of the floor x cos
            c = abs(float(n @ dvec))
            value = value * c
            if height is not None:
                height = (height[0], height[1], height[2] * c, height[3] * c)
            direction = _direction_text(dvec)
        load = {"value": value} if height is None else \
            {"varying": True, "z0": height[0], "z1": height[1], "value_lower": height[2], "value_upper": height[3]}
        if abs(float(n @ dvec)) <= 1e-9:
            if region is None and height is None:
                area_loads.setdefault(aname, []).append(AreaLoad(pattern, value, direction))
            else:  # (in its plane: stays on the floor, where it is drawn)
                area_loads.setdefault(aname, []).append(RegionAreaLoad(
                    pattern, value, direction, None if region is None else np.asarray(region, float), 1.0, height))
            # (reported: the floor carries it in its plane, less its openings)
            fun = (lambda x: value) if height is None else (lambda x: _height_value(x, load))
            got = integral_over(A, region, fun, holes_of(aname))
            old = rep.get(pattern, (0.0, 0.0))
            rep[pattern] = (old[0] + got, old[1] + got)
            if label is not None:
                check(label, pattern, dvec, got, got, A, load, holes=holes_of(aname))
            return 0.
        ends = ends_for(A)
        n_edge, n_note = len(EDGE_RAW), len(NOTES)
        ov = may_cantilever(aname)
        span = membrane_span(model, aname)  # one-way section: spans along local 1
        dist, sdir = ("two_way", None) if span is None else ("one_way", tuple(span))
        neg = dict(load, value=-load["value"]) if height is None else \
            dict(load, value_lower=-load["value_lower"], value_upper=-load["value_upper"])
        if region is None:
            res = distribute(A, dist, sdir, load, tuple(dvec), ends, None, strips, tol, area_polys,
                             overhang=ov, supports=wall_edges)
        else:  # the loaded part only (the receivers are the floor's)
            res = distribute(region, dist, sdir, load, tuple(dvec), ends, None, strips, tol, area_polys,
                             within=A, overhang=ov, supports=wall_edges)
        to_frames(res, pattern, dvec)
        overhang_loads(aname, res.overhangs, pattern)
        # The hole may carry a nonzero force even when the intact floor's
        # resultant is exactly zero. Subtract each disjoint piece regardless
        # of sign. Applied is always the geometric integral, independently
        # of what the receivers actually take.
        holes = holes_of(aname)
        applied = integral_over(A, region, lambda x: _height_value(x, load), holes)
        carried, uncovered = res.carried_total, res.uncovered
        for H in holes:
            for Hp in ([H] if region is None else _clip3(H, region)):
                cut = distribute(Hp, dist, sdir, neg, tuple(dvec), ends, None, strips, tol,
                                 area_polys, within=A, overhang=ov, supports=wall_edges)
                to_frames(cut, pattern, dvec)
                overhang_loads(aname, cut.overhangs, pattern)
                carried += cut.carried_total
                if uncovered is not None:
                    uncovered -= cut.uncovered or 0.
        _edge_notes(aname, pattern, n_edge)
        _name_notes(aname, pattern, n_note)
        old = rep.get(pattern, (0.0, 0.0))
        rep[pattern] = (old[0] + applied, old[1] + carried)
        if label is not None or uncovered is None:
            return check(label, pattern, dvec, applied, carried, A, load, uncovered, region=region, holes=holes)
        return max(0., uncovered)

    for aname, w in membranes.items():  # self weight of the membrane floors
        rep = {}
        label = f"{aname} (membrane: self weight and area loads to the frames)"
        for pat in model.load_patterns.values():
            mult = float(getattr(pat, "self_weight_multiplier", 0.0) or 0.0)
            if mult and w:
                membrane_load(aname, pat.name, w * mult, "Gravity", rep, label=label)
        for ld in getattr(model.areas[aname], "loads", []) or []:  # loads kept on the area object
            membrane_load(aname, ld.pattern, ld.value, ld.direction, rep, label=label)
        if rep:
            report[label] = rep

    for panel in model.panel_loads.values():
        rep: Dict[str, Tuple[float, float]] = {}
        bound = model.areas.get(panel.area) if getattr(panel, "area", None) else None
        if bound is not None and panel.distribution == "shells" and bound.name in membranes:
            zs_b = [p[2] for p in panel.points] or [0.0]
            for case, ld in zip(panel.loads, area_items(panel)):
                h = (min(zs_b), max(zs_b), case.value_lower, case.value_upper) if case.varying else None
                membrane_load(bound.name, ld.pattern, ld.value, ld.direction, rep, height=h, label=panel.name)
            report[panel.name] = rep
            continue
        if bound is not None and panel.distribution == "shells":
            # an area load on its own area (exactly the ETABS / SAP area load, local axes kept)
            from ..model.area_panels import area_items
            A = np.array([pts[p].xyz for p in bound.points], float)
            try:
                o, e1, e2, _ = polygon_frame(A)
                ar = polygon_area(np.array([[(q - o) @ e1, (q - o) @ e2] for q in A]))
            except ValueError:
                ar = 0.0
            zs = [p[2] for p in panel.points] or [0.0]
            hs = holes_of(bound.name) if not bound.is_opening else []
            for case, ld in zip(panel.loads, area_items(panel)):
                try:  # a projected load: per unit of the area seen along it
                    dv_, proj_ = panel_direction(A, ld.direction)
                    cproj = abs(float(polygon_frame(A)[3] @ dv_)) if proj_ else 1.0
                except ValueError:
                    cproj = 1.0
                    dv_ = e1 if str(ld.direction) == "1" else e2
                total = ld.value * cproj * integral_over(A, None, lambda x: 1.0, hs) if ar > 0 else 0.0
                if case.varying:  # (varying with height: integrated over each element - the
                    # value at the centroid put the resultant at mid-height: 784.8 for 523.2 kN m)
                    ld = RegionAreaLoad(ld.pattern, ld.value, ld.direction, None, 1.0,
                                        (min(zs), max(zs), case.value_lower, case.value_upper))
                    full = integral_over(A, None, lambda x, ld=ld: ld.at(x[2])) if ar > 0 else 0.0
                    total = cproj * integral_over(A, None, lambda x, ld=ld: ld.at(x[2]), hs) if ar > 0 else 0.0
                    ld.value = full / ar if ar > 0 else ld.value  # (the mean, for reports)
                area_loads.setdefault(bound.name, []).append(ld)
                old = rep.get(ld.pattern, (0.0, 0.0))
                carried = total if not bound.is_opening else 0.0
                rep[ld.pattern] = (old[0] + total, old[1] + carried)
                if ar > 0:
                    load = (dict(varying=True, z0=min(zs), z1=max(zs), value_lower=case.value_lower * cproj,
                                 value_upper=case.value_upper * cproj) if case.varying else
                            {"value": ld.value * cproj})
                    check(panel.name, ld.pattern, dv_, total, carried, A, load,
                          uncovered=None if bound.is_opening else 0., holes=hs)
            report[panel.name] = rep
            continue
        # a panel made from an area follows the area's current polygon
        P = np.asarray([pts[p].xyz for p in bound.points] if bound is not None else panel.points, float)
        if len(P) < 3:
            continue
        zs = P[:, 2]
        allowed = set(panel.receivers) if panel.receivers is not None else None
        panel_ends = ends_for(P)
        for case in panel.loads:
            dvec, projected = panel_direction(P, case.direction)
            load = {"value": case.value}
            if case.varying:
                load = {"varying": True, "value_lower": case.value_lower, "value_upper": case.value_upper,
                        "z0": float(zs.min()), "z1": float(zs.max())}
            if projected:
                _, _, _, n = polygon_frame(P)
                cosang = abs(float(n @ dvec))
                if case.varying:
                    load = dict(load, value_lower=load["value_lower"] * cosang, value_upper=load["value_upper"] * cosang)
                else:
                    load = {"value": case.value * cosang}
            n_edge, n_note = len(EDGE_RAW), len(NOTES)
            res = distribute(P, panel.distribution, panel.span_dir, load, tuple(dvec), panel_ends, allowed, strips,
                             tol, area_polys)
            _edge_notes(panel.name, case.pattern, n_edge)
            _name_notes(panel.name, case.pattern, n_note)
            to_frames(res, case.pattern, dvec)
            carried = res.carried_total
            uncovered, receivers = res.uncovered, None
            if panel.distribution == "shells":
                # what really lands: the floors / walls under the panel less their openings
                # (an opening is no receiver; a membrane floor passes its share to its frames)
                carried, receivers = 0.0, []
                for aname, pressure in res.shell_pressures.items():
                    if model.areas[aname].is_opening:
                        continue
                    receivers.append((area_polys[aname], holes_of(aname)))
                    if aname in membranes:  # (the part under the panel, its value as it varies)
                        sub: Dict[str, Tuple[float, float]] = {}
                        h = (load["z0"], load["z1"], load["value_lower"], load["value_upper"]) if case.varying else None
                        uncovered += membrane_load(aname, case.pattern, pressure, _direction_text(dvec), sub,
                                                    region=res.shell_regions.get(aname), height=h)
                        carried += sum(c_ for _, c_ in sub.values())
                        continue
                    region = res.shell_regions.get(aname)
                    if case.varying:  # (the value varies with height: integrated, not taken at a point)
                        h = (load["z0"], load["z1"], load["value_lower"], load["value_upper"])
                        full = _poly3_area(area_polys[aname])
                        part = full if region is None else res.shell_loaded_area.get(aname, 0.0)
                        part -= sum(_poly3_area(H) if region is None else _overlap3(H, region) for H in holes_of(aname))
                        rl = RegionAreaLoad(case.pattern, pressure, _direction_text(dvec),
                                            None if region is None else np.asarray(region, float),
                                            part / full if full > 0 else 0.0, h)
                        area_loads.setdefault(aname, []).append(rl)
                        carried += integral_over(area_polys[aname], region, lambda x, rl=rl: rl.at(x[2]),
                                                 holes_of(aname))
                    elif region is None:
                        area_loads.setdefault(aname, []).append(AreaLoad(case.pattern, pressure, _direction_text(dvec)))
                        carried += pressure * (_poly3_area(area_polys[aname]) - sum(_poly3_area(H) for H in holes_of(aname)))
                    else:  # the part of the area under the panel only
                        full = _poly3_area(area_polys[aname])
                        part = res.shell_loaded_area.get(aname, 0.0) - sum(_overlap3(H, region) for H in holes_of(aname))
                        area_loads.setdefault(aname, []).append(RegionAreaLoad(
                            case.pattern, pressure, _direction_text(dvec), np.asarray(region, float),
                            part / full if full > 0 else 0.0))
                        carried += pressure * part
            check(panel.name, case.pattern, dvec, res.applied_total, carried, P, load, uncovered, receivers)
            old = rep.get(case.pattern, (0.0, 0.0))
            rep[case.pattern] = (old[0] + res.applied_total, old[1] + carried)
        report[panel.name] = rep
    return frame_loads, area_loads, report


def floor_may_cantilever(model, P, frame_ends, wall_edges, reach: float, plane_tol: float) -> bool:
    """True when a corner of the floor polygon ``P`` is farther than ``reach`` from every
    frame (and wall edge) in the floor's plane."""
    P = np.asarray(P, float)
    try:
        o, _, _, n = polygon_frame(P)
    except ValueError:
        return False
    segs = []
    for name, (a3, b3) in frame_ends.items():
        if not is_wall_support(name) and model.frames[name].type == "Rigid":
            continue
        if abs(float((a3 - o) @ n)) <= plane_tol and abs(float((b3 - o) @ n)) <= plane_tol:
            segs.append((a3, b3))
    for a3, b3 in wall_edges:
        if abs(float((a3 - o) @ n)) <= plane_tol and abs(float((b3 - o) @ n)) <= plane_tol:
            segs.append((a3, b3))
    for c in P:
        best = float("inf")
        for a3, b3 in segs:
            e = b3 - a3
            L2 = float(e @ e)
            t = 0.0 if L2 <= 0 else min(max(float((c - a3) @ e) / L2, 0.0), 1.0)
            best = min(best, float(np.linalg.norm(a3 + t * e - c)))
            if best <= reach:
                break
        if best > reach:
            return True
    return False


def membrane_cantilever_notes(model) -> list:
    """Where the root moment of each cantilevered membrane floor goes (Check Model):
    the notes of :func:`panel_loads_to_members` for a unit gravity load on just the
    membrane floors that may cantilever (fast: the others are not distributed)."""
    import copy
    from ..model.objects import AreaLoad
    floors = membrane_floors(model)
    if not floors:
        return []
    m = copy.deepcopy(model)
    m.panel_loads = {}
    keep = None
    for p in list(m.load_patterns.values()):
        p.self_weight_multiplier = 0.0
        keep = keep or p.name
    if keep is None:
        return []
    pts = m.points
    wall_edges = []
    for a in m.areas.values():
        if a.type == "Wall" and not a.is_opening and len(a.points) >= 3:
            W = [np.asarray(pts[q].xyz, float) for q in a.points]
            wall_edges += [(W[k], W[(k + 1) % len(W)]) for k in range(len(W))]
    ends = {f.name: (np.asarray(pts[f.point_i].xyz, float), np.asarray(pts[f.point_j].xyz, float))
            for f in m.frames.values()}
    try:
        metre = 1.0 / m.units.factor("length")
    except Exception:
        metre = 1.0
    tol = max(getattr(m.options, "merge_tolerance", 1e-3), 1e-6) * 2.0
    for a in m.areas.values():
        a.loads = []
        if a.name in floors and floor_may_cantilever(m, [pts[q].xyz for q in a.points], ends, wall_edges,
                                                     0.15 * metre, tol * 5):
            a.loads = [AreaLoad(keep, 1.0, "Gravity")]
    if not any(a.loads for a in m.areas.values()):
        return []
    notes: list = []
    panel_loads_to_members(m, notes=notes)
    return notes


def _direction_text(d: np.ndarray) -> str:
    """A FrameLoad direction string for a global unit vector: the axis name when
    it is one, else the vector itself ("vec:x,y,z")."""
    for name, v in (("Gravity", (0, 0, -1)), ("X", (1, 0, 0)), ("Y", (0, 1, 0)), ("Z", (0, 0, 1)),
                    ("-X", (-1, 0, 0)), ("-Y", (0, -1, 0))):
        if np.allclose(d, v, atol=1e-9):
            return name
    return "vec:" + ",".join(f"{float(x):.9g}" for x in d)
