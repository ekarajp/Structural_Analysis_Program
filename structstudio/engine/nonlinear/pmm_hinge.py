"""Interacting P-M hinges (CSI Analysis Reference Manual, Chapter "Frame Hinge Properties", Isotropic
P-M2-M3 Hinge; read 23 Dec 2026): a rigid-plastic hinge whose axial force P and moments M2, M3 yield together
on an interaction (yield) surface, with plastic flow normal to the surface; the surface grows or shrinks by the
moment / plastic-rotation curve interpolated at the first yield (axial force and moment angle), held
energy-equivalent ("the area under the moment-rotation curve is held fixed"); isotropic hysteresis.

Signs: CSI's - P tension positive; the moment angle measured in the M2-M3 plane from +M2 (0 deg) toward +M3
(90 deg).  Subsets P-M2, P-M3 and M2-M3 use the surface's section by the missing components = 0.

The surface is kept as a convex polytope in normalised coordinates (P / Pref, M2 / M2ref, M3 / M3ref): the
convex hull of its points - CSI: "if you define a surface that is not convex, the program will automatically
increase the radius of any points which are pushed in" - the hull does that, and ``pushed_in`` lists them."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import brentq

from .materials import ElementNonConvergence

COMP = ("P", "M2", "M3")


class Surface:
    """Convex polytope {z : A z <= b} (b > 0) in normalised (P, M2, M3)."""

    def __init__(self, points_si: Sequence[Tuple[float, float, float]], ref: Tuple[float, float, float],
                 dims: Sequence[str] = COMP, name: str = ""):
        from scipy.spatial import ConvexHull
        self.ref = np.array([float(r) if r else 1.0 for r in ref])
        self.dims = tuple(dims)
        self.name = name
        idx = [COMP.index(c) for c in self.dims]
        pts = np.asarray(points_si, float).reshape(-1, 3) / self.ref
        sub = pts[:, idx]
        sub = np.unique(np.round(sub, 12), axis=0)
        if len(idx) == 1:
            lo, hi = float(sub.min()), float(sub.max())
            if not (lo < 0 < hi):
                raise ValueError(f"{name}: the surface does not enclose the origin")
            self.A, self.b = np.array([[1.0], [-1.0]]), np.array([hi, -lo])
            self.pushed_in = []
            return
        hull = ConvexHull(sub)
        eq = hull.equations  # n x (d + 1): a . z + c <= 0 inside
        A, b = eq[:, :-1], -eq[:, -1]
        if np.any(b <= 1e-12 * np.abs(A).max()):
            raise ValueError(f"{name}: the surface does not enclose the origin (P, M = 0 must be inside)")
        # merge facets of one plane (a triangulated face)
        key = np.round(np.hstack([A / b[:, None]]), 10)
        _u, keep = np.unique(key, axis=0, return_index=True)
        self.A, self.b = A[np.sort(keep)], b[np.sort(keep)]
        self._corners = sub[hull.vertices]
        raw = np.asarray(points_si, float).reshape(-1, 3)
        self.pushed_in = [tuple(float(v) for v in raw[i]) for i in range(len(raw))
                          if float(np.max(self.A @ pts[i, idx] / self.b)) < 1.0 - 1e-9]

    def polygons(self) -> List[np.ndarray]:
        """(23 Dec 2026, to draw it) The faces, each its corners in order round it: (P, M2, M3) in SI.  A curve in one plane:
        one polygon."""
        V, idx = getattr(self, "_corners", np.zeros((0, 1))), [COMP.index(c) for c in self.dims]
        out = []
        for a, b in (zip(self.A, self.b) if len(idx) == 3 else ((None, None),) if len(idx) == 2 else ()):
            on = V if a is None else V[np.abs(V @ a / b - 1.0) < 1e-7]
            if len(on) < 3:
                continue
            c = on - on.mean(axis=0)
            if a is None:
                x, y = c[:, 0], c[:, 1]
            else:
                e1 = c[int(np.argmax((c * c).sum(axis=1)))]
                e2 = np.cross(a, e1)
                x, y = c @ e1 / np.linalg.norm(e1), c @ e2 / np.linalg.norm(e2)
            full = np.zeros((len(on), 3))
            full[:, idx] = on[np.argsort(np.arctan2(y, x))]
            out.append(full * self.ref)
        return out

    def gauge(self, z: np.ndarray) -> float:
        return float(np.max(self.A @ z / self.b))

    def radius(self, direction: np.ndarray) -> float:
        """Distance (normalised) from the origin to the surface along ``direction``."""
        g = self.gauge(direction)
        return 1.0 / g if g > 0 else math.inf


CIRCLE = 36  # (the corners a circular surface is made of: 0.4 % inside the circle halfway between two)


def user_points(curves, symmetry: str = "", scale: Sequence[float] = (1.0, 1.0, 1.0)) -> List[Tuple[float, float, float]]:
    """The points (P, M2, M3) of a typed surface: times the scale factors of P, M2, M3; ``symmetry`` "double" - the curves
    of the quadrant +M2, +M3 stand for all four; "circular" - each curve turned about the P axis (M = |M2, M3|) as typed,
    then scaled: with other factors of M2 and M3 an ellipse (23 Dec 2026: scaled first, one of the two was lost)."""
    sf = [float(v) for v in scale]
    pts = [(float(a), float(b), float(c)) for cv in curves for a, b, c in cv]
    if symmetry == "double":
        pts = [(a, s2 * abs(b), s3 * abs(c)) for a, b, c in pts for s2 in (1.0, -1.0) for s3 in (1.0, -1.0)]
    elif symmetry == "circular":
        pts = [(a, math.hypot(b, c) * math.cos(t), math.hypot(b, c) * math.sin(t)) for a, b, c in pts
               for t in (2.0 * math.pi * k / CIRCLE for k in range(CIRCLE))]
    return sorted({(a * sf[0], b * sf[1], c * sf[2]) for a, b, c in pts})


# ------------------------------------------------------------------ surfaces by formula
def aisc_h1(Pyc: float, Pyt: float, M2p: float, M3p: float) -> List[Tuple[float, float, float]]:
    """AISC (LRFD) H1-1a / H1-1b with phi = 1 (CSI's "Steel, AISC-LRFD Equations H1-1a and H1-1b"): P/Py + 8/9
    (M2/M2p + M3/M3p) <= 1 for P/Py >= 0.2, P/(2 Py) + (M2/M2p + M3/M3p) <= 1 below; its vertices (the
    surface is the polytope through them).  Py: Pyc in compression, Pyt in tension (N, positive)."""
    out = [(-Pyc, 0.0, 0.0), (Pyt, 0.0, 0.0)]
    for P, m in ((-0.2 * Pyc, 0.9), (0.0, 1.0), (0.2 * Pyt, 0.9)):
        for s2, s3 in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            out.append((P, s2 * m * M2p, s3 * m * M3p))
    return out


def asce41_eq94(Pye: float, Mp: float, axis: str) -> List[Tuple[float, float, float]]:
    """ASCE 41-13 Eq. 9-4 (= FEMA 356 Eq. 5-4): M = 1.18 Mp (1 - |P| / Pye) <= Mp, in one P-M plane (axis "M2"
    or "M3"); the same in tension.  Its vertices: (+-Pye, 0), (+-(1 - 1/1.18) Pye, +-Mp)."""
    p = (1.0 - 1.0 / 1.18) * Pye
    pts = [(-Pye, 0.0, 0.0), (Pye, 0.0, 0.0)]
    for P in (-p, p):
        for s in (1, -1):
            pts.append((P, s * Mp, 0.0) if axis == "M2" else (P, 0.0, s * Mp))
    return pts


def aisc342_c34(Pye: float, M2p: float, M3p: float, wide_flange: bool) -> List[Tuple[float, float, float]]:
    """ANSI/AISC 342-22 C3.4a.2.a.1 with m = 1, kappa = 1: M3 / Mpce3(P) + M2 / Mpce2(P) <= 1 (Eq. C3-4, the yield
    surface of the section: Commentary C3.4a.2.a.1), about the major axis Mpce = Mpe (1 - P / 2 Pye) under 0.2 Pye and
    9/8 Mpe (1 - P / Pye) from there on (C3-5, C3-6); about the minor axis the same, or for wide-flange sections
    Mpe (1 - P / 4 Pye) under 0.4 Pye and 3/2 Mpe (1 - P / Pye) (C3-7, C3-8); tension as compression.  Its vertices.

    The surface is the convex polytope through them - Commentary Fig. C-C3.4.  For a wide flange C3-4 itself (straight
    lines between the axes at each P) is up to 6 % inside it between 0.2 and 0.4 Pye with both moments; plastic flow
    needs the convex one, and it stays inside the section's fully plastic surface (tests).  With the major axis's
    curve for both (not wide-flange) it is AISC 360 H1-1."""
    out = [(-Pye, 0.0, 0.0), (Pye, 0.0, 0.0)]
    for s in (-1.0, 1.0):
        for p, m3 in ((0.0, 1.0), (0.2, 0.9)):
            out += [(s * p * Pye, 0.0, k * m3 * M3p) for k in (-1.0, 1.0)]
        for p, m2 in ((0.0, 1.0), (0.4, 0.9)) if wide_flange else ((0.0, 1.0), (0.2, 0.9)):
            out += [(s * p * Pye, k * m2 * M2p, 0.0) for k in (-1.0, 1.0)]
    return out


_ACI_CACHE: Dict[tuple, tuple] = {}


def _thinned(q: np.ndarray, tol: float) -> np.ndarray:
    """The points (rows) of a polyline to keep so that it stays within ``tol`` of the others (Douglas and Peucker)."""
    keep = np.zeros(len(q), bool)
    keep[[0, -1]] = True
    todo = [(0, len(q) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        d = q[b] - q[a]
        w = q[a + 1:b] - q[a]
        n2 = float(d @ d)
        off = w - np.outer(np.clip(w @ d / n2, 0.0, 1.0), d) if n2 > 0 else w
        e = np.sqrt((off * off).sum(axis=1))
        k = int(np.argmax(e))
        if e[k] > tol:
            keep[a + 1 + k] = True
            todo += [(a, a + 1 + k), (a + 1 + k, b)]
    return np.nonzero(keep)[0]


def _aci_surface(cs, n_theta: int = 32, n_c: int = 160, tol: float = 0.0015):
    """(points (P tension +, M2, M3), reference) of a section's nominal surface: ``n_theta`` directions of the neutral
    axis (even in the section's own proportions), each with the depths its curve needs - so that the surface through them
    is about 1 % at most under the section's strength (22 Dec 2026, Codex P1-02: 30 depths the same for all directions were
    up to 3.5 % under it, 9 % near pure compression about both axes)."""
    from ...design.interaction import section_point
    o = np.array(cs.outline, float)
    h, b = (float(np.ptp(o[:, k])) for k in (0, 1))
    Po = 0.85 * cs.fc * (cs.Ag - cs.Ast) + cs.fy * cs.Ast
    Pt = -cs.fy * cs.Ast
    curves = []
    for k in range(n_theta):
        f = 2.0 * math.pi * k / n_theta
        th = math.atan2(math.sin(f) / b, math.cos(f) / h)
        d = float(np.ptp(o @ np.array([math.cos(th), math.sin(th)])))
        depths = np.concatenate([np.geomspace(0.005 * d, 0.05 * d, n_c // 16, endpoint=False),
                                 np.linspace(0.05 * d, 1.4 * d, n_c * 13 // 16, endpoint=False),
                                 np.geomspace(1.4 * d, 60.0 * d, n_c // 8)])
        curves.append(np.array([section_point(cs, th, float(c))[:3] for c in depths]))
    m2, m3 = (max(float(max(np.abs(c[:, j]).max() for c in curves)), 1.0) for j in (1, 2))
    scale = np.array([max(Po, 1.0), m2, m3])
    # pure compression and tension, every bar at fy: with bars not alike on the two sides they have a moment
    bars = np.asarray(cs.bars, float).reshape(-1, 3)
    St = bars[:, 2] @ bars[:, :2]  # (of the bars about axes 3, 2: y2, y3)
    Sc = section_point(cs, 0.0, 1e6 * max(h, b))
    ends = (np.array([Pt, -cs.fy * St[1], -cs.fy * St[0]]), np.array([Po, Sc[1], Sc[2]]))
    ends = [np.where(np.abs(e) < 1e-9 * np.array([Po, m2, m3]), 0.0, e) for e in ends]
    pts = [(-float(e[0]), float(e[1]), float(e[2])) for e in ends[::-1]]
    for c in curves:
        q = np.vstack([ends[0], c, ends[1]])
        pts += [(-float(p), float(a), float(e)) for p, a, e in q[_thinned(q / scale, tol)[1:-1]]]
    return pts, (float(Po), m2, m3)


def aci_points(model, frame: str, factors=(1.0, 1.0)):
    """(points (P tension +, M2, M3) in N, N m; reference) of the nominal interaction surface (phi 1) of a
    concrete member's section and bars (design.interaction: ACI 318's rectangular block, eps_cu 0.003),
    f'c and fy times ``factors``, pure compression Po and tension (bars yielding) included.
    ValueError when the member has no section with bars."""
    import copy
    from ...design.interaction import NotSupported, column_section
    try:
        cs = copy.deepcopy(column_section(model, frame))
    except NotSupported as exc:
        raise ValueError(str(exc)) from None
    cs.fc *= float(factors[0])
    cs.fy *= float(factors[1])
    key = (tuple(map(tuple, np.round(np.asarray(cs.outline, float), 9))),
           tuple(map(tuple, np.round(np.asarray(cs.bars, float).reshape(-1, 3), 12))), float(cs.fc), float(cs.fy), float(cs.Es))
    if key not in _ACI_CACHE:  # (columns of one section and bars: worked out once)
        if len(_ACI_CACHE) > 400:
            _ACI_CACHE.clear()
        _ACI_CACHE[key] = _aci_surface(cs)
    pts, ref = _ACI_CACHE[key]
    return list(pts), ref


# ------------------------------------------------------------------ curves
def table_share(x: float, lo: float, hi: float, tol: float = 1e-6, tiny: float = 0.0):
    """The share (0 to 1) of the ``hi`` column of a two-column table at x and the zone ("below", "between",
    "above"): linear between lo and hi, held outside (ASCE 41: linear interpolation between the values listed).

    Two columns at the same force (hi - lo within the accuracy of x): a step - the hi column from hi on.  There x
    is compared with hi within the accuracy it is known to, ``tol`` x the table's force (the relative tolerance of
    the equilibrium iterations: 300 kN held by the load comes back as 299.999999999 kN) + ``tiny`` (for a table at
    0); a force off hi by more than that keeps its side.  Between two different forces nothing is moved: the
    share is continuous there.  (22 Dec 2026, Codex P0-1: x >= hi alone took the lo column at x = hi.)"""
    acc = tol * max(abs(lo), abs(hi)) + tiny
    if hi - lo <= acc:
        return (1.0, "above") if x >= hi - acc else (0.0, "below")
    t = (x - lo) / (hi - lo)
    return min(max(t, 0.0), 1.0), ("below" if t < 0.0 else "above" if t > 1.0 else "between")


def interp_curve(curves: Sequence[dict], P: float, theta: float):
    """The moment / plastic-rotation curve at axial force P (N, tension +) and moment angle theta (deg),
    linearly interpolated between the given curves' P values and angles (clamped at the ends).  Each curve:
    {"P", "angle", "points": [(plastic rotation, M / My) B first], "acceptance": (IO, LS, CP) or None}; all
    with the same number of points.  Returns (points array, acceptance or None)."""
    if not curves:
        raise ValueError("no moment-rotation curve")
    n = len(curves[0]["points"])
    if any(len(c["points"]) != n for c in curves):
        raise ValueError("all moment-rotation curves must have the same number of points")
    Ps = sorted({float(c["P"]) for c in curves})
    angs = sorted({float(c["angle"]) % 360.0 for c in curves})

    def at(Pv, a):
        for c in curves:
            if abs(float(c["P"]) - Pv) < 1e-9 * max(1.0, abs(Pv)) and abs(float(c["angle"]) % 360.0 - a) < 1e-9:
                acc = c.get("acceptance")
                return np.asarray(c["points"], float), (np.asarray(acc, float) if acc is not None else None)
        raise ValueError(f"no curve at P = {Pv:g}, angle {a:g} (give every P at every angle)")

    def lerp(a, b, t):
        pa, aa = a
        pb, ab = b
        p = pa + t * (pb - pa)
        acc = None if aa is None or ab is None else aa + t * (ab - aa)
        return p, acc

    def by_angle(Pv):
        if len(angs) == 1:
            return at(Pv, angs[0])
        th = theta % 360.0
        ext = angs + [angs[0] + 360.0]
        for k in range(len(angs)):
            a0, a1 = ext[k], ext[k + 1]
            if a0 <= th <= a1 or (k == len(angs) - 1 and (th >= a0 or th <= angs[0])):
                t = ((th - a0) % 360.0) / (a1 - a0)
                return lerp(at(Pv, a0 % 360.0), at(Pv, a1 % 360.0), min(max(t, 0.0), 1.0))
        return at(Pv, angs[0])

    if len(Ps) == 1 or P <= Ps[0]:
        return by_angle(Ps[0])
    if P >= Ps[-1]:
        return by_angle(Ps[-1])
    k = int(np.searchsorted(Ps, P)) - 1
    t = (P - Ps[k]) / (Ps[k + 1] - Ps[k])
    return lerp(by_angle(Ps[k]), by_angle(Ps[k + 1]), t)


def closest_point(N, d, x, planes=()):
    """(x', active planes, their multipliers): the point of {N x <= d} (unit rows) closest to ``x``, by Goldfarb and
    Idnani's dual method; ``planes``: those of the last answer, tried first.  None when there is none or it did not
    settle."""
    tol = 1e-13 * max(float(np.abs(x).max()), float(np.abs(d).max()))
    act: List[int] = []
    u = np.zeros(0)
    if planes and float(np.max(N @ x - d)) > tol:
        # (the planes of the last answer, tried first: accepted only when they are this one's too)
        B = N[planes].T
        lam = np.linalg.solve(B.T @ B, B.T @ x - d[planes])
        if lam.min() >= 0.0:
            y = x - B @ lam
            v = N @ y - d
            v[planes] = -math.inf
            if float(v.max()) <= tol:
                x, act, u = y, list(planes), lam
    done = bool(act)
    for _ in range(0 if done else 1000):
        v = N @ x - d
        v[act] = -math.inf
        j = int(np.argmax(v))
        if v[j] <= tol:
            done = True
            break
        n, up = N[j], 0.0
        while True:
            if act:
                B = N[act].T  # (3 x planes, independent)
                r = np.linalg.solve(B.T @ B, B.T @ n)
                z = n - B @ r
            else:
                r, z = np.zeros(0), n
            zz = float(z @ n)
            t2 = float(n @ x - d[j]) / zz if zz > 1e-12 else math.inf
            pos = np.nonzero(r > 1e-14)[0]
            t1, k = math.inf, -1
            if len(pos):
                q_ = u[pos] / r[pos]
                k = int(pos[int(np.argmin(q_))])
                t1 = max(float(q_.min()), 0.0)
            t = min(t1, t2)
            if not math.isfinite(t):  # (no such surface: it is closed about the origin)
                return None
            if math.isfinite(t2):
                x = x - t * z
            u = u - t * r
            up += t
            if t2 <= t1:
                act.append(j)
                u = np.append(u, up)
                break
            act.pop(k)
            u = np.delete(u, k)
    return (x, act, u) if done else None


STATES = ("", "A to B", "B to C", "C to D", "D to E", ">E")  # (from the least to the worst)
LEVELS = ("", "<IO", "IO to LS", "LS to CP", ">CP")


def takeda_energy(mu: float, alpha: float = 0.5) -> float:
    """(24 Dec 2026) The energy of a loop of Takeda's hysteresis for concrete columns ("thin": unloading at K0 mu^-alpha,
    alpha 0.5; reloading straight to the largest deformation reached the other way) over that of the elastic - perfectly
    plastic one, at the displacement ductility ``mu``: Takeda's loop between +-(mu dy, My) crosses zero force at
    +-dy (mu - mu^alpha) and holds 2 My dy (mu - mu^alpha); the e-p-p one 4 My dy (mu - 1).  (Takeda, Sozen and Nielsen
    1970; alpha 0.5 and beta 0 for columns and walls: Priestley, Calvi and Kowalsky 2007.)"""
    if mu <= 1.0 + 1e-9:
        return 0.5 * (1.0 - alpha)
    return 0.5 * (mu - mu ** alpha) / (mu - 1.0)


class CoupledHinge:
    """An interacting hinge in an ElasticHingeFrame: components ``dims`` (subset of P, M2, M3) at ``end``.

    Rigid-plastic in series with the member (elastic stiffness ``kh`` per component - a large multiple of the
    member's own); yield on ``surface`` scaled by s (P too when ``axial_hardening``, else only M2, M3: the axial
    behaviour elastic-perfectly plastic); flow normal to the surface (closest point in the metric of kh).
    s from the curve interpolated at first yield (``curves``): plastic work = My1 x (area under the curve up
    to r) -> r (the state's "W": the curve's plastic rotation) -> s = F(r); past the last point the residual ``residual`` x the last value (``drop_after_e``)
    or the last value.  ``by_rotation`` (22 Dec 2026, a standard's rotations): s = F(r) at the largest plastic rotation
    reached itself - with the work, the axial force's share of it brought C and E forward (4 % and 14 % at 0.09 Pye)."""

    # basic DOF (index, sign) of each component at each end (as FrameHinge._INDEX)
    _ROWS = {("P", "I"): (0, 1.0), ("P", "J"): (0, 1.0), ("M3", "I"): (1, -1.0), ("M3", "J"): (2, 1.0),
             ("M2", "I"): (3, 1.0), ("M2", "J"): (4, -1.0)}
    FLOOR = 0.02
    _planes: List[int] = []  # (_project: the planes of the last closest point)
    drop_mode, level = "regularise", 0.0  # (force controlled, static cases: the share of its strength released)
    max_share = 0.0  # (force controlled: the largest share of the strength reached)
    worst = ("A to B", "")  # (the worst state and performance reached: what a time history reports)
    brittle: Optional[dict] = None  # force controlled: {"lose": bool, "acceptance": (IO, LS, CP) as shares of the strength}
    eq_tol = 1e-6  # (the relative accuracy the hinge's forces are known to: the case's equilibrium tolerance)
    # (24 Dec 2026) the yield rotations of the member about axes 2, 3: its loops take the energy of Takeda's (takeda_energy);
    # None: full loops
    takeda: Optional[Tuple[float, float]] = None

    def __init__(self, dims: Sequence[str], end: str, surface: Surface, curves: Sequence[dict], kh: Sequence[float],
                 name: str = "", axial_hardening: bool = True, residual: float = 0.0, fixed_angle: Optional[float] = None,
                 label: str = "", drop_after_e: bool = True, by_rotation: bool = False, symmetric=False,
                 names: Sequence[str] = ("B", "C", "D", "E"), P: float = 0.0):
        """``symmetric``: True - the curves given from 0 to 90 degrees stand for all four quadrants, "circular" - those of the
        first angle for every angle; ``names`` of the curves'
        points; ``P``: the axial force (tension +) an M2-M3 hinge's surface is cut at."""
        self.dims = tuple(dims)
        self.dof = label or "-".join(self.dims)
        self.end = end.upper()
        self.name = name
        self.surface = surface
        self.curves = list(curves)
        # (22 Dec 2026, Codex P0-03) Use Yield Rotation: the curves as typed (rotation / yield rotation) and the yield
        # rotations about axes 2, 3 - the shape interpolated between the curves' angles, x the yield rotation at the
        # hinge's own angle; ``curves`` are then the shapes at their angles, scaled (to be shown)
        self.fall_k = None  # (Hinge Overwrites) the steepest falls about axes 2, 3 (moment / rotation)
        self.fell_through = False  # a falling part of the curve was passed within one step
        self.shapes: List[dict] = []
        self.yield_rot = None
        self.kh = np.asarray(kh, float)
        self.axial_hardening = axial_hardening
        self.residual = residual
        self.drop_after_e = drop_after_e
        self.by_rotation = by_rotation
        self.symmetric, self.names, self.P = symmetric, tuple(names), float(P)
        self._rot = [i for i, c in enumerate(self.dims) if c != "P"]
        self.fixed_angle = fixed_angle
        self.rows = [self._ROWS[(c, self.end)] for c in self.dims]
        self.ref = surface.ref[[COMP.index(c) for c in self.dims]]
        self.n = len(self.dims)
        self.C = {"ep": np.zeros(self.n), "W": 0.0, "yield": None, "x": np.zeros(self.n), "q": np.zeros(self.n),
                  "s": 1.0, "kd": self.kh.copy(), "dpmax": np.zeros(self.n)}
        self.T = dict(self.C)
        self.max_def = self.min_def = 0.0

    def plastic(self, ep, q, kd=None):
        """The plastic deformations as the curve counts them - all but the hinge's first elastic part - of a state whose
        elastic stiffness is ``kd`` by now (its own: the committed one).  (24 Dec 2026: ``ep`` alone is less once the unloading
        stiffness is reduced; the loss of strength was looked for at it, and a hinge pushed one way lost its strength
        at 0.046 rad instead of 0.030.)"""
        kd = self.C["kd"] if kd is None else kd
        return ep + np.asarray(q, float) * (1.0 / kd - 1.0 / self.kh)

    def _unload(self, T, kd):
        """The committed state ``T`` with the elastic stiffness ``kd``: the same forces and deformations."""
        if not np.allclose(kd, T["kd"], rtol=1e-12):
            T["ep"] = T["x"] - T["q"] / kd
            T["kd"] = kd

    def share(self, q) -> float:
        """The forces' share of the surface at its first size (1: on it), all of them grown together."""
        G, b = self._G(1.0)
        return float(np.max(G @ np.asarray(q, float) / b))

    def held_share(self, q) -> float:
        """``share``, not over 1 for a hinge that is held at its strength (round-off)."""
        r = self.share(q)
        return min(r, 1.0) if self.brittle["lose"] else r

    def yield_rotation(self, theta: float) -> float:
        """The yield rotation at the moment angle ``theta`` (deg) with ``yield_rot`` about axes 2 and 3: the ellipse
        through them, 1 / sqrt((cos / th2)^2 + (sin / th3)^2)."""
        t = math.radians(theta)
        a, b = self.yield_rot
        return 1.0 / math.hypot(math.cos(t) / a, math.sin(t) / b)

    # ---- the curve after first yield
    def _first_yield(self, q):
        P = float(q[self.dims.index("P")]) if "P" in self.dims else self.P
        m2 = float(q[self.dims.index("M2")]) if "M2" in self.dims else 0.0
        m3 = float(q[self.dims.index("M3")]) if "M3" in self.dims else 0.0
        th = self.fixed_angle if self.fixed_angle is not None else math.degrees(math.atan2(m3, m2)) % 360.0
        fold = float(self.curves[0]["angle"]) if self.symmetric == "circular" else \
            min(th % 180.0, 180.0 - th % 180.0) if self.symmetric else th
        pts, acc = interp_curve(self.shapes or self.curves, P, fold)
        if self.shapes:
            k = self.yield_rotation(th)
            pts, acc = pts * np.array([k, 1.0]), None if acc is None else acc * k
        c, s_ = math.cos(math.radians(th)), math.sin(math.radians(th))
        My = abs(m2 * c + m3 * s_)
        if My <= 1e-9 * float(np.max(np.abs(self.ref))):
            # axial yield with no moment: the work measured with the axial force, normalised as the moments
            My = abs(P) * float(self.surface.ref[2] / self.surface.ref[0])
        My = max(My, 1e-30)
        ended = False
        if self.fall_k is not None:
            pts, ended = self._limited(pts, My, 1.0 / (c * c / self.fall_k[0] + s_ * s_ / self.fall_k[1]))
        return {"theta": th, "pts": pts, "acc": acc, "My": My, "P": P, "ended": ended}

    def _limited(self, pts, My: float, k: float):
        """(the curve with no part falling more steeply than ``k`` (moment / rotation), the loss after E too; True: that
        loss is in it)."""
        out = [tuple(pts[0])]
        for r, f in pts[1:]:
            fall = max(out[-1][1] - f, 0.0) * My / k
            out.append((max(float(r), out[-1][0] + fall), float(f)))
        if self.drop_after_e:
            f = max(self.residual * out[-1][1], self.FLOOR)
            out.append((out[-1][0] + max(out[-1][1] - f, 0.0) * My / k, f))
        return np.array(out), self.drop_after_e

    def _area(self, y, r: float) -> float:
        """The area under the curve (M / My over the plastic rotation) from first yield to ``r``."""
        pts = y["pts"]
        x, F = pts[:, 0] - pts[0, 0], np.maximum(pts[:, 1], self.FLOOR)
        out = 0.0
        for k in range(1, len(x)):
            w = min(r, x[k]) - x[k - 1]
            if w <= 0.0:
                if r <= x[k]:
                    return out
                continue
            f1 = F[k - 1] + (F[k] - F[k - 1]) * w / (x[k] - x[k - 1])
            out += 0.5 * (F[k - 1] + f1) * w
            if r <= x[k]:
                return out
        return out + max(r - x[-1], 0.0) * self._s_of_r(y, x[-1] + 1.0)

    def _advance(self, y, r0: float, m: float, w: float) -> float:
        """The curve's plastic rotation after a step from ``r0``: ``m`` the work of the moments at the surface's own size
        (a rotation, over My), ``w`` that of the axial force when it does not follow the size (over My).  The work of the
        step is the curve's area over it: A(r0 + d) - A(r0) = m (A(r0 + d) - A(r0)) / d + w."""
        if w <= 0.0:
            return r0 + m
        A0 = self._area(y, r0)

        def g(d):
            a = self._area(y, r0 + d) - A0
            return a * (d - m) - w * d
        hi = m + w / self.FLOOR + 1e-300  # (the curve is never under FLOOR: there g >= 0)
        lo = m if m > 0.0 else 0.0
        if lo == 0.0:  # (no moment: the area itself is the work)
            return r0 + brentq(lambda d: self._area(y, r0 + d) - A0 - w, 0.0, hi * (1.0 + 1e-9), xtol=1e-18, rtol=1e-14)
        return r0 + brentq(g, lo, hi * (1.0 + 1e-9), xtol=1e-18, rtol=1e-14)

    def _s_of_r(self, y, r):
        pts = y["pts"]
        x, F = pts[:, 0] - pts[0, 0], pts[:, 1]
        for k in range(1, len(x)):
            if r <= x[k]:
                return max(float(F[k - 1] + (F[k] - F[k - 1]) * (r - x[k - 1]) / max(x[k] - x[k - 1], 1e-300)), self.FLOOR)
        return max((self.residual if self.drop_after_e and not y.get("ended") else 1.0) * F[-1], self.FLOOR)

    def _G(self, s):
        """Constraint rows in hinge-force space at size s: G q <= b."""
        sd = self.surface.dims
        if any(c not in sd for c in self.dims):
            raise ValueError(f"hinge {self.name}: its interaction surface has no {', '.join(self.dims)} components")
        A = self.surface.A[:, [sd.index(c) for c in self.dims]]  # (a section of the surface: the others 0)
        scale = np.array([(1.0 / s if (c != "P" or self.axial_hardening) else 1.0) for c in self.dims])
        b = self.surface.b
        if self.P and "P" not in self.dims and "P" in sd:  # (an M2-M3 hinge: the surface cut at its axial force)
            b = b - self.surface.A[:, sd.index("P")] * (self.P / float(self.surface.ref[COMP.index("P")]))
            if float(b.min()) <= 0.0:
                raise ValueError(f"hinge {self.name}: its axial force is beyond the interaction surface")
        return A * (scale / self.ref)[None, :], b

    def _project(self, qtr, s, Kh):
        """The point of the surface's polytope (size s) closest to the trial forces in the metric Kh^-1: (q, tangent
        dq / d(Kh^-1 qtr), plastic?).

        Goldfarb and Idnani's dual method (Math. Programming 27, 1983): from the trial the most violated plane is
        brought in, multipliers kept >= 0 by dropping planes on the way; the distance grows at every step, so it
        ends after finitely many and at the closest point.  (22 Dec 2026: the active-set loop before went round the
        same planes until its limit - minutes a step on a surface of many planes, and a point short of the closest.)"""
        G, b = self._G(s)
        Q = np.sqrt(np.asarray(Kh, float))
        N = G * Q[None, :]
        ln = np.sqrt((N * N).sum(axis=1))
        ln[ln < 1e-300] = 1.0
        N, d = N / ln[:, None], b / ln  # (unit normals in x = q / sqrt K: the distances are Euclidean)
        x = np.asarray(qtr, float) / Q
        got = closest_point(N, d, x, self._planes)
        if got is None:
            raise ElementNonConvergence(f"hinge {self.name}: the closest point on the interaction surface did not settle")
        x, act, _u = got
        if act:
            self._planes = list(act)
        if not act:
            return np.array(qtr, float), np.diag(Kh), False
        B = N[act].T
        PT = np.eye(self.n) - B @ np.linalg.solve(B.T @ B, B.T)
        return Q * x, Q[:, None] * PT * Q[None, :], True

    def series_k(self):
        """The hinge's elastic stiffness per component (large multiples of the member's)."""
        return self.C["kd"]

    def _start(self):
        """The forces the work of a step starts from: where the path met the surface - the committed ones carried out to
        it when inside."""
        C = self.C
        G0, b0 = self._G(C["s"])
        g0 = float(np.max(G0 @ C["q"] / b0))
        return C["q"] / g0 if 0.0 < g0 < 1.0 else C["q"]

    def _size(self, y, q0, q, dep):
        """(size of the surface, its measure) after the plastic deformations ``dep`` at the forces ``q``.  The measure:
        the curve's plastic rotation, advanced by the plastic work along the curve itself (22 Dec 2026, Codex P0-04 - the
        work of a step at the mean of its two ends' forces counted a drop within one step twice and more: a hinge past
        D carried the strength after E)."""
        C = self.C
        if self.by_rotation:
            r = max(C["W"], float(np.linalg.norm(self.plastic(C["ep"] + dep, q)[self._rot])))
            return self._s_of_r(y, r), r
        s0, s1 = float(C["s"]), float(self._s_now)
        if not np.any(q0):  # (from no force at all: it met the surface where it is now)
            q0 = np.asarray(q, float) * (s0 / s1)
        m = w = 0.0
        for i, c in enumerate(self.dims):  # (the forces at the surface's own size: mean of the step's two ends)
            if c != "P" or self.axial_hardening:
                m += 0.5 * (q[i] / s1 + q0[i] / s0) * dep[i]
            else:
                w += 0.5 * (q[i] + q0[i]) * dep[i]
        r = self._advance(y, C["W"], max(float(m), 0.0) / y["My"], max(float(w), 0.0) / y["My"])
        return self._s_of_r(y, r), r

    def _return(self, qtr, kh):
        """The return from the trial forces ``qtr`` in the metric kh^-1: (q, plastic deformation increment, state
        changes, tangent dq / d(kh^-1 qtr))."""
        C = self.C
        y = C["yield"]
        s = C["s"]
        if self.brittle is not None and not self.brittle["lose"]:  # (force controlled, elastic: judged only)
            return np.array(qtr, float), np.zeros(self.n), {}, np.diag(kh)
        if self.brittle is not None and self.fall_k is None:
            # (23 Dec 2026) held at the strength: released in stages by a static case, gone with the step's end in a time
            # history - lost within the step, the structure can unload the hinge by it and no state is in balance
            s = max(1.0 - self.level, self.FLOOR)
            q, Kt, plastic = self._project(qtr, s, kh)
            if not plastic:
                return q, np.zeros(self.n), {}, Kt
            return q, (qtr - q) / kh, {"yield": y or self._first_yield(q), "s": s}, Kt
        q, Kt, plastic = self._project(qtr, s, kh)
        if not plastic:
            return q, np.zeros(self.n), {}, Kt
        if y is None:
            y = self._first_yield(q)
        q0 = self._start()

        def step(sz):
            qq, KK, _pl = self._project(qtr, sz, kh)
            self._s_now = sz
            return (*self._size(y, q0, qq, (qtr - qq) / kh), qq, KK)
        tol = 1e-12
        for _ in range(30):
            s_new, W, q, Kt = step(s)
            if abs(s_new - s) <= tol * max(1.0, s):
                break
            s = s_new
        else:
            # (22 Dec 2026) the size and the rotation chase each other (a steep curve): the root of s(r(s)) - s nearest
            # below where the iteration came to - on a falling curve steeper than the member unloads, the first
            # state of balance it falls to, not one further down the curve
            top = 1.05 * max(max(float(np.max(np.abs(y["pts"][:, 1]))), 1.0), C["s"])
            hi = s if step(s)[0] - s <= 0.0 else top
            lo, flo = hi, 0.0
            for v in np.linspace(hi, self.FLOOR, 97)[1:]:
                flo = step(v)[0] - v
                if flo >= 0.0:
                    lo = float(v)
                    break
                hi = float(v)
            if lo >= hi or step(hi)[0] - hi > 0.0:
                raise ElementNonConvergence(f"hinge {self.name}: the size of the yield surface did not settle")
            s = lo if flo == 0.0 else brentq(lambda v: step(v)[0] - v, lo, hi, xtol=1e-14, rtol=1e-14, maxiter=200)
            _sn, W, q, Kt = step(s)
        return q, (qtr - q) / kh, {"W": W, "yield": y, "s": s}, Kt

    # ---- the loss of a force-controlled hinge in static cases (as HingeMaterial's vertical drops)
    def pending_drops(self):
        if self.drop_mode != "redistribute" or self.brittle is None or not self.brittle["lose"] or self.fall_k is not None \
                or self.C["yield"] is None or self.broken:
            return []
        return [(self, "s", self.level)]

    def set_level(self, _pt, _key, level):
        self.level = float(level)

    @property
    def dropping(self) -> bool:
        """(23 Dec 2026) The trial state comes to the strength it will lose (static cases)."""
        return self.drop_mode == "redistribute" and self.brittle is not None and self.brittle["lose"] and self.fall_k is None \
            and self.C["yield"] is None and self.T["yield"] is not None

    def drop_shares(self):
        """[(committed, trial, passed)]: the share of its strength taken up, no end to it once passed."""
        if self.drop_mode != "redistribute" or self.brittle is None or not self.brittle["lose"] or self.fall_k is not None \
                or self.C["yield"] is not None:
            return []
        past = self.T["yield"] is not None
        return [(self.share(self.C["q"]), 1e300 if past else self.share(self.T["q"]), past)]

    def yield_shares(self):
        """As ``drop_shares``, of the first yield: any interacting hinge."""
        if self.C["yield"] is not None:
            return []
        past = self.T["yield"] is not None
        return [(self.share(self.C["q"]), 1e300 if past else self.share(self.T["q"]), past)]

    @property
    def yielded(self) -> bool:
        return self.C["yield"] is not None

    @property
    def gone(self) -> bool:
        """Its strength, or a part of it, is lost."""
        return self.T["yield"] is not None and (self.T["s"] < 1.0 or self.level > 0.0)

    @property
    def breaking(self) -> bool:
        """The trial state loses its strength for good at this step's end (force controlled, time histories)."""
        return self.brittle is not None and self.brittle["lose"] and self.fall_k is None \
            and self.drop_mode != "redistribute" and self.T["yield"] is not None and not self.broken

    @property
    def broken(self) -> bool:
        """(23 Dec 2026) Force controlled, its strength lost in an earlier step: no force any more, either way."""
        return self.brittle is not None and self.C["yield"] is not None and (
            self.level >= 1.0 or self.C["s"] <= self.FLOOR * (1.0 + 1e-9))

    def set_trial(self, x):
        C = self.C
        x = np.asarray(x, float)
        if self.broken:
            self.T = dict(C, x=x, q=np.zeros(self.n), ep=x.copy(), K=None)
            return np.zeros(self.n), 1e-6 * np.diag(self.kh)
        kd = C["kd"]
        q, dep, ch, Kt = self._return(kd * (x - C["ep"]), kd)
        self.T = dict(C, x=x, q=q, ep=C["ep"] + dep, **ch)
        self.T["K"] = Kt if ch else None
        if not ch and C.get("K") is not None and np.array_equal(x, C["x"]):
            # (22 Dec 2026) at rest where it yielded last: the first guess of a step takes it to yield on - from the
            # elastic one Newton jumped between the planes of a many-sided surface (70 iterations a step); an
            # unloading hinge is elastic from the second iteration
            self.T["K"] = Kt = C["K"]
        return q, Kt + 1e-6 * np.diag(self.kh)  # (a floor: the solvers keep a tiny stiffness at a mechanism)

    def solve_block(self, Kb, qv):
        """(22 Dec 2026) The hinge's deformations h in series with a member: q(h) = qv - Kb h (Kb the member's
        stiffness at the hinge's components, diagonal; qv the member's forces with the hinge rigid).  Eliminating h,
        q is the return from t = (qv - Kb ep) / (1 + Kb / kh) in the metric of the two in series, kh Kb / (kh + Kb):
        one return, no iteration on h."""
        kh = self.series_k()
        ep = self.C["ep"]
        Kb = np.maximum(np.asarray(Kb, float), 1e-14 * kh)
        if self.broken:
            return np.asarray(qv, float) / Kb
        t = (np.asarray(qv, float) - Kb * ep) / (1.0 + Kb / kh)
        q, dep, _ch, _Kt = self._return(t, kh * Kb / (kh + Kb))
        return ep + dep + q / kh

    def commit(self):
        y = self.T["yield"]
        if y is not None and type(self) is CoupledHinge:
            x, a, b = y["pts"][:, 0] - y["pts"][0, 0], self.C["W"], self.T["W"]
            F = y["pts"][:, 1]
            # (22 Dec 2026, Codex P0-04) a part that falls over some rotation, passed whole within the step
            self.fell_through = any(F[k] < F[k - 1] - 1e-9 and x[k] > x[k - 1] * (1 + 1e-9) + 1e-12 and a <= x[k - 1]
                                    and b >= x[k] for k in range(1, len(x)))
        if self.breaking or (self.broken and self.drop_mode != "redistribute"):
            self.T["s"] = self.FLOOR
        if self.takeda is not None and self.T["yield"] is not None:
            T = self.T
            dp = np.abs(self.plastic(T["ep"], T["q"]))
            if np.any(dp[self._rot] > T["dpmax"][self._rot] * (1.0 + 1e-12)):  # (further than before, on its curve)
                T["dpmax"] = np.maximum(T["dpmax"], dp)
                M = float(np.linalg.norm(T["q"][self._rot]))
                kd = np.array(self.kh, float)
                for i in self._rot:
                    dy = self.takeda[0 if self.dims[i] == "M2" else 1]
                    if T["dpmax"][i] > 0.0 and M > 0.0:
                        kd[i] = min(kd[i], M / ((1.0 - takeda_energy(1.0 + T["dpmax"][i] / dy)) * T["dpmax"][i]))
                self._unload(T, kd)
        self.C = dict(self.T)
        r = self.rotation()[0]
        self.max_def, self.min_def = max(self.max_def, r), min(self.min_def, r)
        if self.brittle is not None:
            self.max_share = max(self.max_share, self.held_share(self.C["q"]))
        if self.brittle is not None or self.C["yield"] is not None:
            self._note_worst()

    def _note_worst(self):
        self.worst = tuple(max(a, b, key=RANK.index) for a, b, RANK in zip(self.worst, self.state_and_performance(),
                                                                            (STATES, LEVELS)))

    def revert(self):
        self.T = dict(self.C)

    def reset(self):
        self.C = {"ep": np.zeros(self.n), "W": 0.0, "yield": None, "x": np.zeros(self.n), "q": np.zeros(self.n),
                  "s": 1.0, "kd": self.kh.copy(), "dpmax": np.zeros(self.n)}
        self.T = dict(self.C)
        self.max_def = self.min_def = self.max_share = self.level = 0.0
        self.worst = ("A to B", "")

    @property
    def initial_k(self):
        return np.diag(self.kh)

    # ---- results
    def _angle(self, T):
        y = T["yield"]
        if y is not None:
            return y["theta"]
        if self.fixed_angle is not None:
            return self.fixed_angle
        q = T["q"]
        m2 = float(q[self.dims.index("M2")]) if "M2" in self.dims else 0.0
        m3 = float(q[self.dims.index("M3")]) if "M3" in self.dims else 0.0
        return math.degrees(math.atan2(m3, m2)) % 360.0 if (m2 or m3) else 90.0

    def rotation(self, T=None):
        """(projected rotation, projected plastic rotation, projected moment) along the moment angle."""
        T = T or self.T
        th = math.radians(self._angle(T))
        c, s = math.cos(th), math.sin(th)

        def proj(v):
            a = float(v[self.dims.index("M2")]) if "M2" in self.dims else 0.0
            b = float(v[self.dims.index("M3")]) if "M3" in self.dims else 0.0
            return a * c + b * s
        return proj(T["x"]), proj(self.plastic(T["ep"], T["q"], T["kd"])), proj(T["q"])

    def state_and_performance(self):
        T = self.T
        R, Rp, M = self.rotation(T)
        y = T["yield"]
        if self.brittle is not None:
            if self.gone:
                return ">E", ">CP"
            acc = self.brittle["acceptance"]
            r = self.share(T["q"])
            return "A to B", "" if not acc else next((p for a, p in zip(acc, ("<IO", "IO to LS", "LS to CP"))
                                                      if r <= a * (1.0 + 1e-9)), ">CP")
        if y is None:
            return "A to B", ""
        pts = y["pts"]
        r = abs(Rp)
        # (22 Dec 2026, Codex P0-04) the state: where on its curve the strength is (with the axial force's share of the
        # work); IO, LS, CP: the plastic rotation
        at = max(float(T["W"]), 0.0)
        names = [(n, float(x)) for n, x in zip(self.names, pts[:, 0] - pts[0, 0]) if n in ("B", "C", "D", "E")]
        state = ">E"
        for (a, _x), (b, x) in zip(names, names[1:]):  # (BC, CD: of the curve only)
            if at <= x * (1.0 + 1e-9):
                state = f"{a} to {b}"
                break
        perf = ""
        if y["acc"] is not None:
            io, ls, cp = (float(v) for v in y["acc"])
            perf = "<IO" if r <= io else "IO to LS" if r <= ls else "LS to CP" if r <= cp else ">CP"
            if state == ">E":  # (23 Dec 2026: its strength is gone, the axial force's work counted - the rotation alone
                perf = ">CP"  # said IO to LS of a hinge that carries no moment any more)
        return state, perf


# ====================================================================== parametric P-M2-M3
PARAM_DEFAULTS = {
    # (ETABS 21 Help, Yield Surface Shape for Parametric P-M2-M3 Hinge form: the defaults it states)
    "aT2": 2.0, "aC2": 2.0, "aT3": 2.0, "aC3": 2.0, "beta": 1.1, "gamma": 1.4,
    # (not stated there - ours, to check against ETABS (Codex C5))
    "curve": "epp", "u": 1.1, "loss": "none", "pb": 0.4,
    "dB_axial": 0.2, "dB_bend": 0.2, "dB_axial_L": 0.2, "dB_bend_L": 0.2, "PU": 0.5, "PL": 0.1,
    "uT": 10.0, "uC": 10.0, "u2": 10.0, "u3": 10.0, "c2": 10.0, "c3": 10.0, "c2L": 10.0, "c3L": 10.0,
    "eT": 20.0, "eC": 20.0, "e2": 20.0, "e3": 20.0, "dc": 1.5, "dcL": 1.5,
    "cyclic": "none", "cyc_defs": [0.0, 2.0, 4.0, 8.0, 20.0], "cyc_defs2": [], "cyc_defs3": [],
    "cyc_f": [1.0, 1.0, 1.0, 1.0, 1.0],
    "cap": "independent", "io": 1.0, "ls": 6.0, "cp": 8.0, "ratio2": 1.0,
    # (22 Dec 2026) capacities dependent on P (and V for concrete): PU, PL, VU, VL (model units, compression +)
    # and the columns of (IO, LS, CP) - steel [at PU, at PL], concrete [PU-VU, PU-VL, PL-VU, PL-VL]
    "capPU": 0.0, "capPL": 0.0, "capVU": 0.0, "capVL": 0.0, "cap_dep": [],
    # (22 Dec 2026) the engineer's word that the values above were set for the section (Check Model asks until then)
    "checked": False,
    # (22 Dec 2026) concrete, Use Yield Deformations: the gravity compression for the effective stiffness of ASCE
    # 41-17 Table 10-5 (model units, compression +; 0: 0.3 Ec Ig)
    "stiff_P": 0.0,
    # (22 Dec 2026) where C, E, D / B and IO, LS, CP in bending come from: "typed"; "table" (steel AISC 342-22, concrete
    # ASCE 41-17); "section" (moment - curvature of the member's own section, Priestley et al. 2007) - and the gravity
    # axial force they are at: "auto" (each member's own) or "typed" (stiff_P)
    "limits": "typed", "pg": "auto",
    # (22 Dec 2026) "section": not over the table's values (the table's row for the member, when there is one); steel:
    # the unbraced length / the member's length for lateral-torsional buckling (0: braced)
    "cap_table": True, "lb": 0.0,
}


# (22 Dec 2026, Codex P2-8) starting values that no document gives: to be set for each section
PARAM_PLACEHOLDERS = {
    "deformations at U, C, D, E": ("u", "uT", "uC", "u2", "u3", "c2", "c3", "dc", "eT", "eC", "e2", "e3"),
    "D / B": ("dB_axial", "dB_bend"), "IO, LS, CP": ("io", "ls", "cp")}


def placeholders(par: dict, dsf: Optional[dict] = None) -> List[str]:
    """The groups of a parametric hinge's values that still are the starting ones, as far as the hinge uses them
    ([] once the engineer has marked them checked).  ``dsf``: the typed deformation scale factors in m and rad (None:
    from the member)."""
    p = dict(PARAM_DEFAULTS)
    p.update(par or {})
    if p.get("checked"):
        return []
    out = []
    for name, keys in PARAM_PLACEHOLDERS.items():
        use = list(keys)
        if name.startswith("deform"):
            if p["curve"] != "trilinear":
                use = [k for k in use if k[0] != "u"]
            if p["loss"] == "none":
                use = [k for k in use if k not in ("c2", "c3", "dc")]
        elif name == "D / B" and p["loss"] == "none":
            continue
        elif name.startswith("IO") and p["cap"] == "dependent":
            continue
        # (22 Dec 2026) those a table or the section gives are not starting values
        both = ("u", "u2", "u3", "c2", "c3", "dc", "e2", "e3", "eT", "eC", "dB_axial", "dB_bend", "io", "ls", "cp")
        given = {"table": both, "section": both}.get(p.get("limits"), ())
        use = [k for k in use if k not in given]
        if use and all(p[k] == PARAM_DEFAULTS[k] for k in use):
            out.append(name if not given else "deformations at U, axial")
    for keys, si, name in ((("Pt", "Pc"), 1e-3, "axial deformation SF (1 mm)"),
                           (("M2", "M3"), 1.0, "bending deformation SF (1 rad)")):
        if dsf and any(abs(float(dsf[k]) - si) <= 1e-9 * si for k in keys):
            out.append(name)
    return out


def param_backbone(par: dict, comp: str, at_pl: bool = False):
    """The force - plastic deformation curve of one component ("P", "M2", "M3") of a parametric hinge in multiples
    of its scale factors: {"+": [(label, d / SF, F / SF)], "-": ...}; ``at_pl``: the strength loss's values at PL
    (dependent on P)."""
    p = dict(PARAM_DEFAULTS)
    p.update(par or {})
    tri = p["curve"] == "trilinear"
    u = float(p["u"]) if tri else 1.0

    def side(uk, ek, ax):
        du, e = float(p[uk]), float(p[ek])
        pts = [("A", 0.0, 0.0), ("B", 0.0, 1.0)]

        def top(d):
            return 1.0 + (u - 1.0) * (min(d / du, 1.0) if du > 0 else 1.0) if tri else 1.0
        loss = p["loss"] != "none" and ax
        c = float(p["c" + ax + ("L" if at_pl else "")]) if loss else math.inf
        if tri and du < min(c, e):
            pts.append(("U", du, u))
        if loss and c < e:
            dc = float(p["dcL" if at_pl else "dc"])
            db = float(p["dB_bend_L" if at_pl else "dB_bend"])
            d = min(c * max(dc, 1.0), e)
            pts += [("C", c, top(c)), ("D", d, db), ("E", e, db)]
        else:
            pts.append(("E", e, top(e)))
        pts.append(("", e, 0.0))
        return pts
    if comp == "P":
        return {"+": side("uT", "eT", ""), "-": side("uC", "eC", "")}
    ax = comp[1]
    b = side("u" + ax, "e" + ax, ax)
    return {"+": b, "-": b}


def param_surface(par: dict, kind: str, plane: str, ratio: float = 1.0, n: int = 60):
    """The unit yield surface's section: ``plane`` "P-M2" / "P-M3" - [(M / SF, P / SF)] (steel: P / Pt in tension,
    P / Pc in compression; concrete: P / Pc both ways, tension to ``ratio`` = Pt / Pc), or "M2-M3" at the axial
    force of the largest moments - [(M2 / SF, M3 / SF)]; a closed curve."""
    p = dict(PARAM_DEFAULTS)
    p.update(par or {})
    if plane == "M2-M3":
        g = 2.0 / p["gamma"]
        out = []
        for k in range(4 * n + 1):
            t = 0.5 * math.pi * k / n
            c, s_ = math.cos(t), math.sin(t)
            out.append((math.copysign(abs(c) ** g, c), math.copysign(abs(s_) ** g, s_)))
        return out
    ax = plane[-1]
    pb = -float(p["pb"]) if kind == "concrete" else 0.0
    hi = ratio if kind == "concrete" else 1.0
    right = []
    for side, R, lim in ((-1, 1.0 + pb, -1.0), (1, hi - pb, hi)):
        a = p[f"a{'T' if side > 0 else 'C'}{ax}"]
        ws = [1.0 - (k / n) ** 2 for k in range(n + 1)] if side < 0 else [1.0 - (1.0 - k / n) ** 2 for k in range(n + 1)]
        right += [((1.0 - w ** a) ** (1.0 / p["beta"]) if w < 1.0 else 0.0, pb + side * w * R) for w in ws]
    return right + [(-m, P) for m, P in reversed(right)]


class ParametricHinge(CoupledHinge):
    """Parametric P-M2-M3 hinge (CSI Technical Note "Parametric P-M2-M3 Hinge Model", August 2020; ETABS 21 Help,
    Hinge Property Data for a Parametric Steel / Concrete P-M2-M3 Hinge and its forms; read 24 Dec 2026).

    Yield surface (normalised by the force scale factors, tension +): steel - in each P-M plane
    (P / PY0)^alpha + (M / MY0)^beta = 1 (alpha for tension / compression and the plane), in the M2-M3 plane
    (M2 / M2Y(P))^gamma + (M3 / M3Y(P))^gamma = 1; concrete - the same with |P - PB| / (PY0 - PB) for P / PY0
    and MY0 at PB.  Rigid up to B; elastic - perfectly plastic, or trilinear by the Mroz theory: a yield
    surface Y that moves (back force alpha) inside an ultimate surface U of the same shape, U / B times larger,
    to U at the deformations of point U.  Strength loss from bending deformations only: C reached at
    (D2 / D2C)^2 + (D3 / D3C)^2 = 1, then the strengths fall linearly to the D / B ratios (axial and bending
    apart) at the D / C deformation ratio and the behaviour is elastic - perfectly plastic; E in bending by the
    same ellipse, or in axial by the tension / compression E deformation.  Energy degradation: the hinge's
    unloading stiffness reduced so that the loop dissipates e times the e-p-p loop.  D / C ratios from the
    bending deformations: sqrt((D2 / D2cap)^2 + (D3 / D3cap)^2).

    Read here (the documents give no formulas for these): the surfaces' shape scaled about the origin; the
    Mroz back force moves toward the conjugate point u (z - alpha) on U, its size from the plastic
    deformation measured in the U deformations; the energy factor against the largest bending deformation /
    SF; the e-p-p unloading stiffness F / ((1 - e) d_p) of each component."""

    def __init__(self, end: str, par: dict, sf: dict, dsf: dict, kh, kind: str = "steel", name: str = "",
                 label: str = ""):
        dims = ("P", "M2", "M3")
        self.par = dict(PARAM_DEFAULTS)
        self.par.update(par or {})
        self.kind = kind
        self.sf = dict(sf)
        self.dsf = dict(dsf)
        for k in ("Pt", "Pc", "M2", "M3"):
            if not self.sf.get(k) or self.sf[k] <= 0:
                raise ValueError(f"parametric hinge {name}: the force scale factor {k} must be over 0")
            if not self.dsf.get(k) or self.dsf[k] <= 0:
                raise ValueError(f"parametric hinge {name}: the deformation scale factor {k} must be over 0")
        p = self.par
        for k in ("aT2", "aC2", "aT3", "aC3", "beta", "gamma"):
            if p[k] <= 1.0:
                raise ValueError(f"parametric hinge {name}: {k} must be over 1")
        if kind == "concrete" and not 0.0 <= p["pb"] < 1.0:
            raise ValueError(f"parametric hinge {name}: the balance point / compression SF: 0 to under 1")
        dummy = Surface(aisc_h1(1.0, 1.0, 1.0, 1.0), (1.0, 1.0, 1.0), COMP)
        super().__init__(dims, end, dummy, [{"P": 0.0, "angle": 90.0, "points": [(0.0, 1.0), (1.0, 1.0)]}], kh,
                         name=name, label=label or ("PARS" if kind == "steel" else "PARC"))
        self.ref = np.array([self.sf["Pc"], self.sf["M2"], self.sf["M3"]])
        self.u = float(p["u"]) if p["curve"] == "trilinear" else 1.0
        if self.u < 1.0:
            raise ValueError(f"parametric hinge {name}: U / B must be 1 or more")
        self.reset()

    def gauge(self, q, S=(1.0, 1.0)):
        """The size of the surface through q (1 on the surface at sizes S)."""
        q = np.asarray(q, float)
        if not np.any(q):
            return 0.0
        hi = 1.0
        while self.f(q, S, hi) > 0.0:
            hi *= 2.0
        lo = 0.5 * hi
        while lo > 1e-12 and self.f(q, S, lo) <= 0.0:
            hi, lo = lo, 0.5 * lo
        for _ in range(60):
            m = 0.5 * (lo + hi)
            if self.f(q, S, m) > 0.0:
                lo = m
            else:
                hi = m
            if hi - lo <= 1e-15 * hi:
                break
        return hi

    # ---- the surface
    def _geom(self, S, scale=1.0):
        """(centre c of the axial range (tension +), its half ranges {+1: tension, -1: compression}, M2, M3 at the
        centre) of the surface at strength sizes S = (axial, bending) times ``scale``: steel c = 0, ranges Pt, Pc;
        concrete c = -PB, ranges Pt + PB, Pc - PB (|P - PB| / (PY0 - PB) in forces)."""
        a, b = S[0] * scale, S[1] * scale
        Pt, Pc = self.sf["Pt"] * a, self.sf["Pc"] * a
        pb = self.par["pb"] * Pc if self.kind == "concrete" else 0.0
        return -pb, {1: Pt + pb, -1: Pc - pb}, self.sf["M2"] * b, self.sf["M3"] * b

    def _exps(self, side):
        c = "T" if side > 0 else "C"
        return self.par[f"a{c}2"], self.par[f"a{c}3"]

    def f(self, q, S=(1.0, 1.0), scale=1.0):
        """The surface function at the forces q: (M2 / M2Y(P))^gamma + (M3 / M3Y(P))^gamma - 1 (0 on the surface,
        < 0 inside, inf past the axial capacity), Mi_Y(P) = Mi (1 - w^alpha)^(1 / beta)."""
        c, R, m2, m3 = self._geom(S, scale)
        P = float(q[0]) - c
        side = 1 if P >= 0 else -1
        w = abs(P) / R[side]
        M2, M3 = abs(float(q[1])), abs(float(q[2]))
        if w >= 1.0:
            return -1.0 if (w == 1.0 and M2 == 0.0 and M3 == 0.0) else math.inf
        a2, a3 = self._exps(side)
        ib, g = 1.0 / self.par["beta"], self.par["gamma"]
        return ((M2 / (m2 * (1.0 - w ** a2) ** ib)) ** g + (M3 / (m3 * (1.0 - w ** a3) ** ib)) ** g) - 1.0

    def _section(self, t2, t3, k2, k3, m2, m3):
        """The closest point (metric 1/k2, 1/k3) of the M2-M3 section |x/m2|^gamma + |y/m3|^gamma <= 1 to (t2, t3)
        >= 0: (x, y, mu gamma) with mu the multiplier (0 inside).  On the curve a2 = cos^(2/g), a3 = sin^(2/g) of
        one angle; the two stationarity conditions give one scalar equation with one root (bracketed)."""
        g = self.par["gamma"]
        r2, r3 = t2 / m2, t3 / m3
        if r2 ** g + r3 ** g <= 1.0:
            return t2, t3, 0.0
        if t2 <= 1e-14 * m2 or t3 <= 1e-14 * m3:  # (one axis)
            if t2 <= 1e-14 * m2:
                return 0.0, m3, (t3 - m3) * m3 / k3
            return m2, 0.0, (t2 - m2) * m2 / k2
        c2, c3 = k2 / (m2 * m2), k3 / (m3 * m3)
        e, e1 = 2.0 / g, 2.0 * (g - 1.0) / g

        def h(ph):
            co, si = math.cos(ph), math.sin(ph)
            return (r2 - co ** e) * c3 * si ** e1 - (r3 - si ** e) * c2 * co ** e1
        lo, hi = 1e-300, 0.5 * math.pi
        ph = brentq(h, lo, hi, xtol=1e-300, rtol=8.9e-16, maxiter=300) if h(lo) < 0.0 < h(hi) else \
            (lo if h(lo) >= 0.0 else hi)
        a2, a3 = math.cos(ph) ** e, math.sin(ph) ** e
        mg = (r2 - a2) / (c2 * a2 ** (g - 1.0)) if a2 >= a3 else (r3 - a3) / (c3 * a3 ** (g - 1.0))
        return a2 * m2, a3 * m3, mg

    _near = None  # (project: the last closest point (w, angle), where the next search starts)

    def _joint(self, t2, t3, wt, hi, k0, k2, k3, M2, M3, a2, a3, R):
        """(22 Dec 2026) project's two stationarity conditions, in the axial force w and the angle of the M2-M3 section,
        together by Newton from the last closest point: (w, x, y, mu gamma, m2, m3) as project's ``at``, or None - then
        the nested, bracketed search.  The surface is convex: a point that satisfies both is the closest one, whichever
        way it was found."""
        if t2 <= 1e-14 * M2 or t3 <= 1e-14 * M3:
            return None
        g, ib = self.par["gamma"], 1.0 / self.par["beta"]
        e, e1, g1 = 2.0 / g, 2.0 * (g - 1.0) / g, g - 1.0
        kr, half = k0 / (R * R), 0.5 * math.pi
        cos, sin = math.cos, math.sin

        def eqs(w, ph):
            B2, B3 = 1.0 - w ** a2, 1.0 - w ** a3
            m2, m3 = M2 * B2 ** ib, M3 * B3 ** ib
            r2, r3 = t2 / m2, t3 / m3
            co, si = cos(ph), sin(ph)
            x, y = co ** e, si ** e
            c2, c3 = k2 / (m2 * m2), k3 / (m3 * m3)
            u, v = (r2 - x) * c3 * si ** e1, (r3 - y) * c2 * co ** e1
            mg = (r2 - x) / (c2 * x ** g1) if x >= y else (r3 - y) / (c3 * y ** g1)
            s = mg * ib * (co * co * a2 * w ** (a2 - 1.0) / B2 + si * si * a3 * w ** (a3 - 1.0) / B3)
            return (u - v) / (r2 * c3 + r3 * c2), (w - wt) + s * kr, mg

        for near in ((self._near,) if self._near else ()) + ((0.5 * hi, math.atan2(t3 / M3, t2 / M2)),):
            w, ph = min(near[0], hi * (1.0 - 1e-6)), near[1]
            last = math.inf
            for _ in range(20):
                if not (1e-9 < w < 1.0 - 1e-9 and 1e-4 < ph < half - 1e-4):
                    break
                f1, f2, mg = eqs(w, ph)
                d = 1e-7
                p1, p2, _m = eqs(w + (d if w < 0.5 else -d), ph)
                q1, q2, _m = eqs(w, ph + d)
                dw = d if w < 0.5 else -d
                a, b, c, dd = (p1 - f1) / dw, (q1 - f1) / d, (p2 - f2) / dw, (q2 - f2) / d
                det = a * dd - b * c
                if det == 0.0 or det != det:
                    break
                sw, sp = (f1 * dd - f2 * b) / det, (a * f2 - c * f1) / det
                step = max(abs(sw) / w, abs(sp))
                if step <= 1e-13 or (step <= 1e-11 and step >= 0.5 * last):  # (down to the rounding)
                    w, ph = w - sw, ph - sp
                    if mg > 0.0 and 0.0 < w <= hi:
                        self._near = (w, ph)
                        m2, m3 = M2 * (1.0 - w ** a2) ** ib, M3 * (1.0 - w ** a3) ** ib
                        x, y = cos(ph) ** e, sin(ph) ** e
                        mg = (t2 / m2 - x) * m2 * m2 / (k2 * x ** g1) if x >= y else \
                            (t3 / m3 - y) * m3 * m3 / (k3 * y ** g1)
                        return w, x * m2, y * m3, mg, m2, m3
                    break
                last = step
                r = 1.0
                while r > 1e-3 and not (0.0 < w - r * sw < hi and 0.0 < ph - r * sp < half):
                    r *= 0.5
                w, ph = w - r * sw, ph - r * sp
        self._near = None
        return None

    length = None  # (m: the hinge length of curvature scale factors)
    A_FLOOR = 1e-3  # (tangent only: the curvature gamma (gamma - 1) A^(gamma - 2) is infinite at M = 0 for gamma < 2)

    def project(self, t, kd, S, scale=1.0):
        """The closest point (Kh^-1 metric) of the formula's surface (sizes S, times ``scale``) to the trial t
        (relative to the surface's centre of motion): (q, tangent dq / d(Kh^-1 t), plastic?).

        Exact and always convergent (22 Dec 2026, Codex P0-2 / P1-3; before, Newton on the closest-point equations
        with a sampled polytope 0.3 % inside the surface where it failed - the moment jumped between the two): at
        each axial force the closest point of the M2-M3 section (_section); the distance is then a convex function
        of the axial force and its derivative has one root between the surface's centre and the trial, bracketed.
        The tangent: the closest-point equations differentiated (Simo & Hughes 1998, 3.6)."""
        t = np.asarray(t, float)
        if self.f(t, S, scale) <= 1e-13:
            return t.copy(), np.diag(kd), False
        c, Rs, M2, M3 = self._geom(S, scale)
        dP = float(t[0]) - c
        side = 1 if dP >= 0 else -1
        R = Rs[side]
        a2, a3 = self._exps(side)
        be, g = self.par["beta"], self.par["gamma"]
        ib = 1.0 / be
        t2, t3 = abs(float(t[1])), abs(float(t[2]))
        k0, k2, k3 = (float(v) for v in kd)
        wt = abs(dP) / R

        def at(w):
            """(d(distance)/dw / (R/kP), x, y, mu gamma, m2, m3) at the axial force w."""
            B2, B3 = 1.0 - w ** a2, 1.0 - w ** a3
            m2, m3 = M2 * B2 ** ib, M3 * B3 ** ib
            x, y, mg = self._section(t2, t3, k2, k3, m2, m3)
            s = 0.0
            if mg > 0.0 and w > 0.0:
                # (m' / m = -(a / beta) w^(a-1) / (1 - w^a))
                s = mg * ((x / m2) ** g * a2 * w ** (a2 - 1.0) / B2 + (y / m3) ** g * a3 * w ** (a3 - 1.0) / B3) * ib
            return (w - wt) + s * k0 / (R * R), x, y, mg, m2, m3
        wmax = 1.0 - 2.0 ** -52
        hi = min(wt, wmax)
        if wt >= wmax and at(hi)[0] <= 0.0:
            # at the axial capacity: no moment left (to the last digit) and no stiffness - an axial mechanism
            q = np.array([c + side * R, 0.0, 0.0])
            return q, np.zeros((3, 3)), True
        got = self._joint(t2, t3, wt, hi, k0, k2, k3, M2, M3, a2, a3, R) if wt > 1e-9 else None
        if got is None:
            w = brentq(lambda v: at(v)[0], 0.0, hi, xtol=1e-300, rtol=8.9e-16, maxiter=300) if wt > 0.0 else 0.0
            got = (w,) + at(w)[1:]
        w, x, y, mg, m2, m3 = got
        if mg <= 0.0:  # (inside to the last digit)
            return t.copy(), np.diag(kd), False
        s2, s3 = math.copysign(1.0, t[1]), math.copysign(1.0, t[2])
        q = np.array([c + side * R * w, s2 * x, s3 * y])
        # ---- tangent: [I + Q H Q lam, n; n', 0] in the metric's coordinates (Q = sqrt k)
        lam = mg / g
        ws = max(w, 1e-9)
        n = np.zeros(3)
        H = np.zeros((3, 3))
        for i, a, Mi, mi, v, sg in ((1, a2, M2, m2, x, s2), (2, a3, M3, m3, y, s3)):
            B = 1.0 - ws ** a
            d1 = -a * ws ** (a - 1.0)
            d2 = -a * (a - 1.0) * ws ** (a - 2.0)
            r1 = ib * d1 / B                                  # m' / m
            r2 = ib * ((ib - 1.0) * (d1 / B) ** 2 + d2 / B)   # m'' / m
            A = v / mi
            Af = max(A, self.A_FLOOR)
            n[0] += -g * A ** g * r1
            n[i] = sg * g * A ** (g - 1.0) / mi
            H[0, 0] += -g * A ** g * (r2 - (g + 1.0) * r1 * r1)
            H[0, i] = H[i, 0] = -sg * g * g * A ** (g - 1.0) * r1 / mi
            H[i, i] = g * (g - 1.0) * Af ** (g - 2.0) / (mi * mi)
        J = side / R  # (dw / dP)
        n[0] *= J
        H[0, :] *= J
        H[:, 0] *= J
        Q = np.sqrt(np.asarray(kd, float))
        nh = Q * n
        nh = nh / math.sqrt(float(nh @ nh))
        KK = np.zeros((4, 4))
        KK[:3, :3] = np.eye(3) + lam * (Q[:, None] * H * Q[None, :])
        KK[:3, 3] = KK[3, :3] = nh
        rhs = np.zeros((4, 3))
        rhs[:3, :3] = np.eye(3)
        try:
            X = np.linalg.solve(KK, rhs)[:3]
        except np.linalg.LinAlgError:
            X = np.eye(3) - np.outer(nh, nh)
        return q, Q[:, None] * (0.5 * (X + X.T)) * Q[None, :], True

    def reset(self):
        self.C = {"ep": np.zeros(3), "W": 0.0, "yield": None, "x": np.zeros(3), "q": np.zeros(3), "s": 1.0,
                  "alpha": np.zeros(3), "S": (1.0, 1.0), "lost": False, "lamC": 1.0, "failed": False,
                  "kd": np.array(self.kh, float), "dpmax": np.zeros(3), "dm": 0.0, "ell": 0.0, "drop": 0.0,
                  "dc": self.par["dc"]}
        self.T = dict(self.C)
        self.max_def = self.min_def = 0.0
        self.worst = ("A to B", "")

    def _dU(self, ep_dir):
        p, d = self.par, self.dsf
        return np.array([(p["uT"] * d["Pt"]) if ep_dir[0] >= 0 else (p["uC"] * d["Pc"]), p["u2"] * d["M2"],
                         p["u3"] * d["M3"]])

    # ---- strength loss
    def _loss(self, share):
        """(c2, c3, D/C, D/B axial, D/B bending) at the ``share`` of the PU column."""
        p = self.par
        if p["loss"] != "dependent":
            return p["c2"], p["c3"], p["dc"], p["dB_axial"], p["dB_bend"]
        return tuple(p[l_] + share * (p[k] - p[l_]) for k, l_ in (("c2", "c2L"), ("c3", "c3L"), ("dc", "dcL"),
                                                                 ("dB_axial", "dB_axial_L"), ("dB_bend", "dB_bend_L")))

    def _share(self, q):
        return table_share(-float(q[0]) / self.sf["Pc"], self.par["PL"], self.par["PU"], self.eq_tol, 1e-9)[0]

    def _ell(self, ep, c2, c3):
        return math.hypot(ep[1] / (c2 * self.dsf["M2"]), ep[2] / (c3 * self.dsf["M3"]))

    def _return(self, qtr, kd, tangent=True):
        """As _surface_return, with the strength loss at the plastic deformations of this very state (22 Dec 2026;
        before, the loss worked out when a step was accepted acted from the next step on: the curve depended on the
        step's size).  One number tells the loss: ``drop``, 0 at C to 1 at D, never falling; the state's own drop
        is the first root of drop(ep(drop)) = drop, bracketed.  Loss dependent on P: at the axial force the step starts
        from (at this state's own the loss and the force feed each other: more than one answer, or none)."""
        C = self.C
        base = self._surface_return(qtr, kd)
        if self.par["loss"] == "none" or C["failed"] or not base[2]:
            return base
        return self._lose(qtr, kd, base, self._share(C["q"] if np.any(C["q"]) else base[0]), tangent)

    def _lose(self, qtr, kd, base, sh, tangent=False):
        """The state of ``qtr`` with the strength loss at the share ``sh`` of the PU column; ``base``: the state
        without more loss."""
        C = self.C
        q, dep, ch, Kt = base
        ch = dict(ch)
        c2, c3, dc, dbA, dbM = self._loss(sh)
        ell = self._ell(self.plastic(C["ep"] + dep, q), c2, c3)
        if not C["lost"] and ell < 1.0:
            ch.update(ell=ell, dc=dc)
            return q, dep, ch, Kt
        lam = C["lamC"] if C["lost"] else max(self.gauge(q, C["S"]), 1.0)

        def sizes(d):
            return max(lam + (dbA - lam) * d, self.FLOOR), max(lam + (dbM - lam) * d, self.FLOOR)

        def at(d):
            r = self._surface_return(qtr, kd, sizes(d), True)
            e = self._ell(self.plastic(C["ep"] + r[1], r[0]), c2, c3)
            return min(max((e - 1.0) / max(dc - 1.0, 1e-9), 0.0), 1.0) - d, r, e
        d0 = d = C["drop"]
        g0, r, e = at(d0)
        if g0 > 0.0:
            lo, hi, ghi = d0, 1.0, 0.0
            for k in range(1, 9):  # (the first root: a loss steeper than the member would give more than one)
                v = d0 + (1.0 - d0) * k / 8.0
                gv = at(v)[0]
                if gv <= 0.0:
                    hi, ghi = v, gv
                    break
                lo = v
            d = hi if ghi == 0.0 else brentq(lambda v: at(v)[0], lo, hi, xtol=1e-15, rtol=8.9e-16, maxiter=200)
            _g, r, e = at(d)
        q, dep, ch2, Kt = r
        ch2 = dict({"alpha": np.zeros(3)}, **ch2)
        ch2.update(lost=True, lamC=lam, S=sizes(d), drop=d, ell=e, dc=dc)
        if "yield" in ch:
            ch2["yield"] = ch["yield"]
        if tangent and d0 < d < 1.0 and dc > 1.0:
            # dq = Kt dx + v dd, dd = w . dep, dep = dx - dq / kd (kd: this metric)
            h = 1e-6 * (1.0 if d < 0.5 else -1.0)
            v = (self._surface_return(qtr, kd, sizes(d + h), True)[0] - q) / h
            ep = self.plastic(C["ep"] + dep, q)
            w = np.array([0.0, ep[1] / (c2 * self.dsf["M2"]) ** 2, ep[2] / (c3 * self.dsf["M3"]) ** 2]) / (e * (dc - 1.0))
            wk = w * (1.0 / np.asarray(kd, float) - (1.0 / C["kd"] - 1.0 / self.kh))
            den = 1.0 + float(wk @ v)
            if abs(den) > 1e-6:
                Kt = Kt + np.outer(v, w - Kt.T @ wk) / den
        return q, dep, ch2, Kt

    def _surface_return(self, qtr, kd, sizes=None, lost=False):
        """The return from the trial forces ``qtr`` in the metric kd^-1: (q, plastic deformation increment, state
        changes, tangent dq / d(kd^-1 qtr)); ``sizes``: the surface at these strength sizes (``lost``: elastic -
        perfectly plastic about the origin)."""
        C = self.C
        if lost:
            C = dict(C, S=sizes, lost=True, alpha=np.zeros(3))
        S = (self.FLOOR, self.FLOOR) if C["failed"] else C["S"]
        u = 1.0 if C["lost"] else self.u
        alpha = C["alpha"]
        q, Kt, plastic = self.project(qtr - alpha, kd, S)
        if not plastic:
            return np.array(qtr, float), np.zeros(3), {}, Kt
        q = q + alpha
        if u > 1.0:
            # Y moves inside U: the back force by Mroz toward the conjugate point on U; the plastic deformation and
            # the back force depend on each other - iterated to a fixed point
            F = np.array([self.sf["Pc"] * S[0], self.sf["M2"] * S[1], self.sf["M3"] * S[1]])
            a, om, dl = C["alpha"].copy(), 1.0, None
            for it in range(400):
                dep = (qtr - q) / kd
                dU = self._dU(dep)
                h = (u - 1.0) * F / dU
                if q[0] >= 0:
                    h[0] = (u - 1.0) * self.sf["Pt"] * S[0] / dU[0]
                # (Mroz: along u (q - alpha) - q = alpha* - alpha, alpha* = (u - 1)(q - alpha) the back force with Y
                # touching U at the conjugate point; the move from the committed back force is at most to alpha*)
                mu = ((u - 1.0) * (q - a) - C["alpha"]) / self.ref
                mun = float(np.linalg.norm(mu))
                a_new = C["alpha"] + (min(float(np.linalg.norm(h * dep / self.ref)) / mun, 1.0) * mu * self.ref
                                      if mun > 1e-12 else 0.0)
                d = a_new - a
                e = float(np.max(np.abs(d / self.ref)))
                if e <= 1e-11:
                    break
                if dl is not None and e > 0.9 * dl:
                    om = max(0.5 * om, 0.02)
                dl = e
                a = a + om * d
                q, Kt, _pl = self.project(qtr - a, kd, S)
                q = q + a
            else:
                raise ElementNonConvergence(f"hinge {self.name}: the moving yield surface did not settle")
            alpha = a
            if self.f(q, S, u) > 1e-9:
                q, Kt, _pl = self.project(qtr, kd, S, u)
                alpha = q - q / u
        ch = {"alpha": np.array(alpha, float)}
        if C["yield"] is None:
            ch["yield"] = {"theta": math.degrees(math.atan2(q[2], q[1])) % 360.0 if (q[1] or q[2]) else 90.0}
        return q, (qtr - q) / kd, ch, Kt

    def set_trial(self, x):
        C = self.C
        x = np.asarray(x, float)
        kd = C["kd"]
        qtr = kd * (x - C["ep"])
        q, dep, ch, Kt = self._return(qtr, kd)
        self.T = dict(C, x=x, q=q, ep=C["ep"] + dep, **ch)
        if not ch:
            return q, np.diag(kd)
        return q, Kt + 1e-6 * np.diag(kd)  # (a floor: the solvers keep a tiny stiffness at a mechanism)

    def commit(self):
        T = dict(self.T)
        p = self.par
        ep = self.plastic(T["ep"], T["q"])
        dsf = self.dsf
        dep = np.abs(ep)
        T["dpmax"] = np.maximum(self.C["dpmax"], dep)
        ellE = math.hypot(ep[1] / (p["e2"] * dsf["M2"]), ep[2] / (p["e3"] * dsf["M3"]))
        if ellE >= 1.0 or ep[0] >= p["eT"] * dsf["Pt"] or ep[0] <= -p["eC"] * dsf["Pc"]:
            T["failed"] = True
        # energy degradation: the unloading stiffness of the hinge
        T["dm"] = max(self.C["dm"], max(dep[1] / dsf["M2"], dep[2] / dsf["M3"]))
        if p["cyclic"] != "none":
            # (22 Dec 2026, Codex P2-9) each bending axis against its own points; the smaller factor of the two
            e = min(float(np.interp(T["dpmax"][i] / dsf[ax], d, p["cyc_f"]))
                    for i, ax, d in ((1, "M2", self._cyc_defs("2")), (2, "M3", self._cyc_defs("3"))))
            kd = np.array(self.kh, float)
            if e < 1.0:
                F = np.array([self.sf["Pc"], self.sf["M2"], self.sf["M3"]])
                for i in range(3):
                    if T["dpmax"][i] > 0:
                        kd[i] = min(kd[i], F[i] / ((1.0 - e) * T["dpmax"][i]))
            self._unload(T, kd)
        self.C = T
        self.T = dict(T)
        r = self.rotation()[0]
        self.max_def, self.min_def = max(self.max_def, r), min(self.min_def, r)
        self._note_worst()

    def _cyc_defs(self, axis: str):
        """The bending deformations / SF of points B, 1, 2, 3, E of the energy degradation about ``axis`` (never
        decreasing: the interpolation needs them in order)."""
        p = self.par
        if p["cyclic"] == "bucde":
            c = p["c" + axis]
            d = [0.0, p["u" + axis], c, c * p["dc"], p["e" + axis]]
        elif len(p.get("cyc_defs" + axis) or []) == 5:
            d = list(p["cyc_defs" + axis])
        else:  # (one list for both axes: files before 22 Dec 2026)
            d = [0.0] + list(p["cyc_defs"][1:4]) + [p["e3"]]
        return np.maximum.accumulate(np.asarray(d, float))

    @property
    def initial_k(self):
        return np.diag(self.kh)

    def capacities(self, T=None):
        """(IO, LS, CP) / SF of bending axis 3 now: independent - the typed ones; dependent (22 Dec 2026, Codex
        E4; ETABS 21 Help, Deformation Capacity forms) - interpolated linearly between the columns at the upper
        and lower axial forces PU, PL (compression +, N) and for concrete also between VU, VL (the member's end
        shear, its resultant) - in V at PU and at PL, then in P - and held at the end columns outside them (as
        ASCE 41's tables: linear interpolation between the values listed).  ``par["cap_dep"]``: steel [at PU, at
        PL], concrete [PU-VU, PU-VL, PL-VU, PL-VL], each (IO, LS, CP)."""
        p = self.par
        if p.get("cap") != "dependent" or not p.get("cap_dep"):
            return (p["io"], p["ls"], p["cp"])
        cols = [np.asarray(c, float) for c in p["cap_dep"]]
        tp, _z, tv, _zv = self.capacity_place(T)
        if tv is not None:
            up = cols[1] + tv * (cols[0] - cols[1])
            lo = cols[3] + tv * (cols[2] - cols[3])
        else:
            up, lo = cols[0], cols[1]
        return tuple(float(v) for v in lo + tp * (up - lo))

    def axial_ratio(self, T=None) -> float:
        """The axial force / the axial strength on its side now (committed strengths)."""
        T = self.C if T is None else T
        S = (self.FLOOR, self.FLOOR) if T["failed"] else T["S"]
        P = float(T["q"][0])
        return abs(P) / ((self.sf["Pt"] if P >= 0 else self.sf["Pc"]) * S[0])

    def capacity_place(self, T=None):
        """(share of the PU column, zone of P, share of the VU columns, zone of V) of the dependent capacities now;
        the zone: "below" / "between" / "above" the two forces of the table; V's None for steel."""
        p = self.par
        T = self.C if T is None else T
        tiny = 1e-9 * self.sf["Pc"]
        hi, lo = float(p.get("PUf", 0.0)), float(p.get("PLf", 0.0))
        P = -float(T["q"][0])
        tp, zp = table_share(P, lo, hi, self.eq_tol, tiny)
        if self.kind != "concrete" or len(p.get("cap_dep") or []) < 4:
            return tp, zp, None, None
        hv, lv = float(p.get("VUf", 0.0)), float(p.get("VLf", 0.0))
        tv, zv = table_share(abs(float(getattr(self, "V", 0.0))), lv, hv, self.eq_tol, tiny)
        return tp, zp, tv, zv

    def state_and_performance(self):
        T = self.C
        if T["failed"]:
            state = ">E"
        elif not np.any(np.abs(T["ep"]) > 1e-15):
            state = "A to B"
        elif T["lost"]:
            state = "C to D" if T["drop"] < 1.0 else "D to E"
        else:
            state = "B to C"
        d = self.demand(T)
        io, ls, cp = d["caps"]
        r = d["norm"]
        return state, "<IO" if r <= io else "IO to LS" if r <= ls else "LS to CP" if r <= cp else ">CP"

    def demand(self, T=None):
        """What the performance level is judged by, now: ``norm`` the plastic rotation / SF - sqrt((R2p / (ratio
        SF2))^2 + (R3p / SF3)^2), against ``caps`` (IO, LS, CP) / SF at the present P (and V); ``zone_p``, ``zone_v``
        the place in the dependent table ("" for independent capacities), ``share_p``, ``share_v`` the share of the
        upper column."""
        T = self.C if T is None else T
        p = self.par
        ep = self.plastic(T["ep"], T["q"], T["kd"])
        r2, r3 = abs(float(ep[1])), abs(float(ep[2]))
        q2 = p["ratio2"] * self.dsf["M2"]
        # (axis 2 with a capacity ratio of 0: any plastic rotation is past it)
        norm = math.hypot(r2 / q2 if q2 > 0 else (math.inf if r2 > 1e-12 else 0.0), r3 / self.dsf["M3"])
        dep = p.get("cap") == "dependent" and bool(p.get("cap_dep"))
        tp, zp, tv, zv = self.capacity_place(T) if dep else (None, "", None, "")
        return {"norm": norm, "caps": self.capacities(T), "share_p": tp, "zone_p": zp, "share_v": tv,
                "zone_v": zv or ""}
