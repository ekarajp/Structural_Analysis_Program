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
from typing import List, Optional, Sequence, Tuple

import numpy as np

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
        raw = np.asarray(points_si, float).reshape(-1, 3)
        self.pushed_in = [tuple(float(v) for v in raw[i]) for i in range(len(raw))
                          if float(np.max(self.A @ pts[i, idx] / self.b)) < 1.0 - 1e-9]

    def gauge(self, z: np.ndarray) -> float:
        return float(np.max(self.A @ z / self.b))

    def radius(self, direction: np.ndarray) -> float:
        """Distance (normalised) from the origin to the surface along ``direction``."""
        g = self.gauge(direction)
        return 1.0 / g if g > 0 else math.inf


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


def aci_points(model, frame: str, factors=(1.0, 1.0), n_theta: int = 36, n_c: int = 30):
    """(points (P tension +, M2, M3) in N, N m; reference) of the nominal interaction surface (phi 1) of a
    concrete member's section and bars (design.interaction: ACI 318's rectangular block, eps_cu 0.003),
    f'c and fy times ``factors``; the pure compression Po and tension (bars yielding) points added.
    ValueError when the member has no section with bars."""
    import copy
    from ...design.interaction import NotSupported, column_section, interaction_surface
    try:
        cs = copy.deepcopy(column_section(model, frame))
    except NotSupported as exc:
        raise ValueError(str(exc)) from None
    cs.fc *= float(factors[0])
    cs.fy *= float(factors[1])
    isf = interaction_surface(cs, n_theta=n_theta, n_c=n_c)
    pts = [(-float(p), float(m2), float(m3)) for p, m2, m3 in zip(isf.P.ravel(), isf.M2.ravel(), isf.M3.ravel())]
    pts += [(-float(isf.Po), 0.0, 0.0), (-float(isf.Pt), 0.0, 0.0)]
    ref = (float(isf.Po), float(np.abs(isf.M2).max()) or 1.0, float(np.abs(isf.M3).max()) or 1.0)
    return pts, ref


# ------------------------------------------------------------------ curves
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


class CoupledHinge:
    """An interacting hinge in an ElasticHingeFrame: components ``dims`` (subset of P, M2, M3) at ``end``.

    Rigid-plastic in series with the member (elastic stiffness ``kh`` per component - a large multiple of the
    member's own); yield on ``surface`` scaled by s (P too when ``axial_hardening``, else only M2, M3: the axial
    behaviour elastic-perfectly plastic); flow normal to the surface (closest point in the metric of kh).
    s from the curve interpolated at first yield (``curves``): plastic work W = My1 x (area under the curve up
    to r) -> r -> s = F(r); past the last point the residual ``residual`` x the last value (``drop_after_e``)
    or the last value."""

    # basic DOF (index, sign) of each component at each end (as FrameHinge._INDEX)
    _ROWS = {("P", "I"): (0, 1.0), ("P", "J"): (0, 1.0), ("M3", "I"): (1, -1.0), ("M3", "J"): (2, 1.0),
             ("M2", "I"): (3, 1.0), ("M2", "J"): (4, -1.0)}
    FLOOR = 0.02

    def __init__(self, dims: Sequence[str], end: str, surface: Surface, curves: Sequence[dict], kh: Sequence[float],
                 name: str = "", axial_hardening: bool = True, residual: float = 0.0, fixed_angle: Optional[float] = None,
                 label: str = "", drop_after_e: bool = True):
        self.dims = tuple(dims)
        self.dof = label or "-".join(self.dims)
        self.end = end.upper()
        self.name = name
        self.surface = surface
        self.curves = list(curves)
        self.kh = np.asarray(kh, float)
        self.axial_hardening = axial_hardening
        self.residual = residual
        self.drop_after_e = drop_after_e
        self.fixed_angle = fixed_angle
        self.rows = [self._ROWS[(c, self.end)] for c in self.dims]
        self.ref = surface.ref[[COMP.index(c) for c in self.dims]]
        self.n = len(self.dims)
        self.C = {"ep": np.zeros(self.n), "W": 0.0, "yield": None, "x": np.zeros(self.n), "q": np.zeros(self.n),
                  "s": 1.0}
        self.T = dict(self.C)
        self.max_def = self.min_def = 0.0

    # ---- the curve after first yield
    def _first_yield(self, q):
        P = float(q[self.dims.index("P")]) if "P" in self.dims else 0.0
        m2 = float(q[self.dims.index("M2")]) if "M2" in self.dims else 0.0
        m3 = float(q[self.dims.index("M3")]) if "M3" in self.dims else 0.0
        th = self.fixed_angle if self.fixed_angle is not None else math.degrees(math.atan2(m3, m2)) % 360.0
        pts, acc = interp_curve(self.curves, P, th)
        c, s_ = math.cos(math.radians(th)), math.sin(math.radians(th))
        My = abs(m2 * c + m3 * s_)
        if My <= 1e-9 * float(np.max(np.abs(self.ref))):
            # axial yield with no moment: the work measured with the axial force, normalised as the moments
            My = abs(P) * float(self.surface.ref[2] / self.surface.ref[0])
        return {"theta": th, "pts": pts, "acc": acc, "My": max(My, 1e-30), "P": P}

    def _s_of_W(self, y, W):
        pts = y["pts"]
        r = pts[:, 0] - pts[0, 0]
        F = pts[:, 1]
        e = W / y["My"]
        acc = 0.0
        for k in range(1, len(r)):
            dr_tot = r[k] - r[k - 1]
            de = 0.5 * (F[k - 1] + F[k]) * dr_tot
            if e > acc + de:
                acc += de
                continue
            if dr_tot <= 0:  # (a vertical drop: the lower value from here on)
                acc += de
                continue
            # within this segment: 0.5 (F0 + F(t)) t = e - acc with F linear in t
            kk = (F[k] - F[k - 1]) / dr_tot
            rem = e - acc
            if abs(kk) < 1e-14:
                t = rem / max(F[k - 1], 1e-30)
            else:
                t = (-F[k - 1] + math.sqrt(max(F[k - 1] ** 2 + 2.0 * kk * rem, 0.0))) / kk
            return max(F[k - 1] + kk * t, self.FLOOR)
        return max((self.residual if self.drop_after_e else 1.0) * F[-1], self.FLOOR)

    def _G(self, s):
        """Constraint rows in hinge-force space at size s: G q <= b."""
        sd = self.surface.dims
        if any(c not in sd for c in self.dims):
            raise ValueError(f"hinge {self.name}: its interaction surface has no {', '.join(self.dims)} components")
        A = self.surface.A[:, [sd.index(c) for c in self.dims]]  # (a section of the surface: the others 0)
        scale = np.array([(1.0 / s if (c != "P" or self.axial_hardening) else 1.0) for c in self.dims])
        return A * (scale / self.ref)[None, :], self.surface.b

    def _project(self, qtr, s):
        G, b = self._G(s)
        Kh = self.kh
        active: List[int] = []
        q = qtr.copy()
        lam = np.zeros(0)
        for _ in range(4 * len(b) + 10):
            viol = G @ q - b
            j = int(np.argmax(viol))
            tol = 1e-12 * max(1.0, float(np.abs(b).max()))
            if viol[j] <= tol:
                if lam.size and np.any(lam < 0):
                    active.pop(int(np.argmin(lam)))
                else:
                    break
            elif j not in active:
                active.append(j)
                if len(active) > self.n:
                    active.pop(0)
            else:
                break
            Ga = G[active]
            M = Ga @ (Kh[:, None] * Ga.T)
            try:
                lam = np.linalg.solve(M, Ga @ qtr - b[active])
            except np.linalg.LinAlgError:
                lam = np.linalg.lstsq(M, Ga @ qtr - b[active], rcond=None)[0]
            q = qtr - Kh * (Ga.T @ lam)
        Ga = G[active] if active else np.zeros((0, self.n))
        if active:
            M = Ga @ (Kh[:, None] * Ga.T)
            KG = Kh[:, None] * Ga.T
            try:
                Kt = np.diag(Kh) - KG @ np.linalg.solve(M, KG.T)
            except np.linalg.LinAlgError:
                Kt = np.diag(Kh) * 1e-6
        else:
            Kt = np.diag(Kh)
        return q, Kt, bool(active)

    def set_trial(self, x):
        C = self.C
        x = np.asarray(x, float)
        qtr = self.kh * (x - C["ep"])
        y = C["yield"]
        s = C["s"]
        q, Kt, plastic = self._project(qtr, s)
        W = C["W"]
        if plastic and y is None:
            y = self._first_yield(q)
        if plastic:
            # the work from where the path met the surface: the committed forces carried out to it when inside
            G0, b0 = self._G(C["s"])
            g0 = float(np.max(G0 @ C["q"] / b0))
            q0 = C["q"] / g0 if 0.0 < g0 < 1.0 else C["q"]
            for _ in range(30):
                dep = (qtr - q) / self.kh
                W_new = C["W"] + float(np.dot(0.5 * (q + q0), dep))
                s_new = self._s_of_W(y, max(W_new, 0.0))
                if abs(s_new - s) <= 1e-12 * max(1.0, s):
                    W = W_new
                    break
                s = s_new
                q, Kt, plastic = self._project(qtr, s)
                W = W_new
        ep = C["ep"] + (qtr - q) / self.kh
        Kt = Kt + 1e-6 * np.diag(self.kh)  # (a floor: the solvers keep a tiny stiffness at a mechanism)
        self.T = {"ep": ep, "W": W, "yield": y, "x": x, "q": q, "s": s}
        return q, Kt

    def commit(self):
        self.C = dict(self.T)
        r = self.rotation()[0]
        self.max_def, self.min_def = max(self.max_def, r), min(self.min_def, r)

    def revert(self):
        self.T = dict(self.C)

    def reset(self):
        self.C = {"ep": np.zeros(self.n), "W": 0.0, "yield": None, "x": np.zeros(self.n), "q": np.zeros(self.n),
                  "s": 1.0}
        self.T = dict(self.C)
        self.max_def = self.min_def = 0.0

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
        return proj(T["x"]), proj(T["ep"]), proj(T["q"])

    def state_and_performance(self):
        T = self.T
        R, Rp, M = self.rotation(T)
        y = T["yield"]
        if y is None:
            return "A to B", ""
        pts = y["pts"]
        r = abs(Rp)
        names = ("B", "C", "D", "E")
        state = ">E"
        for k in range(1, min(len(pts), 4)):
            if r <= pts[k, 0] - pts[0, 0]:
                state = f"{names[k - 1]} to {names[k]}"
                break
        perf = ""
        if y["acc"] is not None:
            io, ls, cp = (float(v) for v in y["acc"])
            perf = "<IO" if r <= io else "IO to LS" if r <= ls else "LS to CP" if r <= cp else ">CP"
        return state, perf
