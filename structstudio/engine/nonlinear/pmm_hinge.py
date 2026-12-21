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


def qp_project(qtr, Kh, G, b, n_max):
    """Closest point to ``qtr`` in the metric Kh^-1 on {q : G q <= b} (active set) and the consistent tangent
    Kh - Kh Ga^T (Ga Kh Ga^T)^-1 Ga Kh; (q, tangent, plastic?)."""
    active: List[int] = []
    q = qtr.copy()
    lam = np.zeros(0)
    tol = 1e-12 * max(1.0, float(np.abs(b).max()))
    for _ in range(4 * len(b) + 10):
        viol = G @ q - b
        j = int(np.argmax(viol))
        if viol[j] <= tol:
            if lam.size and np.any(lam < 0):
                active.pop(int(np.argmin(lam)))
            else:
                break
        elif j not in active:
            active.append(j)
            if len(active) > n_max:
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
    if active:
        Ga = G[active]
        M = Ga @ (Kh[:, None] * Ga.T)
        KG = Kh[:, None] * Ga.T
        try:
            Kt = np.diag(Kh) - KG @ np.linalg.solve(M, KG.T)
        except np.linalg.LinAlgError:
            Kt = np.diag(Kh) * 1e-6
    else:
        Kt = np.diag(Kh)
    return q, Kt, bool(active)


def qp_project_ldp(qtr, Kh, G, b, n_max=3):
    """The closest point of the polytope G q <= b to qtr in the Kh^-1 metric, exact: Lawson & Hanson's least
    distance programming by non-negative least squares (Solving Least Squares Problems, 1974, ch. 23) - robust
    with many facets (a finely sampled surface).  (q, tangent, plastic?)."""
    from scipy.optimize import nnls
    r0 = G @ qtr - b
    if float(np.max(r0)) <= 1e-12 * float(np.max(np.abs(b))):
        return qtr.copy(), np.diag(Kh), False
    sk = np.sqrt(Kh)
    E = -G * sk[None, :]                      # E z >= f with q = qtr + sqrt(Kh) z
    f = r0
    sc = float(np.max(np.abs(f))) or 1.0
    A = np.vstack([E.T, f[None, :] / sc])     # (n + 1) x m
    rhs = np.zeros(A.shape[0])
    rhs[-1] = 1.0
    u, _ = nnls(A, rhs, maxiter=50 * A.shape[1])
    res = A @ u - rhs
    if abs(res[-1]) < 1e-14:
        raise ValueError("an empty yield surface")
    z = -res[:-1] / res[-1] * sc
    q = qtr + sk * z
    act = np.flatnonzero(u > 1e-12 * max(float(u.max()), 1e-300))
    act = act[np.argsort(-u[act])][:n_max]
    Ga = G[act]
    KG = Kh[:, None] * Ga.T
    M = Ga @ KG
    try:
        Kt = np.diag(Kh) - KG @ np.linalg.pinv(M, rcond=1e-10) @ KG.T
    except np.linalg.LinAlgError:
        Kt = np.diag(Kh) * 1e-6
    return q, Kt, True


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


def _illinois(f, a, b, fa=None, fb=None, tol=1e-13, n=100):
    """A root of f in [a, b] (f(a), f(b) of opposite signs) by the Illinois (modified regula falsi) method."""
    fa = f(a) if fa is None else fa
    fb = f(b) if fb is None else fb
    if fa == 0:
        return a
    if fb == 0:
        return b
    side = 0
    c = b
    for _ in range(n):
        c = (a * fb - b * fa) / (fb - fa) if fb != fa else 0.5 * (a + b)
        fc = f(c)
        if fc == 0 or abs(b - a) <= tol * max(abs(a), abs(b), 1e-300):
            return c
        if fc * fb > 0:
            b, fb = c, fc
            if side == -1:
                fa *= 0.5
            side = -1
        else:
            a, fa = b, fb
            b, fb = c, fc
            if side == 1:
                fb *= 0.5
            side = 1
    return c


# ====================================================================== parametric P-M2-M3
PARAM_DEFAULTS = {
    # (ETABS 21 Help, Yield Surface Shape for Parametric P-M2-M3 Hinge form: the defaults it states)
    "aT2": 2.0, "aC2": 2.0, "aT3": 2.0, "aC3": 2.0, "beta": 1.1, "gamma": 1.4,
    # (not stated there - ours, to check against ETABS (Codex C5))
    "curve": "epp", "u": 1.1, "loss": "none", "pb": 0.4,
    "dB_axial": 0.2, "dB_bend": 0.2, "dB_axial_L": 0.2, "dB_bend_L": 0.2, "PU": 0.5, "PL": 0.1,
    "uT": 10.0, "uC": 10.0, "u2": 10.0, "u3": 10.0, "c2": 10.0, "c3": 10.0, "c2L": 10.0, "c3L": 10.0,
    "eT": 20.0, "eC": 20.0, "e2": 20.0, "e3": 20.0, "dc": 1.5, "dcL": 1.5,
    "cyclic": "none", "cyc_defs": [0.0, 2.0, 4.0, 8.0, 20.0], "cyc_f": [1.0, 1.0, 1.0, 1.0, 1.0],
    "cap": "independent", "io": 1.0, "ls": 6.0, "cp": 8.0, "ratio2": 1.0,
}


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
        # the surface the analysis uses: the formula's points (41 axial levels x 48 angles) as a convex polytope
        # in forces - within 0.3 % of the formula's radius (checked on 2000 directions)
        pts = [tuple(self._q(np.array(z))) for z in self.sample()]
        self.poly = Surface(pts, tuple(self.ref), COMP, "parametric")
        self.reset()

    def sample(self, nP: int = 41, nA: int = 48):
        """Points of the unit yield surface in normalised (P, M2, M3)."""
        p = self.par
        out = []
        pb = -p["pb"]
        if self.kind == "concrete":
            k = np.linspace(0, np.pi / 2, nP // 2 + 1)
            zs = np.concatenate([(pb - (1.0 + pb) * (1 - np.cos(k)))[::-1][:-1], pb + (1.0 - pb) * (1 - np.cos(k))])
        else:
            zs = -np.cos(np.linspace(0, np.pi, nP))
        for P in zs:
            if self.kind == "concrete":
                w = (P - pb) / (1.0 - pb) if P >= pb else (pb - P) / (pb + 1.0)
                side = "T" if P >= pb else "C"
            else:
                w, side = abs(P), ("T" if P >= 0 else "C")
            if w >= 1.0 - 1e-12:
                out.append((float(P), 0.0, 0.0))
                continue
            m2y = (1.0 - w ** p[f"a{side}2"]) ** (1.0 / p["beta"])
            m3y = (1.0 - w ** p[f"a{side}3"]) ** (1.0 / p["beta"])
            for ph in np.linspace(0.0, 2 * math.pi, nA, endpoint=False):
                c, sn = math.cos(ph), math.sin(ph)
                out.append((float(P), m2y * math.copysign(abs(c) ** (2.0 / p["gamma"]), c),
                            m3y * math.copysign(abs(sn) ** (2.0 / p["gamma"]), sn)))
        return out

    def _G(self, S):
        """Constraint rows on the forces at strength sizes S = (axial, bending): G q <= b."""
        sv = np.array([S[0], S[1], S[1]])
        return self.poly.A / (self.ref * sv)[None, :], self.poly.b

    def gq(self, q, S=(1.0, 1.0), alpha=None):
        """The polytope's gauge of q (about alpha) at sizes S."""
        G, b = self._G(S)
        qq = q if alpha is None else q - alpha
        return float(np.max(G @ qq / b))

    # ---- the surface
    def _z(self, q):
        P = float(q[0])
        return np.array([P / (self.sf["Pt"] if P >= 0 else self.sf["Pc"]), q[1] / self.sf["M2"], q[2] / self.sf["M3"]])

    def _q(self, z):
        p = float(z[0])
        return np.array([p * (self.sf["Pt"] if p >= 0 else self.sf["Pc"]), z[1] * self.sf["M2"], z[2] * self.sf["M3"]])

    def _inside(self, z):
        """F(z) (1 on the unit surface; inf past the axial capacity)."""
        p = self.par
        P = float(z[0])
        if self.kind == "concrete":
            pb = -p["pb"]  # (the balance point in normalised P: compression -)
            w = (P - pb) / (1.0 - pb) if P >= pb else (pb - P) / (pb + 1.0)
            side = "T" if P >= pb else "C"
        else:
            w, side = abs(P), ("T" if P >= 0 else "C")
        if w >= 1.0:
            return math.inf if (z[1] or z[2]) or w > 1.0 else 1.0
        m2y = (1.0 - w ** p[f"a{side}2"]) ** (1.0 / p["beta"])
        m3y = (1.0 - w ** p[f"a{side}3"]) ** (1.0 / p["beta"])
        f = (abs(z[1]) / m2y) ** p["gamma"] + (abs(z[2]) / m3y) ** p["gamma"]
        if z[1] == 0 and z[2] == 0:
            return w  # (on the axis: w itself measures it)
        return f

    def gauge(self, z):
        """g(z): z / g on the unit surface (radially from the origin)."""
        z = np.asarray(z, float)
        if not np.any(z):
            return 0.0
        nz = float(np.linalg.norm(z))
        last = getattr(self, "_gcache", None)
        if last is not None and float(np.dot(last[0], z)) > 0.999 * nz:
            # (warm start: a direction close to the last one - a narrow bracket around its root)
            t0 = last[1] / nz
            a, b = 0.995 * t0, 1.005 * t0
            fa, fb = self._inside(a * z) - 1.0, self._inside(b * z) - 1.0
            if fa < 0 < fb and math.isfinite(fb):
                t = _illinois(lambda tt: self._inside(tt * z) - 1.0, a, b, fa, fb, 1e-12)
                self._gcache = (z / nz, t * nz)
                return 1.0 / t
        lo, hi = 0.0, 1.0
        while self._inside(hi * z) < 1.0:
            lo, hi = hi, hi * 2.0
            if hi > 1e12:
                return 0.0
        fhi = self._inside(hi * z)
        if not math.isfinite(fhi):  # (past the axial capacity: halve into the finite part first)
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                fm = self._inside(mid * z)
                if fm < 1.0:
                    lo = mid
                elif math.isfinite(fm):
                    hi, fhi = mid, fm
                    break
                else:
                    hi = mid
            if not math.isfinite(fhi):
                return 1.0 / hi
        t = _illinois(lambda tt: self._inside(tt * z) - 1.0, lo, hi, self._inside(lo * z) - 1.0, fhi - 1.0, 1e-12)
        self._gcache = (z / nz, t * nz)
        return 1.0 / t

    def _normal(self, z):
        h = 1e-6 * max(1.0, float(np.abs(z).max()))
        n = np.zeros(3)
        for i in range(3):
            e = np.zeros(3)
            e[i] = h
            n[i] = (self.gauge(z + e) - self.gauge(z - e)) / (2 * h)
        nn = np.linalg.norm(n)
        return n / nn if nn > 0 else np.array([0.0, 0.0, 1.0])

    EPS = 1e-3  # (|x| rounded at 0 as x^2 / sqrt(x^2 + eps^2): within eps^2 / 2 of |x| away from 0)

    @staticmethod
    def _sabs(x, e):
        r2 = x * x + e * e
        r = math.sqrt(r2)
        return x * x / r, x * (x * x + 2 * e * e) / (r2 * r)

    def _wz(self, z0):
        """(w, dw / dz0, side) of the normalised axial force z0, smoothed at the centre of the axial range."""
        e = self.EPS
        if self.kind == "concrete":
            pb = -self.par["pb"]
            d = z0 - pb
            sc = (1.0 - pb) if d >= 0 else (pb + 1.0)
            a, da = self._sabs(d, e)
            return a / sc, da / sc, ("T" if d >= 0 else "C")
        a, da = self._sabs(z0, e)
        return a, da, ("T" if z0 >= 0 else "C")

    def fz(self, z):
        """(f, grad f) of the formula's surface in normalised z (f 0 on it, < 0 inside); None at or past the
        axial capacity."""
        p, e = self.par, self.EPS
        w, dw, side = self._wz(float(z[0]))
        if w >= 1.0 - 1e-9:
            return None
        g, be = p["gamma"], p["beta"]
        f, grad = -1.0, np.zeros(3)
        for i, ax in ((1, "2"), (2, "3")):
            a = p[f"a{side}{ax}"]
            base = 1.0 - w ** a
            m = base ** (1.0 / be)
            dm = (1.0 / be) * base ** (1.0 / be - 1.0) * (-a * w ** (a - 1.0)) if w > 0 else 0.0
            sv, ds = self._sabs(float(z[i]), e)
            A = sv / m
            if A <= 0.0:
                continue
            f += A ** g
            grad[i] = g * A ** (g - 1.0) * ds / m
            grad[0] += g * A ** (g - 1.0) * (-sv / (m * m)) * dm * dw
        return f, grad

    def _D(self, q, S, scale):
        """d z / d q (diagonal) at q, sizes S, the surface scaled by ``scale``."""
        Pr = self.sf["Pt"] if q[0] >= 0 else self.sf["Pc"]
        return np.array([1.0 / (Pr * S[0]), 1.0 / (self.sf["M2"] * S[1]), 1.0 / (self.sf["M3"] * S[1])]) / scale

    def project(self, t, kd, S, scale=1.0):
        """The closest point (Kh^-1 metric) of the formula's surface (sizes S, times ``scale``) to the trial t
        (relative to the surface's centre): the sampled polytope's point refined by Newton on the closest-point
        equations (Simo & Hughes 1998, 3.6) with the formula's gradient and curvature.  (q, tangent, plastic?)."""
        D = self._D(t, S, scale)
        fz = self.fz(D * t)
        if fz is not None and fz[0] <= 0.0:
            return t.copy(), np.diag(kd), False
        G, b = self._G(S)
        q0, Kt0, pl = qp_project_ldp(t, kd, G, scale * b, 3)
        if not pl:  # (outside the formula, inside the polytope: on the polytope's side of the 0.3 %)
            q0 = t.copy()
        q = q0.copy()
        Ki = 1.0 / kd
        lam = None
        for _ in range(25):
            D = self._D(q, S, scale)
            r = self.fz(D * q)
            if r is None:
                break
            f, gz = r
            n = D * gz
            if lam is None:
                lam = max(float(n @ (Ki * (t - q))) / float(n @ n), 0.0)
            # the curvature: central differences of the gradient (in z)
            z = D * q
            Hz = np.zeros((3, 3))
            ok = True
            for i in range(3):
                h = 1e-6 * max(1.0, abs(z[i]))
                zp, zm = z.copy(), z.copy()
                zp[i] += h
                zm[i] -= h
                rp, rm = self.fz(zp), self.fz(zm)
                if rp is None or rm is None:
                    ok = False
                    break
                Hz[:, i] = (rp[1] - rm[1]) / (2 * h)
            if not ok:
                break
            Hz = 0.5 * (Hz + Hz.T)
            Hq = D[:, None] * Hz * D[None, :]
            R1 = Ki * (q - t) + lam * n
            if np.abs(R1).max() <= 1e-10 * float(np.abs(Ki * t).max()) and abs(f) <= 1e-11:
                A = np.linalg.inv(np.diag(Ki) + lam * Hq)
                An = A @ n
                return q, A - np.outer(An, An) / float(n @ An), True
            J = np.zeros((4, 4))
            J[:3, :3] = np.diag(Ki) + lam * Hq
            J[:3, 3] = n
            J[3, :3] = n
            try:
                d = np.linalg.solve(J, -np.concatenate([R1, [f]]))
            except np.linalg.LinAlgError:
                break
            q = q + d[:3]
            lam = lam + d[3]
        # (at the axial capacity or not converged: the polytope's point, with the flow-direction tangent)
        r = t - q0
        rr = float(r @ (r / kd))
        Kt = np.diag(kd) - np.outer(r, r) / rr if rr > 0.0 else Kt0
        return q0, Kt, True

    def _scaled(self, z, S):
        sP, sM = S
        return np.array([z[0] / sP, z[1] / sM, z[2] / sM])

    # ---- state
    def reset(self):
        self.C = {"ep": np.zeros(3), "W": 0.0, "yield": None, "x": np.zeros(3), "q": np.zeros(3), "s": 1.0,
                  "alpha": np.zeros(3), "S": (1.0, 1.0), "lost": False, "lamC": 1.0, "failed": False,
                  "kd": np.array(self.kh, float), "dpmax": np.zeros(3), "dm": 0.0, "ell": 0.0}
        self.T = dict(self.C)
        self.max_def = self.min_def = 0.0

    def _dU(self, ep_dir):
        p, d = self.par, self.dsf
        return np.array([(p["uT"] * d["Pt"]) if ep_dir[0] >= 0 else (p["uC"] * d["Pc"]), p["u2"] * d["M2"],
                         p["u3"] * d["M3"]])

    def set_trial(self, x):
        C = self.C
        x = np.asarray(x, float)
        kd = C["kd"]
        qtr = kd * (x - C["ep"])
        S = (self.FLOOR, self.FLOOR) if C["failed"] else C["S"]
        u = 1.0 if C["lost"] else self.u
        alpha = C["alpha"].copy()
        q_el, Kt, plastic = self.project(qtr - alpha, kd, S)
        if not plastic:
            self.T = dict(C, x=x, q=qtr, ep=C["ep"].copy(), alpha=alpha)
            return qtr, np.diag(kd)
        # Y: the closest point on the moving surface; the back force by Mroz toward the conjugate point on U
        F = np.array([self.sf["Pc"] * S[0], self.sf["M2"] * S[1], self.sf["M3"] * S[1]])
        q, Kt = qtr, np.diag(kd)
        for it in range(30):
            q_new, Kt, _pl = self.project(qtr - alpha, kd, S)
            q_new = q_new + alpha
            dep = (qtr - q_new) / kd
            if u > 1.0:
                dU = self._dU(dep)
                h = (u - 1.0) * F / dU
                if q_new[0] >= 0:
                    h[0] = (u - 1.0) * self.sf["Pt"] * S[0] / dU[0]
                mu = (u * (q_new - alpha) - q_new) / self.ref
                mun = float(np.linalg.norm(mu))
                # (the move is at most mu: the surface then touches U at the conjugate point - no overshoot, and no
                # direction from round-off once Y lies on U)
                a_new = C["alpha"] + (min(float(np.linalg.norm(h * dep / self.ref)), mun) * mu / mun * self.ref
                                      if mun > 1e-9 else 0.0)
            else:
                a_new = alpha
            done = it > 0 and np.allclose(q_new, q, rtol=1e-11, atol=1e-10 * float(np.max(np.abs(q_new)) or 1.0))
            q, alpha = q_new, a_new
            if done or u <= 1.0:
                break
        if u > 1.0:
            r = self.fz(self._D(q, S, u) * q)
            if r is None or r[0] > 1e-9:
                q, Kt, _pl = self.project(qtr, kd, S, u)
                alpha = q - q / u
        ep = C["ep"] + (qtr - q) / kd
        y = C["yield"] or {"theta": math.degrees(math.atan2(q[2], q[1])) % 360.0 if (q[1] or q[2]) else 90.0}
        self.T = dict(C, ep=ep, x=x, q=q, alpha=alpha, **{"yield": y})
        return q, Kt + 1e-6 * np.diag(kd)

    def commit(self):
        T = dict(self.T)
        p = self.par
        ep = T["ep"]
        dsf = self.dsf
        dep = np.abs(ep)
        T["dpmax"] = np.maximum(self.C["dpmax"], dep)
        # strength loss (bending deformations only)
        if p["loss"] != "none" and not T["failed"]:
            c2, c3, dc, dbA, dbM = p["c2"], p["c3"], p["dc"], p["dB_axial"], p["dB_bend"]
            if p["loss"] == "dependent":
                Pc_ratio = -float(T["q"][0]) / self.sf["Pc"]
                t = 0.0 if p["PU"] == p["PL"] else min(max((Pc_ratio - p["PL"]) / (p["PU"] - p["PL"]), 0.0), 1.0)
                c2 = p["c2L"] + t * (p["c2"] - p["c2L"])
                c3 = p["c3L"] + t * (p["c3"] - p["c3L"])
                dc = p["dcL"] + t * (p["dc"] - p["dcL"])
                dbA = p["dB_axial_L"] + t * (p["dB_axial"] - p["dB_axial_L"])
                dbM = p["dB_bend_L"] + t * (p["dB_bend"] - p["dB_bend_L"])
            ell = math.hypot(ep[1] / (c2 * dsf["M2"]), ep[2] / (c3 * dsf["M3"]))
            T["ell"] = ell
            if ell >= 1.0:
                if not T["lost"]:
                    T["lamC"] = max(self.gq(T["q"], T["S"]), 1.0)
                    T["lost"] = True
                    T["alpha"] = np.zeros(3)
                tt = min((ell - 1.0) / max(dc - 1.0, 1e-12), 1.0)
                lam = T["lamC"]
                T["S"] = (max(lam + (dbA - lam) * tt, self.FLOOR), max(lam + (dbM - lam) * tt, self.FLOOR))
        ellE = math.hypot(ep[1] / (p["e2"] * dsf["M2"]), ep[2] / (p["e3"] * dsf["M3"]))
        if ellE >= 1.0 or ep[0] >= p["eT"] * dsf["Pt"] or ep[0] <= -p["eC"] * dsf["Pc"]:
            T["failed"] = True
        # energy degradation: the unloading stiffness of the hinge
        T["dm"] = max(self.C["dm"], max(dep[1] / dsf["M2"], dep[2] / dsf["M3"]))
        if p["cyclic"] != "none":
            defs = self._cyc_defs()
            e = float(np.interp(T["dm"], defs, p["cyc_f"]))
            kd = np.array(self.kh, float)
            if e < 1.0:
                F = np.array([self.sf["Pc"], self.sf["M2"], self.sf["M3"]])
                for i in range(3):
                    if T["dpmax"][i] > 0:
                        kd[i] = min(kd[i], F[i] / ((1.0 - e) * T["dpmax"][i]))
            if not np.allclose(kd, T["kd"]):
                T["ep"] = T["x"] - T["q"] / kd  # (the same forces: the elastic part re-anchored)
                T["kd"] = kd
        self.C = T
        self.T = dict(T)
        r = self.rotation()[0]
        self.max_def, self.min_def = max(self.max_def, r), min(self.min_def, r)

    def _cyc_defs(self):
        p = self.par
        if p["cyclic"] == "bucde":
            return [0.0, p["u3"], p["c3"], p["c3"] * p["dc"], p["e3"]]
        return [0.0] + list(p["cyc_defs"][1:4]) + [p["e3"]]

    @property
    def initial_k(self):
        return np.diag(self.kh)

    def state_and_performance(self):
        T = self.C
        p = self.par
        if T["failed"]:
            state = ">E"
        elif not np.any(np.abs(T["ep"]) > 1e-15):
            state = "A to B"
        elif T["lost"]:
            state = "C to D" if T["ell"] < p["dc"] else "D to E"
        else:
            state = "B to C"
        perf = ""
        lv = []
        for k in ("io", "ls", "cp"):
            c3 = p[k] * self.dsf["M3"]
            c2 = p["ratio2"] * p[k] * self.dsf["M2"]
            lv.append(math.hypot(T["ep"][1] / c2, T["ep"][2] / c3) if c2 > 0 and c3 > 0 else 0.0)
        if lv:
            perf = "<IO" if lv[0] <= 1 else "IO to LS" if lv[1] <= 1 else "LS to CP" if lv[2] <= 1 else ">CP"
        return state, perf
