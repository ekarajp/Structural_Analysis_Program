"""The curves of a reference drawing as curves, for snapping.

A drawing is shown as short chords (``Drawing.seg``); a chord of a curve may carry the
curve it is of (``Drawing.seg_cid``): an arc of a circle or an ellipse (``Drawing.arcs``),
a cubic Bezier curve of a PDF (``Drawing.bez``) or a spline of a DXF (``Drawing.spl``).
Snap points on a curve - where it crosses a line or another curve, the point of it
nearest the cursor, the foot of a perpendicular - are found on the curve itself, not on
its chords (a chord of 7.5 degrees of a circle of 100 m lies 214 mm inside it).

Everything here is in file coordinates.  A line crossing an arc is solved exactly (a
quadratic); the other cases by Newton's method started from the chords, to the round-off
of the numbers.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from .dxf_read import K_ARC, K_BEZ, K_SPL

_ITER = 40


def kind_of(cid: int) -> int:
    return int(cid) & 3


class Curves:
    """The curves of one drawing: their points and directions by parameter."""

    def __init__(self, dwg):
        self.arcs = getattr(dwg, "arcs", np.zeros((0, 8)))
        self.bez = getattr(dwg, "bez", np.zeros((0, 8)))
        self.spl = getattr(dwg, "spl", [])
        self._bs: Dict[int, tuple] = {}

    # ---------------------------------------------------------------- evaluation
    def _spline(self, k: int):
        got = self._bs.get(k)
        if got is None:
            from scipy.interpolate import BSpline
            deg, knots, ctrl, w = self.spl[k]
            n = len(ctrl)
            if w is None:
                C = np.column_stack([ctrl, np.ones(n)])
            else:
                C = np.column_stack([ctrl * w[:, None], w])
            b = BSpline(np.asarray(knots, float), C, deg, extrapolate=True)
            got = self._bs[k] = (b, b.derivative(), float(knots[deg]), float(knots[n]))
        return got

    def domain(self, cid: int) -> Tuple[float, float]:
        kind, k = cid & 3, cid >> 2
        if kind == K_SPL:
            b, db, u0, u1 = self._spline(k)
            return u0, u1
        if kind == K_BEZ:
            return 0.0, 1.0
        return -math.inf, math.inf

    def point(self, cid: int, t: float) -> np.ndarray:
        kind, k = cid & 3, cid >> 2
        if kind == K_ARC:
            a = self.arcs[k]
            c, s = math.cos(t), math.sin(t)
            return np.array([a[0] + a[2] * c + a[4] * s, a[1] + a[3] * c + a[5] * s])
        if kind == K_BEZ:
            b = self.bez[k]
            u = 1.0 - t
            w = (u * u * u, 3 * u * u * t, 3 * u * t * t, t * t * t)
            return np.array([w[0] * b[0] + w[1] * b[2] + w[2] * b[4] + w[3] * b[6],
                             w[0] * b[1] + w[1] * b[3] + w[2] * b[5] + w[3] * b[7]])
        bs, dbs, u0, u1 = self._spline(k)
        h = bs(t)
        return h[:2] / h[2]

    def tangent(self, cid: int, t: float) -> np.ndarray:
        kind, k = cid & 3, cid >> 2
        if kind == K_ARC:
            a = self.arcs[k]
            c, s = math.cos(t), math.sin(t)
            return np.array([-a[2] * s + a[4] * c, -a[3] * s + a[5] * c])
        if kind == K_BEZ:
            b = self.bez[k]
            u = 1.0 - t
            w = (-3 * u * u, 3 * u * u - 6 * u * t, 6 * u * t - 3 * t * t, 3 * t * t)
            return np.array([w[0] * b[0] + w[1] * b[2] + w[2] * b[4] + w[3] * b[6],
                             w[0] * b[1] + w[1] * b[3] + w[2] * b[5] + w[3] * b[7]])
        bs, dbs, u0, u1 = self._spline(k)
        h, dh = bs(t), dbs(t)
        return (dh[:2] * h[2] - h[:2] * dh[2]) / (h[2] * h[2])

    def guess(self, cid: int, x) -> Optional[float]:
        """The parameter of the point of the curve near point x (a start for Newton)."""
        kind, k = cid & 3, cid >> 2
        x = np.asarray(x, float)
        if kind == K_ARC:
            a = self.arcs[k]
            E = np.array([[a[2], a[4]], [a[3], a[5]]])
            det = E[0, 0] * E[1, 1] - E[0, 1] * E[1, 0]
            if abs(det) <= 1e-12 * max(float(np.abs(E).max()) ** 2, 1e-300):
                return None  # (an arc seen edge on: a line)
            u = np.linalg.solve(E, x - a[:2])
            return math.atan2(u[1], u[0])
        u0, u1 = self.domain(cid)
        n = 64 if kind == K_BEZ else int(min(max(64, 16 * len(self.spl[k][2])), 4000))
        T = np.linspace(u0, u1, n + 1)
        if kind == K_BEZ:
            b = self.bez[k]
            U = 1.0 - T
            W = np.column_stack([U ** 3, 3 * U * U * T, 3 * U * T * T, T ** 3])
            P = np.column_stack([W @ b[0::2], W @ b[1::2]])
        else:
            bs = self._spline(k)[0]
            H = bs(T)
            P = H[:, :2] / H[:, 2:3]
        j = int(np.argmin(np.hypot(P[:, 0] - x[0], P[:, 1] - x[1])))
        return float(T[j])

    def _clamp(self, cid: int, t: float) -> float:
        u0, u1 = self.domain(cid)
        return min(max(t, u0), u1)

    # ---------------------------------------------------------------- solving
    def line_arc(self, cid: int, A, B) -> List[np.ndarray]:
        """Where segment A-B crosses the (whole) ellipse of arc ``cid``: exact."""
        a = self.arcs[cid >> 2]
        E = np.array([[a[2], a[4]], [a[3], a[5]]])
        try:
            Ei = np.linalg.inv(E)
        except np.linalg.LinAlgError:
            return []
        if not np.all(np.isfinite(Ei)):
            return []
        A, B = np.asarray(A, float), np.asarray(B, float)
        p = Ei @ (A - a[:2])
        d = Ei @ (B - A)
        qa = float(d @ d)
        if qa <= 0:
            return []
        qb = 2.0 * float(p @ d)
        qc = float(p @ p) - 1.0
        disc = qb * qb - 4 * qa * qc
        if disc < 0:
            if disc < -1e-12 * qb * qb:
                return []
            disc = 0.0
        r = math.sqrt(disc)
        # (the pair of roots without cancellation)
        q = -0.5 * (qb + r) if qb >= 0 else -0.5 * (qb - r)
        roots = [q / qa, qc / q] if q != 0 else [0.0]
        out = []
        for s in roots:
            if -1e-12 <= s <= 1 + 1e-12:
                # one Newton step on the curve's own point for the last digits
                P = A + s * (B - A)
                t = self.guess(cid, P)
                if t is not None:
                    got = self.line_curve(cid, A, B, t, s)
                    out.append(got[0] if got is not None else P)
                else:
                    out.append(P)
        return out

    def line_curve(self, cid: int, A, B, t: float, s: float) -> Optional[Tuple[np.ndarray, float, float]]:
        """Newton for curve(t) = A + s (B - A): (point, t, s), or None."""
        A, B = np.asarray(A, float), np.asarray(B, float)
        D = B - A
        scale = max(1.0, float(np.abs(A).max()), float(np.abs(B).max()))
        for _ in range(_ITER):
            P = self.point(cid, t)
            F = P - (A + s * D)
            if float(np.hypot(*F)) <= 1e-13 * scale:
                return P, t, s
            T = self.tangent(cid, t)
            det = T[0] * (-D[1]) - T[1] * (-D[0])
            if abs(det) < 1e-300:
                return None
            # J [dt, ds] = -F with J = [T, -D]
            dt = (-F[0] * (-D[1]) - (-F[1]) * (-D[0])) / det
            ds = (T[0] * (-F[1]) - T[1] * (-F[0])) / det
            t, s = self._clamp(cid, t + dt), s + ds
            if not (math.isfinite(t) and math.isfinite(s)):
                return None
        P = self.point(cid, t)
        if float(np.hypot(*(P - (A + s * D)))) <= 1e-9 * scale:
            return P, t, s
        return None

    def curve_curve(self, c1: int, c2: int, t1: float, t2: float) -> Optional[Tuple[np.ndarray, float, float]]:
        """Newton for curve1(t1) = curve2(t2)."""
        for _ in range(_ITER):
            P1, P2 = self.point(c1, t1), self.point(c2, t2)
            F = P1 - P2
            scale = max(1.0, float(np.abs(P1).max()))
            if float(np.hypot(*F)) <= 1e-13 * scale:
                return P1, t1, t2
            T1, T2 = self.tangent(c1, t1), -self.tangent(c2, t2)
            det = T1[0] * T2[1] - T1[1] * T2[0]
            if abs(det) < 1e-300:
                return None
            d1 = (-F[0] * T2[1] + F[1] * T2[0]) / det
            d2 = (-T1[0] * F[1] + T1[1] * F[0]) / det
            t1, t2 = self._clamp(c1, t1 + d1), self._clamp(c2, t2 + d2)
            if not (math.isfinite(t1) and math.isfinite(t2)):
                return None
        P1 = self.point(c1, t1)
        if float(np.hypot(*(P1 - self.point(c2, t2)))) <= 1e-9 * max(1.0, float(np.abs(P1).max())):
            return P1, t1, t2
        return None

    def foot(self, cid: int, q, t: float) -> Optional[Tuple[np.ndarray, float]]:
        """The point of the curve where the line from q meets it square (the nearest
        point to q near parameter t): Newton on (P - q) . P' = 0."""
        q = np.asarray(q, float)
        u0, u1 = self.domain(cid)
        span = (u1 - u0) if math.isfinite(u1 - u0) else 2 * math.pi
        h = 1e-6 * span
        for _ in range(_ITER):
            P, T = self.point(cid, t), self.tangent(cid, t)
            g = float((P - q) @ T)
            # g' = T.T + (P - q).P''  (P'' by a difference of tangents)
            T2 = (self.tangent(cid, t + h) - self.tangent(cid, t - h)) / (2 * h)
            dg = float(T @ T) + float((P - q) @ T2)
            if dg <= 0 or not math.isfinite(dg):
                dg = float(T @ T)
                if dg <= 0:
                    return None
            step = -g / dg
            t = self._clamp(cid, t + step)
            if abs(step) <= 1e-14 * max(1.0, abs(t), span):
                break
        P, T = self.point(cid, t), self.tangent(cid, t)
        nt = float(np.hypot(*T))
        if nt > 0 and abs(float((P - q) @ T)) <= 1e-8 * nt * max(1.0, float(np.hypot(*(P - q)))):
            return P, t
        return None
