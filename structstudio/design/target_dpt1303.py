"""Target displacement of a pushover by DPT 1303-57 (มยผ. 1303-57), read from the standard
(20 Dec 2026):

* 5.3.3.2.5 / Figure 5.3-1 - the idealised curve: a first line from the origin through the
  pushover curve at 0.6 Vy (effective lateral stiffness Ke, the secant at 0.6 Vy), Vy not above the
  largest base shear; a second line from (Dy, Vy) to (Dd, Vd), the largest point considered - the
  peak of the curve or the point at the target displacement, whichever is lower; Vy such that the
  areas under the idealised and the pushover curves up to Dd are equal.
* 5.3.3.2.6, Eq. 5.3-7 - Te = Ti sqrt(Ki / Ke), Ti the elastic fundamental period in the direction,
  Ki the initial elastic lateral stiffness.
* 5.3.3.3.2, Eq. 5.3-8 - dt = C0 C1 C2 Sa Te^2 / (4 pi^2) g:
  C0 = Gamma_1 phi_r (method (1): the first mode's participation times its shape at the control
  node) or typed (method (2), Table 5.3-2, not transcribed here);
  C1 = 1 + (R - 1) / (a Te^2), a = 130 (soil A, B), 90 (C), 60 (D, E, F); for Te < 0.2 s the
  C1 at 0.2 s; C1 = 1 for Te > 1 s;
  C2 = 1 + (1/800) ((R - 1) / Te)^2 for Te < 0.7 s, else 1;
  Sa the spectral acceleration at Te (clause 3.5 - from the user's spectrum).
* Eq. 5.3-9 - R = Sa / (Vy / W) Cm; Cm from Table 5.3-1 or the fundamental mode's effective modal
  mass ratio (eigenvalue analysis), 1 when the period is above 1 s.  (Table 5.3-1 is not
  transcribed: Cm comes from the modal analysis or is typed.)

A tool for the engineer: not a certified assessment."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

SOIL_A = {"A": 130.0, "B": 130.0, "C": 90.0, "D": 60.0, "E": 60.0, "F": 60.0}
G = 9.80665


def _interp_v(D: Sequence[float], V: Sequence[float], d: float) -> float:
    for k in range(1, len(D)):
        if d <= D[k]:
            d0, d1 = D[k - 1], D[k]
            return V[k - 1] if d1 == d0 else V[k - 1] + (V[k] - V[k - 1]) * (d - d0) / (d1 - d0)
    return V[-1]


def _d_at_v(D: Sequence[float], V: Sequence[float], v: float) -> Optional[float]:
    """The first displacement where the curve reaches base shear v."""
    for k in range(1, len(D)):
        if V[k] >= v:
            v0, v1 = V[k - 1], V[k]
            return D[k] if v1 == v0 else D[k - 1] + (D[k] - D[k - 1]) * (v - v0) / (v1 - v0)
    return None


def _area(D, V, d_end) -> float:
    a = 0.0
    for k in range(1, len(D)):
        d0, d1 = D[k - 1], min(D[k], d_end)
        if d1 <= d0:
            break
        a += 0.5 * (V[k - 1] + _interp_v(D, V, d1)) * (d1 - d0)
        if D[k] >= d_end:
            break
    return a


@dataclass
class Bilinear:
    Vy: float
    Dy: float
    Ke: float
    Vd: float
    Dd: float
    alpha1: float  # post-yield stiffness / Ke


def idealise(D: Sequence[float], V: Sequence[float], d_limit: Optional[float] = None) -> Bilinear:
    """The idealised curve of Figure 5.3-1 for a pushover curve (D, V) with D increasing and
    V >= 0 (the pushed direction made positive): Dd = the peak's displacement or ``d_limit``,
    the lower; Vy by equal areas (bisection)."""
    D, V = list(map(float, D)), list(map(float, V))
    if len(D) < 3 or max(V) <= 0:
        raise ValueError("the pushover curve has too few points")
    kpk = max(range(len(V)), key=lambda i: V[i])
    Dd = D[kpk] if d_limit is None else min(D[kpk], d_limit)
    Vd = _interp_v(D, V, Dd)
    A = _area(D, V, Dd)
    vmax = max(V[: kpk + 1])

    def mismatch(Vy):
        d06 = _d_at_v(D, V, 0.6 * Vy)
        if not d06:
            return None
        Ke = 0.6 * Vy / d06
        Dy = Vy / Ke
        if Dy >= Dd:
            return None
        Ab = 0.5 * Vy * Dy + 0.5 * (Vy + Vd) * (Dd - Dy)
        return Ab - A, Ke, Dy

    lo, hi = 1e-6 * vmax, vmax
    flo, fhi = mismatch(lo), mismatch(hi)
    # (the bilinear area grows with Vy: bisection between a too-small and a too-large Vy)
    if fhi is None:  # Dy >= Dd at Vmax: lower hi until valid
        for _ in range(60):
            hi *= 0.98
            fhi = mismatch(hi)
            if fhi is not None:
                break
    if flo is None or fhi is None:
        raise ValueError("no idealised curve: the curve does not yield before the point considered")
    if fhi[0] < 0:  # even at the largest Vy the bilinear is under the curve: Vy = Vmax
        Vy, (_, Ke, Dy) = hi, fhi
    else:
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            fm = mismatch(mid)
            if fm is None or fm[0] > 0:
                hi = mid
            else:
                lo = mid
            if hi - lo <= 1e-10 * vmax:
                break
        Vy = 0.5 * (lo + hi)
        _, Ke, Dy = mismatch(Vy)
    a1 = ((Vd - Vy) / (Dd - Dy)) / Ke if Dd > Dy else 0.0
    return Bilinear(Vy, Dy, Ke, Vd, Dd, a1)


@dataclass
class TargetResult:
    dt: float
    Ti: float
    Ki: float
    Te: float
    Sa: float  # in g
    R: float
    C0: float
    C1: float
    C2: float
    Cm: float
    W: float
    a: float
    bilinear: Bilinear
    iterations: int
    notes: List[str] = field(default_factory=list)


def coefficients(Te: float, R: float, soil: str) -> Tuple[float, float, float]:
    """(a, C1, C2) of Eq. 5.3-8 for Te, R and the soil class."""
    a = SOIL_A[soil.upper()]
    if Te > 1.0:
        C1 = 1.0
    else:
        T = max(Te, 0.2)
        C1 = 1.0 + (R - 1.0) / (a * T * T)
    C2 = 1.0 + ((R - 1.0) / Te) ** 2 / 800.0 if Te < 0.7 else 1.0
    return a, C1, C2


def target_displacement(D: Sequence[float], V: Sequence[float], Ti: float, W: float, sa_of, soil: str,
                        C0: float, Cm: float, Ki: Optional[float] = None, units_g: float = G,
                        max_iter: int = 20) -> TargetResult:
    """Eq. 5.3-8 for a pushover curve (D increasing, V >= 0; consistent units, D in the unit of
    ``units_g``), Ti (s), W (the effective weight, V's unit), ``sa_of(T)`` -> Sa in g, the soil
    class, C0, Cm (as given; Cm = 1 is used when Te > 1 s, as the standard says for the period
    above 1 s).  Dd starts at the peak; when dt is lower, the curve is idealised again up to dt
    (5.3.3.2.5: the lower of the two) until it settles."""
    notes = []
    D, V = list(map(float, D)), list(map(float, V))
    if Ki is None:
        k = next(i for i in range(1, len(D)) if D[i] > 0)
        Ki = V[k] / D[k]
    d_lim = None
    res = None
    for it in range(1, max_iter + 1):
        try:
            bl = idealise(D, V, d_lim)
        except ValueError:
            if res is None:
                raise
            # dt before the curve yields: the structure is elastic at this demand - the
            # idealisation to the peak is kept (Te = Ti sqrt(Ki / Ke) of that curve)
            notes.append("the target displacement is before the curve yields: the idealised curve to the "
                         "peak is used")
            break
        Te = Ti * math.sqrt(Ki / bl.Ke)
        Sa = float(sa_of(Te))
        cm = 1.0 if Te > 1.0 else Cm
        R = Sa / (bl.Vy / W) * cm
        a, C1, C2 = coefficients(Te, R, soil)
        dt = C0 * C1 * C2 * Sa * Te * Te / (4 * math.pi ** 2) * units_g
        res = TargetResult(dt, Ti, Ki, Te, Sa, R, C0, C1, C2, cm, W, a, bl, it, notes)
        peak_d = D[max(range(len(V)), key=lambda i: V[i])]
        new_lim = dt if dt < peak_d else None
        if (new_lim is None and d_lim is None) or (new_lim is not None and d_lim is not None
                                                     and abs(new_lim - d_lim) <= 1e-6 * max(dt, 1e-12)):
            break
        d_lim = new_lim
    if res.dt > D[-1]:
        notes.append("the target displacement is beyond the end of the pushover curve: push further")
    if res.R < 1.0:
        notes.append("R < 1: the structure stays elastic at this demand (C1, C2 as the equations give them "
                     "for R < 1 - check)")
    return res
