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


LATERAL = ("UX", "UY")


def lateral_curve(control: str, d: Sequence[Optional[float]], v: Sequence[float]) -> Tuple[List[float], List[float], float, float]:
    """(24 Dec 2026, Codex X1 / X2) (D, V, sign, d0): a pushover's signed control displacements ``d`` and base shears ``v``, the
    first the state it starts from, as the curve the target displacement methods take: from that state (under the vertical loads),
    in the direction pushed: D = sign (d - d0), V = sign (v - v0).  They are methods for one lateral push (DPT 1303-57 5.3.3,
    ASCE 41 7.4.3, FEMA 440 6, EN 1998-1 Annex B): ValueError, with the reason, for a control that is not a lateral displacement,
    a push that starts under a lateral load, or one that turns round.  Where the base shear is gone after the peak (a collapse:
    held at its displacement the structure pushes the other way) the curve ends."""
    if str(control).upper() not in LATERAL:
        raise ValueError(f"the control is {str(control).upper()}: these methods are for a lateral displacement (UX or UY)")
    if len(d) < 3 or any(x is None for x in d):
        raise ValueError("the pushover curve has too few points: run the push with more steps")
    d, v = [float(x) for x in d], [float(x) for x in v]
    d0, v0 = d[0], v[0]
    far = max(d, key=lambda x: abs(x - d0))
    s = -1.0 if far < d0 else 1.0
    top = max(abs(x) for x in v)
    if abs(v0) > 0.01 * top:
        raise ValueError("the case starts under a lateral load (it goes on from another push): these methods take one push from the "
                         "vertical loads alone")
    D, V = [s * (x - d0) for x in d], [s * (x - v0) for x in v]
    if D[-1] < 0.5 * max(D):
        raise ValueError("the push turns round: these methods take one push in one direction")
    pk = max(range(len(V)), key=lambda i: V[i])
    if V[pk] <= 0.0 or min(V[:pk + 1]) < -0.01 * top:
        raise ValueError("the base shear is not against the push: these methods take one push in one direction")
    end = next((i for i in range(pk + 1, len(V)) if V[i] < 0.0), len(V))
    return D[:end], V[:end], s, d0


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


def idealise(D: Sequence[float], V: Sequence[float], d_limit: Optional[float] = None,
             to_limit: bool = False) -> Bilinear:
    """The idealised curve of Figure 5.3-1 for a pushover curve (D, V) with D increasing and
    V >= 0 (the pushed direction made positive): Dd = the peak's displacement or ``d_limit``,
    the lower; Vy by equal areas (bisection).  ``to_limit`` (FEMA 440 Figure 6-7: the bilinear
    ends at the trial performance point): Dd = ``d_limit`` (within the curve), past the peak too."""
    D, V = list(map(float, D)), list(map(float, V))
    if len(D) < 3 or max(V) <= 0:
        raise ValueError("the pushover curve has too few points")
    if to_limit and d_limit is not None:
        Dd = min(max(d_limit, D[1]), D[-1])
        kpk = max(i for i in range(len(D)) if D[i] <= Dd)
    else:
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
    # (21 Dec 2026, QA H06) R < 1: dt with C1 = C2 = 1 beside the equations' dt, and which one dt is
    dt_c1_1: Optional[float] = None
    r_below_1: str = ""
    dt_equations: Optional[float] = None  # "" (R >= 1) | "equations" | "C1 = C2 = 1"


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


def _finite(x) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def check_inputs(D: Sequence[float], V: Sequence[float], Ti: float, W: float, C0: float, Cm: float,
                 soil: str) -> None:
    """ValueError, with what to do, for inputs that cannot give a target displacement (QA H06,
    21 Dec 2026): a zero or negative C0, Cm, W or Ti would give dt = 0 or a meaningless R."""
    if str(soil).upper() not in SOIL_A:
        raise ValueError(f"soil class {soil!r}: choose A to F")
    if not _finite(Ti) or Ti <= 0:
        raise ValueError("Ti is not a positive period: check the modal case and the mode of the push")
    if not _finite(W) or W <= 0:
        raise ValueError("W is not positive: the model has no mass in this direction (check the mass source)")
    if not _finite(C0) or C0 <= 0:
        raise ValueError("C0 must be above 0: Gamma1 phi at the control joint is zero or was typed as 0 - "
                         "check the mode shape, the control joint and the mode of the push, or type C0 "
                         "(Table 5.3-2)")
    if not _finite(Cm) or Cm <= 0:
        raise ValueError("Cm must be above 0: the mode moves no mass in this direction - check the mode, "
                         "or type Cm (Table 5.3-1)")
    if len(D) != len(V) or len(D) < 3:
        raise ValueError("the pushover curve has too few points: run the push with more steps")
    if not all(_finite(x) for x in D) or not all(_finite(x) for x in V):
        raise ValueError("the pushover curve has values that are not numbers (the analysis did not converge?)")
    if max(V) <= 0 or max(D) <= 0:
        raise ValueError("the pushover curve has no base shear or no displacement in the pushed direction")


# (22 Dec 2026) ASCE/SEI 41-06 3.3.3.3.2 (Eq. 3-14, 3-15; Table 3-2) and ASCE/SEI 41-13 7.4.3.3.2 (Eq. 7-28 to
# 7-31; Table 7-5), read from the standards (ASCE06-Analysis.pdf PDF p. 17-19, ASCE41-13_Ch07 PDF p. 18-20): the
# same coefficient method as DPT 1303-57 (C1 = 1 + (R-1)/(a Te^2), capped at T = 0.2 s, 1 above 1 s; C2 = 1 +
# ((R-1)/Te)^2/800, 1 above 0.7 s; a = 130 / 90 / 60) with these differences: Cm = 1 "if the fundamental period,
# T, is greater than 1.0 s" (the elastic period Ti is used here; DPT keeps its Te), and the NSP is not permitted
# where R (41-13: mu_strength) exceeds R_max (Eq. 3-16 / 7-32) - see fema440.strength_check, the same equation.
COEFFICIENT_STANDARDS = ("DPT 1303-57", "ASCE 41-06", "ASCE 41-13")
# Table 3-2 (41-06) = Table 7-5 (41-13), the same values: stories -> (shear building triangular load,
# shear building uniform load, other buildings any load pattern); linear interpolation; 10+
C0_TABLE = {1: (1.0, 1.0, 1.0), 2: (1.2, 1.15, 1.2), 3: (1.2, 1.2, 1.3), 5: (1.3, 1.2, 1.4), 10: (1.3, 1.2, 1.5)}
C0_KINDS = ("shear building, triangular load", "shear building, uniform load", "other building")


def c0_table(stories: float, kind: int) -> float:
    """C0 of Table 3-2 / 7-5 for a number of stories (interpolated; 10 and more: the 10+ row) and the kind
    (0 shear building triangular, 1 shear building uniform, 2 other)."""
    ks = sorted(C0_TABLE)
    n = min(max(float(stories), 1.0), 10.0)
    for a, b in zip(ks, ks[1:]):
        if a <= n <= b:
            t = (n - a) / (b - a)
            return C0_TABLE[a][kind] + t * (C0_TABLE[b][kind] - C0_TABLE[a][kind])
    return C0_TABLE[10][kind]


def target_displacement(D: Sequence[float], V: Sequence[float], Ti: float, W: float, sa_of, soil: str,
                        C0: float, Cm: float, Ki: Optional[float] = None, units_g: float = G,
                        max_iter: int = 20, r_below_1: str = "equations",
                        standard: str = "DPT 1303-57") -> TargetResult:
    """Eq. 5.3-8 for a pushover curve (D increasing, V >= 0; consistent units, D in the unit of
    ``units_g``), Ti (s), W (the effective weight, V's unit), ``sa_of(T)`` -> Sa in g, the soil
    class, C0, Cm (as given; Cm = 1 is used when Te > 1 s, as the standard says for the period
    above 1 s).  Dd starts at the peak; when dt is lower, the curve is idealised again up to dt
    (5.3.3.2.5: the lower of the two) until it settles.

    R < 1 (the strength above the elastic demand): the standard gives no separate rule (Eq.
    5.3-8 and its C1, C2 as written; FEMA 440 5.2.1 neither).  ``r_below_1`` = "equations" uses
    them as written (C1 may come out below 1); "C1 = C2 = 1" takes the structure as elastic at
    that demand (the inelastic / elastic displacement ratio C1 is 1 by its definition when the
    system does not yield).  Both values are given (``dt_c1_1``): the engineer chooses."""
    notes = []
    D, V = list(map(float, D)), list(map(float, V))
    check_inputs(D, V, Ti, W, C0, Cm, soil)
    if Ki is None:
        k = next((i for i in range(1, len(D)) if D[i] > 0), None)
        Ki = V[k] / D[k] if k is not None else 0.0
    if not _finite(Ki) or Ki <= 0:
        raise ValueError("Ki is not positive: the first step of the curve has no base shear")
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
        if not _finite(bl.Ke) or bl.Ke <= 0 or not _finite(bl.Vy) or bl.Vy <= 0:
            raise ValueError("the idealised curve has no positive Ke or Vy")
        Te = Ti * math.sqrt(Ki / bl.Ke)
        try:
            Sa = float(sa_of(Te))
        except Exception as exc:  # noqa: BLE001 (a spectrum with no value there)
            raise ValueError(f"no Sa at Te = {Te:.4g} s ({exc})") from None
        if not _finite(Sa) or Sa <= 0:
            raise ValueError(f"Sa at Te = {Te:.4g} s is {Sa:g} g: type Sa above 0, or check the spectrum "
                             "(its periods must cover Te)")
        asce = str(standard).startswith("ASCE")
        cm = 1.0 if (Ti if asce else Te) > 1.0 else Cm
        R = Sa / (bl.Vy / W) * cm
        a, C1, C2 = coefficients(Te, R, soil)
        base = C0 * Sa * Te * Te / (4 * math.pi ** 2) * units_g
        alt = base if R < 1.0 else None
        eq = base * C1 * C2
        used = ""
        if R < 1.0:
            used = "C1 = C2 = 1" if str(r_below_1).startswith("C1") else "equations"
            if used == "C1 = C2 = 1":
                C1 = C2 = 1.0
        dt = base * C1 * C2
        if not _finite(dt):
            raise ValueError("the target displacement is not a number: check the inputs")
        res = TargetResult(dt, Ti, Ki, Te, Sa, R, C0, C1, C2, cm, W, a, bl, it, notes, alt, used,
                           eq if R < 1.0 else None)
        peak_d = D[max(range(len(V)), key=lambda i: V[i])]
        new_lim = dt if dt < peak_d else None
        if (new_lim is None and d_lim is None) or (new_lim is not None and d_lim is not None
                                                     and abs(new_lim - d_lim) <= 1e-6 * max(dt, 1e-12)):
            break
        d_lim = new_lim
    if res.dt > D[-1]:
        notes.append("the target displacement is beyond the end of the pushover curve: push further")
    if str(standard).startswith("ASCE"):
        e = "41-06" in standard
        notes.append(f"{standard} {'3.3.3.3.2 Eq. 3-14, R Eq. 3-15' if e else '7.4.3.3.2 Eq. 7-28, mu_strength Eq. 7-31'}"
                     f": Cm = 1 because Ti > 1 s" if Ti > 1.0 else
                     f"{standard} {'3.3.3.3.2 Eq. 3-14, R Eq. 3-15' if e else '7.4.3.3.2 Eq. 7-28, mu_strength Eq. 7-31'}")
        notes.append(f"{'R' if e else 'mu_strength'} must not exceed {'R_max (Eq. 3-16)' if e else 'mu_max (Eq. 7-32)'} "
                     "for a negative post-yield slope: the NSP is not permitted otherwise (see the 4.4 line)")
    if res.R < 1.0:
        if res.r_below_1 == "C1 = C2 = 1":
            notes.append(f"R < 1: taken as elastic, C1 = C2 = 1 (the equations as written give dt = "
                         f"{res.dt_equations:.4g})")
        else:
            notes.append(f"R < 1: C1, C2 as the equations give them (C1 < 1); with C1 = C2 = 1, dt = "
                         f"{res.dt_c1_1:.4g} - the standard gives no rule for R < 1: choose")
    return res
