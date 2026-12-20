"""FEMA 440 (2005, Improvement of Nonlinear Static Seismic Analysis Procedures; the NIST copy,
read 21 Dec 2026):

* 4.3 / 4.4 - the limitation on strength to avoid dynamic instability:
  alpha_e = alpha_PD + lambda (alpha_2 - alpha_PD)                                  (4-1)
  R_max = Delta_d / Delta_y + |alpha_e|^(-t) / 4                                    (4-2)
  t = 1 + 0.15 ln T                                                                 (4-3)
  lambda 0.2 (sites not near field) or 0.8 (near field); alpha_2 K_e the slope from the maximum base
  shear to the point where the shear has fallen to 0.6 V_y (Figure 4-3); alpha_PD K_e the P-Delta
  slope (here typed: the program does not separate it).  Not satisfied: a nonlinear dynamic
  analysis should investigate dynamic instability (4.4).
* Chapter 6 - equivalent linearization, the general (any capacity curve) expressions:
  beta_eff = 4.9 (mu-1)^2 - 1.1 (mu-1)^3 + beta_0            1 < mu < 4                 (6-4)
           = 14.0 + 0.32 (mu-1) + beta_0                        4 <= mu <= 6.5           (6-5)
           = 19 [(0.64 (mu-1) - 1) / (0.64 (mu-1))^2] (T_eff/T_0)^2 + beta_0   mu > 6.5  (6-6)
  T_eff = [0.20 (mu-1)^2 - 0.038 (mu-1)^3 + 1] T_0            1 < mu < 4                 (6-10)
        = [0.28 + 0.13 (mu-1) + 1] T_0                          4 <= mu <= 6.5           (6-11)
        = {0.89 [sqrt((mu-1) / (1 + 0.05 (mu-2))) - 1] + 1} T_0   mu > 6.5             (6-12)
  (beta in %; T_0 = 0.2 to 2.0 s); B(beta_eff) = 4 / (5.6 - ln beta_eff(%))   (6-17),
  (Sa)_beta = (Sa)_0 / B (6-16); alpha = ((a_pi - a_y)/(d_pi - d_y)) / (a_y / d_y) (6-18);
  mu = d_pi / d_y (6-19); Procedure A (direct iteration, 6.4): the displacement where the radial
  line of T_eff meets the spectrum reduced for beta_eff, repeated until it agrees with the
  assumed one.
* The capacity curve in spectral coordinates (6.4 step 4 refers to ATC-40): by the push's mode,
  Sd = D_roof / (Gamma_1 phi_roof) = D_roof / C0, Sa = V / (alpha_1 W), alpha_1 the mode's effective
  mass ratio (Cm) - ATC-40 8.2.2.1 Eq. 8-3 / 8-4 in the same terms (PF1 phi_roof, alpha_1).
* The bilinear (22 Dec 2026, ATC-40 read: 8.2.2.1, Figure 8-9): the initial stiffness, then a line back
  from the trial point with equal areas (atc40_bilinear); until 22 Dec 2026 the program used the secant
  at 0.6 ay (DPT Figure 5.3-1), as ATC-40 was not at hand.

A tool for the engineer: not a certified assessment."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from .target_dpt1303 import _area, _interp_v, idealise

G = 9.80665


def beta_eff(mu: float, beta0: float = 5.0, Teff_T0: Optional[float] = None) -> float:
    """Effective damping (%) of (6-4) to (6-6); mu <= 1: beta0."""
    x = mu - 1.0
    if mu <= 1.0:
        return beta0
    if mu < 4.0:
        return 4.9 * x ** 2 - 1.1 * x ** 3 + beta0
    if mu <= 6.5:
        return 14.0 + 0.32 * x + beta0
    r = Teff_T0 if Teff_T0 is not None else t_eff_ratio(mu)
    return 19.0 * ((0.64 * x - 1.0) / (0.64 * x) ** 2) * r ** 2 + beta0


def t_eff_ratio(mu: float) -> float:
    """T_eff / T_0 of (6-10) to (6-12)."""
    x = mu - 1.0
    if mu <= 1.0:
        return 1.0
    if mu < 4.0:
        return 0.20 * x ** 2 - 0.038 * x ** 3 + 1.0
    if mu <= 6.5:
        return 0.28 + 0.13 * x + 1.0
    return 0.89 * (math.sqrt(x / (1.0 + 0.05 * (mu - 2.0))) - 1.0) + 1.0


def damping_coefficient(beta_pct: float) -> float:
    """B of (6-17)."""
    return 4.0 / (5.6 - math.log(beta_pct))


def r_max(Dd: float, Dy: float, alpha_e: float, T: float) -> float:
    """(4-2) with t of (4-3); alpha_e >= 0 (no negative slope): no limit (inf)."""
    if alpha_e >= 0.0:
        return math.inf
    t = 1.0 + 0.15 * math.log(T)
    return Dd / Dy + abs(alpha_e) ** (-t) / 4.0


def alpha_2(D: Sequence[float], V: Sequence[float], Vy: float, Ke: float) -> Tuple[Optional[float], str]:
    """(alpha_2, how) of Figure 4-3: the slope from the maximum base shear to where the shear has
    fallen to 0.6 Vy, over Ke; None when there is no fall after the peak."""
    k = max(range(len(V)), key=lambda i: V[i])
    Vd, Dd = V[k], D[k]
    target = 0.6 * Vy
    for i in range(k + 1, len(V)):
        if V[i] <= target:
            v0, v1, d0, d1 = V[i - 1], V[i], D[i - 1], D[i]
            d = d1 if v1 == v0 else d0 + (d1 - d0) * (v0 - target) / (v0 - v1)
            if d <= Dd:
                return -math.inf, "vertical fall"
            return ((target - Vd) / (d - Dd)) / Ke, "to 0.6 Vy"
    if V[-1] < Vd and D[-1] > Dd:
        return ((V[-1] - Vd) / (D[-1] - Dd)) / Ke, "to the end of the curve (it does not fall to 0.6 Vy: a bound)"
    return None, "no fall after the peak"


@dataclass
class StrengthCheck:
    R: float
    Rmax: float
    alpha_2: Optional[float]
    alpha_e: Optional[float]
    t: float
    ok: bool
    note: str


def strength_check(D, V, bl, R: float, T: float, lam: float = 0.2, alpha_pd: float = 0.0) -> StrengthCheck:
    """FEMA 440 4.4 for a pushover curve (D, V), its idealised bilinear ``bl`` (Vy, Dy, Ke, Dd),
    the strength ratio R and the effective period T."""
    a2, how = alpha_2(D, V, bl.Vy, bl.Ke)
    t = 1.0 + 0.15 * math.log(T)
    if a2 is None:
        return StrengthCheck(R, math.inf, None, None, t, True, "no negative post-elastic slope on the curve: "
                                                               "no R_max (4.4)")
    if a2 == -math.inf:
        return StrengthCheck(R, bl.Dd / bl.Dy, a2, -math.inf, t, R <= bl.Dd / bl.Dy,
                             "the strength falls vertically: |alpha_e| unbounded, R_max = Delta_d / Delta_y")
    ae = alpha_pd + lam * (a2 - alpha_pd)
    rm = r_max(bl.Dd, bl.Dy, ae, T)
    return StrengthCheck(R, rm, a2, ae, t, R <= rm, f"alpha_2 {how}")


@dataclass
class ELResult:
    d_roof: float  # performance point, roof (control) displacement
    V: float  # base shear there
    sd: float
    sa: float  # g
    mu: float
    beta: float  # %
    T0: float
    Teff: float
    B: float
    iterations: int
    converged: bool
    notes: List[str] = field(default_factory=list)


def atc40_bilinear(sd: Sequence[float], sa: Sequence[float], d_pi: float, K: float) -> Tuple[float, float, float]:
    """(ay, dy, api) of the bilinear of ATC-40 (1996) 8.2.2.1, "Construction of Bilinear Representation of Capacity
    Spectrum" (read from the scanned standard, ATC-40-Vol1.pdf PDF p. 160-161, printed 8-13/8-14, Figure 8-9):
    one line up from the origin at the initial stiffness K, a second line back from the trial point (api, dpi)
    sloped so that the areas A1 and A2 are equal (equal areas under the curve and the bilinear to dpi).  With
    dy = ay / K the equal-area condition is linear in ay: area = ay (dpi - api/K)/2 + api dpi/2.  ValueError
    when the trial point is on the elastic line (no yield)."""
    api = _interp_v(sd, sa, d_pi)
    A = _area(sd, sa, d_pi)
    den = d_pi - api / K
    if den <= 1e-12 * max(d_pi, 1e-12):
        raise ValueError("elastic at the trial point")
    ay = (2.0 * A - api * d_pi) / den
    dy = ay / K
    if not (0.0 < dy < d_pi):
        raise ValueError("no bilinear: the trial point is before yield")
    return ay, dy, api


def equivalent_linearization(D: Sequence[float], V: Sequence[float], W: float, C0: float, Cm: float,
                             sa_of, beta0: float = 5.0, units_g: float = G, tol: float = 0.005,
                             max_iter: int = 60) -> ELResult:
    """FEMA 440 6.4 Procedure A on a pushover curve (D roof displacement, V base shear; D in the
    unit of ``units_g``), W the weight, C0 = Gamma_1 phi_roof, Cm the mode's mass ratio,
    ``sa_of(T)`` the 5 %-damped spectrum in g."""
    if not (C0 > 0 and Cm > 0 and W > 0):
        raise ValueError("C0, Cm and W must be above 0")
    sd = [d / C0 for d in D]
    sa = [v / (Cm * W) for v in V]
    notes: List[str] = []
    # the initial period of the capacity spectrum (its first slope)
    k = next((i for i in range(1, len(sd)) if sd[i] > 0), None)
    if k is None or sa[k] <= 0:
        raise ValueError("the curve has no first slope")
    T_init = 2 * math.pi * math.sqrt(sd[k] / (sa[k] * units_g))
    K_init = sa[k] / sd[k]
    d_pi = float(sa_of(T_init)) * units_g * T_init ** 2 / (4 * math.pi ** 2)  # equal displacement start
    res = None
    for it in range(1, max_iter + 1):
        d_lim = min(d_pi, max(sd))
        try:
            ay, dy, api = atc40_bilinear(sd, sa, d_lim, K_init)
            T0 = 2 * math.pi * math.sqrt(dy / (ay * units_g))
            mu = d_pi / dy
        except ValueError:  # (before yield: elastic)
            T0, mu, ay, dy, api = T_init, 1.0, None, None, None
        if mu <= 1.0:
            beta, r = beta0, 1.0
        else:
            r = t_eff_ratio(mu)
            beta = beta_eff(mu, beta0, r)
        Teff = r * T0
        B = damping_coefficient(beta) if beta > 0 else 1.0
        d_i = float(sa_of(Teff)) / B * units_g * Teff ** 2 / (4 * math.pi ** 2)
        conv = abs(d_i - d_pi) <= tol * max(d_pi, 1e-12)
        res = (d_i, mu, beta, T0, Teff, B, it, conv)
        if conv:
            break
        d_pi = 0.5 * (d_pi + d_i)  # (6.6: the average of the assumption and the result)
    d_i, mu, beta, T0, Teff, B, it, conv = res
    notes.append("bilinear of ATC-40 8.2.2.1 (Figures 8-9; FEMA 440 Figure 6-7): the initial stiffness, then a line "
                 "back from the trial point, areas A1 = A2")
    if not conv:
        notes.append("Procedure A did not settle: the last trial is shown")
    if not 0.2 <= T0 <= 2.0:
        notes.append(f"T0 = {T0:.3g} s is outside 0.2 to 2.0 s where (6-10) to (6-12) apply")
    if mu > 10:
        notes.append("ductility above 10: the procedure may not be reliable (6.1)")
    d_roof = d_i * C0
    if d_roof > D[-1]:
        notes.append("the performance point is beyond the end of the pushover curve: push further")
    Vp = _interp_v(D, V, d_roof) if d_roof <= D[-1] else V[-1]
    return ELResult(d_roof, Vp, d_i, Vp / (Cm * W), mu, beta, T0, Teff, B, it, conv, notes)
