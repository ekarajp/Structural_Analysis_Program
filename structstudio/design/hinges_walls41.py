"""ASCE 41-17 Table 10-19 (i): reinforced concrete structural walls and wall segments controlled by
flexure - modeling parameters a, b (plastic hinge rotation, rad), c (residual strength ratio) and
the acceptable plastic hinge rotations IO, LS, CP (22 Dec 2026).

Read from the page image (ASCE/SEI 41-17 p. 169); Errata 1-4 change Table 10-5 (wall stiffness),
not this table.  Conditions: ((As - A's) fyE + P) / (tw lw f'cE) and V / (tw lw sqrt(f'cE)) - the
second in US units (lb, in., psi: the table's 4 and 6); "Confined boundary" per note b; linear
interpolation between the values listed is permitted (note a) - here bilinear in the two ratios,
held at the end values outside 0.1-0.25 and 4-6.  Note b: boundary elements with at least 50 % of
the ACI 318 requirements (spacing <= 8 db) may take 80 % of the confined values ("Partial")."""
from __future__ import annotations

import math
from typing import Dict, Tuple

# (axial ratio row, shear ratio row, confined) -> (a, b, c, IO, LS, CP)
T10_19_WALLS: Dict[Tuple[float, float, bool], Tuple[float, ...]] = {
    (0.10, 4.0, True): (0.015, 0.020, 0.75, 0.005, 0.015, 0.020),
    (0.10, 6.0, True): (0.010, 0.015, 0.40, 0.004, 0.010, 0.015),
    (0.25, 4.0, True): (0.009, 0.012, 0.60, 0.003, 0.009, 0.012),
    (0.25, 6.0, True): (0.005, 0.010, 0.30, 0.0015, 0.005, 0.010),
    (0.10, 4.0, False): (0.008, 0.015, 0.60, 0.002, 0.008, 0.015),
    (0.10, 6.0, False): (0.006, 0.010, 0.30, 0.002, 0.006, 0.010),
    (0.25, 4.0, False): (0.003, 0.005, 0.25, 0.001, 0.003, 0.005),
    (0.25, 6.0, False): (0.002, 0.004, 0.20, 0.001, 0.002, 0.004),
}

LB_PER_N = 1.0 / 4.4482216152605
IN_PER_M = 1.0 / 0.0254
PSI_PER_PA = 1.0 / 6894.757293168


def ratios_si(As_t: float, As_c: float, fy: float, P: float, tw: float, lw: float, fc: float, V: float):
    """The table's two conditions from SI values (m, m2, Pa, N; P compression positive)."""
    axial = ((As_t - As_c) * fy + P) / (tw * lw * fc)
    shear = abs(V) * LB_PER_N / (tw * IN_PER_M * lw * IN_PER_M * math.sqrt(fc * PSI_PER_PA))
    return axial, shear


def table_10_19(axial: float, shear: float, boundary: str = "Not confined") -> Tuple[float, ...]:
    """(a, b, c, IO, LS, CP) for the two ratios and the boundary ("Confined", "Partial", "Not
    confined")."""
    conf = boundary in ("Confined", "Partial")
    ta = min(max((axial - 0.10) / 0.15, 0.0), 1.0)
    ts = min(max((shear - 4.0) / 2.0, 0.0), 1.0)
    v00 = T10_19_WALLS[(0.10, 4.0, conf)]
    v01 = T10_19_WALLS[(0.10, 6.0, conf)]
    v10 = T10_19_WALLS[(0.25, 4.0, conf)]
    v11 = T10_19_WALLS[(0.25, 6.0, conf)]
    out = tuple((1 - ta) * (1 - ts) * a + (1 - ta) * ts * b + ta * (1 - ts) * c + ta * ts * d
                for a, b, c, d in zip(v00, v01, v10, v11))
    if boundary == "Partial":
        out = tuple(x * 0.8 for x in out)
    return out


def level(theta_p: float, crit: Tuple[float, ...]) -> str:
    """The performance range of a plastic rotation: "<IO", "IO to LS", "LS to CP", ">CP"."""
    io, ls, cp = crit[3], crit[4], crit[5]
    t = abs(theta_p)
    return "<IO" if t <= io else "IO to LS" if t <= ls else "LS to CP" if t <= cp else ">CP"


# ------------------------------------------------------------------ P-M3 wall hinges (22 Dec 2026)
def wall_section(lw: float, t: float, y_bars, A_bars, fc: float, fy: float, Es: float = 200e9):
    """The wall's section for its strength (interaction.ColumnSection, SI): lw along local 2, t across;
    the bars at ``y_bars`` along the wall (m) with areas ``A_bars`` (m2) on its centre line."""
    from .interaction import ColumnSection
    out = [(-lw / 2, -t / 2), (lw / 2, -t / 2), (lw / 2, t / 2), (-lw / 2, t / 2)]
    bars = [(float(y), 0.0, float(A)) for y, A in zip(y_bars, A_bars) if A > 0]
    return ColumnSection(out, bars, fc, fy, Es or 200e9, name="wall")


def nominal_at(cs, P: float, theta: float):
    """(Mn >= 0 N m, bars' area in tension, in compression) of section ``cs`` at the axial force P
    (N, compression +), the compression side towards ``theta`` (0: + local 2), ACI rectangular block
    (eps_cu 0.003, phi 1)."""
    from .interaction import EPS_CU, section_point
    size = max(max(abs(p[0]) for p in cs.outline), max(abs(p[1]) for p in cs.outline))
    lo, hi = 1e-6, 50.0 * size
    if P <= section_point(cs, theta, lo)[0]:
        c = lo
    elif P >= section_point(cs, theta, hi)[0]:
        c = hi
    else:
        for _ in range(80):
            c = 0.5 * (lo + hi)
            if section_point(cs, theta, c)[0] < P:
                lo = c
            else:
                hi = c
        c = 0.5 * (lo + hi)
    _P, M2, M3, _e = section_point(cs, theta, c)
    n = (math.cos(theta), math.sin(theta))
    top = max(p[0] * n[0] + p[1] * n[1] for p in cs.outline)
    At = Ac = 0.0
    for y2, y3, A in cs.bars:
        eps = EPS_CU * (c - (top - (y2 * n[0] + y3 * n[1]))) / c
        if eps < 0:
            At += A
        else:
            Ac += A
    return abs(M3 * math.cos(theta) + M2 * math.sin(theta)), At, Ac


def pm_table(cs, n: int = 48):
    """(P (N, compression +, increasing), Mn+ (P), Mn- (P)) of the wall section in M3 (the P-M
    interaction a P-M3 wall hinge follows)."""
    from .interaction import section_point
    size = max(max(abs(p[0]) for p in cs.outline), max(abs(p[1]) for p in cs.outline))
    cs_ = [size * 1e-4 * (50.0 / 1e-4) ** (k / (n - 1)) for k in range(n)]
    sides = []
    for th in (0.0, math.pi):
        pts = sorted((section_point(cs, th, c)[0], abs(section_point(cs, th, c)[2])) for c in cs_)
        sides.append(pts)
    P = sorted({round(p, 6) for side in sides for p, _m in side})

    def at(side, x):
        for (p0, m0), (p1, m1) in zip(side, side[1:]):
            if p0 <= x <= p1:
                return m0 if p1 == p0 else m0 + (m1 - m0) * (x - p0) / (p1 - p0)
        return side[0][1] if x < side[0][0] else side[-1][1]
    return P, [at(sides[0], x) for x in P], [at(sides[1], x) for x in P]


def table_shear(Mn: float, h_above: float) -> float:
    """The shear for Table 10-19's second condition (N): the lateral force, uniform over the wall's
    height above the section, that develops ``Mn`` there - 2 Mn / h_above (the reading of 10.7.2.4.1's
    cantilever-wall design shear taken here); 0 with no height."""
    return 2.0 * Mn / h_above if h_above > 0 else 0.0


# ------------------------------------------------------------------ shear-controlled walls (22 Dec 2026)
# ASCE 41-17 Table 10-20 (i) (p. 170, page image checked; Errata 1-4 change Table 10-5 only): by
# ((As - A's) fyE + P) / (tw lw f'cE) <= 0.05 or > 0.05 -> d, e, g (total drift %), c, f (ratios), IO,
# LS, CP (total drift %).  Note b: the axial load must be <= 0.15 Ag f'cE, else force-controlled.
T10_20_WALLS = {True: (1.0, 2.0, 0.4, 0.20, 0.6, 0.40, 1.5, 2.0),
                False: (0.75, 1.0, 0.4, 0.0, 0.6, 0.40, 0.75, 1.0)}


def table_10_20(axial: float) -> Tuple[float, ...]:
    """(d, e, g, c, f, IO, LS, CP) of Table 10-20 (i) for the axial ratio (drifts in %)."""
    return T10_20_WALLS[axial <= 0.05 + 1e-12]


def shear_strength_aci(fc: float, fyt: float, rho_t: float, lw: float, tw: float, hw_lw: float,
                       lam: float = 1.0) -> Tuple[float, float]:
    """(Vn N, alpha_c) of a wall by ACI 318-19 18.10.4.1 (SI: Pa, m): Vn = (alpha_c lambda sqrt(f'c) +
    rho_t fyt) Acv, Acv = lw tw, alpha_c 0.25 for hw/lw <= 1.5, 0.17 for >= 2.0, linear between; not over
    0.83 sqrt(f'c) Acw for one vertical wall segment (18.10.4.4) - sqrt(f'c) in MPa."""
    fcm = fc / 1e6
    ac = 0.25 if hw_lw <= 1.5 else 0.17 if hw_lw >= 2.0 else 0.25 + (0.17 - 0.25) * (hw_lw - 1.5) / 0.5
    Acv = lw * tw
    vn = (ac * lam * math.sqrt(fcm) + rho_t * fyt / 1e6) * Acv * 1e6
    return min(vn, 0.83 * math.sqrt(fcm) * Acv * 1e6), ac


def drift_level(drift_pct: float, crit: Tuple[float, ...]) -> str:
    """The range of a total drift (%) against Table 10-20's IO, LS, CP (the last three of ``crit``)."""
    io, ls, cp = crit[-3:]
    t = abs(drift_pct)
    return "<IO" if t <= io else "IO to LS" if t <= ls else "LS to CP" if t <= cp else ">CP"
