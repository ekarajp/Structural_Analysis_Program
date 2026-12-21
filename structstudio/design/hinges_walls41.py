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
