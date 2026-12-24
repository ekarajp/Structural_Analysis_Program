"""Hinge backbones: user (CSI style) and automatic ASCE 41 hinges, and
moment-curvature analysis of fiber sections.

The automatic hinges follow the modelling parameters a, b, c and the
acceptance criteria tabulated in ASCE/SEI 41 (Table 10-7 for RC beams,
condition i, flexure controlled; Table 9-7.1 for steel beams in flexure).
The tables are reproduced for the common cases only and interpolated
linearly, as ASCE 41 permits; the values should be checked against the
edition the project is designed to before relying on them.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from ...model.base import ModelError
from .sections import FiberSection3D

# ASCE 41-13/-17 Table 10-7, RC beams, condition i (flexure):
# ((rho - rho')/rho_bal, conforming, V/(bw d sqrt(f'c [psi]))) -> (a, b, c, IO, LS, CP)
_RC_BEAM = {
    (0.0, True, 3.0): (0.025, 0.05, 0.2, 0.010, 0.025, 0.05),
    (0.0, True, 6.0): (0.020, 0.04, 0.2, 0.005, 0.020, 0.04),
    (0.5, True, 3.0): (0.020, 0.03, 0.2, 0.005, 0.020, 0.03),
    (0.5, True, 6.0): (0.015, 0.02, 0.2, 0.005, 0.015, 0.02),
    (0.0, False, 3.0): (0.020, 0.03, 0.2, 0.005, 0.020, 0.03),
    (0.0, False, 6.0): (0.010, 0.015, 0.2, 0.0015, 0.010, 0.015),
    (0.5, False, 3.0): (0.010, 0.015, 0.2, 0.005, 0.010, 0.015),
    (0.5, False, 6.0): (0.005, 0.010, 0.2, 0.0015, 0.005, 0.010),
}


def asce41_rc_beam(rho_ratio: float, conforming: bool, shear_index: float) -> Tuple[float, ...]:
    """(a, b, c, IO, LS, CP) for an RC beam; ``rho_ratio`` = (rho - rho')/rho_bal,
    ``shear_index`` = V / (bw d sqrt(f'c)) with f'c in psi (ASCE 41 units)."""
    r = min(max(rho_ratio, 0.0), 0.5)
    v = min(max(shear_index, 3.0), 6.0)
    tr = (r - 0.0) / 0.5
    tv = (v - 3.0) / 3.0
    vals = []
    for k in range(6):
        p00 = _RC_BEAM[(0.0, conforming, 3.0)][k]
        p01 = _RC_BEAM[(0.0, conforming, 6.0)][k]
        p10 = _RC_BEAM[(0.5, conforming, 3.0)][k]
        p11 = _RC_BEAM[(0.5, conforming, 6.0)][k]
        vals.append((1 - tr) * ((1 - tv) * p00 + tv * p01) + tr * ((1 - tv) * p10 + tv * p11))
    return tuple(vals)


def asce41_steel_beam(theta_y: float, compactness: float = 0.0) -> Tuple[float, ...]:
    """(a, b, c, IO, LS, CP) for a steel beam in flexure (ASCE 41 Table 9-7.1).
    ``compactness`` 0 = seismically compact (a = 9 theta_y ...), 1 = non-compact
    (a = 4 theta_y ...), interpolated in between."""
    t = min(max(compactness, 0.0), 1.0)
    comp = (9.0, 11.0, 0.6, 1.0, 9.0, 11.0)
    nonc = (4.0, 6.0, 0.2, 0.25, 3.0, 4.0)
    v = [(1 - t) * x + t * y for x, y in zip(comp, nonc)]
    return (v[0] * theta_y, v[1] * theta_y, v[2], v[3] * theta_y, v[4] * theta_y, v[5] * theta_y)


def i_plastic_modulus(d: float, bf: float, tf: float, tw: float) -> float:
    return bf * tf * (d - tf) + tw * (d - 2 * tf) ** 2 / 4.0


def csi_points_from_abc(My: float, a: float, b: float, c: float, hardening: float, theta_y: float = 0.0):
    """CSI backbone B C D E (plastic deformation, force) from ASCE 41 a, b, c.
    ``hardening``: force increase B -> C as a fraction of My."""
    return [(0.0, My), (a, My * (1.0 + hardening)), (a, c * My), (b, c * My)]


# ----------------------------------------------------------------------------
def moment_curvature(section: FiberSection3D, axial: float = 0.0, axis: str = "z", kappa_max: float = 0.1,
                     n: int = 200, eps_cu: Optional[float] = None) -> Dict[str, np.ndarray]:
    """Moment-curvature of a fiber section under constant axial force (tension +).

    ``axis`` "z": bending Mz (CSI M3), "y": My (CSI -M2).  Stops at
    ``kappa_max`` or when the extreme concrete fiber strain reaches ``eps_cu``
    (compression, positive number).  Returns curvature, moment, axial strain."""
    sec = section.copy()
    sec.reset()
    j = 1 if axis == "z" else 2
    e = np.zeros(4)
    ks, M, E0 = [0.0], [0.0], [0.0]
    for kap in np.linspace(0.0, kappa_max, n + 1)[1:]:
        e[j] = kap
        for _ in range(50):
            s, k = sec.set_trial(e)
            r = axial - s[0]
            if abs(r) <= 1e-9 * (abs(axial) + abs(s[0]) + 1.0) + 1e-6:
                break
            e[0] += r / k[0, 0] if k[0, 0] else 0.0
        sec.commit()
        ks.append(kap)
        M.append(s[j])
        E0.append(e[0])
        if eps_cu is not None:
            emin = min(float(np.min(g[3])) for g in sec.fiber_states() if g[0].startswith("Concrete")) \
                if any(g[0].startswith("Concrete") for g in sec.fiber_states()) else 0.0
            if emin <= -abs(eps_cu):
                break
    return {"curvature": np.array(ks), "moment": np.array(M), "axial_strain": np.array(E0)}


def yield_and_ultimate(mc: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Bilinear idealisation (equal area up to the peak) of a moment-curvature curve."""
    k, m = mc["curvature"], np.abs(mc["moment"])
    ip = int(np.argmax(m))
    Mu, ku = float(m[ip]), float(k[ip])
    # equal energy bilinear: initial slope from the first points
    K0 = m[1] / k[1] if k[1] > 0 else 0.0
    area = float(np.trapezoid(m[: ip + 1], k[: ip + 1])) if hasattr(np, "trapezoid") else float(np.trapz(m[: ip + 1], k[: ip + 1]))
    # area under the bilinear curve: My ku - My^2 / (2 K0) = area -> smaller root
    disc = ku * ku - 2.0 * area / K0 if K0 > 0 else -1.0
    My = K0 * (ku - math.sqrt(disc)) if disc >= 0 else Mu
    if My <= 0 or My > Mu or not np.isfinite(My):
        My = Mu
    return {"My": My, "phi_y": My / K0 if K0 else 0.0, "Mu": Mu, "phi_u": ku, "EI_eff": K0}


def curve_problem(points) -> str:
    """(23 Dec 2026, Codex P3-03) What is wrong with a typed curve [(deformation, force)] from B on; "" when nothing is.
    (Before: a deformation going back was moved forward without a word, no yield force stopped the case unexplained.)"""
    d = [abs(float(p[0])) for p in points]
    f = [abs(float(p[1])) for p in points]
    if not f or f[0] <= 0.0:
        return "its yield force (point B) must be over 0"
    for k in range(1, len(d)):
        if d[k] < d[k - 1] - 1e-9 * max(d):
            return f"the deformation of point {k + 1} from B is less than that of the one before ({points[k][0]:g} after {points[k - 1][0]:g})"
    return ""


HINGE_LENGTH_RULES = {"": "User Defined", "REL": "Part of the member's length", "PP1992": "Paulay & Priestley 1992, Eq. 3.60",
                      "PCK2007": "Priestley, Calvi & Kowalsky 2007, Eq. 4.30-4.31"}


def plastic_hinge_length(rule: str, Lc: float, db: float, fy: float, fu: float = 0.0, fye: float = 0.0):
    """(22 Dec 2026) Plastic hinge length of a concrete member (SI: m, Pa) and a note of its source.

    PP1992 - Paulay & Priestley (1992) Eq. 3.60: lp = 0.08 l + 0.022 db fy (fy in MPa), l the length
    from the critical section to the point of contraflexure.
    PCK2007 - Priestley, Calvi & Kowalsky (2007) Eq. 4.30, 4.31: LSP = 0.022 fye dbl (MPa);
    Lp = k LC + LSP >= 2 LSP, k = 0.2 (fu/fy - 1) <= 0.08 (fu/fy of the longitudinal bars).
    The two are not mixed: each uses only its own terms."""
    if Lc <= 0.0 or db <= 0.0 or fy <= 0.0:
        raise ValueError("the hinge length rule needs LC, the bar diameter and fy")
    if rule == "PP1992":
        lp = 0.08 * Lc + 0.022 * db * fy / 1e6
        return lp, (f"lp = 0.08 x {Lc:.3g} + 0.022 x {db * 1e3:.3g} mm x {fy / 1e6:.0f} MPa = {lp:.3g} m "
                    "(Paulay & Priestley 1992, Eq. 3.60)")
    if rule == "PCK2007":
        if not fu or fu <= 0.0:
            raise ValueError("Priestley et al. 2007 Eq. 4.31b needs fu of the bars' material")
        if fye <= 0.0:
            raise ValueError("Priestley et al. 2007 Eq. 4.30 needs fye")
        k = min(0.2 * (fu / fy - 1.0), 0.08)
        lsp = 0.022 * fye / 1e6 * db
        lp = max(k * Lc + lsp, 2.0 * lsp)
        return lp, (f"LSP = 0.022 x {fye / 1e6:.0f} MPa x {db * 1e3:.3g} mm = {lsp:.3g} m; k = {k:.3g}; "
                    f"Lp = {lp:.3g} m (Priestley, Calvi & Kowalsky 2007, Eq. 4.30, 4.31)")
    raise ValueError(f"unknown hinge length rule {rule!r}")
