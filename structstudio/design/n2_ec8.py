"""Target displacement of a pushover by EN 1998-1:2004 4.3.3.4.2.6 and Annex B (informative), the N2
method - read from the standard (BS EN 1998-1:2004 incorporating corrigendum AC1; EN-1998-1-2004.pdf
PDF pages 217-220, printed pages 215-218; 22 Dec 2026):

* B.1: normalised lateral forces F_i = m_i Phi_i, Phi normalised to 1 at the control node n
  (F_n = m_n), m_i the mass of storey i;
* B.2, (B.2), (B.3): m* = sum m_i Phi_i = sum F_i;  Gamma = m* / sum m_i Phi_i^2 = sum F_i / sum (F_i^2/m_i);
* (B.4), (B.5): F* = F_b / Gamma, d* = d_n / Gamma;
* B.3, (B.6): elastic-perfectly plastic idealisation, Fy* = the base shear at the formation of the plastic
  mechanism, equal areas: d_y* = 2 (d_m* - E_m* / Fy*), E_m* the deformation energy to d_m*;
* B.4, (B.7): T* = 2 pi sqrt(m* d_y* / Fy*);
* B.5, (B.8): d_et* = Se(T*) (T*/2 pi)^2;
  a) T* < Tc: Fy*/m* >= Se(T*): d_t* = d_et* (B.9); else d_t* = d_et*/q_u (1 + (q_u - 1) Tc/T*) >= d_et*
     (B.10), q_u = Se(T*) m* / Fy* (B.11); [AC1] d_t* need not exceed 3 d_et*;
  b) T* >= Tc: d_t* = d_et* (B.12);
  iterative procedure (optional): steps 2 to 4 repeated with d_t* (and its Fy*) in place of d_m*;
* B.6, (B.13): d_t = Gamma d_t*;
* 4.3.3.4.2.3(1): the capacity curve to 150 % of the target displacement.

Program's choices (said in the notes): "the formation of the plastic mechanism" is taken at the peak
base shear of the curve (or at its last point, or iterated); Phi from the push's own load per level (the
lateral forces of the push and the lumped masses, summed per level: B.1 read backwards) - a push whose
forces are not proportional to mass times a shape still gives Phi_i = F_i / m_i; Se is the user's elastic
spectrum function (g) and Tc is typed (Tables 3.2 / 3.3 or the National Annex).

A tool for the engineer: not a certified assessment."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

G = 9.80665


@dataclass
class Transform:
    m_star: float  # kg
    gamma: float
    phi: List[float]
    z: List[float]
    control: int  # index of the control level


def transformation(z: Sequence[float], force: Sequence[float], mass: Sequence[float], control_z: float,
                   tol: float = 1e-6) -> Transform:
    """(B.1)-(B.3) from the push's force and mass per level (SI) and the control level's height."""
    z, F, M = list(map(float, z)), list(map(float, force)), list(map(float, mass))
    if not z:
        raise ValueError("the push has no lateral load and mass per level")
    span = max(max(z) - min(z), 1.0)
    n = min(range(len(z)), key=lambda i: abs(z[i] - control_z))
    if abs(z[n] - control_z) > max(tol * span, 1e-6):
        raise ValueError("the control joint is not at a level with mass: choose it at the roof (4.3.3.4.2.3(2))")
    for i in range(len(z)):
        if F[i] != 0.0 and M[i] <= 0.0:
            raise ValueError(f"a lateral load at z = {z[i]:.4g} m where there is no mass: Phi = F/m (B.1) cannot "
                             "be worked out (load the push at the masses: 4.3.3.4.2.2(2)P)")
    if M[n] <= 0 or F[n] == 0:
        raise ValueError("no load or no mass at the control level: (B.1) normalises Phi to 1 there")
    ref = F[n] / M[n]
    phi = [(F[i] / M[i] / ref) if M[i] > 0 else 0.0 for i in range(len(z))]
    m_star = sum(M[i] * phi[i] for i in range(len(z)))
    den = sum(M[i] * phi[i] ** 2 for i in range(len(z)))
    if m_star <= 0 or den <= 0:
        raise ValueError("m* or sum m Phi^2 is not positive: check the push's load pattern")
    return Transform(m_star, m_star / den, phi, z, n)


def _area(D, V, d_end) -> float:
    from .target_dpt1303 import _area as a
    return a(D, V, d_end)


def _f_at(D, V, d) -> float:
    from .target_dpt1303 import _interp_v
    return _interp_v(D, V, d)


@dataclass
class N2Result:
    dt: float  # m (MDOF control node)
    dt_star: float
    det_star: float
    T_star: float
    Se: float  # g
    Fy_star: float  # N
    dy_star: float  # m
    dm_star: float
    Em_star: float
    qu: Optional[float]
    m_star: float
    gamma: float
    case: str  # "elastic (B.9)" | "(B.10)" | "(B.12)"
    iterations: int
    capped: bool = False  # d_t* limited to 3 d_et* (AC1)
    dt_uncapped: Optional[float] = None
    notes: List[str] = field(default_factory=list)


def target(D: Sequence[float], V: Sequence[float], tr: Transform, se_of, Tc: float, mechanism: str = "peak",
           cap_3: bool = True, g: float = G, tol: float = 1e-6, max_iter: int = 100) -> N2Result:
    """The N2 target displacement for the MDOF capacity curve (D control displacement m >= 0 increasing,
    V base shear N >= 0) with the transformation ``tr``, ``se_of(T)`` -> Se in g (5 % elastic spectrum),
    the corner period Tc (s); ``mechanism``: "peak" (d_m* at the peak base shear), "end" (the last point)
    or "iterate" (the optional iteration of B.5, from the peak)."""
    D, V = list(map(float, D)), list(map(float, V))
    if len(D) < 3 or max(V) <= 0 or max(D) <= 0:
        raise ValueError("the pushover curve has too few points or no base shear")
    if not (Tc > 0):
        raise ValueError("type Tc of the spectrum (EN 1998-1 Tables 3.2 / 3.3, or the National Annex)")
    gam, ms = tr.gamma, tr.m_star
    ds = [d / gam for d in D]
    Fs = [v / gam for v in V]
    kpk = max(range(len(Fs)), key=lambda i: Fs[i])
    dm = ds[kpk] if mechanism in ("peak", "iterate") else ds[-1]
    notes = []
    res = None
    for it in range(1, max_iter + 1):
        Fy = _f_at(ds, Fs, dm)
        if Fy <= 0:
            raise ValueError("no base shear at d_m*")
        Em = _area(ds, Fs, dm)
        dy = 2.0 * (dm - Em / Fy)
        if not dy > 0:
            raise ValueError("d_y* (B.6) is not positive: the curve to d_m* has no elastic part")
        T = 2 * math.pi * math.sqrt(ms * dy / Fy)
        Se = float(se_of(T))
        if not (Se > 0):
            raise ValueError(f"Se at T* = {T:.4g} s is not above 0: check the spectrum")
        det = Se * g * (T / (2 * math.pi)) ** 2
        qu, capped, unc = None, False, None
        if T < Tc:
            if Fy / ms >= Se * g:
                dts, kind = det, "elastic (B.9)"
            else:
                qu = Se * g * ms / Fy
                dts = max(det / qu * (1.0 + (qu - 1.0) * Tc / T), det)
                kind = "(B.10)"
                if cap_3 and dts > 3 * det:
                    capped, unc, dts = True, dts, 3 * det
        else:
            dts, kind = det, "(B.12)"
        res = N2Result(gam * dts, dts, det, T, Se, Fy, dy, dm, Em, qu, ms, gam, kind, it, capped,
                       gam * unc if unc is not None else None, notes)
        if mechanism != "iterate":
            break
        new = min(dts, ds[-1])
        if dts > ds[-1] and "beyond" not in " ".join(notes):
            notes.append("d_t* is beyond the curve: the iteration uses its last point")
        if abs(new - dm) <= tol * max(abs(dm), 1e-9):
            break
        dm = new
    else:
        notes.append("the iteration did not settle: the last trial is shown")
    if res.dt > D[-1] * 1.0:
        notes.append("the target displacement is beyond the capacity curve")
    if D[-1] < 1.5 * res.dt:
        notes.append(f"the curve ends at {D[-1]:.4g} m, below 1.5 dt = {1.5 * res.dt:.4g} m (4.3.3.4.2.3(1)): push "
                     "further")
    return res
