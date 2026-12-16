"""Interaction diagram of an encased composite column (a steel shape in reinforced concrete, the
composite form of the section manager) by AISC 360 (the edition of Project Settings > Standards >
Steel: 360-22, 360-16 or 360-10).

* Nominal strength by the plastic stress distribution method (I1.2a): the steel shapes at Fy, the
  bars at Fysr, in tension or compression on either side of the plastic neutral axis; the
  concrete at 0.85 f'c over the whole compression side (its tension neglected), less the steel
  and bars inside it.  The surface from neutral axes at ``n_theta`` angles and ``n_c`` depths.
* Length effects (I5, I2.1b): lambda = Pn / Pno, Pno = Fy As + Fysr Asr + 0.85 f'c Ac, Pn by
  (I2-2) / (I2-3) with Pe = pi^2 (EI)eff / Lc^2; (EI)eff = Es Is + Es Isr + C1 Ec Ic,
  C1 = 0.25 + 3 (As + Asr) / Ag <= 0.7 (360-22, 360-16); 360-10: Es Is + 0.5 Es Isr + C1 Ec Ic,
  C1 = 0.1 + 2 As / (Ac + As) <= 0.3.  Ec = 0.043 wc^1.5 sqrt(f'c) MPa (wc in kg/m3 from the
  concrete's mass; outside 1500 - 2500 the material's E).  Lc = k lu about each axis, the
  smaller Pn of the two.
* Design curve (Commentary I5, Method 2 simplified): points with compression multiplied by
  lambda, then phi_c 0.75 on P and phi_b 0.90 on M; between B'' (no axial load) and C'' (the
  compression with the moment of B) the moment of B'' - the vertical line of Fig. C-I5.3; tension
  phi_t 0.90 (I2.1c) on P and M.
Units: SI (N, m); y2 along local 2, y3 along local 3, compression positive."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .interaction import NotSupported, _clip, _poly_area_centroid

EDITIONS = ("AISC 360-22", "AISC 360-16", "AISC 360-10")
PHI_C, PHI_B, PHI_T = 0.75, 0.90, 0.90
ES = 200e9  # (all three editions: 29,000 ksi / 200 000 MPa)


@dataclass
class CompositeSection:
    outline: List[Tuple[float, float]]
    bars: List[Tuple[float, float, float]]  # (y2, y3, area)
    steel: List[Tuple[List[Tuple[float, float]], float]]  # (polygon, Fy)
    fc: float
    fy: float  # Fysr of the bars
    code: str = "AISC 360-22"
    Ec: float = 0.0
    name: str = ""
    notes: List[str] = field(default_factory=list)
    Es: float = ES
    spiral: bool = False
    composite: bool = True
    sizes: List[str] = field(default_factory=list)  # the bars' size names, as ``bars``

    @property
    def Ag(self) -> float:
        return abs(_poly_area_centroid(self.outline)[0])

    @property
    def Ast(self) -> float:  # the bars (Asr)
        return float(sum(b[2] for b in self.bars))

    @property
    def As(self) -> float:
        return float(sum(abs(_poly_area_centroid(P)[0]) for P, _ in self.steel))

    @property
    def Ac(self) -> float:
        return self.Ag - self.As - self.Ast

    @property
    def Pno(self) -> float:
        """(I2-4 / I2-7) Fy As + Fysr Asr + 0.85 f'c Ac."""
        return (sum(Fy * abs(_poly_area_centroid(P)[0]) for P, Fy in self.steel) + self.fy * self.Ast
                + 0.85 * self.fc * self.Ac)

    @property
    def Pt(self) -> float:
        """(I2-8) nominal tension: Fy As + Fysr Asr (negative)."""
        return -(sum(Fy * abs(_poly_area_centroid(P)[0]) for P, Fy in self.steel) + self.fy * self.Ast)


def _inertia(P, axis: str) -> float:
    """The second moment of polygon P about the section's centre (axis "3": sum y2^2 dA)."""
    k = 0 if axis == "3" else 1
    n = len(P)
    tot = 0.0
    for i in range(n):
        a, b = P[i], P[(i + 1) % n]
        c = a[0] * b[1] - b[0] * a[1]
        u0, u1 = a[k], b[k]
        tot += (u0 * u0 + u0 * u1 + u1 * u1) * c
    return abs(tot / 12.0)


def EI_eff(sec: CompositeSection, axis: str) -> float:
    """(EI)eff of the edition (I2-5 / I2-6), about the section's centre (axis "3": M3)."""
    Is = sum(_inertia(P, axis) for P, _ in sec.steel)
    k = 0 if axis == "3" else 1
    Isr = sum(b[2] * b[k] ** 2 for b in sec.bars)
    Ig = _inertia(sec.outline, axis)
    Ic = Ig - Is - Isr
    if sec.code == "AISC 360-10":
        C1 = min(0.1 + 2.0 * sec.As / (sec.Ac + sec.As), 0.3)
        return ES * Is + 0.5 * ES * Isr + C1 * sec.Ec * Ic
    C1 = min(0.25 + 3.0 * (sec.As + sec.Ast) / sec.Ag, 0.7)
    return ES * Is + ES * Isr + C1 * sec.Ec * Ic


def axial_Pn(sec: CompositeSection, Lc: float, axis: str) -> Tuple[float, float]:
    """(Pn, Pe) of I2.1b for effective length ``Lc`` (m) about ``axis``."""
    Pno = sec.Pno
    if Lc <= 0:
        return Pno, math.inf
    Pe = math.pi ** 2 * EI_eff(sec, axis) / Lc ** 2
    if Pe <= 0:
        return 0.0, Pe
    if Pno / Pe <= 2.25:
        return Pno * 0.658 ** (Pno / Pe), Pe
    return 0.877 * Pe, Pe


def psd_point(sec: CompositeSection, theta: float, c: float) -> Tuple[float, float, float]:
    """(Pn, Mn2, Mn3) of the plastic stress distribution with the neutral axis normal to ``theta``
    (the compression side towards it) at depth ``c`` from the extreme compression fibre."""
    n = (math.cos(theta), math.sin(theta))
    top = max(p[0] * n[0] + p[1] * n[1] for p in sec.outline)
    d = top - c
    P = M2 = M3 = 0.0
    A, c2, c3 = _poly_area_centroid(_clip(sec.outline, n, d))
    A = abs(A)
    conc_A, conc_m2, conc_m3 = A, A * c2, A * c3  # (the concrete side in compression, less below)
    for poly, Fy in sec.steel:
        At, t2, t3 = _poly_area_centroid(poly)
        At = abs(At)
        Ac_, a2, a3 = _poly_area_centroid(_clip(poly, n, d))
        Ac_ = abs(Ac_)
        conc_A -= Ac_
        conc_m2 -= Ac_ * a2
        conc_m3 -= Ac_ * a3
        # compression part +Fy, tension part (the rest) -Fy
        Fc, Ft = Fy * Ac_, Fy * (At - Ac_)
        mt2 = (At * t2 - Ac_ * a2) / (At - Ac_) if At - Ac_ > 1e-18 else 0.0
        mt3 = (At * t3 - Ac_ * a3) / (At - Ac_) if At - Ac_ > 1e-18 else 0.0
        P += Fc - Ft
        M3 += Fc * a2 - Ft * mt2
        M2 += Fc * a3 - Ft * mt3
    for y2, y3, As in sec.bars:
        comp = y2 * n[0] + y3 * n[1] >= d
        F = sec.fy * As if comp else -sec.fy * As
        if comp:
            conc_A -= As
            conc_m2 -= As * y2
            conc_m3 -= As * y3
        P += F
        M3 += F * y2
        M2 += F * y3
    Cc = 0.85 * sec.fc
    P += Cc * conc_A
    M3 += Cc * conc_m2
    M2 += Cc * conc_m3
    return P, M2, M3


@dataclass
class CompositeSurface:
    P: np.ndarray  # nominal (n_theta, n_c), compression +
    M2: np.ndarray
    M3: np.ndarray
    Po: float  # Pno
    Pt: float
    lam: float  # Pn / Pno (length effects)
    sec: CompositeSection
    composite: bool = True
    notes: List[str] = field(default_factory=list)

    @property
    def phi_c(self) -> float:
        return PHI_C

    @property
    def Pn_max(self) -> float:  # (the compression end of the design curve is phi_c Pn_max)
        return self.lam * self.Po


def composite_surface(sec: CompositeSection, lam: float = 1.0, n_theta: int = 72, n_c: int = 60) -> CompositeSurface:
    pts = np.array(sec.outline, float)
    thetas = np.linspace(0.0, 2 * math.pi, n_theta, endpoint=False)
    P = np.zeros((n_theta, n_c))
    M2, M3 = np.zeros_like(P), np.zeros_like(P)
    for i, th in enumerate(thetas):
        n = (math.cos(th), math.sin(th))
        proj = pts @ np.array(n)
        h = float(proj.max() - proj.min())
        for j, c in enumerate(np.linspace(0.0, h, n_c)):
            P[i, j], M2[i, j], M3[i, j] = psd_point(sec, float(th), float(c))
    surf = CompositeSurface(P, M2, M3, sec.Pno, sec.Pt, lam, sec)
    surf.thetas = thetas
    return surf


def nominal_meridian(surf: CompositeSurface, alpha: float) -> Tuple[np.ndarray, np.ndarray]:
    from .interaction import _raw_meridian
    P, M = _raw_meridian(surf.P, surf.M2, surf.M3, alpha)
    P_ = np.array([surf.Pt] + list(P) + [surf.Po])
    M_ = np.array([0.0] + list(M) + [0.0])
    o = np.argsort(P_, kind="stable")
    return P_[o], M_[o]


def meridian(surf: CompositeSurface, alpha: float, factored: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """The curve in the plane of the P axis and the moment direction ``alpha``: nominal, or the
    design curve of Method 2 simplified (lambda, phi_c, phi_b; phi_t in tension)."""
    P, M = nominal_meridian(surf, alpha)
    if not factored:
        return P, M
    MB = float(np.interp(0.0, P, M))
    # C: the largest compression where the nominal moment is still that of B
    PC = 0.0
    for k in range(len(P) - 1, 0, -1):
        if P[k - 1] >= 0 and M[k - 1] >= MB >= M[k]:
            t = (MB - M[k - 1]) / (M[k] - M[k - 1]) if M[k] != M[k - 1] else 0.0
            PC = float(P[k - 1] + t * (P[k] - P[k - 1]))
            break
    outP, outM = [], []
    for p, m in zip(P, M):
        if p < 0:
            outP.append(PHI_T * p)
            outM.append(PHI_B * m)
    outP.append(0.0)
    outM.append(PHI_B * MB)
    f = PHI_C * surf.lam
    if PC > 0:
        outP.append(f * PC)
        outM.append(PHI_B * MB)
    for p, m in zip(P, M):
        if p > PC:
            outP.append(f * p)
            outM.append(PHI_B * m)
    return np.array(outP), np.array(outM)


# ----------------------------------------------------------------------------- the model
def column_section(model, frame: str, r=None) -> CompositeSection:
    """The encased composite section of column ``frame`` with its bars (its own or ``r``), SI."""
    from ..model.reinforcement import _column_layout, composite_code, composite_steel_parts, is_round
    f = model.frames[frame]
    sec = model.frame_sections.get(f.section)
    if sec is None or not sec.t3:
        raise NotSupported(f"{frame}: no section with a size")
    parts = composite_steel_parts(model, sec.name)
    if not parts:
        raise NotSupported(f"{frame}: no steel in {sec.name}")
    if r is None:
        r = getattr(f, "reinforcement", None)
        r = model.design.column_reinforcement.get(r) if isinstance(r, str) else r
        if r is None:
            from ..model.column_rebar import own_bars
            r = own_bars(f)
    if r is None:
        raise NotSupported(f"{frame}: no column bars (Design > Concrete Frame Design > Column Rebar)")
    L = model.units.factor("length")
    S = model.units.factor("stress")
    lay = _column_layout(model, r, sec.name)
    sizes = model.rebar_sizes
    bars = [(y2, y3, (sizes[sz].area if sz in sizes else 0.0) * L * L) for y2, y3, sz, _ in (lay[0] if lay else [])]
    mat = model.materials.get(sec.material)
    bm = model.materials.get(getattr(r, "long_material", "") or "")
    if mat is None or not mat.fc:
        raise NotSupported(f"{frame}: the concrete of {sec.name} has no f'c")
    if bars and (bm is None or not bm.fy):
        raise NotSupported(f"{frame}: choose the material of the longitudinal bars (its fy)")
    steel = []
    for P, mname in parts:
        sm = model.materials.get(mname)
        if sm is None or not sm.fy:
            raise NotSupported(f"{frame}: the steel {mname} has no Fy")
        steel.append((P, sm.fy * S))
    if is_round(sec):
        R = sec.t3 * L / 2
        outline = [(R * math.cos(2 * math.pi * k / 96), R * math.sin(2 * math.pi * k / 96)) for k in range(96)]
    else:
        a, b = sec.t3 * L / 2, (sec.t2 or sec.t3) * L / 2
        outline = [(-a, -b), (a, -b), (a, b), (-a, b)]
    fc = mat.fc * S
    notes = []
    Ec = mat.E * S if mat.E else 0.0
    wc = _density(model, mat)
    if wc and 1500.0 <= wc <= 2500.0:
        Ec = 0.043 * wc ** 1.5 * math.sqrt(fc / 1e6) * 1e6
    else:
        notes.append("Ec: the material's E (its unit weight is not 1500 - 2500 kg/m3)")
    cs = CompositeSection(outline, bars, steel, fc, (bm.fy * S) if bars else 0.0, composite_code(model), Ec,
                          sec.name, notes,
                          sizes=[sz for _y2, _y3, sz, _ in (lay[0] if lay else [])])
    if not _doubly_symmetric(cs):
        cs.notes.append("not doubly symmetric: I2.1b and Method 2 are for doubly symmetric sections")
    return cs


def _density(model, mat) -> float:
    """The concrete's mass per volume, kg/m3 (0: not known)."""
    md = getattr(mat, "mass_density", None)
    if md:
        return float(md) * model.units.factor("mass_per_volume")
    wd = getattr(mat, "weight_density", 0.0) or 0.0
    return float(wd) * model.units.factor("weight_per_volume") / 9.80665 if wd else 0.0


def _doubly_symmetric(sec: CompositeSection, tol: float = 1e-6) -> bool:
    """The bars and the steel are symmetric about both local axes (each steel corner has its
    mirror images among the steel's corners, with the same Fy)."""
    pts = [(q[0], q[1], Fy) for P, Fy in sec.steel for q in P]

    def has(y2, y3, Fy):
        return any(abs(a - y2) < tol and abs(b - y3) < tol and abs(F - Fy) <= 1e-9 * max(F, 1.0) for a, b, F in pts)
    if not all(has(-a, b, F) and has(a, -b, F) for a, b, F in pts):
        return False
    from .interaction import symmetric
    return symmetric(sec)


def is_composite(model, frame: str) -> bool:
    from ..model.reinforcement import composite_steel
    f = model.frames.get(frame)
    return f is not None and bool(composite_steel(model, f.section))
