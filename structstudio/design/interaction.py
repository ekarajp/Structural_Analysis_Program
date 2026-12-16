"""Interaction diagram of a reinforced concrete column (Design > Concrete Frame Design >
Interaction Diagram): the P-M2-M3 capacity of its section with its bars, by strain
compatibility (ACI 318-19 22.2): plane sections, concrete strain 0.003 at the extreme
compression fibre, the equivalent rectangular stress block 0.85 f'c over a = beta1 c (22.2.2.4),
the bars elastic - perfectly plastic (fs = Es eps, |fs| <= fy, the concrete they displace
taken off in compression).  The design strength is phi times the nominal one: phi 0.65 (ties) or
0.75 (spiral) when compression-controlled, 0.90 when tension-controlled, straight between
(Table 21.2.2, eps_ty = fy / Es); the axial strength is capped at phi Pn,max = phi 0.80 Po
(ties) or phi 0.85 Po (spiral), Po = 0.85 f'c (Ag - Ast) + fy Ast (22.4.2).

The surface is built from neutral axes at ``n_theta`` angles and ``n_c`` depths.  A demand
(Pu, Mu2, Mu3) is compared with the capacity on the ray from the origin through it, in the
meridian of its moment's direction (the surface cut by the plane through the P axis and that
direction); the ratio is |demand| / |capacity on the ray|.  Unless the bars are symmetric about
both axes, the four signs of (M2, M3) are tried and the largest ratio is taken (the sign
convention of the frame's moments is then not needed).

Units: SI (N, m) inside; the section in metres about its centre, y2 along local 2 (the
depth t3), y3 along local 3 (the width t2).  M3 = sum F y2, M2 = sum F y3, compression
positive.  Composite (steel inside) and Section Designer sections are not done yet."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

EPS_CU = 0.003


@dataclass
class ColumnSection:
    outline: List[Tuple[float, float]]  # (y2, y3), m, counter-clockwise
    bars: List[Tuple[float, float, float]]  # (y2, y3, area m2)
    fc: float  # Pa
    fy: float  # Pa
    Es: float = 200e9
    spiral: bool = False
    name: str = ""
    notes: List[str] = field(default_factory=list)
    sizes: List[str] = field(default_factory=list)  # the bars' size names, as ``bars`` (2026-12-16)

    @property
    def Ag(self) -> float:
        return abs(_poly_area_centroid(self.outline)[0])

    @property
    def Ast(self) -> float:
        return float(sum(b[2] for b in self.bars))


def bars_text(sec) -> str:
    """(2026-12-16, owner's ask) The bars of a section as written in the drawings: "4-DB20 + 4-DB16"
    (sizes from the largest; without names: "8 bars")."""
    sizes = list(getattr(sec, "sizes", None) or [])
    if not sizes or len(sizes) != len(sec.bars):
        return f"{len(sec.bars)} bars"
    area = {}
    count = {}
    for (_y2, _y3, A), n in zip(sec.bars, sizes):
        count[n] = count.get(n, 0) + 1
        area[n] = A
    return " + ".join(f"{count[n]}-{n}" for n in sorted(count, key=lambda n: (-area[n], n)))


def beta1(fc: float) -> float:
    """ACI 318-19 Table 22.2.2.4.3 (fc in Pa)."""
    f = fc / 1e6
    if f <= 28.0:
        return 0.85
    return max(0.65, 0.85 - 0.05 * (f - 28.0) / 7.0)


def _poly_area_centroid(P) -> Tuple[float, float, float]:
    if len(P) < 3:
        return 0.0, 0.0, 0.0
    A = cx = cy = 0.0
    n = len(P)
    for i in range(n):
        x0, y0 = P[i]
        x1, y1 = P[(i + 1) % n]
        c = x0 * y1 - x1 * y0
        A += c
        cx += (x0 + x1) * c
        cy += (y0 + y1) * c
    A *= 0.5
    if abs(A) < 1e-18:
        return 0.0, 0.0, 0.0
    return A, cx / (6 * A), cy / (6 * A)


def _clip(P, n, d):
    """The part of polygon P where p . n >= d (Sutherland-Hodgman, one half-plane)."""
    out = []
    m = len(P)
    for i in range(m):
        a, b = P[i], P[(i + 1) % m]
        da, db = a[0] * n[0] + a[1] * n[1] - d, b[0] * n[0] + b[1] * n[1] - d
        if da >= 0:
            out.append(a)
        if (da >= 0) != (db >= 0):
            t = da / (da - db)
            out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    return out


def phi_factor(eps_t: float, eps_ty: float, spiral: bool) -> float:
    """ACI 318-19 Table 21.2.2 (eps_t: net tensile strain, tension positive)."""
    pc = 0.75 if spiral else 0.65
    if eps_t <= eps_ty:
        return pc
    if eps_t >= eps_ty + 0.003:
        return 0.90
    return pc + (0.90 - pc) * (eps_t - eps_ty) / 0.003


def section_point(sec: ColumnSection, theta: float, c: float) -> Tuple[float, float, float, float]:
    """(Pn, Mn2, Mn3, eps_t) for the neutral axis normal to the direction ``theta`` (the
    compression side towards it) at depth ``c`` from the extreme compression fibre."""
    n = (math.cos(theta), math.sin(theta))
    proj = [p[0] * n[0] + p[1] * n[1] for p in sec.outline]
    top = max(proj)
    a = beta1(sec.fc) * c
    P = M2 = M3 = 0.0
    if a > 0:
        blk = _clip(sec.outline, n, top - a)
        A, c2, c3 = _poly_area_centroid(blk)
        A = abs(A)
        Cc = 0.85 * sec.fc * A
        P += Cc
        M3 += Cc * c2
        M2 += Cc * c3
    eps_t = -math.inf
    for y2, y3, As in sec.bars:
        dist = top - (y2 * n[0] + y3 * n[1])  # from the extreme compression fibre
        eps = EPS_CU * (c - dist) / c  # compression positive
        fs = max(-sec.fy, min(sec.fy, sec.Es * eps))
        if a > 0 and dist <= a:
            fs -= 0.85 * sec.fc  # the concrete the bar takes the place of
        F = fs * As
        P += F
        M3 += F * y2
        M2 += F * y3
        eps_t = max(eps_t, -eps)
    return P, M2, M3, eps_t


@dataclass
class Surface:
    P: np.ndarray  # (n_theta, n_c) nominal, N (compression +)
    M2: np.ndarray
    M3: np.ndarray
    phi: np.ndarray
    Po: float
    Pn_max: float
    Pt: float  # nominal axial tension strength (bars yielding), N (negative)
    sec: ColumnSection

    @property
    def phi_c(self) -> float:
        return 0.75 if self.sec.spiral else 0.65


def interaction_surface(sec: ColumnSection, n_theta: int = 72, n_c: int = 60) -> Surface:
    pts = np.array(sec.outline, float)
    span = float(np.ptp(pts, axis=0).max())
    eps_ty = sec.fy / sec.Es
    # depths: from a sliver (the bars in tension) to far past the section (all in compression)
    cs = np.concatenate([np.geomspace(0.01 * span, 1.0 * span, n_c - 10), np.linspace(1.1 * span, 6.0 * span, 10)])
    thetas = np.linspace(0.0, 2 * math.pi, n_theta, endpoint=False)
    P = np.zeros((n_theta, len(cs)))
    M2, M3, PH = np.zeros_like(P), np.zeros_like(P), np.zeros_like(P)
    for i, th in enumerate(thetas):
        for j, c in enumerate(cs):
            p, m2, m3, et = section_point(sec, float(th), float(c))
            P[i, j], M2[i, j], M3[i, j] = p, m2, m3
            PH[i, j] = phi_factor(et, eps_ty, sec.spiral)
    Ast = sec.Ast
    Po = 0.85 * sec.fc * (sec.Ag - Ast) + sec.fy * Ast
    Pn_max = (0.85 if sec.spiral else 0.80) * Po
    surf = Surface(P, M2, M3, PH, Po, Pn_max, -sec.fy * Ast, sec)
    surf.thetas, surf.cs = thetas, cs
    return surf


def _raw_meridian(P, M2, M3, alpha: float):
    """The points of the surface arrays (n_theta, n_c) in the meridian of ``alpha``: for each depth
    the point where the moment's direction is alpha (interpolated between the angles)."""
    ang = np.arctan2(M2, M3)
    mag = np.hypot(M2, M3)
    nth, nc = P.shape
    outP, outM = [], []
    for j in range(nc):
        best = None
        for i in range(nth):
            k = (i + 1) % nth
            a0, a1 = ang[i, j], ang[k, j]
            d0 = (a0 - alpha + math.pi) % (2 * math.pi) - math.pi
            d1 = (a1 - alpha + math.pi) % (2 * math.pi) - math.pi
            if mag[i, j] < 1e-9 * (1 + abs(P[i, j])) or mag[k, j] < 1e-9 * (1 + abs(P[k, j])):
                continue
            if d0 == 0 or (d0 < 0 <= d1 and d1 - d0 < math.pi):
                t = 0.0 if d0 == 0 else -d0 / (d1 - d0)
                p = P[i, j] + t * (P[k, j] - P[i, j])
                m2 = M2[i, j] + t * (M2[k, j] - M2[i, j])
                m3 = M3[i, j] + t * (M3[k, j] - M3[i, j])
                mm = m2 * math.sin(alpha) + m3 * math.cos(alpha)
                if mm >= 0 and (best is None or mm > best[1]):
                    best = (p, mm)
        if best is not None:
            outP.append(best[0])
            outM.append(best[1])
    return outP, outM


def meridian(surf: Surface, alpha: float, factored: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """The capacity curve in the plane of the P axis and the moment direction ``alpha`` (M3 axis
    = 0, M2 axis = pi/2): (P, M) with M >= 0 the moment along alpha, from the axial tension
    strength to the compression cap, the points in order of the neutral axis depth.  A composite
    surface (AISC 360): :func:`structstudio.design.composite.meridian`."""
    if getattr(surf, "composite", False):
        from .composite import meridian as composite_meridian
        return composite_meridian(surf, alpha, factored)
    if factored:
        P = surf.phi * surf.P
        M2, M3 = surf.phi * surf.M2, surf.phi * surf.M3
    else:
        P, M2, M3 = surf.P, surf.M2, surf.M3
    outP, outM = _raw_meridian(P, M2, M3, alpha)
    pt = (0.9 if factored else 1.0) * surf.Pt
    # the compression end: phi Pn,max (factored) or Po (nominal)
    cap = surf.phi_c * surf.Pn_max if factored else surf.Po
    P_ = np.array([pt] + outP)
    M_ = np.array([0.0] + outM)
    order = np.argsort(P_, kind="stable")
    P_, M_ = P_[order], M_[order]
    keep = P_ <= cap + 1e-9 * max(abs(cap), 1.0)
    Pk, Mk = list(P_[keep]), list(M_[keep])
    above = np.where(~keep)[0]
    if len(above) and above[0] > 0:  # the curve passes the cap: its moment there
        i = above[0]
        t = (cap - P_[i - 1]) / (P_[i] - P_[i - 1])
        Pk.append(cap)
        Mk.append(M_[i - 1] + t * (M_[i] - M_[i - 1]))
    Pk.append(cap)
    Mk.append(0.0)
    return np.array(Pk), np.array(Mk)


def ratio(surf: Surface, Pu: float, Mu2: float, Mu3: float) -> float:
    """|demand| / |capacity| along the ray from the origin (in the meridian of the demand's
    moment direction); for bars not symmetric about both axes the largest of the four signs."""
    if getattr(surf, "composite", False):
        from .composite import _doubly_symmetric
        sym = _doubly_symmetric(surf.sec)
    else:
        sym = symmetric(surf.sec)
    signs = [(1, 1)] if sym else [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    return max(_ratio_one(surf, Pu, s2 * Mu2, s3 * Mu3) for s2, s3 in signs)


def _ratio_one(surf, Pu, Mu2, Mu3) -> float:
    m = math.hypot(Mu2, Mu3)
    alpha = math.atan2(Mu2, Mu3) if m > 0 else 0.0
    P, M = meridian(surf, alpha, True)
    # the closed region: the curve (M >= 0) and the P axis; the ray (t Pu, t m)
    d = np.array([Pu, m], float)
    nd = float(np.hypot(*d))
    if nd == 0:
        return 0.0
    best = None
    for k in range(len(P) - 1):
        a = np.array([P[k], M[k]])
        b = np.array([P[k + 1], M[k + 1]])
        e = b - a
        den = d[0] * e[1] - d[1] * e[0]
        if abs(den) < 1e-30:
            continue
        t = (a[0] * e[1] - a[1] * e[0]) / den
        u = (a[0] * d[1] - a[1] * d[0]) / den
        if t > 0 and -1e-9 <= u <= 1 + 1e-9 and (best is None or t < best):
            best = t
    if best is None:
        return math.inf
    return 1.0 / best


def symmetric(sec: ColumnSection, tol: float = 1e-6) -> bool:
    def has(y2, y3, A):
        return any(abs(b[0] - y2) < tol and abs(b[1] - y3) < tol and abs(b[2] - A) < 1e-12 for b in sec.bars)
    return all(has(-b[0], b[1], b[2]) and has(b[0], -b[1], b[2]) for b in sec.bars)


# ------------------------------------------------------------------------- from the model
class NotSupported(ValueError):
    pass


def column_section(model, frame: str, r=None) -> ColumnSection:
    """The section of column ``frame`` with its bars (its own or ``r``), SI."""
    from ..model.reinforcement import _column_layout, composite_steel, is_round
    f = model.frames[frame]
    sec = model.frame_sections.get(f.section)
    if sec is None or not sec.t3:
        raise NotSupported(f"{frame}: no section with a size")
    if r is None:
        r = getattr(f, "reinforcement", None)
        r = model.design.column_reinforcement.get(r) if isinstance(r, str) else r
        if r is None:
            from ..model.column_rebar import own_bars
            r = own_bars(f)
    if r is None:
        raise NotSupported(f"{frame}: no column bars (Design > Concrete Frame Design > Column Rebar)")
    if sec.shape == "Section Designer":
        raise NotSupported(f"{frame}: a Section Designer section - not done yet")
    if composite_steel(model, sec.name):
        raise NotSupported(f"{frame}: a composite section (steel inside): see design_surface (AISC 360)")
    L = model.units.factor("length")
    S = model.units.factor("stress")
    lay = _column_layout(model, r, sec.name)
    if not lay or not lay[0]:
        raise NotSupported(f"{frame}: no bars to place")
    sizes = model.rebar_sizes
    bars = [(y2, y3, (sizes[sz].area if sz in sizes else 0.0) * L * L) for y2, y3, sz, _ in lay[0]]
    mat = model.materials.get(sec.material)
    bm = model.materials.get(getattr(r, "long_material", "") or "")
    if mat is None or not mat.fc:
        raise NotSupported(f"{frame}: the concrete of {sec.name} has no f'c")
    if bm is None or not bm.fy:
        raise NotSupported(f"{frame}: choose the material of the longitudinal bars (its fy)")
    if is_round(sec):
        R = sec.t3 * L / 2
        outline = [(R * math.cos(2 * math.pi * k / 96), R * math.sin(2 * math.pi * k / 96)) for k in range(96)]
    elif sec.shape in ("Rectangular", "General", "") or sec.t2:
        a, b = sec.t3 * L / 2, (sec.t2 or sec.t3) * L / 2
        outline = [(-a, -b), (a, -b), (a, b), (-a, b)]
    else:
        raise NotSupported(f"{frame}: shape {sec.shape} - not done yet")
    notes = []
    if sec.shape not in ("Rectangular", "Circular", "General", "") and not is_round(sec):
        notes.append(f"{sec.shape}: taken as its t3 x t2 rectangle")
    return ColumnSection(outline, bars, mat.fc * S, bm.fy * S, (bm.E or 200e9 / S) * S,
                         spiral=getattr(r, "ties_kind", "") == "spiral", name=sec.name, notes=notes,
                         sizes=[sz for _y2, _y3, sz, _ in lay[0]])


def design_surface(model, frame: str, r=None, prefs=None):
    """(2026-12-16) The design surface of column ``frame``: ACI 318-19 for a concrete section, AISC
    360 for an encased composite one (its length effects from the slenderness data ``prefs``, the
    model's by default: lu, k; nonsway k 1.0, sway the alignment chart)."""
    from . import composite as CP
    if not CP.is_composite(model, frame):
        return interaction_surface(column_section(model, frame, r))
    from . import slenderness as SL
    sec = CP.column_section(model, frame, r)
    lam, why = 1.0, []
    if SL.is_vertical(model, frame):
        inp = SL.column_input(model, frame, prefs)
        lu = inp.lu or SL.auto_lu(model, frame)
        Pn = sec.Pno
        for ax, sw, k in (("3", inp.sway3, inp.k3), ("2", inp.sway2, inp.k2)):
            kk = SL.k_of(model, frame, ax, sw, k)
            Pn = min(Pn, CP.axial_Pn(sec, kk * lu, ax)[0] if math.isfinite(kk) else 0.0)
            why.append(f"M{ax}: Lc {kk * lu:.2f} m" if math.isfinite(kk) else f"M{ax}: k infinite")
        lam = Pn / sec.Pno if sec.Pno > 0 else 0.0
    else:
        why.append("not vertical: no length effect taken")
    surf = CP.composite_surface(sec, lam)
    surf.notes = [f"lambda = Pn / Pno {lam:.3f} ({', '.join(why)})"]
    return surf


def column_demands(model, results, frame: str, cases: Optional[Sequence[str]] = None):
    """[(case, station, Pu, Mu2, Mu3)] SI, compression positive, at the output stations of the
    column for its load combinations (``cases``: these; default every combination, else every
    case); both values of a two-valued case."""
    F = model.units.factor("force")
    Mf = model.units.factor("moment")
    names = list(cases) if cases is not None else (list(model.load_combinations) or list(model.load_cases))
    out = []
    for cn in names:
        try:
            ff = results.frame_forces(frame, cn)
        except Exception:
            continue
        for arr in (ff.forces,) + ((ff.forces_min,) if ff.forces_min is not None else ()):
            for k, st in enumerate(ff.station):
                p, _, _, _, m2, m3 = arr[k]
                out.append((cn, float(st), -p * F, m2 * Mf, m3 * Mf))
    return out
