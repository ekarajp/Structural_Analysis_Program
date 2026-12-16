"""Strength of a precast prestressed floor unit typed in by hand (Define > Deck / Precast Sections,
Manual): hollow core, solid plank or double-T with straight bonded strands, with or without a
cast-in-place topping, by ACI 318-19.  Per panel, then per metre of width.

* Section: the unit's outline less its cores (round, at mid-depth, ``cores`` equally spaced across
  the panel width) or the double-T's flange and two stems; the topping over the panel's width.
  Composite properties with the topping transformed by Ec,top / Ec,unit; Ec = 4700 sqrt(f'c)
  (19.2.2.1b, normalweight).
* Prestress: Aps = strands x area of one; fpi = (fpi / fpu) fpu, fse = fpi (1 - losses);
  e = the unit's centroid height - the strands' cover (to their centre).
* Flexure: fps by (20.3.2.3.1) with gamma_p of Table 20.3.2.3.1 (needs fse >= 0.5 fpu), rho_p =
  Aps / (b dp), f'c and beta1 of the concrete at the top (the topping's when there is one); the
  compression 0.85 f'c of each concrete over depth a of the actual section (topping, flange,
  webs between the cores) to balance Aps fps; Mn = Aps fps (dp - its centroid's depth);
  c = a / beta1, eps_t = 0.003 (dp - c) / c, phi by Table 21.2.2 with eps_ty 0.002 (21.2.2.2).
* Shear: no stirrups (hollow core, plank): phi Vn = 0.75 Vc of Table 22.5.6.2 (Aps fse >= 0.4
  Aps fpu) - the least of (0.05 lambda sqrt(f'c) + 4.8 Vu dp / Mu) bw d, (0.05 lambda sqrt(f'c) +
  4.8) bw d and 0.42 lambda sqrt(f'c) bw d, at least 0.17 lambda sqrt(f'c) bw d - with bw the
  webs (panel width less the cores; double-T: its two stems at their narrowest), d >= 0.8 h
  (22.5.2.1), sqrt(f'c) <= 8.3 MPa (22.5.3.1), lambda 1.0; fse < 0.4 fpu: 0.17 sqrt(f'c) bw d.
  Vu dp / Mu for a uniformly loaded simple span at the section, <= 1.0.  Not made: the reduced
  prestress within the transfer length (22.5.9), Vcw of untopped units over 315 mm (7.6.3.1).
* Stresses at service (24.5.2.1): the bottom fibre at mid-span, uncracked, the unit alone under
  its own weight and the topping's (unshored; shored: the composite section), the composite
  section under the loads put on later: Class U (ft <= 0.62 sqrt(f'c)), T, C - told.
Units: SI (N, m, Pa)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .interaction import _clip, _poly_area_centroid, beta1, phi_factor

PRECAST_KINDS = ("hollow_core", "solid_plank", "double_tee")
EPS_TY_PS = 0.002


def _circle(cx, cy, r, n=48):
    """A polygon of the circle's area (its corners just outside the circle)."""
    r = r * math.sqrt(math.pi / (0.5 * n * math.sin(2 * math.pi / n)))
    return [(cx + r * math.cos(2 * math.pi * k / n), cy + r * math.sin(2 * math.pi * k / n)) for k in range(n)]


def _rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


@dataclass
class Shape:
    """Solids and holes (polygons, (x, y) m, y up from the unit's bottom) of one material."""
    solids: List[list] = field(default_factory=list)
    holes: List[list] = field(default_factory=list)

    def props(self, y_cut: Optional[float] = None):
        """(A, first moment about y = 0 (sum y dA), second moment about y = 0) of the part at or
        above ``y_cut`` (None: all)."""
        A = Sy = Iy = 0.0
        for sign, polys in ((1.0, self.solids), (-1.0, self.holes)):
            for P in polys:
                Q = _clip(P, (0.0, 1.0), y_cut) if y_cut is not None else P
                a, cx, cy = _poly_area_centroid(Q)
                a = abs(a)
                if a <= 0:
                    continue
                A += sign * a
                Sy += sign * a * cy
                Iy += sign * _iyy(Q)
        return A, Sy, Iy


def _iyy(P) -> float:
    """sum y^2 dA of polygon P about y = 0."""
    tot = 0.0
    n = len(P)
    for i in range(n):
        (x0, y0), (x1, y1) = P[i], P[(i + 1) % n]
        c = x0 * y1 - x1 * y0
        tot += (y0 * y0 + y0 * y1 + y1 * y1) * c
    return abs(tot / 12.0)


def unit_shape(kind, b, h, cores=0, core_d=0.0, flange_t=0.0, stem_top=0.0, stem_bottom=0.0, pitch=0.0) -> Shape:
    """The precast unit of one panel (SI)."""
    if kind == "double_tee":
        tf = min(max(flange_t, 0.0), h)
        s = Shape([_rect(0.0, h - tf, b, h)])
        sp = pitch if pitch > 0 else b / 2
        top, bot = stem_top or stem_bottom, stem_bottom or stem_top
        for c in (b / 2 - sp / 2, b / 2 + sp / 2):
            s.solids.append([(c - bot / 2, 0.0), (c + bot / 2, 0.0), (c + top / 2, h - tf), (c - top / 2, h - tf)])
        return s
    s = Shape([_rect(0.0, 0.0, b, h)])
    if kind == "hollow_core" and cores > 0 and core_d > 0:
        step = b / cores
        s.holes = [_circle(step * (i + 0.5), h / 2, core_d / 2) for i in range(cores)]
    return s


def web_width(kind, b, cores=0, core_d=0.0, stem_top=0.0, stem_bottom=0.0) -> float:
    if kind == "hollow_core":
        return max(b - cores * core_d, 0.0)
    if kind == "double_tee":
        return 2.0 * min(x for x in (stem_top, stem_bottom) if x > 0) if (stem_top or stem_bottom) else 0.0
    return b


@dataclass
class PrecastStrength:
    """Per panel and per metre of width (SI)."""
    b: float
    h: float
    t: float
    A_unit: float
    yb_unit: float
    I_unit: float
    A_comp: float  # transformed into the unit's concrete
    yb_comp: float
    I_comp: float
    Ec: float  # the unit's concrete
    Ec_top: float
    fc: float
    fc_top: float
    Aps: float
    dp: float
    fpu: float
    fse: float
    Pe: float
    e: float
    fps: float = 0.0
    a: float = 0.0
    c: float = 0.0
    eps_t: float = 0.0
    phi: float = 0.9
    Mn: float = 0.0  # per panel
    bw: float = 0.0
    d_shear: float = 0.0
    notes: List[str] = field(default_factory=list)

    @property
    def phi_mn(self) -> float:  # per metre: N m / m
        return self.phi * self.Mn / self.b

    @property
    def EI(self) -> float:  # composite, per metre
        return self.Ec * self.I_comp / self.b

    @property
    def EI_unit(self) -> float:
        return self.Ec * self.I_unit / self.b

    def phi_vc(self, x: float, span: float) -> float:
        """phi Vc per metre at ``x`` from a support of a uniformly loaded simple ``span`` (N/m)."""
        rt = min(math.sqrt(self.fc / 1e6), 8.3)
        bd = self.bw * self.d_shear
        if self.fse >= 0.4 * self.fpu and self.fpu > 0:
            x = min(max(x, 1e-6), span / 2)
            r = min((span - 2 * x) * self.dp / (x * (span - x)), 1.0) if span > 0 else 1.0
            vc = min(0.05 * rt + 4.8 * r, 0.05 * rt + 4.8, 0.42 * rt)
            vc = max(vc, 0.17 * rt)
        else:
            vc = 0.17 * rt
        return 0.75 * vc * 1e6 * bd / self.b

    def camber(self, span: float) -> float:
        """Upward deflection of the effective prestress on the unit, straight strands (m)."""
        return self.Pe * self.e * span ** 2 / (8.0 * self.Ec * self.I_unit) if self.I_unit > 0 else 0.0

    def bottom_stress(self, M_unit: float, M_comp: float) -> float:
        """The bottom fibre stress at service (tension +, Pa): prestress on the unit, ``M_unit`` per
        panel on the unit alone, ``M_comp`` per panel on the composite section."""
        s = -self.Pe / self.A_unit - self.Pe * self.e * self.yb_unit / self.I_unit + M_unit * self.yb_unit / self.I_unit
        return s + (M_comp * self.yb_comp / self.I_comp if self.I_comp > 0 else 0.0)

    def service_class(self, ft: float) -> str:
        rt = math.sqrt(self.fc / 1e6) * 1e6
        return "U" if ft <= 0.62 * rt else ("T" if ft <= 1.0 * rt else "C")


def strength(kind, b, h, t, fc, fc_top, n_strands, a_strand, cover, fpu, gamma_p, fpi_ratio, losses,
             cores=0, core_d=0.0, flange_t=0.0, stem_top=0.0, stem_bottom=0.0, pitch=0.0) -> PrecastStrength:
    """The section's strength (SI; ``losses`` a fraction)."""
    if kind not in PRECAST_KINDS:
        raise ValueError(f"{kind}: not a precast unit")
    if b <= 0 or h <= 0 or fc <= 0:
        raise ValueError("give the panel width, the unit depth and the f'c of the units")
    fc_top = fc_top if (t > 0 and fc_top > 0) else fc
    unit = unit_shape(kind, b, h, cores, core_d, flange_t, stem_top, stem_bottom, pitch)
    top = Shape([_rect(0.0, h, b, h + t)]) if t > 0 else Shape()
    Ec, Ect = 4700.0 * math.sqrt(fc / 1e6) * 1e6, 4700.0 * math.sqrt(fc_top / 1e6) * 1e6
    Au, Su, Iu0 = unit.props()
    ybu = Su / Au
    Iu = Iu0 - Au * ybu * ybu
    n = Ect / Ec
    At, St, It0 = top.props()
    Ac, Sc, Ic0 = Au + n * At, Su + n * St, Iu0 + n * It0
    ybc = Sc / Ac
    Ic = Ic0 - Ac * ybc * ybc
    Aps = n_strands * a_strand
    H = h + t
    dp = H - cover
    fse = fpi_ratio * fpu * (1.0 - losses)
    ps = PrecastStrength(b, h, t, Au, ybu, Iu, Ac, ybc, Ic, Ec, Ect, fc, fc_top, Aps, dp, fpu, fse, Aps * fse,
                         ybu - cover)
    ps.bw = web_width(kind, b, cores, core_d, stem_top, stem_bottom)
    ps.d_shear = max(dp, 0.8 * H)
    if Aps <= 0 or fpu <= 0:
        ps.notes.append("no strands: no strength")
        return ps
    if fse < 0.5 * fpu:
        ps.notes.append("fse < 0.5 fpu: fps of (20.3.2.3.1) not permitted - fps taken as fse")
        fps = fse
    else:
        b1 = beta1(fc_top)
        rho = Aps / (b * dp)
        fps = fpu * (1.0 - gamma_p / b1 * rho * fpu / fc_top)
    T = Aps * fps

    def comp(a):
        y = H - a
        F = M = 0.0
        for shape, f in ((top, fc_top), (unit, fc)):
            A, S, _ = shape.props(y)
            F += 0.85 * f * A
            M += 0.85 * f * (A * H - S)  # (force x depth of its centroid below the top)
        return F, M
    lo, hi = 0.0, H
    if comp(H)[0] < T:
        ps.notes.append("the whole section cannot balance the strands: over-reinforced")
        a = H
    else:
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if comp(mid)[0] < T:
                lo = mid
            else:
                hi = mid
        a = hi
    F, Mf = comp(a)
    yc = Mf / F if F > 0 else 0.0
    ps.fps, ps.a = fps, a
    ps.c = a / beta1(fc_top)
    ps.eps_t = 0.003 * (dp - ps.c) / ps.c if ps.c > 0 else math.inf
    ps.phi = phi_factor(ps.eps_t, EPS_TY_PS, False)
    ps.Mn = T * (dp - yc)
    if fse < 0.4 * fpu:
        ps.notes.append("fse < 0.4 fpu: Vc of a nonprestressed member (0.17 sqrt(f'c) bw d)")
    if kind != "double_tee" and t <= 0 and h > 0.315:
        ps.notes.append("untopped deeper than 315 mm: Vcw (7.6.3.1) not checked")
    return ps


def from_deck(d, units, fc_top_model: float = 0.0) -> PrecastStrength:
    """:func:`strength` of a deck section's typed product (model units in, SI out)."""
    L = units.factor("length")
    S = units.factor("stress")
    return strength(d.kind, d.width * L, d.h * L, (d.topping or 0.0) * L, (d.unit_fc or 0.0) * S, fc_top_model * S,
                    int(d.strands or 0), (d.strand_area or 0.0) * L * L, (d.strand_cover or 0.0) * L,
                    (d.strand_fpu or 0.0) * S, float(d.strand_gamma_p or 0.28), float(d.strand_fpi or 0.70),
                    float(d.losses or 0.0) / 100.0, int(d.cores or 0), (d.core_d or 0.0) * L,
                    (d.flange_t or 0.0) * L, (d.stem_top or 0.0) * L, (d.stem_bottom or 0.0) * L, (d.pitch or 0.0) * L)


def designable(d) -> bool:
    """A typed (manual) precast product with strands: its strength is computed."""
    return (d.kind in PRECAST_KINDS and (d.edited or not d.product) and int(getattr(d, "strands", 0) or 0) > 0
            and (getattr(d, "unit_fc", 0) or 0) > 0)


def load_table(ps: PrecastStrength, w_self: float, spans=None) -> List[Tuple[float, float, str]]:
    """[(span, allowable superimposed live load, what governs)] for simple spans (SI, N/m2):
    1.2 D + 1.6 L with D its own weight ``w_self`` (N/m2) - moment at mid-span, shear at h/2 from
    the support - and the live deflection <= span / 360."""
    out = []
    spans = spans or [x / 2.0 for x in range(4, 41)]
    H = ps.h + ps.t
    for l in spans:
        cands = []
        if ps.phi_mn > 0:
            cands.append(((8.0 * ps.phi_mn / l ** 2 - 1.2 * w_self) / 1.6, "M"))
        x = H / 2.0
        v = ps.phi_vc(x, l)
        if v > 0 and l / 2 - x > 0:
            cands.append(((v / (l / 2 - x) - 1.2 * w_self) / 1.6, "V"))
        if ps.EI > 0:
            cands.append((384.0 * ps.EI * (l / 360.0) / (5.0 * l ** 4), "deflection"))
        if not cands:
            break
        w, why = min(cands)
        out.append((l, max(w, 0.0), why))
        if w <= 0:
            break
    return out


# --------------------------------------------------------------- the topping's crack control
def crack_control(t: float, area_per_m: float, spacing: float, fy: Optional[float] = None
                  ) -> Tuple[float, float, float, bool]:
    """Shrinkage and temperature reinforcement of a topping ``t`` (m): (As required 0.0018 t per
    metre (24.4.3.2 - for every fy: R24.4.3.2), the spacing allowed min(5 t, 450 mm) (24.4.3.3),
    D/C, OK).  ``fy`` (Pa), when given, is at most 690 MPa (Table 20.2.2.4(a), shrinkage and
    temperature, other than special seismic systems): over it the reinforcement is NG."""
    req = 0.0018 * t
    smax = min(5.0 * t, 0.450)
    dc = max(req / area_per_m if area_per_m > 0 else math.inf, spacing / smax if smax > 0 else math.inf)
    ok = dc <= 1.0 + 1e-9 and not (fy is not None and fy > FY_SHRINKAGE_MAX * (1 + 1e-9))
    return req, smax, dc, ok


FY_SHRINKAGE_MAX = 690e6  # Table 20.2.2.4(a): shrinkage and temperature, other than special seismic
