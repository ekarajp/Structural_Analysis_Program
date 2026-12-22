"""Hinges of concrete beams and columns by EN 1998-3:2005, Annex A (read from the standard, BS EN
1998-3:2005 incorporating corrigendum AC1, 21 Dec 2026):

* A.3.2.1 - deformation capacity as the chord rotation theta at the member end, over the shear
  span Lv = M/V;
* A.3.2.2(1), Eq. (A.1) - the total chord rotation capacity at ultimate under cyclic loading
  theta_um = 1/gamma_el 0.016 (0.3^nu) [max(0.01, w') / max(0.01, w) fc]^0.225 (min(9, Lv/h))^0.35
  25^(alpha rho_sx fyw / fc) (1.25^(100 rho_d)), gamma_el 1.5 primary / 1.0 secondary;
  nu = N / (b h fc) (N compression +), fc, fyw in MPa;
* Eq. (A.2) - alpha = (1 - sh/2bo)(1 - sh/2ho)(1 - sum bi^2 / 6 ho bo);
* A.3.2.2(2), Eq. (A.3) - its plastic part theta_um_pl = 1/gamma_el 0.0145 (0.25^nu)
  [max(0.01, w') / max(0.01, w)]^0.3 fc^0.2 (min(9, Lv/h))^0.35 25^(alpha rho_sx fyw / fc)
  (1.275^(100 rho_d)), gamma_el 1.8 primary / 1.0 secondary (the NOTE of A.3.2.2: (A.3) suits
  analyses in plastic chord rotations - a hinge's);
* A.3.2.2(3) - members without detailing for earthquake resistance: (A.1) and (A.3) / 1.2;
* A.3.2.3 - SD: 3/4 of theta_u;  A.3.2.4 - DL: theta_y, Eq. (A.10a) for beams and columns:
  theta_y = phi_y (Lv + av z) / 3 + 0.0014 (1 + 1.5 h / Lv) + eps_y / (d - d') dbL fy / (6 sqrt fc),
  z = d - d', av = 1 when shear cracking precedes flexural yielding (My > Lv VR,c of EN 1992-1-1
  6.2.2(1)), else 0 - chosen (1 by default) or worked out (Auto, 22 Dec 2026: vr_c_ec2), eps_y = fy / Es.

Not from the standard (said where used): the yield curvature phi_y by a cracked elastic section
(concrete linear in compression, no tension, steel elastic-plastic; phi_y at the first tension bar
yielding); rho of w = rho fy / fc on b d (the standard does not give the base - only w'/w and the
0.01 floors enter); Lv = half the clear length (A.3.2.4(5) allows half the element length);
rho_d = 0 (no diagonal bars); the bars laterally restrained by the ties: the corners and one per leg.
Shear (A.3.3, brittle) and lap splices (A.3.2.2(4)) are not made into hinges.  Mean strengths
divided by the confidence factor (3.5): the f'c and fy factors of the options.

A tool for the engineer: not a certified assessment."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SOURCE = "EN 1998-3"


@dataclass
class ENOptions:
    primary: bool = True
    detailing: bool = True  # detailing for earthquake resistance (else (A.1), (A.3) / 1.2)
    expression: str = "A.3"  # "A.3": the plastic part by (A.3); "A.1": the total by (A.1)
    av: float = 1.0  # A.3.2.4: 1 when shear cracking precedes flexural yielding; < 0: worked out (Auto)
    lv_ratio: float = 0.5  # Lv = this x the clear length


@dataclass
class ENSide:
    """One direction of bending of a member end (SI: m, N, Pa)."""
    My: float
    phi_y: float
    theta_y: float
    theta_u: float  # total
    theta_pl: float  # plastic part at NC
    sd_pl: float  # plastic part at SD (3/4 theta_u - theta_y, >= 0)
    nu: float
    w: float
    w_c: float
    alpha: float
    rho_sx: float
    Lv: float
    h: float
    d: float
    d_c: float
    dbL: float
    av: float = 1.0  # (the av used: given, or worked out - see vr_c)
    vr_c: Optional[float] = None  # (N, when av was worked out)


def vr_c_ec2(bw: float, d: float, As_l: float, fc: float, N: float, Ac: float) -> float:
    """VR,c (N) of a member without shear reinforcement by EN 1992-1-1:2004 6.2.2(1), Expressions (6.2a),
    (6.2b), (6.3N) (read from the standard, PDF p. 85-86), with SI inputs (m, m2, Pa, N; N compression +):
    [C k (100 rho_l fc)^(1/3) + k1 sigma_cp] bw d, at least (v_min + k1 sigma_cp) bw d, k = 1 + sqrt(200/d)
    <= 2 (d mm), rho_l = As_l/(bw d) <= 0.02, sigma_cp = N/Ac < 0.2 fc (MPa), k1 = 0.15 and
    v_min = 0.035 k^1.5 fc^0.5 (the recommended values).  The resistance of EN 1998-3 A.3.2.4 (not a design
    value: C = 0.18, i.e. 0.18 / gamma_c with gamma_c = 1, and fc the strength given - mean / CF - in place of
    fck; an assumption: the standard says "VR,c, taken in accordance with EN 1992-1-1 6.2.2(1)")."""
    d_mm, bw_mm = d * 1000.0, bw * 1000.0
    k = min(1.0 + math.sqrt(200.0 / d_mm), 2.0)
    rho = min(As_l / (bw * d), 0.02) if bw * d > 0 else 0.0
    fc_m = fc / 1e6
    scp = min(max(N, 0.0) / Ac / 1e6, 0.2 * fc_m) if Ac > 0 else 0.0
    v = 0.18 * k * (100.0 * rho * fc_m) ** (1.0 / 3.0) + 0.15 * scp
    vmin = 0.035 * k ** 1.5 * math.sqrt(fc_m) + 0.15 * scp
    return max(v, vmin) * bw_mm * d_mm


def _inside(poly: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    res = np.zeros(len(x), dtype=bool)
    n = len(poly)
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        cross = (y1 > y) != (y2 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xi = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
        res ^= cross & (x < xi)
    return res


def _fibres(outline, n: int = 40):
    poly = np.asarray(outline, float)
    y0, y1 = poly[:, 0].min(), poly[:, 0].max()
    z0, z1 = poly[:, 1].min(), poly[:, 1].max()
    dy, dz = (y1 - y0) / n, (z1 - z0) / n
    ys, zs = np.meshgrid(y0 + dy * (np.arange(n) + 0.5), z0 + dz * (np.arange(n) + 0.5), indexing="ij")
    ys, zs = ys.ravel(), zs.ravel()
    k = _inside(poly, ys, zs)
    return ys[k], zs[k], np.full(int(k.sum()), dy * dz)


def yield_curvature(outline, bars, fy: float, Es: float, Ec: float, P: float, theta: float) -> float:
    """phi_y (1/m) of a section bent with its compression side towards ``theta``: the curvature
    at which the farthest tension bar yields, the axial force P (N, compression +) held; concrete
    linear in compression (Ec) with no tension, steel elastic-perfectly plastic (fy, Es).
    (Not EN 1998-3's own text: it gives phi_y as "the yield curvature of the end section".)"""
    n = (math.cos(theta), math.sin(theta))
    yc, zc, ac = _fibres(outline)
    tc = yc * n[0] + zc * n[1]
    b = np.asarray(bars, float).reshape(-1, 3)
    if not len(b):
        raise ValueError("no bars")
    tb, ab = b[:, 0] * n[0] + b[:, 1] * n[1], b[:, 2]
    ac = ac * max(1.0 - ab.sum() / ac.sum(), 0.0)
    ey = fy / Es
    t_min = float(tb.min())
    top = float(tc.max())

    def axial(t_na):
        phi = ey / (t_na - t_min)
        ec = phi * (tc - t_na)
        es = phi * (tb - t_na)
        Nc = float((Ec * np.clip(ec, 0.0, None) * ac).sum())
        Ns = float((np.clip(Es * es, -fy, fy) * ab).sum())
        return Nc + Ns, phi
    # the axial force falls as the neutral axis rises (a smaller compression zone)
    lo, hi = t_min + 1e-9 * max(top - t_min, 1e-9), top + 50.0 * (top - t_min)
    if axial(lo)[0] < P:
        raise ValueError("the axial force is beyond what the section carries before its bars yield in tension")
    if axial(hi)[0] > P:
        raise ValueError("the axial tension is beyond what the section carries at the first yield of its bars")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if axial(mid)[0] > P:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-12 * max(1.0, abs(hi)):
            break
    return axial(0.5 * (lo + hi))[1]


def alpha_confinement(sh: float, bo: float, ho: float, sum_bi2: float) -> float:
    """Eq. (A.2)."""
    if bo <= 0 or ho <= 0 or sh <= 0:
        return 0.0
    return max((1 - sh / (2 * bo)) * (1 - sh / (2 * ho)) * (1 - sum_bi2 / (6 * ho * bo)), 0.0)


def theta_um(gamma_el, nu, w, w_c, fc_mpa, Lv_h, a_rho_f, rho_d=0.0) -> float:
    """Eq. (A.1) (total chord rotation at ultimate)."""
    return (1.0 / gamma_el * 0.016 * 0.3 ** nu * (max(0.01, w_c) / max(0.01, w) * fc_mpa) ** 0.225
            * min(9.0, Lv_h) ** 0.35 * 25.0 ** a_rho_f * 1.25 ** (100 * rho_d))


def theta_um_pl(gamma_el, nu, w, w_c, fc_mpa, Lv_h, a_rho_f, rho_d=0.0) -> float:
    """Eq. (A.3) (its plastic part)."""
    return (1.0 / gamma_el * 0.0145 * 0.25 ** nu * (max(0.01, w_c) / max(0.01, w)) ** 0.3 * fc_mpa ** 0.2
            * min(9.0, Lv_h) ** 0.35 * 25.0 ** a_rho_f * 1.275 ** (100 * rho_d))


def theta_y_a10a(phi_y, Lv, av, z, h, eps_y, d, d_c, dbL, fy_mpa, fc_mpa) -> float:
    """Eq. (A.10a), beams and columns."""
    return (phi_y * (Lv + av * z) / 3.0 + 0.0014 * (1.0 + 1.5 * h / Lv)
            + eps_y / (d - d_c) * dbL * fy_mpa / (6.0 * math.sqrt(fc_mpa)))


def side(outline, bars, fc, fy, Es, Ec, fyw, P, theta, Lv, ties, opt: ENOptions, mn_at) -> ENSide:
    """The EN 1998-3 values of one bending direction (compression side towards ``theta``).
    ``ties``: (area of one leg m2, legs parallel to the loading, legs across, spacing m, tie dia m)."""
    n = (math.cos(theta), math.sin(theta))
    poly = np.asarray(outline, float)
    tp = poly[:, 0] * n[0] + poly[:, 1] * n[1]
    wp = -poly[:, 0] * n[1] + poly[:, 1] * n[0]
    top, h, b = float(tp.max()), float(tp.max() - tp.min()), float(wp.max() - wp.min())
    bb = np.asarray(bars, float).reshape(-1, 3)
    tb = bb[:, 0] * n[0] + bb[:, 1] * n[1]
    wb = -bb[:, 0] * n[1] + bb[:, 1] * n[0]
    dia = np.sqrt(4 * bb[:, 2] / math.pi)
    tol = 0.5 * float(dia.max()) + 1e-4
    comp = tb >= tb.max() - tol  # the compression layer; the rest: tension and web (A.3.2.2(1))
    d, d_c = top - float(tb.min()), top - float(tb.max())
    if d <= d_c:
        raise ValueError("one layer of bars only")
    As_t, As_c = float(bb[~comp, 2].sum()), float(bb[comp, 2].sum())
    w = As_t * fy / (b * d * fc)
    w_c = As_c * fy / (b * d * fc)
    nu = P / (b * h * fc)
    tension_layer = tb <= tb.min() + tol
    dbL = float(dia[tension_layer].mean())
    fc_m, fy_m = fc / 1e6, fy / 1e6
    a_leg, legs_par, legs_x, sh, dh = ties
    if sh > 0 and a_leg > 0:
        bo = float(wb.max() - wb.min()) + float(dia.max()) + dh  # core to the hoop centreline
        ho = float(tb.max() - tb.min()) + float(dia.max()) + dh
        span_w, span_t = float(wb.max() - wb.min()), float(tb.max() - tb.min())
        # restrained bars: on the faces across the loading one per leg parallel to it, and so on
        k_par, k_x = max(int(legs_par), 2), max(int(legs_x), 2)
        sum_bi2 = 2 * (span_w ** 2 / (k_par - 1) + span_t ** 2 / (k_x - 1))
        alpha = alpha_confinement(sh, bo, ho, sum_bi2)
        rho_sx = legs_par * a_leg / (b * sh)
    else:
        alpha, rho_sx = 0.0, 0.0
    a_rho_f = alpha * rho_sx * (fyw / 1e6) / fc_m
    phi_y = yield_curvature(outline, bars, fy, Es, Ec, P, theta)
    z = d - d_c
    ey = fy / Es
    av, vrc = opt.av, None
    my = mn_at(theta)
    if av < 0:  # A.3.2.4(2): av = 1 when My > Lv VR,c (EN 1992-1-1 6.2.2(1)), else 0
        vrc = vr_c_ec2(b, d, As_t, fc, P, b * h)
        av = 1.0 if my > Lv * vrc else 0.0
    ty = theta_y_a10a(phi_y, Lv, av, z, h, ey, d, d_c, dbL, fy_m, fc_m)
    det = 1.0 if opt.detailing else 1.2
    if opt.expression == "A.1":
        tu = theta_um(1.5 if opt.primary else 1.0, nu, w, w_c, fc_m, Lv / h, a_rho_f) / det
        tpl = max(tu - ty, 0.0)
    else:
        tpl = theta_um_pl(1.8 if opt.primary else 1.0, nu, w, w_c, fc_m, Lv / h, a_rho_f) / det
        tu = ty + tpl
    sd = max(0.75 * tu - ty, 0.0)
    return ENSide(my, phi_y, ty, tu, tpl, sd, nu, w, w_c, alpha, rho_sx, Lv, h, d, d_c, dbL, av, vrc)


def column_values(model, frame: str, P: float, lu: float, opt: ENOptions, factors=(1.0, 1.0),
                  dof: str = "M3") -> Tuple[ENSide, ENSide]:
    """(positive, negative) EN 1998-3 values of an M3 / M2 hinge of concrete column ``frame``
    (its section and bars), axial force P (N, compression +), clear height lu (m)."""
    import copy
    from .hinges_dpt1303 import _mat, mn_at
    from .interaction import NotSupported, column_section
    try:
        cs = copy.deepcopy(column_section(model, frame))
    except NotSupported as exc:
        raise ValueError(str(exc)) from None
    cs.fc *= factors[0]
    cs.fy *= factors[1]
    fr = model.frames[frame]
    from ..model.column_rebar import own_bars
    r = getattr(fr, "reinforcement", None)
    r = model.design.column_reinforcement.get(r) if isinstance(r, str) else (r or own_bars(fr))
    U = model.units
    L, S = U.factor("length"), U.factor("stress")
    sizes = model.rebar_sizes
    a_leg = (sizes[r.tie_size].area * L * L) if (r is not None and r.tie_size in sizes) else 0.0
    dh = (sizes[r.tie_size].diameter * L) if (r is not None and r.tie_size in sizes) else 0.0
    sh = ((r.tie_spacing_end or r.tie_spacing) * L) if r is not None else 0.0
    tm = _mat(model, getattr(r, "tie_material", "")) or _mat(model, getattr(r, "long_material", ""))
    fyw = (tm.fy * S if tm is not None and tm.fy else cs.fy / factors[1]) * factors[1]
    sec = model.frame_sections.get(fr.section)
    cmat = model.materials.get(sec.material) if sec is not None else None
    Ec = (cmat.E * S) if cmat is not None and cmat.E else 4700e6 * math.sqrt(cs.fc / 1e6)
    th = (0.0, math.pi) if dof == "M3" else (math.pi / 2, 3 * math.pi / 2)
    lp, lx = (getattr(r, "tie_legs_2", 2), getattr(r, "tie_legs_3", 2)) if dof == "M3" else \
        (getattr(r, "tie_legs_3", 2), getattr(r, "tie_legs_2", 2))
    Lv = opt.lv_ratio * lu
    out = []
    for t in th:
        out.append(side(cs.outline, cs.bars, cs.fc, cs.fy, cs.Es, Ec, fyw, P, t, Lv, (a_leg, lp, lx, sh, dh), opt,
                        lambda tt, cs=cs: mn_at(cs, P, tt)))
    return out[0], out[1]


def beam_values(outline, bars, fc, fy, Es, Ec, fyw, lc, tie, opt: ENOptions) -> Tuple[ENSide, ENSide]:
    """(sagging +, hogging -) EN 1998-3 values of a beam end (P = 0): ``tie`` (leg area m2, legs,
    spacing m) or None; the closed stirrups' horizontal legs: 2."""
    from .hinges_dpt1303 import mn_at
    from .interaction import ColumnSection
    cs = ColumnSection(outline, bars, fc, fy, Es)
    a_leg, legs, sh = tie if tie is not None else (0.0, 2, 0.0)
    dh = math.sqrt(4 * a_leg / math.pi) if a_leg > 0 else 0.0
    Lv = opt.lv_ratio * lc
    return tuple(side(outline, bars, fc, fy, Es, Ec, fyw, 0.0, t, Lv, (a_leg, legs, 2, sh, dh), opt,
                      lambda tt: mn_at(cs, 0.0, tt)) for t in (0.0, math.pi))


def params(s: ENSide) -> Tuple[float, ...]:
    """(a, b, c, IO, LS, CP) of the hinge curve in plastic rotations: B to C flat to theta_pl (NC),
    then all strength lost (the standard gives no residual); DL (theta_y: plastic 0), SD, NC shown
    as IO, LS, CP."""
    return (s.theta_pl, s.theta_pl, 0.0, 0.0, s.sd_pl, s.theta_pl)


def describe(s: ENSide) -> str:
    return (f"theta_y {s.theta_y:.4g} (A.10a; phi_y {s.phi_y:.4g}/m), theta_u {s.theta_u:.4g}, plastic NC "
            f"{s.theta_pl:.4g}, SD {s.sd_pl:.4g}; nu {s.nu:.3g}, w {s.w:.3g}, w' {s.w_c:.3g}, alpha {s.alpha:.3g}, "
            f"rho_sx {s.rho_sx:.4g}, Lv {s.Lv:.3g} m, h {s.h:.3g} m; av {s.av:g}"
            + (f" (My {s.My / 1e3:.4g} kN m vs Lv VR,c {s.Lv * s.vr_c / 1e3:.4g} kN m, EC2 6.2.2(1))"
               if s.vr_c is not None else ""))


def auto_hinges(model, frames: Sequence[str], opt, grav=None):
    """Auto hinges of concrete beams and columns by EN 1998-3 Annex A (``opt``: the Auto options
    of hinges_dpt1303 with the EN ones): a report as DPT 1303-57's (the properties made by its
    ``apply``)."""
    from .hinges_dpt1303 import AutoHinge, AutoReport, option_P
    from .slenderness import auto_lu
    from ..model.beam_lines import beam_lines
    en = ENOptions(primary=opt.primary, detailing=opt.en_detailing, expression=opt.en_expression, av=opt.en_av,
                   lv_ratio=opt.en_lv_ratio)

    def info(member):
        return {"standard": SOURCE, "member": member, "primary": en.primary, "detailing": en.detailing,
                "expression": en.expression, "av": en.av, "lv_ratio": en.lv_ratio,
                "factors": [opt.fc_factor, opt.fy_factor]}
    rep = AutoReport()
    U = model.units
    L, S = U.factor("length"), U.factor("stress")
    beams = [f for f in frames if f in model.frames and model.frames[f].type == "Beam"] if opt.beams else []
    cols = [f for f in frames if f in model.frames and model.frames[f].type == "Column"] if opt.columns else []
    for f in frames:
        if f in model.frames and model.frames[f].type not in ("Beam", "Column"):
            rep.skipped.append((f, f"a {model.frames[f].type.lower()}: hinges of beams and columns only"))
    lines = beam_lines(model, beams) if beams else []
    row = f"EN 1998-3 A.3.2 ({'A.3' if en.expression == 'A.3' else 'A.1'}, " + \
        ("primary" if en.primary else "secondary") + ("" if en.detailing else ", no seismic detailing /1.2") + ")"

    def end_forces(f):
        if grav is None:
            return None
        try:
            return grav.frame_end_forces(f, "__QG")
        except Exception:  # noqa: BLE001
            return None
    for f in beams:
        try:
            g = beam_geometry(model, f, lines, (opt.fc_factor, opt.fy_factor))
        except ValueError as exc:
            rep.skipped.append((f, str(exc)))
            continue
        for end, (bars, tie, _s, _r) in g["ends"].items():
            try:
                sp, sn = beam_values(g["outline"], bars, g["fc"], g["fy"], g["Es"], g["Ec"], g["fyw"], g["lc"], tie, en)
            except ValueError as exc:
                rep.skipped.append((f, f"{end}: {exc}"))
                continue
            notes = [f"+ {describe(sp)}", f"- {describe(sn)}"]
            if tie is None:
                notes.append("no stirrups at this end: alpha rho_sx = 0")
            rep.hinges.append(AutoHinge(f, end, "M3", f"{f}-M3-{end}", sp.My, sn.My, params(sp), params(sn), row,
                                        notes, source=SOURCE + " Annex A",
                                        strength=(opt.fc_factor, opt.fy_factor), info=info("beam")))
    for f in cols:
        ef = end_forces(f)
        P = max(-float(ef[0][0]), -float(ef[1][0]), 0.0) * U.factor("force") if ef is not None else 0.0
        try:
            P, p_said = option_P(opt, model, f, P)
            P = max(P, 0.0)
        except ValueError as exc:
            rep.skipped.append((f, str(exc)))
            continue
        lu = max(auto_lu(model, f), 0.1)
        for dof in ("M3", "M2"):
            try:
                sp, sn = column_values(model, f, P, lu, en, (opt.fc_factor, opt.fy_factor), dof)
            except ValueError as exc:
                rep.skipped.append((f, f"{dof}: {exc}"))
                break
            notes = [f"P {P / 1e3:.1f} kN ({p_said or 'gravity QG'}), clear height {lu:.2f} m", f"+ {describe(sp)}",
                     f"- {describe(sn)}"]
            if ef is None:
                notes.append("no gravity forces: P taken as 0")
            for end in ("I", "J"):
                rep.hinges.append(AutoHinge(f, end, dof, f"{f}-{dof}-{end}", sp.My, sn.My, params(sp), params(sn), row,
                                            notes, p_gravity=P if opt.pm_columns else None, p_cut=P,
                                            strength=(opt.fc_factor, opt.fy_factor), source=SOURCE + " Annex A",
                                            info=info("column")))
    rep.notes.append("EN 1998-3 Annex A: My of the section and bars (phi 1, the strengths times the factors: mean / "
                     "confidence factor, 3.5); theta_y Eq. (A.10a), the plastic capacity Eq. "
                     f"{'(A.3)' if en.expression == 'A.3' else '(A.1) - theta_y'}; DL = theta_y, SD = 3/4 theta_u, "
                     "NC = theta_u shown as IO, LS, CP; Lv = "
                     f"{en.lv_ratio:g} x the clear length; av = {format(en.av, 'g') if en.av >= 0 else 'Auto (A.3.2.4: My vs Lv VR,c)'}; phi_y by a cracked elastic section; "
                     "the curve flat to NC, then all strength lost (no residual given); shear (A.3.3) and laps not made")
    if opt.pm_columns:
        rep.notes.append("columns: My of M2 and M3 follows the axial force while pushed (P-M); theta limits stay "
                         "those of the gravity P")
    return rep


def beam_geometry(model, f: str, lines, factors=(1.0, 1.0)) -> dict:
    """A concrete beam's section (SI), strengths (times the f'c, fy factors), clear length and
    its two ends' bars and stirrups; ValueError saying what is missing."""
    from .hinges_dpt1303 import _beam_ends, _length, _mat, _rect
    U = model.units
    L, S = U.factor("length"), U.factor("stress")
    sec = model.frame_sections.get(model.frames[f].section)
    mat = model.materials.get(sec.material) if sec is not None else None
    if sec is None or mat is None or not getattr(mat, "fc", None):
        raise ValueError("not a concrete section with f'c")
    ends = _beam_ends(model, f, lines)
    if not ends:
        raise ValueError("no beam bars (Detailing > Add/Edit Beam Rebar)")
    b, h = (sec.t2 or 0.0) * L, (sec.t3 or 0.0) * L
    r0 = ends["I"][3]
    bm = _mat(model, r0.long_material)
    tm = _mat(model, r0.tie_material) or bm
    if bm is None or not bm.fy or b <= 0 or h <= 0:
        raise ValueError("choose the beam bars' material (its fy) and the section's size")
    fc = mat.fc * S * factors[0]
    Lf = _length(model, f) * L
    half = [0.0, 0.0]
    for k, pt in enumerate((model.frames[f].point_i, model.frames[f].point_j)):
        for g in model.frames.values():
            if g.type == "Column" and pt in (g.point_i, g.point_j):
                cs = model.frame_sections.get(g.section)
                if cs is not None:
                    half[k] = max(half[k], max(cs.t2 or 0.0, cs.t3 or 0.0) * L / 2)
    return {"outline": _rect(b, h), "ends": ends, "fc": fc, "fy": bm.fy * S * factors[1],
            "fyw": (tm.fy * S if tm is not None and tm.fy else bm.fy * S) * factors[1],
            "Es": (bm.E or 0.0) * S or 200e9, "Ec": (mat.E * S) if mat.E else 4700e6 * math.sqrt(fc / 1e6),
            "lc": max(Lf - half[0] - half[1], 0.25 * Lf)}


TABLE_KEYS = {"detailing": True, "expression": "A.3", "av": 1.0, "lv_ratio": 0.5}


def options_of(table: dict) -> ENOptions:
    t = dict(TABLE_KEYS)
    t.update({k: v for k, v in (table or {}).items() if k in TABLE_KEYS or k == "primary"})
    return ENOptions(primary=bool(t.get("primary", True)), detailing=bool(t["detailing"]),
                     expression=str(t["expression"]), av=float(t["av"]), lv_ratio=float(t["lv_ratio"]))


def member_hinge(model, frame: str, end: str, dof: str, table: dict) -> Tuple[ENSide, ENSide]:
    """(positive, negative) EN 1998-3 values of a hinge of Define > Frame Hinges with Source EN 1998-3
    at a member end: a column at P = P/(Ag f'c) of the table x Ag f'c, a beam at P = 0 (its bars at
    that end).  ValueError with the reason."""
    from .hinges_dpt1303 import TABLE_DEFAULTS
    t = dict(TABLE_DEFAULTS)
    t.update(table or {})
    opt = options_of(t)
    dof = dof.upper()
    if dof not in ("M2", "M3"):
        raise ValueError("EN 1998-3 hinges are M2 / M3 (flexure)")
    if t["member"] == "column":
        from .interaction import NotSupported, column_section
        from .slenderness import auto_lu
        try:
            cs = column_section(model, frame)
        except NotSupported as exc:
            raise ValueError(str(exc)) from None
        P = float(t["p_ratio"]) * cs.Ag * cs.fc
        return column_values(model, frame, P, max(auto_lu(model, frame), 0.1), opt, (1.0, 1.0), dof)
    if dof != "M3":
        raise ValueError("a beam's EN 1998-3 hinge is M3")
    from ..model.beam_lines import beam_lines
    g = beam_geometry(model, frame, beam_lines(model, [frame]))
    bars, tie, _s, _r = g["ends"]["I" if end == "I" else "J"]
    return beam_values(g["outline"], bars, g["fc"], g["fy"], g["Es"], g["Ec"], g["fyw"], g["lc"], tie, opt)
