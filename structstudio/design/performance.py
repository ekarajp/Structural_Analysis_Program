"""Performance Check (21 Dec 2026): the members of a pushover at a step against a performance level.

* Deformation-controlled (flexure): each hinge's range at the step (its plastic deformation against
  its IO / LS / CP - for EN 1998-3 hinges DL / SD / NC) - within the level or not.
* Force-controlled (shear), for the members whose hinges Auto made (it records the standard):
  - EN 1998-3 A.3.3.1 (read from the standard): Eq. (A.12)
    V_R = 1/gamma_el [ (h - x)/(2 Lv) min(N; 0.55 Ac fc) + (1 - 0.05 min(5; mu_pl)) (0.16 max(0.5; 100 rho_tot)
          (1 - 0.16 min(5; Lv/h)) sqrt(fc) Ac + Vw) ]   (MN, m, MPa), gamma_el 1.15 primary / 1.0
    Vw = rho_w bw z fyw (A.13); columns with Lv/h <= 2 also (A.16)
    V_R,max = 4/7 (1 - 0.02 min(5; mu_pl)) / gamma_el (1 + 1.35 N/(Ac fc)) (1 + 0.45 (100 rho_tot))
              sqrt(min(40; fc)) bw z sin 2 delta,  tan delta = h / (2 Lv);  the lower governs (A.3.3.1(4)).
    mu_pl = the hinge's plastic chord rotation / theta_y (A.3.3.1(1)); N compression +, 0 in tension.
    Not applied (EN 1998-1 5.2.4 not at hand): the partial factors on fc, fyw of primary members.
    x (the compression zone depth) at Mn(N); rho_tot on b h; Ac = bw d.
  - DPT 1303-57: columns Vn of Eq. 7.3-1 (k = 1, M/Vd = lu / 2d within 2 to 4, d = 0.8 h), beams
    Vc + Vs (0.17 sqrt(f'c) bw d + Av fyt d / s) - as Auto worked out whether shear controls.
  The demand: the member's shear at its end face at the step (its local V2 for M3, V3 for M2), with the
  axial force there (Results.frame_end_forces_at).

A tool for the engineer: not a certified assessment."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

RANK = {"<IO": 0, "IO to LS": 1, "LS to CP": 2, ">CP": 3}
LEVELS = (("IO", "DL"), ("LS", "SD"), ("CP", "NC"))  # (ASCE / DPT name, EN 1998-3 name)


def compression_depth(cs, P: float, theta: float) -> float:
    """x (m): the neutral axis depth of the stress-block section at Mn(P)."""
    from .interaction import section_point
    size = max(max(abs(p[0]) for p in cs.outline), max(abs(p[1]) for p in cs.outline))
    lo, hi = 1e-6, 50.0 * size
    if P <= section_point(cs, theta, lo)[0]:
        return lo
    if P >= section_point(cs, theta, hi)[0]:
        return hi
    for _ in range(80):
        c = 0.5 * (lo + hi)
        if section_point(cs, theta, c)[0] < P:
            lo = c
        else:
            hi = c
    return 0.5 * (lo + hi)


def vr_a12(h, x, Lv, N, Ac, fc_mpa, mu_pl, rho_tot, Vw, gamma_el) -> float:
    """Eq. (A.12), MN / m / MPa."""
    N = max(N, 0.0)
    return 1.0 / gamma_el * ((h - x) / (2 * Lv) * min(N, 0.55 * Ac * fc_mpa) + (1 - 0.05 * min(5.0, mu_pl)) * (
        0.16 * max(0.5, 100 * rho_tot) * (1 - 0.16 * min(5.0, Lv / h)) * math.sqrt(fc_mpa) * Ac + Vw))


def vr_max_a16(h, Lv, N, Ac, fc_mpa, mu_pl, rho_tot, bw, z, gamma_el) -> float:
    """Eq. (A.16), MN / m / MPa (columns, Lv/h <= 2)."""
    N = max(N, 0.0)
    delta = math.atan(h / (2 * Lv))
    return 4.0 / 7.0 * (1 - 0.02 * min(5.0, mu_pl)) / gamma_el * (1 + 1.35 * N / (Ac * fc_mpa)) * (
        1 + 0.45 * (100 * rho_tot)) * math.sqrt(min(40.0, fc_mpa)) * bw * z * math.sin(2 * delta)


@dataclass
class ShearCheck:
    V: float  # demand, N
    VR: float  # capacity, N
    how: str
    notes: List[str] = field(default_factory=list)

    @property
    def ratio(self) -> float:
        return self.V / self.VR if self.VR > 0 else math.inf


def _column_parts(model, frame, dof, factors):
    import copy
    from .hinges_dpt1303 import _mat
    from .interaction import column_section
    from ..model.column_rebar import own_bars
    cs = copy.deepcopy(column_section(model, frame))
    cs.fc *= factors[0]
    cs.fy *= factors[1]
    fr = model.frames[frame]
    r = getattr(fr, "reinforcement", None)
    r = model.design.column_reinforcement.get(r) if isinstance(r, str) else (r or own_bars(fr))
    U = model.units
    L, S = U.factor("length"), U.factor("stress")
    sizes = model.rebar_sizes
    a_leg = (sizes[r.tie_size].area * L * L) if (r is not None and r.tie_size in sizes) else 0.0
    sh = ((r.tie_spacing_end or r.tie_spacing) * L) if r is not None else 0.0
    tm = _mat(model, getattr(r, "tie_material", "")) or _mat(model, getattr(r, "long_material", ""))
    fyw = (tm.fy * S if tm is not None and tm.fy else cs.fy / factors[1]) * factors[1]
    legs = getattr(r, "tie_legs_2", 2) if dof == "M3" else getattr(r, "tie_legs_3", 2)
    return cs, a_leg, legs, sh, fyw


def _section_dims(cs, theta):
    import numpy as np
    n = (math.cos(theta), math.sin(theta))
    poly = np.asarray(cs.outline, float)
    tp = poly[:, 0] * n[0] + poly[:, 1] * n[1]
    wp = -poly[:, 0] * n[1] + poly[:, 1] * n[0]
    bb = np.asarray(cs.bars, float).reshape(-1, 3)
    tb = bb[:, 0] * n[0] + bb[:, 1] * n[1]
    top = float(tp.max())
    return float(tp.max() - tp.min()), float(wp.max() - wp.min()), top - float(tb.min()), top - float(tb.max()), \
        float(bb[:, 2].sum())


def shear_en(model, frame, end, dof, info, N, theta_pl, V) -> ShearCheck:
    """EN 1998-3 A.3.3.1 at a member end (SI; N compression +)."""
    from . import hinges_en1998_3 as EN
    from .slenderness import auto_lu
    opt = EN.options_of(info)
    factors = tuple(info.get("factors", (1.0, 1.0)))
    th = 0.0 if dof == "M3" else math.pi / 2
    notes = ["partial factors of EN 1998-1 5.2.4 not applied"]
    if info.get("member") == "column":
        cs, a_leg, legs, sh, fyw = _column_parts(model, frame, dof, factors)
        lu = max(auto_lu(model, frame), 0.1)
        sp, _sn = EN.column_values(model, frame, max(N, 0.0), lu, opt, factors, dof)
        column = True
    else:
        from ..model.beam_lines import beam_lines
        from .interaction import ColumnSection
        g = EN.beam_geometry(model, frame, beam_lines(model, [frame]), factors)
        bars, tie, _s, _r = g["ends"]["I" if end == "I" else "J"]
        cs = ColumnSection(g["outline"], bars, g["fc"], g["fy"], g["Es"])
        a_leg, legs, sh = tie if tie is not None else (0.0, 2, 0.0)
        fyw = g["fyw"]
        sp, _sn = EN.beam_values(g["outline"], bars, g["fc"], g["fy"], g["Es"], g["Ec"], fyw, g["lc"], tie, opt)
        column = False
    h, b, d, d_c, As_tot = _section_dims(cs, th)
    z = d - d_c
    x = compression_depth(cs, max(N, 0.0), th)
    fc_m = cs.fc / 1e6
    Ac = b * d
    rho_tot = As_tot / (b * h)
    rho_w = legs * a_leg / (b * sh) if sh > 0 else 0.0
    Vw = rho_w * b * z * fyw / 1e6
    mu_pl = abs(theta_pl) / sp.theta_y if sp.theta_y > 0 else 0.0
    gam = 1.15 if opt.primary else 1.0
    VR = vr_a12(h, min(x, h), sp.Lv, N / 1e6, Ac, fc_m, mu_pl, rho_tot, Vw, gam) * 1e6
    how = f"EN 1998-3 (A.12): mu_pl {mu_pl:.3g}, x {x:.3g} m, Lv {sp.Lv:.3g} m"
    if column and sp.Lv / h <= 2.0:
        vmax = vr_max_a16(h, sp.Lv, N / 1e6, Ac, fc_m, mu_pl, rho_tot, b, z, gam) * 1e6
        if vmax < VR:
            VR = vmax
            how = f"EN 1998-3 (A.16) web crushing, Lv/h {sp.Lv / h:.3g}: mu_pl {mu_pl:.3g}"
    return ShearCheck(V, VR, how, notes)


def shear_dpt(model, frame, end, dof, info, N, V) -> ShearCheck:
    """DPT 1303-57 (as Auto): columns Eq. 7.3-1 with k = 1, beams Vc + Vs (SI)."""
    from .slenderness import auto_lu
    factors = tuple(info.get("factors", (1.0, 1.0)))
    th = 0.0 if dof == "M3" else math.pi / 2
    if info.get("member") == "column":
        cs, a_leg, legs, sh, fyw = _column_parts(model, frame, dof, factors)
        h, b, d, d_c, As_tot = _section_dims(cs, th)
        d = 0.8 * h
        sq = math.sqrt(cs.fc / 1e6)
        Ag = cs.Ag
        lu = max(auto_lu(model, frame), 0.1)
        mvd = min(max(lu / (2 * d), 2.0), 4.0)
        Vs = legs * a_leg * fyw * d / sh if sh > 0 else 0.0
        Vc = 0.5 * sq / mvd * math.sqrt(max(1 + max(N, 0.0) / (0.5 * sq * Ag * 1e6), 0.0)) * 0.8 * Ag * 1e6
        return ShearCheck(V, Vs + Vc, f"DPT 1303-57 Eq. 7.3-1 (k 1, M/Vd {mvd:.3g})")
    from . import hinges_en1998_3 as EN
    from ..model.beam_lines import beam_lines
    from .interaction import ColumnSection
    g = EN.beam_geometry(model, frame, beam_lines(model, [frame]), factors)
    bars, tie, _s, _r = g["ends"]["I" if end == "I" else "J"]
    cs = ColumnSection(g["outline"], bars, g["fc"], g["fy"], g["Es"])
    h, b, d, d_c, _As = _section_dims(cs, th)
    a_leg, legs, sh = tie if tie is not None else (0.0, 2, 0.0)
    Vs = legs * a_leg * g["fyw"] * d / sh if sh > 0 else 0.0
    Vc = 0.17 * math.sqrt(g["fc"] / 1e6) * b * 1000 * d * 1000
    return ShearCheck(V, Vc + Vs, "DPT 1303-57 (as Auto): Vc + Vs")


@dataclass
class MemberRow:
    frame: str
    kind: str
    worst: str  # the worst range of its hinges
    flexure_ok: bool
    shear: List[Tuple[str, ShearCheck]]  # (end + dof, check)
    ok: bool
    notes: List[str] = field(default_factory=list)


def check(model, results, case: str, step: int, level: int) -> Tuple[List[MemberRow], List[str]]:
    """The members with hinges at ``step`` (0-based) against ``level`` (0 IO/DL, 1 LS/SD, 2 CP/NC)."""
    notes: List[str] = []
    rows_h = results.hinge_results(case, step)
    by: Dict[str, List[dict]] = {}
    for r in rows_h:
        by.setdefault(r["Frame"], []).append(r)
    fF = model.units.factor("force")
    out = []
    have_forces = results.frame_end_forces_at(next(iter(by)), case, step) is not None if by else False
    if by and not have_forces:
        notes.append("the case has no end forces per step (run it again): shear not checked")
    for frame, hs in by.items():
        fr = model.frames.get(frame)
        worst = max(hs, key=lambda r: RANK.get(r["Performance"] or "", -1))
        rank = RANK.get(worst["Performance"] or "", -1)
        flex_ok = rank <= level
        mnotes = []
        if all(not (r["Performance"] or "") for r in hs):
            mnotes.append("no acceptance criteria: flexure not judged")
            flex_ok = True
        checks = []
        ef = results.frame_end_forces_at(frame, case, step) if have_forces else None
        for r in hs:
            if r["DOF"] not in ("M2", "M3"):
                continue
            hp = model.hinge_properties.get(r["Hinge"])
            info = dict(getattr(hp, "source_info", {}) or {})
            if not info and hp is not None and getattr(hp, "table", None):
                info = {"standard": hp.table.get("standard"), "member": hp.table.get("member"),
                        "primary": hp.table.get("primary", True), **{k: hp.table[k] for k in
                                                                       ("detailing", "expression", "av", "lv_ratio")
                                                                       if k in hp.table}}
            if not info.get("standard") or ef is None:
                continue
            k = 0 if r["End"] == "I" else 1
            V = abs(float(ef[k][1 if r["DOF"] == "M3" else 2])) * fF
            N = -float(ef[k][0]) * fF  # (the station forces: CSI convention, compression -)
            try:
                if str(info["standard"]).startswith("EN"):
                    sc = shear_en(model, frame, r["End"], r["DOF"], info, N, r["PlasticDeformation"], V)
                else:
                    sc = shear_dpt(model, frame, r["End"], r["DOF"], info, N, V)
            except Exception as exc:  # noqa: BLE001 (said in the row)
                mnotes.append(f"{r['End']} {r['DOF']} shear: {exc}")
                continue
            checks.append((f"{r['End']} {r['DOF']}", sc))
        sh_ok = all(sc.ratio <= 1.0 for _k, sc in checks)
        out.append(MemberRow(frame, getattr(fr, "type", ""), worst["Performance"] or "", flex_ok, checks,
                             flex_ok and sh_ok, mnotes))
    return out, notes
