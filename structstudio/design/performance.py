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
    Primary members: fc and fyw divided by the partial factors of EN 1998-1 5.2.4 (A.3.3.1(1), (6); 22 Dec
    2026: CheckOptions), and the lower of this and EN 1992-1-1 6.2 (A.3.3.1(4)).
    x (the compression zone depth) at Mn(N); rho_tot on b h; Ac = bw d.
  - DPT 1303-57: columns Vn of Eq. 7.3-1 (k = 1, M/Vd = lu / 2d within 2 to 4, d = 0.8 h), beams
    Vc + Vs (0.17 sqrt(f'c) bw d + Av fyt d / s) - as Auto worked out whether shear controls.
* Steel columns and braces whose hinges take each member's own values (22 Dec 2026): AISC 342-22 C3-9 to C3-11 with m =
  1 at the step (hinges_aisc342.member_checks).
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


@dataclass
class CheckOptions:
    """(22 Dec 2026) the factors of the brittle (strength) checks of EN 1998-3 (Table 4.3: capacity of
    brittle members = mean / CF / partial factor; the hinges' f'c, fy factors carry mean / CF)."""
    # EN 1998-1:2004 5.2.4 (PDF p. 89): (2) the gamma of the persistent and transient situations - the
    # recommended choice (NOTE 2) - or (3) those of the accidental situation; EN 1992-1-1:2004 Table 2.1N
    # (PDF p. 24) recommends 1.5 / 1.15 and 1.2 / 1.0; a National Annex may give others ("typed")
    partial: str = "persistent"  # persistent | accidental | typed
    gamma_c: float = 1.5
    gamma_s: float = 1.15
    ec2_min: bool = True  # A.3.3.1(4): the lower of EN 1992-1-1 and (A.12)-(A.16)
    joints: bool = True  # A.3.4.1: beam-column joints by EN 1998-1 5.5.2.3 / 5.5.3.3
    gamma_rd: float = 1.2  # EN 1998-1 5.5.2.3(2): not less than 1.2

    def gammas(self) -> Tuple[float, float]:
        if self.partial == "persistent":
            return 1.5, 1.15
        if self.partial == "accidental":
            return 1.2, 1.0
        return float(self.gamma_c), float(self.gamma_s)

    def label(self) -> str:
        gc, gs = self.gammas()
        return f"gamma_c {gc:g}, gamma_s {gs:g} (EN 1998-1 5.2.4{'(2)' if self.partial == 'persistent' else '(3)' if self.partial == 'accidental' else ': typed'})"


def vrd_ec2(bw, d, fc, fyw, a_sw, s, N, Ac, gamma_c, gamma_s, As_l=0.0) -> Tuple[float, str]:
    """EN 1992-1-1:2004 shear resistance (N; SI inputs, N compression +), read from the standard (PDF
    p. 85-89): with vertical stirrups (6.2.3(3)) the lower of VRd,s = Asw/s z fywd cot(theta) (6.8) and
    VRd,max = alpha_cw bw z nu1 fcd / (cot + tan) (6.9), z = 0.9 d (6.2.3(1)), nu1 = nu = 0.6 (1 - fck/250)
    (6.6N), alpha_cw by (6.11aN-cN) on sigma_cp = N/Ac; cot(theta) within 1 to 2.5 (6.7N) chosen for the
    largest resistance; without stirrups VRd,c (6.2a, 6.2b, C = 0.18 / gamma_c).  fck: the strength given
    (mean / CF); fcd = fck / gamma_c, fywd = fyw / gamma_s."""
    fc_m = fc / 1e6
    fcd = fc_m / gamma_c
    if a_sw <= 0 or s <= 0:
        d_mm, bw_mm = d * 1000.0, bw * 1000.0
        k = min(1.0 + math.sqrt(200.0 / d_mm), 2.0)
        rho = min(As_l / (bw * d), 0.02) if bw * d > 0 else 0.0
        scp = min(max(N, 0.0) / Ac / 1e6, 0.2 * fcd) if Ac > 0 else 0.0
        v = 0.18 / gamma_c * k * (100.0 * rho * fc_m) ** (1.0 / 3.0) + 0.15 * scp
        vmin = 0.035 * k ** 1.5 * math.sqrt(fc_m) + 0.15 * scp
        return max(v, vmin) * bw_mm * d_mm, "EN 1992-1-1 VRd,c (6.2a/b): no stirrups"
    z = 0.9 * d
    nu1 = 0.6 * (1.0 - fc_m / 250.0)
    scp = max(N, 0.0) / Ac / 1e6 if Ac > 0 else 0.0
    if scp <= 0:
        acw = 1.0
    elif scp <= 0.25 * fcd:
        acw = 1.0 + scp / fcd
    elif scp <= 0.5 * fcd:
        acw = 1.25
    elif scp < fcd:
        acw = 2.5 * (1.0 - scp / fcd)
    else:
        acw = 0.0
    fywd = fyw / 1e6 / gamma_s
    best, cbest = 0.0, 1.0
    for k in range(0, 151):
        c = 1.0 + 1.5 * k / 150.0
        vs = a_sw / s * z * fywd * c * 1e6
        vmax = acw * bw * z * nu1 * fcd / (c + 1.0 / c) * 1e6
        v = min(vs, vmax)
        if v > best:
            best, cbest = v, c
    return best, f"EN 1992-1-1 6.2.3 (6.8, 6.9): cot {cbest:.3g}, z 0.9 d"


def shear_en(model, frame, end, dof, info, N, theta_pl, V, pc: Optional[CheckOptions] = None) -> ShearCheck:
    """EN 1998-3 A.3.3.1 at a member end (SI; N compression +); primary members: fc and fyw divided by
    the partial factors (A.3.3.1(1), (6); EN 1998-1 5.2.4) and the lower of EN 1992-1-1 (A.3.3.1(4))."""
    from . import hinges_en1998_3 as EN
    from .slenderness import auto_lu
    pc = pc or CheckOptions()
    opt = EN.options_of(info)
    factors = tuple(info.get("factors", (1.0, 1.0)))
    th = 0.0 if dof == "M3" else math.pi / 2
    gc, gs = pc.gammas() if opt.primary else (1.0, 1.0)
    notes = [f"{pc.label()}" if opt.primary else "secondary: no partial factors (A.3.3.1(6): primary)"]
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
    fc_m = cs.fc / 1e6 / gc
    fyw_v = fyw / gs
    Ac = b * d
    rho_tot = As_tot / (b * h)
    rho_w = legs * a_leg / (b * sh) if sh > 0 else 0.0
    Vw = rho_w * b * z * fyw_v / 1e6
    mu_pl = abs(theta_pl) / sp.theta_y if sp.theta_y > 0 else 0.0
    gam = 1.15 if opt.primary else 1.0
    VR = vr_a12(h, min(x, h), sp.Lv, N / 1e6, Ac, fc_m, mu_pl, rho_tot, Vw, gam) * 1e6
    how = f"EN 1998-3 (A.12): mu_pl {mu_pl:.3g}, x {x:.3g} m, Lv {sp.Lv:.3g} m"
    if column and sp.Lv / h <= 2.0:
        vmax = vr_max_a16(h, sp.Lv, N / 1e6, Ac, fc_m, mu_pl, rho_tot, b, z, gam) * 1e6
        if vmax < VR:
            VR = vmax
            how = f"EN 1998-3 (A.16) web crushing, Lv/h {sp.Lv / h:.3g}: mu_pl {mu_pl:.3g}"
    if pc.ec2_min:
        # tension bars for VRd,c: the layer farthest from the compression face
        import numpy as np
        bb = np.asarray(cs.bars, float).reshape(-1, 3)
        tb = bb[:, 0] * math.cos(th) + bb[:, 1] * math.sin(th)
        dia = np.sqrt(4 * bb[:, 2] / math.pi)
        As_l = float(bb[tb <= tb.min() + 0.5 * float(dia.max()) + 1e-4, 2].sum())
        v2, how2 = vrd_ec2(b, d, cs.fc, fyw, legs * a_leg, sh, N, b * h, gc, gs, As_l)
        if v2 < VR:
            VR, how = v2, how2 + " (lower than (A.12)-(A.16): A.3.3.1(4))"
    return ShearCheck(float(V), float(VR), how, notes)


@dataclass
class JointRow:
    point: str
    direction: str  # the beams' line through the joint (e.g. "X")
    kind: str  # interior | exterior
    Vjhd: float  # N
    VR: float  # N
    how: str
    notes: List[str] = field(default_factory=list)

    @property
    def ratio(self) -> float:
        return self.Vjhd / self.VR if self.VR > 0 else math.inf


def joint_checks(model, results, case: str, step: int, pc: Optional[CheckOptions] = None) -> List[JointRow]:
    """EN 1998-3 A.3.4.1 (22 Dec 2026): the beam-column joints of the columns whose hinges are of EN 1998-3,
    by EN 1998-1:2004 (read from the standard, PDF p. 108-113):
    demand 5.5.2.3(2): interior Vjhd = gamma_Rd (As1 + As2) fyd - Vc (5.22), exterior gamma_Rd As1 fyd - Vc
    (5.23) - As1, As2 the beam top and bottom bars at the joint, taken in the most adverse sense (5.5.2.3(3):
    interior the larger of top of one beam + bottom of the other; exterior the larger of top and bottom),
    fyd the beam bars' fy (mean x the hinges' factor: Table 4.3, demand from mean values), Vc the shear of the
    column above at the step (0 at a roof joint);
    capacity 5.5.3.3(2): interior eta fcd sqrt(1 - nu_d / eta) bj hjc (5.33), exterior 80 % of it, eta =
    0.6 (1 - fck/250), fcd = fc / gamma_c (A.3.4.1(3): A.3.3.1(5), (6)), nu_d = N/(Ac fcd) of the column above,
    hjc the distance between the column's extreme bar layers, bj (5.34a/b).  Joint hoops (5.5.3.3(3), (4)) are
    not checked."""
    import numpy as np
    from . import hinges_en1998_3 as EN
    from .interaction import column_section
    from .slenderness import column_axes, _xyz
    from ..model.beam_lines import beam_lines
    pc = pc or CheckOptions()
    U = model.units
    L, fF = U.factor("length"), U.factor("force")
    col_info = {}
    for f, fr in model.frames.items():
        if fr.type != "Column":
            continue
        for a in fr.hinges or []:
            hp = model.hinge_properties.get(a.property)
            info = (getattr(hp, "source_info", {}) or {}) if hp is not None else {}
            if str(info.get("standard", "")).startswith("EN") and info.get("member") == "column":
                col_info[f] = info
                break
    if not col_info:
        return []
    rows = []
    points = {}
    for f, info in col_info.items():
        fr = model.frames[f]
        lo, hi = (fr.point_i, fr.point_j) if _xyz(model, fr.point_i)[2] <= _xyz(model, fr.point_j)[2] else (fr.point_j, fr.point_i)
        points.setdefault(hi, {})["below"] = f
        points.setdefault(lo, {})["above"] = f
    lines = None
    for pt, cc in points.items():
        beams = [n for n, g in model.frames.items() if g.type == "Beam" and pt in (g.point_i, g.point_j)]
        if not beams:
            continue
        col = cc.get("above") or cc.get("below")
        info = col_info[col]
        factors = tuple(info.get("factors", (1.0, 1.0)))
        gc, _gs = pc.gammas() if info.get("primary", True) else (1.0, 1.0)
        try:
            cs = column_section(model, col)
        except Exception as exc:  # noqa: BLE001
            rows.append(JointRow(pt, "-", "-", 0.0, 0.0, "not checked", [str(exc)]))
            continue
        fc = cs.fc * factors[0]
        ax = column_axes(model, col)
        P0 = _xyz(model, pt)
        groups: dict = {}
        for bname in beams:
            g = model.frames[bname]
            other = g.point_j if g.point_i == pt else g.point_i
            u = _xyz(model, other) - P0
            u[2] = 0.0
            nu = float(np.linalg.norm(u))
            if nu <= 0:
                continue
            u /= nu
            key = None
            for k2 in groups:
                if abs(abs(float(np.dot(groups[k2]["u"], u))) - 1.0) < 1e-3:
                    key = k2
            if key is None:
                key = len(groups)
                groups[key] = {"u": u, "+": [], "-": []}
            groups[key]["+" if float(np.dot(groups[key]["u"], u)) > 0 else "-"].append(bname)
        for k2, gr in groups.items():
            u = gr["u"]
            along2 = abs(float(np.dot(ax[1], u))) >= abs(float(np.dot(ax[2], u)))
            bb = np.asarray(cs.bars, float).reshape(-1, 3)
            proj = bb[:, 0] if along2 else bb[:, 1]
            hjc = float(proj.max() - proj.min())
            poly = np.asarray(cs.outline, float)
            hc = float(np.ptp(poly[:, 0] if along2 else poly[:, 1]))
            bc = float(np.ptp(poly[:, 1] if along2 else poly[:, 0]))
            tops, bots, bws, fyds = [], [], [], []
            notes = []
            for side in ("+", "-"):
                t_, b_ = 0.0, 0.0
                for bname in gr[side]:
                    try:
                        if lines is None:
                            lines = beam_lines(model, [n for n, g in model.frames.items() if g.type == "Beam"])
                        gg = EN.beam_geometry(model, bname, lines, factors)
                    except ValueError as exc:
                        notes.append(f"{bname}: {exc}")
                        continue
                    end = "I" if model.frames[bname].point_i == pt else "J"
                    bars = gg["ends"][end][0]
                    t_ = max(t_, sum(x[2] for x in bars if x[0] > 0))
                    b_ = max(b_, sum(x[2] for x in bars if x[0] <= 0))
                    bws.append(float(np.ptp(np.asarray(gg["outline"], float)[:, 1])))
                    fyds.append(gg["fy"])
                tops.append(t_)
                bots.append(b_)
            if not fyds:
                rows.append(JointRow(pt, _dir_name(u), "-", 0.0, 0.0, "not checked", notes))
                continue
            fyd = max(fyds)
            interior = bool(gr["+"]) and bool(gr["-"])
            if interior:
                As = max(tops[0] + bots[1], tops[1] + bots[0])
            else:
                As = max(tops[0], bots[0]) if gr["+"] else max(tops[1], bots[1])
            above = cc.get("above")
            Vc, N = 0.0, 0.0
            if above is not None:
                ef = results.frame_end_forces_at(above, case, step)
                if ef is not None:
                    fr = model.frames[above]
                    kk = 0 if fr.point_i == pt else 1
                    Vc = abs(float(ef[kk][1 if along2 else 2])) * fF
                    N = -float(ef[kk][0]) * fF
                else:
                    notes.append("no end forces at the step: Vc and nu_d taken as 0")
            else:
                notes.append("roof joint: no column above (Vc 0, nu_d 0)")
            Vj = pc.gamma_rd * As * fyd - Vc
            fcd = fc / 1e6 / gc
            eta = 0.6 * (1.0 - fc / 1e6 / 250.0)
            Ac = bc * hc
            nud = max(N, 0.0) / (Ac * fcd * 1e6) if Ac > 0 else 0.0
            bw = max(bws) if bws else bc
            bj = min(bc, bw + 0.5 * hc) if bc > bw else min(bw, bc + 0.5 * hc)
            root = 1.0 - nud / eta
            cap = eta * fcd * 1e6 * math.sqrt(max(root, 0.0)) * bj * hjc
            if root <= 0:
                notes.append("nu_d above eta: no joint shear capacity by (5.33)")
            if not interior:
                cap *= 0.8
            how = (f"EN 1998-1 {'(5.22)' if interior else '(5.23)'} / {'(5.33)' if interior else '0.8 (5.33)'}: "
                   f"gamma_Rd {pc.gamma_rd:g}, As {As * 1e6:.0f} mm2, Vc {Vc / 1e3:.1f} kN, nu_d {nud:.3g}, "
                   f"bj {bj:.3g} m, hjc {hjc:.3g} m, eta {eta:.3g}")
            rows.append(JointRow(pt, _dir_name(u), "interior" if interior else "exterior", max(Vj, 0.0), cap, how,
                                 notes + [pc.label()]))
    return rows


def _dir_name(u) -> str:
    ax, ay = abs(float(u[0])), abs(float(u[1]))
    if ay < 1e-6:
        return "X"
    if ax < 1e-6:
        return "Y"
    return f"{math.degrees(math.atan2(float(u[1]), float(u[0]))) % 180:.0f} deg"


def shear_dpt(model, frame, end, dof, info, N, V, plastic: bool = False) -> ShearCheck:
    """DPT 1303-57 (as Auto): columns Eq. 7.3-1 with k = 1, beams Vc + Vs (SI).  ASCE 41-17 columns (22 Dec 2026):
    its own Eq. 10-3 (alpha_Col; k_nl 1.0 elastic, 0.7 - its lowest, the displacement ductility of 6 - once the hinge
    has yielded, as the ductility is not worked out here)."""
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
        std = str(info.get("standard", "DPT 1303-57"))
        if std == "ASCE 41-17":
            from .hinges_asce41 import vcol0_17
            k = 0.7 if plastic else 1.0
            return ShearCheck(V, k * vcol0_17(legs * a_leg, fyw, d, sh, cs.fc, lu / (2 * d), N, Ag),
                              f"ASCE 41-17 Eq. 10-3 (k_nl {k:g}, M/Vd {mvd:.3g})")
        eq = {"ASCE 41-06": "Eq. 6-4", "ASCE 41-13": "Eq. 10-3"}.get(std, "Eq. 7.3-1")
        return ShearCheck(V, Vs + Vc, f"{std} {eq} (k 1, M/Vd {mvd:.3g})")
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
    return ShearCheck(V, Vc + Vs, f"{info.get('standard', 'DPT 1303-57')} (as Auto): Vc + Vs")


def concrete_shear_yield(model, frame, end, dof) -> Tuple[float, str]:
    """(23 Dec 2026) ETABS's Use Yield Force of a concrete V2 / V3 hinge, "Vy = 2 As sqrt(f'c) + fy Asv d"
    (its help on Default For Added Hinges, psi units): Vc = 0.17 sqrt(f'c MPa) b d (= 2 sqrt(f'c psi) b d) +
    Vs = legs x a_leg x fyt d / s with the member's ties at that end (specified strengths, no axial force).
    V2 is along the section's 2 axis (the M3 hinge's shear), V3 along 3.  (N, how); ValueError when the
    member has no section with bars."""
    from .interaction import ColumnSection, NotSupported
    dof = dof.upper()
    th = 0.0 if dof == "V2" else math.pi / 2
    kind = "M3" if dof == "V2" else "M2"
    fr = model.frames.get(frame)
    if fr is None:
        raise ValueError(f"no frame {frame}")
    try:
        if getattr(fr, "type", "") == "Column":
            cs, a_leg, legs, sh, fyw = _column_parts(model, frame, kind, (1.0, 1.0))
        else:
            from . import hinges_en1998_3 as EN
            from ..model.beam_lines import beam_lines
            g = EN.beam_geometry(model, frame, beam_lines(model, [frame]), (1.0, 1.0))
            bars, tie, _s, _r = g["ends"]["I" if end == "I" else "J"]
            cs = ColumnSection(g["outline"], bars, g["fc"], g["fy"], g["Es"])
            a_leg, legs, sh = tie if tie is not None else (0.0, 2, 0.0)
            fyw = g["fyw"]
    except (NotSupported, KeyError, TypeError) as exc:
        raise ValueError(f"no section with bars for the shear strength ({exc})") from None
    h, b, d, _dc, _As = _section_dims(cs, th)
    vc = 0.17 * math.sqrt(cs.fc / 1e6) * b * d * 1e6
    vs = legs * a_leg * fyw * d / sh if sh > 0 else 0.0
    return vc + vs, (f"Vc 0.17 sqrt(f'c) b d {vc / 1e3:.1f} kN + Vs Av fyt d/s {vs / 1e3:.1f} kN "
                     f"(b {b * 1e3:.0f}, d {d * 1e3:.0f} mm)")


def concrete_shear_lower(model, frame, end, dof, N: float = 0.0) -> Tuple[float, str]:
    """(23 Dec 2026) The lower-bound shear strength of a concrete member (N, how) for a force-controlled V2 / V3 hinge, the
    specified f'c and fy: columns ASCE 41-17 Eq. 10-3 with k_nl at its lowest, 0.7 (any ductility), ``N`` the gravity axial
    force (compression +); beams Vc + Vs as ACI 318 with the ties' share by 10.3.4 (spacing over d/2: x 2 (1 - s/d), none
    over d)."""
    from .hinges_asce41 import vcol0_17
    from .slenderness import auto_lu
    dof = dof.upper()
    v, how = concrete_shear_yield(model, frame, end, dof)
    th, kind = (0.0, "M3") if dof == "V2" else (math.pi / 2, "M2")
    if getattr(model.frames[frame], "type", "") == "Column":
        cs, a_leg, legs, sh, fyw = _column_parts(model, frame, kind, (1.0, 1.0))
        d = 0.8 * _section_dims(cs, th)[0]
        lu = max(auto_lu(model, frame), 0.1)
        return (0.7 * vcol0_17(legs * a_leg, fyw, d, sh, cs.fc, lu / (2 * d), N, cs.Ag),
                f"ASCE 41-17 Eq. 10-3, k_nl 0.7, N {N / 1e3:.1f} kN")
    from . import hinges_en1998_3 as EN
    from ..model.beam_lines import beam_lines
    from .interaction import ColumnSection
    g = EN.beam_geometry(model, frame, beam_lines(model, [frame]), (1.0, 1.0))
    bars, tie, _s, _r = g["ends"]["I" if end == "I" else "J"]
    _h, b, d, _dc, _As = _section_dims(ColumnSection(g["outline"], bars, g["fc"], g["fy"], g["Es"]), th)
    vc = 0.17 * math.sqrt(g["fc"] / 1e6) * b * d * 1e6
    sh = tie[2] if tie is not None else 0.0
    e = min(max(2.0 * (1.0 - sh / d), 0.0), 1.0) if sh > 0 else 0.0
    return vc + e * (v - vc), how + f"; ties x {e:.2f} (ASCE 41-17 10.3.4)"


def shear_steel(model, frame, dof, info, V) -> ShearCheck:
    """(22 Dec 2026) a steel member end's shear against its expected strength (hinges_steel41.shear_strength:
    ASCE 41-13 Eq. 9-7 / ASCE 41-17 by AISC 360-16 Chapter G, Fye for Fy)."""
    from . import hinges_steel41 as S41
    fr = model.frames[frame]
    sec = model.frame_sections.get(fr.section)
    mat = model.materials.get(sec.material) if sec is not None else None
    s = S41.i_section(model, sec, mat)
    factors = tuple(info.get("factors", (1.0, 1.10)))
    Fye = s.fy * float(factors[1] if len(factors) > 1 else 1.10)
    std = str(info.get("standard", ""))  # (AISC 342-22 hinges: V as ASCE 41-17, AISC 360 Chapter G)
    Vn, how = S41.shear_strength("ASCE 41-17" if std == "AISC 342-22" else std, s, Fye, dof)
    return ShearCheck(V, Vn, how)


@dataclass
class MemberRow:
    frame: str
    kind: str
    worst: str  # the worst range of its hinges
    flexure_ok: bool
    shear: List[Tuple[str, ShearCheck]]  # (end + dof, check)
    ok: bool
    notes: List[str] = field(default_factory=list)
    # (22 Dec 2026) a steel column or brace: AISC 342-22 C3-9 to C3-11 (hinges_aisc342.MemberChecks); None not checked
    strength: Optional[object] = None


def _on_frame(model, fr, name: str):
    """The hinge property ``name`` as it is on a frame (with what its assignment gives)."""
    from .hinge_limits import with_inputs
    x = next((a.inputs for a in (fr.hinges if fr is not None else None) or () if a.property == name), None)
    return with_inputs(model.hinge_properties.get(name), x)


def own_source(hp) -> Tuple[bool, float, float, float]:
    """(whether the hinge takes each member's own values - design.hinge_limits -, LC / L, Lb / L, K)."""
    from .hinges_dpt1303 import MEMBER_STANDARDS
    par, tb = getattr(hp, "par", None) or {}, getattr(hp, "table", None) or {}
    K = float(getattr(hp, "buckling_k", 1.0) or 1.0)
    if hp.dof.upper() in ("PARS", "PARC") and (par.get("limits") or "typed") != "typed":
        return True, float(getattr(hp, "lc_ratio", 0.5) or 0.5), float(par.get("lb", 0.0) or 0.0), K
    if tb.get("standard") in MEMBER_STANDARDS:
        K = float((tb.get("inputs") or {}).get("K", K) or K)
        return True, float(tb.get("lv_ratio", 0.5) or 0.5), float(tb.get("lb_ratio", 0.0) or 0.0), K
    return False, 0.5, 0.0, K


def member_strength(model, frame: str, hps, ef):
    """AISC 342-22 C3-9 to C3-11 of a steel column or brace at one step: the larger compression of its ends, the
    larger moments, Cb of the straight line between the end moments; None for another member.  ``ef``: the end forces
    [P V2 V3 T M2 M3] x 2 in model units (P tension +)."""
    from . import hinge_limits as HL
    from . import hinges_aisc342 as A
    from .hinges_steel41 import i_section
    fr = model.frames[frame]
    own = [own_source(hp) for hp in hps if own_source(hp)[0]]
    if fr.type == "Beam" or not own or not HL.is_steel(model, frame):
        return None
    U = model.units
    F, M = U.factor("force"), U.factor("moment")
    sec = model.frame_sections[fr.section]
    s = i_section(model, sec, model.materials[sec.material])
    a, b = model.points[fr.point_i], model.points[fr.point_j]
    L = math.dist((a.x, a.y, a.z), (b.x, b.y, b.z)) * U.factor("length")
    lb = max(o[2] for o in own) or 1.0
    P = -min(float(ef[0][0]), float(ef[1][0])) * F
    mi, mj = float(ef[0][5]), float(ef[1][5])
    q = [abs(mi + (mj - mi) * x) for x in (0.0, 0.25, 0.5, 0.75, 1.0)]
    top = max(q)
    Cb = 1.0 if lb < 0.999 or top <= 0 else min(12.5 * top / (2.5 * top + 3 * q[1] + 4 * q[2] + 3 * q[3]), 3.0)
    Fye = HL.expected_yield(model, frame, getattr(hps[0], "yield_factor", 1.0))
    return A.member_checks(s, Fye, P, top * M, max(abs(float(ef[0][4])), abs(float(ef[1][4]))) * M, L,
                           max(o[3] for o in own), lb * L, Cb)


def check(model, results, case: str, step: int, level: int,
          pc: Optional[CheckOptions] = None) -> Tuple[List[MemberRow], List[str]]:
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
        # (22 Dec 2026) a parametric hinge with each member's own values: its shear about both axes
        rows = []
        for r in hs:
            hp = _on_frame(model, fr, r["Hinge"])
            if r["DOF"] in ("M2", "M3"):
                rows.append((r, hp))
            elif r["DOF"] in ("PARS", "PARC") and hp is not None and own_source(hp)[0]:
                rows += [(dict(r, DOF=ax), hp) for ax in ("M2", "M3")]
            elif hp is not None and r["DOF"] in ("IPMM", "P-M2-M3", "M2-M3", "P-M2", "P-M3") and (
                    own_source(hp)[0] or (getattr(hp, "source_info", None) or {}).get("standard")):
                # (22 Dec 2026) an interacting hinge by a standard: the shear along each of its axes (before, none was
                # checked, and nothing said so)
                rows += [(dict(r, DOF=ax), hp) for ax in ("M2", "M3") if ax in r["DOF"] or r["DOF"] == "IPMM"]
        for r, hp in rows:
            info = dict(getattr(hp, "source_info", {}) or {})
            if hp is not None and own_source(hp)[0]:
                from .hinge_limits import is_steel
                sec = model.frame_sections.get(fr.section)
                mat = model.materials.get(sec.material) if sec is not None else None
                ky = mat.fye / mat.fy if mat is not None and getattr(mat, "fye", None) and mat.fy else hp.yield_factor
                kind = (fr.type or "Column").lower()
                info = {"standard": "ASCE 41-17", "member": ("steel " + kind) if is_steel(model, frame) else kind,
                        "primary": True, "factors": [1.0, ky if is_steel(model, frame) else 1.0]}
            if not info and hp is not None and getattr(hp, "table", None):
                info = {"standard": hp.table.get("standard"), "member": hp.table.get("member"),
                        "primary": hp.table.get("primary", True), **{k: hp.table[k] for k in
                                                                       ("detailing", "expression", "av", "lv_ratio")
                                                                       if k in hp.table}}
            if not info.get("standard") or ef is None:
                continue
            k = 0 if r["End"] == "I" else 1
            if str(info.get("member", "")).startswith("steel"):  # (22 Dec 2026) ASCE 41 / AISC 360 Chapter G
                V = abs(float(ef[k][1 if r["DOF"] == "M3" else 2])) * fF
                try:
                    sc = shear_steel(model, frame, r["DOF"], info, V)
                except Exception as exc:  # noqa: BLE001 (said in the row)
                    mnotes.append(f"{r['End']} {r['DOF']} shear: {exc}")
                    continue
                checks.append((f"{r['End']} {r['DOF']}", sc))
                continue
            V = abs(float(ef[k][1 if r["DOF"] == "M3" else 2])) * fF
            N = -float(ef[k][0]) * fF  # (the station forces: CSI convention, compression -)
            try:
                if str(info["standard"]).startswith("EN"):
                    sc = shear_en(model, frame, r["End"], r["DOF"], info, N, r["PlasticDeformation"], V, pc)
                else:
                    sc = shear_dpt(model, frame, r["End"], r["DOF"], info, N, V,
                                   abs(float(r.get("PlasticDeformation") or 0.0)) > 1e-9)
            except Exception as exc:  # noqa: BLE001 (said in the row)
                mnotes.append(f"{r['End']} {r['DOF']} shear: {exc}")
                continue
            checks.append((f"{r['End']} {r['DOF']}", sc))
        strength = None
        if ef is not None:
            hps = [h for h in (_on_frame(model, fr, r["Hinge"]) for r in hs) if h is not None]
            try:
                strength = member_strength(model, frame, hps, ef)
            except Exception as exc:  # noqa: BLE001 (said in the row)
                mnotes.append(f"AISC 342-22 C3-9 to C3-11: {exc}")
        st_ok = strength is None or strength.worst <= 1.0
        sh_ok = all(sc.ratio <= 1.0 for _k, sc in checks)
        out.append(MemberRow(frame, getattr(fr, "type", ""), worst["Performance"] or "", flex_ok, checks,
                             flex_ok and sh_ok and st_ok, mnotes, strength))
    return out, notes
