"""Automatic frame hinges of the Thai standard DPT 1303-57 (มยผ. 1303-57, the evaluation and
retrofit of buildings for earthquakes) - owner's ask, 20 Dec 2026.

Read from the standard itself (office NAS, 2014 edition, pages as printed):

* Figure 7.2-1 (p.101): the force-deformation relation A-B-C-D-E: B the effective yield
  (Q/Qy = 1.0), B-C a slope of 0 to 10 % of the initial one (7.2.1.2.2, p.102), ``a`` the plastic
  rotation at C, ``b`` at E, ``c`` the residual strength ratio (D-E).
* Table 7.3-1 (pp.111-112): RC beams - modelling parameters a, b, c and the acceptance
  criteria IO, and LS / CP of primary and of secondary components, by (rho - rho') / rho_bal,
  the transverse reinforcement (C conforming: stirrups at no more than d / 3 in the hinge
  region and Vs >= 0.75 V; else NC) and V / (bw d sqrt(f'c)) (SI, MPa); and the rows of beams
  controlled by shear (stirrups at <= d / 2 or > d / 2).
* Table 7.3-2 (pp.113-114): RC columns - by P / (Ag f'c), rho = Av / (bw s) and
  V / (bw d sqrt(f'c)): flexure, flexure and shear, shear; for P / (Ag f'c) > 0.7 no plastic
  rotation unless the ties have 135-degree hooks at no more than d / 3 and Vs >= 0.75 V.
* Linear interpolation between the rows is allowed; where several failure modes are
  possible the lowest values govern (the notes under both tables).
* Eq. 7.3-1 (p.116): the column's shear strength Vn = k Av fy d / s + lambda k (0.5 sqrt(f'c) /
  (M / V d) sqrt(1 + Nu / (0.5 sqrt(f'c) Ag))) 0.8 Ag (SI), M / V d between 2 and 4, d = 0.8 h
  allowed (p.117).
* 5.2.8 (pp.50-51): the gravity load QG = 1.1 (QD + QL), QL 25 % of the unreduced design live
  load (Eq. 5.2-4).
* 7.2.2.2 (p.103): deformation-controlled actions at the expected strength with phi = 1.

What this module takes as its own reading (said in each hinge's note): the expected strengths
are the specified ones times the factors given (1.0 unless set); the moment strengths are
those of the bars in the section at the frame end (ACI 318-19 rectangular block, eps_cu
0.003), the slab not counted; the shear that classifies a member is the one when both its ends
yield: V = Vgravity + (Mn+ + Mn-) / clear span for a beam, 2 Mn / clear height for a column; a
beam's shear strength is 0.17 sqrt(f'c) bw d + Av fyt d / s (ACI 318-19 22.5); a column's is
Eq. 7.3-1 with k = 1 and M / V d = clear height / 2 d; a column's flexure and flexure-shear rows
both being possible when the shear does not govern, the lower of the two is taken (the "lowest
values" note); the 135-degree hooks of a column with P / (Ag f'c) > 0.7 are not known here - its
ties are taken as such only when their spacing and Vs meet the rule.
"""
from __future__ import annotations

import copy
import math
import dataclasses
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
from types import SimpleNamespace

SOURCE = "DPT 1303-57"

# Table 7.3-1, flexure-controlled beams: ((rho - rho')/rho_bal, conforming, V/(bw d sqrt f'c))
# -> (a, b, c, IO, LS primary, CP primary, LS secondary, CP secondary)
BEAM_FLEXURE = {
    (0.0, True, 0.25): (0.025, 0.05, 0.2, 0.010, 0.02, 0.025, 0.025, 0.05),
    (0.0, True, 0.5): (0.02, 0.04, 0.2, 0.005, 0.01, 0.02, 0.02, 0.04),
    (0.5, True, 0.25): (0.02, 0.03, 0.2, 0.005, 0.01, 0.02, 0.02, 0.03),
    (0.5, True, 0.5): (0.015, 0.02, 0.2, 0.005, 0.005, 0.015, 0.015, 0.02),
    (0.0, False, 0.25): (0.02, 0.03, 0.2, 0.005, 0.01, 0.02, 0.02, 0.03),
    (0.0, False, 0.5): (0.01, 0.015, 0.2, 0.0015, 0.005, 0.01, 0.01, 0.015),
    (0.5, False, 0.25): (0.01, 0.015, 0.2, 0.005, 0.01, 0.01, 0.01, 0.015),
    (0.5, False, 0.5): (0.005, 0.01, 0.2, 0.0015, 0.005, 0.005, 0.005, 0.01),
}
# Table 7.3-1, shear-controlled beams: stirrups at <= d/2 (True) or > d/2
BEAM_SHEAR = {
    True: (0.0030, 0.02, 0.2, 0.0015, 0.0020, 0.0030, 0.01, 0.02),
    False: (0.0030, 0.01, 0.2, 0.0015, 0.0020, 0.0030, 0.005, 0.01),
}
# Table 7.3-2, columns, flexure: (P/(Ag f'c), rho = Av/(bw s))
COLUMN_FLEXURE = {
    (0.1, 0.006): (0.035, 0.060, 0.2, 0.005, 0.026, 0.035, 0.045, 0.060),
    (0.6, 0.006): (0.010, 0.010, 0.0, 0.003, 0.008, 0.009, 0.009, 0.010),
    (0.1, 0.002): (0.027, 0.034, 0.2, 0.005, 0.020, 0.027, 0.027, 0.034),
    (0.6, 0.002): (0.005, 0.005, 0.0, 0.002, 0.003, 0.004, 0.004, 0.005),
}
# flexure and shear: (P/(Ag f'c), rho, V/(bw d sqrt f'c))
COLUMN_FLEXURE_SHEAR = {
    (0.1, 0.006, 0.25): (0.032, 0.060, 0.2, 0.005, 0.024, 0.032, 0.045, 0.060),
    (0.1, 0.006, 0.5): (0.025, 0.060, 0.2, 0.005, 0.019, 0.025, 0.045, 0.060),
    (0.6, 0.006, 0.25): (0.010, 0.010, 0.0, 0.003, 0.008, 0.009, 0.009, 0.010),
    (0.6, 0.006, 0.5): (0.008, 0.008, 0.0, 0.003, 0.006, 0.007, 0.007, 0.008),
    (0.1, 0.0005, 0.25): (0.012, 0.012, 0.0, 0.005, 0.009, 0.010, 0.010, 0.012),
    (0.1, 0.0005, 0.5): (0.006, 0.006, 0.0, 0.004, 0.005, 0.005, 0.005, 0.006),
    (0.6, 0.0005, 0.25): (0.004, 0.004, 0.0, 0.002, 0.003, 0.003, 0.003, 0.004),
    (0.6, 0.0005, 0.5): (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
}
# shear: (P/(Ag f'c), rho)
COLUMN_SHEAR = {
    (0.1, 0.006): (0.0, 0.060, 0.0, 0.0, 0.0, 0.0, 0.045, 0.060),
    (0.6, 0.006): (0.0, 0.008, 0.0, 0.0, 0.0, 0.0, 0.007, 0.008),
    (0.1, 0.0005): (0.0, 0.006, 0.0, 0.0, 0.0, 0.0, 0.005, 0.006),
    (0.6, 0.0005): (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
}


def _lerp(x, x0, x1):
    """Where ``x`` is between x0 and x1 (0..1), held at the ends (the tables' "<=" / ">=")."""
    if x1 == x0:
        return 0.0
    return min(max((x - x0) / (x1 - x0), 0.0), 1.0)


def _mix(a, b, t):
    return tuple((1 - t) * x + t * y for x, y in zip(a, b))


def _pick(vals, primary: bool) -> Tuple[float, ...]:
    """(a, b, c, IO, LS, CP) of a primary or a secondary component."""
    a, b, c, io, lsp, cpp, lss, cps = vals
    return (a, b, c, io, lsp, cpp) if primary else (a, b, c, io, lss, cps)


def beam_params(rho_ratio: float, conforming: bool, v_index: float, primary: bool = True,
                shear_controlled: bool = False, s_over_d: float = 0.0) -> Tuple[Tuple[float, ...], str]:
    """((a, b, c, IO, LS, CP), the row) of Table 7.3-1."""
    if shear_controlled:
        close = s_over_d <= 0.5 + 1e-9
        return _pick(BEAM_SHEAR[close], primary), f"shear controlled, stirrups {'<=' if close else '>'} d/2"
    tr = _lerp(rho_ratio, 0.0, 0.5)
    tv = _lerp(v_index, 0.25, 0.5)
    lo = _mix(BEAM_FLEXURE[(0.0, conforming, 0.25)], BEAM_FLEXURE[(0.0, conforming, 0.5)], tv)
    hi = _mix(BEAM_FLEXURE[(0.5, conforming, 0.25)], BEAM_FLEXURE[(0.5, conforming, 0.5)], tv)
    return _pick(_mix(lo, hi, tr), primary), (f"flexure, (rho-rho')/rho_bal {rho_ratio:.2f}, "
                                              f"{'C' if conforming else 'NC'}, V/(bw d sqrt f'c) {v_index:.2f}")


def column_params(p_ratio: float, rho_t: float, v_index: float, primary: bool = True,
                  shear_controlled: bool = False, hoops_ok: bool = False) -> Tuple[Tuple[float, ...], str]:
    """((a, b, c, IO, LS, CP), the rows used) of Table 7.3-2."""
    tp = _lerp(p_ratio, 0.1, 0.6)
    if shear_controlled:
        tr = _lerp(rho_t, 0.0005, 0.006)
        lo = _mix(COLUMN_SHEAR[(0.1, 0.0005)], COLUMN_SHEAR[(0.1, 0.006)], tr)
        hi = _mix(COLUMN_SHEAR[(0.6, 0.0005)], COLUMN_SHEAR[(0.6, 0.006)], tr)
        vals, row = _mix(lo, hi, tp), "shear controlled"
    else:
        tr = _lerp(rho_t, 0.002, 0.006)
        lo = _mix(COLUMN_FLEXURE[(0.1, 0.002)], COLUMN_FLEXURE[(0.1, 0.006)], tr)
        hi = _mix(COLUMN_FLEXURE[(0.6, 0.002)], COLUMN_FLEXURE[(0.6, 0.006)], tr)
        flex = _mix(lo, hi, tp)
        tr2 = _lerp(rho_t, 0.0005, 0.006)
        tv = _lerp(v_index, 0.25, 0.5)

        def fs(p):
            a = _mix(COLUMN_FLEXURE_SHEAR[(p, 0.0005, 0.25)], COLUMN_FLEXURE_SHEAR[(p, 0.0005, 0.5)], tv)
            b = _mix(COLUMN_FLEXURE_SHEAR[(p, 0.006, 0.25)], COLUMN_FLEXURE_SHEAR[(p, 0.006, 0.5)], tv)
            return _mix(a, b, tr2)
        fsh = _mix(fs(0.1), fs(0.6), tp)
        # (both modes possible: the lower values govern - the note under the table)
        vals = tuple(min(x, y) for x, y in zip(flex, fsh))
        row = "flexure / flexure-shear (the lower)"
    row += f", P/(Ag f'c) {p_ratio:.2f}, rho {rho_t:.4f}, V/(bw d sqrt f'c) {v_index:.2f}"
    out = _pick(vals, primary)
    if p_ratio > 0.7 and not hoops_ok:
        out = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        row += "; P/(Ag f'c) > 0.7: no plastic rotation (the note under Table 7.3-2)"
    return out, row


# ------------------------------------------------------------------ section strength
# ----------------------------------------------------------------- from a table (Define)
# (21 Dec 2026) EN 1998-3 Annex A, read from the standard: its values come from each member (its
# section, bars, ties, shear span), so a hinge of that source takes them from the member it is on
# (22 Dec 2026, owner) values of each member itself (design.hinge_limits): a table for its material - steel AISC
# 342-22, concrete ASCE 41-17 - or its section's analysis (Priestley et al. 2007)
MEMBER_TABLE, MEMBER_SECTION = "AISC 342-22 / ASCE 41-17", "Section analysis"
MEMBER_STANDARDS = (MEMBER_TABLE, MEMBER_SECTION)
# (22 Dec 2026, owner: nothing to know, one choice for concrete and steel) Auto Hinges: hinge_limits.recommended for
# beams and columns, ASCE 41-17 for braces and the gravity case
RECOMMENDED = "Recommended"
# (22 Dec 2026) steel beams and columns by AISC 342-22 (Tables C2.2, C3.6); braces with it: ASCE 41-17
AISC_342 = "AISC 342-22"
TABLE_STANDARDS = (SOURCE, "EN 1998-3") + MEMBER_STANDARDS
TABLE_DEFAULTS = {"standard": SOURCE, "member": "beam", "mode": "flexure", "primary": True,
                  "rho_ratio": 0.0, "conforming": True, "v_index": 0.25, "s_close": True,
                  "p_ratio": 0.1, "rho_t": 0.006, "hoops_ok": False,
                  "detailing": True, "expression": "A.3", "av": 1.0, "lv_ratio": 0.5,
                  "lb_ratio": 0.0, "cap_table": True}


def member_based(table: dict) -> bool:
    """A table hinge whose curve itself comes from each member (EN 1998-3, MEMBER_STANDARDS), not only its My."""
    std = str((table or {}).get("standard", ""))
    return std.startswith("EN") or std in MEMBER_STANDARDS


def table_values(table: dict) -> Tuple[Tuple[float, ...], str]:
    """((a, b, c, IO, LS, CP), the table and row) of a hinge taken from a standard's table in
    Define > Nonlinear Hinges > Frame Hinges (owner, 20 Dec 2026: ready values from the codes,
    not all typed).  ``table``: TABLE_DEFAULTS' keys - member "beam" (Table 7.3-1) or
    "column" (Table 7.3-2), mode "flexure" or "shear"; V / (bw d sqrt f'c) in MPa."""
    t = dict(TABLE_DEFAULTS)
    t.update(table or {})
    if t["standard"] != SOURCE:
        raise ValueError(f"no table of {t['standard']!r}")
    shear = t["mode"] == "shear"
    if t["member"] == "column":
        vals, row = column_params(float(t["p_ratio"]), float(t["rho_t"]), float(t["v_index"]), bool(t["primary"]),
                                  shear, bool(t["hoops_ok"]))
        name = "Table 7.3-2 (columns)"
    else:
        vals, row = beam_params(float(t["rho_ratio"]), bool(t["conforming"]), float(t["v_index"]), bool(t["primary"]),
                                shear, 0.4 if t["s_close"] else 0.6)
        name = "Table 7.3-1 (beams)"
    return vals, f"{SOURCE} {name}, {'primary' if t['primary'] else 'secondary'}: {row}"


def table_points(vals) -> List[Tuple[float, float]]:
    """B, C, D, E normalised by My (rotation in rad): B-C flat, as Auto makes them."""
    a, b, c = vals[0], vals[1], vals[2]
    return [(0.0, 1.0), (a, 1.0), (a, c), (max(b, a), c)]


def member_yield(model, frame: str, dof: str, end: str, table: dict, strength=(1.0, 1.0)) -> Tuple[float, float]:
    """(My+, My-) in N m of a table hinge whose yield force comes from its member (ETABS's "Use
    Yield Force"): the nominal moments of the member's section with its bars at that end (phi 1,
    specified strengths) - beams at P = 0 (M3: + sagging, the bottom bars in tension), columns at
    P = P/(Ag f'c) of the table row.  ``strength``: (f'c, fy) factors, expected / specified.  Raises ValueError with the
    reason when it cannot."""
    from .interaction import ColumnSection, NotSupported, column_section
    t = dict(TABLE_DEFAULTS)
    t.update(table or {})
    dof = dof.upper()
    if dof not in ("M2", "M3"):
        raise ValueError("the yield force from the member is for M2 / M3 hinges")
    fr = model.frames.get(frame)
    if fr is None:
        raise ValueError(f"no frame {frame}")
    U = model.units
    L, S = U.factor("length"), U.factor("stress")
    th = (0.0, math.pi) if dof == "M3" else (math.pi / 2, 3 * math.pi / 2)
    if t["member"] == "column":
        try:
            cs = column_section(model, frame)
        except NotSupported as exc:
            raise ValueError(str(exc)) from None
        P = float(t["p_ratio"]) * cs.Ag * cs.fc
        if tuple(strength) != (1.0, 1.0):
            cs = copy.deepcopy(cs)
            cs.fc, cs.fy = cs.fc * float(strength[0]), cs.fy * float(strength[1])
        return mn_at(cs, P, th[0]), mn_at(cs, P, th[1])
    from ..model.beam_lines import beam_lines
    sec = model.frame_sections.get(fr.section)
    mat = model.materials.get(sec.material) if sec is not None else None
    if sec is None or mat is None or not getattr(mat, "fc", None):
        raise ValueError("not a concrete section with f'c")
    ends = _beam_ends(model, frame, beam_lines(model, [frame]))
    if not ends:
        raise ValueError("no beam bars (Detailing > Add/Edit Beam Rebar)")
    bars, _tie, _sec, r = ends["I" if end == "I" else "J"]
    bm = _mat(model, r.long_material)
    if bm is None or not bm.fy:
        raise ValueError("the beam bars have no material with fy")
    cs = ColumnSection(_rect((sec.t2 or 0.0) * L, (sec.t3 or 0.0) * L), bars, mat.fc * S * float(strength[0]),
                       bm.fy * S * float(strength[1]), (bm.E or 0.0) * S or 200e9)
    return mn_at(cs, 0.0, th[0]), mn_at(cs, 0.0, th[1])


def pm_curve(model, frame: str, dof: str, p_ref: float, n: int = 64, strength=(1.0, 1.0)):
    """(P (N, compression +, increasing), Mn(P)/Mn(P_ref) of the positive side, of the negative
    side) of an M2 / M3 hinge of concrete column ``frame`` (its section and bars, phi 1, the
    strengths times ``strength`` = (f'c, fy) factors): the P-M interaction the hinge follows while pushed (21 Dec 2026).
    ``p_ref`` (N, compression +): the axial force the hinge's curve is for.  Raises ValueError
    with the reason (no bars, not concrete, no moment at P_ref)."""
    from .interaction import NotSupported, column_section, section_point
    dof = dof.upper()
    if dof not in ("M2", "M3"):
        raise ValueError("P-M interaction is for M2 / M3 hinges")
    try:
        cs = copy.deepcopy(column_section(model, frame))
    except NotSupported as exc:
        raise ValueError(str(exc)) from None
    cs.fc *= float(strength[0])
    cs.fy *= float(strength[1])
    th = (0.0, math.pi) if dof == "M3" else (math.pi / 2, 3 * math.pi / 2)
    size = max(max(abs(p[0]) for p in cs.outline), max(abs(p[1]) for p in cs.outline))
    cs_ = [size * 1e-4 * (50.0 / 1e-4) ** (k / (n - 1)) for k in range(n)]  # neutral axis depths
    sides = []
    for t in th:
        pts = []
        for c in cs_:
            P, M2, M3, _e = section_point(cs, t, c)
            pts.append((P, abs(M3 * math.cos(t) + M2 * math.sin(t))))
        pts.sort()
        sides.append(pts)
    P = sorted({round(p, 6) for side in sides for p, _m in side})

    def at(side, x):
        for (p0, m0), (p1, m1) in zip(side, side[1:]):
            if p0 <= x <= p1:
                return m0 if p1 == p0 else m0 + (m1 - m0) * (x - p0) / (p1 - p0)
        return side[0][1] if x < side[0][0] else side[-1][1]
    out = []
    for side in sides:
        mref = at(side, p_ref)
        if mref <= 0:
            raise ValueError(f"no moment capacity at the axial force of the curve ({p_ref / 1e3:.4g} kN)")
        out.append([at(side, x) / mref for x in P])
    return P, out[0], out[1]


def pm_reference(model, frame: str, prop) -> float:
    """The axial force (N, compression +) a hinge's curve is for: a table hinge's P/(Ag f'c) x
    Ag f'c; else its ``pm_p_ref``."""
    if getattr(prop, "table", None) and getattr(prop, "yield_from_member", False):
        from .interaction import NotSupported, column_section
        t = dict(TABLE_DEFAULTS)
        t.update(prop.table)
        try:
            cs = column_section(model, frame)
        except NotSupported as exc:
            raise ValueError(str(exc)) from None
        return float(t["p_ratio"]) * cs.Ag * cs.fc
    return float(getattr(prop, "pm_p_ref", 0.0) or 0.0) * model.units.factor("force")


def generated_hinges(model) -> List[dict]:
    """The hinges whose yield force comes from their member, per frame and place (what the
    analysis will use): [{frame, property, place, dof, My+, My- (model units) or error}]."""
    from types import SimpleNamespace
    from .hinge_limits import assigned
    out = []
    cache = SimpleNamespace()  # (the gravity analysis, once)
    fM = model.units.factor("moment")
    for fname, fr in model.frames.items():
        for k, asg in enumerate(fr.hinges):
            try:
                hp, bad = assigned(model, asg, cache, fname), None
            except ValueError as exc:
                hp, bad = assigned(model, asg), str(exc)
            if hp is None or not getattr(hp, "yield_from_member", False):
                continue
            end = "I" if asg.relative_distance <= 0.5 else "J"
            row = {"frame": fname, "property": hp.name, "name": f"{fname}H{k + 1}", "place": asg.relative_distance,
                   "dof": hp.dof}
            try:
                if bad:
                    raise ValueError(bad)
                if (hp.table or {}).get("standard") in MEMBER_STANDARDS:
                    from .hinge_limits import member_hinge
                    (mp, lp), (mn, ln), P, _src = member_hinge(model, cache, fname, end, hp.dof, hp.table,
                                                              hp.yield_factor)
                    row.update(my_pos=mp / fM, my_neg=mn / fM, values="; ".join(
                        f"{sg}C {v.C:.4g}, IO {v.io:.4g}, LS {v.ls:.4g}, CP {v.cp:.4g}"
                        for sg, v in ((("", lp),) if lp == ln else (("+ ", lp), ("- ", ln)))) + f" (P {P / 1e3:.1f} kN)")
                elif member_based(hp.table):
                    from . import hinges_en1998_3 as EN
                    sp, sn = EN.member_hinge(model, fname, end, hp.dof, hp.table)
                    row.update(my_pos=sp.My / fM, my_neg=sn.My / fM, values=(
                        f"theta_y {sp.theta_y:.4g}, NC {sp.theta_pl:.4g}, SD {sp.sd_pl:.4g} (plastic)"
                        + ("" if abs(sn.theta_pl - sp.theta_pl) < 1e-9 else f"; - NC {sn.theta_pl:.4g}, SD {sn.sd_pl:.4g}")))
                else:
                    from .hinge_limits import concrete_factors
                    mp, mn = member_yield(model, fname, hp.dof, end, hp.table, concrete_factors(getattr(hp, "par", None)))
                    row.update(my_pos=mp / fM, my_neg=mn / fM)
            except ValueError as exc:
                row["error"] = str(exc)
            out.append(row)
    return out


def _rect(b, h):
    return [(-h / 2, -b / 2), (h / 2, -b / 2), (h / 2, b / 2), (-h / 2, b / 2)]


def mn_at(sec, P: float, theta: float) -> float:
    """The nominal moment (N m, >= 0) of ``sec`` (interaction.ColumnSection, SI) at the axial
    force ``P`` (N, compression +), the compression side towards ``theta`` (0: +local 2,
    M3 sagging for a beam)."""
    from .interaction import section_point
    lo, hi = 1e-6, 50.0 * max(max(abs(p[0]) for p in sec.outline), max(abs(p[1]) for p in sec.outline))
    p_lo = section_point(sec, theta, lo)[0]
    p_hi = section_point(sec, theta, hi)[0]
    if P <= p_lo:
        c = lo
    elif P >= p_hi:
        c = hi
    else:
        for _ in range(80):
            c = 0.5 * (lo + hi)
            if section_point(sec, theta, c)[0] < P:
                lo = c
            else:
                hi = c
        c = 0.5 * (lo + hi)
    _P, M2, M3, _e = section_point(sec, theta, c)
    return abs(M3 * math.cos(theta) + M2 * math.sin(theta))


def balanced_point(sec, theta: float) -> Tuple[float, float]:
    """(Pb, Mb) (N, N m; compression +) of ``sec`` at the balanced strain condition (ACI 318-19 21.2.2.1 and
    R21.2.2: the extreme compression fibre at 0.003 as the extreme tension bar reaches fy / Es), the
    compression side towards ``theta`` - the 'balance point' of the parametric concrete hinge (22 Dec 2026)."""
    from .interaction import EPS_CU, section_point
    n = (math.cos(theta), math.sin(theta))
    top = max(p[0] * n[0] + p[1] * n[1] for p in sec.outline)
    dt = max(top - (b[0] * n[0] + b[1] * n[1]) for b in sec.bars)
    c = EPS_CU * dt / (EPS_CU + sec.fy / sec.Es)
    P, M2, M3, _e = section_point(sec, theta, c)
    return P, abs(M3 * math.cos(theta) + M2 * math.sin(theta))


def beta1(fc: float) -> float:
    from .interaction import beta1 as b1
    return b1(fc)


def rho_balanced(fc: float, fy: float) -> float:
    """0.85 beta1 f'c / fy x 600 / (600 + fy) (SI, MPa)."""
    fcm, fym = fc / 1e6, fy / 1e6
    return 0.85 * beta1(fc) * fcm / fym * 600.0 / (600.0 + fym)


# ------------------------------------------------------------------ the hinges
@dataclass
class AutoOptions:
    primary: bool = True
    fy_factor: float = 1.0  # expected / specified
    fc_factor: float = 1.0
    beams: bool = True
    columns: bool = True
    replace: bool = True  # the frames' hinges replaced (else added)
    # (21 Dec 2026) the columns' M2 / M3 hinges follow the axial force while pushed (P-M)
    pm_columns: bool = True
    # (21 Dec 2026) the standard: DPT 1303-57 (Tables 7.3-1 / 7.3-2) or EN 1998-3 (Annex A)
    standard: str = SOURCE
    en_expression: str = "A.3"
    en_detailing: bool = True
    en_av: float = 1.0
    en_lv_ratio: float = 0.5
    # (22 Dec 2026) the rotations: "table" the standard's; "section" each member's section analysis, not over them
    # (design.hinge_limits; not for EN 1998-3), LC = lc_ratio x the length
    rotations: str = "table"
    lc_ratio: float = 0.5
    # (22 Dec 2026) ASCE 41-13 Table 10-11: the columns' transverse reinforcement details - "135" (ACI 318
    # conforming seismic details with 135-degree hooks), "90" (closed hoops with 90-degree hooks), "other"
    asce_detail: str = "135"
    # (22 Dec 2026) steel members (ASCE 41-13 Table 9-6, 41-17 Table 9-7.1): Fye = fy x this (Table 9-3 of the
    # edition: 1.10 for a material not listed) and K of PCL (41-13: AISC 360-10 E3)
    steel_factor: float = 1.10
    steel_k: float = 1.0
    # (23 Dec 2026) 41-17: web stiffeners of members shorter than 2.6 MCE/VCE (EBF link rows, note h)
    steel_link_stiffeners: int = 0
    # (22 Dec 2026) steel braces (ASCE 41-13 Table 9-7 / 41-17 Table 9-8): KL / frame length (9.5.2.3.2: 0.5 for
    # crossing braces on a common gusset, the end-to-end length with gussets, 0.7 work point to work point with
    # FR welded ends), connections to AISC 341 F2.6, tension-only bracing, Ry (AISC 341 Table A3.1: 41-17's
    # compactness limits); BRBs: beta, omega (qualification tests, AISC 341 K3), tested to 9.5.4.4.3
    braces: bool = True
    brace_k: float = 1.0
    brace_f26: bool = True
    brace_tension_only: bool = False
    brace_ry: float = 1.0
    # (23 Dec 2026) double-angle braces: the stitches' spacing (model length; AISC 360 E6), "welded" (welded or
    # pretensioned bolts) or "snug" (snug-tight bolts), stitches to AISC 341 F2.5b (note c); single angles:
    # the connected leg ("long" / "short", AISC 360 E5 (a))
    brace_stitch_a: float = 0.0
    brace_connectors: str = "welded"
    brace_stitches_ok: bool = True
    brace_angle_leg: str = "long"
    brb: bool = False
    brb_beta: float = 0.0
    brb_omega: float = 0.0
    brb_tested: bool = False
    # (22 Dec 2026, owner: adjustable in no less detail than ETABS's Auto Hinge Assignment Data) each "auto" / None /
    # "" is worked out by the program as before.  Beams: V "auto" (gravity + plastic moments), "case" (``beam_v_case``
    # of ``results``) or "user"; (rho - rho') / rho_bal; stirrups "yes" / "no" (conforming); condition iii / iv
    beam_v: str = "auto"
    beam_v_case: str = ""
    beam_v_value: float = 0.0  # (model units, as every force here)
    beam_rho: Optional[float] = None
    beam_conforming: str = "auto"
    beam_condition: str = "auto"  # "auto" (i or ii) | "i" .. "iv"
    # columns, concrete and steel: P (compression +) of the yield moments and, concrete 41-17, NUD with the lateral
    # forces ("same": P); the shear as V2 (for M3) and V3 (for M2), or the ratio VyE / VCol0E (41-17), Vp / Vo (41-13)
    col_p: str = "auto"
    col_p_case: str = ""
    col_p_value: float = 0.0
    col_nud: str = "same"  # "same" | "case" | "user"
    col_nud_case: str = ""
    col_nud_value: float = 0.0
    col_v: str = "auto"  # "auto" | "case" | "user" | "ratio"
    col_v_case: str = ""
    col_v2: float = 0.0
    col_v3: float = 0.0
    col_rho: Optional[float] = None  # Av / (bw s)
    col_s_d: Optional[float] = None
    col_condition: str = "auto"  # 41-13: "auto" | "i" .. "iv"; 41-17: "iv" = development or splicing
    # which hinges a column gets: "M2+M3" (two, apart) | "M2" | "M3" | "P-M2" | "P-M3" | "M2-M3" | "P-M2-M3"
    col_dofs: str = "M2+M3"
    steel_dofs: str = ""  # steel columns' own choice with ``steel_standard`` ("": col_dofs)
    # a steel column with P too large for the table (flexure force controlled): "none" | "elastic" | "drop"
    steel_force: str = "none"
    # all: where (``ends`` both / I / J, ``offset`` x the clear length from the face), after E ("drop" / "keep"), the
    # force at C / B (None: the program's), the cyclic models ("" the program's) and their parameters
    ends: str = "both"
    offset: float = 0.0
    after_e: str = "drop"
    ultimate: Optional[float] = None
    hyst_concrete: str = ""
    hyst_steel: str = ""
    hyst_params: Dict[str, Dict[str, float]] = field(default_factory=dict)  # {"concrete" / "steel": {...}}
    # (22 Dec 2026, owner: a standard for concrete, one for steel) the steel members' standard: AISC_342, "ASCE 41-17",
    # "ASCE 41-13"; "": ``standard`` for all, as before
    steel_standard: str = ""
    results: Any = field(default=None, repr=False, compare=False)  # the last analysis, for the cases above

    def is_plain(self) -> bool:
        """The first choices (ASCE 41-17, AISC 342-22) with nothing of the tables changed: the hinges then follow the
        model (hinge_limits.recommended)."""
        own = {k for k in self.changed() if not k.startswith(("en_", "brace_", "brb"))}
        from .hinge_limits import EXPECTED
        if (self.fc_factor, self.fy_factor) == EXPECTED:  # (ASCE 41-17's own)
            own -= {"fc_factor", "fy_factor"}
        return self.standard == "ASCE 41-17" and self.steel_standard == AISC_342 and self.col_dofs == "P-M2-M3" and \
            self.steel_dofs == PARAMETRIC and not own - {"standard", "steel_standard", "replace", "ends", "offset", "col_dofs",
                                                         "steel_dofs"}

    def changed(self) -> Dict[str, Any]:
        """The options that are not as they start (kept with the hinges, so the window opens on them again)."""
        base = AutoOptions()
        return {f.name: copy.deepcopy(getattr(self, f.name)) for f in dataclasses.fields(self)
                if f.name != "results" and getattr(self, f.name) != getattr(base, f.name)}


def case_forces(results, frame: str, case: str) -> Tuple[float, float, float]:
    """(P, |V2|, |V3|) of a frame's two ends in a load case or combination already analysed (model units): P the
    largest compression (+), or the largest tension (-) without any; the envelope's extremes."""
    if results is None:
        raise ValueError(f"case {case}: run the analysis first")
    import numpy as np
    try:
        st = results.frame_forces(frame, case)
    except Exception as exc:  # noqa: BLE001 (a case not run)
        raise ValueError(f"no results of {case} for frame {frame} ({exc})") from None
    a = np.vstack([np.asarray(f, float)[[0, -1]] for f in (st.forces, st.forces_min) if f is not None])
    comp = float((-a[:, 0]).max())
    return (comp if comp > 0 else float((-a[:, 0]).min())), float(np.abs(a[:, 1]).max()), float(np.abs(a[:, 2]).max())


def option_P(opt: "AutoOptions", model, frame: str, P: float) -> Tuple[float, str]:
    """(P N, words) of a column by the option: ``P`` (gravity) unless a case or a value is chosen."""
    fF = model.units.factor("force")
    if opt.col_p == "user":
        return opt.col_p_value * fF, "as given"
    if opt.col_p == "case":
        return case_forces(opt.results, frame, opt.col_p_case)[0] * fF, f"from {opt.col_p_case}"
    return P, ""


@dataclass
class AutoHinge:
    frame: str
    end: str  # I | J
    dof: str  # M3 | M2
    name: str
    my_pos: float  # N m
    my_neg: float
    params: Tuple[float, ...]  # a, b, c, IO, LS, CP
    params_neg: Optional[Tuple[float, ...]]
    row: str
    notes: List[str] = field(default_factory=list)
    p_gravity: Optional[float] = None  # a column: its gravity axial force (N, compression +)
    strength: Tuple[float, float] = (1.0, 1.0)  # (f'c, fy) factors of its section
    source: str = SOURCE
    info: Dict[str, Any] = field(default_factory=dict)
    # (22 Dec 2026) the force rise B -> C as a fraction of B (+, -): None - flat (hardening_ratio); a BRB:
    # omega - 1 and beta omega - 1 (ASCE 41 9.5.4.3.3)
    hardening: Optional[Tuple[float, float]] = None
    other: Optional["AutoHinge"] = None  # (22 Dec 2026) an interacting hinge: its M2 values (this: M3)
    p_cut: float = 0.0  # the axial force the strengths are for (N, compression +), whether My follows P or not
    used: Dict[str, Any] = field(default_factory=dict, repr=False)  # what went into the table row (SI; hinge_limits.INPUTS)


@dataclass
class PartialHinge:
    """(23 Dec 2026) A brace the standard's table has no row for on one side: what the program computed
    (SI: N, m) for a hinge made with the engineer's own values for the missing side (user_values_hinge)."""
    frame: str
    name: str
    standard: str
    Pt: float  # expected tensile yield (N)
    Pc: float  # expected buckling strength PCE (N)
    dT: float  # Delta_T (m)
    dc: float  # Delta_c (m)
    t: Optional[Tuple[float, ...]]  # tension a, b, c, IO, LS, CP (m; c a ratio) - None: no row
    c: Optional[Tuple[float, ...]]  # compression
    missing: List[str]  # "t" / "c"
    why: str
    row: str
    notes: List[str] = field(default_factory=list)
    tension_only: bool = False


@dataclass
class AutoReport:
    hinges: List[AutoHinge] = field(default_factory=list)
    skipped: List[Tuple[str, str]] = field(default_factory=list)  # (frame, why)
    notes: List[str] = field(default_factory=list)
    partial: List[PartialHinge] = field(default_factory=list)  # (23 Dec 2026) braces with a missing row
    # (22 Dec 2026) recommended hinges: {name: property}, {frame: names}, and each one's values to show
    props: Dict[str, Any] = field(default_factory=dict)
    given: Dict[str, List[str]] = field(default_factory=dict)
    shown: List[AutoHinge] = field(default_factory=list)


USER_VALUES = "USER VALUES - not from the ASCE 41 tables"


def user_values_hinge(model, ph: PartialHinge, values: Dict[str, Tuple[float, ...]], source: str) -> AutoHinge:
    """(23 Dec 2026) The hinge of a brace whose table has no row for a side, with the engineer's values for
    that side: ``values`` {"t" / "c": (a, b, c, IO, LS, CP)} - a, b, IO, LS, CP as multiples of Delta_T
    (tension) or Delta_c (compression), c the residual ratio; ``source`` where they come from (tests per
    ASCE 41 7.6, a study, a judgement - required).  The known side keeps the table's values.  Refused
    (ValueError) when a value is out of order or the source is missing."""
    source = (source or "").strip()
    if not source:
        raise ValueError("say where the values come from (tests per ASCE 41 7.6, a study, a judgement)")
    sides = {}
    for side in ("t", "c"):
        if side in ph.missing:
            if side not in values:
                raise ValueError(f"no values for the {'tension' if side == 't' else 'compression'} side")
            a, b, c, io, ls, cp = (float(x) for x in values[side])
            if not (a >= 0 and b >= a and 0 <= c <= 1 and 0 <= io <= ls <= cp <= b):
                raise ValueError("values out of order: need 0 <= a <= b, 0 <= c <= 1, 0 <= IO <= LS <= CP <= b")
            d = ph.dT if side == "t" else ph.dc
            sides[side] = (a * d, b * d, c, io * d, ls * d, cp * d)
        else:
            sides[side] = getattr(ph, side)
    Lm = model.units.factor("length")
    tv = tuple(x / Lm if i != 2 else x for i, x in enumerate(sides["t"]))
    cv = tuple(x / Lm if i != 2 else x for i, x in enumerate(sides["c"]))
    told = ", ".join(("tension" if s_ == "t" else "compression") + " (a, b, c, IO, LS, CP = "
                     + ", ".join(f"{x:g}" for x in values[s_]) + (" x Delta_T)" if s_ == "t" else " x Delta_c)")
                     for s_ in ph.missing)
    row = f"{ph.row}; {USER_VALUES}: {told} - source: {source}"
    notes = list(ph.notes) + [f"no table row: {ph.why}"]
    return AutoHinge(ph.frame, "I", "P", ph.name, ph.Pt, ph.Pc, tv, cv, row, notes,
                     source=f"{ph.standard} + user values",
                     info={"standard": ph.standard, "member": "steel brace", "user_values": {
                         "sides": list(ph.missing), "values": {k: list(values[k]) for k in ph.missing},
                         "source": source}})


def gravity_case_loads(model, standard: str = "") -> Dict[str, float]:
    """QG = 1.1 (QD + QL), QL 25 % of the unreduced live load (5.2.8, Eq. 5.2-4): {pattern: scale}.
    (22 Dec 2026) ASCE 41-17: Eq. 7-3, QG = QD + QL + QS (QL 25 % of the unreduced live load, QS the snow)."""
    out = {}
    e17 = standard in ("ASCE 41-17", RECOMMENDED)
    for n, p in model.load_patterns.items():
        t = p.type
        if t in ("Dead", "SuperDead"):
            out[n] = 1.0 if e17 else 1.1
        elif t in ("Live", "ReducibleLive", "RoofLive"):
            out[n] = 0.25 if e17 else 1.1 * 0.25
        elif e17 and t == "Snow":
            out[n] = 1.0
    return out


def gravity_forces(model, loads: Dict[str, float]):
    """Linear analysis of the gravity ``loads`` on a copy of the model: a Results object, its
    case "__QG"."""
    from ..engine.solvers import Engine
    from ..mesh.mesher import build_analysis_model
    from ..model.loads import LinearStaticCase
    from ..results import Results
    m = copy.deepcopy(model)
    m.load_cases = {"__QG": LinearStaticCase("__QG", dict(loads))}
    # (25 Dec 2026: a wrong name was cleared here - a model with a combination could not be analysed: no gravity P)
    m.load_combinations = {}
    am = build_analysis_model(m)
    eng = Engine(m, am)
    res = eng.run(["__QG"])
    return Results(m, am, res, eng)


def _beam_ends(model, frame, lines):
    """{end: (bars [(y2, y3, area m2)], stirrup (size area m2, legs, spacing m), section)} at
    the frame's two ends (its beam line's bars there)."""
    from ..model.beam_lines import line_of
    from ..model.beam_rebar import section_at
    line = line_of(lines, frame)
    if line is None:
        return None
    a, b = line.frame_stations(frame)
    fr = model.frames[frame]
    i = line.frames.index(frame)
    forward = line.points[i] == fr.point_i
    L = model.units.factor("length")
    sizes = model.rebar_sizes
    eps = 1e-3 * max(b - a, 1e-9)
    out = {}
    for end in ("I", "J"):
        st = (a + eps if forward else b - eps) if end == "I" else (b - eps if forward else a + eps)
        cut = section_at(model, line, st)
        r = cut.get("r")
        if r is None or not cut["pattern"]:
            return None
        bars = [(y2, y3, (sizes[sz].area if sz in sizes else 0.0) * L * L) for y2, y3, _db, sz in cut["pattern"]]
        zk = cut["zones"][0] or cut["zones"][1]
        z = r.zones.get(zk) if zk else None
        tie = None
        if z is not None and z.stirrup_size in sizes and z.stirrup_spacing:
            tie = (sizes[z.stirrup_size].area * L * L, int(z.stirrup_legs or 2), z.stirrup_spacing * L)
        out[end] = (bars, tie, cut["section"], r)
    return out


def _mat(model, name):
    m = model.materials.get(name or "")
    return m


def auto_hinges(model, frames: Sequence[str], opt: AutoOptions, grav=None) -> AutoReport:
    """The hinges of DPT 1303-57 for ``frames`` (concrete beams and columns with their bars):
    a report with each hinge (the properties are made by :func:`apply`).  ``opt.standard`` EN
    1998-3: by its Annex A (hinges_en1998_3).  ``opt.rotations`` "section": see _section_rotations."""
    if opt.standard == RECOMMENDED or opt.steel_standard and opt.is_plain():
        return _recommended(model, frames, opt, grav)
    if opt.steel_standard:
        return _two_standards(model, frames, opt, grav)
    if opt.col_dofs.startswith("P-M") and not opt.pm_columns:
        opt = dataclasses.replace(opt, pm_columns=True)
    if opt.col_dofs == PARAMETRIC:
        cols = [f for f in frames if f in model.frames and model.frames[f].type == "Column"]
        rep = auto_hinges(model, [f for f in frames if f not in cols], dataclasses.replace(opt, col_dofs="M2+M3"), grav)
        _parametric(model, cols, opt, rep)
        return rep
    rep = _table_hinges(model, frames, opt, grav)
    if getattr(opt, "rotations", "table") == "section" and not str(opt.standard).startswith("EN"):
        _section_rotations(model, rep, opt, grav)
    _by_options(model, rep, opt)
    return rep


PARAMETRIC = "Parametric P-M2-M3"


def _parametric(model, cols, opt: "AutoOptions", rep: "AutoReport") -> None:
    """Columns with one parametric P-M2-M3 hinge a material: every member's own values by ``MEMBER_TABLE`` (concrete
    ASCE 41-17, steel AISC 342-22), or by its section (``rotations``); tried here for each."""
    from types import SimpleNamespace
    from ..model.nonlinear import HingeProperty
    from .hinge_limits import EXPECTED, is_steel, member_hinge
    am = SimpleNamespace()
    how = "section" if opt.rotations == "section" else "table"
    std = MEMBER_SECTION if how == "section" else MEMBER_TABLE
    for f in cols:
        steel = is_steel(model, f)
        name = f"AUTO Parametric {'Steel' if steel else 'Concrete'}"
        par = {"limits": how, "lb": 1.0}
        if not steel and (opt.fc_factor, opt.fy_factor) == EXPECTED:
            par["inputs"] = {"strength": "expected"}
        try:
            P0 = option_P(opt, model, f, 0.0)[0] if opt.col_p != "auto" else None
            if opt.col_p == "user":
                par.update(pg="typed", stiff_P=opt.col_p_value)
            elif opt.col_p == "case":
                rep.skipped.append((f, "parametric: P is the gravity force or a given value, not a case's"))
                continue
            if P0 is not None:
                am._gravity_QG = ({"given": 1.0}, {f: P0})
            t = {"standard": std, "lv_ratio": opt.lc_ratio, "lb_ratio": 1.0, "inputs": par.get("inputs") or {}}
            for dof in ("M3", "M2"):
                for end in ("I", "J"):
                    a, b, P, _s = member_hinge(model, am, f, end, dof, t, opt.steel_factor)
                    v = [(x.C, x.E, x.c, x.io, x.ls, x.cp) for x in (a[1], b[1])]
                    rep.shown.append(AutoHinge(f, end, dof, f"{f}-{dof}-{end}", a[0], b[0], v[0], v[1], a[1].text, [],
                                               p_gravity=P, source=std))
        except Exception as exc:  # noqa: BLE001 (said for the member)
            rep.shown = [h for h in rep.shown if h.frame != f]
            rep.skipped.append((f, f"parametric: {exc}"))
            continue
        rep.props[name] = HingeProperty(
            name, "PARS" if steel else "PARC", [(0.0, 1.0), (0.0, 1.0), (0.0, 0.0), (0.0, 0.0)], force_sf=0.0,
            deformation_sf=1.0, yield_from_member=True, use_yield_deformation=True, hysteresis="Isotropic", par=par,
            lc_ratio=opt.lc_ratio, yield_factor=opt.steel_factor, pm_surface="AISC 342-22" if steel else "ACI 318 phi 1",
            source_info={"dofs": PARAMETRIC})
        rep.given[f] = [name]
    if cols:
        rep.notes.append("parametric columns: concrete by ASCE 41-17, steel by AISC 342-22, each member's own values")
        unused = [w for k, w in (("ultimate", "C / B"), ("after_e", "after E"), ("steel_force", "P too large")) if
                  k in opt.changed()]
        if unused:
            rep.notes.append("not used by the parametric columns: " + ", ".join(unused))


def places(opt) -> List[Tuple[str, float]]:
    """[(end, relative place)] of the options: ``offset`` x the clear length from the faces."""
    o = min(max(float(opt.offset), 0.0), 0.5)
    return [(e, r) for e, r in (("I", o), ("J", 1.0 - o)) if opt.ends in ("both", e)]


def _two_standards(model, frames, opt: "AutoOptions", grav) -> "AutoReport":
    """Concrete members by ``standard``, steel ones by ``steel_standard``, in one report."""
    from .hinge_limits import is_steel
    fr = [f for f in frames if f in model.frames]
    steel = [f for f in fr if is_steel(model, f)]
    rep = AutoReport()
    for fs, std in (([f for f in fr if f not in steel], opt.standard), (steel, opt.steel_standard)):
        if not fs:
            continue
        dofs = opt.col_dofs
        if fs is steel:
            # (the parametric steel hinge takes AISC 342-22's values: with another standard the plain one)
            dofs = opt.steel_dofs or dofs
            dofs = "P-M2-M3" if dofs == PARAMETRIC and std != AISC_342 else dofs
        elif dofs == PARAMETRIC and std != "ASCE 41-17":
            dofs = "P-M2-M3"
        r = auto_hinges(model, fs, dataclasses.replace(opt, standard=std, steel_standard="", col_dofs=dofs), grav)
        rep.hinges += r.hinges
        rep.skipped += r.skipped
        rep.partial += r.partial
        rep.shown += r.shown
        rep.props.update(r.props)
        rep.given.update(r.given)
        rep.notes += [x for x in r.notes if x not in rep.notes]
    return rep


def _by_options(model, rep: "AutoReport", opt: "AutoOptions") -> None:
    """(22 Dec 2026) The options every standard shares on the hinges made: a column's degrees of freedom (one of two,
    or the two axes as one interacting hinge) and the ends."""
    two, keep = {}, []
    for h in rep.hinges:
        if h.dof in ("M2", "M3"):
            if opt.ends != "both" and h.end != opt.ends:
                continue
            if model.frames[h.frame].type == "Column" and opt.col_dofs != "M2+M3" and not h.info.get("force"):
                if opt.col_dofs in ("M2-M3", "P-M2-M3"):
                    two.setdefault((h.frame, h.end), {})[h.dof] = h
                    continue
                if h.dof != opt.col_dofs[-2:]:
                    continue
                h.info["dofs"] = opt.col_dofs
                h.p_gravity = None if opt.col_dofs in ("M2", "M3") else h.p_gravity
        keep.append(h)
    for (f, end), ax in two.items():
        if len(ax) < 2:
            rep.skipped.append((f, f"{end}: values of one axis only: no {opt.col_dofs} hinge"))
            continue
        h = ax["M3"]
        dof = "IPMM" if opt.col_dofs == "P-M2-M3" else "M2-M3"
        keep.append(dataclasses.replace(h, dof=dof, name=f"{f}-{opt.col_dofs}-{end}", other=ax["M2"],
                                        info=dict(h.info, dofs=opt.col_dofs), row=f"M3: {h.row} | M2: {ax['M2'].row}"))
    rep.hinges = keep


def _recommended(model, frames, opt: AutoOptions, grav) -> AutoReport:
    """(22 Dec 2026, owner) hinge_limits.recommended for beams and columns; braces by ASCE 41-17."""
    import dataclasses
    from .hinge_limits import EXPECTED, recommended
    expected = (opt.fc_factor, opt.fy_factor) == EXPECTED
    fr = [f for f in frames if f in model.frames]
    br = [f for f in fr if model.frames[f].type == "Brace"]
    rep = _table_hinges(model, br, dataclasses.replace(opt, standard="ASCE 41-17"), grav) if br else AutoReport()
    rows = []
    rep.props, rep.given, none = recommended(model, [f for f in fr if f not in br], rows=rows, expected=expected)
    rep.skipped += list(none.items())
    for f, dof, end, my, lim, P in rows:
        v = [(x.C, x.E, x.c, x.io, x.ls, x.cp) for x in lim]
        rep.shown.append(AutoHinge(f, end, dof, f"{f}-{dof}-{end}", my[0], my[1], v[0], v[1], lim[0].text,
                                   [w for w in {x.warn for x in lim} if w], p_gravity=P, source=MEMBER_TABLE))
    rep.notes.append("concrete by ASCE 41-17, steel by AISC 342-22, at each member's gravity axial force; the values "
                     "follow the model when a section or its bars change; "
                     + ("concrete and bars at 1.50 f'c, 1.25 fy (ASCE 41-17 Table 10-1)" if expected else
                        "strengths as the materials give them"))
    return rep


def _section_rotations(model, rep: "AutoReport", opt: "AutoOptions", grav) -> None:
    """(22 Dec 2026, owner) The flexural hinges of ``rep`` with the rotations of each member's own section
    (hinge_limits.by_section) in place of the table's, never over them; beyond C the table's E and residual.  Shear
    met before yield: a, IO, LS, CP 0.  What cannot be worked out keeps the table's values and says why."""
    from . import hinge_limits as HL
    from .hinges_steel41 import NoPlastic
    U = model.units
    cache = {}
    n = 0
    for h in rep.hinges:
        if h.dof not in ("M2", "M3"):
            continue
        key = (h.frame, h.dof)
        if key not in cache:
            fr = model.frames[h.frame]
            L = _length(model, h.frame) * U.factor("length")
            steel = HL.is_steel(model, h.frame)
            P = 0.0
            if fr.type == "Column" and opt.col_p != "auto":
                P = option_P(opt, model, h.frame, 0.0)[0]
            elif grav is not None and (steel or fr.type != "Beam"):
                try:
                    ef = grav.frame_end_forces(h.frame, "__QG")
                    a, b = -float(ef[0][0]), -float(ef[1][0])
                    P = (max(a, b) if max(a, b) > 0 else min(a, b)) * U.factor("force")
                except Exception:  # noqa: BLE001 (a frame not in the analysis)
                    P = 0.0
            try:
                cache[key] = HL.by_section(model, h.frame, h.dof, P, opt.lc_ratio * L, HL.expected_yield(
                    model, h.frame, h.strength[1]) if steel else 0.0, (1.0, 1.0) if steel else tuple(h.strength))
            except NoPlastic as exc:
                cache[key] = (None, str(exc))
            except ValueError as exc:
                cache[key] = str(exc)
        got = cache[key]
        if isinstance(got, str):
            h.notes.append(f"section analysis not possible ({got}): the table's values")
            continue
        n += 1
        if got[0] is None:
            h.row = f"section analysis: {got[1]}; {h.row}"
            h.params, h.params_neg = ((0.0, p[1], p[2], 0.0, 0.0, 0.0) if p is not None else None
                                      for p in (h.params, h.params_neg))
            continue

        def one(sec, p):
            v = HL.held(sec, HL.Limits(p[0], p[1], p[2], p[3], p[4], p[5], 0.0, "table"))
            return (v.C, v.E, v.c, v.io, v.ls, v.cp)
        h.params, h.params_neg = one(got[0], h.params), one(got[1], h.params_neg or h.params)
        h.row = f"section analysis, not over the table: {got[0].text}; table: {h.row}"
        h.notes += [x for x in {got[0].warn, got[1].warn} if x]
    rep.notes.append(f"rotations of {n} bending hinges from the members' sections (Priestley et al. 2007: moment - "
                     f"curvature, shear strength falling with ductility; LC = {opt.lc_ratio:g} L), not over the table's")


def _table_hinges(model, frames: Sequence[str], opt: AutoOptions, grav=None) -> AutoReport:
    """The standard's tables (auto_hinges)."""
    if str(getattr(opt, "standard", SOURCE)).startswith("EN"):
        from . import hinges_en1998_3 as EN

        def _steel(f):
            fr = model.frames.get(f)
            sec = model.frame_sections.get(fr.section) if fr is not None else None
            mat = model.materials.get(sec.material) if sec is not None else None
            return fr is not None and fr.type in ("Beam", "Column") and mat is not None and (
                getattr(mat, "type", "") or "").lower() == "steel"
        st = [f for f in frames if _steel(f)]
        rep = EN.auto_hinges(model, [f for f in frames if f not in st], opt, grav)
        if st:
            _steel_hinges(model, st, opt, "EN 1998-3", grav, rep)
        return rep
    std = str(getattr(opt, "standard", SOURCE))
    asce = std if std in ("ASCE 41-06", "ASCE 41-13", "ASCE 41-17") else None
    from . import hinges_asce41 as A41
    from ..model.beam_lines import beam_lines
    from .interaction import ColumnSection, NotSupported, column_section
    from .slenderness import auto_lu
    rep = AutoReport()
    U = model.units
    L = U.factor("length")
    S = U.factor("stress")
    beams = [f for f in frames if f in model.frames and model.frames[f].type == "Beam"] if opt.beams else []
    cols = [f for f in frames if f in model.frames and model.frames[f].type == "Column"] if opt.columns else []
    # (22 Dec 2026) steel beams and columns: ASCE 41-13 Table 9-6 / 41-17 Table 9-7.1; steel braces: Table 9-7 /
    # 9-8 (hinges_steel41)
    def is_steel(f):
        sec = model.frame_sections.get(model.frames[f].section)
        mat = model.materials.get(sec.material) if sec is not None else None
        return mat is not None and (getattr(mat, "type", "") or "").lower() == "steel"
    braces = [f for f in frames if f in model.frames and model.frames[f].type == "Brace" and is_steel(f)] \
        if getattr(opt, "braces", True) else []
    for f in frames:
        if f in model.frames and model.frames[f].type not in ("Beam", "Column") and f not in braces:
            rep.skipped.append((f, f"a {model.frames[f].type.lower()}: hinges of beams, columns and steel braces only"))
    steel = [f for f in beams + cols if is_steel(f)] + braces
    beams = [f for f in beams if f not in steel]
    cols = [f for f in cols if f not in steel]
    if steel:
        _steel_hinges(model, steel, opt, std, grav, rep)
    lines = beam_lines(model, beams) if beams else []

    def fs_of(f):
        sec = model.frame_sections.get(model.frames[f].section)
        mat = model.materials.get(sec.material) if sec is not None else None
        return sec, mat

    def end_forces(f):
        if grav is None:
            return None
        try:
            return grav.frame_end_forces(f, "__QG")
        except Exception:  # noqa: BLE001 (a frame not in the analysis)
            return None

    for f in beams:
        sec, mat = fs_of(f)
        if sec is None or mat is None or not getattr(mat, "fc", None):
            rep.skipped.append((f, "not a concrete section with f'c"))
            continue
        ends = _beam_ends(model, f, lines)
        if not ends:
            rep.skipped.append((f, "no beam bars (Detailing > Add/Edit Beam Rebar)"))
            continue
        b, h = (sec.t2 or 0.0) * L, (sec.t3 or 0.0) * L
        if b <= 0 or h <= 0:
            rep.skipped.append((f, "the section has no width or depth"))
            continue
        fc = mat.fc * S * opt.fc_factor
        r0 = ends["I"][3]
        bm = _mat(model, r0.long_material)
        tm = _mat(model, r0.tie_material) or bm
        if bm is None or not bm.fy:
            rep.skipped.append((f, "choose the beam bars' material (its fy)"))
            continue
        fy = bm.fy * S * opt.fy_factor
        fyt = (tm.fy * S if tm is not None and tm.fy else bm.fy * S) * opt.fy_factor
        Es = (bm.E or 0.0) * S or 200e9
        ef = end_forces(f)
        beam_case_v = 0.0
        if opt.beam_v == "case":
            try:
                beam_case_v = case_forces(opt.results, f, opt.beam_v_case)[1] * U.factor("force")
            except ValueError as exc:
                rep.skipped.append((f, str(exc)))
                continue
        Lf = _length(model, f) * L
        half = [0.0, 0.0]
        for k, pt in enumerate((model.frames[f].point_i, model.frames[f].point_j)):
            for g in model.frames.values():
                if g.type == "Column" and pt in (g.point_i, g.point_j):
                    cs = model.frame_sections.get(g.section)
                    if cs is not None:
                        half[k] = max(half[k], max(cs.t2 or 0.0, cs.t3 or 0.0) * L / 2)
        lc = max(Lf - half[0] - half[1], 0.25 * Lf)
        mns = {}
        for end, (bars, tie, _secname, _r) in ends.items():
            cs = ColumnSection(_rect(b, h), bars, fc, fy, Es)
            mp, mn = mn_at(cs, 0.0, 0.0), mn_at(cs, 0.0, math.pi)
            mns[end] = (mp, mn, bars, tie)
        mp_any = max(v[0] for v in mns.values())
        mn_any = max(v[1] for v in mns.values())
        for end, (mp, mn, bars, tie) in mns.items():
            notes = []
            top = [x for x in bars if x[0] > 0]
            bot = [x for x in bars if x[0] <= 0]
            As_t, As_b = sum(x[2] for x in top), sum(x[2] for x in bot)

            def depth(group, from_top):
                if not group:
                    return 0.9 * h
                A = sum(x[2] for x in group)
                yc = sum(x[0] * x[2] for x in group) / A
                return h / 2 - yc if not from_top else h / 2 + yc
            d_pos = depth(bot, False)  # sagging: the bottom bars in tension, from the top
            d_neg = depth(top, True)  # hogging: the top bars, from the bottom
            rb = rho_balanced(fc, fy)
            vg = 0.0
            if ef is not None:
                vg = abs(float(ef[0 if end == "I" else 1][1])) * U.factor("force")
            else:
                notes.append("no gravity forces: Vgravity taken as 0")
            V = vg + (mp_any + mn_any) / lc
            v_said = f"V {V / 1e3:.1f} kN (gravity {vg / 1e3:.1f} + (Mn+ + Mn-) / clear span {lc:.2f} m)"
            if opt.beam_v != "auto":
                V = abs(opt.beam_v_value) * U.factor("force") if opt.beam_v == "user" else beam_case_v
                v_said = f"V {V / 1e3:.1f} kN ({'as given' if opt.beam_v == 'user' else 'from ' + opt.beam_v_case})"
            d = max(d_pos, d_neg)
            sq = math.sqrt(fc / 1e6)
            v_index = V / (b * 1000 * d * 1000 * sq)
            Vc = 0.17 * sq * b * 1000 * d * 1000
            if tie is not None:
                av, legs, s = tie
                Vs = legs * av * fyt * d / s
                s_d = s / d
            else:
                Vs, s_d = 0.0, math.inf
                notes.append("no stirrups at this end")
            shear_ctrl = V > Vc + Vs
            if opt.beam_condition in ("i", "ii") and shear_ctrl != (opt.beam_condition == "ii"):
                notes.append(f"condition {opt.beam_condition} chosen (the program finds {'ii, shear' if shear_ctrl else 'i, flexure'})")
                shear_ctrl = opt.beam_condition == "ii"
            conforming = tie is not None and s_d <= 1.0 / 3.0 + 1e-9 and Vs >= 0.75 * V
            if opt.beam_conforming in ("yes", "no") and conforming != (opt.beam_conforming == "yes"):
                notes.append(f"stirrups taken as {'' if not conforming else 'not '}conforming, as chosen (the program "
                             f"finds them {'not ' if not conforming else ''}conforming)")
                conforming = opt.beam_conforming == "yes"
            chosen = None
            if opt.beam_condition in ("iii", "iv"):
                try:
                    chosen = A41.beam_condition(asce or SOURCE, opt.beam_condition, s_d)
                except ValueError as exc:
                    notes.append(str(exc))
                if chosen and shear_ctrl:
                    notes.append("the program finds condition ii (shear) too: the smaller values are to be used (note b)")
            out, rhos = [], []
            for sign, (As, Asp, dd) in (("+", (As_b, As_t, d_pos)), ("-", (As_t, As_b, d_neg))):
                rr = (As - Asp) / (b * dd) / rb if rb > 0 and dd > 0 else 0.0
                if opt.beam_rho is not None:
                    rr = opt.beam_rho
                rhos.append(rr)
                if chosen:
                    vals, row = chosen
                elif asce:
                    vals, row = A41.beam_params(asce, rr, conforming, A41.psi_index(v_index), opt.primary,
                                                shear_ctrl, s_d)
                else:
                    vals, row = beam_params(rr, conforming, v_index, opt.primary, shear_ctrl, s_d)
                out.append((vals, row))
            notes.append(f"{v_said}, "
                         f"Vn {(Vc + Vs) / 1e3:.1f} kN; stirrups s/d {s_d:.2f}")
            if asce:
                notes.append(f"{asce}: Vn = Vc + Vs as DPT's Auto (ACI 318: 0.17 sqrt(f'c) bw d + Av fy d / s); "
                             "conditions iii, iv (development, embedment) not detected")
            rep.hinges.append(AutoHinge(f, end, "M3", f"{f}-M3-{end}", mp, mn, out[0][0], out[1][0],
                                        out[0][1] + " | negative: " + out[1][1], notes,
                                        strength=(opt.fc_factor, opt.fy_factor), source=asce or SOURCE,
                                        info={"standard": asce or SOURCE, "member": "beam", "primary": opt.primary,
                                              "factors": [opt.fc_factor, opt.fy_factor]},
                                        used={"rho": tuple(rhos), "stirrups": "yes" if conforming else "no", "V": V,
                                              "beam_condition": opt.beam_condition if chosen else
                                              "ii" if shear_ctrl else "i"}))
    for f in cols:
        sec, mat = fs_of(f)
        try:
            cs0 = column_section(model, f)
        except NotSupported as exc:
            rep.skipped.append((f, str(exc)))
            continue
        except Exception as exc:  # noqa: BLE001
            rep.skipped.append((f, str(exc)))
            continue
        cs = copy.deepcopy(cs0)
        cs.fc *= opt.fc_factor
        cs.fy *= opt.fy_factor
        Ag = cs.Ag
        ef = end_forces(f)
        P = 0.0
        notes = []
        if ef is not None:
            P = max(-float(ef[0][0]), -float(ef[1][0]), 0.0) * U.factor("force")  # (CSI P: tension +)
        else:
            notes.append("no gravity forces: P taken as 0")
        try:
            P, p_said = option_P(opt, model, f, P)
            P = max(P, 0.0)
            nud, nud_said = P, ""
            if opt.col_nud == "user":
                nud, nud_said = max(opt.col_nud_value * U.factor("force"), 0.0), "as given"
            elif opt.col_nud == "case":
                nud, nud_said = max(case_forces(opt.results, f, opt.col_nud_case)[0], 0.0) * U.factor("force"), \
                    f"from {opt.col_nud_case}"
            case_v = case_forces(opt.results, f, opt.col_v_case) if opt.col_v == "case" else None
        except ValueError as exc:
            rep.skipped.append((f, str(exc)))
            continue
        lu = max(auto_lu(model, f), 0.1)
        fr = model.frames[f]
        from ..model.column_rebar import own_bars
        r = getattr(fr, "reinforcement", None)
        r = model.design.column_reinforcement.get(r) if isinstance(r, str) else (r or own_bars(fr))
        sizes = model.rebar_sizes
        tie_a = (sizes[r.tie_size].area * L * L) if (r is not None and r.tie_size in sizes) else 0.0
        s = ((r.tie_spacing_end or r.tie_spacing) * L) if r is not None else 0.0
        tm = _mat(model, getattr(r, "tie_material", "")) or _mat(model, getattr(r, "long_material", ""))
        fyt = tm.fy * S * opt.fy_factor if tm is not None and tm.fy else cs.fy  # (cs: times the factor already)
        sq = math.sqrt(cs.fc / 1e6)
        s0 = s
        for dof, theta, depth_dim, width_dim, legs in (
                ("M3", 0.0, sec.t3, sec.t2 or sec.t3, getattr(r, "tie_legs_2", 2)),
                ("M2", math.pi / 2, sec.t2 or sec.t3, sec.t3, getattr(r, "tie_legs_3", 2))):
            hh, bw = depth_dim * L, width_dim * L
            s = s0
            if getattr(r, "ties_kind", "") == "spiral":
                legs = 2
            my = mn_at(cs, P, theta)
            my_n = mn_at(cs, P, theta + math.pi)
            d = 0.8 * hh
            Vp = (my + my_n) / lu
            v_said = ""
            if opt.col_v == "user":
                Vp, v_said = abs(opt.col_v2 if dof == "M3" else opt.col_v3) * U.factor("force"), " (as given)"
            elif case_v is not None:
                Vp, v_said = case_v[1 if dof == "M3" else 2] * U.factor("force"), f" (from {opt.col_v_case})"
            v_index = Vp / (bw * 1000 * d * 1000 * sq)
            av = legs * tie_a
            rho_t = av / (bw * s) if s > 0 and bw > 0 else 0.0
            if opt.col_rho is not None:  # (Av of that ratio at the spacing there)
                rho_t = opt.col_rho
                s = s if s > 0 else (opt.col_s_d or 0.5) * d
                av = rho_t * bw * s
            sp = s if opt.col_s_d is None else opt.col_s_d * d  # (the spacing of the s/d rules)
            ratio = None if opt.col_v != "ratio" else abs(opt.col_v2 if dof == "M3" else opt.col_v3)
            mvd = min(max(lu / (2 * d), 2.0), 4.0)
            Nu = P
            Vn = (av * fyt * d / s if s > 0 else 0.0) + (0.5 * sq / mvd * math.sqrt(
                1 + Nu / (0.5 * sq * Ag * 1e6)) * 0.8 * Ag * 1e6)
            Vs = av * fyt * d / s if s > 0 else 0.0
            shear_ctrl = Vp > Vn
            hoops = sp > 0 and sp <= d / 3 + 1e-9 and Vs >= 0.75 * Vp
            p_ratio = P / (Ag * cs.fc) if cs.fc > 0 else 0.0
            extra, used = [], {}
            if asce == "ASCE 41-06":
                Ast = sum(b_[2] for b_ in cs.bars)
                po = A41.po_aci(cs.fc, Ag, Ast, cs.fy)
                vals, row, forced = A41.column_params_06(p_ratio, hoops, A41.psi_index(v_index), opt.primary,
                                                         shear_ctrl, P / po if po > 0 else 0.0, hoops,
                                                         s > 0 and tie_a > 0)
                extra.append(f"Vn {Vn / 1e3:.1f} kN (Eq. 6-4, k = 1); P/Po {P / po:.3g}" if po > 0 else "")
                if forced:
                    extra.append("force-controlled (no plastic rotation given): check its shear as force-controlled")
            elif asce == "ASCE 41-17":
                spiral = getattr(r, "ties_kind", "") == "spiral" and (sec.shape == "Circular" or sec.shape.endswith(
                    "Pipe"))
                v0 = A41.vcol0_17(av, fyt, d, s, cs.fc, lu / (2 * d), nud, Ag) if sp == s else \
                    A41.vcol0_17(av * sp / s if s > 0 else av, fyt, d, sp, cs.fc, lu / (2 * d), nud, Ag)
                n_ud = nud / (Ag * cs.fc) if cs.fc > 0 else 0.0
                used = {"P": P, "NUD": nud, "ratio": ratio if ratio is not None else Vp / v0 if v0 > 0 else None,
                        "rho_t": rho_t, "s_d": sp / d if d > 0 else None}
                try:
                    vals, row = A41.column_params_17(n_ud, rho_t, ratio if ratio is not None else Vp / v0 if v0 > 0
                                                     else math.inf, cs.fc, fyt, spiral, opt.asce_detail == "135")
                    if opt.col_condition == "iv":
                        vals, row = A41.column_development_17(n_ud, rho_t, sum(b_[2] for b_ in cs.bars) / Ag, fyt,
                                                              cs.fy, vals)
                except ValueError as exc:
                    rep.skipped.append((f, f"{dof}: {exc}"))
                    continue
                extra.append(f"VyE {Vp / 1e3:.1f} kN ((My+ + My-)/clear height), VCol0E {v0 / 1e3:.1f} kN (Eq. 10-3, "
                             "k_nl 1, expected strengths); NUD " + (
                                 f"{nud / 1e3:.1f} kN {nud_said}" if nud_said else "= P (Eq. 7-34, with the lateral "
                                 "forces, not worked out)") + "; rho_t = Av/(bw s)"
                             + (f"; VyE/VCol0E {ratio:.3g} as given" if ratio is not None else ""))
            elif asce == "ASCE 41-13":
                vo = A41.vo_eq(av, fyt, d, s, cs.fc, lu / (2 * d), P, Ag)
                cond, why = A41.condition_13(ratio if ratio is not None else Vp / vo if vo > 0 else math.inf,
                                             opt.asce_detail, rho_t, sp / d if d > 0 else math.inf)
                if opt.col_condition != "auto":
                    why = f"condition {opt.col_condition} chosen (the program: {cond}, {why})"
                    cond = opt.col_condition
                h135 = opt.asce_detail == "135" and sp > 0 and sp <= d / 3 + 1e-9 and Vs >= 0.75 * Vp
                vals, row = A41.column_params_13(p_ratio, rho_t, A41.psi_index(v_index), cond, h135)
                row = why + " -> " + row
                extra.append(f"Vo {vo / 1e3:.1f} kN (Eq. 10-3, expected strengths)")
            else:
                vals, row = column_params(p_ratio, rho_t, v_index, opt.primary, shear_ctrl, hoops)
            n2 = list(notes) + [f"P {P / 1e3:.1f} kN ({p_said or 'gravity QG'}), clear height {lu:.2f} m, "
                                f"Vp {Vp / 1e3:.1f} kN{v_said}, "
                                + (f"Vn {Vn / 1e3:.1f} kN (Eq. 7.3-1, k = 1)" if not asce else "; ".join(
                                    x for x in extra if x))]
            for end in ("I", "J"):
                rep.hinges.append(AutoHinge(f, end, dof, f"{f}-{dof}-{end}", my, my_n, vals, vals, row, n2,
                                            p_gravity=P if opt.pm_columns else None, p_cut=P,
                                            strength=(opt.fc_factor, opt.fy_factor), source=asce or SOURCE,
                                            info={"standard": asce or SOURCE, "member": "column",
                                                  "primary": opt.primary,
                                                  "factors": [opt.fc_factor, opt.fy_factor]}, used=used))
    if asce:
        rep.notes.append(f"{asce} ({A41.TABLES[asce]}): expected strength = specified x the factors given "
                         f"(Table {'6-4' if asce.endswith('06') else '10-1'}: 1.50 f'c, 1.25 fy from lower-bound "
                         "values); gravity axial force from "
                         + ("QG of Eq. 7-3 (QD + QL + QS, QL 25 % of the unreduced live load)" if asce == "ASCE 41-17"
                            else "QG of DPT 1303-57 5.2.8 (1.1 (QD + 0.25 QL))"))
        if asce == "ASCE 41-17":
            rep.notes.append("41-17 columns: Table 10-8 (10-9 for circular columns with spirals); not controlled by "
                             "inadequate development or splicing (not detected); ties anchored in the core when the "
                             "details are 135-degree hooks (else rho_t <= 0.0075). rho_t taken as Av/(bw s), as the "
                             "words of its definition (p. 66 also prints Av/(bd))")
        if asce == "ASCE 41-13":
            rep.notes.append(f"Table 10-11 details of the columns' hoops: {opt.asce_detail}"
                             + ("-degree hooks" if opt.asce_detail != "other" else " (lap-spliced and others)"))
    else:
        rep.notes.append("expected strength = specified x the factors given; phi = 1 (7.2.2.2)")
    if opt.pm_columns:
        rep.notes.append("columns: My of M2 and M3 follows the axial force while pushed (P-M interaction of the "
                         "section and bars, the curve scaled by Mn(P)/Mn(P gravity)); a, b, c and IO, LS, CP stay those "
                         "of the gravity P/(Ag f'c)")
    else:
        rep.notes.append("columns: M2 and M3 hinges at the gravity axial force (their interaction while pushed is "
                         "not followed)")
    return rep


def _aisc_hinges(model, frames, opt, grav, rep):
    """(22 Dec 2026) Steel beams (M3) and columns (M3, M2) by AISC 342-22 Tables C2.2, C3.6 with every option of the
    window: the values hinge_limits.member_hinge gives the recommended ones, here for each member apart."""
    from types import SimpleNamespace
    from . import hinge_limits as HL
    from . import hinges_aisc342 as A342
    from .hinges_steel41 import NoPlastic, SteelRefused, i_section
    fF = model.units.factor("force")
    free = HL.free_ends(model)
    for f in frames:
        fr = model.frames[f]
        P, p_said = 0.0, "gravity"
        try:
            if grav is not None:
                ef = grav.frame_end_forces(f, "__QG")
                a, b = -float(ef[0][0]), -float(ef[1][0])
                P = (max(a, b) if max(a, b) > 0 else min(a, b)) * fF
            if fr.type == "Column":
                P, said = option_P(opt, model, f, P)
                p_said = said or p_said
        except ValueError as exc:
            rep.skipped.append((f, str(exc)))
            continue
        am = SimpleNamespace(_gravity_QG=({"QG": 1.0}, {f: P}))
        one = free(fr)
        t = {"standard": MEMBER_TABLE, "lv_ratio": 1.0 if one else opt.lc_ratio, "lb_ratio": 0.99 if one else 1.0}
        info = {"standard": AISC_342, "member": "steel " + fr.type.lower(), "factors": [1.0, opt.steel_factor]}
        notes = [f"P {P / 1e3:.1f} kN ({p_said})", "held against lateral-torsional buckling at the member's ends"]
        for dof in ("M3",) if fr.type == "Beam" else ("M3", "M2"):
            for end in ("I", "J"):
                name = f"{f}-{dof}-{end}"
                try:
                    a, b, _P, _s = HL.member_hinge(model, am, f, end, dof, t, opt.steel_factor)
                except NoPlastic as exc:
                    if opt.steel_force == "none" or fr.type != "Column":
                        rep.skipped.append((f, f"{dof}: {exc}"))
                        break
                    sec = model.frame_sections[fr.section]
                    s = i_section(model, sec, model.materials[sec.material])
                    L = _length(model, f) * model.units.factor("length")
                    m = A342.strength(s, HL.expected_yield(model, f, opt.steel_factor), P, "33" if dof == "M3" else "22",
                                      t["lb_ratio"] * L, HL.cb_linear(t["lv_ratio"], t["lb_ratio"]))
                    if m <= 0:
                        rep.skipped.append((f, f"{dof}: {exc}"))
                        break
                    rep.hinges.append(AutoHinge(f, end, dof, name, m, m, (0.0,) * 6, (0.0,) * 6, str(exc), list(notes) + [
                        "force controlled: elastic to MCE at P (AISC 342-22 C3)",
                        "all force lost there" if opt.steel_force == "drop" else "elastic beyond it"],
                        strength=(1.0, opt.steel_factor), source=AISC_342, info=dict(info, force=opt.steel_force)))
                    continue
                except (SteelRefused, ValueError) as exc:
                    rep.skipped.append((f, f"{dof}: {exc}"))
                    break
                v = [(x.C, x.E, x.c, x.io, x.ls, x.cp) for x in (a[1], b[1])]
                rep.hinges.append(AutoHinge(f, end, dof, name, a[0], b[0], v[0], v[1], a[1].text, list(notes),
                                            strength=(1.0, opt.steel_factor), source=AISC_342, info=dict(info), p_cut=P))
    rep.notes.append(f"steel by AISC 342-22 (Tables C2.2, C3.6); Fye the material's, else fy x {opt.steel_factor:g}")


def _steel_hinges(model, frames, opt, std, grav, rep):
    """(22 Dec 2026) The hinges of steel I / box beams (M3) and columns (M3, M2) by ASCE 41-13 Table 9-6 or 41-17
    Table 9-7.1 (hinges_steel41); other standards have no steel table here: skipped, saying so."""
    from . import hinges_steel41 as S41
    if std == AISC_342:
        _aisc_hinges(model, [f for f in frames if model.frames[f].type != "Brace"], opt, grav, rep)
        frames, std = [f for f in frames if model.frames[f].type == "Brace"], "ASCE 41-17"
        if not frames:
            return
    if std not in S41.EDITIONS:
        why = {"ASCE 41-06": "ASCE 41-06 Table 5-6 needs AISC LRFD 1999 / AISC 341-02, not in the set read",
               "EN 1998-3": "EN 1998-3 Annex B (steel) is not in the set read"}.get(
            std, f"{std} has no table for steel beams and columns")
        for f in frames:
            rep.skipped.append((f, f"steel: {why}"))
        return
    U = model.units
    Lf = U.factor("length")
    for f in frames:
        fr = model.frames[f]
        sec = model.frame_sections.get(fr.section)
        mat = model.materials.get(sec.material) if sec is not None else None
        if fr.type == "Brace":  # (23 Dec 2026: I, box, pipe, single and double angle - steel_axial)
            from .steel_axial import AxialRefused, axial_section
            if getattr(opt, "brb", False):  # (23 Dec 2026: its core by the area alone - a plate was refused)
                if not (sec.A and mat.E and mat.fy):
                    rep.skipped.append((f, "steel: a BRB needs its core's area, E and fy"))
                    continue
                s = SimpleNamespace(A=sec.A * Lf ** 2, E=mat.E * U.factor("stress"), fy=mat.fy * U.factor("stress"))
                _brace_hinge(model, f, s, s.fy * opt.steel_factor, _length(model, f) * Lf, opt, std, rep)
                continue
            try:
                s = axial_section(model, sec, mat)
            except AxialRefused as exc:
                rep.skipped.append((f, f"steel: {exc}"))
                continue
            _brace_hinge(model, f, s, s.fy * opt.steel_factor, _length(model, f) * Lf, opt, std, rep)
            continue
        try:
            s = S41.i_section(model, sec, mat)
        except S41.SteelRefused as exc:
            rep.skipped.append((f, f"steel: {exc}"))
            continue
        Fye = s.fy * opt.steel_factor
        L = _length(model, f) * Lf
        ef = None
        if grav is not None:
            try:
                ef = grav.frame_end_forces(f, "__QG")
            except Exception:  # noqa: BLE001
                ef = None
        if ef is not None:
            n_i, n_j = float(ef[0][0]), float(ef[1][0])  # (CSI P: tension +)
            comp = max(-n_i, -n_j)
            P = comp if comp > 0 else -max(n_i, n_j)  # compression +, tension -
            P *= U.factor("force")
        else:
            P = 0.0
        p_said = ""
        if fr.type == "Column":
            try:
                P, p_said = option_P(opt, model, f, P)
            except ValueError as exc:
                rep.skipped.append((f, str(exc)))
                continue
        info = {"standard": std, "member": "steel " + fr.type.lower(), "factors": [1.0, opt.steel_factor]}
        notes = [f"Fye {Fye / 1e6:.0f} MPa (fy x {opt.steel_factor:g}, Table 9-3)", f"L {L:.3g} m (joint to joint)"]
        if fr.type == "Beam":
            dofs = (("M3", "33"),)
        else:
            dofs = (("M3", "33"), ("M2", "22"))
            notes.append(f"P {P / 1e3:.1f} kN (" + (p_said or "gravity" + (", Eq. 7-3" if std == "ASCE 41-17" else ""))
                         + ")")
        for dof, axis in dofs:
            try:
                if fr.type == "Beam":
                    if std == "ASCE 41-13":
                        my, vals, row = S41.beam_13(s, Fye, L, axis)
                    else:
                        my, vals, row = S41.beam_17(s, Fye, L, axis, int(getattr(opt, "steel_link_stiffeners", 0)))
                elif std == "ASCE 41-13":
                    pcl, pnote = S41.pcl_360_10(s, opt.steel_k * L, opt.steel_k * L)
                    my, vals, row = S41.column_13(s, Fye, L, P, pcl, axis)
                    row += "; " + pnote + f", K {opt.steel_k:g}"
                else:
                    my, vals, row = S41.column_17(s, Fye, L, P, axis, int(getattr(opt, "steel_link_stiffeners", 0)))
            except S41.SteelRefused as exc:
                if opt.steel_force != "none" and fr.type == "Column" and ("force controlled" in str(exc)
                                                                          or "elastic for flexure" in str(exc)):
                    # (as the standard's note: no plastic rotation - elastic up to the strength at P)
                    m, m_said = S41.flexure_at(std, s, Fye, P, axis)
                    if m <= 0:
                        rep.skipped.append((f, f"{dof}: {exc}"))
                        continue
                    for end in ("I", "J"):
                        rep.hinges.append(AutoHinge(
                            f, end, dof, f"{f}-{dof}-{end}", m, m, (0.0,) * 6, (0.0,) * 6, str(exc), list(notes) + [
                                f"force controlled: elastic to M = {m_said}",
                                "all force lost there" if opt.steel_force == "drop" else "elastic beyond it"],
                            strength=(1.0, opt.steel_factor), source=std, info=dict(info, force=opt.steel_force)))
                    continue
                rep.skipped.append((f, f"{dof}: {exc}"))
                continue
            for end in ("I", "J"):
                rep.hinges.append(AutoHinge(f, end, dof, f"{f}-{dof}-{end}", my, my, vals, vals, row, list(notes),
                                            p_gravity=None, strength=(1.0, opt.steel_factor), source=std,
                                            info=dict(info)))
    rep.notes.append(f"{std} steel ({S41.TABLES[std]}): I and box sections (box: columns only, note a); Fye = fy x {opt.steel_factor:g} (Table 9-3, 1.10 "
                     "for a material not listed); B-C flat (3 % hardening permitted, not used); the axial force of "
                     "the gravity analysis (the hinge does not follow it while pushed)"
                     + ("; PCL by AISC 360-10 E3 (phi 1, FyLB = fy)" if std == "ASCE 41-13" else ""))
    _keep_user_values(model, rep)


def _keep_user_values(model, rep):
    """(23 Dec 2026) A brace with no table row whose hinge was made earlier with the engineer's values (USER
    VALUES): made again with those values (multiples of Delta) on the strength and Delta computed now, so
    a changed section or length is not left with old numbers; said in its notes."""
    keep = []
    for ph in list(rep.partial):
        fr = model.frames.get(ph.frame)
        if fr is None:
            continue
        for a in fr.hinges:
            hp = model.hinge_properties.get(a.property)
            uv = (getattr(hp, "source_info", None) or {}).get("user_values") if hp is not None else None
            if not uv or sorted(uv.get("sides", [])) != sorted(ph.missing) or hp.dof != "P":
                continue
            try:
                h = user_values_hinge(model, ph, {k: tuple(v) for k, v in uv["values"].items()}, uv.get("source", ""))
            except (KeyError, ValueError):
                break
            h.notes.append("user values kept from the earlier hinge (multiples of Delta, on the PCE / Pye computed now)")
            rep.hinges.append(h)
            keep.append(ph)
            break
    for ph in keep:
        rep.partial.remove(ph)
        rep.skipped = [(f, w) for f, w in rep.skipped if not (f == ph.frame and w.startswith("P:"))]


def _brace_hinge(model, f, s, Fye, L, opt, std, rep):
    """(22 Dec 2026) the axial (P) hinge of a steel brace or BRB (hinges_steel41.brace / brb), at end I."""
    from . import hinges_steel41 as S41
    Lm = model.units.factor("length")
    try:
        if getattr(opt, "brb", False):
            d = S41.brb(std, s.A, s.fy, opt.brace_ry, opt.brb_beta, opt.brb_omega, L, s.E * s.A, opt.brb_tested)
            vals = tuple(x / Lm if i != 2 else x for i, x in enumerate(d["vals"]))
            h = AutoHinge(f, "I", "P", f"{f}-P", d["Q"], d["Q"], vals, vals, d["row"], list(d["notes"]),
                          source=std, info={"standard": std, "member": "steel brb"},
                          hardening=(d["omega"] - 1.0, d["beta"] * d["omega"] - 1.0))
        else:
            d = S41.brace(std, s, L, opt.brace_k * L, Fye, opt.brace_f26, opt.brace_tension_only, opt.brace_ry,
                          a=float(getattr(opt, "brace_stitch_a", 0.0) or 0.0) * Lm,
                          connectors=getattr(opt, "brace_connectors", "welded"),
                          angle_leg=getattr(opt, "brace_angle_leg", "long"), inplane=inplane_axis(model, f),
                          stitches_ok=bool(getattr(opt, "brace_stitches_ok", True)))
            tv = tuple(x / Lm if i != 2 else x for i, x in enumerate(d["t"]))
            cv = tuple(x / Lm if i != 2 else x for i, x in enumerate(d["c"]))
            h = AutoHinge(f, "I", "P", f"{f}-P", d["Pt"], d["Pc"], tv, cv, d["row"], list(d["notes"]),
                          source=std, info={"standard": std, "member": "steel brace"})
    except S41.SteelRowMissing as exc:
        rep.skipped.append((f, f"P: {exc}"))
        d = exc.partial
        rep.partial.append(PartialHinge(f, f"{f}-P", std, d["Pt"], d["Pc"], d["dT"], d["dc"], d["t"], d["c"],
                                        list(d["missing"]), d["why"], d["row"], list(d["notes"]) + [
                                            f"Fye {Fye / 1e6:.0f} MPa; L {L:.3g} m, KL = {opt.brace_k:g} L"],
                                        bool(d.get("tension_only"))))
        return
    except S41.SteelRefused as exc:
        rep.skipped.append((f, f"P: {exc}"))
        return
    h.notes.append(f"Fye {Fye / 1e6:.0f} MPa; L {L:.3g} m, KL = {opt.brace_k:g} L" if not getattr(opt, "brb", False)
                   else f"L {L:.3g} m")
    rep.hinges.append(h)


def inplane_axis(model, f) -> str:
    """(23 Dec 2026) The local axis a brace bends about when it buckles in its frame's plane: the frame's
    plane taken as the vertical plane through the brace (a horizontal brace: the horizontal plane) - "3" when
    local 3 is normal to that plane (the default axes), "2" when local 2 is."""
    import numpy as np
    from ..mesh.geometry import frame_axes
    fr = model.frames[f]
    a, b = model.points[fr.point_i], model.points[fr.point_j]
    ax = frame_axes(np.array([a.x, a.y, a.z]), np.array([b.x, b.y, b.z]), getattr(fr, "angle", 0.0) or 0.0)
    v1 = ax[0]
    n = np.cross(v1, [0.0, 0.0, 1.0])
    if np.linalg.norm(n) < 0.17:  # (within about 10 degrees of vertical: no frame plane of its own)
        n = np.cross(v1, ax[2])
    elif abs(v1[2]) < 0.17:  # a horizontal brace: the horizontal plane
        n = np.array([0.0, 0.0, 1.0])
    n = n / np.linalg.norm(n)
    return "3" if abs(ax[2] @ n) >= abs(ax[1] @ n) else "2"


def _length(model, f):
    fr = model.frames[f]
    a, b = model.points[fr.point_i], model.points[fr.point_j]
    return math.dist((a.x, a.y, a.z), (b.x, b.y, b.z))


def hardening_ratio(model, frame: str, dof: str, my: float, a: float) -> float:
    """The force rise B -> C as a fraction of My: none - B-C flat, the lower end of the 0 to 10 %
    of the initial slope that 7.2.1.2.2 allows (a rise from a slope of the member's stiffness
    over the large plastic rotations of the tables would add tens of per cent to My)."""
    return 0.0


def make_property(model, h: AutoHinge, opt: Optional[AutoOptions] = None):
    """The hinge property of ``h`` (model units, moment normalised by My, rotation in rad); ``opt``: the options every
    standard shares (after E, C / B, hysteresis)."""
    from ..model.nonlinear import HingeProperty
    opt = opt or AutoOptions()
    fM = model.units.factor("force" if h.dof in ("P", "V2", "V3") else "moment")
    steel = str((h.info or {}).get("member", "")).startswith("steel")

    def rise(my, a, k):
        if opt.ultimate is not None and h.dof in ("M2", "M3", "M2-M3", "IPMM") and a > 0:
            return max(opt.ultimate - 1.0, 0.0)
        return hardening_ratio(model, h.frame, h.dof, my, a) if h.hardening is None else h.hardening[k]

    def curve(vals, my, k):
        a, b, c = vals[:3]
        return [(0.0, 1.0), (a, 1.0 + rise(my, a, k)), (a, c), (max(b, a), c)]
    info = dict(h.info) if h.info else {"standard": h.source.split(" Annex")[0], "factors": list(h.strength)}
    if h.p_gravity is not None:
        info.setdefault("P", h.p_gravity / model.units.factor("force"))
    more = dict(drop_after_e=opt.after_e != "keep", source_info=info)
    lab, un = ("P", "kN") if h.dof == "P" else ("My", "kN m")
    text = f"; {h.row}; " + "; ".join(h.notes)
    if info.get("force"):  # (22 Dec 2026) no plastic rotation in the table: force controlled
        return HingeProperty(h.name, dof=h.dof, points=[(0.0, 1.0), (0.0, 1.0), (0.0, 0.0), (0.0, 0.0)],
                             force_sf=h.my_pos / fM, deformation_sf=1.0, behavior="brittle", max_force_ratio=1.0,
                             lose_at_max=info["force"] == "drop", acceptance=(1.0, 1.0, 1.0), hysteresis="Kinematic",
                             generated=f"Auto ({h.source}): M max {h.my_pos / 1e3:.1f} kN m{text}", source_info=info)
    if h.other is not None or steel and str(info.get("dofs", "")).startswith("P-M"):
        return _interacting(model, h, opt, curve, more, text)
    a, b, c, io, ls, cp = h.params
    pts = curve(h.params, h.my_pos, 0)
    pts_n = None
    acc_n = None
    if h.params_neg is not None and (h.params_neg != h.params or abs(h.my_neg - h.my_pos) > 1e-6 * max(h.my_pos, 1)
                                     or h.hardening is not None and h.hardening[0] != h.hardening[1]):
        ion, lsn, cpn = h.params_neg[3:]
        k = h.my_neg / h.my_pos if h.my_pos > 0 else 1.0
        pts_n = [(d, k * f) for d, f in curve(h.params_neg, h.my_neg, 1)]
        acc_n = (ion, lsn, cpn)
    note = (f"Auto ({h.source}): {lab}+ {h.my_pos / 1e3:.1f} {un}" + (f", {lab}- {h.my_neg / 1e3:.1f} {un}" if pts_n
                                                                         else "") + text)
    is_brb = h.info.get("member") == "steel brb"
    if pts_n is not None and steel and not is_brb:
        note += ("; hysteresis Takeda: the engine's Kinematic is symmetric (built on the + side) and would ignore "
                 "this - side")
    pm = h.p_gravity is not None and h.dof in ("M2", "M3")
    if pm:
        note += "; My follows P (P-M)"
    hyst = opt.hyst_steel if steel else opt.hyst_concrete
    more["hyst_params"] = dict(opt.hyst_params.get("steel" if steel else "concrete", {})) if hyst else {}
    return HingeProperty(h.name, dof=h.dof, points=pts, points_neg=pts_n, force_sf=h.my_pos / fM,
                         deformation_sf=1.0, acceptance=(io, ls, cp), acceptance_neg=acc_n,
                         # (a BRB: Kinematic, its two sides paired by the engine - the loops of a yielding core)
                         hysteresis=hyst or ("Kinematic" if steel and (pts_n is None or is_brb) else "Takeda"), generated=note,
                         pm_interaction=pm, pm_p_ref=(h.p_gravity / model.units.factor("force")) if pm else 0.0,
                         pm_strength=tuple(h.strength) if pm else (1.0, 1.0), **more)


def _interacting(model, h: AutoHinge, opt, curve, more, text):
    """(22 Dec 2026) One hinge for a column's two axes (P-M2-M3, M2-M3), or a steel P-M2 / P-M3 one: the curve of each
    axis and side, followed by the plastic rotation; the surface ACI 318 (phi 1, the bars), AISC 342-22 Eq. C3-4 or, in
    one plane, ASCE 41-13 Eq. 9-4.  M2-M3: the strengths at the axial force of the options, held there."""
    from ..model.nonlinear import HingeProperty
    U = model.units
    steel = str(h.info.get("member", "")).startswith("steel")
    m3, m2 = (h, h.other) if h.other is not None else ((h, None) if h.dof == "M3" else (None, h))
    curves = []
    for ax, angle in ((m2, 0.0), (m3, 90.0)):
        for k, turn in ((0, 0.0), (1, 180.0)):
            if ax is not None:
                v = ax.params if k == 0 or ax.params_neg is None else ax.params_neg
                curves.append({"P": 0.0, "angle": angle + turn, "points": curve(v, ax.my_neg if k else ax.my_pos, k),
                               "acceptance": tuple(v[3:6])})
    dof = h.dof if h.other is not None else str(h.info["dofs"])
    k = dict(yield_from_member=steel, yield_factor=h.strength[1] if steel else 1.0, pm_strength=tuple(h.strength),
             pm_surface=("AISC 342-22" if h.other is not None else "ASCE 41-13 Eq 9-4") if steel else "ACI 318 phi 1")
    if dof == "M2-M3":
        fM = U.factor("moment")
        if steel:  # (at the P of the table's strengths; Pc, Pt not used by the two axes)
            Pye = max(h.my_pos, m2.my_pos) / fM
            k.update(yield_from_member=False, pm_strengths=(Pye, Pye, m2.my_pos / fM, m3.my_pos / fM))
        else:
            from ..engine.nonlinear import pmm_hinge as PH
            pts, ref = PH.aci_points(model, h.frame, h.strength)
            s = PH.Surface(pts, ref, PH.COMP, "ACI 318 (phi 1)")
            free = s.b - s.A[:, 0] * (-float(h.p_cut) / s.ref[0])
            if float(free.min()) <= 0:
                raise ValueError("P is beyond the section's axial strength")
            ring = []
            for i in range(36):
                t = math.radians(10.0 * i)
                d = s.A[:, 1] * math.cos(t) / s.ref[1] + s.A[:, 2] * math.sin(t) / s.ref[2]
                r = min(f_ / x for f_, x in zip(free, d) if x > 1e-300)
                ring.append((0.0, r * math.cos(t) / fM, r * math.sin(t) / fM))
            k.update(pm_surface="User", pm_user_surface=[ring + ring[:1]])
    side = ", ".join(f"{n} {x.my_pos / 1e3:.1f}" for n, x in (("M3", m3), ("M2", m2)) if x is not None)
    return HingeProperty(h.name, dof, curves[0]["points"], force_sf=0.0, deformation_sf=1.0,
                         acceptance=curves[0]["acceptance"], hysteresis="Isotropic", pm_curves=curves,
                         pm_axial_hardening=False, par={"measure": "rotation"} if steel else {"measure": "rotation", "loops": "takeda"},
                         generated=f"Auto ({h.source}): My {side} kN m at P{text}", **k, **more)


def apply(model, rep: AutoReport, opt: AutoOptions) -> List[str]:
    """Put the report's hinges in the model (properties named frame-DOF-end, at the frame
    ends); the frames' former hinges replaced when ``opt.replace``.  Returns the properties."""
    from ..model.nonlinear import FrameHingeAssignment
    done = set()
    names = []
    if rep.given:
        from .hinge_limits import assign_recommended
        for p in rep.props.values():
            if not p.source_info.get("recommended"):
                p.source_info["options"] = opt.changed()
        assign_recommended(model, rep.props, rep.given, opt.replace, [r for _e, r in places(opt)])
        names += list(rep.props)
    for h in rep.hinges:
        fr = model.frames[h.frame]
        if opt.replace and h.frame not in done:
            old = [x.property for x in fr.hinges]
            fr.hinges = []
            for p in old:  # (an automatic property no frame uses any more)
                hp = model.hinge_properties.get(p)
                if hp is not None and getattr(hp, "generated", "") and not any(
                        p in [x.property for x in g.hinges] for g in model.frames.values()):
                    del model.hinge_properties[p]
            done.add(h.frame)
        prop = make_property(model, h, opt)
        if opt.standard != SOURCE or opt.changed():
            prop.source_info["options"] = opt.changed()
        model.hinge_properties[prop.name] = prop
        fr.hinges = [x for x in fr.hinges if x.property != prop.name] + [
            FrameHingeAssignment(prop.name, dict(places(dataclasses.replace(opt, ends="both")))[h.end]
                                 if h.dof != "P" else 0.0 if h.end == "I" else 1.0)]
        names.append(prop.name)
    return names


# ------------------------------------------------------------------ the cases
@dataclass
class CaseOptions:
    gravity: str = "NLGRAV"
    modal: str = ""  # "" : the model's first modal case, else a new "Modal"
    directions: Tuple[str, ...] = ("+X", "-X", "+Y", "-Y")
    drift: float = 0.04  # the push: this fraction of the control point's height
    n_steps: int = 60
    th_function: str = ""  # "" : no time history case
    th_scale: float = 1.0  # (the function's values times this, in g; the case's scale: this x g in model units)
    th_directions: Tuple[str, ...] = ("X",)
    # (21 Dec 2026, QA H02) the control joint: "" = the one DPT 1303-57 5.3.3.2.3 suggests
    # (control_point_info), else this joint
    control: str = ""
    # (22 Dec 2026) the standard of the hinges: the gravity case by its rule (gravity_case_loads: ASCE 41-17
    # Eq. 7-3, QD + 0.25 QL + QS; otherwise DPT 1303-57 Eq. 5.2-4, 1.1 (QD + 0.25 QL))
    standard: str = ""


def _roof_joints(model):
    """(the joints the frames use at the highest level, that level's z)."""
    used = set()
    for f in model.frames.values():
        used.update((f.point_i, f.point_j))
    pts = [model.points[p] for p in sorted(used) if p in model.points]
    if not pts:
        return [], None
    zt = max(p.z for p in pts)
    tol = 1e-6 * max(1.0, abs(zt))
    return [p for p in pts if abs(p.z - zt) <= tol], zt


def roof_centre(model, use_mass: bool = True):
    """(cx, cy, how) at the roof level (DPT 1303-57 5.3.3.2.3: the control node at the centre of
    mass of the roof level).  The lumped masses of the analysis model's nodes at that level
    (the model's mass source) when it can be built and has mass there; else the centre of the
    roof joints, said in ``how``."""
    top, zt = _roof_joints(model)
    if not top:
        return None
    if use_mass:
        try:
            import numpy as np
            from ..engine.assembly import Assembler
            from ..mesh.mesher import build_analysis_model
            am = build_analysis_model(model)
            M = Assembler(am).mass_full()
            X = np.asarray(am.coords(), float)
            nodes = [am.point_to_node[p.name] for p in top if p.name in am.point_to_node]
            if nodes:
                zr = float(np.mean(X[nodes, 2]))
                span = float(np.ptp(X[:, 2])) or 1.0
                at = np.where(np.abs(X[:, 2] - zr) <= 1e-6 * max(span, abs(zr), 1.0))[0]
                mx = np.asarray(M[0::6], float)[at]
                tot = float(mx.sum())
                if tot > 0:
                    cxa = float((mx * X[at, 0]).sum() / tot)
                    cya = float((mx * X[at, 1]).sum() / tot)
                    Lf = model.units.factor("length")  # (the analysis model is in SI)
                    cx, cy = cxa / Lf, cya / Lf
                    return cx, cy, "centre of mass of the roof level (the model's mass)"
        except Exception:  # noqa: BLE001 (no analysis model: the joints' centre below)
            pass
    cx = sum(p.x for p in top) / len(top)
    cy = sum(p.y for p in top) / len(top)
    return cx, cy, "centre of the roof joints (no mass found at the roof)"


def control_point_info(model, use_mass: bool = True) -> Optional[dict]:
    """The control joint DPT 1303-57 5.3.3.2.3 suggests: the roof joint nearest the roof's
    centre of mass, and why - {name, x, y, z, cx, cy, how, distance, tied}.  Ties broken the
    same way every time (21 Dec 2026, QA H02: a set's order made R0 or R6 by the hash seed):
    the nearest, then the smallest x, then y, then the name.  ``tied``: the other joints as
    near (the user may choose)."""
    top, zt = _roof_joints(model)
    if not top:
        return None
    c = roof_centre(model, use_mass)
    cx, cy, how = c
    ext = max([abs(p.x) for p in top] + [abs(p.y) for p in top] + [1.0])
    tol = 1e-9 * ext

    def d(p):
        return math.hypot(p.x - cx, p.y - cy)
    dmin = min(d(p) for p in top)
    near = [p for p in top if d(p) - dmin <= tol]
    near.sort(key=lambda p: (round(p.x / tol) if tol else p.x, round(p.y / tol) if tol else p.y, p.name))
    best = near[0]
    return {"name": best.name, "x": best.x, "y": best.y, "z": best.z, "cx": cx, "cy": cy, "how": how,
            "distance": d(best), "tied": [p.name for p in near[1:]]}


def control_point(model, use_mass: bool = True) -> Optional[str]:
    """The joint at the roof nearest its centre of mass (DPT 1303-57 5.3.3.2.3), the same one
    every time (:func:`control_point_info`)."""
    info = control_point_info(model, use_mass)
    return info["name"] if info else None


def setup_cases(model, opt: CaseOptions) -> List[str]:
    """The nonlinear cases of DPT 1303-57 5.3.3: the gravity QG first (5.2.8), then pushes in
    each direction (+ and -, 5.3.3.2.1) by the fundamental mode's load (5.3.3.2.4, mode 0) to
    ``drift`` x the control point's height, and a nonlinear time history from the gravity when
    a function is given.  Returns the cases made (existing ones of those names replaced)."""
    from ..model.loads import ModalCase
    from ..model.nonlinear import NonlinearStaticCase, TimeHistoryCase, TimeHistoryLoad
    made = []
    modal = opt.modal or next((n for n, c in model.load_cases.items() if isinstance(c, ModalCase)), "")
    if not modal:
        modal = "Modal"
        model.load_cases[modal] = ModalCase(modal, max_modes=12)
        made.append(modal)
    model.load_cases[opt.gravity] = NonlinearStaticCase(opt.gravity, gravity_case_loads(model, opt.standard),
                                                        control="Load",
                                                        n_steps=10)
    made.append(opt.gravity)
    cp = opt.control if opt.control and opt.control in model.points else control_point(model)
    if cp is None:
        return made
    zs = [model.points[p].z for f in model.frames.values() for p in (f.point_i, f.point_j) if p in model.points]
    H = model.points[cp].z - min(zs)
    for dname in opt.directions:
        sgn = -1.0 if dname.startswith("-") else 1.0
        dof = "UX" if dname.endswith("X") else "UY"
        name = f"PUSH{dname}"
        model.load_cases[name] = NonlinearStaticCase(
            name, {}, mode_loads=[(modal, 0, sgn)], initial_case=opt.gravity, control="Displacement",
            monitored_point=cp, monitored_dof=dof, target_displacement=sgn * opt.drift * H, n_steps=opt.n_steps)
        made.append(name)
    fn = model.functions.get(opt.th_function) if opt.th_function else None
    if fn is not None and getattr(fn, "times", None):
        t = list(fn.times)
        dt = min((b - a for a, b in zip(t, t[1:]) if b > a), default=0.01)
        for dname in opt.th_directions:
            name = f"NLTH-{dname}"
            model.load_cases[name] = TimeHistoryCase(
                # (22 Dec 2026) a function in g: the load's scale is an acceleration in model units (g x th_scale)
                name, [TimeHistoryLoad("Acceleration", "U" + dname, opt.th_function,
                                       opt.th_scale * 9.80665 / model.units.factor("acceleration"))],
                method="DirectIntegration", nonlinear=True, n_steps=max(int(round((t[-1] - t[0]) / dt)), 1), dt=dt,
                initial_case=opt.gravity, modal_case=modal, monitor_points=[cp])
            made.append(name)
    return made
