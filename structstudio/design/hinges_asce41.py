"""Modelling parameters and acceptance criteria of reinforced concrete beams and columns for nonlinear
procedures by ASCE/SEI 41-06 and ASCE/SEI 41-13, each edition from its own tables (read from the standards
on 22 Dec 2026; the two are never mixed):

* ASCE/SEI 41-06 (ASCE-41-06-Web.pdf; Topics/ASCE06-Concrete.pdf PDF p. 17-18, printed p. 161-162), as
  published - Supplement 1 and the errata of 41-06 are not in the set read:
  - Table 6-7 (beams): i. flexure - (rho - rho')/rho_bal <= 0.0 / >= 0.5, transverse reinforcement C / NC,
    V/(bw d sqrt f'c) <= 3 / >= 6 (psi) -> a, b, c, IO, LS and CP primary, LS and CP secondary;
    ii. shear - stirrup spacing <= d/2 / > d/2;
  - Table 6-8 (columns): i. flexure - P/(Ag f'c) <= 0.1 / >= 0.4, C / NC, V/(bw d sqrt f'c) <= 3 / >= 6;
    ii. shear - no modelling parameters ("-"; secondary LS 0.0030, CP 0.0040; 6.4.2.4.2 for primary);
    iv. axial load above 0.70 Po - conforming hoops over the entire length (0.015, 0.025, 0.02, 0.0, 0.005,
    0.01, 0.01, 0.02), all other cases 0.
  - Note 4 of Table 6-8: columns must have hoops to qualify, otherwise force-controlled.
* ASCE/SEI 41-13 (ASCE-41-13-PUCE.pdf; Topics/ASCE41-13_Ch10_Concrete.pdf PDF p. 14-17, printed p. 192-195;
  the 41-13 errata of 10 Dec 2018 changes nothing here):
  - Table 10-7 (beams): the same conditions as Table 6-7, acceptance IO, LS, CP (no primary / secondary);
  - Table 10-8 (columns): condition i - P/(Ag f'c) <= 0.1 / >= 0.6, rho = Av/(bw s) >= 0.006 / = 0.002;
    ii - P/(Ag f'c), rho >= 0.006 / <= 0.0005, V/(bw d sqrt f'c) <= 3 / >= 6; iii - P/(Ag f'c), rho;
    note c: P > 0.7 Ag f'c -> 0 for all performance levels unless hoops with 135-degree hooks at <= d/3 and
    Vs >= 3/4 of the design shear;
  - 10.4.2.2.2 and Table 10-11: the condition from Vp/Vo (Vo of Eq. 10-3, expected strengths; Vp the shear
    at flexural yielding) and the transverse reinforcement details (ACI 318 conforming with 135-degree hooks /
    closed hoops with 90-degree hooks / other); note a: condition i also needs Av/(bw s) >= 0.002 and
    s/d <= 0.5, otherwise ii.
* Interpolation: linear between the values listed (note 1 / a of the tables), held at the ends ("<=", ">=").
* Conforming (C): hoops at <= d/3 in the flexural plastic hinge region and Vs >= 3/4 of the design shear
  (note of Tables 6-7 / 6-8 / 10-7) - applied to every member (the program does not know the ductility demand).

Not from the standards (the program's choices, said in the notes): which condition a member is in (shear
control) as DPT 1303-57's Auto does - a beam or a 41-06 column is "controlled by shear" when the shear at
its flexural strength exceeds its shear strength; conditions iii of Table 6-7 / 10-7 and iv of Table 10-8
(development and splices) and iv of Table 6-7 (embedment) are not detected.

A tool for the engineer: not a certified assessment."""
from __future__ import annotations

import math
from typing import Dict, Tuple

EDITIONS = ("ASCE 41-06", "ASCE 41-13", "ASCE 41-17")
PSI_PER_MPA = 145.0377377  # psi in 1 MPa: V/(bw d sqrt f'c) in psi = (in MPa) x sqrt(145.04)
PSI_INDEX = math.sqrt(PSI_PER_MPA)
DETAILS = ("135", "90", "other")  # Table 10-11 columns

# ---------------------------------------------------------------- ASCE/SEI 41-06
# Table 6-7 i: ((rho - rho')/rho_bal, conforming, V index psi) -> (a, b, c, IO, LS p, CP p, LS s, CP s)
T6_7_FLEX = {
    (0.0, True, 3): (0.025, 0.05, 0.2, 0.010, 0.02, 0.025, 0.02, 0.05),
    (0.0, True, 6): (0.02, 0.04, 0.2, 0.005, 0.01, 0.02, 0.02, 0.04),
    (0.5, True, 3): (0.02, 0.03, 0.2, 0.005, 0.01, 0.02, 0.02, 0.03),
    (0.5, True, 6): (0.015, 0.02, 0.2, 0.005, 0.005, 0.015, 0.015, 0.02),
    (0.0, False, 3): (0.02, 0.03, 0.2, 0.005, 0.01, 0.02, 0.02, 0.03),
    (0.0, False, 6): (0.01, 0.015, 0.2, 0.0015, 0.005, 0.01, 0.01, 0.015),
    (0.5, False, 3): (0.01, 0.015, 0.2, 0.005, 0.01, 0.01, 0.01, 0.015),
    (0.5, False, 6): (0.005, 0.01, 0.2, 0.0015, 0.005, 0.005, 0.005, 0.01),
}
# Table 6-7 ii: stirrup spacing <= d/2 (True) / > d/2
T6_7_SHEAR = {
    True: (0.0030, 0.02, 0.2, 0.0015, 0.0020, 0.0030, 0.01, 0.02),
    False: (0.0030, 0.01, 0.2, 0.0015, 0.0020, 0.0030, 0.005, 0.01),
}
# Table 6-8 i: (P/(Ag f'c), conforming, V index psi)
T6_8_FLEX = {
    (0.1, True, 3): (0.02, 0.03, 0.2, 0.005, 0.015, 0.02, 0.02, 0.03),
    (0.1, True, 6): (0.016, 0.024, 0.2, 0.005, 0.012, 0.016, 0.016, 0.024),
    (0.4, True, 3): (0.015, 0.025, 0.2, 0.003, 0.012, 0.015, 0.018, 0.025),
    (0.4, True, 6): (0.012, 0.02, 0.2, 0.003, 0.01, 0.012, 0.013, 0.02),
    (0.1, False, 3): (0.006, 0.015, 0.2, 0.005, 0.005, 0.006, 0.01, 0.015),
    (0.1, False, 6): (0.005, 0.012, 0.2, 0.005, 0.005, 0.005, 0.008, 0.012),
    (0.4, False, 3): (0.003, 0.01, 0.2, 0.002, 0.002, 0.003, 0.006, 0.01),
    (0.4, False, 6): (0.002, 0.008, 0.2, 0.002, 0.002, 0.002, 0.005, 0.008),
}
T6_8_AXIAL = {True: (0.015, 0.025, 0.02, 0.0, 0.005, 0.01, 0.01, 0.02), False: (0.0,) * 8}

# ---------------------------------------------------------------- ASCE/SEI 41-13
# Table 10-7 i: -> (a, b, c, IO, LS, CP)
T10_7_FLEX = {
    (0.0, True, 3): (0.025, 0.05, 0.2, 0.010, 0.025, 0.05),
    (0.0, True, 6): (0.02, 0.04, 0.2, 0.005, 0.02, 0.04),
    (0.5, True, 3): (0.02, 0.03, 0.2, 0.005, 0.02, 0.03),
    (0.5, True, 6): (0.015, 0.02, 0.2, 0.005, 0.015, 0.02),
    (0.0, False, 3): (0.02, 0.03, 0.2, 0.005, 0.02, 0.03),
    (0.0, False, 6): (0.01, 0.015, 0.2, 0.0015, 0.01, 0.015),
    (0.5, False, 3): (0.01, 0.015, 0.2, 0.005, 0.01, 0.015),
    (0.5, False, 6): (0.005, 0.01, 0.2, 0.0015, 0.005, 0.01),
}
T10_7_SHEAR = {True: (0.0030, 0.02, 0.2, 0.0015, 0.01, 0.02), False: (0.0030, 0.01, 0.2, 0.0015, 0.005, 0.01)}
# Table 10-8 condition i: (P/(Ag f'c), rho)
T10_8_I = {
    (0.1, 0.006): (0.035, 0.060, 0.2, 0.005, 0.045, 0.060),
    (0.6, 0.006): (0.010, 0.010, 0.0, 0.003, 0.009, 0.010),
    (0.1, 0.002): (0.027, 0.034, 0.2, 0.005, 0.027, 0.034),
    (0.6, 0.002): (0.005, 0.005, 0.0, 0.002, 0.004, 0.005),
}
# condition ii: (P/(Ag f'c), rho, V index psi)
T10_8_II = {
    (0.1, 0.006, 3): (0.032, 0.060, 0.2, 0.005, 0.045, 0.060),
    (0.1, 0.006, 6): (0.025, 0.060, 0.2, 0.005, 0.045, 0.060),
    (0.6, 0.006, 3): (0.010, 0.010, 0.0, 0.003, 0.009, 0.010),
    (0.6, 0.006, 6): (0.008, 0.008, 0.0, 0.003, 0.007, 0.008),
    (0.1, 0.0005, 3): (0.012, 0.012, 0.2, 0.005, 0.010, 0.012),
    (0.1, 0.0005, 6): (0.006, 0.006, 0.2, 0.004, 0.005, 0.006),
    (0.6, 0.0005, 3): (0.004, 0.004, 0.0, 0.002, 0.003, 0.004),
    (0.6, 0.0005, 6): (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
}
# condition iii: (P/(Ag f'c), rho)
T10_8_III = {
    (0.1, 0.006): (0.0, 0.060, 0.0, 0.0, 0.045, 0.060),
    (0.6, 0.006): (0.0, 0.008, 0.0, 0.0, 0.007, 0.008),
    (0.1, 0.0005): (0.0, 0.006, 0.0, 0.0, 0.005, 0.006),
    (0.6, 0.0005): (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
}
# (22 Dec 2026, read from the page: 41-13 p. 193) condition iv, inadequate development or splicing along the clear height
T10_8_IV = {
    (0.1, 0.006): (0.0, 0.060, 0.4, 0.0, 0.045, 0.060),
    (0.6, 0.006): (0.0, 0.008, 0.4, 0.0, 0.007, 0.008),
    (0.1, 0.0005): (0.0, 0.006, 0.2, 0.0, 0.005, 0.006),
    (0.6, 0.0005): (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
}
# Table 10-7 of 41-13 (p. 192) and of 41-17 (p. 150), the same numbers: condition iii (inadequate development or splicing
# along the span; stirrups <= d/2 or not) and iv (inadequate embedment into the joint)
T10_7_DEVELOPMENT = {True: (0.0030, 0.02, 0.0, 0.0015, 0.01, 0.02), False: (0.0030, 0.01, 0.0, 0.0015, 0.005, 0.01)}
T10_7_EMBEDMENT = (0.015, 0.03, 0.2, 0.01, 0.02, 0.03)
# ---------------------------------------------------------------- ASCE/SEI 41-17
# (read 22 Dec 2026 from ASCE-41-17.pdf p. 197, the page turned; Errata 1-4 change nothing in it) Table 10-7:
# the same conditions and, row by row, the same numbers as 41-13's - transcribed apart, not borrowed
T10_7_FLEX_17 = {
    (0.0, True, 3): (0.025, 0.05, 0.2, 0.010, 0.025, 0.05),
    (0.0, True, 6): (0.02, 0.04, 0.2, 0.005, 0.02, 0.04),
    (0.5, True, 3): (0.02, 0.03, 0.2, 0.005, 0.02, 0.03),
    (0.5, True, 6): (0.015, 0.02, 0.2, 0.005, 0.015, 0.02),
    (0.0, False, 3): (0.02, 0.03, 0.2, 0.005, 0.02, 0.03),
    (0.0, False, 6): (0.01, 0.015, 0.2, 0.0015, 0.01, 0.015),
    (0.5, False, 3): (0.01, 0.015, 0.2, 0.005, 0.01, 0.015),
    (0.5, False, 6): (0.005, 0.01, 0.2, 0.0015, 0.005, 0.01),
}
T10_7_SHEAR_17 = {True: (0.0030, 0.02, 0.2, 0.0015, 0.01, 0.02), False: (0.0030, 0.01, 0.2, 0.0015, 0.005, 0.01)}

# Table 10-11: (Vp/Vo row, detail) -> condition
T10_11 = {
    ("<=0.6", "135"): "i", ("<=0.6", "90"): "ii", ("<=0.6", "other"): "ii",
    ("0.6-1.0", "135"): "ii", ("0.6-1.0", "90"): "ii", ("0.6-1.0", "other"): "iii",
    (">1.0", "135"): "iii", (">1.0", "90"): "iii", (">1.0", "other"): "iii",
}


def _t(x, x0, x1):
    return 0.0 if x1 == x0 else min(max((x - x0) / (x1 - x0), 0.0), 1.0)


def _mix(a, b, t):
    return tuple((1 - t) * p + t * q for p, q in zip(a, b))


def _acc(vals, edition, primary):
    """(a, b, c, IO, LS, CP): 41-06 primary or secondary LS / CP; 41-13 one set."""
    if edition == "ASCE 41-06":
        a, b, c, io, lsp, cpp, lss, cps = vals
        return (a, b, c, io, lsp, cpp) if primary else (a, b, c, io, lss, cps)
    return tuple(vals)


def psi_index(v_index_mpa: float) -> float:
    """V/(bw d sqrt f'c) in psi units from the same ratio in MPa units."""
    return v_index_mpa * PSI_INDEX


def beam_params(edition: str, rho_ratio: float, conforming: bool, v_psi: float, primary: bool = True,
                shear_controlled: bool = False, s_over_d: float = 0.0) -> Tuple[Tuple[float, ...], str]:
    """((a, b, c, IO, LS, CP), the row) of Table 6-7 (41-06) or 10-7 (41-13)."""
    old = edition == "ASCE 41-06"
    e17 = edition == "ASCE 41-17"
    tab = "Table 6-7" if old else ("41-17 Table 10-7" if e17 else "Table 10-7")
    if shear_controlled:
        close = s_over_d <= 0.5 + 1e-9
        vals = (T6_7_SHEAR if old else T10_7_SHEAR_17 if e17 else T10_7_SHEAR)[close]
        return _acc(vals, edition, primary), f"{tab} ii (shear), stirrups {'<=' if close else '>'} d/2"
    T = T6_7_FLEX if old else T10_7_FLEX_17 if e17 else T10_7_FLEX
    tr, tv = _t(rho_ratio, 0.0, 0.5), _t(v_psi, 3.0, 6.0)
    lo = _mix(T[(0.0, conforming, 3)], T[(0.0, conforming, 6)], tv)
    hi = _mix(T[(0.5, conforming, 3)], T[(0.5, conforming, 6)], tv)
    return _acc(_mix(lo, hi, tr), edition, primary), (
        f"{tab} i (flexure), (rho-rho')/rho_bal {rho_ratio:.3g}, {'C' if conforming else 'NC'}, "
        f"V/(bw d sqrt f'c) {v_psi:.3g} (psi)")


def beam_condition(edition: str, condition: str, s_over_d: float) -> Tuple[Tuple[float, ...], str]:
    """(22 Dec 2026) the row of Table 10-7 for condition "iii" or "iv" (41-13, 41-17), which the bars given cannot
    tell: chosen by the engineer."""
    if edition not in ("ASCE 41-13", "ASCE 41-17"):
        raise ValueError(f"{edition}: conditions iii and iv are here for ASCE 41-13 and 41-17 only")
    tab = ("41-17 " if edition == "ASCE 41-17" else "") + "Table 10-7"
    if condition == "iv":
        return T10_7_EMBEDMENT, f"{tab} iv (embedment into the joint), chosen"
    close = s_over_d <= 0.5 + 1e-9
    return T10_7_DEVELOPMENT[close], f"{tab} iii (development or splicing), stirrups {'<=' if close else '>'} d/2, chosen"


def column_params_06(p_ratio: float, conforming: bool, v_psi: float, primary: bool = True,
                     shear_controlled: bool = False, p_over_po: float = 0.0, hoops_full: bool = False,
                     has_hoops: bool = True) -> Tuple[Tuple[float, ...], str, bool]:
    """((a, b, c, IO, LS, CP), the row, force-controlled) of Table 6-8 (ASCE 41-06)."""
    if not has_hoops:
        return (0.0,) * 6, "Table 6-8 note 4: no hoops - force-controlled", True
    if p_over_po > 0.70:
        vals = T6_8_AXIAL[bool(hoops_full)]
        return _acc(vals, "ASCE 41-06", primary), (f"Table 6-8 iv, P {p_over_po:.3g} Po > 0.70 Po, "
                                                    f"{'conforming hoops' if hoops_full else 'other'}"), False
    if shear_controlled:
        # ii: no modelling parameters ("-"): the column is force-controlled for primary components (6.4.2.4.2)
        return (0.0,) * 6, "Table 6-8 ii (shear): no modelling parameters - force-controlled (6.4.2.4.2)", True
    tp, tv = _t(p_ratio, 0.1, 0.4), _t(v_psi, 3.0, 6.0)
    lo = _mix(T6_8_FLEX[(0.1, conforming, 3)], T6_8_FLEX[(0.1, conforming, 6)], tv)
    hi = _mix(T6_8_FLEX[(0.4, conforming, 3)], T6_8_FLEX[(0.4, conforming, 6)], tv)
    return _acc(_mix(lo, hi, tp), "ASCE 41-06", primary), (
        f"Table 6-8 i (flexure), P/(Ag f'c) {p_ratio:.3g}, {'C' if conforming else 'NC'}, V/(bw d sqrt f'c) "
        f"{v_psi:.3g} (psi)"), False


def condition_13(vp_vo: float, detail: str, rho_t: float, s_over_d: float) -> Tuple[str, str]:
    """(condition, why) of Table 10-11 and its note a."""
    row = "<=0.6" if vp_vo <= 0.6 else ("0.6-1.0" if vp_vo <= 1.0 else ">1.0")
    cond = T10_11[(row, detail)]
    why = f"Table 10-11: Vp/Vo {vp_vo:.3g}, {detail if detail == 'other' else detail + '-degree hooks'}"
    if cond == "i" and not (rho_t >= 0.002 and s_over_d <= 0.5):
        cond = "ii"
        why += f"; note a: Av/(bw s) {rho_t:.4g} < 0.002 or s/d {s_over_d:.3g} > 0.5 -> ii"
    return cond, why


def column_params_13(p_ratio: float, rho_t: float, v_psi: float, condition: str,
                     hoops_135: bool = False) -> Tuple[Tuple[float, ...], str]:
    """((a, b, c, IO, LS, CP), the row) of Table 10-8 (ASCE 41-13) in ``condition`` i / ii / iii."""
    tp = _t(p_ratio, 0.1, 0.6)
    if condition == "i":
        tr = _t(rho_t, 0.002, 0.006)
        lo = _mix(T10_8_I[(0.1, 0.002)], T10_8_I[(0.1, 0.006)], tr)
        hi = _mix(T10_8_I[(0.6, 0.002)], T10_8_I[(0.6, 0.006)], tr)
        vals = _mix(lo, hi, tp)
    elif condition == "ii":
        tr, tv = _t(rho_t, 0.0005, 0.006), _t(v_psi, 3.0, 6.0)

        def at(p):
            a = _mix(T10_8_II[(p, 0.0005, 3)], T10_8_II[(p, 0.0005, 6)], tv)
            b = _mix(T10_8_II[(p, 0.006, 3)], T10_8_II[(p, 0.006, 6)], tv)
            return _mix(a, b, tr)
        vals = _mix(at(0.1), at(0.6), tp)
    else:
        tr, T = _t(rho_t, 0.0005, 0.006), T10_8_IV if condition == "iv" else T10_8_III
        lo = _mix(T[(0.1, 0.0005)], T[(0.1, 0.006)], tr)
        hi = _mix(T[(0.6, 0.0005)], T[(0.6, 0.006)], tr)
        vals = _mix(lo, hi, tp)
    row = (f"Table 10-8 {condition}, P/(Ag f'c) {p_ratio:.3g}, rho {rho_t:.4g}"
           + (f", V/(bw d sqrt f'c) {v_psi:.3g} (psi)" if condition == "ii" else ""))
    if p_ratio > 0.7 and not hoops_135:
        vals = (0.0,) * 6
        row += "; note c: P > 0.7 Ag f'c without 135-degree hoops at <= d/3 with Vs >= 3/4 V: 0"
    return tuple(vals), row


def vo_eq(av: float, fy: float, d: float, s: float, fc: float, m_vd: float, Nu: float, Ag: float,
          lam: float = 1.0) -> float:
    """Vo of Eq. 10-3 (41-13) / the bracket of Eq. 6-4 (41-06), SI (N, Pa, m): Av fy d / s +
    lambda (0.5 sqrt(f'c) / (M/Vd) sqrt(1 + Nu / (0.5 sqrt(f'c) Ag))) 0.8 Ag, f'c in MPa there, M/Vd within
    2 to 4, Nu compression (0 in tension)."""
    sq = math.sqrt(fc / 1e6)
    mvd = min(max(m_vd, 2.0), 4.0)
    Nu = max(Nu, 0.0)
    vs = av * fy * d / s if s > 0 else 0.0
    return vs + lam * (0.5 * sq / mvd * math.sqrt(1.0 + Nu / (0.5 * sq * Ag * 1e6))) * 0.8 * Ag * 1e6


def po_aci(fc: float, Ag: float, Ast: float, fy: float) -> float:
    """Po = 0.85 f'c (Ag - Ast) + fy Ast (ACI 318 nominal axial strength), for 0.70 Po of Table 6-8 iv."""
    return 0.85 * fc * (Ag - Ast) + fy * Ast


def vcol0_17(av: float, fyt: float, d: float, s: float, fc: float, m_vd: float, Nug: float, Ag: float,
             lam: float = 1.0) -> float:
    """VCol0 of ASCE 41-17 Eq. 10-3.si (k_nl = 1), SI (N, Pa, m): alpha_Col Av fyt d / s + lambda (0.5
    sqrt(f'c) / (M/Vd) sqrt(1 + Nug / (0.5 Ag sqrt(f'c)))) 0.8 Ag, f'c in MPa there; M/Vd within 2 to 4;
    alpha_Col 1.0 for s/d <= 0.75, 0 for s/d >= 1.0, linear between; Nug compression (0 in tension)."""
    sq = math.sqrt(fc / 1e6)
    mvd = min(max(m_vd, 2.0), 4.0)
    Nug = max(Nug, 0.0)
    sd = s / d if d > 0 and s > 0 else math.inf
    alpha = 1.0 - _t(sd, 0.75, 1.0)
    vs = alpha * av * fyt * d / s if s > 0 else 0.0
    return vs + lam * (0.5 * sq / mvd * math.sqrt(1.0 + Nug / (0.5 * Ag * sq * 1e6))) * 0.8 * Ag * 1e6


def column_params_17(n_ud: float, rho_t: float, vy_v0: float, fc: float, fyt: float, spiral: bool = False,
                     anchored: bool = True) -> Tuple[Tuple[float, ...], str]:
    """((a, b, c, IO, LS, CP), the row) of ASCE 41-17 Table 10-8 (or 10-9: circular with spirals / seismic
    hoops), columns not controlled by inadequate development or splicing (read from p. 198-199):
    a = 0.042 - 0.043 n + 0.63 rho_t - 0.023 VyE/VCol0E >= 0 (10-9: 0.06 - 0.06 n + 1.3 rho_t - 0.037 V);
    b = 0.5 (10-9: 0.65) / (5 + n / 0.8 / rho_t f'cE / fytE) - 0.01 >= a for n <= 0.5, reduced linearly to 0
    at n = 0.7 but not below a (note a); c = 0.24 - 0.4 n >= 0; IO 0.15 a <= 0.005, LS 0.5 b, CP 0.7 b with
    n not below 0.1 (note b); rho_t <= 0.0175 (0.0075 when the ties are not anchored in the core); not valid
    for rho_t < 0.0005 (refused, ValueError); VyE/VCol0E not below 0.2.  n = NUD/(Ag f'cE)."""
    if rho_t < 0.0005:
        raise ValueError(f"rho_t {rho_t:.4g} < 0.0005: the equations of Table 10-8/10-9 are not valid")
    tab = "Table 10-9" if spiral else "Table 10-8"
    r = min(rho_t, 0.0175 if anchored else 0.0075)
    v = max(vy_v0, 0.2)
    n = max(n_ud, 0.0)
    if spiral:
        a = 0.06 - 0.06 * n + 1.3 * r - 0.037 * v
        num = 0.65
    else:
        a = 0.042 - 0.043 * n + 0.63 * r - 0.023 * v
        num = 0.5
    a = max(a, 0.0)

    def b_at(x):
        if x <= 0.5:
            return max(num / (5.0 + x / 0.8 / r * fc / fyt) - 0.01, a)
        return max(b_at(0.5) * max(0.7 - x, 0.0) / 0.2, a)
    b = b_at(n)
    c = max(0.24 - 0.4 * n, 0.0)
    b_acc = b_at(max(n, 0.1))
    vals = (a, b, c, min(0.15 * a, 0.005), 0.5 * b_acc, 0.7 * b_acc)
    row = (f"41-17 {tab} (not controlled by development or splicing): NUD/(Ag f'cE) {n_ud:.3g}, rho_t {rho_t:.4g}"
           + (f" (taken {r:.4g})" if r != rho_t else "") + f", VyE/VCol0E {vy_v0:.3g}"
           + (" (taken 0.2)" if v != vy_v0 else ""))
    return vals, row


def column_development_17(n_ud: float, rho_t: float, rho_l: float, fyt: float, fyl: float,
                          free: Tuple[float, ...]) -> Tuple[Tuple[float, ...], str]:
    """(22 Dec 2026) ((a, b, c, IO, LS, CP), the row) of ASCE 41-17 Table 10-8, columns controlled by inadequate
    development or splicing along the clear height (p. 151): a = rho_t fytE / (8 rho_l fylE), 0 to 0.025; b = 0.012 -
    0.085 NUD/(Ag f'cE) + 12 rho_t (note e: rho_t not over 0.0075 there), a to 0.06; c = 0.15 + 36 rho_t <= 0.4; IO 0, LS
    0.5 b, CP 0.7 b; never over ``free``, the values of the same column not so controlled (note c).  Note d (a 0 unless
    two tie groups cross the splice) is the engineer's to see."""
    if rho_t < 0.0005:
        raise ValueError(f"rho_t {rho_t:.4g} < 0.0005: the equations of Table 10-8 are not valid")
    r = min(rho_t, 0.0175)
    a = min(max(r * fyt / (8.0 * rho_l * fyl), 0.0), 0.025) if rho_l > 0 else 0.0
    b = min(max(0.012 - 0.085 * max(n_ud, 0.0) + 12.0 * min(r, 0.0075), a, 0.0), 0.06)
    c = min(0.15 + 36.0 * r, 0.4)
    vals = tuple(min(x, y) for x, y in zip((a, b, c, 0.0, 0.5 * b, 0.7 * b), free))
    return vals, (f"41-17 Table 10-8 (controlled by development or splicing, chosen): NUD/(Ag f'cE) {n_ud:.3g}, rho_t "
                  f"{rho_t:.4g}, rho_l {rho_l:.4g}; at least two tie groups across the splice (note d)")


TABLES: Dict[str, str] = {"ASCE 41-06": "Tables 6-7, 6-8", "ASCE 41-13": "Tables 10-7, 10-8, 10-11",
                          "ASCE 41-17": "Tables 10-7, 10-8, 10-9"}
