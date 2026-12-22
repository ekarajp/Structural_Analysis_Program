"""Modelling parameters and permissible plastic rotations of steel columns (flexure with axial force) by ANSI/AISC
342-22 (Seismic Provisions for Evaluation and Retrofit of Existing Structural Steel Buildings, 1 August 2022) -
read on 22 Dec 2026 from the pages of the standard, checked against the page images:

* Table C3.6 (pp. 46, 47), plastic rotation angles in rad, p = PG / Pye:
  - compression, I sections: 1. highly ductile (lam <= lam_hd): a = 5.5 (h/tw)^-0.95 (L/ry)^-0.5 (1 - p)^2.4 <= 0.07,
    b = 20 (h/tw)^-0.9 (L/ry)^-0.5 (1 - p)^3.4 <= 0.07, c = 0.4 - 0.4 p; 2. non-moderately ductile (lam >= lam_md):
    a = 1.2 (1 - p)^1.2 (1.4 L/ry + 0.1 h/tw + 0.9 bf/2tf)^-1 - 0.0023 >= 0, b = 2.5 (1 - p)^1.8 (0.1 L/ry + 0.2 h/tw +
    2.7 bf/2tf)^-1 - 0.0097 >= 0, c = 0.5 - 0.5 p; 3. between: linear for the flange's and the web's slenderness, the
    lowest value; IO 0.5 a, LS 0.75 b, CP b;
  - compression, 4. rectangular HSS and built-up boxes: a = 1.1 lam^-1.2 (1 - p)^1.8 <= 0.05, b = 0.5 lam^-0.6
    (1 - p)^1.2 - 0.01 <= 0.08, c = 0.25; built-up boxes x 0.75 (note e); IO, LS, CP as above;
  - tension: |p| < 0.2: a 9, b 11 thy, c 0.6, IO thy, LS a, CP b; |p| >= 0.2: a 13.5 (1 - 5/3 |p|) thy, b 16.5 (...)
    thy, c 0.6 (1 - 5/3 |p|) + 0.2, IO 0.25 thy, LS a, CP b;
  - note b: lam_hd, lam_md of AISC 341 Table D1.1 with Ry Fy = Fye and alpha_s Pr = PG; note c: members with Lv >= 2.6
    MCE / VCE, linear to 0 at 1.6;
* Table C2.2 (p. 27), beams (C3.1: an axial force under 10 % of the strength): highly ductile a 9, b 11 thy, c 0.6, IO
  0.25 a, LS a, CP b; non-moderately ductile a 4, b 6 thy, c 0.2, IO 0.25 a, LS 0.75 a, CP a; between: as line 3; the
  hardening slope 3 % of the elastic one (permitted);
* MCE < Mpe (C2.3a.1, the Specification's Chapter F with Fye): lateral-torsional buckling of an I section about its
  major axis (AISC 360-22 F2-2 to F2-7) for the unbraced length given, and its flange's local buckling (F3-1, F3-2,
  F6-2 to F6-4); Table C2.2's
  values, and thy of the column tables, x psi = 1 - (Mpe - MCE) / (Mpe - 0.7 Fye S) >= 0 (C2-4);
* C3.4a.2.a.2 (pp. 42 - 44): C3-9, C3-10, C3-11 (``member_checks``), m = 1 for the nonlinear procedures (p. 45);
* C3.4a.2.b (p. 45): a = 0 or PG / Pye > 0.6: elastic for flexure; the hardening slope 3 % of the elastic one for
  PUF / PCL <= 0.20, 1 % over it (permitted);
* ANSI/AISC 341-22 Table D1.1b (pp. 9.1-18 to 9.1-21 of the Seismic Design Manual, 4th ed.): case 7 flanges of I
  sections 0.30, 0.38 sqrt(E / Ry Fy); case 11 webs of I sections in moment frames 2.5 (1 - Ca)^2.3, 5.4 (1 - Ca)^2.3
  sqrt(E / Ry Fy), Ca = alpha_s Pr / (Ry Fy Ag); cases 12, 13 of a box: flange 0.55, 1.00, web (Ca <= 0.113) 2.45 (1 -
  1.04 Ca), 3.76 (1 - 3.05 Ca), over it 2.26 (1 - 0.38 Ca), 2.61 (1 - 0.49 Ca), both >= 1.56.

Choices of the program (said in the row): lam of a box the larger of its flange's and web's; b not under a; L = Lv the
joint-to-joint length; VCE by Chapter G of the Specification with Fye (C2.3a.2; hinges_steel41.shear_strength); shear
deformation left out of thy (eta 0) as in the hinge's own.  Not a certified assessment."""
from __future__ import annotations

import math
from typing import NamedTuple, Tuple

from .hinges_steel41 import ISection, NoPlastic, SteelRefused, pcl_360_10, shear_strength


class Row(NamedTuple):
    a: float
    b: float
    c: float
    io: float
    ls: float
    cp: float
    hard: float  # the hardening slope permitted, of the elastic slope
    text: str


def limits_341(s: ISection, Fye: float, Ca: float) -> Tuple[float, float, float, float]:
    """(flange hd, md, web hd, md) of AISC 341-22 Table D1.1b: cases 7 and 11 (I), 12 and 13 (box)."""
    k = math.sqrt(s.E / Fye)
    Ca = max(Ca, 0.0)
    if s.kind == "Box":
        if Ca <= 0.113:
            return 0.55 * k, 1.00 * k, 2.45 * (1 - 1.04 * Ca) * k, 3.76 * (1 - 3.05 * Ca) * k
        return 0.55 * k, 1.00 * k, max(2.26 * (1 - 0.38 * Ca), 1.56) * k, max(2.61 * (1 - 0.49 * Ca), 1.56) * k
    w = max(1.0 - Ca, 0.0) ** 2.3
    return 0.30 * k, 0.38 * k, 2.5 * w * k, 5.4 * w * k


def _between(x, lo, hi):
    return min(max((x - lo) / (hi - lo), 0.0), 1.0) if hi > lo else (0.0 if x <= lo else 1.0)


def _lines(s, Fye, p, v1, v2):
    """Lines 1, 2, 3 by the flange's and the web's slenderness: the values and the line's words."""
    fh, fm, wh, wm = limits_341(s, Fye, p)
    tf, tw = _between(s.lam_f, fh, fm), _between(s.lam_w, wh, wm)
    v = tuple(min(x + tf * (y - x), x + tw * (y - x)) for x, y in zip(v1, v2))
    t = max(tf, tw)
    return v, "1, highly ductile" if t <= 0.0 else "2, non-moderately ductile" if t >= 1.0 else "3, between"


def _short(s, Fye, L, p, Mpc, axis, v, text):
    """Note c (C3.6) / a (C2.2): the values fall to 0 from Lv = 2.6 to 1.6 MCE / VCE."""
    V = shear_strength("ASCE 41-17", s, Fye, "M3" if axis == "33" else "M2")[0]
    if p >= 0.2:
        V *= math.sqrt(1 - p * p)  # (C3-18)
    r = L * V / Mpc
    if r <= 1.6:
        raise NoPlastic(f"Lv {r:.3g} MCE/VCE <= 1.6: shear-controlled (AISC 342-22)")
    if r < 2.6:
        f = r - 1.6
        v = (v[0] * f, v[1] * f, v[2]) + tuple(x * f for x in v[3:])
        text += f", x {f:.3g} (Lv {r:.3g} MCE/VCE)"
    return v, text


def _ltb(s: ISection, Fy: float, Lb: float, Cb: float) -> float:
    """Mn of lateral-torsional buckling (AISC 360-16 / -22 F2-2 to F2-7) without its upper bound Mp (C3.4a.2.a.2)."""
    E, ho = s.E, s.d - s.tf
    Sx = s.I33 / (s.d / 2)
    Mp = s.Z33 * Fy
    J = (2 * s.bf * s.tf ** 3 + (s.d - s.tf) * s.tw ** 3) / 3
    rts = math.sqrt(s.I22 * ho / (2 * Sx))  # (F2-7 with Cw = Iy ho^2 / 4)
    Lp = 1.76 * s.ry * math.sqrt(E / Fy)
    x = J / (Sx * ho)
    Lr = 1.95 * rts * E / (0.7 * Fy) * math.sqrt(x + math.sqrt(x * x + 6.76 * (0.7 * Fy / E) ** 2))
    if Lb <= Lr:
        return Cb * (Mp - (Mp - 0.7 * Fy * Sx) * (Lb - Lp) / (Lr - Lp))
    q = Lb / rts
    return Cb * math.pi ** 2 * E / q ** 2 * math.sqrt(1 + 0.078 * x * q * q) * Sx


def _flb(s: ISection, Fy: float, axis: str) -> float:
    """Mn of the flange's local buckling: F3-1, F3-2 (major axis), F6-2, F6-3 (minor); inf when compact."""
    if s.kind != "I":
        return math.inf
    k = math.sqrt(s.E / Fy)
    lp, lr, lam = 0.38 * k, 1.0 * k, s.lam_f
    if lam <= lp:
        return math.inf
    S = s.I33 / (s.d / 2) if axis == "33" else s.I22 / (s.bf / 2)
    Mp = (s.Z33 if axis == "33" else min(s.Z22, 1.6 * S)) * Fy
    if lam <= lr:
        return Mp - (Mp - 0.7 * Fy * S) * (lam - lp) / (lr - lp)
    if axis == "33":
        return 0.9 * s.E * min(max(4 / math.sqrt(s.lam_w), 0.35), 0.76) * S / lam ** 2
    return 0.70 * s.E / lam ** 2 * S


def flexure(s: ISection, Fye: float, axis: str = "33", Lb: float = 0.0, Cb: float = 1.0) -> Tuple[float, float, str]:
    """(MCE without axial force, psi of Eq. C2-4, words when MCE < Mpe)."""
    Z, S = (s.Z33, s.I33 / (s.d / 2)) if axis == "33" else (s.Z22, s.I22 / (s.bf / 2))
    Mpe = Z * Fye
    M, how = _flb(s, Fye, axis), "flange local buckling"
    if axis == "33" and s.kind == "I" and Lb > 0:
        q = _ltb(s, Fye, Lb, Cb)
        if q < M:
            M, how = q, f"lateral-torsional buckling, Lb {Lb:.3g} m, Cb {Cb:.3g}"
    if M >= Mpe:
        return Mpe, 1.0, ""
    psi = max(1 - (Mpe - M) / (Mpe - 0.7 * Fye * S), 0.0)
    return M, psi, f"MCE {M / Mpe:.3g} Mpe ({how}), psi {psi:.3g} (C2-4)"


def _reduced(M: float, p: float, minor_i: bool) -> float:
    """Eq. C3-5 to C3-8: the strength ``M`` at p = P / Pye."""
    if minor_i:
        return M * (1 - p / 4 if p < 0.4 else 1.5 * (1 - p))
    return M * (1 - p / 2 if p < 0.2 else 9.0 / 8.0 * (1 - p))


def strength(s: ISection, Fye: float, P: float, axis: str = "33", Lb: float = 0.0, Cb: float = 1.0) -> float:
    """The yield moment of a bending hinge at the axial force ``P``: MCE of ``flexure`` by Eq. C3-5 to C3-8."""
    return _reduced(flexure(s, Fye, axis, Lb, Cb)[0], min(abs(P) / (s.A * Fye), 1.0), axis == "22" and s.kind == "I")


class MemberChecks(NamedTuple):
    c9: float   # MUx / MCx + MUy / MCy
    c10: float  # P / (0.75 Pye)
    c11: float  # P / PCL
    text: str

    @property
    def worst(self) -> float:
        return max(self.c9, self.c10, self.c11)


def member_checks(s: ISection, Fye: float, P: float, Mx: float, My: float, L: float, K: float = 1.0, Lb: float = 0.0,
                  Cb: float = 1.0) -> MemberChecks:
    """C3.4a.2.a.2 for a column or brace at one step, m = 1 (nonlinear procedures, p. 45): ``P`` N, compression +;
    ``Mx``, ``My`` N m about the major and minor axes; ``Lb`` 0: the length ``L``.  A moment under 0.15 of the strength
    out of plane is left out (p. 42)."""
    Pye = s.A * Fye
    p = abs(P) / Pye
    PC = pcl_360_10(s, K * L, K * L)[0] if P > 0 else Pye
    q = abs(P) / PC
    M = min(_ltb(s, Fye, Lb or L, Cb) if s.kind == "I" else s.Z33 * Fye, _flb(s, Fye, "33"))
    MCx = max(M * (1 - q / 2 if q < 0.2 else 9.0 / 8.0 * (1 - q)), 1e-9 * M)
    MCy = max(_reduced(min(s.Z22 * Fye, _flb(s, Fye, "22")), min(p, 1.0), s.kind == "I"), 1e-9 * M)
    rx, ry = abs(Mx) / MCx, abs(My) / MCy
    if min(rx, ry) < 0.15:
        rx, ry = max(rx, ry), 0.0
    c10, c11 = (p / 0.75, q) if P > 0 else (0.0, 0.0)
    return MemberChecks(rx + ry, c10, c11, f"C3-9 {rx + ry:.3g}, C3-10 {c10:.3g}, C3-11 {c11:.3g} (<= 1); MCx "
                                           f"{MCx / 1e3:.0f}, MCy {MCy / 1e3:.0f} kN m, PCL {PC / 1e3:.0f} kN")


def beam(s: ISection, Fye: float, L: float, axis: str = "33", Lb: float = 0.0, Cb: float = 1.0) -> Row:
    """Table C2.2 for a beam (no axial force); ``Lb`` its unbraced length (0: braced)."""
    Z, I = (s.Z33, s.I33) if axis == "33" else (s.Z22, s.I22)
    thy = Z * Fye * L / (6 * s.E * I)
    MCE, psi, how = flexure(s, Fye, axis, Lb, Cb)
    if psi <= 0.0:
        raise NoPlastic(f"psi = 0 ({how}): no plastic rotation (AISC 342-22 C2-4)")
    v, line = _lines(s, Fye, 0.0, (9 * thy, 11 * thy, 0.6, 2.25 * thy, 9 * thy, 11 * thy),
                     (4 * thy, 6 * thy, 0.2, thy, 3 * thy, 4 * thy))
    v = (v[0] * psi, v[1] * psi, v[2]) + tuple(x * psi for x in v[3:])
    v, text = _short(s, Fye, L, 0.0, MCE, axis, v, f"line {line}, thy {thy:.4g}" + (f", {how}" if how else ""))
    return Row(*v, 0.03, "AISC 342-22 Table C2.2 " + text)


def column(s: ISection, Fye: float, L: float, PG: float, axis: str = "33", K: float = 1.0, Lb: float = 0.0,
           Cb: float = 1.0) -> Row:
    """Table C3.6 for a column of length ``L`` (m) with the gravity axial force ``PG`` (N, compression +) bent about
    ``axis``.  NoPlastic when the standard keeps it elastic for flexure or it is shear-controlled."""
    Pye = s.A * Fye
    p = abs(PG) / Pye
    if p > 0.6:
        raise NoPlastic(f"PG/Pye {p:.3g} > 0.6: elastic for flexure (AISC 342-22 C3.4a.2.b)")
    Z, I = (s.Z33, s.I33) if axis == "33" else (s.Z22, s.I22)
    M0, psi, how = flexure(s, Fye, axis, Lb, Cb)
    Mpc = _reduced(M0, p, axis == "22" and s.kind == "I")
    thy = Mpc * L / (6 * s.E * I * (1.0 if p <= 0.5 else 4 * p * (1 - p))) * psi
    Lr, hw, bt = L / s.ry, s.lam_w, s.lam_f
    if PG < 0:
        if psi <= 0.0:
            raise NoPlastic(f"psi = 0 ({how}): no plastic rotation (AISC 342-22 C2-4)")
        f = 1 - 5.0 / 3.0 * p
        a, b, c, io = (9 * thy, 11 * thy, 0.6, thy) if p < 0.2 else \
            (13.5 * f * thy, 16.5 * f * thy, max(0.6 * f + 0.2, 0.2), 0.25 * thy)
        v = (a, b, c, io, a, b)
        text = f"tension, |PG|/Pye {p:.3g}, thy {thy:.4g}"
        hard = 0.03
    else:
        if s.kind == "Box":
            lam = max(bt, hw)
            a = min(1.1 * lam ** -1.2 * (1 - p) ** 1.8, 0.05)
            b = min(0.5 * lam ** -0.6 * (1 - p) ** 1.2 - 0.01, 0.08)
            built = s.r <= 0.0
            if built:
                a, b = 0.75 * a, 0.75 * b
            b = max(b, a)
            v = (a, b, 0.25, 0.5 * a, 0.75 * b, b)
            text = f"line 4, {'built-up box (x 0.75)' if built else 'HSS'}, lam {lam:.3g}, PG/Pye {p:.3g}"
        else:
            a1 = min(5.5 * hw ** -0.95 * Lr ** -0.5 * (1 - p) ** 2.4, 0.07)
            b1 = min(20.0 * hw ** -0.9 * Lr ** -0.5 * (1 - p) ** 3.4, 0.07)
            a2 = max(1.2 * (1 - p) ** 1.2 / (1.4 * Lr + 0.1 * hw + 0.9 * bt) - 0.0023, 0.0)
            b2 = max(2.5 * (1 - p) ** 1.8 / (0.1 * Lr + 0.2 * hw + 2.7 * bt) - 0.0097, 0.0)
            v1 = (a1, max(b1, a1), 0.4 - 0.4 * p)
            v2 = (a2, max(b2, a2), 0.5 - 0.5 * p)
            (a, b, c), line = _lines(s, Fye, p, v1, v2)
            v = (a, b, c, 0.5 * a, 0.75 * b, b)
            text = f"line {line}, bf/2tf {bt:.3g}, h/tw {hw:.3g}, L/ry {Lr:.3g}, PG/Pye {p:.3g}"
        if v[0] <= 0.0:
            raise NoPlastic("a = 0: elastic for flexure (AISC 342-22 C3.4a.2.b)")
        try:
            hard = 0.03 if PG <= 0.2 * pcl_360_10(s, K * L, K * L)[0] else 0.01
        except SteelRefused:  # (no PCL: the lower slope)
            hard = 0.01
    v, text = _short(s, Fye, L, p, Mpc, axis, v, text + (f", {how}" if how else ""))
    return Row(*v, hard, "AISC 342-22 Table C3.6 " + text)
