"""Modelling parameters and acceptance criteria of structural steel beams and columns (flexure) for
nonlinear procedures by ASCE/SEI 41-13 and ASCE/SEI 41-17, each edition with its own equations and
the AISC 360 it cites (read from the standards set Claude-Hinge-20261222 on 22 Dec 2026, from the
page images; never mixed):

* ASCE/SEI 41-13 (Steel-Ch09.pdf p. 10-12, printed 154-156; its errata of 10 Dec 2018 changes nothing in
  Chapter 9):
  - Table 9-6, Beams - Flexure: a. bf/2tf <= 52/sqrt(Fye) and h/tw <= 418/sqrt(Fye): a 9, b 11 thy, c 0.6,
    IO 1, LS 9, CP 11 thy; b. bf/2tf >= 65/sqrt(Fye) or h/tw >= 640/sqrt(Fye): a 4, b 6 thy, c 0.2,
    IO 0.25, LS 3, CP 4 thy; c. linear interpolation for both slendernesses, the lower value (Fye ksi);
  - Table 9-6, Columns - Flexure: P/PCL < 0.2 - as beams with web limits 300 and 460; 0.2 <= P/PCL <= 0.5 -
    a. (52, 260): a 11(1 - 5/3 P/PCL) thy (note c), b 17(1 - 5/3 P/PCL) thy (d), c 0.2, IO 0.25 thy,
    LS 14(1 - 5/3 P/PCL) thy (e), CP 17(1 - 5/3 P/PCL) thy (d); b. (65, 400): a 1, b 1.5, c 0.2, IO 0.25,
    LS 1.2, CP 1.2 thy; note b: P/PCL > 0.5 force controlled;
  - Eq. 9-1 (beams) thy = Z Fye lb / (6 E Ib), Eq. 9-2 (columns) thy = Z Fye lc / (6 E Ic) (1 - P/Pye),
    Eq. 9-3 MCE = Z Fye, Eq. 9-4 MCE = 1.18 Z Fye (1 - P/Pye) <= Z Fye, Pye = Ag Fye;
  - 9.4.2.3.2 item 2: PCL by AISC 360 (2010), phi = 1, FyLB for Fy.
  - 9.4.2.3.2: QCE of a beam the lowest of its limit states, web shear yielding included - Eq. 9-7 VCE =
    0.6 Fye d tw (h/tw <= 418/sqrt(Fy)); a beam with 2 MCE/L > VCE is refused (Table 9-6 has flexure and
    EBF-link rows only; no 41-13 clause takes a short beam as a link) - 23 Dec 2026.
* ANSI/AISC 360-10 (p. 72, 89-90): Table B4.1a cases 1 and 5 (rolled I: bf/2tf <= 0.56 sqrt(E/Fy), h/tw <=
  1.49 sqrt(E/Fy) nonslender); E3: Fe = pi^2 E / (KL/r)^2, Fcr = 0.658^(Fy/Fe) Fy when Fy/Fe <= 2.25 else
  0.877 Fe, Pn = Fcr Ag; a slender element by E7 (Q = Qs Qa, steel_axial.pn_360_10).
* ASCE/SEI 41-17 (ASCE-41-17.pdf p. 155, 164-165) with Errata 1 (Errata-1-4.pdf p. 2-4: the acceptance
  criteria 0.25a, a, b ... are multiples of a and b, not footnotes):
  - Table 9-7.1, Beams: 1. bf/2tf <= 0.30 sqrt(E/Fye) and h/tw <= 2.45 sqrt(E/Fye): a 9, b 11 thy, c 0.6,
    IO 0.25a, LS a, CP b; 2. bf/2tf >= 0.38 sqrt(E/Fye) or h/tw >= 3.76 sqrt(E/Fye): a 4, b 6 thy, c 0.2,
    IO 0.25a, LS 0.75a, CP a; 3. interpolation, the lower value;
  - Columns in compression: 1. bf/2tf <= 0.30 sqrt(E/Fye) and h/tw <= 2.45 sqrt(E/Fye)(1 - 0.71 PG/Pye)
    (PG/Pye < 0.2) or <= 0.77 sqrt(E/Fye)(2.93 - PG/Pye) <= 1.49 sqrt(E/Fye) (>= 0.2):
    a = 0.8(1 - PG/Pye)^2.2 (0.1 L/ry + 0.8 h/tw)^-1 - 0.0035 >= 0,
    b = 7.4(1 - PG/Pye)^2.3 (0.5 L/ry + 2.9 h/tw)^-1 - 0.006 >= 0, c = 0.9 - 0.9 PG/Pye;
    2. bf/2tf >= 0.38 sqrt(E/Fye) or h/tw >= 3.76 sqrt(E/Fye)(1 - 1.83 PG/Pye) (< 0.2) or >= 1.12
    sqrt(E/Fye)(2.33 - PG/Pye) >= 1.49 sqrt(E/Fye) (>= 0.2):
    a = 1.2(1 - PG/Pye)^1.2 (1.4 L/ry + 0.1 h/tw + 0.9 bf/2tf)^-1 - 0.0023 >= 0,
    b = 2.5(1 - PG/Pye)^1.8 (0.1 L/ry + 0.2 h/tw + 2.7 bf/2tf)^-1 - 0.0097 >= 0, c = 0.5 - 0.5 PG/Pye;
    IO 0.5a, LS 0.75b, CP b; 3. interpolation, the lower value;
  - Columns in tension: |PG|/Pye < 0.2: a 9, b 11 thy, c 0.6; >= 0.2: a 13.5(1 - 5/3 p) thy >= 0,
    b 16.5(1 - 5/3 p) thy >= 0, c 0.6(1 - 5/3 p) + 0.2 >= 0.2; IO 0.25a, LS a, CP b;
  - note a: PG of Eq. 7-3; note b: a = 0 or PG/Pye > 0.6 -> elastic for flexure (force controlled);
    thy by Eq. 9-2 with P = PG;
  - 9.4.2.2.2: Eq. 9-1 thy = Mpe L (1 + eta)/(6 E I), Eq. 9-2 thy = Mpce L (1 + eta)/(6 tau_b E I),
    Eq. 9-4 eta = 12 E I / (L^2 G As), Eq. 9-5 tau_b = 1 (|P|/Pye <= 0.5) else 4 p (1 - p), Eq. 9-6
    MCE = Mpe = Z Fye, Eq. 9-7 Mpce = Mpe (1 - p/2) (p < 0.2) or 9/8 Mpe (1 - p) (p >= 0.2); a member
    shorter than 2.6 MCE/VCE (VCE of Eq. 9-34: 0.6 Fye As, x sqrt(1 - p^2) for p > 0.2): 9.4.2.2.2 /
    9.4.2.4.2, the EBF link rows of Table 9-7.2 with thy of Eq. 9-33 (_link; 23 Dec 2026).  41-13 short
    members are not changed (its own Table 9-6 rows; no link rule read for it here).
* Expected strength: Fye = FyLB x the factor given (Table 9-3 of each edition: 1.10 for a material not
  listed; 1.05 or 1.10 for listed ASTM grades - the user sets it), FyLB the material's fy.

The program's choices (said in the notes): I sections only (equal flanges); h = d - 2tf - 2r (r the
fillet given; 0 when none: a larger h/tw); Z of the plates (fillets left out); L = joint-to-joint length;
the axial force from the gravity analysis (41-13 asks for the force at the target displacement; the
hinge does not follow it while pushed); B-C flat (the 3 % hardening slope is permitted, not required);
the interpolation "the lower value" taken for each of a, b, c, IO, LS, CP.  For M2 of 41-17 the
shear area in eta is the section's As3, the one the analysis uses.  A tool for the engineer: not a
certified assessment."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

KSI = 6.894757e6  # Pa in 1 ksi
EDITIONS = ("ASCE 41-13", "ASCE 41-17")
TABLES = {"ASCE 41-13": "Table 9-6", "ASCE 41-17": "Table 9-7.1"}


class SteelRefused(ValueError):
    """A member the tables (or what is done of them) do not cover, with why."""


class NoPlastic(SteelRefused):
    """(22 Dec 2026) The member may not yield in bending (another failure comes first, or a = 0) - not the same as a
    table without a row for it."""


class SteelRowMissing(SteelRefused):
    """(23 Dec 2026) A brace whose strength and deformations are computed but whose table has no row for one
    side (tension or compression): ``partial`` holds what is known - Pt, Pc (N), dT, dc (m), t, c (the
    known side's a, b, c, IO, LS, CP in m, None for a missing side), missing (["t"] / ["c"]), why, row, notes."""

    def __init__(self, msg: str, partial: dict):
        super().__init__(msg)
        self.partial = partial


@dataclass
class ISection:
    """An I section in SI (m, m2, m4, Pa)."""
    d: float
    bf: float
    tf: float
    tw: float
    r: float
    A: float
    I33: float
    I22: float
    As3: float
    E: float
    G: float
    fy: float  # lower-bound (the material's)
    kind: str = "I"  # "I" | "Box" (rectangular HSS / box: r the inside corner radius, tw each side wall)

    @property
    def h(self) -> float:
        """Web clear height (AISC 360 B4.1b(d): less the fillets / inside corner radii)."""
        return self.d - 2 * self.tf - 2 * self.r

    @property
    def b(self) -> float:
        """Box: flange clear width between the webs less the inside corner radii (B4.1b(d))."""
        return self.bf - 2 * self.tw - 2 * self.r

    @property
    def lam_f(self) -> float:
        """bf/2tf (I) or b/t (Box: ASCE 41 note a of the column rows)."""
        return self.b / self.tf if self.kind == "Box" else self.bf / (2 * self.tf)

    @property
    def lam_w(self) -> float:
        return self.h / self.tw

    @property
    def Z33(self) -> float:  # plates only
        if self.kind == "Box":
            return (self.bf * self.d ** 2 - (self.bf - 2 * self.tw) * (self.d - 2 * self.tf) ** 2) / 4
        return self.bf * self.tf * (self.d - self.tf) + self.tw * (self.d - 2 * self.tf) ** 2 / 4

    @property
    def Z22(self) -> float:
        if self.kind == "Box":
            return (self.d * self.bf ** 2 - (self.d - 2 * self.tf) * (self.bf - 2 * self.tw) ** 2) / 4
        return 2 * self.tf * self.bf ** 2 / 4 + (self.d - 2 * self.tf) * self.tw ** 2 / 4

    def turned(self) -> "ISection":
        """A box seen for bending about its minor axis (depth and width, flange and web walls swapped)."""
        return ISection(self.bf, self.d, self.tw, self.tf, self.r, self.A, self.I22, self.I33, self.As3, self.E,
                        self.G, self.fy, self.kind)

    @property
    def ry(self) -> float:
        return math.sqrt(self.I22 / self.A)

    @property
    def rx(self) -> float:
        return math.sqrt(self.I33 / self.A)


def i_section(model, sec, mat) -> ISection:
    """The ISection of a frame section and its material (model units -> SI); refuses others."""
    if sec is None or mat is None:
        raise SteelRefused("no section or material")
    if (sec.shape or "") not in ("I", "Box"):
        raise SteelRefused(f"a {sec.shape or 'general'} section: I and box (rectangular HSS) sections only")
    if (getattr(mat, "type", "") or "").lower() != "steel" or not mat.fy:
        raise SteelRefused("not a steel material with fy")
    if (sec.t2b and abs(sec.t2b - sec.t2) > 1e-9) or (sec.tfb and abs(sec.tfb - sec.tf) > 1e-9):
        raise SteelRefused("unequal flanges: not done")
    U = model.units
    L, A, I, S = U.factor("length"), U.factor("area"), U.factor("inertia"), U.factor("stress")
    if not (sec.t3 and sec.t2 and sec.tf and sec.tw):
        raise SteelRefused("the section's d, bf, tf, tw are not all given")
    E = mat.E * S
    G = (getattr(mat, "G", None) or 0.0) * S or E / (2 * (1 + float(getattr(mat, "nu", 0.3))))  # (as the analysis)
    if sec.shape == "Box":  # (r: the outside corner radius; inside = outside - thickness, 0 when sharp)
        r_in = max((sec.r or 0.0) - max(sec.tf, sec.tw), 0.0) * L
        return ISection(sec.t3 * L, sec.t2 * L, sec.tf * L, sec.tw * L, r_in, sec.A * A, sec.I33 * I, sec.I22 * I,
                        sec.As3 * A, E, G, mat.fy * S, "Box")
    return ISection(sec.t3 * L, sec.t2 * L, sec.tf * L, sec.tw * L, (sec.r or 0.0) * L, sec.A * A, sec.I33 * I,
                    sec.I22 * I, sec.As3 * A, E, G, mat.fy * S)


# ------------------------------------------------------------------ AISC 360-10
def pcl_360_10(s: ISection, KL2: float, KL3: float) -> Tuple[float, str]:
    """PCL (N) by AISC 360-10 E3 with phi = 1 and FyLB = the material's fy; KL about the minor (2) and
    major (3) axes (m).  A slender element: E7 with Q = Qs Qa (23 Dec 2026; refused before)."""
    from .steel_axial import AxialRefused, pn_360_10
    E, Fy = s.E, s.fy
    if s.kind == "Box":  # B4.1a case 6: walls of rectangular HSS and boxes
        lf = lw = 1.40 * math.sqrt(E / Fy)
    else:
        lf, lw = 0.56 * math.sqrt(E / Fy), 1.49 * math.sqrt(E / Fy)
    if s.lam_f > lf or s.lam_w > lw:
        ax = _as_axial(s)
        try:
            d = pn_360_10(ax, Fy, max(KL2, KL3), Lc2=KL2, Lc3=KL3)
        except AxialRefused as exc:
            raise SteelRefused(str(exc)) from exc
        return d["Pn"], f"PCL {d['Pn'] / 1e3:.1f} kN ({d['how']}, phi 1, KL/r {d['klr']:.0f})"
    out = []
    for KL, r in ((KL2, s.ry), (KL3, s.rx)):
        Fe = math.pi ** 2 * E / (KL / r) ** 2
        Fcr = 0.658 ** (Fy / Fe) * Fy if Fy / Fe <= 2.25 else 0.877 * Fe
        out.append((Fcr * s.A, KL / r))
    p, slr = min(out)
    return p, f"PCL {p / 1e3:.1f} kN (AISC 360-10 E3, phi 1, KL/r {slr:.0f})"


# ------------------------------------------------------------------ interpolation
def _t(x, x0, x1):
    return 0.0 if x1 == x0 else min(max((x - x0) / (x1 - x0), 0.0), 1.0)


def _lines(v1, v2, tf, tw):
    """Lines 1 / 2 / 3 (interpolation by both slendernesses, the lower value of each parameter)."""
    if tf >= 1.0 or tw >= 1.0:
        return tuple(v2), "line 2"
    if tf <= 0.0 and tw <= 0.0:
        return tuple(v1), "line 1"
    a = [p + tf * (q - p) for p, q in zip(v1, v2)]
    b = [p + tw * (q - p) for p, q in zip(v1, v2)]
    return tuple(min(x, y) for x, y in zip(a, b)), "line 3 (interpolated)"


# ------------------------------------------------------------------ ASCE 41-13
def beam_13(s: ISection, Fye: float, L: float, axis: str = "33"):
    """(My, (a, b, c, IO, LS, CP) rad, row) of a beam by 41-13 (Table 9-6, Eq. 9-1, 9-3)."""
    if s.kind == "Box":
        raise SteelRefused("a box (rectangular HSS) beam: the tables give HSS for columns only (their note a)")
    Z, I = (s.Z33, s.I33) if axis == "33" else (s.Z22, s.I22)
    My = Z * Fye
    shear = ""
    if axis == "33":  # (23 Dec 2026) 9.4.2.3.2: QCE the lowest of ... shear yielding of the web
        lim = 418 / math.sqrt(s.fy / KSI)
        if s.lam_w <= lim:
            V = 0.6 * Fye * s.d * s.tw  # Eq. 9-7, Aw = d tw
            if 2 * My / L > V:
                raise SteelRefused(f"web shear yielding governs (Eq. 9-7: VCE {V / 1e3:.1f} kN < 2 MCE/L {2 * My / L / 1e3:.1f} "
                                   "kN): 41-13 Table 9-6 has flexure and EBF-link rows only - Unsupported")
            shear = f"; VCE {V / 1e3:.1f} kN (Eq. 9-7) >= 2 MCE/L"
        else:
            shear = f"; web shear not checked (h/tw {s.lam_w:.3g} > 418/sqrt(Fy) {lim:.3g}: Eq. 9-7 not applicable)"
    thy = Z * Fye * L / (6 * s.E * I)
    k = math.sqrt(Fye / KSI)
    v1 = (9, 11, 0.6, 1, 9, 11)
    v2 = (4, 6, 0.2, 0.25, 3, 4)
    tf, tw = _t(s.lam_f * k, 52, 65), _t(s.lam_w * k, 418, 640)
    v, line = _lines(v1, v2, tf, tw)
    vals = tuple(x * thy if i != 2 else x for i, x in enumerate(v))
    return My, vals, (f"41-13 Table 9-6 beams {line}: bf/2tf {s.lam_f:.3g}, h/tw {s.lam_w:.3g} "
                      f"(x sqrt(Fye ksi) {s.lam_f * k:.3g}, {s.lam_w * k:.3g}); thy {thy:.4g} rad (Eq. 9-1){shear}")


def column_13(s: ISection, Fye: float, L: float, P: float, PCL: float, axis: str = "33"):
    """(My, params rad, row) of a column by 41-13 (Table 9-6, Eq. 9-2, 9-4); P compression (N)."""
    if s.kind == "Box" and axis == "22":
        s, axis = s.turned(), "33"
    Z, I = (s.Z33, s.I33) if axis == "33" else (s.Z22, s.I22)
    Pye = s.A * Fye
    P = max(P, 0.0)
    p = P / PCL if PCL > 0 else math.inf
    if p > 0.5:
        raise SteelRefused(f"P/PCL {p:.3g} > 0.5: force controlled (41-13 Table 9-6 note b)")
    My = min(1.18 * Z * Fye * (1 - P / Pye), Z * Fye)
    thy = Z * Fye * L / (6 * s.E * I) * (1 - P / Pye)
    k = math.sqrt(Fye / KSI)
    if p < 0.2:
        v1, v2, wl = (9, 11, 0.6, 1, 9, 11), (4, 6, 0.2, 0.25, 3, 4), (300, 460)
    else:
        f = 1 - 5.0 / 3.0 * p
        v1, v2, wl = (11 * f, 17 * f, 0.2, 0.25, 14 * f, 17 * f), (1, 1.5, 0.2, 0.25, 1.2, 1.2), (260, 400)
    fl = (110, 190) if s.kind == "Box" else (52, 65)  # (note a: b/t, 110, 190 for rectangular columns)
    tf, tw = _t(s.lam_f * k, *fl), _t(s.lam_w * k, *wl)
    v, line = _lines(v1, v2, tf, tw)
    vals = tuple(x * thy if i != 2 else x for i, x in enumerate(v))
    return My, vals, (f"41-13 Table 9-6 columns P/PCL {p:.3g} {line}: {'b/t' if s.kind == 'Box' else 'bf/2tf'} "
                      f"{s.lam_f:.3g}, h/tw {s.lam_w:.3g}; "
                      f"thy {thy:.4g} rad (Eq. 9-2), My {My / 1e3:.1f} kN m (Eq. 9-4)")


# ------------------------------------------------------------------ ASCE 41-17
def _eta(s: ISection, L: float, axis: str) -> float:
    I = s.I33 if axis == "33" else s.I22
    As = ((2 if s.kind == "Box" else 1) * (s.d - 2 * s.tf) * s.tw) if axis == "33" else s.As3  # (Eq. 9-34 As)
    return 0.0 if As <= 0 else 12 * s.E * I / (L ** 2 * s.G * As)


def _link(s: ISection, Fye: float, L: float, Mce: float, p: float, axis: str, flex, stiffeners: int):
    """(23 Dec 2026) 41-17 9.4.2.2.2 / 9.4.2.4.2: a beam or column shorter than 2.6 MCE/VCE is taken as an EBF
    link of e = L - Table 9-7.2 (p. 120, page image checked): e <= 1.6 MCE/VCE shear-controlled (|P|/Pye < 0.2:
    a 0.15, b 0.17, c 0.8, IO 0.005, LS 0.14, CP 0.16 rad; >= 0.2: 0.225, 0.255, 1.2, 0.0075, 0.21, 0.24 x (1 -
    5/3 |P|/Pye) >= 0), e >= 2.6 MCE/VCE the beam / column row, between: linear interpolation; note h: the
    rotations for three or more web stiffeners, / 2 with none, interpolated for one or two (taken on a, b,
    IO, LS, CP - the residual ratio c kept: a reading); thy by Eq. 9-33 with e = L (QCE = the lower of VCE of
    Eq. 9-34 and 2 MCE / L, Ke of Eq. 9-32); the strength M = QCE L / 2 (9.4.2.3.2: shear yielding MCE =
    VCE L / 2).  None when the member is not short (or for the minor axis)."""
    if axis != "33":
        return None
    As = (2 if s.kind == "Box" else 1) * (s.d - 2 * s.tf) * s.tw
    V = 0.6 * Fye * As * (1.0 if p <= 0.2 else math.sqrt(max(1 - p * p, 0.0)))
    if V <= 0:
        return None
    ratio = L * V / Mce
    if ratio >= 2.6:
        return None
    eta = _eta(s, L, axis)
    Q = min(V, 2 * Mce / L)
    thy = Q * L ** 2 * (1 + eta) / (12 * s.E * s.I33)  # (Eq. 9-33: Q / (Ke e), Ke = 12 E I / (e^3 (1 + eta)))
    if p < 0.2:
        sh = [0.15, 0.17, 0.8, 0.005, 0.14, 0.16]
    else:
        f = 1 - 5.0 / 3.0 * p
        sh = [max(x * f, 0.0) for x in (0.225, 0.255, 1.2, 0.0075, 0.21, 0.24)]
    n = max(int(stiffeners), 0)
    kf = 1.0 if n >= 3 else 0.5 + n / 6.0
    for i in (0, 1, 3, 4, 5):
        sh[i] *= kf
    if ratio <= 1.6:
        vals, how = tuple(sh), "shear-controlled"
    else:
        fl = flex(thy)
        t = (ratio - 1.6) / 1.0
        vals, how = tuple(x + t * (y - x) for x, y in zip(sh, fl)), f"shear-flexure, {t:.2f} of the way to flexure"
    My = Q * L / 2
    return My, vals, (f"41-17 Table 9-7.2 EBF link rows (9.4.2.4.2: L {L:.3g} m < 2.6 MCE/VCE {2.6 * Mce / V:.3g} "
                      f"m): e VCE/MCE {ratio:.3g}, {how}; VCE {V / 1e3:.1f} kN (Eq. 9-34), M {My / 1e3:.1f} kN m "
                      f"(QCE L/2), thy {thy:.4g} rad (Eq. 9-33); web stiffeners {n} (note h: x {kf:.3g})")


def beam_17(s: ISection, Fye: float, L: float, axis: str = "33", stiffeners: int = 0):
    """(My, params rad, row) of a beam by 41-17 (Table 9-7.1 with Errata 1, Eq. 9-1, 9-6)."""
    if s.kind == "Box":
        raise SteelRefused("a box (rectangular HSS) beam: the tables give HSS for columns only (their note a)")
    Z, I = (s.Z33, s.I33) if axis == "33" else (s.Z22, s.I22)
    Mpe = Z * Fye
    k = math.sqrt(s.E / Fye)
    tf, tw = _t(s.lam_f, 0.30 * k, 0.38 * k), _t(s.lam_w, 2.45 * k, 3.76 * k)

    def flex(thy):
        a1, b1, a2, b2 = 9 * thy, 11 * thy, 4 * thy, 6 * thy
        v1 = (a1, b1, 0.6, 0.25 * a1, a1, b1)
        v2 = (a2, b2, 0.2, 0.25 * a2, 0.75 * a2, a2)
        return _lines(v1, v2, tf, tw)[0]
    short = _link(s, Fye, L, Mpe, 0.0, axis, flex, stiffeners)
    if short is not None:
        return short
    eta = _eta(s, L, axis)
    thy = Mpe * L * (1 + eta) / (6 * s.E * I)
    a1, b1, a2, b2 = 9 * thy, 11 * thy, 4 * thy, 6 * thy
    v1 = (a1, b1, 0.6, 0.25 * a1, a1, b1)
    v2 = (a2, b2, 0.2, 0.25 * a2, 0.75 * a2, a2)
    vals, line = _lines(v1, v2, tf, tw)
    return Mpe, vals, (f"41-17 Table 9-7.1 beams {line}: bf/2tf {s.lam_f:.3g}, h/tw {s.lam_w:.3g}, sqrt(E/Fye) "
                       f"{k:.4g}; thy {thy:.4g} rad (Eq. 9-1, eta {eta:.3g})")


def _column_vals(s: ISection, Fye: float, L: float, PG: float, p: float, thy: float):
    """The column rows of 41-17 Table 9-7.1 (tension: multiples of thy; compression: Eq. a, b of the rows)."""
    f_lo, f_hi = (0.55, 1.12) if s.kind == "Box" else (0.30, 0.38)
    if PG < 0:  # tension
        if p < 0.2:
            a, b, c = 9 * thy, 11 * thy, 0.6
        else:
            f = 1 - 5.0 / 3.0 * p
            a, b, c = max(13.5 * f * thy, 0.0), max(16.5 * f * thy, 0.0), max(0.6 * f + 0.2, 0.2)
        vals, line = (a, b, c, 0.25 * a, a, b), f"in tension, |PG|/Pye {p:.3g}"
    else:
        k = math.sqrt(s.E / Fye)
        Lr, hw, bt = L / s.ry, s.lam_w, s.lam_f
        a1 = max(0.8 * (1 - p) ** 2.2 * (0.1 * Lr + 0.8 * hw) ** -1 - 0.0035, 0.0)
        b1 = max(7.4 * (1 - p) ** 2.3 * (0.5 * Lr + 2.9 * hw) ** -1 - 0.006, 0.0)
        c1 = 0.9 - 0.9 * p
        a2 = max(1.2 * (1 - p) ** 1.2 * (1.4 * Lr + 0.1 * hw + 0.9 * bt) ** -1 - 0.0023, 0.0)
        b2 = max(2.5 * (1 - p) ** 1.8 * (0.1 * Lr + 0.2 * hw + 2.7 * bt) ** -1 - 0.0097, 0.0)
        c2 = 0.5 - 0.5 * p
        if p < 0.2:
            w1, w2 = 2.45 * k * (1 - 0.71 * p), 3.76 * k * (1 - 1.83 * p)
        else:
            w1, w2 = min(0.77 * k * (2.93 - p), 1.49 * k), max(1.12 * k * (2.33 - p), 1.49 * k)
        v1 = (a1, b1, c1, 0.5 * a1, 0.75 * b1, b1)
        v2 = (a2, b2, c2, 0.5 * a2, 0.75 * b2, b2)
        vals, line = _lines(v1, v2, _t(bt, f_lo * k, f_hi * k), _t(hw, w1, w2))
        line = (f"in compression, PG/Pye {p:.3g} {line}: {'b/t' if s.kind == 'Box' else 'bf/2tf'} {bt:.3g}, h/tw "
                f"{hw:.3g}, L/ry {Lr:.3g}")
        if vals[0] <= 0.0:
            raise SteelRefused("a = 0: elastic for flexure (41-17 Table 9-7.1 note b)")
    return tuple(vals), line


def column_17(s: ISection, Fye: float, L: float, PG: float, axis: str = "33", stiffeners: int = 0):
    """(My, params rad, row) of a column by 41-17 (Table 9-7.1 with Errata 1, Eq. 9-2, 9-5, 9-7); PG
    compression + (N).  A box: note a (b/t, 0.55 and 1.12 for 0.30 and 0.38), seen about the axis bent."""
    if s.kind == "Box" and axis == "22":
        s, axis = s.turned(), "33"
    f_lo, f_hi = (0.55, 1.12) if s.kind == "Box" else (0.30, 0.38)
    Z, I = (s.Z33, s.I33) if axis == "33" else (s.Z22, s.I22)
    Pye = s.A * Fye
    p = abs(PG) / Pye
    Mpe = Z * Fye
    Mpce = Mpe * (1 - p / 2) if p < 0.2 else 9.0 / 8.0 * Mpe * (1 - p)
    if PG > 0 and p > 0.6:
        raise SteelRefused(f"PG/Pye {p:.3g} > 0.6: elastic for flexure (41-17 Table 9-7.1 note b)")
    eta = _eta(s, L, axis)
    tau = 1.0 if p <= 0.5 else 4 * p * (1 - p)
    thy = Mpce * L * (1 + eta) / (6 * tau * s.E * I)
    short = _link(s, Fye, L, Mpce, p, axis, lambda th: _column_vals(s, Fye, L, PG, p, th)[0], stiffeners)
    if short is not None:
        return short
    vals, line = _column_vals(s, Fye, L, PG, p, thy)
    return Mpce, tuple(vals), (f"41-17 Table 9-7.1 columns {line}; thy {thy:.4g} rad (Eq. 9-2, tau_b {tau:.3g}, "
                               f"eta {eta:.3g}), Mpce {Mpce / 1e3:.1f} kN m (Eq. 9-7)")


def flexure_at(std: str, s: ISection, Fye: float, P: float, axis: str = "33") -> Tuple[float, str]:
    """(22 Dec 2026) (M N m, words): the expected flexural strength at the axial force P (compression +, N) of a column too
    loaded for the table's rotations: 41-13 Eq. 9-4, 41-17 Eq. 9-7; at least 0."""
    if s.kind == "Box" and axis == "22":
        s, axis = s.turned(), "33"
    Mpe = (s.Z33 if axis == "33" else s.Z22) * Fye
    p = min(abs(P) / (s.A * Fye), 1.0)
    if std == "ASCE 41-13":
        return min(1.18 * Mpe * (1 - p), Mpe), "1.18 Z Fye (1 - P/Pye) <= Z Fye (Eq. 9-4)"
    return (Mpe * (1 - p / 2) if p < 0.2 else 9.0 / 8.0 * Mpe * (1 - p)), "Mpce (Eq. 9-7)"


# ------------------------------------------------------------------ shear (the Performance Check)
def _cv2(h_t: float, kv: float, E: float, Fy: float) -> float:
    """Cv2 of AISC 360-16 G2.2 (G2-9 to G2-11)."""
    r = math.sqrt(kv * E / Fy)
    if h_t <= 1.10 * r:
        return 1.0
    if h_t <= 1.37 * r:
        return 1.10 * r / h_t
    return 1.51 * kv * E / (h_t ** 2 * Fy)


def shear_strength(std: str, s: ISection, Fye: float, dof: str) -> Tuple[float, str]:
    """(V capacity N, how) of a steel member end for the shear with the hinge's DOF (M3: V2 along the web,
    M2: V3) - ASCE 41-13 Eq. 9-7 (I web, h/tw <= 418/sqrt(Fy ksi)); ASCE 41-17 9.4.2.3.2 by AISC 360-16
    Chapter G with Fye for Fy: G2.1(b) (I, kv 5.34, Cv1), G6 (I minor axis, each flange, kv 1.2, Cv2 with
    bf/2tf), G4 (box: Aw = 2 h t, kv 5, Cv2).  Others: SteelRefused."""
    major = dof == "M3"
    if std == "ASCE 41-13":
        if s.kind != "I" or not major:
            raise SteelRefused("ASCE 41-13 gives the shear of an I section's web only (Eq. 9-7)")
        lim = 418 / math.sqrt(s.fy / KSI)
        if s.lam_w > lim:
            raise SteelRefused(f"h/tw {s.lam_w:.3g} > 418/sqrt(Fy) {lim:.3g}: VCE by AISC 341 (not in the set read)")
        V = 0.6 * Fye * s.d * s.tw
        return V, f"ASCE 41-13 Eq. 9-7: 0.6 Fye d tw (h/tw {s.lam_w:.3g} <= {lim:.3g})"
    if std != "ASCE 41-17":
        raise SteelRefused(f"{std}: no steel shear strength")
    E = s.E
    if s.kind == "Box":
        t = s if major else s.turned()
        h, tw = t.h, t.tw
        cv = _cv2(h / tw, 5.0, E, Fye)
        V = 0.6 * Fye * 2 * h * tw * cv
        return V, f"AISC 360-16 G4 (Fye): 0.6 Fye 2ht Cv2, h/t {h / tw:.3g}, Cv2 {cv:.3g}"
    if major:
        r = math.sqrt(5.34 * E / Fye)
        cv = 1.0 if s.lam_w <= 1.10 * r else 1.10 * r / s.lam_w
        V = 0.6 * Fye * s.d * s.tw * cv
        return V, f"AISC 360-16 G2.1(b) (Fye): 0.6 Fye d tw Cv1, h/tw {s.lam_w:.3g}, Cv1 {cv:.3g}"
    cv = _cv2(s.bf / (2 * s.tf), 1.2, E, Fye)
    V = 2 * 0.6 * Fye * s.bf * s.tf * cv
    return V, f"AISC 360-16 G6 (Fye): 2 flanges x 0.6 Fye bf tf Cv2, Cv2 {cv:.3g}"


# ------------------------------------------------------------------ braces (axial P hinges)
# ASCE 41-13 Table 9-7 (Steel-Ch09.pdf p. 12) and ASCE 41-17 Table 9-8 (p. 168), read 22 Dec 2026 and again
# for every row 23 Dec 2026: the same rows and numbers in the two editions, transcribed apart.  (a, b, c, IO,
# LS, CP), a b IO LS CP in multiples of Delta_c (compression), Delta_T (tension) or Delta_y (BRB).
# Compression rows: "W" 1. W, I, 2L in-plane, 2C in-plane; "2Lout" 2. 2L out-of-plane, 2C out-of-plane;
# "HSS" 3. HSS, pipes, tubes; "SA" 4. single angle (slender only - no stocky row).  Tension rows: W, 2L,
# HSS, Pipe, single angle (no 2C row).
_B13 = {
    "slender": {"W": (0.5, 10, 0.3, 0.5, 8, 10), "2Lout": (0.5, 9, 0.3, 0.5, 7, 9), "HSS": (0.5, 9, 0.3, 0.5, 7, 9),
                "SA": (0.5, 12, 0.3, 0.5, 9, 12)},
    "stocky": {"W": (1, 8, 0.5, 0.5, 7, 8), "2Lout": (1, 7, 0.5, 0.5, 6, 7), "HSS": (1, 7, 0.5, 0.5, 6, 7)},
    "tension": {"W": (10, 13, 0.6, 0.5, 10, 13), "2L": (9, 12, 0.6, 0.5, 9, 12), "HSS": (9, 11, 0.6, 0.5, 8, 11),
                "Pipe": (8, 9, 0.6, 0.5, 7, 9), "SA": (10, 11, 0.6, 0.5, 8, 10)},
    "brb": (13.3, 13.3, 1.0, 3.0, 10, 13.3),
}
_B17 = {
    "slender": {"W": (0.5, 10, 0.3, 0.5, 8, 10), "2Lout": (0.5, 9, 0.3, 0.5, 7, 9), "HSS": (0.5, 9, 0.3, 0.5, 7, 9),
                "SA": (0.5, 12, 0.3, 0.5, 9, 12)},
    "stocky": {"W": (1, 8, 0.5, 0.5, 7, 8), "2Lout": (1, 7, 0.5, 0.5, 6, 7), "HSS": (1, 7, 0.5, 0.5, 6, 7)},
    "tension": {"W": (10, 13, 0.6, 0.5, 10, 13), "2L": (9, 12, 0.6, 0.5, 9, 12), "HSS": (9, 11, 0.6, 0.5, 8, 11),
                "Pipe": (8, 9, 0.6, 0.5, 7, 9), "SA": (10, 11, 0.6, 0.5, 8, 10)},
    "brb": (13.3, 13.3, 1.0, 3.0, 10, 13.3),
}
BRACE_TABLES = {"ASCE 41-13": "Table 9-7 (AISC 341-10, AISC 360-10)", "ASCE 41-17": "Table 9-8 (AISC 341-16, AISC 360-16)"}
_ROW_TEXT = {"W": "W, I", "2Lin": "2L in-plane", "2Lout": "2L out-of-plane", "HSS": "HSS, pipes, tubes",
             "SA": "single angle", "2Cin": "2C in-plane", "2Cout": "2C out-of-plane"}


def _as_axial(s: ISection):
    """An ISection as a steel_axial.AxialSection (its elements for Chapter E and note d)."""
    from .steel_axial import AxialSection, Element
    if s.kind == "Box":
        els = [Element("flange", s.b, s.tf, 2, 6, True, "b", "hss"), Element("web", s.h, s.tw, 2, 6, True, "b", "hss")]
    else:
        els = [Element("flange", s.bf / 2, s.tf, 4, 1, False, "c", "flange"),
               Element("web", s.h, s.tw, 1, 5, True, "a", "web")]
    return AxialSection(s.kind, s.A, s.I33, s.I22, 0.0, s.E, s.fy, els)


def pn_e3(s: ISection, Fy: float, KL: float, std: str = "ASCE 41-17") -> Tuple[float, float]:
    """(Pn N, KL/r) of an I or box by AISC 360 Chapter E (the edition of the standard: 360-10 for 41-13,
    360-16 for 41-17), phi 1, both axes; slender elements by E7 (23 Dec 2026; refused before)."""
    from .steel_axial import AISC_OF, AxialRefused, pn
    try:
        d = pn(AISC_OF.get(std, "AISC 360-16"), _as_axial(s), Fy, KL)
    except AxialRefused as exc:
        raise SteelRefused(str(exc)) from exc
    return d["Pn"], d["klr"]


def compact_factor(std: str, s, Ry: float = 1.0) -> Tuple[float, str]:
    """Note d of the brace rows (steel_axial.compactness, AISC 341 Table D1.1 of the standard's edition)."""
    from .steel_axial import AxialSection, compactness
    return compactness(std, s if isinstance(s, AxialSection) else _as_axial(s), Ry)


def brace(std: str, s, L: float, KL: float, Fye: float, f26: bool = True, tension_only: bool = False,
          Ry: float = 1.0, *, a: float = 0.0, connectors: str = "welded", angle_leg: str = "long",
          inplane: str = "3", stitches_ok: bool = True):
    """The axial hinge of a steel brace (not of an EBF) by ASCE 41-13 Table 9-7 / 41-17 Table 9-8: {Pt, Pc (N,
    expected tensile yield Ag Fye and buckling PCE by AISC 360 Chapter E of the edition, steel_axial), t
    (tension a, b, c, IO, LS, CP in m), c (compression), row}.  Delta_T = Pt L/(E A), Delta_c = Pc L/(E A)
    (elastic, the frame's length and area).  ``s``: an ISection or a steel_axial.AxialSection (I, box, pipe,
    single angle, double angle).  The row: W, I and 2L in-plane / 2L out-of-plane (by the governing mode's
    plane: ``inplane`` the local axis bent by buckling in the frame's plane) / HSS, pipes / single angle
    (slender only: the table has no stocky row - refused when not slender).  KL/r >= 4.2 sqrt(E/Fy)
    slender, <= 2.1 sqrt(E/Fy) stocky, between: interpolated after the modifiers; modifiers: compactness
    (note d, on the stocky row), F2.6 connections (b: x 0.8 the acceptance criteria in compression; g: x 0.8
    except IO in tension), stitches of 2L not to AISC 341 F2.5b (c: a, b and the acceptance criteria x 0.5,
    in compression), tension-only bracing (f: acceptance / 2).  ``a``, ``connectors``: the 2L's stitch
    spacing and kind for E6; ``angle_leg``: the single angle's connected leg ("long" / "short") for E5.  A
    double channel: its PCE is computed (E4 with Cw) but the table has no 2C tension row - refused."""
    from .steel_axial import AISC_OF, AxialRefused, AxialSection, pn
    if std not in BRACE_TABLES:
        raise SteelRefused(f"{std}: no brace table here")
    T = _B13 if std == "ASCE 41-13" else _B17
    ax = s if isinstance(s, AxialSection) else _as_axial(s)
    E = ax.E
    Pt = ax.A * Fye
    try:
        d = pn(AISC_OF[std], ax, Fye, KL, a=a, connectors=connectors, angle_leg=angle_leg, inplane=inplane)
    except AxialRefused as exc:
        raise SteelRefused(str(exc)) from exc
    Pc, klr = d["Pn"], d["klr"]
    EA_L = E * ax.A / L
    dT, dc = Pt / EA_L, Pc / EA_L
    notes = [d["how"]]
    kfy = math.sqrt(E / ax.fy)
    lo, hi = 2.1 * kfy, 4.2 * kfy
    t = 0.0 if klr <= lo else 1.0 if klr >= hi else (klr - lo) / (hi - lo)
    tname = BRACE_TABLES[std].split(' (')[0]
    missing = []  # (side, why) - a row the table does not have (Unsupported: nothing guessed)
    if ax.kind in ("Box", "Pipe"):
        crow, trow = "HSS", "HSS" if ax.kind == "Box" else "Pipe"
    elif ax.kind == "Angle":
        crow, trow = "SA", "SA"
        if t < 1.0:
            crow = None
            missing.append(("c", f"single angle KL/r {klr:.3g} < 4.2 sqrt(E/Fy) {hi:.3g}: {std} {tname} gives single "
                                  "angles a slender row only"))
    elif ax.kind == "2L":
        crow, trow = ("2Lin" if d["plane"] == "in" else "2Lout"), "2L"
    elif ax.kind == "2C":
        crow, trow = ("2Cin" if d["plane"] == "in" else "2Cout"), None
        missing.append(("t", f"double channel: {std} {tname} has 2C rows in compression only, none in tension"))
    else:
        crow, trow = "W", "W"
    cvals = tvals = None
    if crow is not None:
        try:
            cf, cnote = compact_factor(std, ax, Ry)
        except AxialRefused as exc:
            missing.append(("c", str(exc)))
            crow = None
    if crow is not None:
        key = {"2Lin": "W", "2Cin": "W", "2Cout": "2Lout"}.get(crow, crow)
        sl = list(T["slender"][key])
        st = list(T["stocky"][key]) if key in T["stocky"] else list(sl)
        notes.append(cnote)
        for i in (3, 4, 5):
            st[i] *= cf
        if not f26:
            for v in (sl, st):
                for i in (3, 4, 5):
                    v[i] *= 0.8
            notes.append("connections not to AISC 341 F2.6: compression acceptance x 0.8 (note b)")
        if ax.kind in ("2L", "2C") and not stitches_ok:
            for v in (sl, st):
                for i in (0, 1, 3, 4, 5):
                    v[i] *= 0.5
            notes.append("stitches not to AISC 341 F2.5b: a, b and the acceptance criteria x 0.5 (note c)")
        comp = [x + t * (y - x) for x, y in zip(st, sl)]
        cvals = tuple(x * dc if i != 2 else x for i, x in enumerate(comp))
    if trow is not None:
        ten = list(T["tension"][trow])
        if not f26:
            for i in (4, 5):
                ten[i] *= 0.8
            notes.append("connections not to AISC 341 F2.6: tension acceptance x 0.8 except IO (note g)")
        if tension_only:  # (note f is on the tension rows)
            for i in (3, 4, 5):
                ten[i] /= 2.0
            notes.append("tension-only bracing: tension acceptance / 2 (note f)")
        tvals = tuple(x * dT if i != 2 else x for i, x in enumerate(ten))
    rowc = _ROW_TEXT[crow] if crow else "compression: no row"
    rowt = trow if trow else "no row"
    row = (f"{std} {tname} braces ({rowc}; tension {rowt}): KL/r {klr:.3g} "
           f"({'slender' if t >= 1 else 'stocky' if t <= 0 else f'between, {t:.2f} of the way to slender'}); "
           f"PCE {Pc / 1e3:.1f} kN ({AISC_OF[std]} Chapter E, Fye), Pye {Pt / 1e3:.1f} kN; Delta_c {dc:.4g} m, "
           f"Delta_T {dT:.4g} m")
    if missing:
        why = "; ".join(w for _s, w in missing)
        raise SteelRowMissing(
            f"{why} - Unsupported (computed: PCE {Pc / 1e3:.1f} kN, Pye {Pt / 1e3:.1f} kN; Assign User Values to make "
            "the hinge)",
            {"Pt": Pt, "Pc": Pc, "dT": dT, "dc": dc, "t": tvals, "c": cvals, "missing": [m for m, _w in missing],
             "why": why, "row": row, "notes": notes, "standard": std, "tension_only": tension_only})
    return {"Pt": Pt, "Pc": Pc, "t": tvals, "c": cvals, "row": row, "notes": notes}


def brb(std: str, A_core: float, Fy: float, Ry: float, beta: float, omega: float, L: float, EA: float,
        tested: bool):
    """The axial hinge of a buckling-restrained brace by ASCE 41-13 Table 9-7 / 41-17 Table 9-8 and 9.5.4.3.2-3:
    QCE = A_core Fye with Fye = Fy Ry (AISC 341); B at QCE, C at omega QCE (tension) and beta omega QCE
    (compression), beta and omega from qualification tests (given); Delta_y = QCE / (EA / L) of the modelled
    brace; note j: without testing per 9.5.4.4.3 a, b, IO, LS, CP x 0.7; note i: the core strain at most 2.5 %
    (a, b, LS, CP capped at 0.025 L - Delta_y).  {Q, beta, omega, vals (m), row}."""
    if std not in BRACE_TABLES:
        raise SteelRefused(f"{std}: no BRB row here")
    if not (beta > 0 and omega > 0):
        raise SteelRefused("BRB: beta and omega from qualification tests (AISC 341 K3) are needed")
    T = _B13 if std == "ASCE 41-13" else _B17
    Q = A_core * Fy * Ry
    dy = Q * L / EA
    v = list(T["brb"])
    if not tested:
        for i in (0, 1, 3, 4, 5):
            v[i] *= 0.7
    vals = [x * dy if i != 2 else x for i, x in enumerate(v)]
    cap = 0.025 * L - dy
    notes = []
    if any(vals[i] > cap for i in (0, 1, 4, 5)):
        for i in (0, 1, 3, 4, 5):
            vals[i] = min(vals[i], max(cap, 0.0))
        notes.append(f"note i: core strain 2.5 % -> plastic deformation at most {cap:.4g} m")
    row = (f"{std} {BRACE_TABLES[std].split(' (')[0]} BRB: QCE {Q / 1e3:.1f} kN (core {A_core * 1e6:.0f} mm2 x Fy "
           f"x Ry {Ry:g}), beta {beta:g}, omega {omega:g}, Delta_y {dy:.4g} m"
           + ("" if tested else "; not tested to 9.5.4.4.3: x 0.7 (note j)"))
    return {"Q": Q, "beta": beta, "omega": omega, "vals": tuple(vals), "row": row, "notes": notes}
