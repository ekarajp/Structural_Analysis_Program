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
* ANSI/AISC 360-10 (p. 72, 89-90): Table B4.1a cases 1 and 5 (rolled I: bf/2tf <= 0.56 sqrt(E/Fy), h/tw <=
  1.49 sqrt(E/Fy) nonslender); E3: Fe = pi^2 E / (KL/r)^2, Fcr = 0.658^(Fy/Fe) Fy when Fy/Fe <= 2.25 else
  0.877 Fe, Pn = Fcr Ag.  A slender element (E7) is not done: refused.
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
    shorter than 2.6 MCE/VCE (VCE of Eq. 9-34: 0.6 Fye As, x sqrt(1 - p^2) for p > 0.2) is refused
    (Eq. 9-33, shear yielding, not done).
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
from typing import Optional, Tuple

KSI = 6.894757e6  # Pa in 1 ksi
EDITIONS = ("ASCE 41-13", "ASCE 41-17")
TABLES = {"ASCE 41-13": "Table 9-6", "ASCE 41-17": "Table 9-7.1"}


class SteelRefused(ValueError):
    """A member the tables (or what is done of them) do not cover, with why."""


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
    major (3) axes (m).  Refused for a slender element (B4.1a, E7 not done)."""
    E, Fy = s.E, s.fy
    if s.kind == "Box":  # B4.1a case 6: walls of rectangular HSS and boxes
        lf = lw = 1.40 * math.sqrt(E / Fy)
    else:
        lf, lw = 0.56 * math.sqrt(E / Fy), 1.49 * math.sqrt(E / Fy)
    if s.lam_f > lf or s.lam_w > lw:
        raise SteelRefused(f"slender in compression (AISC 360-10 Table B4.1a: flange {s.lam_f:.3g} vs {lf:.3g}, "
                           f"h/tw {s.lam_w:.3g} vs {lw:.3g}); E7 not done")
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
    thy = Z * Fye * L / (6 * s.E * I)
    k = math.sqrt(Fye / KSI)
    v1 = (9, 11, 0.6, 1, 9, 11)
    v2 = (4, 6, 0.2, 0.25, 3, 4)
    tf, tw = _t(s.lam_f * k, 52, 65), _t(s.lam_w * k, 418, 640)
    v, line = _lines(v1, v2, tf, tw)
    vals = tuple(x * thy if i != 2 else x for i, x in enumerate(v))
    return My, vals, (f"41-13 Table 9-6 beams {line}: bf/2tf {s.lam_f:.3g}, h/tw {s.lam_w:.3g} "
                      f"(x sqrt(Fye ksi) {s.lam_f * k:.3g}, {s.lam_w * k:.3g}); thy {thy:.4g} rad (Eq. 9-1)")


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


def _short(s: ISection, Fye: float, L: float, Mce: float, p: float, axis: str):
    """41-17 9.4.2.2.2: refused when L < 2.6 MCE/VCE (VCE of Eq. 9-34, major axis)."""
    if axis != "33":
        return
    As = (2 if s.kind == "Box" else 1) * (s.d - 2 * s.tf) * s.tw
    V = 0.6 * Fye * As * (1.0 if p <= 0.2 else math.sqrt(max(1 - p * p, 0.0)))
    if V > 0 and L < 2.6 * Mce / V:
        raise SteelRefused(f"L {L:.3g} m < 2.6 MCE/VCE {2.6 * Mce / V:.3g} m: shear yielding (Eq. 9-33) not done")


def beam_17(s: ISection, Fye: float, L: float, axis: str = "33"):
    """(My, params rad, row) of a beam by 41-17 (Table 9-7.1 with Errata 1, Eq. 9-1, 9-6)."""
    if s.kind == "Box":
        raise SteelRefused("a box (rectangular HSS) beam: the tables give HSS for columns only (their note a)")
    Z, I = (s.Z33, s.I33) if axis == "33" else (s.Z22, s.I22)
    Mpe = Z * Fye
    _short(s, Fye, L, Mpe, 0.0, axis)
    eta = _eta(s, L, axis)
    thy = Mpe * L * (1 + eta) / (6 * s.E * I)
    k = math.sqrt(s.E / Fye)
    a1, b1, a2, b2 = 9 * thy, 11 * thy, 4 * thy, 6 * thy
    v1 = (a1, b1, 0.6, 0.25 * a1, a1, b1)
    v2 = (a2, b2, 0.2, 0.25 * a2, 0.75 * a2, a2)
    tf, tw = _t(s.lam_f, 0.30 * k, 0.38 * k), _t(s.lam_w, 2.45 * k, 3.76 * k)
    vals, line = _lines(v1, v2, tf, tw)
    return Mpe, vals, (f"41-17 Table 9-7.1 beams {line}: bf/2tf {s.lam_f:.3g}, h/tw {s.lam_w:.3g}, sqrt(E/Fye) "
                       f"{k:.4g}; thy {thy:.4g} rad (Eq. 9-1, eta {eta:.3g})")


def column_17(s: ISection, Fye: float, L: float, PG: float, axis: str = "33"):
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
    _short(s, Fye, L, Mpce, p, axis)
    eta = _eta(s, L, axis)
    tau = 1.0 if p <= 0.5 else 4 * p * (1 - p)
    thy = Mpce * L * (1 + eta) / (6 * tau * s.E * I)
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
    return Mpce, tuple(vals), (f"41-17 Table 9-7.1 columns {line}; thy {thy:.4g} rad (Eq. 9-2, tau_b {tau:.3g}, "
                               f"eta {eta:.3g}), Mpce {Mpce / 1e3:.1f} kN m (Eq. 9-7)")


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
# ASCE 41-13 Table 9-7 (Steel-Ch09.pdf p. 12) and ASCE 41-17 Table 9-8 (p. 168), read 22 Dec 2026: the same
# rows and numbers in the two editions, transcribed apart.  (a, b, c, IO, LS, CP), a b IO LS CP in
# multiples of Delta_c (compression), Delta_T (tension) or Delta_y (BRB).
_B13 = {
    "slender": {"I": (0.5, 10, 0.3, 0.5, 8, 10), "HSS": (0.5, 9, 0.3, 0.5, 7, 9)},
    "stocky": {"I": (1, 8, 0.5, 0.5, 7, 8), "HSS": (1, 7, 0.5, 0.5, 6, 7)},
    "tension": {"I": (10, 13, 0.6, 0.5, 10, 13), "HSS": (9, 11, 0.6, 0.5, 8, 11)},
    "brb": (13.3, 13.3, 1.0, 3.0, 10, 13.3),
}
_B17 = {
    "slender": {"I": (0.5, 10, 0.3, 0.5, 8, 10), "HSS": (0.5, 9, 0.3, 0.5, 7, 9)},
    "stocky": {"I": (1, 8, 0.5, 0.5, 7, 8), "HSS": (1, 7, 0.5, 0.5, 6, 7)},
    "tension": {"I": (10, 13, 0.6, 0.5, 10, 13), "HSS": (9, 11, 0.6, 0.5, 8, 11)},
    "brb": (13.3, 13.3, 1.0, 3.0, 10, 13.3),
}
BRACE_TABLES = {"ASCE 41-13": "Table 9-7 (AISC 341-10, AISC 360-10)", "ASCE 41-17": "Table 9-8 (AISC 341-16, AISC 360-16)"}


def pn_e3(s: ISection, Fy: float, KL: float) -> Tuple[float, float]:
    """(Pn N, KL/r) by AISC 360 E3 (360-10 and 360-16 alike: Fe = pi^2 E/(KL/r)^2; Fcr = 0.658^(Fy/Fe) Fy when
    Fy/Fe <= 2.25, else 0.877 Fe), phi 1, both axes, the lower; refused when an element is slender (Table
    B4.1a cases 1, 5, 6 with this Fy; E7 not done)."""
    E = s.E
    if s.kind == "Box":
        lf = lw = 1.40 * math.sqrt(E / Fy)
    else:
        lf, lw = 0.56 * math.sqrt(E / Fy), 1.49 * math.sqrt(E / Fy)
    if s.lam_f > lf or s.lam_w > lw:
        raise SteelRefused(f"slender in compression (Table B4.1a: {s.lam_f:.3g} vs {lf:.3g}, h/t {s.lam_w:.3g} vs "
                           f"{lw:.3g}); E7 not done")
    out = []
    for r in (s.ry, s.rx):
        Fe = math.pi ** 2 * E / (KL / r) ** 2
        Fcr = 0.658 ** (Fy / Fe) * Fy if Fy / Fe <= 2.25 else 0.877 * Fe
        out.append((Fcr * s.A, KL / r))
    return min(out)


def compact_factor(std: str, s: ISection, Ry: float = 1.0) -> Tuple[float, str]:
    """Note d of the brace rows: 1.0 for a seismically compact (highly ductile, AISC 341 Table D1.1) section,
    0.5 for one noncompact by AISC 360 Table B4.1, linear between - the lower of the elements.  D1.1 of
    AISC 341-10 (p. 58: I flanges b/t 0.30, I webs as braces 1.49, rectangular HSS walls 0.55 x sqrt(E/Fy)) for
    41-13; of AISC 341-16 (p. 62-63: 0.32, 1.57, 0.65 x sqrt(E/(Ry Fy))) for 41-17; B4.1a (0.56, 1.49, 1.40 x
    sqrt(E/Fy)).  Fy the specified (the material's)."""
    E, Fy = s.E, s.fy
    if std == "ASCE 41-13":
        k = math.sqrt(E / Fy)
        hd = (0.55 * k, 0.55 * k) if s.kind == "Box" else (0.30 * k, 1.49 * k)
    else:
        k = math.sqrt(E / (Ry * Fy))
        hd = (0.65 * k, 0.65 * k) if s.kind == "Box" else (0.32 * k, 1.57 * k)
    kk = math.sqrt(E / Fy)
    r = (1.40 * kk, 1.40 * kk) if s.kind == "Box" else (0.56 * kk, 1.49 * kk)
    lam_f = s.lam_f if s.kind == "Box" else s.bf / (2 * s.tf)  # (D1.1 / B4.1: b = bf/2 for I flanges)
    fs = []
    for lam, lo, hi in ((lam_f, hd[0], r[0]), (s.lam_w, hd[1], r[1])):
        if lam <= lo:
            fs.append(1.0)
        elif lam >= hi or hi <= lo:
            fs.append(0.5)
        else:
            fs.append(1.0 - 0.5 * (lam - lo) / (hi - lo))
    f = min(fs)
    return f, (f"note d: compactness factor {f:.3g} (D1.1 highly ductile {hd[0]:.3g}/{hd[1]:.3g}, B4.1 {r[0]:.3g}/"
               f"{r[1]:.3g}; flange {lam_f:.3g}, web {s.lam_w:.3g})")


def brace(std: str, s: ISection, L: float, KL: float, Fye: float, f26: bool = True, tension_only: bool = False,
          Ry: float = 1.0):
    """The axial hinge of a steel brace (not of an EBF) by ASCE 41-13 Table 9-7 / 41-17 Table 9-8: {Pt, Pc (N,
    expected tensile yield Ag Fye and buckling PCE), t (tension a, b, c, IO, LS, CP in m), c (compression),
    row}.  Delta_T = Pt L/(E A), Delta_c = Pc L/(E A) (elastic, the frame's length and area).  KL/r >= 4.2
    sqrt(E/Fy) slender, <= 2.1 sqrt(E/Fy) stocky, between: interpolated after the modifiers; modifiers:
    compactness (note d, on the stocky row), F2.6 connections (b: x 0.8 the acceptance criteria in
    compression; g: x 0.8 except IO in tension), tension-only bracing (f: acceptance / 2).  Pipes, angles,
    double angles and channels are not done (refused)."""
    if std not in BRACE_TABLES:
        raise SteelRefused(f"{std}: no brace table here")
    T = _B13 if std == "ASCE 41-13" else _B17
    kind = "HSS" if s.kind == "Box" else "I"
    E = s.E
    Pt = s.A * Fye
    Pc, klr = pn_e3(s, Fye, KL)
    EA_L = E * s.A / L
    dT, dc = Pt / EA_L, Pc / EA_L
    notes = []
    # compression: modifiers then the slender / stocky interpolation (Fy specified in the limits)
    kfy = math.sqrt(E / s.fy)
    lo, hi = 2.1 * kfy, 4.2 * kfy
    sl = list(T["slender"][kind])
    st = list(T["stocky"][kind])
    cf, cnote = compact_factor(std, s, Ry)
    notes.append(cnote)
    for i in (3, 4, 5):
        st[i] *= cf
    if not f26:
        for v in (sl, st):
            for i in (3, 4, 5):
                v[i] *= 0.8
        notes.append("connections not to AISC 341 F2.6: compression acceptance x 0.8 (note b), tension x 0.8 "
                     "except IO (note g)")
    t = 0.0 if klr <= lo else 1.0 if klr >= hi else (klr - lo) / (hi - lo)
    comp = [x + t * (y - x) for x, y in zip(st, sl)]
    ten = list(T["tension"][kind])
    if not f26:
        for i in (4, 5):
            ten[i] *= 0.8
    if tension_only:  # (note f is on the tension rows)
        for i in (3, 4, 5):
            ten[i] /= 2.0
        notes.append("tension-only bracing: tension acceptance / 2 (note f)")
    cvals = tuple(x * dc if i != 2 else x for i, x in enumerate(comp))
    tvals = tuple(x * dT if i != 2 else x for i, x in enumerate(ten))
    row = (f"{std} {BRACE_TABLES[std].split(' (')[0]} braces ({'HSS' if kind == 'HSS' else 'W, I'}): KL/r {klr:.3g} "
           f"({'slender' if t >= 1 else 'stocky' if t <= 0 else f'between, {t:.2f} of the way to slender'}); "
           f"PCE {Pc / 1e3:.1f} kN (AISC 360 E3, Fye), Pye {Pt / 1e3:.1f} kN; Delta_c {dc:.4g} m, Delta_T {dT:.4g} m")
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
