"""Axial (compression) strength of steel braces by AISC 360-10 or AISC 360-16 Chapter E, each edition with
its own equations (never mixed), for ASCE 41-13 (which cites 360-10 and 341-10) and ASCE 41-17 (360-16
and 341-16) - 23 Dec 2026, read from the standards set Claude-Hinge-20261222, page images checked:

* AISC 360-16 (pp. 16.1-17, 16.1-35 to 16.1-43; its errata of March 2017 change nothing here):
  Table B4.1a cases 1, 3, 5, 6, 9; E3 (Fe = pi^2 E/(Lc/r)^2, Fcr = 0.658^(Fy/Fe) Fy when Fy/Fe <= 2.25,
  else 0.877 Fe); E4 (b) Eq. E4-3 with E4-6, E4-7 to E4-9 and its user note (double angles: the Cw term
  left out, xo = 0), G = 77 200 MPa; E5 (a) Eq. E5-1, E5-2 and (a)(2), requirements (4), (5), flexural-
  torsional buckling only when b/t > 0.71 sqrt(E/Fy); E6.1 Eq. E6-1, E6-2 (Ki 0.50 angles back-to-back);
  E7 Eq. E7-1 to E7-7 and Table E7.1 (c1 0.18 / 0.20 / 0.22).
* AISC 360-10 (pp. 16.1-16, 16.1-33 to 16.1-43): the same Table B4.1a cases; E3; E4 (a) Eq. E4-2, E4-3 for
  double angles ((KL/r)m of E6 for Fcry), its user note; E5 (a) Eq. E5-1, E5-2 (<= 200), E4 for single
  angles with b/t > 20; E6 (the same as 360-16); E7 with Q = Qs Qa: Eq. E7-2 to E7-6 (Qs (a)), E7-10 to
  E7-12 (single angles), E7-16, E7-17 (f = Fcr with Q = 1), E7-18 (rectangular HSS walls, f = Pn/Ae by
  iteration), E7-19 (round HSS).
* AISC 341-10 / 341-16 Table D1.1 (pp. 9.1-12, 13 / 9.1-14 to 16): highly ductile limits for note d of
  ASCE 41's brace rows - legs of angles, flanges of I and channels 0.30 sqrt(E/Fy) / 0.32 sqrt(E/(Ry Fy)),
  webs of I braces 1.49 sqrt(E/Fy) / 1.57 sqrt(E/(Ry Fy)), walls of rectangular HSS braces 0.55 sqrt(E/Fy)
  / 0.65 sqrt(E/(Ry Fy)), walls of round HSS 0.038 E/Fy / 0.053 E/(Ry Fy).

* (23 Dec 2026, second part) E4 (b)/(c) of 360-16 and E4 (b)(i)-(iii) of 360-10 for single angles (Eq. E4-4 /
  E4-6, the cubic, on principal axes) and double channels (Eq. E4-2 / E4-4, doubly symmetric); E6.1 with
  Ki 0.75 for channels back-to-back; E6.2 (a) of each edition (a/ri <= 3/4 of the built-up member's
  governing slenderness, else refused); 360-10 E7 for double angles with slender legs (Fe by E4-5, Qs by
  E7.1 (a) for the case-1 legs and (c) for the case-3 legs, the smaller - its user note).

Shapes: I, box (rectangular HSS), pipe (round HSS), single angle, double angle, double channel.  The program's own
readings (said in the notes): Lc = K L about every axis and for torsion; I, box and pipe sections take
flexural buckling only (a doubly symmetric member whose torsional unbraced length is not longer than its
lateral one, E4 first paragraph); element widths from the section's dimensions (B4.1b: I flanges bf/2,
web d - 2tf - 2r; box walls less two thicknesses and two inside radii; angle legs their full width);
a single angle loaded through one leg as an individual member (E5 (a)); a double angle with a gap between
its backs counts as "with separators" (B4.1a case 3), with no gap its outstanding legs as "pairs of
angles connected with continuous contact" (case 1) and its backs each taken alone (case 3); the shear
centre of a double angle at the mid-thickness of its outstanding legs on the symmetry axis.

Section constants AISC 360 leaves to the engineer (E4: "Cw = warping constant"; computed here by thin-walled
theory on the plates' mid-lines, fillets left out, and checked in the tests by a separate finite-element
solution of the Saint-Venant warping problem):
* single angle: shear centre at the legs' mid-line intersection; Cw = (tv^3 bv'^3 + th^3 bh'^3)/36, b' the
  leg's mid-line length from that point;
* double channel back to back (gap g): the two channels twist together about the section's centre (they
  are stitched - the same reading E6 makes for buckling as a unit); with h = d - tf, e = g/2 + tw/2 and
  bf' = bf - tw/2: Cw = e^2 tw h^3/6 + h^2 tf (e^2 bf' - e bf'^2 + bf'^3/3) (e = 0: Iy h^2/4 of an I).
Not done (refused, saying why): a single channel (ASCE 41 has no row), a double channel's tension row and
a single angle's stocky row (not in ASCE 41 Table 9-7 / 9-8 - Unsupported, nothing guessed)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

G_AISC = 77200e6  # Pa (AISC 360-10 / 360-16 E4: G = 77 200 MPa)
AISC_OF = {"ASCE 41-13": "AISC 360-10", "ASCE 41-17": "AISC 360-16"}


class AxialRefused(ValueError):
    """A section or case Chapter E (or what is done of it) does not cover, with why."""


@dataclass
class Element:
    """A plate element of the section in axial compression: width b, thickness t, how many, its Table
    B4.1a case (1, 3, 5, 6, 9), stiffened or not, its Table E7.1 row (a, b, c) and the D1.1 row ('flange',
    'web', 'hss', 'pipe')."""
    name: str
    b: float
    t: float
    n: int
    case: int
    stiffened: bool
    e71: str
    d11: str


@dataclass
class AxialSection:
    """A steel section for axial strength (SI: m, m2, m4, Pa)."""
    kind: str  # "I" | "Box" | "Pipe" | "Angle" | "2L"
    A: float
    I33: float  # about local 3 (bending in the 1-2 plane)
    I22: float  # about local 2
    J: float
    E: float
    fy: float  # specified (the material's)
    elements: List[Element] = field(default_factory=list)
    I23: float = 0.0
    # single angle: legs along local 2 (b2: the leg along local 2 - the vertical leg) and local 3
    leg2: float = 0.0
    leg3: float = 0.0
    # double angle: one angle's area and least radius of gyration, the shear centre's offset from the
    # centroid along the symmetry axis (local 2), and whether there is a gap between the backs
    A1: float = 0.0
    r1z: float = 0.0
    yo: float = 0.0
    gap: float = 0.0
    # (23 Dec 2026) warping constant (double channel; a single angle's is from its legs) and, for a double
    # channel, the back-to-back connectors' Ki of E6
    Cw: float = 0.0
    Ki: float = 0.50

    @property
    def r33(self) -> float:
        return math.sqrt(self.I33 / self.A)

    @property
    def r22(self) -> float:
        return math.sqrt(self.I22 / self.A)

    @property
    def rz(self) -> float:
        """The least principal radius of gyration (a single angle's minor axis)."""
        c = (self.I33 + self.I22) / 2
        r = math.hypot((self.I33 - self.I22) / 2, self.I23)
        return math.sqrt(max(c - r, 0.0) / self.A)


def _angle_props(v: float, h: float, tv: float, th: float):
    """(A, centroid along the vertical leg from the outside of the horizontal leg, centroid along the
    horizontal leg from the outside of the vertical leg, Ivv about the horizontal centroidal axis, Ihh, Ivh)
    of an angle of two rectangles (fillets left out): vertical leg v x tv, horizontal leg h x th."""
    r1 = (tv, v, tv / 2, v / 2)  # (width along h, height along v, centroid h, centroid v)
    r2 = (h - tv, th, tv + (h - tv) / 2, th / 2)
    A = r1[0] * r1[1] + r2[0] * r2[1]
    ch = (r1[0] * r1[1] * r1[2] + r2[0] * r2[1] * r2[2]) / A
    cv = (r1[0] * r1[1] * r1[3] + r2[0] * r2[1] * r2[3]) / A
    Ix = sum(w * hh ** 3 / 12 + w * hh * (cy - cv) ** 2 for w, hh, cx, cy in (r1, r2))
    Iy = sum(hh * w ** 3 / 12 + w * hh * (cx - ch) ** 2 for w, hh, cx, cy in (r1, r2))
    Ixy = sum(w * hh * (cx - ch) * (cy - cv) for w, hh, cx, cy in (r1, r2))
    return A, cv, ch, Ix, Iy, Ixy


def channel_props(d: float, b: float, tf: float, tw: float, gap: float):
    """(one channel's area, its least radius of gyration, Cw of the pair back to back) - plates, fillets left
    out; Cw by thin-walled theory about the pair's centre (see the module's notes)."""
    A1 = 2 * b * tf + (d - 2 * tf) * tw
    xw = tw / 2  # (from the back of the web)
    xf = b / 2
    xc = (2 * b * tf * xf + (d - 2 * tf) * tw * xw) / A1
    Iw = 2 * (tf * b ** 3 / 12 + b * tf * (xf - xc) ** 2) + (d - 2 * tf) * tw ** 3 / 12 + (d - 2 * tf) * tw * (xw - xc) ** 2
    Is = (b * d ** 3 - (b - tw) * (d - 2 * tf) ** 3) / 12
    r1z = math.sqrt(min(Iw, Is) / A1)
    h, e, bf = d - tf, gap / 2 + tw / 2, b - tw / 2
    Cw = e * e * tw * h ** 3 / 6 + h * h * tf * (e * e * bf - e * bf * bf + bf ** 3 / 3)
    return A1, r1z, Cw


def angle_principal(s: "AxialSection"):
    """A single angle's (A, (Ix, xo), (Iy, yo), J, Cw) on its principal axes (plates, fillets left out): I
    about each principal axis and the shear centre's coordinate along it from the centroid (the shear centre
    at the legs' mid-line intersection)."""
    ev, eh = s.elements[0], s.elements[1]  # (vertical leg v x tv, horizontal leg h x th)
    v, tv, h, th = ev.b, ev.t, eh.b, eh.t
    A, cv, ch, Ixx, Iyy, Ixy = _angle_props(v, h, tv, th)
    # second moments: Syy = int y^2 (= Ixx, about the horizontal axis), Sxx = int x^2 (= Iyy), Sxy = Ixy
    c, r = (Ixx + Iyy) / 2, math.hypot((Iyy - Ixx) / 2, Ixy)
    th2 = 0.5 * math.atan2(2 * Ixy, Iyy - Ixx)  # (direction u1 of the larger int (r.u)^2)
    u1 = (math.cos(th2), math.sin(th2))
    u2 = (-u1[1], u1[0])
    lam1, lam2 = c + r, c - r  # int (r.u1)^2, int (r.u2)^2
    sx, sy = tv / 2 - ch, th / 2 - cv  # shear centre from the centroid (x along h, y along v)
    a1 = sx * u1[0] + sy * u1[1]
    a2 = sx * u2[0] + sy * u2[1]
    J = s.J if s.J > 0 else (v * tv ** 3 + (h - tv) * th ** 3) / 3
    Cw = (tv ** 3 * (v - th / 2) ** 3 + th ** 3 * (h - tv / 2) ** 3) / 36
    # about the axis along u1 the moment is int (r.u2)^2 = lam2; the coordinate along u1 is a1
    return A, (lam2, a1), (lam1, a2), J, Cw


def fe_cubic(Fex: float, Fey: float, Fez: float, xo: float, yo: float, ro2: float) -> float:
    """The lowest root of E4-4 (360-16) / E4-6 (360-10)."""
    import numpy as np
    px, py = xo * xo / ro2, yo * yo / ro2
    # (Fe - Fex)(Fe - Fey)(Fe - Fez) - Fe^2 (Fe - Fey) px - Fe^2 (Fe - Fex) py
    c3 = 1 - px - py
    c2 = -(Fex + Fey + Fez) + Fey * px + Fex * py
    c1 = Fex * Fey + Fex * Fez + Fey * Fez
    c0 = -Fex * Fey * Fez
    rts = [x.real for x in np.roots([c3, c2, c1, c0]) if abs(x.imag) <= 1e-9 * max(abs(x.real), 1.0) and x.real > 0]
    if not rts:
        raise AxialRefused("E4 cubic: no positive root")
    return min(rts)


def _ft_angle(s: "AxialSection", Lc: float) -> Tuple[float, str]:
    """Fe of a single angle's flexural-torsional buckling by E4 (cubic; principal axes; Lcx = Lcy = Lcz = Lc)."""
    A, (Ix, xo), (Iy, yo), J, Cw = angle_principal(s)
    E = s.E
    Fex, Fey = _fe(E, Lc / math.sqrt(Ix / A)), _fe(E, Lc / math.sqrt(Iy / A))
    ro2 = xo * xo + yo * yo + (Ix + Iy) / A
    Fez = (math.pi ** 2 * E * Cw / Lc ** 2 + G_AISC * J) / (A * ro2)
    Fe = fe_cubic(Fex, Fey, Fez, xo, yo, ro2)
    return Fe, (f"Fe {Fe / 1e6:.4g} MPa (principal axes, Fez {Fez / 1e6:.4g} MPa, shear centre {math.hypot(xo, yo) * 1e3:.3g} "
                f"mm from the centroid, Cw {Cw * 1e18:.4g} mm6)")


def _e62(s: "AxialSection", a: float, klr_gov: float, ed: str) -> None:
    """E6.2 (a): the stitch spacing - a/ri (360-10: Ka/ri, K 1 between connectors) not over 3/4 of the
    built-up member's governing slenderness (the larger of KL/r about its two axes as a unit)."""
    ar = a / s.r1z
    if ar > 0.75 * klr_gov:
        raise AxialRefused(f"stitches a/ri {ar:.3g} > 3/4 of the member's KL/r {klr_gov:.3g} ({ed} E6.2 (a)) - closer "
                           "stitches needed (set them under Braces...)")


def axial_section(model, sec, mat) -> AxialSection:
    """The AxialSection of a frame section (model units -> SI) - I, Box, Pipe, Angle, DoubleAngle."""
    if sec is None or mat is None:
        raise AxialRefused("no section or material")
    if (getattr(mat, "type", "") or "").lower() != "steel" or not mat.fy:
        raise AxialRefused("not a steel material with fy")
    U = model.units
    L, Ar, In, S = U.factor("length"), U.factor("area"), U.factor("inertia"), U.factor("stress")
    shape = sec.shape or ""
    E, fy = mat.E * S, mat.fy * S
    g = lambda x: (x or 0.0) * L  # noqa: E731
    A, I33, I22 = sec.A * Ar, sec.I33 * In, sec.I22 * In
    J = (sec.J or 0.0) * In
    I23 = (getattr(sec, "I23", 0.0) or 0.0) * In
    if shape in ("I", "Box"):
        from .hinges_steel41 import SteelRefused, i_section
        try:
            s = i_section(model, sec, mat)
        except SteelRefused as exc:
            raise AxialRefused(str(exc)) from exc
        if s.kind == "Box":
            els = [Element("flange", s.b, s.tf, 2, 6, True, "b", "hss"),
                   Element("web", s.h, s.tw, 2, 6, True, "b", "hss")]
        else:
            els = [Element("flange", s.bf / 2, s.tf, 4, 1, False, "c", "flange"),
                   Element("web", s.h, s.tw, 1, 5, True, "a", "web")]
        return AxialSection(s.kind, s.A, s.I33, s.I22, J, s.E, s.fy, els)
    if shape == "Pipe":
        D, t = g(sec.t3), g(sec.tw)
        if not (D > 0 and t > 0):
            raise AxialRefused("the pipe's diameter and wall are not given")
        return AxialSection("Pipe", A, I33, I22, J, E, fy, [Element("wall", D, t, 1, 9, True, "-", "pipe")])
    if shape == "Angle":
        v, h, tv, th = g(sec.t3), g(sec.t2), g(sec.tw), g(sec.tf)
        if not (v > 0 and h > 0 and tv > 0 and th > 0):
            raise AxialRefused("the angle's legs and thicknesses are not all given")
        els = [Element("vertical leg", v, tv, 1, 3, False, "c", "flange"),
               Element("horizontal leg", h, th, 1, 3, False, "c", "flange")]
        return AxialSection("Angle", A, I33, I22, J, E, fy, els, I23=I23, leg2=v, leg3=h)
    if shape == "DoubleAngle":
        v, h, tv, th, gap = g(sec.t3), g(sec.t2), g(sec.tw), g(sec.tf), g(sec.dis)
        if not (v > 0 and h > 0 and tv > 0 and th > 0):
            raise AxialRefused("the angles' legs and thicknesses are not all given")
        A1, cv, ch, Ix1, Iy1, Ixy1 = _angle_props(v, h, tv, th)
        c, r = (Ix1 + Iy1) / 2, math.hypot((Ix1 - Iy1) / 2, Ixy1)
        r1z = math.sqrt((c - r) / A1)
        yo = abs(cv - th / 2)  # (the shear centre at the outstanding legs' mid-thickness, on the symmetry axis)
        out_case = 3 if gap > 0 else 1
        els = [Element("outstanding leg", h, th, 2, out_case, False, "c", "flange"),
               Element("back-to-back leg", v, tv, 2, 3, False, "c", "flange")]
        return AxialSection("2L", A, I33, I22, J, E, fy, els, A1=A1, r1z=r1z, yo=yo, gap=gap)
    if shape == "DoubleChannel":
        d, b, tf, tw, gap = g(sec.t3), g(sec.t2), g(sec.tf), g(sec.tw), g(sec.dis)
        r = g(getattr(sec, "r", 0.0))
        if not (d > 0 and b > 0 and tf > 0 and tw > 0):
            raise AxialRefused("the channels' depth, flange width and thicknesses are not all given")
        A1, r1z, Cw = channel_props(d, b, tf, tw, gap)
        h = d - 2 * tf - 2 * r
        els = [Element("flange", b, tf, 4, 1, False, "c", "flange"),
               Element("web", h, tw, 2, 5, True, "a", "cweb")]
        return AxialSection("2C", A, I33, I22, J, E, fy, els, A1=A1, r1z=r1z, gap=gap, Cw=Cw, Ki=0.75)
    if shape == "Channel":
        raise AxialRefused("a channel brace: ASCE 41 Table 9-7 / 9-8 has no single-channel row - not done")
    raise AxialRefused(f"a {shape or 'general'} section: I, box, pipe, angle and double angle braces only")


# ------------------------------------------------------------------ Table B4.1a (360-10 and 360-16 alike)
def lambda_r(case: int, E: float, Fy: float) -> float:
    k = math.sqrt(E / Fy)
    return {1: 0.56 * k, 3: 0.45 * k, 5: 1.49 * k, 6: 1.40 * k, 9: 0.11 * E / Fy}[case]


def slender(s: AxialSection, Fy: float) -> List[Element]:
    return [e for e in s.elements if e.b / e.t > lambda_r(e.case, s.E, Fy)]


def _fcr_e3(Fy: float, Fe: float) -> float:
    return 0.658 ** (Fy / Fe) * Fy if Fy / Fe <= 2.25 else 0.877 * Fe


def _fe(E: float, klr: float) -> float:
    return math.pi ** 2 * E / klr ** 2


def _e6(klr_o: float, a: float, ri: float, connectors: str, Ki: float = 0.50) -> Tuple[float, str]:
    """(Lc/r)m of E6.1 for a double angle (Ki 0.50) or double channel (0.75) back to back."""
    if a <= 0:
        raise AxialRefused("a built-up brace (2L, 2C) needs the spacing of its intermediate connectors (stitches) "
                           "for AISC 360 E6 (set it under Braces...)")
    ar = a / ri
    if connectors == "snug":
        return math.hypot(klr_o, ar), f"E6-1 (snug-tight bolts), a/ri {ar:.3g}"
    if ar <= 40:
        return klr_o, f"E6-2a (welded / pretensioned), a/ri {ar:.3g} <= 40"
    return math.hypot(klr_o, Ki * ar), f"E6-2b (welded / pretensioned), a/ri {ar:.3g}, Ki {Ki:.2f}"


def _e5(s: AxialSection, L: float, leg: str, ed: str) -> Tuple[float, str]:
    """Effective Lc/r of a single angle by E5 (a) (an individual member loaded through one leg)."""
    bl, bs = max(s.leg2, s.leg3), min(s.leg2, s.leg3)
    if bl / bs >= 1.7:
        raise AxialRefused(f"single angle with legs {bl / bs:.3g} : 1 (E5: the long leg under 1.7 times the short) "
                           "- combined axial load and flexure (Chapter H), not done")
    longer_is_2 = s.leg2 >= s.leg3
    conn_is_2 = longer_is_2 if leg == "long" else not longer_is_2
    # ra: about the geometric axis parallel to the connected leg - the leg along local 2 is parallel to axis 2
    ra = s.r22 if conn_is_2 else s.r33
    Lr = L / ra
    v = 72 + 0.75 * Lr if Lr <= 80 else 32 + 1.25 * Lr
    eq = "E5-1" if Lr <= 80 else "E5-2"
    if ed == "AISC 360-10" and Lr > 80:
        v = min(v, 200.0)
    if leg == "short" and abs(bl - bs) > 1e-12:
        v += 4 * ((bl / bs) ** 2 - 1)
        v = max(v, 0.95 * L / s.rz)
        eq += " + 4((bl/bs)^2 - 1), not under 0.95 L/rz"
    if ed == "AISC 360-16" and v > 200:
        raise AxialRefused(f"single angle Lc/r {v:.0f} > 200 (E5 requirement (4))")
    return v, f"{eq}, L/ra {Lr:.3g}, connected through the {leg}er leg"


# ------------------------------------------------------------------ AISC 360-16
def _ae_16(s: AxialSection, Fy: float, Fcr: float) -> float:
    """Ae of E7 (360-16) at Fcr."""
    if s.kind == "Pipe":
        e = s.elements[0]
        Dt = e.b / e.t
        if Dt <= 0.11 * s.E / Fy:
            return s.A
        if Dt < 0.45 * s.E / Fy:
            return (0.038 * s.E / (Fy * Dt) + 2.0 / 3.0) * s.A
        raise AxialRefused(f"pipe D/t {Dt:.3g} >= 0.45 E/Fy: outside E7.2")
    c1 = {"a": 0.18, "b": 0.20, "c": 0.22}
    red = 0.0
    for e in s.elements:
        lam, lr = e.b / e.t, lambda_r(e.case, s.E, Fy)
        if lam <= lr * math.sqrt(Fy / Fcr):
            continue
        k1 = c1[e.e71]
        k2 = (1 - math.sqrt(1 - 4 * k1)) / (2 * k1)
        Fel = (k2 * lr / lam) ** 2 * Fy
        be = e.b * (1 - k1 * math.sqrt(Fel / Fcr)) * math.sqrt(Fel / Fcr)
        red += (e.b - min(be, e.b)) * e.t * e.n
    return s.A - red


def pn_360_16(s: AxialSection, Fy: float, Lc: float, *, a: float = 0.0, connectors: str = "welded",
              angle_leg: str = "long", inplane: str = "3", Lc2: Optional[float] = None,
              Lc3: Optional[float] = None):
    """{Pn N, mode, klr (the slenderness of the governing flexural mode, for Table 9-8's slender / stocky),
    plane ('in' / 'out' of the frame), how} by AISC 360-16 Chapter E with Fy (Fye for expected)."""
    E = s.E
    modes = []  # (name, Fe, klr, plane)
    if s.kind in ("I", "Box", "Pipe"):
        for ax, r, lc in (("3", s.r33, Lc3 or Lc), ("2", s.r22, Lc2 or Lc)):
            klr = lc / r
            modes.append((f"flexural about {ax} (E3)", _fe(E, klr), klr, "in" if ax == inplane else "out"))
    elif s.kind == "Angle":
        klr, how = _e5(s, Lc, angle_leg, "AISC 360-16")
        modes.append((f"flexural, E5 {how}", _fe(E, klr), klr, "in"))
        bt = max(e.b / e.t for e in s.elements)
        if bt > 0.71 * math.sqrt(E / Fy):  # E5: and flexural-torsional by E4 (Pn = Fcr Ag, E4-1)
            Fe, fth = _ft_angle(s, Lc)
            modes.append((f"flexural-torsional (E5: b/t {bt:.3g} > 0.71 sqrt(E/Fy); E4-4, {fth})", Fe, klr, "in", "Ag"))
    elif s.kind == "2L":
        # local 2 = the symmetry axis (y): x-axis buckling (about local 3) moves no connector; y-axis
        # buckling and the flexural-torsional mode do (E6)
        klx = Lc / s.r33
        kly_o = Lc / s.r22
        kly, e6 = _e6(kly_o, a, s.r1z, connectors)
        _e62(s, a, max(klx, kly_o), "AISC 360-16")
        modes.append(("flexural about the x-axis (local 3, E3)", _fe(E, klx), klx, "in" if inplane == "3" else "out"))
        modes.append((f"flexural about the y-axis (local 2, E3 with {e6})", _fe(E, kly), kly,
                      "in" if inplane == "2" else "out"))
        ro2 = s.yo ** 2 + (s.I33 + s.I22) / s.A
        H = 1 - s.yo ** 2 / ro2
        Fey = _fe(E, kly)
        Fez = G_AISC * s.J / (s.A * ro2)
        Fe = (Fey + Fez) / (2 * H) * (1 - math.sqrt(max(1 - 4 * Fey * Fez * H / (Fey + Fez) ** 2, 0.0)))
        modes.append((f"flexural-torsional (E4-3, Cw left out, xo 0; Fey with {e6}, Fez {Fez / 1e6:.4g} MPa, H "
                      f"{H:.3g})", Fe, kly, "in" if inplane == "2" else "out"))
    elif s.kind == "2C":
        klx = Lc / s.r33
        kly_o = Lc / s.r22
        kly, e6 = _e6(kly_o, a, s.r1z, connectors, s.Ki)
        _e62(s, a, max(klx, kly_o), "AISC 360-16")
        modes.append(("flexural about the x-axis (local 3, E3)", _fe(E, klx), klx, "in" if inplane == "3" else "out"))
        modes.append((f"flexural about the y-axis (local 2, E3 with {e6})", _fe(E, kly), kly,
                      "in" if inplane == "2" else "out"))
        Fe = (math.pi ** 2 * E * s.Cw / Lc ** 2 + G_AISC * s.J) / (s.I33 + s.I22)
        modes.append((f"torsional (E4-2, Lcz {Lc:.3g} m, Cw {s.Cw * 1e18:.4g} mm6)", Fe, max(klx, kly), "out"))
    else:
        raise AxialRefused(f"{s.kind}: not done")
    best = None
    for m in modes:
        name, Fe, klr, plane = m[:4]
        Fcr = _fcr_e3(Fy, Fe)
        Ae = s.A if len(m) > 4 and m[4] == "Ag" else _ae_16(s, Fy, Fcr)
        Pn = Fcr * Ae
        if best is None or Pn < best["Pn"]:
            best = {"Pn": Pn, "mode": name, "Fcr": Fcr, "Ae": Ae, "plane": plane}
    best["klr"] = max(m[2] for m in modes)
    sl = slender(s, Fy)
    best["how"] = (f"AISC 360-16 Chapter E: {best['mode']}; Fcr {best['Fcr'] / 1e6:.4g} MPa, Ae/Ag "
                   f"{best['Ae'] / s.A:.4g}" + (f" (E7: slender {', '.join(e.name for e in sl)})" if sl else ""))
    return best


# ------------------------------------------------------------------ AISC 360-10
def _qs_10(s: AxialSection, Fy: float) -> float:
    E = s.E
    qs = 1.0
    for e in s.elements:
        if e.stiffened:
            continue
        bt = e.b / e.t
        if s.kind == "Angle":  # E7.1 (c) (b the longest leg's full width)
            bt = max(x.b / x.t for x in s.elements)
            k = math.sqrt(E / Fy)
            q = 1.0 if bt <= 0.45 * k else 1.34 - 0.76 * bt / k if bt <= 0.91 * k else 0.53 * E / (Fy * bt ** 2)
        elif e.case == 1:  # E7.1 (a): flanges, angles, plates projecting from rolled members
            k = math.sqrt(E / Fy)
            q = 1.0 if bt <= 0.56 * k else 1.415 - 0.74 * bt / k if bt < 1.03 * k else 0.69 * E / (Fy * bt ** 2)
        elif e.case == 3:  # legs of double angles with separators (B4.1a case 3): E7.1 (c), the limits of
            # that case (a reading: (c) is headed "single angles"; (a)'s "angles projecting" gives a higher Qs)
            k = math.sqrt(E / Fy)
            q = 1.0 if bt <= 0.45 * k else 1.34 - 0.76 * bt / k if bt <= 0.91 * k else 0.53 * E / (Fy * bt ** 2)
        else:
            if bt > lambda_r(e.case, E, Fy):
                raise AxialRefused(f"{e.name} slender (b/t {bt:.3g}): no AISC 360-10 E7.1 row - not done")
            q = 1.0
        qs = min(qs, q)
    return qs


def _qa_10(s: AxialSection, Fy: float, f: float) -> float:
    E = s.E
    if s.kind == "Pipe":
        e = s.elements[0]
        Dt = e.b / e.t
        if Dt <= 0.11 * E / Fy:
            return 1.0
        if Dt < 0.45 * E / Fy:
            return 0.038 * E / (Fy * Dt) + 2.0 / 3.0
        raise AxialRefused(f"pipe D/t {Dt:.3g} >= 0.45 E/Fy: outside E7.2 (c)")
    red = 0.0
    for e in s.elements:
        if not e.stiffened:
            continue
        bt = e.b / e.t
        if s.kind == "Box":  # E7.2 (b), E7-18
            if bt < 1.40 * math.sqrt(E / f):
                continue
            be = 1.92 * e.t * math.sqrt(E / f) * (1 - 0.38 / bt * math.sqrt(E / f))
        else:  # E7.2 (a), E7-17
            if bt < 1.49 * math.sqrt(E / f):
                continue
            be = 1.92 * e.t * math.sqrt(E / f) * (1 - 0.34 / bt * math.sqrt(E / f))
        red += (e.b - min(be, e.b)) * e.t * e.n
    return (s.A - red) / s.A


def _fcr_q(Q: float, Fy: float, Fe: float) -> float:
    """E7-2 / E7-3 (Q = 1: E3-2 / E3-3)."""
    return Q * 0.658 ** (Q * Fy / Fe) * Fy if Q * Fy / Fe <= 2.25 else 0.877 * Fe


def pn_360_10(s: AxialSection, Fy: float, Lc: float, *, a: float = 0.0, connectors: str = "welded",
              angle_leg: str = "long", inplane: str = "3", Lc2: Optional[float] = None,
              Lc3: Optional[float] = None):
    """As pn_360_16, by AISC 360-10 Chapter E (Q = Qs Qa for slender elements)."""
    E = s.E
    sl = slender(s, Fy)
    modes = []  # (name, Fe or None, klr, plane, fcr_direct or None)
    if s.kind in ("I", "Box", "Pipe"):
        for ax, r, lc in (("3", s.r33, Lc3 or Lc), ("2", s.r22, Lc2 or Lc)):
            klr = lc / r
            modes.append((f"flexural about {ax} (E3)", _fe(E, klr), klr, "in" if ax == inplane else "out", None))
    elif s.kind == "Angle":
        klr, how = _e5(s, Lc, angle_leg, "AISC 360-10")
        modes.append((f"flexural, E5 {how}", _fe(E, klr), klr, "in", None))
        bt = max(e.b / e.t for e in s.elements)
        if bt > 20:  # E5: "Section E4 shall be used"; E7: Fe by E4-6 (a reading: the lower of it and E5)
            Fe, fth = _ft_angle(s, Lc)
            modes.append((f"flexural-torsional (E5: b/t {bt:.3g} > 20; E4-6, {fth})", Fe, klr, "in", None))
    elif s.kind == "2L":
        klx = Lc / s.r33
        kly_o = Lc / s.r22
        kly, e6 = _e6(kly_o, a, s.r1z, connectors)
        _e62(s, a, max(klx, kly_o), "AISC 360-10")
        modes.append(("flexural about the x-axis (local 3, E3)", _fe(E, klx), klx,
                      "in" if inplane == "3" else "out", None))
        ro2 = s.yo ** 2 + (s.I33 + s.I22) / s.A
        H = 1 - s.yo ** 2 / ro2
        if sl:  # E7: Fe by E4-5 (the Cw term left out, xo 0 - E4's user note), then E7-2 / E7-3 with Q
            Fey = _fe(E, kly)
            Fez = G_AISC * s.J / (s.A * ro2)
            Fe = (Fey + Fez) / (2 * H) * (1 - math.sqrt(max(1 - 4 * Fey * Fez * H / (Fey + Fez) ** 2, 0.0)))
            modes.append((f"flexural-torsional (E7 with Fe by E4-5: Fey with {e6}, Fez {Fez / 1e6:.4g} MPa, H "
                          f"{H:.3g})", Fe, kly, "in" if inplane == "2" else "out", None))
        else:
            Fcry = _fcr_e3(Fy, _fe(E, kly))
            Fcrz = G_AISC * s.J / (s.A * ro2)
            Fcr = (Fcry + Fcrz) / (2 * H) * (1 - math.sqrt(max(1 - 4 * Fcry * Fcrz * H / (Fcry + Fcrz) ** 2, 0.0)))
            modes.append((f"flexural-torsional (E4-2: Fcry by E3 with {e6}, Fcrz {Fcrz / 1e6:.4g} MPa, H {H:.3g})",
                          None, kly, "in" if inplane == "2" else "out", Fcr))
    elif s.kind == "2C":
        klx = Lc / s.r33
        kly_o = Lc / s.r22
        kly, e6 = _e6(kly_o, a, s.r1z, connectors, s.Ki)
        _e62(s, a, max(klx, kly_o), "AISC 360-10")
        modes.append(("flexural about the x-axis (local 3, E3)", _fe(E, klx), klx,
                      "in" if inplane == "3" else "out", None))
        modes.append((f"flexural about the y-axis (local 2, E3 with {e6})", _fe(E, kly), kly,
                      "in" if inplane == "2" else "out", None))
        Fe = (math.pi ** 2 * E * s.Cw / Lc ** 2 + G_AISC * s.J) / (s.I33 + s.I22)
        modes.append((f"torsional (E4-4, KzL {Lc:.3g} m, Cw {s.Cw * 1e18:.4g} mm6)", Fe, max(klx, kly), "out", None))
    else:
        raise AxialRefused(f"{s.kind}: not done")
    Qs = _qs_10(s, Fy) if sl else 1.0
    best = None
    for name, Fe, klr, plane, direct in modes:
        if direct is not None:
            Fcr, Q = direct, 1.0
        elif sl:
            f = _fcr_q(1.0, Fy, Fe)  # (E7-17: f = Fcr with Q = 1)
            Qa = _qa_10(s, Fy, f)
            if s.kind == "Box":  # (E7-18: f = Pn/Ae, by iteration)
                for _ in range(50):
                    Q = Qs * Qa
                    Fcr = _fcr_q(Q, Fy, Fe)
                    f_new = Fcr / Qa  # (Pn / Ae = Fcr Ag / (Qa Ag))
                    Qa_new = _qa_10(s, Fy, f_new)
                    if abs(Qa_new - Qa) < 1e-10:
                        break
                    Qa = Qa_new
            Q = Qs * Qa
            Fcr = _fcr_q(Q, Fy, Fe)
        else:
            Q, Fcr = 1.0, _fcr_e3(Fy, Fe)
        Pn = Fcr * s.A
        if best is None or Pn < best["Pn"]:
            best = {"Pn": Pn, "mode": name, "Fcr": Fcr, "Q": Q, "plane": plane}
    best["klr"] = max(m[2] for m in modes)
    best["how"] = (f"AISC 360-10 Chapter E: {best['mode']}; Fcr {best['Fcr'] / 1e6:.4g} MPa"
                   + (f", Q {best['Q']:.4g} (E7: slender {', '.join(e.name for e in sl)})" if sl else ""))
    return best


def pn(aisc: str, s: AxialSection, Fy: float, Lc: float, **kw):
    return (pn_360_16 if aisc == "AISC 360-16" else pn_360_10)(s, Fy, Lc, **kw)


# ------------------------------------------------------------------ note d (AISC 341 Table D1.1)
def compactness(std: str, s: AxialSection, Ry: float = 1.0) -> Tuple[float, str]:
    """Note d of ASCE 41's brace rows: 1.0 seismically compact (highly ductile, AISC 341 Table D1.1: 341-10
    for 41-13, 341-16 for 41-17), 0.5 noncompact by AISC 360 Table B4.1a, linear between - the lower of the
    elements.  Fy the specified."""
    E, Fy = s.E, s.fy
    k10, k16 = math.sqrt(E / Fy), math.sqrt(E / (Ry * Fy))
    hd = {"ASCE 41-13": {"flange": 0.30 * k10, "web": 1.49 * k10, "hss": 0.55 * k10, "pipe": 0.038 * E / Fy},
          "ASCE 41-17": {"flange": 0.32 * k16, "web": 1.57 * k16, "cweb": 1.57 * k16, "hss": 0.65 * k16,
                         "pipe": 0.053 * E / (Ry * Fy)}}[std]
    fs, parts = [], []
    for e in s.elements:
        if e.d11 not in hd:  # (341-10 D1.1 lists webs of I-shaped braces only, not of channels)
            raise AxialRefused(f"{e.name}: no AISC 341 Table D1.1 highly ductile limit for it in the edition "
                               f"{std} cites (note d) - not done")
        lam, lo, hi = e.b / e.t, hd[e.d11], lambda_r(e.case, E, Fy)
        if lam <= lo:
            f = 1.0
        elif lam >= hi or hi <= lo:
            f = 0.5
        else:
            f = 1.0 - 0.5 * (lam - lo) / (hi - lo)
        fs.append(f)
        parts.append(f"{e.name} {lam:.3g} (D1.1 {lo:.3g}, B4.1a {hi:.3g})")
    f = min(fs)
    return f, f"note d: compactness factor {f:.3g} ({'; '.join(parts)})"
