"""23 Dec 2026 - steel braces of every section ASCE 41 Table 9-7 / 9-8 lists (pipe, single angle, double
angle), slender elements (AISC 360-10 E7 Q method, AISC 360-16 E7 effective width) and short members of 41-17
(Table 9-7.2 link rows).  Read from standards-copy/Claude-Hinge-20261222 (page images checked).  Every
expected value is worked out here by hand from the printed equations and the plate dimensions - not from
the code tested."""
from __future__ import annotations

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))

E, FY = 200e9, 275e6
G = 77200e6


def _fcr(Fy, Fe):
    return 0.658 ** (Fy / Fe) * Fy if Fy / Fe <= 2.25 else 0.877 * Fe


# ------------------------------------------------------------------ hand sections
def _i_axial(d=0.4, bf=0.2, tf=0.016, tw=0.004):
    from structstudio.design.steel_axial import AxialSection, Element
    A = 2 * bf * tf + (d - 2 * tf) * tw
    I33 = (bf * d ** 3 - (bf - tw) * (d - 2 * tf) ** 3) / 12
    I22 = (2 * tf * bf ** 3 + (d - 2 * tf) * tw ** 3) / 12
    els = [Element("flange", bf / 2, tf, 4, 1, False, "c", "flange"), Element("web", d - 2 * tf, tw, 1, 5, True, "a", "web")]
    return AxialSection("I", A, I33, I22, 0.0, E, FY, els)


def _pipe(D, t):
    from structstudio.design.steel_axial import AxialSection, Element
    A = math.pi * (D ** 2 - (D - 2 * t) ** 2) / 4
    I = math.pi * (D ** 4 - (D - 2 * t) ** 4) / 64
    return AxialSection("Pipe", A, I, I, 2 * I, E, FY, [Element("wall", D, t, 1, 9, True, "-", "pipe")])


def _box(B, t):
    from structstudio.design.steel_axial import AxialSection, Element
    A = B * B - (B - 2 * t) ** 2
    I = (B ** 4 - (B - 2 * t) ** 4) / 12
    b = B - 2 * t  # (sharp corners)
    els = [Element("flange", b, t, 2, 6, True, "b", "hss"), Element("web", b, t, 2, 6, True, "b", "hss")]
    return AxialSection("Box", A, I, I, 0.0, E, FY, els)


def _angle(v, h, t):
    """A single angle v x h x t of two rectangles (fillets left out): A, geometric I about local 3 (horizontal
    axis, the vertical leg's depth bending), local 2, product."""
    from structstudio.design.steel_axial import AxialSection, Element
    A1, A2 = v * t, (h - t) * t
    A = A1 + A2
    yc = (A1 * v / 2 + A2 * t / 2) / A  # from the outside of the horizontal leg
    xc = (A1 * t / 2 + A2 * (t + (h - t) / 2)) / A  # from the outside of the vertical leg
    I33 = t * v ** 3 / 12 + A1 * (v / 2 - yc) ** 2 + (h - t) * t ** 3 / 12 + A2 * (t / 2 - yc) ** 2
    I22 = v * t ** 3 / 12 + A1 * (t / 2 - xc) ** 2 + t * (h - t) ** 3 / 12 + A2 * (t + (h - t) / 2 - xc) ** 2
    I23 = A1 * (t / 2 - xc) * (v / 2 - yc) + A2 * (t + (h - t) / 2 - xc) * (t / 2 - yc)
    els = [Element("vertical leg", v, t, 1, 3, False, "c", "flange"), Element("horizontal leg", h, t, 1, 3, False, "c", "flange")]
    return AxialSection("Angle", A, I33, I22, (v + h - t) * t ** 3 / 3, E, FY, els, I23=I23, leg2=v, leg3=h), (A, I33, I22, I23, yc)


# ------------------------------------------------------------------ AISC 360-16 E7 (effective width)
def test_360_16_e7_slender_web_effective_width_by_hand():
    from structstudio.design.steel_axial import pn_360_16
    s = _i_axial()  # web h/tw 92 > 1.49 sqrt(E/Fy) 34.7... ; flanges 6.25 < 0.56 sqrt(E/Fy)
    Lc = 3.0
    out = []
    for I in (s.I33, s.I22):
        Fe = math.pi ** 2 * E / (Lc / math.sqrt(I / s.A)) ** 2
        Fcr = _fcr(FY, Fe)
        h, tw = 0.368, 0.004
        lr = 1.49 * math.sqrt(E / FY)
        lam = h / tw
        assert lam > lr * math.sqrt(FY / Fcr)
        c1 = 0.18  # Table E7.1 (a): stiffened, not an HSS wall
        c2 = (1 - math.sqrt(1 - 4 * c1)) / (2 * c1)  # E7-4
        Fel = (c2 * lr / lam) ** 2 * FY  # E7-5
        be = h * (1 - c1 * math.sqrt(Fel / Fcr)) * math.sqrt(Fel / Fcr)  # E7-3
        out.append(Fcr * (s.A - (h - be) * tw))  # E7-1
    d = pn_360_16(s, FY, Lc)
    assert d["Pn"] == pytest.approx(min(out), rel=1e-10) and "E7" in d["how"]


def test_360_16_e7_round_and_rectangular_hss_by_hand():
    from structstudio.design.steel_axial import AxialRefused, pn_360_16
    D, t = 0.4, 0.003  # D/t 133: between 0.11 E/Fy (80) and 0.45 E/Fy (327)
    s = _pipe(D, t)
    Lc = 4.0
    Fe = math.pi ** 2 * E / (Lc / math.sqrt(s.I33 / s.A)) ** 2
    Ae = (0.038 * E / (FY * D / t) + 2 / 3) * s.A  # E7-7
    assert pn_360_16(s, FY, Lc)["Pn"] == pytest.approx(_fcr(FY, Fe) * Ae, rel=1e-10)
    with pytest.raises(AxialRefused, match="0.45 E/Fy"):
        pn_360_16(_pipe(0.4, 0.0012), FY, Lc)  # D/t 333 > 327
    B, tb = 0.3, 0.006  # b/t (sharp corners) 48 > 1.40 sqrt(E/Fy) 37.8
    s = _box(B, tb)
    Fe = math.pi ** 2 * E / (Lc / math.sqrt(s.I33 / s.A)) ** 2
    Fcr = _fcr(FY, Fe)
    lr, lam = 1.40 * math.sqrt(E / FY), (B - 2 * tb) / tb
    c1 = 0.20  # Table E7.1 (b): walls of rectangular HSS
    c2 = (1 - math.sqrt(1 - 4 * c1)) / (2 * c1)
    Fel = (c2 * lr / lam) ** 2 * FY
    be = (B - 2 * tb) * (1 - c1 * math.sqrt(Fel / Fcr)) * math.sqrt(Fel / Fcr)
    assert pn_360_16(s, FY, Lc)["Pn"] == pytest.approx(Fcr * (s.A - 4 * (B - 2 * tb - be) * tb), rel=1e-10)


# ------------------------------------------------------------------ AISC 360-10 E7 (Q)
def test_360_10_e7_rectangular_hss_iterates_f_and_round_q_by_hand():
    from structstudio.design.steel_axial import pn_360_10
    B, tb, Lc = 0.3, 0.006, 4.0
    s = _box(B, tb)
    b = B - 2 * tb
    Fe = math.pi ** 2 * E / (Lc / math.sqrt(s.I33 / s.A)) ** 2
    Qa = 1.0
    f = FY  # (start; iterate f = Pn / Ae as E7-18 asks)
    for _ in range(200):
        be = min(1.92 * tb * math.sqrt(E / f) * (1 - 0.38 / (b / tb) * math.sqrt(E / f)), b)
        Qa = (s.A - 4 * (b - be) * tb) / s.A
        Fcr = Qa * 0.658 ** (Qa * FY / Fe) * FY if Qa * FY / Fe <= 2.25 else 0.877 * Fe
        f = Fcr / Qa
    assert pn_360_10(s, FY, Lc)["Pn"] == pytest.approx(Fcr * s.A, rel=1e-8)
    D, t = 0.4, 0.003
    p = _pipe(D, t)
    Q = 0.038 * E / (FY * D / t) + 2 / 3  # E7-19
    Fe = math.pi ** 2 * E / (Lc / math.sqrt(p.I33 / p.A)) ** 2
    want = Q * 0.658 ** (Q * FY / Fe) * FY * p.A  # E7-2
    assert pn_360_10(p, FY, Lc)["Pn"] == pytest.approx(want, rel=1e-10)


# ------------------------------------------------------------------ single angles (E5)
def test_single_angle_e5_by_hand_both_editions():
    from structstudio.design.steel_axial import AxialRefused, pn_360_10, pn_360_16
    s, (A, I33, I22, I23, _yc) = _angle(0.1, 0.1, 0.01)  # equal legs, b/t 10
    L = 4.0
    ra = math.sqrt(I22 / A)  # about the geometric axis parallel to the connected (vertical) leg
    Lr = L / ra
    assert Lr > 80
    klr = 32 + 1.25 * Lr  # E5-2
    want = _fcr(FY, math.pi ** 2 * E / klr ** 2) * A
    for f in (pn_360_16, pn_360_10):
        d = f(s, FY, L)
        assert d["Pn"] == pytest.approx(want, rel=1e-10) and d["klr"] == pytest.approx(klr)
    # unequal 120 x 80, connected through the shorter leg (the horizontal one): + 4((bl/bs)^2 - 1), >= 0.95 L/rz
    s2, (A2, Ia, Ib, Iab, _y) = _angle(0.12, 0.08, 0.008)
    rz = math.sqrt(((Ia + Ib) / 2 - math.hypot((Ia - Ib) / 2, Iab)) / A2)
    L = 2.5  # (at 4 m Lc/r 217 > 200: refused by E5 requirement (4))
    Lr2 = L / math.sqrt(Ia / A2)  # the connected leg is horizontal: the geometric axis parallel to it is local 3
    k2 = (72 + 0.75 * Lr2 if Lr2 <= 80 else 32 + 1.25 * Lr2) + 4 * ((0.12 / 0.08) ** 2 - 1)
    k2 = max(k2, 0.95 * L / rz)
    assert k2 <= 200 and pn_360_16(s2, FY, L, angle_leg="short")["klr"] == pytest.approx(k2)
    with pytest.raises(AxialRefused, match="200"):
        pn_360_16(s2, FY, 4.0, angle_leg="short")


def test_single_angle_refusals():
    from structstudio.design.steel_axial import AxialRefused, pn_360_10, pn_360_16
    with pytest.raises(AxialRefused, match="1.7"):
        pn_360_16(_angle(0.15, 0.075, 0.01)[0], FY, 3.0)  # 2 : 1
    with pytest.raises(AxialRefused, match="flexural-torsional"):
        pn_360_16(_angle(0.2, 0.2, 0.0085)[0], FY, 3.0)  # b/t 23.5 > 0.71 sqrt(E/Fy) 19.1
    with pytest.raises(AxialRefused, match="b/t > 20"):
        pn_360_10(_angle(0.2, 0.2, 0.0095)[0], FY, 3.0)  # 21.1


# ------------------------------------------------------------------ double angles (E4, E6)
def _2l(v=0.1, h=0.1, t=0.01, gap=0.01):
    """2L v x h x t, vertical legs back to back with a gap: A, I about local 3 (x, perpendicular to the
    symmetry axis), I about local 2 (y, the symmetry axis), J = 2 x sum b t^3/3, yo, one angle's rz."""
    from structstudio.design.steel_axial import AxialSection, Element
    a, (A1, I33a, I22a, I23a, yc) = _angle(v, h, t)
    A = 2 * A1
    I33 = 2 * I33a
    xc = (v * t * t / 2 + (h - t) * t * (t + (h - t) / 2)) / A1  # one angle's centroid from its back
    I22 = 2 * (I22a + A1 * (gap / 2 + xc) ** 2)
    J = 2 * (v + h - t) * t ** 3 / 3
    rz1 = math.sqrt(((I33a + I22a) / 2 - math.hypot((I33a - I22a) / 2, I23a)) / A1)
    yo = abs(yc - t / 2)
    els = [Element("outstanding leg", h, t, 2, 3, False, "c", "flange"), Element("back-to-back leg", v, t, 2, 3, False, "c", "flange")]
    return AxialSection("2L", A, I33, I22, J, E, FY, els, A1=A1, r1z=rz1, yo=yo, gap=gap), (A, I33, I22, J, yo, rz1)


def test_double_angle_360_16_e4_e6_by_hand():
    from structstudio.design.steel_axial import pn_360_16
    s, (A, Ix, Iy, J, yo, rz1) = _2l()
    L, a = 3.0, 0.75
    klx = L / math.sqrt(Ix / A)
    kly_o = L / math.sqrt(Iy / A)
    ar = a / rz1
    kly = kly_o if ar <= 40 else math.hypot(kly_o, 0.5 * ar)  # E6-2 (welded)
    ro2 = yo ** 2 + (Ix + Iy) / A  # E4-9, xo = 0
    H = 1 - yo ** 2 / ro2  # E4-8
    Fey = math.pi ** 2 * E / kly ** 2
    Fez = G * J / (A * ro2)  # E4-7 without the Cw term (user note)
    Fe_ft = (Fey + Fez) / (2 * H) * (1 - math.sqrt(1 - 4 * Fey * Fez * H / (Fey + Fez) ** 2))  # E4-3
    cands = [_fcr(FY, math.pi ** 2 * E / klx ** 2), _fcr(FY, Fey), _fcr(FY, Fe_ft)]
    d = pn_360_16(s, FY, L, a=a)
    assert d["Pn"] == pytest.approx(min(cands) * A, rel=1e-10)
    # snug-tight bolts: E6-1
    kly_s = math.hypot(kly_o, a / rz1)
    Fey_s = math.pi ** 2 * E / kly_s ** 2
    Fe_s = (Fey_s + Fez) / (2 * H) * (1 - math.sqrt(1 - 4 * Fey_s * Fez * H / (Fey_s + Fez) ** 2))
    cs = [_fcr(FY, math.pi ** 2 * E / klx ** 2), _fcr(FY, Fey_s), _fcr(FY, Fe_s)]
    assert pn_360_16(s, FY, L, a=a, connectors="snug")["Pn"] == pytest.approx(min(cs) * A, rel=1e-10)


def test_double_angle_360_10_e4_2_by_hand():
    from structstudio.design.steel_axial import AxialRefused, pn_360_10
    s, (A, Ix, Iy, J, yo, rz1) = _2l()
    L, a = 3.0, 0.75
    kly_o = L / math.sqrt(Iy / A)
    ar = a / rz1
    kly = kly_o if ar <= 40 else math.hypot(kly_o, 0.5 * ar)
    Fcry = _fcr(FY, math.pi ** 2 * E / kly ** 2)
    ro2 = yo ** 2 + (Ix + Iy) / A
    H = 1 - yo ** 2 / ro2
    Fcrz = G * J / (A * ro2)  # E4-3
    Fcr = (Fcry + Fcrz) / (2 * H) * (1 - math.sqrt(1 - 4 * Fcry * Fcrz * H / (Fcry + Fcrz) ** 2))  # E4-2
    fx = _fcr(FY, math.pi ** 2 * E / (L / math.sqrt(Ix / A)) ** 2)
    assert pn_360_10(s, FY, L, a=a)["Pn"] == pytest.approx(min(Fcr, fx) * A, rel=1e-10)
    with pytest.raises(AxialRefused, match="stitches"):
        pn_360_10(s, FY, L)  # no spacing given


# ------------------------------------------------------------------ ASCE 41 Table 9-8 rows
def test_brace_rows_for_pipe_2l_single_angle_and_note_c():
    from structstudio.design import hinges_steel41 as S
    Fye = 1.1 * FY
    L = 6.0
    p = _pipe(0.168, 0.007)  # D/t 24: compact (341-16 0.053 E/(Ry Fy) = 38.5 with Fy the specified)
    d = S.brace("ASCE 41-17", p, L, L, Fye)
    dT = p.A * Fye * L / (E * p.A)
    assert d["t"] == pytest.approx(tuple(x * dT if i != 2 else x for i, x in enumerate((8, 9, 0.6, 0.5, 7, 9))))
    assert "HSS, pipes" in d["row"] and "tension Pipe" in d["row"]
    s2, _ = _2l()
    d_in = S.brace("ASCE 41-17", s2, 3.0, 3.0, Fye, a=0.75, inplane="3")
    d_c = S.brace("ASCE 41-17", s2, 3.0, 3.0, Fye, a=0.75, inplane="3", stitches_ok=False)
    for i in (0, 1, 3, 4, 5):  # note c: a, b and the acceptance criteria x 0.5 in compression
        assert d_c["c"][i] == pytest.approx(0.5 * d_in["c"][i])
    assert d_c["c"][2] == pytest.approx(d_in["c"][2]) and d_c["t"] == d_in["t"]
    assert d_in["t"][0] == pytest.approx(9 * s2.A * Fye * 3.0 / (E * s2.A))  # tension 2L: a 9 Delta_T
    sa, _ = _angle(0.1, 0.1, 0.01)
    long = S.brace("ASCE 41-17", sa, 3.5, 3.5, Fye)  # E5-2: Lc/r 32 + 1.25 L/ra = 175 > 4.2 sqrt(E/Fy) 113
    dc = long["Pc"] * 3.5 / (E * sa.A)
    assert long["c"] == pytest.approx(tuple(x * dc if i != 2 else x for i, x in enumerate((0.5, 12, 0.3, 0.5, 9, 12))))
    with pytest.raises(S.SteelRefused, match="slender row only"):
        S.brace("ASCE 41-17", sa, 1.0, 1.0, Fye)  # L 1 m: E5-1 72 + 0.75 x 34 = 98 < 113


def _2l_fcr_x_and_out(s, A, Ix, Iy, J, yo, rz1, L, a):
    """By hand (360-16): Fcr about x (local 3) and the lower of y (E6-2, welded) and E4-3 (flexural-torsional)."""
    fx = _fcr(FY, math.pi ** 2 * E / (L / math.sqrt(Ix / A)) ** 2)
    kly_o = L / math.sqrt(Iy / A)
    kly = kly_o if a / rz1 <= 40 else math.hypot(kly_o, 0.5 * a / rz1)
    ro2 = yo ** 2 + (Ix + Iy) / A
    H = 1 - yo ** 2 / ro2
    Fey, Fez = math.pi ** 2 * E / kly ** 2, G * J / (A * ro2)
    Fft = (Fey + Fez) / (2 * H) * (1 - math.sqrt(1 - 4 * Fey * Fez * H / (Fey + Fez) ** 2))
    return fx, min(_fcr(FY, Fey), _fcr(FY, Fft))


def test_2l_in_and_out_of_plane_rows_and_double_channel_pending():
    from structstudio.design import hinges_steel41 as S
    from structstudio.design.steel_axial import AxialRefused, axial_section
    s2, props = _2l(gap=0.0005)
    Fye = 1.1 * FY
    # stitches at 1.5 m: buckling about x (local 3) governs, by hand
    fx, fo = _2l_fcr_x_and_out(s2, *props, 3.0, 1.5)
    assert fx < fo
    assert "2L in-plane" in S.brace("ASCE 41-17", s2, 3.0, 3.0, Fye, a=1.5, inplane="3")["row"]
    assert "2L out-of-plane" in S.brace("ASCE 41-17", s2, 3.0, 3.0, Fye, a=1.5, inplane="2")["row"]
    # stitches at the ends only (a = L): the y / flexural-torsional mode governs
    fx, fo = _2l_fcr_x_and_out(s2, *props, 3.0, 3.0)
    assert fo < fx
    assert "2L out-of-plane" in S.brace("ASCE 41-17", s2, 3.0, 3.0, Fye, a=3.0, inplane="3")["row"]

    class _Sec:
        shape, material, A, I33, I22, J = "DoubleChannel", "S", 1e-3, 1e-6, 1e-6, 1e-8
        t3 = t2 = tf = tw = dis = 0.01

    class _U:
        def factor(self, q):
            return 1.0

    class _M:
        units = _U()

    class _Mat:
        type, fy, E = "Steel", FY, E

    with pytest.raises(AxialRefused, match="Pending Reference"):
        axial_section(_M(), _Sec(), _Mat())


def test_note_d_pipe_by_341_edition():
    from structstudio.design.steel_axial import compactness
    p = _pipe(0.3, 0.005)  # D/t 60: 341-10 0.038 E/Fy 27.6 .. B4.1a 0.11 E/Fy 80; 341-16 0.053 E/Fy 38.5
    f13 = 1 - 0.5 * (60 - 0.038 * E / FY) / (0.11 * E / FY - 0.038 * E / FY)
    f17 = 1 - 0.5 * (60 - 0.053 * E / FY) / (0.11 * E / FY - 0.053 * E / FY)
    assert compactness("ASCE 41-13", p)[0] == pytest.approx(f13)
    assert compactness("ASCE 41-17", p)[0] == pytest.approx(f17)


# ------------------------------------------------------------------ short members (41-17 Table 9-7.2)
def _isec(d=0.4, bf=0.2, tf=0.016, tw=0.008):
    from structstudio.design.hinges_steel41 import ISection
    A = 2 * bf * tf + (d - 2 * tf) * tw
    I33 = (bf * d ** 3 - (bf - tw) * (d - 2 * tf) ** 3) / 12
    I22 = (2 * tf * bf ** 3 + (d - 2 * tf) * tw ** 3) / 12
    return ISection(d, bf, tf, tw, 0.0, A, I33, I22, 5.0 / 6.0 * 2 * bf * tf, E, E / 2.6, FY)


def test_short_beam_link_rows_by_hand():
    from structstudio.design import hinges_steel41 as S
    s = _isec()
    Fye = 1.1 * FY
    Z = 0.2 * 0.016 * (0.4 - 0.016) + 0.008 * 0.368 ** 2 / 4
    Mpe = Z * Fye
    V = 0.6 * Fye * 0.368 * 0.008  # Eq. 9-34
    # e = 1.2 MCE/VCE: shear-controlled, no stiffeners (note h: / 2)
    L = 1.2 * Mpe / V
    My, vals, row = S.beam_17(s, Fye, L)
    assert My == pytest.approx(V * L / 2)
    assert vals == pytest.approx((0.075, 0.085, 0.8, 0.0025, 0.07, 0.08))
    assert "shear-controlled" in row and "Eq. 9-33" in row
    My3, v3, _r = S.beam_17(s, Fye, L, stiffeners=3)
    assert v3 == pytest.approx((0.15, 0.17, 0.8, 0.005, 0.14, 0.16))
    # e = 2.1 MCE/VCE: half way between the shear row and the beam row (thy of Eq. 9-33, Q = 2 Mpe / e < V)
    L2 = 2.1 * Mpe / V
    eta = 12 * E * s.I33 / (L2 ** 2 * (E / 2.6) * 0.368 * 0.008)  # Eq. 9-4 with As (d - 2tf) tw
    Q = min(V, 2 * Mpe / L2)
    thy = Q * L2 ** 2 * (1 + eta) / (12 * E * s.I33)
    beam = (9 * thy, 11 * thy, 0.6, 0.25 * 9 * thy, 9 * thy, 11 * thy)  # line 1: compact (bf/2tf 6.25, h/tw 46)
    sh = (0.075, 0.085, 0.8, 0.0025, 0.07, 0.08)
    want = tuple(x + 0.5 * (y - x) for x, y in zip(sh, beam))
    My2, v2, _ = S.beam_17(s, Fye, L2)
    assert v2 == pytest.approx(want, rel=1e-9) and My2 == pytest.approx(Q * L2 / 2)
    # long enough: the beam row as before
    assert "Table 9-7.1" in S.beam_17(s, Fye, 3.0 * Mpe / V)[2]


def test_short_column_link_rows_with_axial_force():
    from structstudio.design import hinges_steel41 as S
    s = _isec()
    Fye = 1.1 * FY
    Pye = s.A * Fye
    P = 0.3 * Pye
    Z = 0.2 * 0.016 * (0.4 - 0.016) + 0.008 * 0.368 ** 2 / 4
    Mpce = 9.0 / 8.0 * Z * Fye * (1 - 0.3)  # Eq. 9-7
    V = 0.6 * Fye * 0.368 * 0.008 * math.sqrt(1 - 0.3 ** 2)  # Eq. 9-34, p > 0.2
    L = 1.0 * Mpce / V
    My, vals, _row = S.column_17(s, Fye, L, P, stiffeners=3)
    f = 1 - 5.0 / 3.0 * 0.3
    assert vals == pytest.approx(tuple(x * f for x in (0.225, 0.255, 1.2, 0.0075, 0.21, 0.24)))
    assert My == pytest.approx(V * L / 2)


def test_inplane_axis_of_a_brace():
    from structstudio.design.hinges_dpt1303 import inplane_axis
    from structstudio.model.model import Model
    m = Model("b", "kN m")
    m.add_point(0, 0, 0, name="A")
    m.add_point(4, 0, 3, name="B")
    from structstudio.model.objects import Frame
    m.frames["D"] = Frame("D", "A", "B", "X", type="Brace")
    assert inplane_axis(m, "D") == "3"
    m.frames["D"].angle = 90.0
    assert inplane_axis(m, "D") == "2"
