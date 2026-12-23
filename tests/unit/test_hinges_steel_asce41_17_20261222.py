"""22 Dec 2026 - hinges from the documents Codex gathered (standards-copy/Claude-Hinge-20261222, read from
the page images): steel beams and columns by ASCE 41-13 Table 9-6 (PCL by AISC 360-10 E3) and by ASCE 41-17
Table 9-7.1 with its Errata 1; concrete columns by ASCE 41-17 Tables 10-8 / 10-9 and beams by its Table
10-7; Convert Auto To User Prop.  Every expected value is worked out here by hand from the printed
equations and the plate dimensions - not from the code tested."""
from __future__ import annotations

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))

E, NU, FY = 200e9, 0.3, 275e6
KSI = 6.894757e6


def _sec(d=0.4, bf=0.2, tf=0.016, tw=0.008):
    from structstudio.design.hinges_steel41 import ISection
    A = 2 * bf * tf + (d - 2 * tf) * tw
    I33 = (bf * d ** 3 - (bf - tw) * (d - 2 * tf) ** 3) / 12
    I22 = (2 * tf * bf ** 3 + (d - 2 * tf) * tw ** 3) / 12
    return ISection(d, bf, tf, tw, 0.0, A, I33, I22, 5.0 / 6.0 * 2 * bf * tf, E, E / (2 * (1 + NU)), FY)


def _z33(d, bf, tf, tw):
    return bf * tf * (d - tf) + tw * (d - 2 * tf) ** 2 / 4


# ------------------------------------------------------------------ ASCE 41-13 (Table 9-6)
def test_41_13_compact_beam_line_a():
    from structstudio.design import hinges_steel41 as S
    s = _sec()
    Fye = 1.10 * FY
    k = math.sqrt(Fye / KSI)  # 52/sqrt(Fye) with Fye in ksi
    assert 0.2 / 0.032 * k <= 52 and (0.4 - 0.032) / 0.008 * k <= 418  # line a, by hand
    L = 6.0
    My, v, _row = S.beam_13(s, Fye, L)
    Z = _z33(0.4, 0.2, 0.016, 0.008)
    thy = Z * Fye * L / (6 * E * s.I33)  # Eq. 9-1
    assert My == pytest.approx(Z * Fye, rel=1e-12)  # Eq. 9-3
    assert v == pytest.approx((9 * thy, 11 * thy, 0.6, 1 * thy, 9 * thy, 11 * thy), rel=1e-9)


def test_41_13_beam_between_lines_takes_the_lower_interpolation():
    from structstudio.design import hinges_steel41 as S
    Fye = 1.10 * FY
    k = math.sqrt(Fye / KSI)
    lam = (52 + 65) / 2 / k  # the flange midway between lines a and b; the web compact
    tf = 0.2 / (2 * lam)
    s = _sec(tf=tf)
    assert s.lam_w * k <= 418
    _My, v, row = S.beam_13(s, Fye, 6.0)
    thy = _z33(0.4, 0.2, tf, 0.008) * Fye * 6.0 / (6 * E * s.I33)
    # halfway: a (9+4)/2, b (11+6)/2, c (0.6+0.2)/2, IO (1+0.25)/2, LS (9+3)/2, CP (11+4)/2
    assert v == pytest.approx((6.5 * thy, 8.5 * thy, 0.4, 0.625 * thy, 6 * thy, 7.5 * thy), rel=1e-9)
    assert "interpolated" in row


def test_aisc_360_10_e3_pcl_by_hand():
    from structstudio.design import hinges_steel41 as S
    s = _sec(d=0.3, bf=0.3, tf=0.02, tw=0.012)  # nonslender (B4.1a): bf/2tf 7.5, h/tw 21.7
    KL = 4.0
    ry = math.sqrt(s.I22 / s.A)
    Fe = math.pi ** 2 * E / (KL / ry) ** 2  # E3-4
    assert FY / Fe <= 2.25
    Fcr = 0.658 ** (FY / Fe) * FY  # E3-2, FyLB = fy
    p, note = S.pcl_360_10(s, KL, KL)
    assert p == pytest.approx(Fcr * s.A, rel=1e-12) and "E3" in note
    # (23 Dec 2026, on purpose: E7 is now done - a slender web (B4.1a case 5: h/tw 92 > 1.49 sqrt(E/Fy)) gives
    # Pn by AISC 360-10 E7 instead of a refusal; worked here: Qs 1 (bf/2tf 6.25 <= 0.56 sqrt(E/Fy)), Qa by
    # E7-16, E7-17 with f = Fcr at Q = 1, Fcr by E7-2, each axis, the lower)
    s4 = _sec(tw=0.004)
    h, tw = 0.4 - 2 * 0.016, 0.004
    out = []
    for I in (s4.I22, s4.I33):
        Fe_ = math.pi ** 2 * E / (KL / math.sqrt(I / s4.A)) ** 2
        f = 0.658 ** (FY / Fe_) * FY if FY / Fe_ <= 2.25 else 0.877 * Fe_
        be = min(1.92 * tw * math.sqrt(E / f) * (1 - 0.34 / (h / tw) * math.sqrt(E / f)), h)
        Q = (s4.A - (h - be) * tw) / s4.A
        out.append((Q * 0.658 ** (Q * FY / Fe_) * FY if Q * FY / Fe_ <= 2.25 else 0.877 * Fe_) * s4.A)
    p4, note4 = S.pcl_360_10(s4, KL, KL)
    assert p4 == pytest.approx(min(out), rel=1e-9) and "E7" in note4 and "Q" in note4


def test_41_13_column_between_0_2_and_0_5_and_force_controlled():
    from structstudio.design import hinges_steel41 as S
    s = _sec(tw=0.012)  # compact for 0.2 <= P/PCL <= 0.5: bf/2tf 6.25, h/tw 30.7 (x sqrt(Fye ksi) < 52, 260)
    Fye = 1.10 * FY
    assert 0.368 / 0.012 * math.sqrt(Fye / KSI) <= 260
    PCL = 2.0e6
    P = 0.3 * PCL
    L = 3.5
    My, v, _row = S.column_13(s, Fye, L, P, PCL)
    Z = _z33(0.4, 0.2, 0.016, 0.012)
    Pye = s.A * Fye
    thy = Z * Fye * L / (6 * E * s.I33) * (1 - P / Pye)  # Eq. 9-2
    f = 1 - 5 / 3 * 0.3
    assert My == pytest.approx(min(1.18 * Z * Fye * (1 - P / Pye), Z * Fye), rel=1e-12)  # Eq. 9-4
    # line a (compact: 52 / 260), notes c, d, e
    assert v == pytest.approx((11 * f * thy, 17 * f * thy, 0.2, 0.25 * thy, 14 * f * thy, 17 * f * thy), rel=1e-9)
    with pytest.raises(S.SteelRefused, match="force controlled"):
        S.column_13(s, Fye, L, 0.51 * PCL, PCL)


# ------------------------------------------------------------------ ASCE 41-17 (Table 9-7.1, Errata 1)
def test_41_17_slender_beam_uses_the_errata_criteria():
    """Line 2: IO 0.25a, LS 0.75a, CP a - Errata 1 (p. 2): multiples of a, not footnote marks."""
    from structstudio.design import hinges_steel41 as S
    Fye = 1.10 * FY
    k = math.sqrt(E / Fye)
    tf = 0.2 / (2 * 0.40 * k)  # bf/2tf 0.40 sqrt(E/Fye) >= 0.38: line 2
    s = _sec(tf=tf)
    L = 6.0
    My, v, _row = S.beam_17(s, Fye, L)
    Mpe = _z33(0.4, 0.2, tf, 0.008) * Fye  # Eq. 9-6
    As = (0.4 - 2 * tf) * 0.008
    eta = 12 * E * s.I33 / (L ** 2 * s.G * As)  # Eq. 9-4
    thy = Mpe * L * (1 + eta) / (6 * E * s.I33)  # Eq. 9-1
    a = 4 * thy
    assert My == pytest.approx(Mpe, rel=1e-12)
    assert v == pytest.approx((a, 6 * thy, 0.2, 0.25 * a, 0.75 * a, a), rel=1e-9)


def test_41_17_compact_column_in_compression_line_1():
    from structstudio.design import hinges_steel41 as S
    s = _sec(tf=0.02, tw=0.012)
    Fye = 1.10 * FY
    Pye = s.A * Fye
    PG = 0.1 * Pye
    L = 3.5
    k = math.sqrt(E / Fye)
    hw, bt = (0.4 - 0.04) / 0.012, 0.2 / 0.04
    assert bt <= 0.30 * k and hw <= 2.45 * k * (1 - 0.71 * 0.1)  # line 1, by hand
    My, v, _row = S.column_17(s, Fye, L, PG)
    Lr = L / math.sqrt(s.I22 / s.A)
    a = 0.8 * (1 - 0.1) ** 2.2 / (0.1 * Lr + 0.8 * hw) - 0.0035
    b = 7.4 * (1 - 0.1) ** 2.3 / (0.5 * Lr + 2.9 * hw) - 0.006
    c = 0.9 - 0.9 * 0.1
    Mpe = _z33(0.4, 0.2, 0.02, 0.012) * Fye
    assert My == pytest.approx(Mpe * (1 - 0.1 / 2), rel=1e-12)  # Eq. 9-7, p < 0.2
    assert v == pytest.approx((a, b, c, 0.5 * a, 0.75 * b, b), rel=1e-9)


def test_41_17_column_elastic_above_0_6_and_in_tension():
    from structstudio.design import hinges_steel41 as S
    s = _sec(tf=0.02, tw=0.012)
    Fye = 1.10 * FY
    Pye = s.A * Fye
    with pytest.raises(S.SteelRefused, match="elastic for flexure"):
        S.column_17(s, Fye, 3.5, 0.61 * Pye)
    My, v, _row = S.column_17(s, Fye, 3.5, -0.3 * Pye)  # tension, |PG|/Pye 0.3: line 2
    Mpe = _z33(0.4, 0.2, 0.02, 0.012) * Fye
    Mpce = 9 / 8 * Mpe * (1 - 0.3)
    As = (0.4 - 0.04) * 0.012
    eta = 12 * E * s.I33 / (3.5 ** 2 * s.G * As)
    thy = Mpce * 3.5 * (1 + eta) / (6 * 1.0 * E * s.I33)  # tau_b 1 (p <= 0.5)
    f = 1 - 5 / 3 * 0.3
    a, b = 13.5 * f * thy, 16.5 * f * thy
    assert My == pytest.approx(Mpce, rel=1e-12)
    assert v == pytest.approx((a, b, 0.6 * f + 0.2, 0.25 * a, a, b), rel=1e-9)


# ------------------------------------------------------------------ ASCE 41-17 concrete
def test_41_17_column_equations_table_10_8_and_10_9():
    from structstudio.design import hinges_asce41 as A
    fc, fyt = 30e6, 400e6
    n, r, v = 0.3, 0.004, 0.5
    vals, row = A.column_params_17(n, r, v, fc, fyt)
    a = 0.042 - 0.043 * n + 0.63 * r - 0.023 * v
    b = 0.5 / (5 + n / 0.8 / r * fc / fyt) - 0.01
    assert vals == pytest.approx((a, max(b, a), 0.24 - 0.4 * n, min(0.15 * a, 0.005), 0.5 * max(b, a),
                                  0.7 * max(b, a)), rel=1e-12)
    assert "Table 10-8" in row
    vals9, row9 = A.column_params_17(n, r, v, fc, fyt, spiral=True)
    a9 = 0.06 - 0.06 * n + 1.3 * r - 0.037 * v
    b9 = 0.65 / (5 + n / 0.8 / r * fc / fyt) - 0.01
    assert vals9[:2] == pytest.approx((a9, max(b9, a9)), rel=1e-12) and "Table 10-9" in row9
    # note a: n = 0.6 -> b halfway down from its value at 0.5 to 0 at 0.7 (not below a)
    v6, _ = A.column_params_17(0.6, r, v, fc, fyt)
    a6 = 0.042 - 0.043 * 0.6 + 0.63 * r - 0.023 * v
    b5 = 0.5 / (5 + 0.5 / 0.8 / r * fc / fyt) - 0.01
    assert v6[1] == pytest.approx(max(0.5 * b5, a6), rel=1e-12)
    # note b: the acceptance with n not below 0.1; rho_t at most 0.0175 (0.0075 not anchored); VyE/VCol0E >= 0.2
    v0, _ = A.column_params_17(0.0, r, 0.1, fc, fyt)
    b01 = 0.5 / (5 + 0.1 / 0.8 / r * fc / fyt) - 0.01
    a0 = 0.042 + 0.63 * r - 0.023 * 0.2
    assert v0[0] == pytest.approx(a0) and v0[4] == pytest.approx(0.5 * max(b01, a0))
    hi, row_hi = A.column_params_17(n, 0.03, v, fc, fyt, anchored=False)
    assert hi[0] == pytest.approx(0.042 - 0.043 * n + 0.63 * 0.0075 - 0.023 * v) and "taken 0.0075" in row_hi
    with pytest.raises(ValueError, match="0.0005"):
        A.column_params_17(n, 0.0004, v, fc, fyt)


def test_41_17_vcol0_alpha_and_beam_table():
    from structstudio.design import hinges_asce41 as A
    av, fyt, d, fc, Ag = 2 * 78.5e-6, 400e6, 0.4, 30e6, 0.25
    s = 0.875 * d  # alpha_Col halfway between s/d 0.75 and 1.0
    v = A.vcol0_17(av, fyt, d, s, fc, 3.0, 1.0e6, Ag)
    sq = math.sqrt(30.0)
    want = 0.5 * av * fyt * d / s + (0.5 * sq / 3.0 * math.sqrt(1 + 1.0e6 / (0.5 * Ag * sq * 1e6))) * 0.8 * Ag * 1e6
    assert v == pytest.approx(want, rel=1e-12)
    # Table 10-7 of 41-17 (p. 197): the row NC, <= 0, >= 6 (0.5)
    vals, row = A.beam_params("ASCE 41-17", 0.0, False, 6.0)
    assert vals == pytest.approx((0.01, 0.015, 0.2, 0.0015, 0.01, 0.015)) and "41-17 Table 10-7" in row


def test_41_17_gravity_is_eq_7_3():
    from structstudio.design import hinges_dpt1303 as HD
    from structstudio.model.loads import LoadPattern
    from test_rebar_qa import _model
    m = _model(xs=(0, 6), cols=(0, 6))
    m.load_patterns["D"] = LoadPattern("D", "Dead", 1.0)
    m.load_patterns["L"] = LoadPattern("L", "Live", 0.0)
    assert HD.gravity_case_loads(m, "ASCE 41-17") == {"D": 1.0, "L": 0.25}  # QD + QL (25 %)
    assert HD.gravity_case_loads(m) == {"D": 1.1, "L": pytest.approx(0.275)}  # unchanged otherwise


# ------------------------------------------------------------------ Auto, end to end, and Convert
def _steel_portal():
    from structstudio.model.loads import LoadPattern
    from structstudio.model.model import Frame, Model, Point
    from structstudio.model.properties import FrameSection, Material
    m = Model("st", "kN m")
    m.materials["S275"] = Material("S275", type="Steel", E=200e6, nu=0.3, fy=275e3, fu=430e3, weight_density=77.0)
    for n, (d, bf, tf, tw) in (("WB", (0.4, 0.2, 0.016, 0.008)), ("WC", (0.3, 0.3, 0.02, 0.012))):
        s = FrameSection(n, material="S275", shape="I", t3=d, t2=bf, tf=tf, tw=tw)
        s.update_properties()
        m.add_frame_section(s)
    m.points["Q0"] = Point("Q0", 0, 0, 0, restraints=(True,) * 6)
    m.points["Q6"] = Point("Q6", 6, 0, 0, restraints=(True,) * 6)
    m.points["P0"] = Point("P0", 0, 0, 3.5)
    m.points["P6"] = Point("P6", 6, 0, 3.5)
    m.frames["C0"] = Frame("C0", "Q0", "P0", "WC", type="Column", story="S1")
    m.frames["C6"] = Frame("C6", "Q6", "P6", "WC", type="Column", story="S1")
    m.frames["B0"] = Frame("B0", "P0", "P6", "WB", story="S1")
    m.load_patterns["Dead"] = LoadPattern("Dead", "Dead", 1.0)
    m.load_patterns["L"] = LoadPattern("L", "Other", 0.0)
    m.add_point_load("P0", "L", force=(1.0, 0, 0))
    return m


def _auto(m, std):
    from structstudio.design import hinges_dpt1303 as HD
    opt = HD.AutoOptions(standard=std)
    loads = HD.gravity_case_loads(m, std)
    grav = HD.gravity_forces(m, loads)
    rep = HD.auto_hinges(m, list(m.frames), opt, grav)
    return rep, opt


def test_auto_steel_portal_by_41_17_and_others_skip_saying_why():
    from structstudio.design import hinges_dpt1303 as HD
    m = _steel_portal()
    rep, opt = _auto(m, "ASCE 41-17")
    got = sorted((h.frame, h.dof, h.end) for h in rep.hinges)
    assert got == sorted([("B0", "M3", "I"), ("B0", "M3", "J")] + [(c, d, e) for c in ("C0", "C6")
                                                                     for d in ("M3", "M2") for e in ("I", "J")])
    assert not rep.skipped
    HD.apply(m, rep, opt)
    hp = m.hinge_properties["B0-M3-I"]
    assert hp.hysteresis == "Kinematic" and hp.source_info["member"] == "steel beam"
    # the beam: Mpe = Z Fye with Fye = 1.10 fy (kN m in the model)
    Z = _z33(0.4, 0.2, 0.016, 0.008)
    assert hp.force_sf == pytest.approx(Z * 1.10 * 275e3, rel=1e-9)
    for std, why in (("DPT 1303-57", "no table for steel"), ("ASCE 41-06", "AISC LRFD 1999"),
                     ("EN 1998-3", "Annex B")):
        rep2, _ = _auto(_steel_portal(), std)
        assert not rep2.hinges and all(why in w for _f, w in rep2.skipped), (std, rep2.skipped)


def test_convert_auto_to_user_keeps_the_analysis(qapp):
    """Converting every generated hinge of the steel portal to user properties gives the same pushover."""
    from structstudio import analyze
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    from structstudio.design import hinges_dpt1303 as HD

    def push(m):
        m.add_nonlinear_static_case("PUSH", {"L": 1.0}, control="Displacement", monitored_point="P0",
                                    monitored_dof="UX", target_displacement=0.15, n_steps=20,
                                    geometric_nonlinearity="None")
        r = analyze(m, ["PUSH"])
        rows = r.pushover_curve("PUSH")
        hinges = [(h["Hinge"], h["End"], round(h["PlasticDeformation"], 12)) for h in r.hinge_results("PUSH", -1)]
        return [(row["Displacement"], float(row["BaseForce"])) for row in rows], hinges

    m = _steel_portal()
    rep, opt = _auto(m, "ASCE 41-17")
    HD.apply(m, rep, opt)
    import copy
    before = push(copy.deepcopy(m))
    doc = Document(m)
    d = HG.HingeListDialog(doc)
    g = HG.GeneratedHingesDialog(m, doc=doc, on_convert=d.convert)
    assert not g.convert_btn.isHidden()  # (shown when on_convert is given)
    assert HG.GeneratedHingesDialog(m, doc=doc).convert_btn.isHidden()
    names = []
    for i in range(g.table.rowCount()):
        g.table.selectRow(i)
        names.append(g.convert())
    assert all(names) and "B0H1" in names and "C0H3" in names
    d.accept()
    assert [h.property for h in m.frames["B0"].hinges] == ["B0H1", "B0H2"]
    u = m.hinge_properties["B0H1"]
    assert not u.generated and not u.table and not u.pm_interaction and "converted_from" in u.source_info
    after = push(m)
    import numpy as np
    assert np.allclose(np.asarray(before[0], float), np.asarray(after[0], float), rtol=1e-9, atol=1e-9)
    assert [x[2] for x in before[1]] == pytest.approx([x[2] for x in after[1]], abs=1e-10)
    assert any(x[2] != 0 for x in after[1])  # (yielded: the curves were used)


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_auto_concrete_portal_by_41_17():
    """Beams by 41-17 Table 10-7, columns by Table 10-8 with VyE/VCol0E and NUD of Eq. 7-3; the rows say so."""
    from structstudio.design import hinges_dpt1303 as HD
    from test_qa_hingedisp_20261221 import _portal
    m = _portal()
    rep, opt = _auto(m, "ASCE 41-17")
    beams = [h for h in rep.hinges if h.frame == "B0"]
    cols = [h for h in rep.hinges if h.frame.startswith("C")]
    assert beams and cols and not rep.skipped
    assert all("41-17 Table 10-7" in h.row for h in beams)
    assert all("41-17 Table 10-8" in h.row and "VyE/VCol0E" in h.row for h in cols)
    for h in cols:
        a, b, c, io, ls, cp = h.params
        assert io == pytest.approx(min(0.15 * a, 0.005)) and cp >= ls > 0 and b >= a
    assert any("Eq. 7-3" in n for n in rep.notes) and any("Av/(bw s)" in n for n in rep.notes)
    HD.apply(m, rep, opt)
    assert m.hinge_properties[cols[0].name].source_info["standard"] == "ASCE 41-17"


# ------------------------------------------------------------------ box columns (note a) and steel shear
def _box(d=0.3, b=0.3, t=0.012):
    from structstudio.design.hinges_steel41 import ISection
    A = d * b - (d - 2 * t) * (b - 2 * t)
    I33 = (b * d ** 3 - (b - 2 * t) * (d - 2 * t) ** 3) / 12
    I22 = (d * b ** 3 - (d - 2 * t) * (b - 2 * t) ** 3) / 12
    return ISection(d, b, t, t, 0.0, A, I33, I22, 2 * b * t, E, E / (2 * (1 + NU)), FY, "Box")


def test_box_column_41_17_note_a_and_41_13():
    from structstudio.design import hinges_steel41 as S
    s = _box()
    Fye = 1.10 * FY
    Pye = s.A * Fye
    p = 0.1
    L = 3.5
    k = math.sqrt(E / Fye)
    bt = (0.3 - 2 * 0.012) / 0.012  # b/t: clear width (sharp corners)
    hw = bt
    My, v, row = S.column_17(s, Fye, L, p * Pye)
    Lr = L / math.sqrt(s.I22 / s.A)
    a1 = max(0.8 * (1 - p) ** 2.2 / (0.1 * Lr + 0.8 * hw) - 0.0035, 0)
    b1 = max(7.4 * (1 - p) ** 2.3 / (0.5 * Lr + 2.9 * hw) - 0.006, 0)
    a2 = max(1.2 * (1 - p) ** 1.2 / (1.4 * Lr + 0.1 * hw + 0.9 * bt) - 0.0023, 0)
    b2 = max(2.5 * (1 - p) ** 1.8 / (0.1 * Lr + 0.2 * hw + 2.7 * bt) - 0.0097, 0)
    v1 = (a1, b1, 0.9 - 0.9 * p, 0.5 * a1, 0.75 * b1, b1)
    v2 = (a2, b2, 0.5 - 0.5 * p, 0.5 * a2, 0.75 * b2, b2)
    tf = (bt - 0.55 * k) / ((1.12 - 0.55) * k)  # note a: 0.55 and 1.12 in place of 0.30 and 0.38
    tw = min(max((hw - 2.45 * k * (1 - 0.71 * p)) / (3.76 * k * (1 - 1.83 * p) - 2.45 * k * (1 - 0.71 * p)), 0), 1)
    assert 0 < tf < 1
    want = tuple(min(x + tf * (y - x), x + tw * (y - x)) for x, y in zip(v1, v2))
    assert v == pytest.approx(want, rel=1e-9) and "b/t" in row
    Mpe = (0.3 * 0.3 ** 2 - (0.3 - 0.024) * (0.3 - 0.024) ** 2) / 4 * Fye
    assert My == pytest.approx(Mpe * (1 - p / 2), rel=1e-12)
    # 41-13: b/t with 110 / 190 (note a), the web limits unchanged
    kk = math.sqrt(Fye / KSI)
    PCL = 3.0e6
    My13, v13, _r = S.column_13(s, Fye, L, 0.1 * PCL, PCL)
    thy = (0.3 * 0.3 ** 2 - 0.276 ** 3) / 4 * Fye * L / (6 * E * s.I33) * (1 - 0.1 * PCL / Pye)
    t13 = (bt * kk - 110) / 80
    la = (9, 11, 0.6, 1, 9, 11)
    lb = (4, 6, 0.2, 0.25, 3, 4)
    want13 = tuple((x + t13 * (y - x)) * (thy if i != 2 else 1) for i, (x, y) in enumerate(zip(la, lb)))
    assert hw * kk <= 300 and 0 < t13 < 1
    assert v13 == pytest.approx(want13, rel=1e-9)
    with pytest.raises(S.SteelRefused, match="columns only"):
        S.beam_17(s, Fye, 6.0)


def test_steel_shear_strengths_by_hand():
    from structstudio.design import hinges_steel41 as S
    Fye = 1.10 * FY
    s = _sec(tw=0.005)
    h_tw = (0.4 - 0.032) / 0.005
    r = math.sqrt(5.34 * E / Fye)
    V, how = S.shear_strength("ASCE 41-17", s, Fye, "M3")  # G2.1(b): Cv1 = 1.10 sqrt(kv E/Fy) / (h/tw)
    assert h_tw > 1.10 * r and V == pytest.approx(0.6 * Fye * 0.4 * 0.005 * 1.10 * r / h_tw, rel=1e-12)
    V2, _ = S.shear_strength("ASCE 41-17", _sec(), Fye, "M2")  # G6: 2 flanges, Cv2 1 (bf/2tf 6.25)
    assert V2 == pytest.approx(2 * 0.6 * Fye * 0.2 * 0.016, rel=1e-12)
    Vb, howb = S.shear_strength("ASCE 41-17", _box(), Fye, "M3")  # G4: Aw = 2 h t, h/t 23: Cv2 1
    assert Vb == pytest.approx(0.6 * Fye * 2 * 0.276 * 0.012, rel=1e-12) and "G4" in howb
    V13, how13 = S.shear_strength("ASCE 41-13", _sec(), Fye, "M3")  # Eq. 9-7: 0.6 Fye d tw
    assert (0.4 - 0.032) / 0.008 <= 418 / math.sqrt(FY / KSI) and V13 == pytest.approx(0.6 * Fye * 0.4 * 0.008)
    with pytest.raises(S.SteelRefused, match="AISC 341"):
        S.shear_strength("ASCE 41-13", _sec(tw=0.005), Fye, "M3")  # h/tw 73.6 > 418/sqrt(39.9) = 66.2


def test_performance_check_has_the_steel_shear():
    from structstudio import analyze
    from structstudio.design import hinges_dpt1303 as HD
    from structstudio.design import performance as PF
    m = _steel_portal()
    rep, opt = _auto(m, "ASCE 41-17")
    HD.apply(m, rep, opt)
    m.add_nonlinear_static_case("PUSH", {"L": 1.0}, control="Displacement", monitored_point="P0",
                                monitored_dof="UX", target_displacement=0.15, n_steps=20, geometric_nonlinearity="None")
    r = analyze(m, ["PUSH"])
    rows, _notes = PF.check(m, r, "PUSH", -1, 1)
    beam = next(x for x in rows if x.frame == "B0")
    assert beam.shear and all("G2.1(b)" in sc.how for _k, sc in beam.shear)
    col = next(x for x in rows if x.frame == "C0")
    hows = " ".join(sc.how for _k, sc in col.shear)
    assert "G2.1(b)" in hows  # (M3; M2 hinges, if any yielded, by G6)
    s = S41_sec(m, "B0")
    Vn = beam.shear[0][1].VR
    assert Vn == pytest.approx(0.6 * 1.10 * 275e6 * 0.4 * 0.008, rel=1e-9)  # Cv1 1: h/tw 46 <= 46.2


def S41_sec(m, f):
    from structstudio.design import hinges_steel41 as S
    fr = m.frames[f]
    sec = m.frame_sections[fr.section]
    return S.i_section(m, sec, m.materials[sec.material])


# ------------------------------------------------------------------ braces and BRBs (Table 9-7 / 9-8)
def _pn(s, Fy, KL):
    out = []
    for r in (math.sqrt(s.I22 / s.A), math.sqrt(s.I33 / s.A)):
        Fe = math.pi ** 2 * E / (KL / r) ** 2
        out.append((0.658 ** (Fy / Fe) * Fy if Fy / Fe <= 2.25 else 0.877 * Fe) * s.A)
    return min(out)


def test_brace_stocky_compact_by_hand():
    from structstudio.design import hinges_steel41 as S
    s = _sec(d=0.25, bf=0.25, tf=0.02, tw=0.014)  # compact I: bf/2tf 6.25, h/tw 15
    Fye = 1.10 * FY
    L = 1.5  # KL/r = 1.5 / ry well below 2.1 sqrt(E/Fy): stocky
    ry = math.sqrt(s.I22 / s.A)
    assert L / ry <= 2.1 * math.sqrt(E / FY)
    d = S.brace("ASCE 41-17", s, L, L, Fye)
    Pc, Pt = _pn(s, Fye, L), s.A * Fye
    dT, dc = Pt * L / (E * s.A), Pc * L / (E * s.A)
    assert d["Pc"] == pytest.approx(Pc, rel=1e-12) and d["Pt"] == pytest.approx(Pt, rel=1e-12)
    # compactness (341-16 D1.1, Ry 1): flange 6.25 <= 0.32 sqrt(E/Fy) 8.6, web 15 <= 1.57 sqrt(E/Fy) 42: factor 1
    assert d["c"] == pytest.approx((1 * dc, 8 * dc, 0.5, 0.5 * dc, 7 * dc, 8 * dc), rel=1e-9)
    assert d["t"] == pytest.approx((10 * dT, 13 * dT, 0.6, 0.5 * dT, 10 * dT, 13 * dT), rel=1e-9)


def test_brace_between_slender_and_stocky_and_modifiers():
    from structstudio.design import hinges_steel41 as S
    s = _box(d=0.2, b=0.2, t=0.01)
    Fye = 1.10 * FY
    r = math.sqrt(s.I22 / s.A)
    klr = 3.15 * math.sqrt(E / FY)  # halfway between 2.1 and 4.2 sqrt(E/Fy)
    KL = klr * r
    d = S.brace("ASCE 41-13", s, KL, KL, Fye, f26=False, tension_only=True)
    Pc = _pn(s, Fye, KL)
    dc = Pc * KL / (E * s.A)
    dT = s.A * Fye * KL / (E * s.A)
    # 41-13 compactness: HSS walls b/t 18 vs D1.1 (341-10) 0.55 sqrt(E/Fy) 14.8 and B4.1 1.40 sqrt(E/Fy) 37.7
    lam = (0.2 - 0.02) / 0.01
    k = math.sqrt(E / FY)
    cf = 1 - 0.5 * (lam - 0.55 * k) / (1.40 * k - 0.55 * k)
    st = (1, 7, 0.5, 0.5 * cf * 0.8, 6 * cf * 0.8, 7 * cf * 0.8)  # HSS stocky, note d then note b (x 0.8)
    sl = (0.5, 9, 0.3, 0.5 * 0.8, 7 * 0.8, 9 * 0.8)  # HSS slender, note b
    want = tuple(((x + y) / 2) * (dc if i != 2 else 1) for i, (x, y) in enumerate(zip(st, sl)))
    assert d["c"] == pytest.approx(want, rel=1e-9)
    # tension (HSS): note g x 0.8 except IO, note f / 2
    tw = (9, 11, 0.6, 0.5 / 2, 8 * 0.8 / 2, 11 * 0.8 / 2)
    assert d["t"] == pytest.approx(tuple(x * (dT if i != 2 else 1) for i, x in enumerate(tw)), rel=1e-9)


def test_brb_by_hand_and_strain_cap():
    from structstudio.design import hinges_steel41 as S
    A, Fy, Ry, L = 2.0e-3, 235e6, 1.2, 6.0
    EA = E * A
    d = S.brb("ASCE 41-17", A, Fy, Ry, 1.1, 1.4, L, EA, tested=False)
    Q = A * Fy * Ry
    dy = Q * L / EA
    assert d["Q"] == pytest.approx(Q) and d["vals"] == pytest.approx(
        (13.3 * 0.7 * dy, 13.3 * 0.7 * dy, 1.0, 3.0 * 0.7 * dy, 10 * 0.7 * dy, 13.3 * 0.7 * dy), rel=1e-9)
    assert 13.3 * dy + dy <= 0.025 * L  # (no cap here)
    short = S.brb("ASCE 41-17", A, 500e6, 1.2, 1.1, 1.4, 2.0, EA, tested=True)  # dy large: the 2.5 % cap
    dy2 = A * 500e6 * 1.2 * 2.0 / EA
    cap = 0.025 * 2.0 - dy2
    assert 13.3 * dy2 > cap and short["vals"][1] == pytest.approx(cap) and "note i" in short["notes"][0]
    with pytest.raises(S.SteelRefused, match="beta and omega"):
        S.brb("ASCE 41-17", A, Fy, Ry, 0.0, 0.0, L, EA, tested=False)


def _braced():
    m = _steel_portal()
    from structstudio.model.model import Frame
    from structstudio.model.properties import FrameSection
    s = FrameSection("HSS", material="S275", shape="Box", t3=0.15, t2=0.15, tf=0.008, tw=0.008)
    s.update_properties()
    m.add_frame_section(s)
    m.frames["D1"] = Frame("D1", "Q0", "P6", "HSS", type="Brace", story="S1")
    return m


def test_braced_frame_pushes_the_brace_to_its_strength():
    """Pushed to -X the diagonal Q0 -> P6 shortens: its P hinge yields at -PCE (B-C flat, Table 9-8); pushed to
    +X it lengthens to Pye. The engine's hinge force at the plateau is the expected strength, by hand."""
    from structstudio import analyze
    from structstudio.design import hinges_dpt1303 as HD
    for sign in (-1.0, 1.0):
        m = _braced()
        rep, opt = _auto(m, "ASCE 41-17")
        HD.apply(m, rep, opt)
        hp = m.hinge_properties["D1-P"]
        assert hp.dof == "P" and hp.points_neg is not None
        # (to the plateau B-C, not past C: slender in compression, a = 0.5 Delta_c ~ 2 mm; in tension a = 9
        # Delta_T ~ 0.09 m)
        m.add_nonlinear_static_case("PUSH", {"L": sign}, control="Displacement", monitored_point="P0",
                                    monitored_dof="UX", target_displacement=sign * (0.03 if sign > 0 else 0.008),
                                    n_steps=20, geometric_nonlinearity="None")
        r = analyze(m, ["PUSH"])
        row = next(x for x in r.hinge_results("PUSH", -1) if x["Hinge"] == "D1-P")
        sec = m.frame_sections["HSS"]
        from structstudio.design import hinges_steel41 as S
        s = S.i_section(m, sec, m.materials["S275"])
        Fye = 1.10 * 275e6
        L = math.hypot(6.0, 3.5)
        want = s.A * Fye if sign > 0 else _pn(s, Fye, L)
        assert row["State"] != "A to B"
        assert abs(row["Force"]) * 1e3 == pytest.approx(want, rel=2e-3)  # (kN in the model)
        assert (row["Force"] > 0) == (sign > 0)



def test_braced_frame_compression_drops_to_the_residual():
    """Pushed past a (0.5 Delta_c, slender HSS): the brace force falls to c PCE = 0.3 PCE (Table 9-8), by hand;
    the hinge's hysteresis is Takeda (the engine's Kinematic is symmetric and would ignore the - side)."""
    from structstudio import analyze
    from structstudio.design import hinges_dpt1303 as HD
    from structstudio.design import hinges_steel41 as S
    m = _braced()
    rep, opt = _auto(m, "ASCE 41-17")
    HD.apply(m, rep, opt)
    assert m.hinge_properties["D1-P"].hysteresis == "Takeda"
    m.add_nonlinear_static_case("PUSH", {"L": -1.0}, control="Displacement", monitored_point="P0",
                                monitored_dof="UX", target_displacement=-0.012, n_steps=20,
                                geometric_nonlinearity="None")
    r = analyze(m, ["PUSH"])
    row = next(x for x in r.hinge_results("PUSH", -1) if x["Hinge"] == "D1-P")
    s = S.i_section(m, m.frame_sections["HSS"], m.materials["S275"])
    Pc = _pn(s, 1.10 * 275e6, math.hypot(6.0, 3.5))
    assert row["State"] in ("C to D", "D to E") and -row["Force"] * 1e3 == pytest.approx(0.3 * Pc, rel=2e-3)


def test_a_brb_of_a_plate_core_hardens_more_in_compression():
    """(23 Dec 2026.  Before: a plate core refused, and with equal B the compression side lost its beta.)  ASCE 41 9.5.4.3.3:
    C at omega QCE in tension, beta omega QCE in compression; pushed both ways the brace gives them."""
    import numpy as np
    from structstudio import Model, analyze
    from structstudio.design import hinges_dpt1303 as HD
    from structstudio.model import FrameSection
    from structstudio.model.nonlinear import NonlinearStaticCase
    m = Model("brb", "kN m")
    m.add_material("ST", E=200e6, nu=0.3)
    m.materials["ST"].type, m.materials["ST"].fy, m.materials["ST"].fu = "Steel", 345e3, 450e3
    s = FrameSection("CORE", material="ST", shape="Rectangle", t3=0.06, t2=0.05)
    s.update_properties()
    m.add_frame_section(s)
    m.add_point(0, 0, 0, restraints=[True] * 6, name="A")
    m.add_point(4, 0, 0, name="B", restraints=[False, True, True, True, True, True])
    m.add_frame("A", "B", "CORE", name="BR")
    m.frames["BR"].type = "Brace"
    o = HD.AutoOptions(standard="ASCE 41-17", brb=True, brb_beta=1.1, brb_omega=1.35, brb_tested=True, brace_ry=1.2)
    r = HD.auto_hinges(m, ["BR"], o)
    assert r.skipped == []
    HD.apply(m, r, o)
    p = m.hinge_properties[m.frames["BR"].hinges[0].property]
    Q = 0.003 * 345e3 * 1.2
    dy = Q * 4.0 / (200e6 * 0.003)
    assert p.force_sf == pytest.approx(Q) and p.hysteresis == "Kinematic"
    a = min(13.3 * dy, 0.025 * 4.0 - dy)
    assert p.points[1] == pytest.approx((a, 1.35)) and p.points_neg[1] == pytest.approx((a, 1.35 * 1.1))
    m.add_load_pattern("L", "Other", 0.0)
    m.add_point_load("B", "L", force=(1.0, 0, 0))
    peak = {}
    for name, d in (("T", 0.6 * a + dy), ("C", -(0.6 * a + dy))):
        m.load_cases[name] = NonlinearStaticCase(name, loads={"L": 1.0}, control="Displacement", monitored_point="B",
                                                 monitored_dof="UX", target_displacement=d, n_steps=20, geometric_nonlinearity="None")
    res = analyze(m, ["T", "C"])
    for name, h in (("T", 0.35), ("C", 0.485)):
        q = res.pushover_curve(name)[-1]
        F, u = abs(q["BaseForce"]), abs(q["Displacement"])  # (F / k + the plastic part on B - C)
        k = 200e6 * 0.003 / 4.0
        peak[name] = Q * (1 + h * (u - F / k) / a)
        assert F == pytest.approx(peak[name], rel=2e-3)
    assert peak["C"] > 1.03 * peak["T"]
    assert not any("positive side" in w for w in res.am.warnings)
