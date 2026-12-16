"""(2026-12-16) Interaction diagram of an encased composite column (AISC 360): the plastic stress
distribution (I1.2a), the length effects of I2.1b, the design curve of Commentary I5 Method 2
simplified, and Appendix 8's B1 / B2 for its slenderness.

The section (as test_composite_rebar_20261216): 600 x 600 concrete (f'c 28 MPa, E 25 GPa - no unit
weight, so the material's E), H300x300x10x15 of S275 at the middle (flanges across local 2),
12 bars DB20 SD40 (4 per face), cover 40 mm, ties RB10.  Hand values from the edition's equations."""
import math
import os
import sys

import numpy as np
import pytest
from PySide6 import QtWidgets

sys.path.insert(0, os.path.dirname(__file__))
from test_composite_rebar_20261216 import _bars, _src  # noqa: E402

from structstudio.design import composite as CP  # noqa: E402
from structstudio.design import interaction as IA  # noqa: E402
from structstudio.design import slenderness as SL  # noqa: E402
from structstudio.model.design import ColumnSlenderness  # noqa: E402

FC, FY, FYS = 28e6, 275e6, 400e6
D, BF, TF, TW = 0.3, 0.3, 0.015, 0.01
AS = 2 * BF * TF + (D - 2 * TF) * TW
ZX = BF * TF * (D - TF) + TW * (D - 2 * TF) ** 2 / 4  # plastic modulus about the strong axis
IX = BF * D ** 3 / 12 - (BF - TW) * (D - 2 * TF) ** 3 / 12


def _model():
    m = _src()
    m.frames["C0"].rebar = _bars(long_material="SD40", tie_material="SR24")
    return m


def test_section_and_axial_strengths():
    m = _model()
    s = CP.column_section(m, "C0")
    Asr = sum(b[2] for b in s.bars)
    assert s.code == "AISC 360-22" and s.As == pytest.approx(AS) and len(s.bars) == 12
    assert Asr == pytest.approx(12 * math.pi * 0.02 ** 2 / 4)
    Ac = 0.36 - AS - Asr
    assert s.Pno == pytest.approx(FY * AS + FYS * Asr + 0.85 * FC * Ac)  # (I2-7)
    assert s.Pt == pytest.approx(-(FY * AS + FYS * Asr))  # (I2-8)
    assert CP._doubly_symmetric(s)
    # (EI)eff about M3: Es Is + Es Isr + C1 Ec Ic, C1 = 0.25 + 3 (As + Asr) / Ag <= 0.7 (I2-5, I2-6)
    Isr = sum(b[2] * b[0] ** 2 for b in s.bars)
    Ic = 0.6 ** 4 / 12 - IX - Isr
    C1 = min(0.25 + 3 * (AS + Asr) / 0.36, 0.7)
    EI = 200e9 * IX + 200e9 * Isr + C1 * 25e9 * Ic
    assert CP.EI_eff(s, "3") == pytest.approx(EI)
    Lc = 7.0
    Pe = math.pi ** 2 * EI / Lc ** 2
    Pn = s.Pno * 0.658 ** (s.Pno / Pe) if s.Pno / Pe <= 2.25 else 0.877 * Pe
    assert CP.axial_Pn(s, Lc, "3") == pytest.approx((Pn, Pe))  # (I2-2 / I2-3, I2-4)
    # 360-10: Es Is + 0.5 Es Isr + C1 Ec Ic, C1 = 0.1 + 2 As / (Ac + As) <= 0.3
    s.code = "AISC 360-10"
    C1 = min(0.1 + 2 * AS / (Ac + AS), 0.3)
    assert CP.EI_eff(s, "3") == pytest.approx(200e9 * IX + 0.5 * 200e9 * Isr + C1 * 25e9 * Ic)


def test_plastic_neutral_axis_at_the_middle_by_hand():
    """theta 0 (compression towards +y2), c = 300 mm: the steel and the bars give no axial force
    (bars at y2 = 0 count in compression); M3 = Fy Zx + Fysr sum |y2| A + 0.85 f'c (the concrete
    above the middle less the steel and bars in it) x its lever."""
    m = _model()
    s = CP.column_section(m, "C0")
    P, M2, M3 = CP.psd_point(s, 0.0, 0.3)
    comp = [b for b in s.bars if b[0] >= 0]
    tens = [b for b in s.bars if b[0] < 0]
    Ac_top = 0.6 * 0.3 - AS / 2 - sum(b[2] for b in comp)
    m_top = 0.6 * 0.3 * 0.15 - ZX / 2 - sum(b[2] * b[0] for b in comp)  # first moment about y2 = 0
    P_hand = 0.85 * FC * Ac_top + FYS * (sum(b[2] for b in comp) - sum(b[2] for b in tens))
    M3_hand = FY * ZX + FYS * sum(b[2] * abs(b[0]) for b in s.bars) + 0.85 * FC * m_top
    assert P == pytest.approx(P_hand) and M3 == pytest.approx(M3_hand) and M2 == pytest.approx(0.0, abs=1e-6)
    # all in compression: Pno; all in tension: Pt
    assert CP.psd_point(s, 0.0, 0.6)[0] == pytest.approx(s.Pno)
    assert CP.psd_point(s, 0.0, 0.0)[0] == pytest.approx(s.Pt)


def test_design_curve_method_2_simplified():
    m = _model()
    s = CP.column_section(m, "C0")
    sf = CP.composite_surface(s, lam=0.9)
    Pn, Mn = CP.meridian(sf, 0.0, False)
    MB = float(np.interp(0.0, Pn, Mn))
    P, M = CP.meridian(sf, 0.0, True)
    assert P.max() == pytest.approx(0.75 * 0.9 * s.Pno) and P.min() == pytest.approx(0.9 * s.Pt)
    assert float(np.interp(0.0, P, M)) == pytest.approx(0.9 * MB)
    # the vertical line from B'' up to C'': the moment of B'' up to 0.75 lambda P_C
    k = int(np.argmax(P > 0))
    assert M[k] == pytest.approx(0.9 * MB) and P[k] > 0
    PC = P[k] / (0.75 * 0.9)
    assert float(np.interp(PC, Pn, Mn)) == pytest.approx(MB, rel=1e-6)
    # never above the cross-section's own strength at the same axial load
    for p, mm in zip(P, M):
        if p > 0:
            assert mm <= float(np.interp(p, Pn, Mn)) * (1 + 1e-9)
    # D/C: the ray from the origin
    assert IA.ratio(sf, 0.5 * 0.75 * 0.9 * s.Pno, 0.0, 0.0) == pytest.approx(0.5)
    assert IA.ratio(sf, 0.0, 0.0, 0.45 * MB) == pytest.approx(0.5)


def test_design_surface_length_effects_from_the_slenderness_data():
    m = _model()
    s = CP.column_section(m, "C0")
    sf = IA.design_surface(m, "C0")
    lu = 3.0 - 0.6  # (the beam's depth at the top)
    Pn = min(CP.axial_Pn(s, lu, "3")[0], CP.axial_Pn(s, lu, "2")[0])
    assert sf.composite and sf.lam == pytest.approx(Pn / s.Pno) and "lambda" in sf.notes[0]
    m.design.slenderness.columns["C0"] = ColumnSlenderness(k2=2.0, k3=2.0)
    sf2 = IA.design_surface(m, "C0")
    Pn2 = min(CP.axial_Pn(s, 2 * lu, "3")[0], CP.axial_Pn(s, 2 * lu, "2")[0])
    assert sf2.lam == pytest.approx(Pn2 / s.Pno) and sf2.lam < sf.lam


def _analysed():
    from structstudio import analyze
    m = _model()
    for p in m.points.values():
        if p.z == 3:
            p.z = 8.0
    m.add_load_pattern("Dead", "Dead", 0.0)
    m.add_load_pattern("Live", "Live")
    m.add_load_pattern("W", "Wind")
    for n in ("Dead", "Live", "W"):
        m.add_linear_static_case(n, {n: 1.0})
    m.add_point_load("P0", "Live", (0, 0, -4000.0))
    m.add_point_load("P0", "W", (100.0, 0, 0))
    m.add_frame_distributed_load("B0", "Dead", 30.0)
    m.add_combination("U1", {"Dead": 1.2, "Live": 1.6})
    m.add_combination("U2", {"Dead": 1.2, "Live": 1.0, "W": 1.0})
    return m, analyze(m)


def _ends(r, case, k):
    ff = r.frame_forces("C0", case)
    return np.array([ff.forces[0, k], ff.forces[-1, k]]) * 1e3


def test_appendix_8_b1_and_b2():
    m, r = _analysed()
    s = CP.column_section(m, "C0")
    lu = 8.0 - 0.6
    m.design.slenderness.columns["C0"] = ColumnSlenderness(sway2=False, sway3=False)  # (set: not from Q)
    res = {x.combo: x for x in SL.magnified(m, r, "C0")}
    a = res["U2"].axes["3"]
    # nonsway: every moment is Mnt; B1 = Cm / (1 - Pr / Pe1), Pe1 = pi^2 (EI)eff / lu^2 (A-8-3, A-8-5)
    P = sum(f * -_ends(r, n, 0) for n, f in (("Dead", 1.2), ("Live", 1.0), ("W", 1.0)))
    M = sum(f * _ends(r, n, 5) for n, f in (("Dead", 1.2), ("Live", 1.0), ("W", 1.0)))
    Pe1 = math.pi ** 2 * CP.EI_eff(s, "3") / lu ** 2
    i = int(np.argmin(np.abs(M)))
    Cm = 0.6 - 0.4 * (-(M[i] / M[1 - i]))
    B1 = max(1.0, Cm / (1 - P.max() / Pe1))
    assert (a.Pc, a.Cm, a.delta) == pytest.approx((Pe1, Cm, B1)) and a.Mc == pytest.approx(B1 * np.abs(M).max())
    assert a.M2min == 0.0  # (no minimum moment in AISC 360)
    # sway about M3: Mr = B1 Mnt + B2 Mlt (A-8-1), Pr = Pnt + B2 Plt (A-8-2)
    for c in ("C0", "C6", "C12"):
        m.design.slenderness.columns[c] = ColumnSlenderness(sway3=True)
    a = {x.combo: x for x in SL.magnified(m, r, "C0")}["U2"].axes["3"]
    assert a.sway and a.delta_s > 1.0 and "P_story / Pe_story" in a.notes[0]
    Mnt = 1.2 * _ends(r, "Dead", 5) + 1.0 * _ends(r, "Live", 5)
    Mlt = _ends(r, "W", 5)
    Pr = (1.2 * -_ends(r, "Dead", 0) + 1.0 * -_ends(r, "Live", 0) + a.delta_s * -_ends(r, "W", 0)).max()
    i = int(np.argmin(np.abs(Mnt)))
    Cm = 0.6 - 0.4 * (-(Mnt[i] / Mnt[1 - i]))
    B1 = max(1.0, Cm / (1 - Pr / Pe1))
    assert a.delta == pytest.approx(B1) and a.Mc == pytest.approx(np.abs(B1 * Mnt + a.delta_s * Mlt).max())


@pytest.fixture(scope="module")
def app():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_window_composite(app):
    from structstudio.app.interaction_dialog import InteractionDialog
    m, r = _analysed()
    dl = InteractionDialog(m, ["C0"], r)
    assert dl.surface.composite and "encased composite, AISC 360-22" in dl.info.text()
    assert dl.table.rowCount() == 2 and dl.sketch.sec.steel and dl.plot.curves
    lam = dl.surface.lam
    dl.k3.setValue(2.0)  # the length effects follow k
    assert dl.surface.lam < lam
    dl.sketch.grab()
    dl.view3d.resize(400, 300)
    dl.view3d.grab()
    dl.close()
