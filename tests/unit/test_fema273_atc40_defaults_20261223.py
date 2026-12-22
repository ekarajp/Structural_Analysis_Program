"""23 Dec 2026 (owner: fix the limits - FEMA 273 and ATC-40 are on the NAS; our DPT code too) - ETABS's
Default For Added Hinges from FEMA 273 (Tables 5-4, 5-8, Eq. 5-8) and ATC-40 (Tables 9-6, 11-3), read from the
documents and checked against the page images; DPT 1303-57 as a start of our own; Use Yield Force / Displacement
of V2 / V3 hinges; a steel P hinge's compression side at the buckling strength; the material's Fye.  Expected
values worked out here from the documents' numbers and the section's plates."""
from __future__ import annotations

import math
import os
import sys

import pytest
from PySide6 import QtWidgets

from structstudio.model.nonlinear import HingeProperty

sys.path.insert(0, os.path.dirname(__file__))
from test_etabs_hinge_data_20261223 import E, L, _cant, _push  # noqa: E402


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_steel_defaults_are_fema_273_rows():
    from structstudio.app.hinge_dialogs import default_hinge
    m = default_hinge("A", "steel", "M2")
    # Table 5-4 beams a.: d 10, e 12 (total / yield) -> plastic 9, 11; c 0.6; 3 % of the elastic slope B-C
    assert m.dof == "M2" and m.points == [(0.0, 1.0), (9.0, 1.27), (9.0, 0.6), (11.0, 0.6)]
    assert m.acceptance == (1.0, 6.0, 8.0) and m.yield_from_member and m.use_yield_deformation
    p = default_hinge("B", "steel", "P")
    # Table 5-8 braces in tension: d 12, e 15, c 0.8; IO 1, LS 8, CP 10 / compression c. W or I: d 1, e 9, c 0.2
    assert p.points == [(0.0, 1.0), (11.0, 1.33), (11.0, 0.8), (14.0, 0.8)] and p.acceptance == (0.0, 7.0, 9.0)
    assert p.points_neg == [(0.0, 1.0), (0.0, 1.0), (0.0, 0.2), (8.0, 0.2)] and p.acceptance_neg == (0.0, 5.0, 7.0)
    assert p.compression_yield == "buckling"
    v = default_hinge("C", "steel", "V2")
    # link beam a.: d 16, e 18, c 0.8; IO 1.5, LS 12, CP 15
    assert v.points == [(0.0, 1.0), (15.0, 1.45), (15.0, 0.8), (17.0, 0.8)] and v.acceptance == (0.5, 11.0, 14.0)
    t = default_hinge("D", "steel", "T")
    # (changed on purpose 24 Dec 2026: the yield torque by AISC 360-16 H3 - Use Yield Torque; the curve still
    # ETABS's user one, no torsion curve in FEMA 273 nor in ETABS's defaults)
    assert t.yield_from_member and "H3" in t.source_info["defaults"]


def test_concrete_defaults_atc40_average_and_dpt_table():
    from structstudio.app.hinge_dialogs import default_hinge
    from structstudio.design import hinges_dpt1303 as HD
    c = default_hinge("A", "concrete", "M3")
    # Table 9-6 conforming rows: a (0.025 0.02 0.02 0.015), b (0.05 0.04 0.03 0.02); Table 11-3 primary
    a = (0.025 + 0.02 + 0.02 + 0.015) / 4
    b = (0.05 + 0.04 + 0.03 + 0.02) / 4
    assert c.points == [(0.0, 1.0), (pytest.approx(a), 1.1), (pytest.approx(a), 0.2), (pytest.approx(b), 0.2)]
    assert c.acceptance == pytest.approx((0.005, (0.02 + 0.01 + 0.01 + 0.005) / 4, (0.025 + 0.02 + 0.02 + 0.015) / 4))
    assert c.yield_from_member and c.hysteresis == "Takeda" and not c.table
    d = default_hinge("B", "dpt", "M3")
    vals, _row = HD.table_values(dict(HD.TABLE_DEFAULTS))
    assert d.table and d.points == HD.table_points(vals) and d.yield_from_member
    v = default_hinge("C", "concrete", "V2")
    assert v.yield_from_member and "Vc + Vs" in v.source_info["defaults"]


def test_type_window_follows_the_defaults_for_each_dof(app, monkeypatch):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    m, _top = _cant(HingeProperty("X", "M3", points=[(0.0, 1.0), (1.0, 1.0)], force_sf=1.0), steel=True)
    d = HG.HingeListDialog(Document(m))

    def defaults_exec(self):
        # (22 Dec 2026, changed on purpose - owner: the material, then the standard; the type window is under Other type)
        self.steel.setChecked(True)
        self.standard.setCurrentText("FEMA 273")
        self.members.setCurrentText("Other type...")
        return QtWidgets.QDialog.Accepted

    def type_exec(self):
        self.kind.setCurrentIndex(self.kind.findText("Axial P"))
        self.accept()
        return QtWidgets.QDialog.Accepted
    monkeypatch.setattr(HG.HingeDefaultsDialog, "exec", defaults_exec)
    monkeypatch.setattr(HG.HingeTypeDialog, "exec", type_exec)
    p = d.props[d.add()]
    assert p.dof == "P" and p.points[1] == (11.0, 1.33) and p.compression_yield == "buckling"
    dd = HG.HingeDefaultsDialog()
    dd.concrete.setChecked(True)
    dd.standard.setCurrentText("DPT 1303-57")
    assert dd.choice() == "dpt"


def _steel_frame(prop, fye=None):
    m, top = _cant(prop, steel=True)
    if fye is not None:
        m.materials["S"].fye = fye
    return m, top


def _steps(res, _n=None):
    """The hinge at every saved step of the push."""
    return [res.hinge_results("PUSH", k)[0] for k in range(len(res.pushover_curve("PUSH")) - 1)]


def test_use_yield_shear_fema_273_eq_5_8_with_the_materials_fye():
    """V2 of the I 400 x 200 x 16 x 8 (pushed along X: the column's 2 axis): Vy = 0.6 Fye d tw (h/tw 46 <=
    418/sqrt(Fy ksi)); Fye 300 MPa from the material (not fy x the hinge's factor 1.5); the yield displacement
    Vy / (12 E I / L^3): the hinge drops at that plastic displacement (C at 1.0)."""
    p = HingeProperty("HV", "V2", points=[(0.0, 1.0), (1.0, 1.0), (1.0, 0.2), (2.0, 0.2)], force_sf=0.0,
                      yield_from_member=True, use_yield_deformation=True, yield_factor=1.5, drop_after_e=False)
    m, top = _steel_frame(p, fye=300e3)
    Vy = 0.6 * 300e3 * 0.4 * 0.008
    I = m.frame_sections["B"].I33
    dy = Vy / (12 * E * I / L ** 3)
    n = 200
    rows = _steps(_push(m, top, 0.15, n=n), n)
    assert max(abs(r["Force"]) for r in rows) == pytest.approx(Vy, rel=1e-6)
    before = [abs(r["PlasticDeformation"]) for r in rows if r["State"] == "B to C"]
    after = [abs(r["PlasticDeformation"]) for r in rows if r["State"] == "C to D"]
    assert before and after and any(0 < abs(r["Force"]) < 0.5 * Vy for r in rows)
    assert max(before) <= dy * (1 + 1e-9) and min(after) >= dy * (1 - 1e-9)


def test_steel_p_compression_side_at_the_buckling_strength():
    """P hinge, Use Yield Force with Compression: Pcr - AISC E3 (phi 1, Fye 200 MPa so the web h/tw 46 is not
    slender (1.49 sqrt(E/Fy) 47.1), K 1, L 3 m, about the weak axis): Fe = pi^2 E / (L / ry)^2, Fcr = 0.658^(Fye/Fe) Fye, Pcr = Fcr A; the compression push stops there."""
    p = HingeProperty("HP", "P", points=[(0.0, 1.0), (10.0, 1.0)], force_sf=0.0, yield_from_member=True,
                      use_yield_deformation=True, compression_yield="buckling", drop_after_e=False,
                      hysteresis="Takeda")
    m, top = _cant(p, steel=True, force=(0, 0, -1.0))
    m.materials["S"].fye = 200e3
    sec = m.frame_sections["B"]
    A = 2 * 0.2 * 0.016 + 0.368 * 0.008
    I22 = 2 * 0.016 * 0.2 ** 3 / 12 + 0.368 * 0.008 ** 3 / 12
    ry = math.sqrt(I22 / A)
    Fe = math.pi ** 2 * E / (L / ry) ** 2
    assert 0.368 / 0.008 < 1.49 * math.sqrt(E / 200e3)
    Fcr = (0.658 ** (200e3 / Fe)) * 200e3 if 200e3 / Fe <= 2.25 else 0.877 * Fe
    Pcr = Fcr * A
    assert sec.A == pytest.approx(A, rel=1e-6)
    rows = _steps(_push(m, top, -0.02, n=100, dof="UZ"), 100)
    assert max(abs(r["Force"]) for r in rows) == pytest.approx(Pcr, rel=1e-6)
    assert Pcr < 200e3 * A  # (under A Fye: the tension side's yield)


def test_material_fye_saved_and_validated():
    from structstudio import Model
    m = Model("f", "kN m")
    m.add_material("S", E=E, nu=0.3)
    m.materials["S"].type = "Steel"
    m.materials["S"].fy = 275e3
    m.materials["S"].fye = -1.0
    errs = [e for e in m.validate() if "Fye" in str(e)]
    assert errs


def test_concrete_shear_yield_vc_plus_vs_by_hand():
    """Column C0 of the DPT portal (400 x 400, f'c 28 MPa, 3 DB20 a side, RB9 @ 0.15 SR24, cover 40):
    d = 400 - 40 - 9 - 20/2 = 341 mm; Vc = 0.17 sqrt(28) 0.4 x 0.341 MN; Vs = 2 x 63.6 mm2 x 240 MPa x 341 / 150."""
    from test_hinges_dpt1303_20261220 import _portal
    from structstudio.design.performance import concrete_shear_yield
    m = _portal()
    d = 0.4 - 0.04 - 0.009 - 0.010
    vc = 0.17 * math.sqrt(28.0) * 0.4 * d * 1e6
    vs = 2 * (math.pi * 9.0 ** 2 / 4 * 1e-6) * 240e6 * d / 0.15
    v, how = concrete_shear_yield(m, "C0", "I", "V2")
    assert v == pytest.approx(vc + vs, rel=1e-9) and "Vc" in how
