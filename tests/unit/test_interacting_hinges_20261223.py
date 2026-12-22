"""23 Dec 2026 (owner: finish what has documents) - interacting P-M hinges (CSI Analysis Reference Manual,
Isotropic P-M2-M3 Hinge): the interaction surface (AISC H1-1a/b with phi 1, ASCE 41-13 Eq. 9-4, ACI with phi 1,
a user surface made convex), plastic flow normal to it, the surface's size from the moment - rotation curve
interpolated at first yield and held energy-equivalent; the window.  Expected values worked out by hand."""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest
from PySide6 import QtWidgets

sys.path.insert(0, os.path.dirname(__file__))
from test_etabs_hinge_data_20261223 import _cant, _push  # noqa: E402

from structstudio.engine.nonlinear import pmm_hinge as PH  # noqa: E402
from structstudio.model.base import ModelError  # noqa: E402
from structstudio.model.nonlinear import HingeProperty  # noqa: E402

A = 2 * 0.2 * 0.016 + 0.368 * 0.008  # I 400 x 200 x 16 x 8, no fillets
Z33 = 0.2 * 0.016 * (0.4 - 0.016) + 0.008 * 0.368 ** 2 / 4
FY = 275e3


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _steps(res):
    return [res.hinge_results("PUSH", k)[0] for k in range(len(res.pushover_curve("PUSH")) - 1)]


def test_aisc_surface_vertices_and_gauge():
    S = PH.Surface(PH.aisc_h1(1000.0, 800.0, 50.0, 100.0), (1000.0, 50.0, 100.0), PH.COMP)
    # H1-1a in compression: P/Pc + 8/9 (M2/M2p + M3/M3p) = 1; H1-1b at small P: P/(2Pc) + ... = 1
    assert S.gauge(np.array([-0.5, 0.0, 0.5 * 9 / 8])) == pytest.approx(1.0)
    assert S.gauge(np.array([-0.1, 0.0, 0.95])) == pytest.approx(1.0)
    assert S.gauge(np.array([0.0, 0.5, 0.5])) == pytest.approx(1.0)  # (M2 + M3 = 1 at P = 0)
    assert S.gauge(np.array([0.8, 0.0, 0.0])) == pytest.approx(1.0)  # (tension: Pt 800 of the 1000 reference)


def test_p_m3_hinge_yields_on_h1_with_axial_flow():
    """Cantilever pushed with a vertical load 20 x the lateral one: the hinge yields where P/Py + 8/9 M/Mp = 1
    (P/Py >= 0.2), and keeps on it while the plastic flow, normal to the surface, shortens the column."""
    p = HingeProperty("HI", "P-M3", points=[(0.0, 1.0), (0.05, 1.0)], force_sf=0.0, deformation_sf=1.0,
                      yield_from_member=True, pm_surface="AISC H1", drop_after_e=False)
    m, top = _cant(p, steel=True, force=(1.0, 0, -20.0))
    rows = _steps(_push(m, top, 0.1, n=40))
    Py, Mp = A * FY, Z33 * FY
    yielded = [r for r in rows if r["State"] != "A to B"]
    assert yielded
    for r in yielded:
        assert -r["P"] / Py >= 0.2
        assert -r["P"] / Py + 8 / 9 * abs(r["M3"]) / Mp == pytest.approx(1.0, abs=1e-6)
    up = [r["U1Plastic"] for r in yielded]
    assert up[-1] < up[0] <= 0.0  # (shortening grows: the normal of the compression facet)
    # flow ratio: plastic axial / plastic rotation = (1/Py) / (8/9 / Mp)
    r0, r1 = yielded[0], yielded[-1]
    ratio = (r1["U1Plastic"] - r0["U1Plastic"]) / (abs(r1["PlasticDeformation"]) - abs(r0["PlasticDeformation"]))
    assert ratio == pytest.approx(-(1 / Py) / (8 / 9 / Mp), rel=1e-4)


def test_size_follows_the_curve_by_energy():
    """M2-M3 hinge bent about 3 only (no axial force, so the work is all M dR): the moment follows the curve,
    My (1 + 10 Rp) up to Rp 0.02, as the energy-equivalent size of the surface."""
    p = HingeProperty("HM", "M2-M3", points=[(0.0, 1.0), (0.02, 1.2), (0.05, 1.2)], force_sf=0.0,
                      deformation_sf=1.0, yield_from_member=True, pm_surface="AISC H1", drop_after_e=False)
    m, top = _cant(p, steel=True)
    rows = _steps(_push(m, top, 0.12, n=60))
    Mp = Z33 * FY
    for r in rows:
        rp = abs(r["PlasticDeformation"])
        if r["State"] != "A to B" and rp < 0.02:
            assert abs(r["M3"]) == pytest.approx(Mp * (1 + 10 * rp), rel=1e-6)
            assert abs(r["M2"]) <= 1e-6 * Mp
    assert any(abs(r["PlasticDeformation"]) > 0.005 for r in rows)


def test_curves_interpolated_at_first_yield():
    c = [{"P": -100.0, "angle": 90.0, "points": [(0.0, 1.0), (0.01, 1.1)], "acceptance": (0.002, 0.004, 0.006)},
         {"P": 0.0, "angle": 90.0, "points": [(0.0, 1.0), (0.03, 1.3)], "acceptance": (0.004, 0.008, 0.012)}]
    pts, acc = PH.interp_curve(c, -25.0, 90.0)
    assert pts[1] == pytest.approx([0.025, 1.25]) and acc == pytest.approx([0.0035, 0.007, 0.0105])
    pts, _acc = PH.interp_curve(c, -500.0, 90.0)  # (clamped)
    assert pts[1] == pytest.approx([0.01, 1.1])


def test_user_surface_made_convex_and_checked():
    pts = [(-10.0, 0.0, 0.0), (0.0, 0.0, 5.0), (0.0, 0.0, -5.0), (10.0, 0.0, 0.0), (-5.0, 0.0, 1.0)]
    S = PH.Surface(pts, (10.0, 1.0, 5.0), ("P", "M3"))
    assert S.pushed_in == [(-5.0, 0.0, 1.0)]
    with pytest.raises(ValueError):
        PH.Surface([(1.0, 0.0, 1.0), (2.0, 0.0, 1.0), (1.5, 0.0, 2.0)], (1.0, 1.0, 1.0), ("P", "M3"))


def test_asce_eq_9_4_is_one_plane_only():
    p = HingeProperty("HA", "IPMM", points=[(0.0, 1.0), (0.05, 1.0)], force_sf=0.0, deformation_sf=1.0,
                      yield_from_member=True, pm_surface="ASCE 41-13 Eq 9-4")
    m, top = _cant(p, steel=True)
    with pytest.raises(ModelError):
        _push(m, top, 0.05, n=5)
    # in its plane: M = 1.18 Mp (1 - P/Pye) <= Mp
    S = PH.Surface(PH.asce41_eq94(1000.0, 100.0, "M3"), (1000.0, 100.0, 100.0), ("P", "M3"))
    assert S.gauge(np.array([-0.5, 1.18 * 0.5])) == pytest.approx(1.0)
    assert S.gauge(np.array([-0.1, 1.0])) == pytest.approx(1.0)


def test_interacting_window_curves_and_store(app):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    p = HG.default_hinge("I1", "steel", "IPMM")
    # (changed on purpose 22 Dec 2026, owner: AISC 342-22 Eq. C3-4 in place of H1 for the two-axis steel hinges)
    assert p.pm_surface == "AISC 342-22" and p.yield_from_member and p.hysteresis == "Isotropic"
    assert HG.default_hinge("I2", "steel", "P-M3").pm_surface == "ASCE 41-13 Eq 9-4"
    assert HG.default_hinge("I3", "concrete", "P-M2").pm_surface == "ACI 318 phi 1"
    m, _top = _cant(HingeProperty("X", "M3", points=[(0.0, 1.0), (1.0, 1.0)], force_sf=1.0), steel=True)
    props = {"I1": p}
    d = HG.InteractingHingeDialog(Document(m), None, "I1", props)
    d.p_edit.setText("-500, 0")
    d.a_edit.setText("0, 90")
    d.set_grid()
    assert d.pick.count() == 4
    d.pick.setCurrentIndex(3)
    d.tab.item(1, 0).setText("1.3")
    d.copy_all()
    d.typed.setChecked(True)
    for w, v in zip(d.st, (1000.0, 900.0, 50.0, 120.0)):
        w.setValue(v)
    d.axial_h.setChecked(False)
    d.accept()
    q = props["I1"]
    assert len(q.pm_curves) == 4 and all(c["points"][1][1] == pytest.approx(1.3) for c in q.pm_curves)
    assert not q.yield_from_member and tuple(q.pm_strengths) == (1000.0, 900.0, 50.0, 120.0)
    assert q.pm_axial_hardening is False
    q2 = q.convert_units(m.units, m.units)
    assert q2.pm_curves[0]["P"] == pytest.approx(-500.0)


def test_typed_strengths_and_model_round_trip():
    from structstudio import Model
    p = HingeProperty("HT", "P-M3", points=[(0.0, 1.0), (0.05, 1.0)], force_sf=0.0, deformation_sf=1.0,
                      pm_surface="AISC H1", pm_strengths=(A * FY, A * FY, 1.0, Z33 * FY), drop_after_e=False)
    m, top = _cant(p, steel=True, force=(1.0, 0, -20.0))
    m2 = Model.from_dict(m.to_dict())
    rows = _steps(_push(m2, top, 0.1, n=40))
    Py, Mp = A * FY, Z33 * FY
    r = rows[-1]
    assert -r["P"] / Py + 8 / 9 * abs(r["M3"]) / Mp == pytest.approx(1.0, abs=1e-6)
    assert math.isclose(m2.hinge_properties["HT"].pm_strengths[3], Z33 * FY)


def test_aci_surface_of_a_concrete_column_against_the_section_check():
    """The hull of the sampled nominal surface: at a few axial forces, its radius along +M3 within 2 % of the
    section's own nominal moment there (design.hinges_dpt1303.mn_at, the same ACI block)."""
    from test_hinges_dpt1303_20261220 import _portal
    from structstudio.design.hinges_dpt1303 import mn_at
    from structstudio.design.interaction import column_section
    m = _portal()
    pts, ref = PH.aci_points(m, "C0")
    S = PH.Surface(pts, ref, PH.COMP)
    cs = column_section(m, "C0")
    for Pc in (0.0, 0.2 * ref[0], 0.4 * ref[0]):
        mn = mn_at(cs, Pc, 0.0)
        # the moment on the surface at this P along +M3: solve gauge(P, M) = 1 for M
        lo, hi = 0.0, 10 * mn
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if S.gauge(np.array([-Pc / ref[0], 0.0, mid / ref[2]])) < 1.0:
                lo = mid
            else:
                hi = mid
        assert lo == pytest.approx(mn, rel=0.02), (Pc, lo, mn)
