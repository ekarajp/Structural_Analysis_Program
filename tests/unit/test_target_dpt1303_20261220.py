"""Target displacement of a pushover by DPT 1303-57 Eq. 5.3-8 (owner, 20 Dec 2026), against hand
calculation: the idealised curve of Figure 5.3-1 (0.6 Vy secant, equal areas), Te (Eq. 5.3-7),
R (Eq. 5.3-9), C1, C2 and the iteration on the point considered."""
from __future__ import annotations

import math
import os
import sys

import pytest

from structstudio.design import target_dpt1303 as TD


def test_a_bilinear_curve_idealises_to_itself():
    D, V = [0.0, 0.01, 0.05], [0.0, 100.0, 120.0]
    b = TD.idealise(D, V)
    assert b.Vy == pytest.approx(100.0, rel=1e-6) and b.Ke == pytest.approx(1e4, rel=1e-6)
    assert b.Dy == pytest.approx(0.01, rel=1e-6) and (b.Dd, b.Vd) == (0.05, 120.0)
    assert b.alpha1 == pytest.approx((20.0 / 0.04) / 1e4, rel=1e-6)


def test_equal_areas_on_a_curved_curve():
    """V = 100 (1 - exp(-D / 0.01)): Vy from equal areas; the bilinear's area equals the curve's."""
    D = [i * 0.0005 for i in range(201)]
    V = [100 * (1 - math.exp(-d / 0.01)) for d in D]
    b = TD.idealise(D, V)
    area_curve = TD._area(D, V, b.Dd)
    area_bil = 0.5 * b.Vy * b.Dy + 0.5 * (b.Vy + b.Vd) * (b.Dd - b.Dy)
    assert area_bil == pytest.approx(area_curve, rel=1e-6)
    # Ke is the secant at 0.6 Vy
    d06 = -0.01 * math.log(1 - 0.6 * b.Vy / 100)
    assert b.Ke == pytest.approx(0.6 * b.Vy / d06, rel=1e-3)


def test_coefficients_by_hand():
    a, C1, C2 = TD.coefficients(0.5, 1.8, "D")
    assert a == 60.0 and C1 == pytest.approx(1 + 0.8 / (60 * 0.25)) and C2 == pytest.approx(1 + (0.8 / 0.5) ** 2 / 800)
    # Te < 0.2 s: C1 at 0.2 s; Te > 1 s: C1 = 1; Te >= 0.7 s: C2 = 1
    assert TD.coefficients(0.1, 2.0, "B")[1] == pytest.approx(1 + 1.0 / (130 * 0.04))
    assert TD.coefficients(1.2, 3.0, "C")[1:] == (1.0, 1.0)
    assert TD.coefficients(0.8, 3.0, "C")[2] == 1.0


def test_target_displacement_by_hand():
    """Bilinear curve Vy 100 at 0.01, Ki = Ke, Ti 0.5 s -> Te 0.5; Sa 0.4 g; W 500 -> Vy/W 0.2;
    Cm 0.9 -> R 1.8; soil D; C0 1.3; dt = C0 C1 C2 Sa Te^2 / (4 pi^2) g."""
    D, V = [0.0, 0.01, 0.2], [0.0, 100.0, 140.0]
    r = TD.target_displacement(D, V, Ti=0.5, W=500.0, sa_of=lambda T: 0.4, soil="D", C0=1.3, Cm=0.9)
    C1 = 1 + 0.8 / (60 * 0.25)
    C2 = 1 + (0.8 / 0.5) ** 2 / 800
    dt = 1.3 * C1 * C2 * 0.4 * 0.25 / (4 * math.pi ** 2) * 9.80665
    assert r.Te == pytest.approx(0.5, rel=1e-6) and r.R == pytest.approx(1.8, rel=1e-6)
    assert r.dt == pytest.approx(dt, rel=1e-6)
    # Dd: the lower of the peak (0.2) and dt -> idealised up to dt
    assert r.bilinear.Dd == pytest.approx(r.dt, rel=1e-5)


def test_long_period_uses_cm_1():
    D, V = [0.0, 0.1, 0.5], [0.0, 100.0, 105.0]
    r = TD.target_displacement(D, V, Ti=1.5, W=1000.0, sa_of=lambda T: 0.2, soil="E", C0=1.2, Cm=0.8)
    assert r.Cm == 1.0 and r.C1 == 1.0 and r.C2 == 1.0
    assert r.R == pytest.approx(0.2 / (r.bilinear.Vy / 1000.0), rel=1e-9)


# ------------------------------------------------------------------ the window
@pytest.fixture(scope="module")
def app():
    from PySide6 import QtWidgets
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_pushover_window_target(app):
    sys.path.insert(0, os.path.dirname(__file__))
    from test_hinges_dpt1303_20261220 import _portal
    from structstudio import analyze
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    from structstudio.design import hinges_dpt1303 as HD
    m = _portal()
    grav = HD.gravity_forces(m, HD.gravity_case_loads(m))
    HD.apply(m, HD.auto_hinges(m, list(m.frames), HD.AutoOptions(), grav), HD.AutoOptions())
    HD.setup_cases(m, HD.CaseOptions(directions=("+X",), n_steps=30))
    doc = Document(m)
    doc.results = analyze(m, ["Modal", "NLGRAV", "PUSH+X"])
    d = HG.PushoverCurveDialog(doc)
    md = doc.results.cases["Modal"].modal
    k = max(range(md.n_modes), key=lambda i: md.mass_ratios[i, 0])
    assert d.t_cm.value() == pytest.approx(md.mass_ratios[k, 0], abs=1e-4)
    assert 0.5 < d.t_c0.value() < 2.0
    d.t_sa.setValue(0.25)
    r = d.calc_target()
    assert r is not None and r.Ti == pytest.approx(float(md.periods[k]))
    assert "Target displacement dt" in d.t_out.text()
    assert len(d.plot.series) == 2 and d.plot.marks[0][2] == "dt"
    # by hand from the result's own values
    assert r.dt == pytest.approx(r.C0 * r.C1 * r.C2 * r.Sa * r.Te ** 2 / (4 * math.pi ** 2) * 9.80665, rel=1e-9)


def test_dt_before_yield_keeps_the_peak_idealisation():
    """A small demand (dt before the curve yields): the idealisation to the peak is kept, said."""
    D, V = [0.0, 0.004, 0.008, 0.012, 0.016], [0.0, 151.6, 198.9, 203.9, 203.9]
    r = TD.target_displacement(D, V, Ti=0.3, W=3000.0, sa_of=lambda T: 0.05, soil="D", C0=1.0, Cm=1.0)
    assert r.R < 1 and any("before the curve yields" in n for n in r.notes)
    assert r.bilinear.Dd == pytest.approx(0.012)
