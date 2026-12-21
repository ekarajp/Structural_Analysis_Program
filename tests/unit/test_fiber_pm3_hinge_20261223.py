"""23 Dec 2026 (owner: finish what has documents) - the Fiber P-M3 hinge (CSI Analysis Reference Manual: fiber
hinges of type P-M3 - here as a frame hinge property): P and M3 from the fibers of the member's section and
bars, M2 elastic.  Against the Fiber P-M2-M3 hinge on the same column: the same when pushed about 3 (UX),
elastic when pushed about 2 (UY) where the P-M2-M3 hinge yields."""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_pm_hinges_20261221 import _column, app  # noqa: E402,F401

from structstudio import analyze  # noqa: E402
from structstudio.model.loads import LoadPattern  # noqa: E402
from structstudio.model.nonlinear import HingeProperty, NonlinearStaticCase  # noqa: E402


def _curve(m, case):
    return [c["BaseForce"] for c in analyze(m, ["G", case]).pushover_curve(case)]


def test_fiber_p_m3_same_as_p_m2_m3_about_3():
    a = _curve(_column(HingeProperty("F", "PMM", fiber_from_member=True), 500.0, target=0.04, n=10), "PX")
    b = _curve(_column(HingeProperty("F", "FPM3", fiber_from_member=True), 500.0, target=0.04, n=10), "PX")
    assert b == pytest.approx(a, rel=1e-6)


def test_fiber_p_m3_elastic_about_2():
    out = {}
    for dof in ("PMM", "FPM3"):
        m = _column(HingeProperty("F", dof, fiber_from_member=True), 500.0, target=0.08, n=10)
        m.load_patterns["LY"] = LoadPattern("LY", "Other", 0.0)
        m.add_point_load("P0", "LY", force=(0, 1.0, 0))
        m.load_cases["PY"] = NonlinearStaticCase("PY", {"LY": 1.0}, initial_case="G", control="Displacement",
                                                 monitored_point="P0", monitored_dof="UY", target_displacement=0.08,
                                                 n_steps=10, geometric_nonlinearity="None")
        out[dof] = (_curve(m, "PY"), m)
    fp, _m = out["FPM3"]
    pm, _m2 = out["PMM"]
    # P-M3: linear along UY (equal steps, equal force increments); P-M2-M3: yields (softer at the end)
    inc = [fp[i + 1] - fp[i] for i in range(1, len(fp) - 1)]
    assert max(inc) == pytest.approx(min(inc), rel=1e-6)
    assert pm[-1] < 0.9 * fp[-1]


def test_window_lists_fiber_p_m3(app):  # noqa: F811
    from structstudio.app import hinge_dialogs as HG
    assert ("Fiber P-M3", "FPM3") in HG.HINGE_TYPES and "Fiber P-M3" not in HG.HINGE_TYPE_PENDING
    assert HingeProperty("F", "FPM3").is_pmm
