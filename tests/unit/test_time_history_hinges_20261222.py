"""Frame hinges in nonlinear time histories (22 Dec 2026, plan step 1).

Answers worked apart from the program:
* a single-storey cantilever (mass on top) with an elastic-perfectly-plastic hinge and no damping: the
  restoring force is m x the absolute acceleration of the mass, so |m a_abs| never exceeds My / L and
  reaches it once the hinge yields;
* with damping and a quiet tail the mass comes to rest: its residual displacement is the hinge's
  residual plastic rotation x L (the column elastic again);
* a small motion: the hinges stay rigid (A to B), and the response is the one of the same frame with
  no hinges;
* Auto hinges (ASCE 41-17) on steel moment / braced and concrete frames under a strong motion: the run
  ends, hinges go past B, and each hinge's end deformation lies between its minimum and maximum."""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

from structstudio import analyze  # noqa: E402
from structstudio.model.model import Model  # noqa: E402
from structstudio.model.nonlinear import HingeProperty, TimeHistoryLoad  # noqa: E402
from structstudio.model.properties import FrameSection  # noqa: E402

FIXED = (True,) * 6


def _motion(m, amp, T=0.6, dur=6.0, tail=0.0, dt=0.01):
    t = np.arange(0.0, dur + tail + 1e-9, dt)
    a = amp * np.sin(2 * math.pi * t / T) * np.minimum(t / 1.0, 1.0) * np.exp(-0.15 * t)
    a[t > dur] = 0.0
    m.add_time_history_function("GM", t, a)
    return len(t) - 1


def _cantilever(My, mass=20.0, k=4e3, L=3.0):
    m = Model("thc", "kN m")
    m.add_material("S", E=200e6, nu=0.3)
    I = k * L ** 3 / (3 * 200e6)
    m.add_frame_section(FrameSection.general("B", "S", A=1.0, I33=I, I22=I, J=I))
    a = m.add_point(0, 0, 0, restraints=FIXED)
    b = m.add_point(0, 0, L, mass=(mass, mass, 0))
    m.add_frame(a, b, "B", name="COL")
    m.add_hinge_property(HingeProperty("H", "M3", points=[(0.0, My), (0.5, My)], hysteresis="Kinematic",
                                       drop_after_e=False))
    m.assign_hinge("COL", "H", 0.0)
    return m, b


def test_epp_hinge_caps_the_restoring_force_without_damping():
    My, L, mass = 60.0, 3.0, 20.0
    m, top = _cantilever(My, mass, L=L)
    n = _motion(m, 8.0)
    m.add_time_history_case("TH", [TimeHistoryLoad("Acceleration", "UX", "GM", 1.0)], n_steps=n, dt=0.01,
                            damping="None", geometric_nonlinearity="None", monitor_points=[top.name])
    r = analyze(m, ["TH"])
    _, aa = r.time_history("TH", top.name, "UX", "absolute_acceleration")
    F = mass * np.abs(aa)
    assert F.max() <= My / L * 1.01  # (never above the hinge's strength)
    assert F.max() >= My / L * 0.99  # (and it yields)
    h = r.hinge_results("TH")[0]
    assert max(abs(h["MaxDeformation"]), abs(h["MinDeformation"])) > 0.0


def test_residual_drift_is_the_hinges_plastic_rotation_times_L():
    My, L, mass = 60.0, 3.0, 20.0
    m, top = _cantilever(My, mass, L=L)
    n = _motion(m, 8.0, tail=8.0)
    m.add_time_history_case("TH", [TimeHistoryLoad("Acceleration", "UX", "GM", 1.0)], n_steps=n, dt=0.01,
                            damping="Rayleigh", damping_ratio=0.05, damping_periods=(0.2, 1.0),
                            geometric_nonlinearity="None", monitor_points=[top.name])
    r = analyze(m, ["TH"])
    _, u = r.time_history("TH", top.name, "UX")
    h = r.hinge_results("TH")[0]
    assert abs(u[-1]) > 0.01  # (a residual drift worth checking)
    assert u[-1] == pytest.approx(h["PlasticDeformation"] * L, rel=0.03)


def _no_hinges(m):
    for f in m.frames.values():
        f.hinges = []
    m.hinge_properties.clear()
    return m


def _concrete_auto():
    import test_pm_hinges_20261221 as PM
    from structstudio.design import hinges_dpt1303 as HD
    m = PM._portal()
    opt = HD.AutoOptions(standard="ASCE 41-17")
    grav = HD.gravity_forces(m, HD.gravity_case_loads(m, "ASCE 41-17"))
    HD.apply(m, HD.auto_hinges(m, list(m.frames), opt, grav), opt)
    return m


def _with_mass(m, pts, W):
    from structstudio.model.loads import LoadPattern
    m.load_patterns["SDL"] = LoadPattern("SDL", "Other", 0.0)
    for p in pts:
        m.add_point_load(p, "SDL", force=(0, 0, -W))
    m.mass_sources["MsSrc1"].load_patterns = {"SDL": 1.0}
    return m


def test_small_motion_hinges_stay_rigid_and_match_the_frame_without_hinges():
    out = []
    for strip in (False, True):
        m = _concrete_auto()
        top = [p for p in m.points if m.points[p].z > 0]
        _with_mass(m, top, 300.0)
        if strip:
            _no_hinges(m)
        n = _motion(m, 0.05)
        m.add_time_history_case("TH", [TimeHistoryLoad("Acceleration", "UX", "GM", 1.0)], n_steps=n, dt=0.01,
                                geometric_nonlinearity="None", monitor_points=[top[0]])
        r = analyze(m, ["TH"])
        if not strip:
            assert all(h["State"] == "A to B" and h["PlasticDeformation"] == 0.0 for h in r.hinge_results("TH"))
        out.append(r.time_history("TH", top[0], "UX")[1])
    assert np.abs(out[0] - out[1]).max() <= 0.01 * np.abs(out[1]).max()


@pytest.mark.parametrize("frame", ["steel moment", "steel braced", "concrete"])
def test_auto_hinges_strong_motion(frame):
    import test_hinges_steel_asce41_17_20261222 as T
    from structstudio.design import hinges_dpt1303 as HD
    if frame == "concrete":
        m = _concrete_auto()
        top = [p for p in m.points if m.points[p].z > 0]
        _with_mass(m, top, 300.0)
        amp = 4.0
    else:
        m = T._braced() if frame == "steel braced" else T._steel_portal()
        rep, opt = T._auto(m, "ASCE 41-17")
        HD.apply(m, rep, opt)
        top = ["P0", "P6"]
        _with_mass(m, top, 800.0)
        amp = 6.0
    n = _motion(m, amp)
    m.add_time_history_case("TH", [TimeHistoryLoad("Acceleration", "UX", "GM", 1.0)], n_steps=n, dt=0.01,
                            geometric_nonlinearity="None", monitor_points=[top[0]])
    r = analyze(m, ["TH"])
    rows = r.hinge_results("TH")
    assert rows and any(h["State"] != "A to B" for h in rows)
    for h in rows:
        assert h["MinDeformation"] - 1e-9 <= h["Deformation"] <= h["MaxDeformation"] + 1e-9


def test_gravity_case_follows_the_hinges_standard():
    """(22 Dec 2026) the nonlinear gravity case: ASCE 41-17 Eq. 7-3 (QD + 0.25 QL) for 41-17 hinges; DPT
    1303-57 Eq. 5.2-4 (1.1 (QD + 0.25 QL)) otherwise - as the hinges were made."""
    from structstudio.design import hinges_dpt1303 as HD
    from structstudio.model.loads import LoadPattern
    m = _concrete_auto()
    m.load_patterns["LL"] = LoadPattern("LL", "Live", 0.0)
    HD.setup_cases(m, HD.CaseOptions(directions=("+X",), standard="ASCE 41-17"))
    assert m.load_cases["NLGRAV"].loads == {"Dead": 1.0, "LL": 0.25}
    HD.setup_cases(m, HD.CaseOptions(directions=("+X",)))
    assert m.load_cases["NLGRAV"].loads == pytest.approx({"Dead": 1.1, "LL": 0.275})


def test_auto_time_history_case_takes_the_function_in_g():
    """(22 Dec 2026) Auto's time history: the function in g, the case's scale g x th_scale in model units
    (it was th_scale alone - a function in g ran 9.81 times too small in kN m)."""
    from structstudio.design import hinges_dpt1303 as HD
    for units, g in (("kN m", 9.80665), ("kN mm", 9806.65)):
        m = _concrete_auto()
        if units != "kN m":
            m = m.convert_units(units)
        _motion(m, 0.3)
        HD.setup_cases(m, HD.CaseOptions(directions=("+X",), th_function="GM", th_scale=0.5))
        ld = m.load_cases["NLTH-X"].loads[0]
        assert ld.scale == pytest.approx(0.5 * g, rel=1e-12)
