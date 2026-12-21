"""24 Dec 2026 (owner: "can't we compute the steel torsion ourselves?") - Use Yield Torque / Rotation of a steel
torsion hinge by AISC 360-16 H3 (read from the NAS copy): open shapes H3.3(b), shear yielding 0.6 Fy with the
St. Venant stress T t / J; rectangular HSS H3-1 with H3-3 and the User Note's C; round HSS H3-1 with H3-2a/b.
The yield rotation Ty / (G J / L).  Expected values by hand."""
from __future__ import annotations

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_etabs_hinge_data_20261223 import E, L, NU  # noqa: E402

from structstudio import Model, analyze  # noqa: E402
from structstudio.model import FIXED, FrameSection  # noqa: E402
from structstudio.model.nonlinear import HingeProperty  # noqa: E402

FYE = 300e3


def _twist(sec_kw, shape, target=0.2):
    p = HingeProperty("HT", "T", points=[(0.0, 1.0), (2.0, 1.0)], force_sf=0.0, yield_from_member=True,
                      use_yield_deformation=True, drop_after_e=False)
    m = Model("tw", "kN m")
    m.add_material("S", E=E, nu=NU)
    m.materials["S"].type = "Steel"
    m.materials["S"].fy = 275e3
    m.materials["S"].fye = FYE
    s = FrameSection("B", material="S", shape=shape, **sec_kw)
    s.update_properties()
    m.add_frame_section(s)
    a = m.add_point(0, 0, 0, restraints=FIXED)
    b = m.add_point(0, 0, L)
    m.add_frame(a, b, "B", name="COL")
    m.add_hinge_property(p)
    m.assign_hinge("COL", "HT", 0.0)
    m.add_load_pattern("L")
    m.add_point_load(b, "L", moment=(0, 0, 1.0))
    m.add_nonlinear_static_case("PUSH", {"L": 1.0}, control="Displacement", monitored_point=b.name,
                                monitored_dof="RZ", target_displacement=target, n_steps=40, geometric_nonlinearity="None")
    r = analyze(m, ["PUSH"])
    n = len(r.pushover_curve("PUSH")) - 1
    rows = [r.hinge_results("PUSH", k)[0] for k in range(n)]
    assert any(x["State"] != "A to B" for x in rows)
    return m, max(abs(x["Force"]) for x in rows), r


def test_open_i_section_shear_yielding_of_st_venant_stress():
    m, T, _r = _twist(dict(t3=0.4, t2=0.2, tf=0.016, tw=0.008), "I", target=1.0)
    J = m.frame_sections["B"].J
    assert T == pytest.approx(0.6 * FYE * J / 0.016, rel=1e-6)


def test_rectangular_hss_h3_1():
    m, T, _r = _twist(dict(t3=0.2, t2=0.15, tf=0.008, tw=0.008, r=0.0), "Box")
    t, H, B = 0.008, 0.2, 0.15
    C = 2 * (B - t) * (H - t) * t - 4.5 * (4 - math.pi) * t ** 3
    h = H - 3 * t
    assert h / t <= 2.45 * math.sqrt(E / FYE)
    assert T == pytest.approx(0.6 * FYE * C, rel=1e-6)


def test_round_hss_h3_2():
    _m, T, _r = _twist(dict(t3=0.2, tw=0.006), "Pipe")
    D, t = 0.2, 0.006
    C = math.pi * (D - t) ** 2 * t / 2
    Fcr = min(max(1.23 * E / (math.sqrt(L / D) * (D / t) ** 1.25), 0.6 * E / (D / t) ** 1.5), 0.6 * FYE)
    assert T == pytest.approx(Fcr * C, rel=1e-6)
