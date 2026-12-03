"""Whole-program audit of 2026-12-03, round 1: loads and springs on shells (CIV-01 - CIV-04).

* CIV-01 a pressure varying with height (water, earth) was taken at the area's centroid:
  a 5 x 4 m wall under water 39.24 -> 0 kPa had its 392.4 kN at mid-height - base moment
  784.8 instead of 523.2 kN m (+50 %), on any mesh; a panel wet up to half the wall got 0
  instead of 98.1 kN; +20 / -20 kPa gave nothing.  Now integrated over each element
  (consistent nodal loads: the resultant and its point of action exact on any mesh);
* CIV-02 a uniform load on part of a floor was moved to the centres of the elements under
  it: 50 kPa on x 0..0.5 m of a 4 x 4 m floor gave My -100 / -50 / -25 kN m on meshes of
  1 / 2 / 4 instead of -12.5;
* CIV-03 area springs of a sloping floor (normal to it) also resisted sliding along it
  (only the diagonal of k n n^T was kept): 0.952 mm both ways instead of 0.488 / 20 mm;
* CIV-04 joint local axes turned the area springs: 0.488 became 10.24 mm.
Control cases (uniform wall, flat floor, piles) as before."""
import math

import numpy as np
import pytest

from structstudio import Model, analyze
from structstudio.engine.kernel import SciPyKernel
from structstudio.model import FIXED, ShellSection
from structstudio.model.objects import PanelLoadCase


def fresh():
    m = Model("QA", "kN m")
    m.add_material("C", E=25e6, nu=0.0, weight_density=24)
    m.add_shell_section(ShellSection("RC", "C", thickness=.2, model_type="ShellThick"))
    m.add_load_pattern("P", "Other")
    m.add_linear_static_case("P")
    return m


def base(m):
    r = analyze(m, cases=["P"], kernel=SciPyKernel())
    f = [r.U.factor("force") / 1000] * 3 + [r.U.factor("moment") / 1000] * 3
    return np.asarray(r.base_reaction_envelope("P").max) * f, r


def wall(n=1, bound=True, wet=4.0, b0=5.0, b1=5.0, p0=39.24, p1=0.0, slope=0.0):
    m = fresh()
    H = 4.0

    def quad(za, zb, ba, bb):
        return [(-ba / 2, slope * za, za), (ba / 2, slope * za, za), (bb / 2, slope * zb, zb), (-bb / 2, slope * zb, zb)]
    a = m.add_area(quad(0, H, b0, b1), "RC", name="Wall", type="Wall")
    a.mesh_divisions = (n, n)
    load = PanelLoadCase("P", direction="Normal", varying=True, value_lower=p0, value_upper=p1)
    if bound:
        m.add_area_panel(a.name, [load])
    else:
        m.add_panel_load(quad(0, wet, b0, b0 + (b1 - b0) * wet / H), "shells", loads=[load])
    for p in m.points.values():
        if p.z == 0:
            p.restraints = FIXED
    return m


@pytest.mark.parametrize("n", [1, 4, 8])
@pytest.mark.parametrize("bound", [True, False])
def test_civ01_water_on_a_wall_acts_at_a_third_of_its_height(n, bound, tmp_path):
    R, r = base(wall(n, bound))
    assert R[1] == pytest.approx(392.4) and R[3] == pytest.approx(-523.2)  # (was -784.8)
    assert r.am.panel_report["PL1"]["P"] == pytest.approx((392.4, 392.4))
    if n == 4 and bound:  # the same after Save / Open and in other units
        m = wall(n, bound)
        m.to_json(str(tmp_path / "w.ssj.json"))
        R2, _ = base(Model.from_json(str(tmp_path / "w.ssj.json")))
        assert R2[3] == pytest.approx(-523.2)
        R3, _ = base(m.convert_units("kip in"))
        assert R3[3] == pytest.approx(-523.2)


@pytest.mark.parametrize("case, expect", [
    (dict(bound=False, wet=2.0, p0=19.62), (98.1, 0.0, -65.4)),             # half wet (was 0, 0)
    (dict(p0=20.0, p1=-20.0), (0.0, 0.0, 266.667)),                       # +20 / -20 (was 0)
    (dict(b0=6.0, b1=2.0), (366.24, 0.0, -418.56)),                      # trapezoid (was 313.92 / -523.2)
    (dict(slope=0.5, n=4), (392.4, -196.2, -654.0)),                     # sloping dam face (was -981)
    (dict(p0=31.0, p1=7.0), (380.0, 0.0, -600.0)),                       # earth + surcharge (was -760)
    (dict(p0=20.0, p1=20.0), (400.0, 0.0, -800.0)),                      # uniform: control
])
def test_civ01_varying_pressures_of_every_shape(case, expect):
    R, _ = base(wall(**case))
    assert (R[1], R[2], R[3]) == pytest.approx(expect, abs=1e-3)


@pytest.mark.parametrize("n", [1, 2, 4, 8])
def test_civ02_a_patch_load_acts_where_it_is_drawn_on_any_mesh(n):
    m = fresh()
    a = m.add_area([(0, 0, 0), (4, 0, 0), (4, 4, 0), (0, 4, 0)], "RC", name="Slab")
    a.mesh_divisions = (n, n)
    m.add_panel_load([(0, 1, 0), (.5, 1, 0), (.5, 3, 0), (0, 3, 0)], "shells",
                     loads=[PanelLoadCase("P", 50.0, "Gravity")])
    for p in m.points.values():
        p.restraints = FIXED
    R, r = base(m)
    assert R[2] == pytest.approx(50.0) and R[3] == pytest.approx(100.0)
    assert R[4] == pytest.approx(-12.5)  # (was -100 / -50 / -25 on meshes 1 / 2 / 4)
    assert r.am.panel_report["PL1"]["P"] == pytest.approx((50.0, 50.0))


def mat(tilt, along, axes=None):
    """4 x 2 m mat tilted ``tilt`` deg, subgrade 20000 kN/m3 (160 000 kN/m normal in all),
    1000 kN/m at each corner both ways (4000 kN/m): 80 kN normal or along it."""
    m = fresh()
    a = math.radians(tilt)
    t, nrm = np.array([math.cos(a), 0, math.sin(a)]), np.array([-math.sin(a), 0, math.cos(a)])
    d = t if along else nrm
    y = np.array([0, 2, 0])
    A = m.add_area([t * 0, 4 * t, 4 * t + y, y], "RC", type="Ramp", name="Mat")
    A.mesh_divisions = (1, 1)
    A.spring = 20000
    for p in m.points.values():
        p.springs = (1000, 1000, 1000)
        p.local_axes = axes
        p.restraints = (False, False, False, True, True, True)
        m.add_point_load(p.name, "P", force=tuple(20 * d))
    r = analyze(m, cases=["P"], kernel=SciPyKernel())
    u = np.array([r.joint_displacement(p.name, "P")[:3] for p in m.points.values()]) * r.U.factor("length")
    return u @ d * 1000, r


@pytest.mark.parametrize("tilt", [0, 45])
def test_civ03_a_sloping_mat_springs_normal_to_it_only(tilt):
    normal, r = mat(tilt, False)
    along, _ = mat(tilt, True)
    assert normal == pytest.approx([0.487805] * 4, abs=1e-6)  # (45 deg: was 0.952381)
    assert along == pytest.approx([20.0] * 4, abs=1e-6)  # (45 deg: was 0.952381)
    R = np.asarray(r.base_reaction_envelope("P").max)[:3] * r.U.factor("force") / 1000
    assert np.linalg.norm(R) == pytest.approx(80.0)  # the springs give back the load


def test_civ04_joint_local_axes_do_not_turn_the_soil_springs():
    flat, _ = mat(0, False)
    turned, r = mat(0, False, axes=(0, 45, 0))
    assert turned == pytest.approx(flat, abs=1e-9) and turned[0] == pytest.approx(0.487805, abs=1e-6)  # (was 10.24)
    # the joint's own springs still act in its axes: the reaction is the load
    R = np.asarray(r.base_reaction_envelope("P").max) * r.U.factor("force") / 1000
    assert R[2] == pytest.approx(-80.0) and abs(R[0]) < 1e-6


def test_line_springs_do_not_turn_with_joint_axes_either():
    """A 4 m beam on a line spring of 500 / 1000 / 1000 kN/m/m (global X / Y / Z): 20 kN down
    settles 5 mm, straight down, with or without joint local axes."""
    from structstudio.model import FrameSection
    from structstudio.model.objects import LineSpring
    out = []
    for axes in (None, (0, 45, 0)):
        m = fresh()
        m.add_frame_section(FrameSection.rectangular("B", "C", .4, .4))
        i, j = m.add_point(0, 0, 0, name="I"), m.add_point(4, 0, 0, name="J")
        m.add_frame("I", "J", "B", name="Beam")
        m.line_springs["LS"] = LineSpring("LS", "I", "J", (500, 1000, 1000))
        for p in (i, j):
            p.local_axes = axes
            p.restraints = (False, False, False, True, True, True)
            m.add_point_load(p.name, "P", force=(0, 0, -10))
        r = analyze(m, cases=["P"], kernel=SciPyKernel())
        out.append(r.joint_displacement("I", "P")[:3] * r.U.factor("length"))
        R = np.asarray(r.base_reaction_envelope("P").max) * r.U.factor("force") / 1000
        assert R[2] == pytest.approx(20.0)
    assert out[0] == pytest.approx([0, 0, -0.005]) and out[1] == pytest.approx(out[0], abs=1e-12)


def test_controls_flat_soil_and_piles_unchanged():
    m = fresh()
    a = m.add_area([(-3, -3, 0), (3, -3, 0), (3, 3, 0), (-3, 3, 0)], "RC", name="Slab")
    a.mesh_divisions = (4, 4)
    a.spring = 20000
    m.add_area_load(a.name, "P", 10)
    for p in m.points.values():
        p.restraints = (True, True, False, False, False, False)
    r = analyze(m, cases=["P"], kernel=SciPyKernel())
    uz = r.cases["P"].displacements[:, 2] * r.U.factor("length")
    assert uz == pytest.approx([-0.0005] * len(uz), rel=1e-6)  # q / k
    # four piles of 40000 kN/m under 10 kPa x 36 m2: 90 kN each
    m = fresh()
    a = m.add_area([(-3, -3, 0), (3, -3, 0), (3, 3, 0), (-3, 3, 0)], "RC", name="Slab")
    a.mesh_divisions = (4, 4)
    for k, (x, y) in enumerate([(-2, -2), (2, -2), (2, 2), (-2, 2)]):
        p = m.add_point(x, y, 0, name=f"H{k}")
        p.springs = (0, 0, 40000)
        p.restraints = (True, True, False, False, False, False)
    m.add_area_load(a.name, "P", 10)
    r = analyze(m, cases=["P"], kernel=SciPyKernel())
    f = r.U.factor("force") / 1000
    assert [r.joint_reaction(f"H{k}", "P")[2] * f for k in range(4)] == pytest.approx([90.0] * 4, rel=1e-6)
