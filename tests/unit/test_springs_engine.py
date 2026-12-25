"""Define > Spring Properties, the analysis (24 Dec 2026): every expected value is worked out here from the statics,
the closed solution or the differential equation - none is taken from another program or from this one.

Units, tributary shares, axes, one-way springs, links (fixed / inactive / K = 0, coupled, several at a joint), time
histories, equilibrium of the reported forces, and the defects found in the springs that were there before."""
import math

import numpy as np
import pytest

from structstudio import Model, analyze
from structstudio.diagnostics import AnalysisError
from structstudio.engine.springs import SpringRows
from structstudio.mesh import build_analysis_model
from structstudio.mesh.supports import Curve, link_axes
from structstudio.model import FrameSection, ModelError, ShellSection
from structstudio.model.nonlinear import (FrameHingeAssignment, HingeProperty, LinkDOF, LinkProperty, TimeHistoryCase)
from structstudio.model.objects import GroundDisplacement
from structstudio.model.springs import (AreaSpringProperty, LineSpringProperty, PointSpringProperty, SpringLink)
from structstudio.units import UnitSystem

XY = (True, True, False, False, False, True)  # held in plan: free to settle and tilt
UZ_ONLY = (True, True, False, True, True, True)


def model(units="kN m", E=25e6, t=0.3):
    """A concrete of ``E`` kN/m2 without weight; section B 0.3 x 0.5, slab S; pattern and linear case P."""
    U = UnitSystem.parse(units)
    k = lambda q, v: v * UnitSystem("kN", "m").factor(q) / U.factor(q)  # noqa: E731  (a kN-m value in these units)
    m = Model("springs", U)
    m.add_material("C", E=k("stress", E), nu=0.2, weight_density=0.0)
    m.add_frame_section(FrameSection.rectangular("B", "C", k("length", 0.5), k("length", 0.3)))
    m.add_shell_section(ShellSection("S", "C", thickness=k("length", t)))
    m.add_load_pattern("P", "Other")
    m.add_linear_static_case("P")
    m.options.frame_auto_end_offsets = False
    m.k = k
    return m


def beam(m, prop, L=3.0, **frame):
    """A beam of ``L`` m along X on the line spring ``prop``."""
    k = m.k
    a, b = m.add_point(0, 0, 0, name="A"), m.add_point(k("length", L), 0, 0, name="B")
    f = m.add_frame("A", "B", "B", name="F", type="Beam", **frame)
    if prop is not None:
        m.line_spring_properties[prop.name] = prop
        f.spring_property = prop.name
    for p in (a, b):
        p.restraints = (True, True, False, True, False, True)
    return f


def mat(m, prop, a=2.0, b=3.0, div=(4, 4), pts=None):
    k = m.k
    A = m.add_area(pts or [(0, 0, 0), (k("length", a), 0, 0), (k("length", a), k("length", b), 0), (0, k("length", b), 0)],
                   "S", name="M", type="Floor")
    if div:
        A.mesh_divisions = div
    if prop is not None:
        m.area_spring_properties[prop.name] = prop
        A.spring_property = prop.name
    for p in m.points.values():
        p.restraints = XY
    return A


def moved(m, u):
    """The resultant (kN, kN-m) of all springs for the movement ``u`` (6, m and rad) given to every joint."""
    am = build_analysis_model(m, None)
    rows = SpringRows(am)
    T = rows.totals(rows.linear(np.tile(np.asarray(u, float), am.n_nodes))).sum(axis=0) / 1e3
    # the same from the stiffness the equations have
    K = np.zeros(6)
    for n in am.nodes:
        if n.spring_global is not None:
            f = -(n.spring_global @ np.asarray(u, float)) / 1e3
            K[:3] += f[:3]
            K[3:] += f[3:] + np.cross(n.xyz, f[:3])
    assert T == pytest.approx(K, abs=1e-9 * max(1.0, np.abs(K).max()))
    return T


# ------------------------------------------------------------------ P0: units
@pytest.mark.parametrize("units", ["kN m", "N mm", "kip in", "kgf cm", "tonf m", "kip ft"])
def test_p0_a_settlement_of_10_mm_gives_10_30_and_60_kn(units):
    """1000 kN/m; 1000 kN/m2 over 3 m; 1000 kN/m3 under 2 x 3 m."""
    down = (0, 0, -0.01, 0, 0, 0)
    m = model(units)
    m.point_spring_properties["K"] = PointSpringProperty("K", stiffness=(0, 0, m.k("translational_stiffness", 1000)))
    m.add_point(0, 0, 0, name="J").spring_property = "K"
    m.add_point(m.k("length", 1), 0, 0, name="J2")
    m.add_frame("J", "J2", "B")
    assert moved(m, down)[2] == pytest.approx(10.0, rel=1e-9)
    m = model(units)
    beam(m, LineSpringProperty("K", stiffness=(0, m.k("force_per_area", 1000), 0)))
    assert moved(m, down)[2] == pytest.approx(30.0, rel=1e-9)
    m = model(units)
    mat(m, AreaSpringProperty("K", stiffness=(0, 0, m.k("weight_per_volume", 1000))))
    assert moved(m, down)[2] == pytest.approx(60.0, rel=1e-9)


@pytest.mark.parametrize("units", ["kN m", "kip in", "kgf cm"])
def test_p0_a_rotation_of_a_hundredth_gives_2_and_6_knm(units):
    m = model(units)
    m.point_spring_properties["K"] = PointSpringProperty("K", rotational=(m.k("rotational_stiffness", 200), 0, 0))
    m.add_point(0, 0, 0, name="J").spring_property = "K"
    m.add_point(m.k("length", 1), 0, 0, name="J2")
    m.add_frame("J", "J2", "B")
    assert moved(m, (0, 0, 0, 0.01, 0, 0)) == pytest.approx([0, 0, 0, -2, 0, 0], abs=1e-9)
    m = model(units)
    beam(m, LineSpringProperty("K", rotational=m.k("force", 200)))  # 200 kN/rad x 3 m
    assert moved(m, (0, 0, 0, 0.01, 0, 0)) == pytest.approx([0, 0, 0, -6, 0, 0], abs=1e-9)


@pytest.mark.parametrize("us, si, q", [(1.0, 175.126835, "translational_stiffness"), (0.001, 6.894757, "force_per_area"),
                                       (0.1, 27144.713753, "weight_per_volume")])
def test_p0_the_us_values_of_the_report_in_si(us, si, q):
    """1 kip/in, 0.001 kip/in2, 0.1 kip/in3 by 4.4482216152605 kN and 0.0254 m."""
    kip, inch = 4.4482216152605, 0.0254
    n = {"translational_stiffness": 1, "force_per_area": 2, "weight_per_volume": 3}[q]
    assert us * kip / inch ** n == pytest.approx(si, rel=1e-7)
    assert us * UnitSystem("kip", "in").factor(q) / UnitSystem("kN", "m").factor(q) == pytest.approx(us * kip / inch ** n)


# ------------------------------------------------------------------ P0: tributary shares, whatever the mesh
@pytest.mark.parametrize("n", [1, 2, 4, 8])
def test_p0_the_mesh_does_not_change_the_springs(n):
    m = model()
    mat(m, AreaSpringProperty("K", stiffness=(300, 200, 1000)), div=(n, n))
    assert moved(m, (0.01, 0.01, -0.01, 0, 0, 0))[:3] == pytest.approx([-18, -12, 60])
    # corner, edge and inner joints: a quarter, a half and a whole cell
    s = build_analysis_model(m, None).supports[-1]
    cell = 6.0 / n ** 2
    assert sorted(np.unique(np.round(s.trib / cell, 9))) == [0.25] + ([0.5, 1.0] if n > 1 else [])
    assert s.trib.sum() == pytest.approx(6.0)
    m = model()
    f = beam(m, LineSpringProperty("K", stiffness=(100, 1000, 500)))
    f.mesh_segments = n
    assert moved(m, (0.01, 0.01, -0.01, 0, 0, 0))[:3] == pytest.approx([-3, -15, 30])
    # a link given for 2 m of line and 0.5 m2 of area
    m = model()
    m.add_link_property(LinkProperty("LK", [LinkDOF("U2", k=2000.0)], ref_length=2.0))
    beam(m, LineSpringProperty("K", link="LK")).mesh_segments = n
    assert moved(m, (0, 0, -0.01, 0, 0, 0))[2] == pytest.approx(30.0)
    m = model()
    m.add_link_property(LinkProperty("LK", [LinkDOF("U3", k=500.0)], ref_area=0.5))
    mat(m, AreaSpringProperty("K", link="LK"), div=(n, n))
    assert moved(m, (0, 0, -0.01, 0, 0, 0))[2] == pytest.approx(60.0)


def test_p0_uneven_shapes_have_all_their_area():
    for pts, area in ((((0, 0, 0), (4, 0, 0), (0, 3, 0)), 6.0), (((0, 0, 0), (4, 0, 0), (4, 4, 0), (2, 4, 0), (2, 2, 0),
                                                                  (0, 2, 0)), 12.0)):
        m = model()
        mat(m, AreaSpringProperty("K", stiffness=(0, 0, 1000)), pts=list(pts), div=None)
        assert moved(m, (0, 0, -0.01, 0, 0, 0))[2] == pytest.approx(10.0 * area)
    # with an opening of 1 x 1 m
    m = model()
    mat(m, AreaSpringProperty("K", stiffness=(0, 0, 1000)), a=4, b=4, div=None)
    m.add_area([(1, 1, 0), (2, 1, 0), (2, 2, 0), (1, 2, 0)], None, type="Opening")
    assert moved(m, (0, 0, -0.01, 0, 0, 0))[2] == pytest.approx(150.0)


def test_p0_uniform_load_settles_a_mat_evenly_and_the_table_balances():
    m = model()
    mat(m, AreaSpringProperty("K", stiffness=(0, 0, 1000), nonlinear3="Compression Only"))
    m.add_area_load("M", "P", 10.0)
    m.add_nonlinear_static_case("NL", {"P": 1.0}, n_steps=2)
    r = analyze(m)
    for case in ("P", "NL"):
        rows = r.table("Spring forces", case)
        assert [x["U3"] for x in rows] == pytest.approx([-0.01] * 25, rel=1e-6)  # q / k
        assert [x["Pressure"] for x in rows] == pytest.approx([10.0] * 25, rel=1e-6)
        assert {x["State"] for x in rows} == {"In contact"}
        t = r.table("Spring totals", case)[0]
        assert (t["FZ"], t["MX"], t["MY"]) == pytest.approx((60.0, 60.0 * 1.5, -60.0 * 1.0), rel=1e-6)
        assert t["Pressure"] == pytest.approx(10.0, rel=1e-6) and t["Open"] == 0


# ------------------------------------------------------------------ P0: axes
def rot(axis, deg):
    """Rotation matrix about a unit vector (Rodrigues), written out here."""
    a = math.radians(deg)
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


@pytest.mark.parametrize("axis", ["+X", "-X", "+Y", "-Y", "+Z", "-Z"])
@pytest.mark.parametrize("angle", [0.0, 30.0, 90.0, -45.0])
def test_p0_link_axes_and_their_stiffness(axis, angle):
    e1 = np.zeros(3)
    e1["XYZ".index(axis[1])] = 1 if axis[0] == "+" else -1
    e2 = np.array([1.0, 0, 0]) if axis[1] == "Z" else np.array([0, 0, 1.0])  # vertical axis 1: +X, else upward
    e2 = rot(e1, angle) @ e2
    R = np.array([e1, e2, np.cross(e1, e2)])
    assert link_axes(axis, angle) == pytest.approx(R, abs=1e-12)
    # coupled stiffness 6 x 6 in the link's axes, seen in the global ones
    rng = np.random.default_rng(3)
    A = rng.normal(size=(6, 6))
    K = 1000 * (A @ A.T + 6 * np.eye(6))
    T = np.zeros((6, 6))
    T[:3, :3] = T[3:, 3:] = R
    m = model()
    m.add_link_property(LinkProperty("LK", [LinkDOF(d) for d in ("U1", "U2", "U3", "R1", "R2", "R3")], k_matrix=K.tolist()))
    m.point_spring_properties["K"] = PointSpringProperty("K", links=[SpringLink("LK", axis, angle)])
    m.add_point(0, 0, 0, name="J").spring_property = "K"
    m.add_point(1, 0, 0, name="J2")
    m.add_frame("J", "J2", "B")
    am = build_analysis_model(m, None)
    assert am.nodes[am.point_to_node["J"]].spring_global / 1e3 == pytest.approx(T.T @ K @ T, rel=1e-9, abs=1e-6)
    for d in range(6):  # one movement at a time
        u = np.zeros(6)
        u[d] = 0.001
        assert moved(m, u) == pytest.approx(-(T.T @ K @ T)[:, d] * 0.001, abs=1e-9)


def test_p0_line_and_area_springs_follow_their_local_axes():
    # a beam along Y turned 90 deg about itself: its local 2 is horizontal
    m = model()
    m.line_spring_properties["K"] = LineSpringProperty("K", stiffness=(0, 1000, 0))
    m.add_point(0, 0, 0, name="A"), m.add_point(0, 3, 0, name="B")
    f = m.add_frame("A", "B", "B", name="F", type="Beam", angle=90)
    f.spring_property = "K"
    assert moved(m, (0.01, 0.01, 0.01, 0, 0, 0))[:3] == pytest.approx([-30, 0, 0], abs=1e-9)
    # an inclined member (3-4-5): local 2 in the vertical plane, square to it
    m = model()
    m.line_spring_properties["K"] = LineSpringProperty("K", stiffness=(0, 1000, 0))
    m.add_point(0, 0, 0, name="A"), m.add_point(4, 0, 3, name="B")
    m.add_frame("A", "B", "B", name="F", type="Brace").spring_property = "K"
    n = np.array([-0.6, 0, 0.8])
    u = np.array([0.002, 0.003, -0.01])
    assert moved(m, (*u, 0, 0, 0))[:3] == pytest.approx(-1000 * 5 * (u @ n) * n, abs=1e-9)
    # a mat on a 45 deg slope: local 3 square to it
    m = model()
    c = math.sqrt(0.5)
    A = m.add_area([(0, 0, 0), (2 * c, 0, 2 * c), (2 * c, 3, 2 * c), (0, 3, 0)], "S", name="M", type="Ramp")
    m.area_spring_properties["K"] = AreaSpringProperty("K", stiffness=(0, 0, 1000))
    A.spring_property = "K"
    n = np.array([-c, 0, c])
    assert moved(m, (*u, 0, 0, 0))[:3] == pytest.approx(-6000 * (u @ n) * n, abs=1e-9)


# ------------------------------------------------------------------ P0: one-way springs
def test_p0_the_law_of_a_one_way_spring():
    c = Curve.one_way(100.0, -1)
    assert c(np.array([-0.02, 0.0, 0.03]))[0] == pytest.approx([-2.0, 0.0, 0.0])
    assert c(np.array([-0.02, 0.0, 0.03]))[1] == pytest.approx([100.0, 100.0, 0.0])  # (touching: it holds)
    t = Curve.one_way(100.0, 1, 0.01)
    assert t(np.array([-0.02, 0.005, 0.01, 0.03]))[0] == pytest.approx([0.0, 0.0, 0.0, 2.0])


def pad(option, own=50.0, **kw):
    """A joint free in Z only on 1000 kN/m2 x 1 m of line (local 2 up) with a linear spring ``own`` beside it."""
    m = model()
    m.line_spring_properties["K"] = LineSpringProperty("K", stiffness=(0, 1000, 0), nonlinear2=option)
    for n, x in (("A", 0), ("B", 1)):
        p = m.add_point(x, 0, 0, name=n, restraints=UZ_ONLY)
        p.springs = (0, 0, own / 2)
        m.add_point_load(n, "P", force=(0, 0, -5.0))
    f = m.add_frame("A", "B", "B", name="F", type="Beam", **kw)
    f.spring_property = "K"
    f.auto_mesh = False
    return m


@pytest.mark.parametrize("option, angle, down, up", [
    ("None", 0, 1050, 1050), ("Compression Only", 0, 1050, 50), ("Tension Only", 0, 50, 1050),
    ("Compression Only", 180, 50, 1050), ("Tension Only", 180, 1050, 50)])  # (turned over: local 2 points down)
def test_p0_down_up_and_back(option, angle, down, up):
    m = pad(option, angle=angle)
    m.add_nonlinear_static_case("Down", {"P": 1.0}, n_steps=2)
    m.add_nonlinear_static_case("Up", {"P": -2.0}, n_steps=4, initial_case="Down")  # 10 kN down, then 10 kN up
    m.add_nonlinear_static_case("Zero", {"P": 1.0}, n_steps=2, initial_case="Up")
    m.add_nonlinear_static_case("Again", {"P": 1.0}, n_steps=2, initial_case="Zero")
    r = analyze(m)
    uz = lambda c: r.joint_displacement("A", c)[2]  # noqa: E731
    assert uz("Down") == pytest.approx(-10 / down, rel=1e-6)
    assert uz("Up") == pytest.approx(10 / up, rel=1e-6)
    assert uz("Zero") == pytest.approx(0.0, abs=1e-9)
    assert uz("Again") == pytest.approx(-10 / down, rel=1e-6)
    for case, total in (("Down", 10.0), ("Up", -10.0)):
        R = r.base_reaction_envelope(case).max[2]
        assert R == pytest.approx(total, rel=1e-6)
        line = next(t for t in r.table("Spring totals", case) if t["Type"] == "Line")
        k = (down if case == "Down" else up) - 50
        assert line["FZ"] == pytest.approx(total * k / (k + 50), rel=1e-6, abs=1e-9)
        if option != "None":
            assert line["Open"] == (0 if k else 2)
    lin = r.joint_displacement("A", "P")[2]
    assert lin == pytest.approx(-10 / 1050, rel=1e-9)  # (a linear case: both ways, said)


def test_p0_eccentric_load_on_a_stiff_strip_lifts_off():
    """A stiff strip L = 4 m on compression-only soil, P at e = 1.2 m > L / 6: contact 3 (L / 2 - e) = 2.4 m,
    pressure 2 P / contact at the edge (triangle)."""
    m = model(E=25e9)
    f = beam(m, LineSpringProperty("K", stiffness=(0, 5000, 0), nonlinear2="Compression Only"), L=4.0)
    f.mesh_segments = 80
    m.add_frame_point_load("F", "P", 100.0, rel=(2.0 + 1.2) / 4.0)
    m.add_nonlinear_static_case("NL", {"P": 1.0}, n_steps=5)
    r = analyze(m)
    rows = r.table("Spring forces", "NL")
    assert max(x["Line force"] for x in rows) == pytest.approx(2 * 100 / 2.4, rel=0.01)
    open_ = [x["X"] for x in rows if x["State"] == "Open"]
    assert max(open_) == pytest.approx(4.0 - 2.4, abs=0.051) and min(open_) == 0.0
    assert all(x["F2"] == 0.0 for x in rows if x["State"] == "Open") and all(x["F2"] >= 0 for x in rows)
    t = r.table("Spring totals", "NL")[0]
    assert t["FZ"] == pytest.approx(100.0, rel=1e-6) and t["MY"] == pytest.approx(-100.0 * 3.2, rel=1e-6)
    # the linear case pulls the far end down - and says so
    assert min(x["Line force"] for x in r.table("Spring forces", "P")) < 0
    assert any("one-way" in i.message and "P" in i.message for i in r.issues if i.severity == "warning")


def tensionless(P, k, EI):
    """An infinite weightless beam pressed on tensionless Winkler soil by P: EI w'''' + k w = 0 on the contact |x| < l,
    w' (0) = 0, EI w'''(0) = P / 2, and w = w'' = w''' = 0 where it lifts.  Returns (w0, l)."""
    from scipy.optimize import brentq
    b = (k / (4 * EI)) ** 0.25

    def fn(x, d):
        """The d-th derivatives of e^{bx} cos bx, e^{bx} sin bx, e^{-bx} cos bx, e^{-bx} sin bx."""
        out = []
        for s in (1, -1):
            z = (s + 1j) * b
            v = z ** d * np.exp(z * x)
            out += [v.real, v.imag]
        return np.array(out)

    def solve(l):
        A = np.array([fn(0, 1), EI * fn(0, 3), fn(l, 2), fn(l, 3)])
        return np.linalg.solve(A, [0, P / 2, 0, 0])
    l_ = brentq(lambda l: fn(l, 0) @ solve(l), 0.5 / b, 2.5 / b)
    return abs(fn(0, 0) @ solve(l_)), l_


def test_p0_beam_on_tensionless_soil_against_the_differential_equation():
    P, k = 100.0, 20000.0
    EI = 25e6 * 0.3 * 0.5 ** 3 / 12
    w0, l_ = tensionless(P, k, EI)
    assert l_ == pytest.approx(math.pi / 2 / (k / (4 * EI)) ** 0.25, rel=1e-6)  # (the known contact length)
    m = model()
    m.frame_sections["B"].As2 = m.frame_sections["B"].As3 = 0.0  # (no shear deformation, as the equation)
    f = beam(m, LineSpringProperty("K", stiffness=(0, k, 0), nonlinear2="Compression Only"), L=12.0)
    f.mesh_segments = 240
    m.add_frame_point_load("F", "P", P, rel=0.5)
    m.points["A"].springs = m.points["B"].springs = (0, 0, 1e-6)
    m.add_nonlinear_static_case("NL", {"P": 1.0}, n_steps=2, geometric_nonlinearity="None")
    r = analyze(m)
    rows = r.table("Spring forces", "NL")
    mid = min(rows, key=lambda x: abs(x["X"] - 6.0))
    assert -mid["U2"] == pytest.approx(w0, rel=2e-3)
    touch = [abs(x["X"] - 6.0) for x in rows if x["Type"] == "Line" and x["State"] == "In contact"]
    assert max(touch) == pytest.approx(l_, abs=0.05)


def test_p0_beam_on_two_way_soil_against_hetenyi():
    """A long beam under a point load: w0 = P b / (2 k), M0 = P / (4 b); the automatic mesh alone."""
    P, k = 100.0, 20000.0
    EI = 25e6 * 0.3 * 0.5 ** 3 / 12
    b = (k / (4 * EI)) ** 0.25
    m = model()
    m.frame_sections["B"].As2 = m.frame_sections["B"].As3 = 0.0
    beam(m, LineSpringProperty("K", stiffness=(0, k, 0)), L=16.0)
    m.add_frame_point_load("F", "P", P, rel=0.5)
    r = analyze(m)
    rows = r.table("Spring forces", "P")
    mid = min(rows, key=lambda x: abs(x["X"] - 8.0))
    assert -mid["U2"] == pytest.approx(P * b / (2 * k), rel=0.01)
    M = np.abs(r.frame_forces("F", "P").forces[:, 5]).max()
    assert M == pytest.approx(P / (4 * b), rel=0.01)


def test_a_structure_that_lifts_off_everywhere_is_told():
    m = pad("Compression Only", own=0.0)
    m.add_nonlinear_static_case("Up", {"P": -1.0}, n_steps=2)
    with pytest.raises(AnalysisError) as e:
        analyze(m, cases=["Up"])
    assert any("one-way" in i.message for i in e.value.issues)


# ------------------------------------------------------------------ P0: links - fixed, inactive, zero, several
def post(*links, own=(0, 0, 0)):
    """Joint J at the top of a short post, on a point spring with ``links``; the load is on J."""
    m = model()
    rows = []
    for k, (prop, axis, angle) in enumerate(links):
        prop.name = f"LK{k}"
        m.add_link_property(prop)
        rows.append(SpringLink(prop.name, axis, angle))
    m.point_spring_properties["K"] = PointSpringProperty("K", stiffness=own, links=rows)
    m.add_point(0, 0, 0, name="J").spring_property = "K"
    m.add_point(0, 0, 1, name="T")
    m.add_frame("J", "T", "B", type="Column")
    return m


def test_p0_fixed_inactive_and_zero_are_three_things():
    ways = [LinkDOF(d, "Fixed") for d in ("U2", "U3", "R1", "R2", "R3")]
    m = post((LinkProperty("", [LinkDOF("U1", "Fixed")] + ways), "+Z", 0))
    m.add_point_load("J", "P", force=(0, 0, -100.0))
    r = analyze(m)
    assert r.joint_displacement("J", "P") == pytest.approx([0] * 6, abs=1e-15)
    row = r.table("Spring forces", "P")[0]
    assert row["F1"] == pytest.approx(100.0) and row["State"].startswith("Fixed")
    m = post((LinkProperty("", [LinkDOF("U1", "Linear", k=1000.0)] + ways), "+Z", 0))
    m.add_point_load("J", "P", force=(0, 0, -100.0))
    assert analyze(m).joint_displacement("J", "P")[2] == pytest.approx(-0.1)
    for free in ([LinkDOF("U1", "Linear", k=0.0)], []):  # active with K = 0, or not active: free - a mechanism, told
        m = post((LinkProperty("", free + ways), "+Z", 0))
        m.add_point_load("J", "P", force=(0, 0, -100.0))
        with pytest.raises(AnalysisError):
            analyze(m)


def test_p0_an_inclined_fixed_link_is_an_inclined_roller():
    """Axis 1 along +X turned 30 deg about it is no matter to U1; a link of U2 fixed, axis 1 +Y, axis 2 turned 30 deg from
    up: the joint slides square to it. The load's part along axis 2 is carried, the other goes to the spring."""
    m = post((LinkProperty("", [LinkDOF("U2", "Fixed")]), "+Y", 30.0), own=(1000.0, 1000.0, 1000.0))
    p = m.point_spring_properties["K"]
    p.rotational = (1e6, 1e6, 1e6)
    m.add_point_load("J", "P", force=(0, 0, -10.0))
    r = analyze(m)
    e2 = rot((0, 1, 0), 30.0) @ np.array([0, 0, 1.0])
    F = np.array([0, 0, -10.0])
    along = F - (F @ e2) * e2
    assert r.joint_displacement("J", "P")[:3] == pytest.approx(along / 1000.0, abs=1e-12)
    row = next(x for x in r.table("Spring forces", "P") if x["Spring"] == "LK0")
    assert row["F2"] == pytest.approx(-(F @ e2))
    t = r.table("Spring totals", "P")[0]
    assert (t["FX"], t["FY"], t["FZ"]) == pytest.approx((0, 0, 10.0), abs=1e-9)


def test_p0_several_links_at_a_joint_all_act():
    k = [LinkDOF("U1", k=300.0)]
    m = post((LinkProperty("", list(k)), "+Z", 0), (LinkProperty("", list(k)), "-Z", 0), (LinkProperty("", list(k)), "+Z", 0),
             own=(5000.0, 5000.0, 100.0))
    m.point_spring_properties["K"].links.append(SpringLink("LK0", "+Z", 0))  # (the first twice)
    m.point_spring_properties["K"].rotational = (1e6, 1e6, 1e6)
    m.add_point_load("J", "P", force=(0, 0, -13.0))
    r = analyze(m)
    assert r.joint_displacement("J", "P")[2] == pytest.approx(-13.0 / (100 + 4 * 300))
    rows = [x for x in r.table("Spring forces", "P") if x["Spring"].startswith("LK")]
    assert len(rows) == 4 and [abs(x["F1"]) for x in rows] == pytest.approx([3.0] * 4)
    assert r.base_reaction_envelope("P").max[2] == pytest.approx(13.0)


def test_p0_gap_hook_and_multilinear_links():
    side = [LinkDOF(d, "Fixed") for d in ("U2", "U3", "R1", "R2", "R3")]
    # a gap of 5 mm over 1000 kN/m beside 100 kN/m: 100 u + 1000 (u - 0.005) = P
    for t, sign in (("Gap", -1), ("Hook", 1)):
        m = post((LinkProperty("", [LinkDOF("U1", t, k=1000.0, open=0.005)]), "+Z", 0),
                 (LinkProperty("", [LinkDOF("U1", k=100.0)] + side), "+Z", 0))
        m.add_point_load("J", "P", force=(0, 0, sign * 10.0))
        m.add_nonlinear_static_case("NL", {"P": 1.0}, n_steps=4)
        m.add_nonlinear_static_case("Off", {"P": -1.0}, n_steps=4)
        r = analyze(m)
        u = (10.0 + 1000 * 0.005) / 1100
        assert r.joint_displacement("J", "NL")[2] == pytest.approx(sign * u, rel=1e-6)
        assert r.joint_displacement("J", "Off")[2] == pytest.approx(-sign * 0.1, rel=1e-6)
        assert r.joint_displacement("J", "P")[2] == pytest.approx(sign * 0.1, rel=1e-6)  # (open: 0 in a linear case)
    pts = [(-0.02, -30.0), (-0.01, -20.0), (0.0, 0.0), (0.01, 5.0)]
    m = post((LinkProperty("", [LinkDOF("U1", "MultiLinearElastic", points=pts)] + side), "+Z", 0))
    m.add_point_load("J", "P", force=(0, 0, -25.0))
    m.add_nonlinear_static_case("NL", {"P": 1.0}, n_steps=5)
    assert analyze(m).joint_displacement("J", "NL")[2] == pytest.approx(-0.015, rel=1e-6)


def test_a_plastic_link_at_a_joint_keeps_its_memory():
    side = [LinkDOF(d, "Fixed") for d in ("U2", "U3", "R1", "R2", "R3")]
    m = post((LinkProperty("", [LinkDOF("U1", "ElasticPP", k=1000.0, yield_force=10.0)] + side), "+Z", 0),
             (LinkProperty("", [LinkDOF("U1", k=100.0)]), "+Z", 0))
    m.add_point_load("J", "P", force=(0, 0, -20.0))
    m.add_nonlinear_static_case("Load", {"P": 1.0}, n_steps=10)
    m.add_nonlinear_static_case("Unload", {"P": -1.0}, n_steps=10, initial_case="Load")
    r = analyze(m)
    u1 = -(20.0 - 10.0) / 100  # yielded: 10 + 100 u = 20
    assert r.joint_displacement("J", "Load")[2] == pytest.approx(u1, rel=1e-5)
    assert r.joint_displacement("J", "Unload")[2] == pytest.approx(u1 + 20.0 / 1100, rel=1e-5)  # elastic back
    f = next(x for x in r.table("Spring forces", "Load") if x["Spring"] == "LK0")
    assert f["F1"] == pytest.approx(10.0, rel=1e-5)
    k = r.spring_forces("Load", step=1)  # the second step: 4 kN down, elastic
    assert sum(x["F1"] for x in k if x["Spring"] in ("LK0", "LK1")) == pytest.approx(4.0, rel=1e-5)


# ------------------------------------------------------------------ time histories
def oscillator(link=None, line=None, k_up=0.0, c=0.0):
    """2 t at J on vertical supports, let go by a load that stops: free vibration afterwards."""
    dofs = [LinkDOF(d, "Fixed") for d in ("U2", "U3", "R1", "R2", "R3")]
    m = post((LinkProperty("", dofs + ([link] if link else [])), "+Z", 0))
    m.points["J"].mass = (2.0, 2.0, 2.0)
    m.mass_sources["MsSrc1"].include_vertical, m.mass_sources["MsSrc1"].lump_at_stories = True, False
    m.points["T"].restraints = (False, False, False, True, True, True)
    if k_up:
        m.points["J"].springs = (0, 0, k_up)
    return m


def half_sine(m, dt, n, t0=0.05):
    t = np.arange(n + 1) * dt
    m.add_time_history_function("F", t, np.where(t < t0, np.sin(np.pi * t / t0), 0.0), kind="multiplier")
    m.add_point_load("J", "P", force=(0, 0, -50.0))
    m.load_cases["TH"] = TimeHistoryCase("TH", n_steps=n, dt=dt, damping="None", geometric_nonlinearity="None")
    m.add_time_history_case("TH2", [("Load", "P", "F", 1.0)], dt=dt, n_steps=n, damping="None", nonlinear=True,
                            geometric_nonlinearity="None", monitor_points=["J"])
    del m.load_cases["TH"]
    return m


def crossings(t, u):
    s = np.sign(u)
    i = np.where(s[:-1] * s[1:] < 0)[0]
    return t[i] - u[i] * (t[i + 1] - t[i]) / (u[i + 1] - u[i])


def test_free_vibration_on_a_one_way_spring_has_two_half_periods():
    """k = 5000 down (4000 one-way + 1000), 1000 up, m = 2 t: half periods pi sqrt(m / k) of each."""
    m = half_sine(oscillator(LinkDOF("U1", "Gap", k=4000.0), k_up=1000.0), 0.001, 1200)
    r = analyze(m, cases=["TH2"])
    h = r.cases["TH2"].history
    t, u = h["time"], np.asarray(h["displacements"])[:, h["monitor_nodes"].index(r._node_of_point("J")), 2]
    c = crossings(t[t > 0.06], u[t > 0.06])
    gaps = np.diff(c)
    assert len(gaps) >= 6
    up = u[np.searchsorted(t, 0.5 * (c[:-1] + c[1:]))] > 0
    assert gaps[up] == pytest.approx([math.pi * math.sqrt(2 / 1000)] * up.sum(), rel=0.01)
    assert gaps[~up] == pytest.approx([math.pi * math.sqrt(2 / 5000)] * (~up).sum(), rel=0.01)
    row = next(x for x in r.table("Spring forces", "TH2") if x["Spring"] == "LK0")
    assert row["State"].startswith("In contact and open")
    assert row["F1"] == pytest.approx(-4000 * u.min(), rel=1e-6) and row["F1Min"] == 0.0


def test_a_damped_link_against_the_closed_decay():
    """k = 1000, c = 4: zeta = c / (2 sqrt(k m)) = 0.0447; peaks a period apart fall by exp(-2 pi z / sqrt(1 - z^2)).
    The same in a linear direct integration."""
    for nonlinear in (True, False):
        m = half_sine(oscillator(LinkDOF("U1", "Linear", k=1000.0, c=4.0)), 0.001, 1500)
        m.load_cases["TH2"].nonlinear = nonlinear
        r = analyze(m, cases=["TH2"])
        h = r.cases["TH2"].history
        t, u = h["time"], np.asarray(h["displacements"])[:, h["monitor_nodes"].index(r._node_of_point("J")), 2]
        i = [j for j in range(60, len(u) - 1) if u[j] > u[j - 1] and u[j] >= u[j + 1]]
        assert len(i) >= 4
        z = 4 / (2 * math.sqrt(1000 * 2))
        assert u[i[1]] / u[i[0]] == pytest.approx(math.exp(-2 * math.pi * z / math.sqrt(1 - z * z)), rel=2e-3)


# ------------------------------------------------------------------ found in the springs that were there before
def test_frame_springs_under_rigid_end_zones_are_not_lost():
    """A 3 m footing beam between 0.6 m columns, 1000 kN/m2, all of it down 10 mm: 30 kN (it was 27)."""
    from structstudio.model.objects import GroundDisplacement
    m = model()
    m.options.frame_auto_end_offsets = True
    m.add_frame_section(FrameSection.rectangular("COL", "C", 0.6, 0.6))
    f = beam(m, None)
    f.foundation = (0, 1000, 0)
    for n, x in (("A", 0), ("B", 3)):
        m.add_point(x, 0, 3, name=n + "2")
        m.add_frame(n, n + "2", "COL", type="Column")
    for p in m.points.values():
        p.restraints = (True,) * 6
        p.ground_displacements.append(GroundDisplacement("P", (0, 0, -0.01)))
    r = analyze(m)
    el = next(e for e in r.am.frames if e.object == "F")
    assert el.rigid_i > 0.1
    t = next(x for x in r.table("Spring totals", "P") if x["Object"] == "F")
    assert t["FZ"] == pytest.approx(30.0, rel=1e-9) and t["MY"] == pytest.approx(-45.0, rel=1e-9)
    # the same through the property, at the joints of the mesh
    f.foundation = (0, 0, 0)
    m.line_spring_properties["K"] = LineSpringProperty("K", stiffness=(0, 1000, 0))
    f.spring_property = "K"
    assert moved(m, (0, 0, -0.01, 0, 0, 0))[2] == pytest.approx(30.0, rel=1e-9)


def test_frame_springs_of_a_hinged_member_act_in_nonlinear_cases():
    """The soil along a member with a hinge was left out of the equations and yet in the base reaction (16.7 kN for a
    load of 10)."""
    m = model()
    f = beam(m, None)
    m.points["A"].restraints = (True,) * 6
    m.points["B"].restraints = (False,) * 6
    f.foundation = (0, 5000, 0)
    m.add_hinge_property(HingeProperty("H", points=[(0.001, 1e6), (0.02, 1.1e6)], force_sf=1.0, deformation_sf=1.0))
    f.hinges = [FrameHingeAssignment("H", 0.0)]
    m.add_point_load("B", "P", force=(0, 0, -10.0))
    m.add_nonlinear_static_case("NL", {"P": 1.0}, n_steps=2, geometric_nonlinearity="None")
    r = analyze(m)
    assert r.base_reaction_envelope("NL").max[2] == pytest.approx(10.0, rel=1e-6)
    assert r.joint_displacement("B", "NL")[2] == pytest.approx(r.joint_displacement("B", "P")[2], rel=2e-3)
    a, b = r.frame_forces("F", "NL").forces, r.frame_forces("F", "P").forces
    assert a[:, 5] == pytest.approx(b[:, 5], rel=5e-3, abs=0.02)


def test_area_springs_of_a_membrane_floor_in_a_rigid_diaphragm_are_not_lost():
    m = model()
    m.add_shell_section(ShellSection("MB", "C", thickness=0.1, model_type="Membrane"))
    m.add_diaphragm("D1")
    A = m.add_area([(0, 0, 0), (4, 0, 0), (4, 3, 0), (0, 3, 0)], "MB", name="A", type="Floor", diaphragm="D1")
    c = [p.name for p in m.points.values()]
    for i in range(4):
        m.add_frame(c[i], c[(i + 1) % 4], "B")
    A.spring = 1000.0
    assert sum(n.spring_global[2, 2] for n in build_analysis_model(m, None).nodes if n.spring_global is not None) == \
        pytest.approx(12000e3)
    A.spring = 0.0
    m.area_spring_properties["K"] = AreaSpringProperty("K", stiffness=(0, 0, 1000))
    A.spring_property = "K"
    assert moved(m, (0, 0, -0.01, 0, 0, 0))[2] == pytest.approx(120.0)


def test_mesh_joints_on_springs_at_the_base_are_not_restrained():
    """Files from ETABS restrain the mesh joints at the base: under a mat on springs that left the soil out."""
    m = model()
    m.set_stories([("S1", 3.0)])
    m.options.auto_base_restraints = True
    mat(m, AreaSpringProperty("K", stiffness=(0, 0, 1000)))
    m.add_area_load("M", "P", 10.0)
    r = analyze(m)
    assert r.table("Spring totals", "P")[0]["FZ"] == pytest.approx(60.0, rel=1e-6)
    assert any("not restrained" in i.message for i in r.issues)


# ------------------------------------------------------------------ what cannot be done is said before the run
def test_limits_are_told_before_the_run():
    m = pad("Compression Only")
    m.add_time_history_function("F", [0, 1], [0, 1], kind="multiplier")
    m.add_time_history_case("FNA", [("Load", "P", "F", 1.0)], method="FNA", dt=0.01, n_steps=5)
    assert any(e.code == "SPRING_CASE" for e in m.validate())
    with pytest.raises((AnalysisError, ModelError)):
        analyze(m)
    m = model()
    m.line_spring_properties["K"] = LineSpringProperty("K", stiffness=(0, -1, 0))
    m.area_spring_properties["K"] = AreaSpringProperty("K", link="none")
    beam(m, None).spring_property = "Gone"
    codes = {e.code for e in m.validate()}
    assert {"SPRING_PROPERTY", "UNKNOWN_SPRING_PROPERTY"} <= codes


def test_a_mat_loaded_at_its_edge_is_said_to_tip():
    """A 6 x 4 m mat on compression-only soil, all its load over one edge: the resultant is at the edge of what can bear, no
    balance exists.  The case stops, and says how many joints are open - it does not only ask for more iterations."""
    m = model()
    mat(m, AreaSpringProperty("A", (500.0, 500.0, 20000.0), nonlinear3="Compression Only"), a=6, b=4, div=(6, 4))
    for x in (0, 3, 6):
        p = m.add_point(x, 0, 0)
        m.add_point_load(p.name, "P", force=(0, 0, -100.0), moment=(30.0, 0, 0))
    m.add_nonlinear_static_case("NL", {"P": 1.0}, n_steps=2)
    try:
        said = " ".join(i.message for i in analyze(m, cases=["NL"]).issues if i.severity == "warning")
    except AnalysisError as exc:
        said = " ".join(i.message for i in exc.issues)
    assert "one-way springs" in said and ("tip" in said or "turns over" in said)


def test_a_load_taken_off_exactly_and_turned_over():
    """10 kN down, taken off in steps that pass 0 kN exactly, then 10 kN up: with no load left there is nothing but round-off
    to measure the unbalance against - the case stopped there ("did not converge").  Up, only the 50 kN/m beside act: 0.2 m."""
    m = pad("Compression Only")
    m.frames["F"].auto_mesh = True  # (joints between the ends: the beam bends)
    m.add_nonlinear_static_case("Down", {"P": 1.0}, n_steps=2)
    m.add_nonlinear_static_case("Off", {"P": -1.0}, n_steps=2, initial_case="Down")
    m.add_nonlinear_static_case("Up", {"P": -2.0}, n_steps=4, initial_case="Down")
    r = analyze(m)
    assert not [i.message for i in r.issues if i.severity == "warning" and "stopped" in i.message]
    assert r.joint_displacement("A", "Up")[2] == pytest.approx(0.2, rel=1e-6)
    assert r.joint_displacement("A", "Off")[2] == pytest.approx(0.0, abs=1e-9)
    assert r.base_reaction_envelope("Up").max[2] == pytest.approx(-10.0, rel=1e-6)


@pytest.mark.parametrize("given", ["on the joint", "property", "link"])
def test_the_ground_under_a_joint_spring_settles(given):
    """k = 3000 kN/m whose ground end settles 10 mm, under the guided end of a 4 m beam (12 EI / L³ (1 + phi), shear included):
    u = k 10 mm / (k + kb), and the spring pulls the beam down by kb u - the same however the spring is given.  A spring
    property left the settlement out, unsaid."""
    m = model()
    m.add_point(0, 0, 0, name="A", restraints=UZ_ONLY)
    m.add_point(4, 0, 0, name="B", restraints=(True,) * 6)
    m.add_frame("A", "B", "B", name="F", type="Beam")
    if given == "on the joint":
        m.points["A"].springs = (0, 0, 3000.0)
    else:
        m.add_link_property(LinkProperty("LK", [LinkDOF("U1", k=3000.0)]))
        m.point_spring_properties["K"] = PointSpringProperty("K", stiffness=(0, 0, 3000.0)) if given == "property" else \
            PointSpringProperty("K", links=[SpringLink("LK", "-Z", 0.0)])
        m.points["A"].spring_property = "K"
    m.points["A"].ground_displacements.append(GroundDisplacement("P", (0, 0, -0.01)))
    EI, G = 25e6 * 0.3 * 0.5 ** 3 / 12, 25e6 / 2.4
    phi = 12 * EI / (G * 0.15 * 5 / 6 * 4 ** 2)
    kb = 12 * EI / 4 ** 3 / (1 + phi)
    u = -3000 * 0.01 / (3000 + kb)
    r = analyze(m)
    assert r.joint_displacement("A", "P")[2] == pytest.approx(u, rel=1e-6)
    assert next(x for x in r.joint_reactions("P") if x["Point"] == "A")["FZ"] == pytest.approx(kb * u, rel=1e-6)
    t = r.table("Spring totals", "P")[0]
    assert t["FZ"] == pytest.approx(kb * u, rel=1e-6)
    row = r.table("Spring forces", "P")[0]
    assert abs(row["F1" if given == "link" else "F3"]) == pytest.approx(abs(kb * u), rel=1e-6)
    assert abs(row["U1" if given == "link" else "U3"]) == pytest.approx(0.01 + u, rel=1e-6)


def test_one_way_springs_under_a_mat_of_many_pieces():
    """24 Dec 2026: more than 46 340 equations - the place of a spring in the tangent, row x n + column, passed 2^31 and a
    Nonlinear Static case with one-way springs stopped ("index pointer should start with 0").  A stiff mat, evenly loaded, on
    8 281 one-way springs: it goes down q / k, every pressure is q."""
    m = Model("large", "kN m")
    m.add_material("C", E=25e6, nu=0.2, weight_density=0.0)
    m.add_shell_section(ShellSection("S", "C", thickness=0.5))
    m.add_load_pattern("P", "Other")
    for n, (x, y) in {"A": (0, 0), "B": (18, 0), "C": (18, 18), "D": (0, 18)}.items():
        m.add_point(x, y, 0, name=n)
    a = m.add_area(["A", "B", "C", "D"], "S", name="MAT", type="Floor")
    a.mesh_divisions = (90, 90)
    m.area_spring_properties["AS"] = AreaSpringProperty("AS", (100.0, 100.0, 20000.0), nonlinear3="Compression Only")
    a.spring_property = "AS"
    m.add_area_load("MAT", "P", 60.0)
    m.add_nonlinear_static_case("NL", {"P": 1.0}, n_steps=1, geometric_nonlinearity="None")
    res = analyze(m, cases=["NL"])
    rows = res.spring_forces("NL")
    assert len(rows) == 91 * 91 and 6 * len(rows) > 46340
    assert [r["Pressure"] for r in rows] == pytest.approx([60.0] * len(rows), rel=1e-6)
    assert res.joint_displacement("A", "NL")[2] == pytest.approx(-0.003, rel=1e-6)
    assert res.spring_totals("NL")[0]["FZ"] == pytest.approx(60.0 * 18 * 18, rel=1e-8)


# ------------------------------------------------------------------ more than 46 340 equations (25 Dec 2026, Codex 4.4)
def _free_gb() -> float:
    """Memory free now, GB (no package needed)."""
    import sys
    if sys.platform == "win32":
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in "abcdefg"]
        s = Status(n=ctypes.sizeof(Status))
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return s.b / 2 ** 30
    import os
    return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2 ** 30


def _large_mat(n: int, q: float, density: float = 0.0):
    """A stiff mat of n x n pieces, 0.2 m each, on one-way springs of 20 000 kN/m3; the load down ``q``."""
    m = Model("large", "kN m")
    m.add_material("C", E=25e6, nu=0.2, weight_density=0.0, mass_density=density)
    m.add_shell_section(ShellSection("S", "C", thickness=0.5))
    m.add_load_pattern("P", "Other")
    side = 0.2 * n
    for name, (x, y) in {"A": (0, 0), "B": (side, 0), "C": (side, side), "D": (0, side)}.items():
        m.add_point(x, y, 0, name=name)
    a = m.add_area(["A", "B", "C", "D"], "S", name="MAT", type="Floor")
    a.mesh_divisions = (n, n)
    m.area_spring_properties["AS"] = AreaSpringProperty("AS", (100.0, 100.0, 20000.0), nonlinear3="Compression Only")
    a.spring_property = "AS"
    m.add_area_load("MAT", "P", q)
    return m, side * side


def test_one_way_springs_under_a_mat_of_120_by_120():
    """87 846 equations: down q / k = 3 mm, q under every joint, q x area together."""
    if _free_gb() < 2.0:
        pytest.skip("needs 2 GB of free memory")
    m, area = _large_mat(120, 60.0)
    m.add_nonlinear_static_case("NL", {"P": 1.0}, n_steps=1, geometric_nonlinearity="None")
    res = analyze(m, cases=["NL"])
    rows = res.spring_forces("NL")
    assert len(rows) == 121 * 121 and 6 * len(rows) == 87846
    assert [r["Pressure"] for r in rows] == pytest.approx([60.0] * len(rows), rel=1e-6)
    assert res.joint_displacement("A", "NL")[2] == pytest.approx(-60.0 / 20000.0, rel=1e-6)
    assert res.spring_totals("NL")[0]["FZ"] == pytest.approx(60.0 * area, rel=1e-8)


def test_direct_integration_with_one_way_springs_under_a_large_mat():
    """49 686 equations in a Nonlinear Direct Integration.  The mat goes straight down, one mass on one spring: m a + k u = q per
    square metre, m = density x thickness.  Newmark's average acceleration worked out here by hand, step by step; the largest near
    2 q / k (a load put on at once), and at each step what the springs carry is q - m a."""
    if _free_gb() < 2.0:
        pytest.skip("needs 2 GB of free memory")
    q, k, dt, n = 60.0, 20000.0, 0.005, 8
    mass = 2.5 * 0.5  # (t per m2)
    m, area = _large_mat(90, q, 2.5)
    m.mass_sources["MsSrc1"].include_vertical, m.mass_sources["MsSrc1"].lump_at_stories = True, False
    m.add_time_history_function("ON", [0.0, 1.0], [1.0, 1.0], kind="multiplier")
    m.add_time_history_case("DI", [("Load", "P", "ON", 1.0)], dt=dt, n_steps=n, damping="None", nonlinear=True,
                            geometric_nonlinearity="None", monitor_points=["A", "C"])
    res = analyze(m, cases=["DI"])
    h = res.cases["DI"].history
    t = np.asarray(h["time"])
    u = np.asarray(h["displacements"])
    got = [-u[:, h["monitor_nodes"].index(res._node_of_point(p)), 2] for p in ("A", "C")]
    x, v, a = 0.0, 0.0, q / mass
    want = [0.0]
    for _ in range(n):
        x1 = (q + mass * (4 / dt ** 2 * x + 4 / dt * v + a)) / (k + 4 * mass / dt ** 2)
        a1 = 4 / dt ** 2 * (x1 - x) - 4 / dt * v - a
        v, x, a = v + dt / 2 * (a + a1), x1, a1
        assert k * x + mass * a == pytest.approx(q)  # (force balance of the hand calculation itself)
        want.append(x)
    assert len(t) == n + 1 and 6 * 91 * 91 > 46340
    for g in got:
        assert g == pytest.approx(want, rel=1e-6, abs=1e-12)
    exact = q / k * (1 - math.cos(math.sqrt(k / mass) * dt * int(np.argmax(want))))
    assert max(want) == pytest.approx(exact, rel=0.05) and 1.9 * q / k < max(want) <= 2.0 * q / k
    total = res.spring_totals("DI")[0]
    assert max(abs(total["FZ"]), abs(total["FZMin"])) == pytest.approx(k * max(want) * area, rel=1e-6)
    rows = res.spring_forces("DI")
    assert [r["Pressure"] for r in rows] == pytest.approx([k * max(want)] * len(rows), rel=1e-6)
