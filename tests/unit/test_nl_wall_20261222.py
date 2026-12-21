"""Nonlinear wall element (layered membrane, directional; 22 Dec 2026 - wall hinges step 2a).

Answers worked apart from the element:
* linear limit (both curves linear, nu = 0): the element is the program's linear shell - every
  stiffness term and the internal force of any displacement;
* uniform vertical strain: N22 = t sigma_c(e) + rho_t sigma_s(e), N11 = N12 = 0, per length;
* the tangent is the derivative of the internal force (finite differences) past cracking and
  yielding."""
from __future__ import annotations

import math

import numpy as np
import pytest

from structstudio.engine.elements.shell import ShellFormulation
from structstudio.engine.nonlinear.materials import Concrete01, Elastic, ElasticPP, Steel01
from structstudio.engine.nonlinear.wall import NLWallShell
from structstudio.mesh.analysis_model import ShellElement

E, T = 25e9, 0.25


def _shell(L=2.0, H=3.0, nu=0.0, kind="ShellThick", x0=0.0):
    el = ShellElement(1, "W1", (0, 1, 2, 3), E, nu, E / (2 * (1 + nu)), T, T, kind, 600.0, 6000.0, np.ones(8))
    xyz = np.array([[x0, 0, 0], [x0 + L, 0, 0], [x0 + L * 1.1, 0, H], [x0 - 0.1 * L, 0, H]])  # (not a rectangle)
    return ShellFormulation(el, xyz)


def test_axes_vertical_wall():
    s = _shell()
    assert np.allclose(s.axes[1], [0, 0, 1])  # (local 2 up: s22 vertical)


def test_linear_limit_is_the_linear_shell():
    s = _shell()
    w = NLWallShell(s, Elastic(E), None, 0.0, E)
    K = s.stiffness_global()
    w.set_trial(np.zeros(24))
    assert np.allclose(w.k, K, rtol=1e-9, atol=1e-6 * np.abs(K).max())
    assert np.allclose(w.initial_stiffness_global(), K, rtol=1e-9, atol=1e-6 * np.abs(K).max())
    u = np.random.default_rng(3).normal(size=24) * 1e-4
    w.set_trial(u)
    assert np.allclose(w.p, K @ u, rtol=1e-8, atol=1e-8 * np.abs(K @ u).max())


def test_uniform_vertical_strain_by_hand():
    s = _shell(kind="ShellThick")
    s.xyz[:] = [[0, 0, 0], [2, 0, 0], [2, 0, 3], [0, 0, 3]]
    s = ShellFormulation(s.el, s.xyz)
    fy, Es, rho = 400e6, 200e9, 2 * 0.0002 / 0.2  # (DB16 @ 200 mm, two curtains)
    conc = ElasticPP(E, 0.002, -0.002)  # (yields at 0.002 in tension and compression)
    w = NLWallShell(s, conc, Steel01(fy, Es, 0.0), rho, E)
    for e in (-0.001, -0.003, 0.0005, 0.004):
        u = np.zeros(24)
        for n in (2, 3):  # top nodes up by e H
            u[6 * n + 2] = e * 3.0
        w.set_trial(u)
        sc = np.clip(E * e, -E * 0.002, E * 0.002)
        ss = np.clip(Es * e, -fy, fy)
        assert w.N[:, 1] == pytest.approx(np.full(4, T * sc + rho * ss), rel=1e-9)
        assert np.abs(w.N[:, [0, 2]]).max() < 1e-6 * abs(w.N[0, 1])
        # top nodes carry the force: 2 x (N22 L / 2)
        assert w.p[6 * 2 + 2] + w.p[6 * 3 + 2] == pytest.approx((T * sc + rho * ss) * 2.0, rel=1e-9)


def test_tangent_is_the_derivative_past_cracking_and_yield():
    s = _shell()
    w = NLWallShell(s, Concrete01(-30e6, -0.002, -6e6, -0.0035), Steel01(400e6, 200e9, 0.02), 0.004, E)
    rng = np.random.default_rng(7)
    u0 = np.zeros(24)
    u0[6 * 2 + 2], u0[6 * 3 + 2] = 0.012, -0.009  # (bending: one side cracks/yields, the other crushes)
    u0[6 * 2], u0[6 * 3] = 0.004, 0.004
    w.set_trial(u0)
    k, p0 = w.k.copy(), w.p.copy()
    du = rng.normal(size=24) * 1e-7
    w.set_trial(u0 + du)
    p1 = w.p.copy()
    w.set_trial(u0 - du)
    p2 = w.p.copy()
    assert np.allclose((p1 - p2) / 2, k @ du, rtol=1e-3, atol=1e-4 * np.abs(k @ du).max())
    assert np.abs(p0).max() > 0


def test_commit_and_revert_keep_the_history():
    s = _shell()
    w = NLWallShell(s, ElasticPP(E, 0.001, -0.001), None, 0.0, E)
    u = np.zeros(24)
    u[14], u[20] = -0.009, -0.009  # (3 m x 0.003 compression: yields)
    w.set_trial(u)
    w.commit()
    w.set_trial(np.zeros(24))  # back to zero displacement: a residual tension (plastic strain)
    assert np.all(w.N[:, 1] > 0)
    w.revert()
    w.set_trial(u)
    assert np.allclose(w.N[:, 1], -T * E * 0.001)


# ------------------------------------------------------------------ a wall pushed to its strength
def _cantilever_wall(n=16, H=10.0, lw=4.0, rows=4, hinge=True):
    from structstudio.model.model import Model
    from structstudio.model.nonlinear import NonlinearMaterial, WallHinge
    from structstudio.model.properties import Material, RebarSize, ShellSection
    from structstudio.model.loads import LoadPattern
    m = Model("wall", "kN m")
    m.materials["C30"] = Material("C30", type="Concrete", E=25e6, nu=0.0, fc=30e3)
    m.materials["SD40"] = Material("SD40", type="Rebar", E=200e6, fy=400e3, fu=560e3)
    m.add_nonlinear_material(NonlinearMaterial("CEPP", "ConcreteEPP", {"fpc": -30e3, "epsc0": 30e3 / 25e6,
                                                                        "epscu": 0.05}))
    m.add_nonlinear_material(NonlinearMaterial("SEPP", "Steel01", {"Fy": 400e3, "E0": 200e6, "b": 0.0}))
    m.materials["C30"].nonlinear = "CEPP"
    m.materials["SD40"].nonlinear = "SEPP"
    m.rebar_sizes["DB16"] = RebarSize("DB16", 0.016, 201.06e-6)
    m.add_shell_section(ShellSection("W25", "C30", thickness=0.25))
    dx = lw / n
    for i in range(n + 1):
        m.add_point(i * dx, 0, 0, name=f"B{i}", restraints=(True,) * 6)
        m.add_point(i * dx, 0, H, name=f"T{i}")
    m.load_patterns["PUSH"] = LoadPattern("PUSH", "Other", 0.0)
    for i in range(n):
        a = m.add_area([f"B{i}", f"B{i + 1}", f"T{i + 1}", f"T{i}"], "W25", name=f"W{i}", type="Wall")
        a.auto_mesh = False
        a.mesh_divisions = (1, rows)
        if hinge:
            a.wall_hinge = WallHinge(kind="Layered", bar_material="SD40", bar_size="DB16", spacing=0.2, curtains=2)
    for i in range(n + 1):
        m.add_point_load(f"T{i}", "PUSH", force=(1.0 if 0 < i < n else 0.5, 0, 0))
    return m


def test_cantilever_wall_reaches_its_plastic_moment():
    """Uniform vertical bars (2 curtains DB16 @ 0.2 m), no axial force, EPP concrete (no tension) and
    EPP bars: the plastic moment of the 4 m wall by hand (rectangular stress blocks), at the
    critical sampling level (the first row of Gauss points, z_g above the base): V = Mp / (H - z_g).
    Elements 0.25 x 0.5 m (aspect 2): within 2 %.  (Tall elements over-estimate: 0.25 x 2.5 m gave
    +7 % - the builder warns past an aspect ratio of 4.)"""
    from structstudio import analyze
    H, lw, t, fc, fy = 10.0, 4.0, 0.25, 30e3, 400e3
    rho = 2 * 201.06e-6 / 0.2
    m = _cantilever_wall(rows=20)
    m.add_nonlinear_static_case("PUSHX", {"PUSH": 1.0}, control="Displacement", monitored_point="T0",
                                monitored_dof="UX", target_displacement=0.12, n_steps=30,
                                geometric_nonlinearity="None")
    r = analyze(m, ["PUSHX"])
    curve = r.pushover_curve("PUSHX")
    V = [abs(p["BaseForce"]) for p in curve]
    c = rho * fy * lw / (t * fc + 2 * rho * fy)  # (compression length)
    Mp = (t * fc * c + rho * fy * c) * (lw / 2 - c / 2) + rho * fy * (lw - c) * (c / 2)
    z_g = (H / 20) * (1 - 1 / math.sqrt(3)) / 2
    assert V[-1] == pytest.approx(Mp / (H - z_g), rel=0.02)
    assert V[-1] == pytest.approx(V[-4], rel=0.01)  # (a plateau)


def test_wall_without_hinge_is_linear():
    from structstudio import analyze
    m = _cantilever_wall(hinge=False)
    m.add_nonlinear_static_case("PUSHX", {"PUSH": 1.0}, control="Displacement", monitored_point="T0",
                                monitored_dof="UX", target_displacement=0.12, n_steps=6,
                                geometric_nonlinearity="None")
    V = [abs(p["BaseForce"]) for p in analyze(m, ["PUSHX"]).pushover_curve("PUSHX")]
    assert V[-1] == pytest.approx(6 * V[1], rel=1e-6)


def test_wall_hinge_saves_and_opens():
    from structstudio.model.model import Model
    m = _cantilever_wall(n=2)
    m.areas["W0"].wall_hinge.end_bars = 4
    m.areas["W0"].wall_hinge.end_bar_size = "DB16"
    m.areas["W0"].wall_hinge.end_length = 0.4
    w = Model.from_json(m.to_json()).areas["W0"].wall_hinge
    assert (w.kind, w.bar_size, w.spacing, w.curtains, w.end_bars, w.end_length) == ("Layered", "DB16", 0.2, 2, 4, 0.4)


def test_tall_wall_elements_are_warned():
    from structstudio import analyze
    m = _cantilever_wall(rows=4)
    m.add_nonlinear_static_case("PUSHX", {"PUSH": 1.0}, control="Displacement", monitored_point="T0",
                                monitored_dof="UX", target_displacement=0.01, n_steps=2,
                                geometric_nonlinearity="None")
    r = analyze(m, ["PUSHX"])
    assert any("aspect" in w for w in r.am.warnings)


def test_axial_load_raises_the_wall_strength_by_hand():
    """3000 kN on the wall first (nonlinear gravity case), then the push: the compression length and
    the plastic moment with the axial force (rectangular blocks), V = Mp / (H - z_g) within 2 %."""
    from structstudio import analyze
    from structstudio.model.loads import LoadPattern
    H, lw, t, fc, fy, P = 10.0, 4.0, 0.25, 30e3, 400e3, 3000.0
    rho = 2 * 201.06e-6 / 0.2
    m = _cantilever_wall(rows=20)
    m.load_patterns["G"] = LoadPattern("G", "Other", 0.0)
    for i in range(17):
        m.add_point_load(f"T{i}", "G", force=(0, 0, -P / 16 * (0.5 if i in (0, 16) else 1.0)))
    m.add_nonlinear_static_case("GRAV", {"G": 1.0}, n_steps=4, geometric_nonlinearity="None")
    m.add_nonlinear_static_case("PUSHX", {"PUSH": 1.0}, control="Displacement", monitored_point="T0",
                                monitored_dof="UX", target_displacement=0.12, n_steps=30, initial_case="GRAV",
                                geometric_nonlinearity="None")
    r = analyze(m, ["GRAV", "PUSHX"])
    V = [abs(p["BaseForce"]) for p in r.pushover_curve("PUSHX")]
    c = (P + rho * fy * lw) / (t * fc + 2 * rho * fy)
    Mp = (t * fc * c + rho * fy * c) * (lw / 2 - c / 2) + rho * fy * (lw - c) * (c / 2)
    z_g = (H / 20) * (1 - 1 / math.sqrt(3)) / 2
    assert V[-1] == pytest.approx(Mp / (H - z_g), rel=0.02)


def test_wall_time_history_runs_and_departs_from_the_linear_wall():
    from structstudio import analyze
    from structstudio.model.nonlinear import TimeHistoryLoad
    m = _cantilever_wall(n=8, rows=10)
    for i in range(9):
        m.points[f"T{i}"].mass = (20.0, 20.0, 0.0)
    t = np.arange(0, 4.0001, 0.01)
    m.add_time_history_function("GM", t, 6.0 * np.sin(2 * math.pi * t / 0.5) * np.minimum(t, 1.0))
    m.add_time_history_case("TH", [TimeHistoryLoad("Acceleration", "UX", "GM", 1.0)], n_steps=len(t) - 1, dt=0.01,
                            geometric_nonlinearity="None", monitor_points=["T0"])
    tt, u = analyze(m, ["TH"]).time_history("TH", "T0", "UX")
    for a in m.areas.values():
        a.wall_hinge = None
    _, ul = analyze(m, ["TH"]).time_history("TH", "T0", "UX")
    assert np.all(np.isfinite(u)) and np.abs(u).max() > 0
    # (no tension in the concrete: the hinged wall is softer from the start - larger peaks)
    assert np.abs(u).max() > 1.2 * np.abs(ul).max()


def test_assign_wall_hinge_command(qapp=None):
    """Assign > Wall > Wall Hinge: its form (values of the wall picked) and what Assign does; one
    undo step takes it back."""
    from PySide6 import QtWidgets
    from structstudio.app.document import Document
    from structstudio.app.forms import FormDialog
    from structstudio.app.menu_commands import MenuCommandsMixin
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    m = _cantilever_wall(n=2, hinge=False)
    doc = Document(m)

    class Stub(MenuCommandsMixin):
        def __init__(self):
            self.doc = doc
            self.spec = None

        def assign_form(self, key, title, picks, apply, fields=None, widget=None, note=None):
            self.spec = (title, apply, fields)

    st = Stub()
    MenuCommandsMixin.assign_wall_hinge(st)
    title, apply, fields = st.spec
    f = fields(m.areas["W0"])
    d = FormDialog(title, f)
    v = d.values()
    # (2026-12-22, on purpose: the bars moved to the walls' own (Detailing > Add/Edit Wall Rebar) - the
    # form keeps the type, the hinge length, the boundary and the P-M3 strength factors)
    assert v["on"] is False and "mat" not in v and v["fc_f"] == 1.0 and v["fy_f"] == 1.0
    assert v["kind"].startswith("Fiber") and v["boundary"] == "Not confined" and v["lp"] == 0.0
    v.update(on=True, boundary="Confined", kind="Layered membrane (each element)")
    msg = apply(["W0", "W1"], v)
    assert "no bars on W0, W1" in msg and "Detailing > Add/Edit Wall Rebar" in msg
    wh = doc.model.areas["W1"].wall_hinge
    assert (wh.kind, wh.boundary, wh.hinge_length, wh.fc_factor) == ("Layered", "Confined", 0.0, 1.0)
    assert doc.model.areas["W0"].wall_hinge is not doc.model.areas["W1"].wall_hinge
    assert apply(["W0"], dict(v, fy_f=0.0)) == "Strength factors must be more than zero."
    doc.undo()
    assert doc.model.areas["W1"].wall_hinge is None
    app.processEvents()


def test_wall_hinge_results_by_step():
    """The wall's state: elastic at the first push step, the base bars past yield (fy/Es = 0.002)
    at the last; the strains now lie within the peaks reached."""
    from structstudio import analyze
    m = _cantilever_wall(n=8, rows=10)
    m.add_nonlinear_static_case("PUSHX", {"PUSH": 1.0}, control="Displacement", monitored_point="T0",
                                monitored_dof="UX", target_displacement=0.12, n_steps=20,
                                geometric_nonlinearity="None")
    r = analyze(m, ["PUSHX"])
    first = {w["Wall"]: w for w in r.wall_hinge_results("PUSHX", 0)}
    last = {w["Wall"]: w for w in r.wall_hinge_results("PUSHX", -1)}
    assert set(last) == {f"W{i}" for i in range(8)} and all(w["Elements"] == 10 for w in last.values())
    assert all(w["State"] == "Elastic" for w in first.values())
    assert last["W0"]["YieldStrain"] == pytest.approx(0.002)
    assert "Bars yielded" in last["W0"]["State"] or "Bars yielded" in last["W7"]["State"]
    for w in last.values():
        assert w["PeakCompression"] - 1e-12 <= w["MinStrain"] <= w["MaxStrain"] <= w["PeakTension"] + 1e-12


def test_hinge_results_window_lists_the_walls():
    from PySide6 import QtWidgets
    from structstudio import analyze
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    m = _cantilever_wall(n=4, rows=6)
    m.add_nonlinear_static_case("PUSHX", {"PUSH": 1.0}, control="Displacement", monitored_point="T0",
                                monitored_dof="UX", target_displacement=0.08, n_steps=8,
                                geometric_nonlinearity="None")
    doc = Document(m)
    doc.results = analyze(m, ["PUSHX"])
    d = HG.HingeResultsDialog(doc)
    d.case.setCurrentText("PUSHX")
    d._case()
    assert not d.walls.isHidden() and d.walls.rowCount() == 4
    assert d.walls.horizontalHeaderItem(11).text() == "State"
    d.step.setValue(1)
    assert all(d.walls.item(i, 11).text() == "Elastic" for i in range(4))
    d.close()
    app.processEvents()
