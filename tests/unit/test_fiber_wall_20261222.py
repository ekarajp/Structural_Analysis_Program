"""Fiber wall hinges (as a vertical shear wall hinge with an auto fiber P-M3 hinge; 22 Dec 2026).

Each wall object is one element; its in-plane vertical and shear behaviour is an equivalent
force-based fiber frame from the middle of the bottom edge to the middle of the top edge (edges
kept straight).  Answers worked apart from the program:

* elastic curves: a cantilever stack of wall objects deflects P H^3 / (3 Ec Ig) + P H / (G t lw);
* EPP concrete (no tension) and EPP bars: the base reaches the wall's plastic moment by
  rectangular stress blocks - V = Mp / H (the base section is the element's end section);
* ASCE 41-17 Table 10-19 (i) values and their interpolation, the ratios in US units by hand."""
from __future__ import annotations

import math

import numpy as np
import pytest

E, NU = 25e6, 0.2  # kN/m2


def _stack(stories=5, h=2.0, lw=4.0, t=0.25, elastic=False, divisions=None, boundary="Not confined", rho=True):
    from structstudio.model.loads import LoadPattern
    from structstudio.model.model import Model
    from structstudio.model.nonlinear import NonlinearMaterial, WallHinge
    from structstudio.model.properties import Material, RebarSize, ShellSection
    m = Model("fw", "kN m")
    m.materials["C30"] = Material("C30", type="Concrete", E=E, nu=NU, fc=30e3)
    m.materials["SD40"] = Material("SD40", type="Rebar", E=200e6, fy=400e3, fu=560e3)
    if elastic:
        m.add_nonlinear_material(NonlinearMaterial("CE", "Elastic", {"E": E}))
        m.add_nonlinear_material(NonlinearMaterial("SE", "Elastic", {"E": 200e6}))
    else:
        m.add_nonlinear_material(NonlinearMaterial("CE", "ConcreteEPP", {"fpc": -30e3, "epsc0": 30e3 / E,
                                                                          "epscu": 0.05}))
        m.add_nonlinear_material(NonlinearMaterial("SE", "Steel01", {"Fy": 400e3, "E0": 200e6, "b": 0.0}))
    m.materials["C30"].nonlinear = "CE"
    m.materials["SD40"].nonlinear = "SE"
    m.rebar_sizes["DB16"] = RebarSize("DB16", 0.016, 201.06e-6)
    m.rebar_sizes["DB4"] = RebarSize("DB4", 0.004, 1e-9)
    m.add_shell_section(ShellSection("W", "C30", thickness=t))
    for k in range(stories + 1):
        m.add_point(0, 0, k * h, name=f"L{k}", restraints=(True,) * 6 if k == 0 else (False,) * 6)
        m.add_point(lw, 0, k * h, name=f"R{k}", restraints=(True,) * 6 if k == 0 else (False,) * 6)
    for k in range(stories):
        a = m.add_area([f"L{k}", f"R{k}", f"R{k + 1}", f"L{k + 1}"], "W", name=f"W{k}", type="Wall")
        if divisions:
            a.auto_mesh = False
            a.mesh_divisions = divisions
        a.wall_hinge = WallHinge(kind="Fiber", bar_material="SD40", bar_size="DB16" if rho else "DB4",
                                 spacing=0.2, curtains=2, boundary=boundary)
    m.load_patterns["PUSH"] = LoadPattern("PUSH", "Other", 0.0)
    m.add_point_load(f"L{stories}", "PUSH", force=(0.5, 0, 0))
    m.add_point_load(f"R{stories}", "PUSH", force=(0.5, 0, 0))
    return m


def _push(m, target, n=20, initial=None):
    from structstudio import analyze
    kw = {"initial_case": initial} if initial else {}
    m.add_nonlinear_static_case("PX", {"PUSH": 1.0}, control="Displacement", monitored_point=list(m.points)[-1],
                                monitored_dof="UX", target_displacement=target, n_steps=n,
                                geometric_nonlinearity="None", **kw)
    return analyze(m, ([initial] if initial else []) + ["PX"])


def test_one_element_per_wall_object():
    from structstudio import analyze
    m = _stack(stories=2, divisions=(4, 4))
    m.add_nonlinear_static_case("PX", {"PUSH": 1.0}, n_steps=1, geometric_nonlinearity="None")
    r = analyze(m, ["PX"])
    assert sum(1 for s in r.am.shells if s.object == "W0") == 1


def test_elastic_stack_deflects_as_a_timoshenko_cantilever():
    m = _stack(elastic=True, rho=False)
    r = _push(m, 0.002, n=2)
    c = r.pushover_curve("PX")
    V, d = abs(c[-1]["BaseForce"]), abs(c[-1]["Displacement"])
    H, lw, t = 10.0, 4.0, 0.25
    G = E / (2 * (1 + NU))
    flex = H ** 3 / (3 * E * t * lw ** 3 / 12) + H / (G * t * lw)
    assert d / V == pytest.approx(flex, rel=5e-3)


def test_base_reaches_the_plastic_moment():
    H, lw, t, fc, fy = 10.0, 4.0, 0.25, 30e3, 400e3
    rho = 2 * 201.06e-6 / 0.2
    r = _push(_stack(), 0.15, n=30)
    V = [abs(p["BaseForce"]) for p in r.pushover_curve("PX")]
    c = rho * fy * lw / (t * fc + 2 * rho * fy)
    Mp = (t * fc * c + rho * fy * c) * (lw / 2 - c / 2) + rho * fy * (lw - c) * (c / 2)
    assert V[-1] == pytest.approx(Mp / H, rel=0.01)
    assert V[-1] == pytest.approx(V[-4], rel=0.01)


def test_axial_load_by_hand():
    from structstudio.model.loads import LoadPattern
    H, lw, t, fc, fy, P = 10.0, 4.0, 0.25, 30e3, 400e3, 3000.0
    rho = 2 * 201.06e-6 / 0.2
    m = _stack()
    m.load_patterns["G"] = LoadPattern("G", "Other", 0.0)
    m.add_point_load("L5", "G", force=(0, 0, -P / 2))
    m.add_point_load("R5", "G", force=(0, 0, -P / 2))
    m.add_nonlinear_static_case("GRAV", {"G": 1.0}, n_steps=4, geometric_nonlinearity="None")
    r = _push(m, 0.15, n=30, initial="GRAV")
    V = [abs(p["BaseForce"]) for p in r.pushover_curve("PX")]
    c = (P + rho * fy * lw) / (t * fc + 2 * rho * fy)
    Mp = (t * fc * c + rho * fy * c) * (lw / 2 - c / 2) + rho * fy * (lw - c) * (c / 2)
    assert V[-1] == pytest.approx(Mp / H, rel=0.01)


def test_table_10_19_values_and_interpolation():
    from structstudio.design import hinges_walls41 as W
    assert W.table_10_19(0.05, 3.0, "Confined") == pytest.approx((0.015, 0.020, 0.75, 0.005, 0.015, 0.020))
    assert W.table_10_19(0.30, 7.0, "Not confined") == pytest.approx((0.002, 0.004, 0.20, 0.001, 0.002, 0.004))
    # halfway in both ratios, not confined: the mean of the four rows
    rows = [(0.008, 0.015, 0.60, 0.002, 0.008, 0.015), (0.006, 0.010, 0.30, 0.002, 0.006, 0.010),
            (0.003, 0.005, 0.25, 0.001, 0.003, 0.005), (0.002, 0.004, 0.20, 0.001, 0.002, 0.004)]
    want = tuple(sum(r[i] for r in rows) / 4 for i in range(6))
    assert W.table_10_19(0.175, 5.0, "Not confined") == pytest.approx(want)
    # note b: 80 % of the confined values
    assert W.table_10_19(0.05, 3.0, "Partial") == pytest.approx(tuple(0.8 * v for v in
                                                                      (0.015, 0.020, 0.75, 0.005, 0.015, 0.020)))
    assert W.level(0.0049, W.table_10_19(0.05, 3.0, "Confined")) == "<IO"
    assert W.level(0.016, W.table_10_19(0.05, 3.0, "Confined")) == "LS to CP"
    # the ratios: 1000 kN on a 0.25 x 4 m wall of 30 MPa; V = 500 kN in lb / (in x in x sqrt(psi))
    ax, sh = W.ratios_si(0.0, 0.0, 400e6, 1000e3, 0.25, 4.0, 30e6, 500e3)
    assert ax == pytest.approx(1000e3 / (0.25 * 4.0 * 30e6))
    v_lb = 500e3 / 4.4482216152605
    assert sh == pytest.approx(v_lb / ((0.25 / 0.0254) * (4.0 / 0.0254) * math.sqrt(30e6 / 6894.757293168)))


def test_results_plastic_rotation_and_status():
    r = _push(_stack(boundary="Confined"), 0.15, n=30)
    first = {w["Wall"]: w for w in r.wall_hinge_results("PX", 0)}
    last = {w["Wall"]: w for w in r.wall_hinge_results("PX", -1)}
    assert first["W0"]["Kind"] == "Fiber" and first["W0"]["ThetaPBottom"] == 0.0 and first["W0"]["Status"] == "<IO"
    w = last["W0"]
    assert w["ThetaPBottom"] > 0.0 and w["State"].startswith("Bars yielded")
    assert w["Criteria"]["CP"] > w["Criteria"]["LS"] > w["Criteria"]["IO"] > 0
    assert w["HingeLength"] == pytest.approx(min(0.5 * 4.0, 2.0))
    # the upper walls stay below yield (moment falls with height)
    assert last["W4"]["ThetaPBottom"] == 0.0
    # the base moment is the base shear times the height (the shell's small drilling tie takes
    # a few hundredths of a percent)
    V = abs(r.pushover_curve("PX")[-1]["BaseForce"])
    assert abs(w["MBottom"]) == pytest.approx(V * 10.0, rel=1e-3)


def test_fiber_wall_time_history_runs():
    from structstudio import analyze
    from structstudio.model.nonlinear import TimeHistoryLoad
    m = _stack(stories=3)
    for k in (1, 2, 3):
        m.points[f"L{k}"].mass = (30.0, 30.0, 0.0)
        m.points[f"R{k}"].mass = (30.0, 30.0, 0.0)
    t = np.arange(0, 3.0001, 0.01)
    m.add_time_history_function("GM", t, 8.0 * np.sin(2 * math.pi * t / 0.3) * np.minimum(t, 1.0))
    m.add_time_history_case("TH", [TimeHistoryLoad("Acceleration", "UX", "GM", 1.0)], n_steps=len(t) - 1, dt=0.01,
                            geometric_nonlinearity="None", monitor_points=["L3"])
    r = analyze(m, ["TH"])
    _, u = r.time_history("TH", "L3", "UX")
    assert np.all(np.isfinite(u)) and np.abs(u).max() > 0
    rows = {w["Wall"]: w for w in r.wall_hinge_results("TH")}
    assert rows["W0"]["PeakThetaP"] >= max(rows["W0"]["ThetaPBottom"], rows["W0"]["ThetaPTop"])


def test_wall_forces_follow_the_frame_with_the_shells_signs():
    """Shell results of a fiber wall: F22 = N/lw - 12 M y / lw^3 and F12 = V / lw from the equivalent
    frame; signs as the linear shell's under the same load (an elastic wall)."""
    from structstudio import analyze
    m = _stack(elastic=True, rho=False)
    m.add_linear_static_case("LIN", {"PUSH": 1.0})
    m.add_nonlinear_static_case("NL", {"PUSH": 1.0}, n_steps=1, geometric_nonlinearity="None")
    r = analyze(m, ["LIN", "NL"])
    for sh in r.am.shells:
        if sh.object != "W0":
            continue
        Fl = np.asarray(r.cases["LIN"].shell_resultants[sh.id]["F"])
        Fn = np.asarray(r.cases["NL"].shell_resultants[sh.id]["F"])
        assert np.sign(Fn[:, 1]).tolist() == np.sign(Fl[:, 1]).tolist()
        assert Fn[:, 2] == pytest.approx(np.full(4, 1000.0 / 4.0), rel=1e-3)  # V = 1 kN over 4 m (N/m)
        assert np.sign(Fl[:, 2].mean()) == np.sign(Fn[:, 2].mean())


def test_hinge_results_window_shows_fiber_walls():
    from PySide6 import QtWidgets
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    m = _stack(boundary="Confined")
    doc = Document(m)
    doc.results = _push(m, 0.15, n=12)
    d = HG.HingeResultsDialog(doc)
    d.case.setCurrentText("PX")
    d._case()
    heads = [d.walls.horizontalHeaderItem(c).text() for c in range(d.walls.columnCount())]
    assert d.walls.rowCount() == 5 and heads[1] == "Type" and heads[7] == "Status"
    rows = {d.walls.item(i, 0).text(): i for i in range(5)}
    assert d.walls.item(rows["W0"], 1).text() == "Fiber"
    assert float(d.walls.item(rows["W0"], 4).text()) > 0
    d.close()
    app.processEvents()


def test_floor_nodes_on_a_fiber_wall_are_tied_to_it():
    """A floor meshed against a fiber wall (one element): the floor's nodes along the wall's top
    edge follow the wall (ties), and the wall takes about what the meshed wall takes (1 %)."""
    from structstudio import analyze
    from structstudio.model.loads import LoadPattern
    from structstudio.model.properties import ShellSection
    got = []
    for hinge in (True, False):
        m = _stack(stories=2, h=3.0)
        if not hinge:
            for a in m.areas.values():
                a.wall_hinge = None
        m.add_shell_section(ShellSection("S20", "C30", thickness=0.2))
        m.add_point(0, 4, 3.0, name="F1", restraints=(True, True, True, False, False, False))
        m.add_point(4, 4, 3.0, name="F2", restraints=(True, True, True, False, False, False))
        m.add_area(["L1", "R1", "F2", "F1"], "S20", name="SL", type="Floor")
        m.load_patterns["DL"] = LoadPattern("DL", "Dead", 0.0)
        m.add_area_load("SL", "DL", 5.0)
        m.add_linear_static_case("LIN", {"DL": 1.0})
        r = analyze(m, ["LIN"])
        R = r.cases["LIN"].reactions
        if hinge:
            assert len(r.am.ties) > 0 and all(t.object in ("W1", "W0") for t in r.am.ties)
        assert sum(v[2] for v in R.values()) == pytest.approx(80000.0)
        got.append(sum(v[2] for k, v in R.items() if r.am.nodes[k].point in ("L0", "R0")))
    assert got[0] == pytest.approx(got[1], rel=0.02)
