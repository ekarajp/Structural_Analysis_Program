"""Frame hinges in fast nonlinear analysis, and Analyze > Analysis Model for Nonlinear Hinges (23 Dec 2026).

The two methods share the hinges' laws but not the solution in time: direct integration (Newmark, every DOF) against
exact modal integration on Ritz vectors.  Besides: statics (m |a| never over My / L), and a frame with no hinge."""
import copy
import math

import numpy as np
import pytest

from structstudio import analyze
from structstudio.design import hinges_dpt1303 as HD
from structstudio.model import Model
from structstudio.model.nonlinear import HingeProperty, NonlinearStaticCase, TimeHistoryCase, TimeHistoryLoad
from test_auto_hinge_options_20261222 import _auto, _mixed
from test_time_history_hinges_20261222 import _cantilever, _motion, _no_hinges

pytest.importorskip("PySide6")
from PySide6 import QtWidgets  # noqa: E402

BOX = [[(-1000.0, 0.0, 0.0), (0.0, 60.0 * c, 60.0 * s), (1000.0, 0.0, 0.0)] for c, s in ((1, 0), (0, 1), (-1, 0), (0, -1))]
FC = dict(behavior="brittle", lose_at_max=True, acceptance=(0.5, 0.8, 1.0))
HINGES = {
    "elastic-plastic": dict(dof="M3", points=[(0.0, 60.0), (0.5, 60.0)], hysteresis="Kinematic", drop_after_e=False),
    "Takeda": dict(dof="M3", points=[(0.0, 60.0), (0.05, 78.0)], hysteresis="Takeda", drop_after_e=False),
    "falling": dict(dof="M3", points=[(0.0, 60.0), (0.02, 66.0), (0.02, 12.0), (0.1, 12.0)], hysteresis="Isotropic",
                    drop_after_e=False),
    "interacting": dict(dof="IPMM", points=[(0.0, 1.0), (0.05, 1.1)], force_sf=0.0, deformation_sf=1.0, pm_surface="User",
                        pm_user_surface=BOX, drop_after_e=False),
    "force controlled": dict(dof="M3", points=[(0.0, 1.0)], force_sf=1.0, max_force=60.0, **FC),
}


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _both(prop, damping="None", nonlinear=True):
    m, top = _cantilever(60.0)
    n = _motion(m, 8.0)
    if prop is None:
        _no_hinges(m)
    else:
        m.hinge_properties["H"] = prop
    m.options.hinges_in_fna = nonlinear
    for name, method in (("DI", "DirectIntegration"), ("FNA", "FNA")):
        m.add_time_history_case(name, [TimeHistoryLoad("Acceleration", "UX", "GM", 1.0)], method=method, n_steps=n, dt=0.01,
                                damping=damping, geometric_nonlinearity="None", monitor_points=[top.name])
    r = analyze(m, ["DI", "FNA"])
    u = [np.asarray(r.time_history(c, top.name, "UX")[1]) for c in ("DI", "FNA")]
    a = np.asarray(r.time_history("FNA", top.name, "UX", "absolute_acceleration")[1])
    return r, u, a


@pytest.mark.parametrize("kind", sorted(HINGES))
def test_the_two_methods_agree(kind):
    r, (di, fna), a = _both(HingeProperty("H", **HINGES[kind]))
    assert len(di) == len(fna) == 601
    assert np.abs(di - fna).max() < 0.01 * np.abs(di).max()
    (x,), (y,) = r.hinge_results("DI"), r.hinge_results("FNA")
    assert (y["State"], y["Performance"]) == (x["State"], x["Performance"])
    assert y["MaxDeformation"] - y["MinDeformation"] == pytest.approx(x["MaxDeformation"] - x["MinDeformation"], rel=0.01)
    # (statics: 60 kN m at 3 m, a mass of 20 t.  23 Dec 2026, Codex P0-02, on purpose: a hinge that breaks does so within the
    # step - its peak is in the envelope, not at a saved step)
    e = r.base_reaction_envelope("FNA")
    assert 19.5 < max(abs(e.max[0]), abs(e.min[0])) <= 20.0 * 1.005 or kind not in ("elastic-plastic", "force controlled")
    assert 20.0 * np.abs(a).max() <= 20.0 * 1.005 or kind not in ("elastic-plastic", "force controlled")


def test_linear_when_asked_as_before():
    r, (_di, fna), _a = _both(HingeProperty("H", **HINGES["elastic-plastic"]), nonlinear=False)
    _r, (_d, free), _a = _both(None)
    assert fna == pytest.approx(free, abs=2e-3 * np.abs(free).max())  # (the elastic column)
    assert any("linear in FNA" in w for w in r.am.warnings + r.cases["FNA"].warnings) and not r.hinge_results("FNA")


@pytest.mark.parametrize("geometry", ["None", "PDelta"])
@pytest.mark.parametrize("dofs", ["M2+M3", "P-M2-M3"])
def test_a_frame_with_standard_hinges_from_its_gravity_case(dofs, geometry):
    """Concrete and steel, ASCE 41-17 and AISC 342-22, started from the gravity case: the histories within 1.5 %, every hinge
    at the same level."""
    m, o, r = _auto(_mixed(), standard="ASCE 41-17", steel_standard=HD.AISC_342, col_dofs=dofs)
    HD.apply(m, r, o)
    for p in m.points.values():
        if p.z > 0:
            p.mass = (15.0, 15.0, 0.0)
    t = np.arange(0.0, 2.001, 0.005)
    m.add_time_history_function("GM", t, 8.0 * np.sin(2 * math.pi * t / 0.45) * np.minimum(t / 0.6, 1.0))
    m.load_cases["G"] = NonlinearStaticCase("G", loads={"Dead": 2.0}, n_steps=5, geometric_nonlinearity=geometry)
    for name, method in (("DI", "DirectIntegration"), ("FNA", "FNA")):
        m.add_time_history_case(name, [TimeHistoryLoad("Acceleration", "UX", "GM", 1.0)], method=method, n_steps=400, dt=0.005,
                                damping="None", geometric_nonlinearity=geometry, initial_case="G")
    r = analyze(m, ["G", "DI", "FNA"])
    a, b = (np.asarray(r.time_history(c, "P6", "UX")[1]) for c in ("DI", "FNA"))
    assert len(a) == len(b) == 401 and np.abs(a - b).max() < 0.015 * np.abs(a).max()
    x, y = ({(h["Frame"], h["DOF"], h["End"]): h for h in r.hinge_results(c)} for c in ("DI", "FNA"))
    assert x.keys() == y.keys() and any(h["State"] not in ("A to B",) for h in x.values())
    assert [k for k in x if x[k]["Performance"] != y[k]["Performance"]] == []


def test_a_fiber_hinge_too():
    from test_fiber_hinge_length_20261222 import _column
    m = _column()[0] if isinstance(_column(), tuple) else _column()
    top = max(m.points.values(), key=lambda p: p.z)
    top.mass = (30.0, 30.0, 0.0)
    f = next(iter(m.frames.values()))
    assert f.hinges and m.hinge_properties[f.hinges[0].property].is_pmm
    t = np.arange(0.0, 1.501, 0.005)
    m.add_time_history_function("GM", t, 9.0 * np.sin(2 * math.pi * t / 0.5) * np.minimum(t / 0.4, 1.0))
    for name, method in (("DI", "DirectIntegration"), ("FNA", "FNA")):
        m.add_time_history_case(name, [TimeHistoryLoad("Acceleration", "UX", "GM", 1.0)], method=method, n_steps=300, dt=0.005,
                                damping="None", geometric_nonlinearity="None")
    r = analyze(m, ["DI", "FNA"])
    a, b = (np.asarray(r.time_history(c, top.name, "UX")[1]) for c in ("DI", "FNA"))
    assert np.abs(a).max() > 1e-3 and np.abs(a - b).max() < 0.03 * np.abs(a).max()


def test_tangent_and_mixed_damping_of_hinges():
    """While the hinge yields, K0 keeps damping the column's whole velocity, KT (no stiffness then) none: the force on the
    mass less with KT; F0 between the two."""
    def top_force(kind, f0=0.5):
        m, top = _cantilever(60.0)
        m.hinge_properties["H"] = HingeProperty("H", **HINGES["elastic-plastic"])
        n = _motion(m, 8.0)
        m.options.hinge_damping, m.options.hinge_damping_f0 = kind, f0
        m.add_time_history_case("TH", [TimeHistoryLoad("Acceleration", "UX", "GM", 1.0)], n_steps=n, dt=0.01, damping="Rayleigh",
                                mass_coefficient=0.0, stiffness_coefficient=0.01, geometric_nonlinearity="None",
                                monitor_points=[top.name])
        r = analyze(m, ["TH"])
        return 20.0 * np.abs(np.asarray(r.time_history("TH", top.name, "UX", "absolute_acceleration")[1])).max()
    k0, kt, mix = top_force("initial"), top_force("tangent"), top_force("mixed")
    assert k0 == pytest.approx(top_force(""), rel=1e-9)  # (the case's own: initial)
    assert 20.0 < kt < 0.97 * mix < 0.97 * 0.97 * k0
    assert top_force("mixed", 1.0) == pytest.approx(k0, rel=1e-6) and top_force("mixed", 0.0) == pytest.approx(kt, rel=1e-3)


def test_files_of_before_stay_linear_and_say_so():
    m, _top = _cantilever(60.0)
    n = _motion(m, 8.0)
    m.add_time_history_case("TH", [TimeHistoryLoad("Acceleration", "UX", "GM", 1.0)], method="FNA", n_steps=n, dt=0.01)
    d = m.to_dict()
    assert Model.from_dict(copy.deepcopy(d)).options.hinges_in_fna and Model.from_dict(copy.deepcopy(d)).older_hinges == []
    old = Model.from_dict({**copy.deepcopy(d), "schema_version": "2.16"})
    assert old.options.hinge_damping == "" and Model.from_dict(copy.deepcopy(d)).options.hinge_damping == "tangent"
    assert not old.options.hinges_in_fna and any("Analysis Model for Nonlinear Hinges" in t for t in old.older_hinges)


def test_an_older_file_with_no_hinge_is_as_a_new_model():
    m, _top = _cantilever(60.0)
    d = {**_no_hinges(m).to_dict(), "schema_version": "2.16"}
    old = Model.from_dict(d)
    assert old.options == m.options and old.older_hinges == []


def test_older_direct_integration_keeps_its_damping_and_says_so():
    m, _top = _cantilever(60.0)
    n = _motion(m, 8.0)
    m.add_time_history_case("TH", [TimeHistoryLoad("Acceleration", "UX", "GM", 1.0)], n_steps=n, dt=0.01)
    old = Model.from_dict({**m.to_dict(), "schema_version": "2.16"})
    assert old.options.hinge_damping == "" and [("tangent stiffness" in t) for t in old.older_hinges] == [True]


def test_a_column_that_loses_its_axial_force_at_once():
    """An axial hinge of 30 kN that falls to a fifth, then to nothing: where it lets go no state balances near by (the
    vertical joints have no mass) - both methods land on the beams' own state; the frame has no damping."""
    m = _mixed()
    for p in m.points.values():
        if p.z > 0:
            p.mass = (15.0, 15.0, 0.0)
    m.hinge_properties["P"] = HingeProperty("P", "P", [(0.0, 1.0), (0.015, 1.1), (0.015, 0.2), (0.025, 0.2)], force_sf=30.0,
                                            deformation_sf=1.0, acceptance=(0.003, 0.012, 0.015), hysteresis="Isotropic")
    m.assign_hinge("C0", "P", 0.0)
    t = np.arange(0.0, 0.601, 0.01)
    m.add_time_history_function("GM", t, 9.0 * np.sin(2 * math.pi * t / 0.5) * np.minimum(t / 0.4, 1.0))
    for name, method in (("DI", "DirectIntegration"), ("FNA", "FNA")):
        m.add_time_history_case(name, [TimeHistoryLoad("Acceleration", "UX", "GM", 1.0)], method=method, n_steps=60, dt=0.01,
                                damping="None")
    r = analyze(m, ["DI", "FNA"])
    (_t, a, Fa), (_t, b, Fb) = r.hinge_loop("DI", 0), r.hinge_loop("FNA", 0)
    assert len(a) == len(b) == 61 and abs(Fb[-1]) < 1e-6 and np.abs(a).max() > 0.025
    assert np.abs(a - b).max() < 0.03 * np.abs(a).max()


def test_the_window_and_the_load_case_form(app, monkeypatch):
    from structstudio.app import dialogs as D, hinge_dialogs as HG
    from structstudio.app.document import Document
    m = _mixed()
    m.add_modal_case("Modal", max_modes=6)
    m.add_time_history_function("GM", [0.0, 0.01, 0.02, 0.03], [0.0, 0.1, -0.1, 0.0])
    m.load_cases["G"] = NonlinearStaticCase("G", loads={"Dead": 1.0})
    doc = Document(m)
    h = HG.HingeAnalysisDialog(doc)
    assert h.fna.isChecked() and h.damp["tangent"].isChecked() and not h.f0.isEnabled()
    h.lin.setChecked(True)
    h.damp["mixed"].setChecked(True)
    h.f0.setValue(0.25)
    h.accept()
    o = doc.model.options
    assert (o.hinges_in_fna, o.hinge_damping, o.hinge_damping_f0) == (False, "mixed", 0.25)
    d = D.DefineDialog(doc, "load_cases", "Load Cases", D.static_case_factory)
    assert d.add_named("TH1", "Time History (direct integration)") and d.add_named("TH2", "Time History (FNA)")
    c = d.table["TH2"]
    assert (c.method, c.modal_case, c.initial_case, c.n_steps, c.dt) == ("FNA", "Modal", "G", 3, 0.01)
    assert c.loads == [TimeHistoryLoad("Acceleration", "UX", "GM", 9.80665)]
    e = d.form.editors
    assert not d.form.show_if.shown("integrator") and d.form.show_if.shown("damping_periods")
    t = e["loads"]
    r = t.add_row("Load", "Dead", "GM")
    assert t.table.item(r, 3).text() == "1"
    e["damping_periods"].setText("0.5")
    said = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a, **k: said.append(a[2]))
    d.accept()
    assert len(said) == 1 and "two numbers" in said[0]
    e["damping_periods"].setText("0.5, 0.1")
    d.accept()
    c = doc.model.load_cases["TH2"]
    assert c.damping_periods == (0.5, 0.1) and c.loads[1] == TimeHistoryLoad("Load", "Dead", "GM", 1.0, 0.0)
    assert doc.model.load_cases["TH1"] == TimeHistoryCase("TH1", c.loads[:1], n_steps=3, modal_case="Modal", initial_case="G")


@pytest.mark.parametrize("method", ["DirectIntegration", "FNA"])
def test_the_loops_of_a_hinge_are_kept_and_drawn(app, method):
    """Elastic-plastic, 60 kN m: the moment never over it, reached; the area of the loops the work of 60 kN m over the plastic
    rotation gone through (a force constant while it turns)."""
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    m, top = _cantilever(60.0)
    n = _motion(m, 8.0)
    m.add_time_history_case("TH", [TimeHistoryLoad("Acceleration", "UX", "GM", 1.0)], method=method, n_steps=n, dt=0.01,
                            damping="None", geometric_nonlinearity="None", save_every=2)
    r = analyze(m, ["TH"])
    t, d, M = r.hinge_loop("TH", 0)
    assert len(t) == len(d) == len(M) == n // 2 + 1 and t[-1] == pytest.approx(n * 0.01)
    assert np.abs(M).max() == pytest.approx(60.0, rel=1e-3)
    h = r.hinge_results("TH")[0]
    assert d[-1] == pytest.approx(h["Deformation"], abs=1e-6) and h["MinDeformation"] <= d.min() + 1e-6
    work = float(np.sum(0.5 * (M[1:] + M[:-1]) * np.diff(d)))
    gone = float(np.sum(np.abs(np.diff(d))[np.minimum(np.abs(M[1:]), np.abs(M[:-1])) > 59.99]))
    assert 60.0 * gone <= work <= 60.0 * float(np.abs(np.diff(d)).sum())
    doc = Document(m)
    doc.results = r
    w = HG.HingeResultsDialog(doc)
    w.table.selectRow(0)
    xs, ys = w.plot.series[0][:2]
    assert len(xs) == len(d) and max(ys) == pytest.approx(M.max()) and "worst of the record" in w.summary.text()
    names = [w.detail.item(i, 0).text() for i in range(w.detail.rowCount())]
    assert "Largest deformation (rad)" in names
