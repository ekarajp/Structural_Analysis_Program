"""24 Dec 2026 (Codex P0-01, P0-02): a fiber hinge beside shear, torsion and bending hinges, end releases and limits of its member.
Before, the fiber hinge took the place of all of them: a 2 kN shear hinge let 12.9 kN through.

The answers: statics (the force through a hinge is no more than its strength), and hinges in series - at one force the tip moves by
the fiber member's share, worked out in test_fiber_hinge_independent_20261223 from the materials' curves written out there, and by
the hinge's."""
import dataclasses
import math

import numpy as np
import pytest

import test_fiber_hinge_independent_20261223 as FI
from structstudio import analyze
from structstudio.engine.nonlinear.hinge_place import conflicts, generated
from structstudio.engine.solvers import Engine
from structstudio.mesh.mesher import build_analysis_model
from structstudio.model import ModelError
from structstudio.model.loads import TimeHistoryFunction
from structstudio.model.nonlinear import (FiberSectionDef, FrameHingeAssignment as At, FrameNonlinearProperty, HingeProperty,
                                          NonlinearMaterial, TimeHistoryLoad)

PUSH = {"X": ((1.0, 0, 0), (0, 0, 0), "UX"), "Y": ((0, 1.0, 0), (0, 0, 0), "UY"), "T": ((0, 0, 0), (0, 0, 1.0), "RZ")}


def flat(name, dof, strength, hard=0.0, **k):
    return HingeProperty(name, dof, [(0.0, 1.0), (0.5, 1.0 + hard)], force_sf=strength, deformation_sf=1.0, **k)


def column(kind="PMM", extra=(), axis="X", target=0.03, n=60, P=400.0, first="fiber", **frame):
    """The 6 m cantilever of the fiber tests with hinges ``extra`` [(property, place)] beside its fiber hinge (kind None: none)."""
    m = FI._model(P=P, lp=0.1, target=target, n=n)
    f, h = m.frames["F"], m.hinge_properties["H"]
    m.hinge_properties["H"] = dataclasses.replace(h, dof=kind or "PMM")
    rows = [At("H", 0.0)] if kind else []
    for p, x in extra:
        m.hinge_properties[p.name] = p
        rows.append(At(p.name, x))
    f.hinges = rows if first == "fiber" else rows[::-1]
    for k, v in frame.items():
        setattr(f, k, v)
    ld = next(q for q in m.points["Z"].loads if q.pattern == "LAT")
    ld.force, ld.moment = PUSH[axis][:2]
    c = m.load_cases["PU"]
    c.monitored_dof, c.target_displacement, c.n_steps = PUSH[axis][2], target, n
    return m


def pushed(m):
    r = analyze(m, ["G", "PU"])
    st = r.cases["PU"].history["steps"]
    c = r.pushover_curve("PU")
    return r, np.array([q["Displacement"] for q in c]), np.array([q.get("LoadFactor", 0.0) for q in c]), st[-1]["hinges"]


@pytest.fixture(scope="module")
def alone():
    """(tip displacement m, force kN) of the column with its fiber hinge alone, on its own."""
    return FI._curve(FI.Section(400.0), 0.6)


# ------------------------------------------------------------------ P0-01
@pytest.mark.parametrize("kind", ["PMM", "FPM3"])
@pytest.mark.parametrize("cap", [1.0, 2.0, 5.0, 15.0])
@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("place", [0.0, 0.5, 1.0])
def test_a_shear_hinge_yields_beside_the_fibers(alone, kind, cap, sign, place):
    r, u, V, hs = pushed(column(kind, [(flat("S", "V2", cap), place)], target=sign * 0.03))
    assert V[-1] == pytest.approx(sign * cap, rel=1e-6)
    assert sorted(h["dof"] for h in hs) == sorted([kind, "V2"])
    s = next(h for h in hs if h["dof"] == "V2")
    assert s["force"] == pytest.approx(sign * cap * 1e3, rel=1e-6)
    member = float(np.interp(cap, alone[1], alone[0]))
    assert s["deformation"] == pytest.approx(sign * (0.03 - member), rel=2e-3)
    b = next(h for h in hs if h["dof"] == kind)
    assert b["force"] == pytest.approx(cap * 6e3, rel=1e-6)
    assert not any("ignored" in w for w in r.am.warnings)


@pytest.mark.parametrize("first", ["fiber", "shear"])
def test_both_yield_and_share_the_displacement(alone, first):
    """A hardening shear hinge that yields before the fibers: each force is where the two displacements add up."""
    _r, u, V, _h = pushed(column("PMM", [(flat("S", "V2", 14.0, hard=10.0), 0.0)], target=0.06, n=120, first=first))
    F = np.linspace(0.05, 0.98 * alone[1].max(), 4000)
    tip = np.interp(F, alone[1][:np.argmax(alone[1]) + 1], alone[0][:np.argmax(alone[1]) + 1]) + np.maximum(F / 14.0 - 1.0, 0.0) * 0.05
    for x in (0.01, 0.02, 0.03, 0.04, 0.05, 0.06):
        assert np.interp(x, u, V) == pytest.approx(np.interp(x, tip, F), rel=6e-3), x


@pytest.mark.parametrize("dof,axis,target", [("V3", "Y", 0.03), ("V3", "Y", -0.03), ("T", "T", 0.02), ("T", "T", -0.02)])
@pytest.mark.parametrize("kind", ["PMM", "FPM3"])
def test_the_other_shear_and_the_torsion_hinge(alone, kind, dof, axis, target):
    """V3 by a push along Y, T by a turn about the axis: held at their strength; the rest is the member's."""
    _r, u, V, hs = pushed(column(kind, [(flat("S", dof, 2.0), 0.0)], axis=axis, target=target, P=400.0))
    assert V[-1] == pytest.approx(math.copysign(2.0, target), rel=1e-6)
    s = next(h for h in hs if h["dof"] == dof)
    if dof == "T":
        J, G = 0.0036053333333333345, FI.EC / 2.4
        member = 2.0 * 6.0 / (G * J)  # (the fiber hinge leaves torsion elastic)
        assert abs(s["deformation"]) == pytest.approx(0.02 - member, rel=1e-3)
    elif kind == "PMM":
        assert abs(s["deformation"]) == pytest.approx(0.03 - np.interp(2.0, alone[1], alone[0]), rel=2e-3)


def test_three_hinges_with_the_fibers_at_once():
    m = column("PMM", [(flat("A", "V2", 2.0), 0.0), (flat("B", "V3", 1.5), 0.0), (flat("C", "T", 1.0), 0.0)], target=0.03)
    ld = next(q for q in m.points["Z"].loads if q.pattern == "LAT")
    ld.force, ld.moment = (1.0, 0.7, 0.0), (0, 0, 0.4)
    _r, _u, V, hs = pushed(m)
    by = {h["dof"]: h["force"] for h in hs}
    assert V[-1] == pytest.approx(2.0, rel=1e-6)  # (V2 first: 1.5 / 0.7 = 2.14, 1 / 0.4 = 2.5)
    assert abs(by["V3"]) == pytest.approx(1400.0, rel=1e-6) and abs(by["T"]) == pytest.approx(800.0, rel=1e-6)


def test_units_mesh_and_end_offsets_change_nothing():
    base = pushed(column("PMM", [(flat("S", "V2", 5.0), 0.0)]))
    m = column("PMM", [(flat("S", "V2", 5.0), 0.0)])
    r2 = analyze(m.convert_units("N mm"), ["G", "PU"]).pushover_curve("PU")
    assert np.allclose([q["Displacement"] / 1e3 for q in r2], base[1], rtol=1e-6)
    assert np.allclose([q["BaseForce"] / 1e3 for q in r2], base[2], rtol=1e-4)
    # the member in two pieces, the shear hinge in the upper one
    r = pushed(column("PMM", [(flat("S", "V2", 5.0), 0.6)]))
    assert np.allclose(r[2], base[2], rtol=1e-3)  # (a hinge is 1000 times as stiff as the piece it is on, before it yields)
    # rigid offsets of 0.5 m at the base: the hinges at the face, the arm 5.5 m
    r = pushed(column("PMM", [(flat("S", "V2", 5.0), 0.0)], end_offset_i=0.5, rigid_factor=1.0))
    b = next(h for h in r[3] if h["dof"] == "PMM")
    assert r[2][-1] == pytest.approx(5.0, rel=1e-6) and b["force"] == pytest.approx(5.0 * 5.5e3, rel=1e-6)


@pytest.mark.parametrize("hyst,back", [("Kinematic", -5.0), ("Isotropic", -5.0)])
def test_there_and_back(alone, hyst, back):
    """+30 mm, then -30 mm: the shear hinge gives +5 and -5 kN; on the way the fibers, under their strength, stay on their line."""
    m = column("PMM", [(flat("S", "V2", 5.0, hysteresis=hyst), 0.0)])
    c = m.load_cases["PU"]
    m.load_cases["BACK"] = dataclasses.replace(c, name="BACK", initial_case="PU", target_displacement=-0.06)
    r = analyze(m, ["G", "PU", "BACK"])
    end = r.cases["BACK"].history["steps"][-1]
    s = next(h for h in end["hinges"] if h["dof"] == "V2")
    total = r.joint_displacement("Z", "BACK")[0]
    assert s["force"] == pytest.approx(back * 1e3, rel=1e-6)
    assert s["max_deformation"] > 0 and s["min_deformation"] < 0
    # at rest the tip is where the hinge and the member's elastic part add up
    assert total - s["deformation"] == pytest.approx(-np.interp(5.0, alone[1], alone[0]), rel=0.05)


def test_a_fiber_member_takes_shear_and_torsion_hinges_too():
    m = column(None, [(flat("S", "V2", 5.0), 0.0)])
    m.nonlinear_materials["S"] = NonlinearMaterial.rebar("S", 400e3, 200e6, 0.01)
    m.fiber_sections["FS"] = FiberSectionDef("FS", "Custom", fibers=[(y, z, 0.01, "S") for y in (-0.15, 0.15) for z in (-0.15, 0.15)])
    m.frame_nonlinear["FN"] = FrameNonlinearProperty("FN", "FS")
    m.frames["F"].nonlinear = "FN"
    _r, _u, V, hs = pushed(m)
    assert V[-1] == pytest.approx(5.0, rel=1e-6) and [h["dof"] for h in hs if h["dof"] == "V2"] == ["V2"]
    m.frames["F"].hinges = [At("B", 0.0)]
    m.hinge_properties["B"] = flat("B", "M3", 10.0)
    with pytest.raises(ModelError, match="by its own fibers"):
        pushed(m)


def test_a_time_history_holds_the_shear_hinge_too():
    """A base pulse on 20 t at the tip: the shear through the hinge never over its strength, and the energy balances."""
    m = column("PMM", [(flat("S", "V2", 5.0), 0.0)])
    m.points["Z"].mass = (20.0, 20.0, 20.0)
    t = np.linspace(0, 1.0, 201)
    m.functions["P"] = TimeHistoryFunction("P", t.tolist(), np.sin(2 * math.pi * t).tolist())
    m.add_time_history_case("TH", [TimeHistoryLoad("Acceleration", "UX", "P", 2.0)], method="DirectIntegration", n_steps=300, dt=0.005,
                            damping="None", initial_case="G", geometric_nonlinearity="None", monitor_points=["Z"])
    r = analyze(m, ["G", "TH"])
    st = r.cases["TH"].history
    assert st["energy_balance"]["relative_error"] < 0.02
    a = np.asarray(r.time_history("TH", "Z", "UX", "absolute_acceleration")[1])
    assert np.abs(a).max() * 20.0 == pytest.approx(5.0, rel=2e-3)  # (mass x acceleration: what the hinge passes)


# ------------------------------------------------------------------ P0-02: nothing of the member left out
@pytest.mark.parametrize("extra", [(), ((flat("S", "V2", 5.0), 1.0),)])
def test_an_end_release_with_a_fiber_hinge(alone, extra):
    """Free to turn at the base, held against turning at the top with its fiber hinge there: the cantilever upside down.  The
    release was left out: the column stood fixed at both ends."""
    m = column("PMM", extra, P=0.0, n=60)
    m.frames["F"].hinges[0] = At("H", 1.0)
    m.frames["F"].releases_i = (False, False, False, False, True, True)
    m.points["Z"].restraints = [False, False, False, True, True, True]
    _r, u, V, hs = pushed(m)
    ref = FI._curve(FI.Section(0.0), 0.6)
    want = min(float(np.interp(0.03, *ref)), 5.0 if extra else 1e9)
    assert V[-1] == pytest.approx(want, rel=6e-3)
    assert next(h for h in hs if h["dof"] == "PMM")["force"] == pytest.approx(V[-1] * 6e3, rel=1e-6)


@pytest.mark.parametrize("hinges", [("M3",), ("V2",), ("M3", "V2")])
def test_a_tension_or_compression_limit_with_hinges(hinges):
    """The tip pulled 5 mm (E A u / L = 7 times the limit): 100 kN and no more; then pushed sideways the hinge still yields."""
    caps = {"M3": 30.0, "V2": 5.0}
    m = column(None, [(flat(d, d, caps[d]), 0.0) for d in hinges], P=0.0, tension_limit=100.0, compression_limit=50.0)
    ld = next(q for q in m.points["Z"].loads if q.pattern == "LAT")
    c = m.load_cases["PU"]
    for sign, cap in ((1, 100.0), (-1, 50.0)):
        ld.force = (0, 0, 1.0)
        c.monitored_dof, c.target_displacement, c.n_steps = "UZ", sign * 0.005, 10
        r, u, V, _hs = pushed(m)
        assert V[-1] == pytest.approx(sign * cap, rel=1e-6) and not any("not applied" in w for w in r.am.warnings)
        # (24 Dec 2026, Codex D2: it had stopped at 0.5 of 5 mm, with the right force)
        h = r.cases["PU"].history
        assert h["failed"] is None and h["steps"][-1]["control"] == pytest.approx(sign * 0.005, rel=1e-9)
        assert h["unbalance"] < 1e-6 and len(h["steps"]) >= 10
    ld.force = (1.0, 0, 0)
    c.monitored_dof, c.target_displacement, c.n_steps = "UX", 0.05, 20
    assert pushed(m)[2][-1] == pytest.approx(min(caps[d] / (6.0 if d == "M3" else 1.0) for d in hinges), rel=1e-6)


def _why(m, match):
    """Said the same by the solver, the generated hinges and conflicts()."""
    am = build_analysis_model(m)
    f = m.frames["F"]
    got = conflicts(m, am, "F", [m.hinge_properties[a.property] for a in f.hinges])
    assert got and any(match in g["message"] for g in got), got
    rows = generated(m, am, Engine(m, am).asm)
    named = {n for g in got for n in g["names"]}
    assert named == {q["name"] for q in rows if q["error"]}
    with pytest.raises(ModelError, match=match) as e:
        analyze(m, ["G", "PU"])
    text = str(e.value)
    assert "Frame F" in text and all(n in text for n in named) and " - " in text
    return text


@pytest.mark.parametrize("extra,match", [
    ([(flat("A", "M3", 5.0), 0.0)], "both yield in M3 at one place"),
    ([(flat("A", "P", 5.0), 1.0)], "one force along the member"),
    ([(dataclasses.replace(FI._model().hinge_properties["H"], name="H2"), 0.0)], "both yield in P, M2, M3 at one place"),
    ([(flat("A", "V2", 5.0), 0.0), (flat("B", "V2", 6.0), 0.0)], "both yield in V2 at one place"),
    ([(flat("A", "V2", 5.0), 0.3), (flat("B", "V2", 6.0), 0.3)], "both yield in V2 at one place"),
    ([(flat("A", "T", 5.0), 0.0), (flat("B", "T", 6.0), 1.0)], "torsion T"),
])
def test_hinges_with_no_model_together_stop_the_run(extra, match):
    _why(column("PMM", extra), match)


def test_an_interacting_hinge_beside_fibers_stops_the_run():
    p = HingeProperty("A", "IPMM", [(0.0, 1.0), (0.05, 1.0)], deformation_sf=1.0, pm_surface="ACI 318 phi 1")
    _why(column("PMM", [(p, 1.0)]), "the same kind at both")


def test_an_axial_hinge_with_a_limit_and_a_place_outside_stop_the_run():
    _why(column(None, [(flat("A", "P", 5.0), 0.0)], tension_limit=10.0), "tension / compression limit")
    m = column(None, [(flat("A", "V2", 5.0), 0.0)])
    m.frames["F"].hinges = [At("A", location="from_i", distance=7.0)]
    _why(m, "beyond the clear length")


def test_m2_beside_a_fiber_p_m3_hinge_is_its_own():
    """Fiber P-M3 leaves M2 elastic: an M2 hinge there yields by itself."""
    _r, _u, V, hs = pushed(column("FPM3", [(flat("A", "M2", 12.0), 0.0)], axis="Y"))
    assert V[-1] == pytest.approx(2.0, rel=1e-6) and {h["dof"] for h in hs} == {"FPM3", "M2"}


def test_check_model_says_it_before_the_run():
    from structstudio.engine.nonlinear.hinge_place import conflict_issues
    m = column("PMM", [(flat("A", "M3", 5.0), 0.0)])
    got = conflict_issues(m)
    assert len(got) == 1 and got[0][0] == "F" and "FH1" in got[0][1] and "FH2" in got[0][1]
    assert conflict_issues(column("PMM", [(flat("A", "V2", 5.0), 0.0)])) == []


def test_what_was_given_and_what_is_used():
    """The generated hinges say where the analysis takes another value, and why."""
    from structstudio.app.hinge_dialogs import GeneratedHingesDialog as G
    from structstudio.engine.nonlinear.hinge_place import case_changes
    m = column(None, [(flat("S", "V2", 5.0), 0.0)], hinge_negative_stiffness=0.8)
    row, = generated(m, *(lambda am: (am, Engine(m, am).asm))(build_analysis_model(m)))
    assert [c[:3] for c in row["changed"]] == [("Limiting negative stiffness", "0.8", "0.5")] and G.status(row) == "Used, not as given"
    m.hinge_properties["S"].force_sf = 0.0
    m.frames["F"].hinge_negative_stiffness = None
    row, = generated(m, *(lambda am: (am, Engine(m, am).asm))(build_analysis_model(m)))
    assert row["changed"][0][:3] == ("Force SF", "none", "1 model unit")
    m.add_time_history_case("TH", [], method="FNA", n_steps=2, dt=0.01, geometric_nonlinearity="LargeDisplacement")
    m.options.hinges_in_fna = True
    assert case_changes(m)[0][:3] == ("TH", "Large displacements", "P-Delta")
    m.options.hinges_in_fna = False
    assert case_changes(m)[0][1:3] == ("Frame hinges", "linear")


def test_older_files_are_told_to_run_again():
    import json
    from structstudio.model import Model
    m = column("PMM", [(flat("S", "V2", 5.0), 0.0)])
    d = json.loads(m.to_json())
    assert Model.from_dict(d).older_hinges == []
    d["schema_version"] = "2.19"
    assert any("left out in earlier versions" in w and "F" in w for w in Model.from_dict(d).older_hinges)


def test_assign_refuses_what_the_analysis_has_no_model_for(monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6 import QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    said = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a, **k: said.append(a[2]))
    for bad in (True, False):
        m = column("PMM", ())
        m.hinge_properties["A"] = flat("A", "M3" if bad else "V2", 5.0)
        doc = Document(m)
        d = HG.AssignHingesDialog(doc, ["F"])
        d.items = [At("H", 0.0), At("A", 0.0)]
        d.accept()
        n = [h.property for h in doc.model.frames["F"].hinges]
        assert (n == ["H"] and "both yield in M3" in said[-1]) if bad else n == ["H", "A"]
        d.deleteLater()
    assert len(said) == 1 and app
