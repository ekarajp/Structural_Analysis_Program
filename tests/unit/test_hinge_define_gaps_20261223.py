"""23 Dec 2026 (owner: Define as adjustable as ETABS): a standard gives only what is its own, typed P values and angles are
kept, force-controlled interacting hinges, fibers one by one, two more surfaces, torsion by twist per length, any type changed
to any other.  Answers: statics and the clauses' formulas by hand."""
import copy
import dataclasses
import math

import numpy as np
import pytest

from structstudio.api import analyze
from structstudio.engine.nonlinear import fiber_fill as FF
from structstudio.model import FrameSection, Model
from structstudio.model.base import ModelError
from structstudio.model.nonlinear import FrameHingeAssignment, HingeProperty
from test_auto_hinge_options_20261222 import _generated, _mixed
from test_fiber_hinge_length_20261222 import _column
from test_hinge_place_exact_20261222 import _model

pytest.importorskip("PySide6")
from PySide6 import QtWidgets  # noqa: E402

from structstudio.app import hinge_dialogs as HG  # noqa: E402
from structstudio.app.document import Document  # noqa: E402

FRAME = {("concrete", "Beam"): "B0", ("concrete", "Column"): "C0", ("steel", "Beam"): "SB", ("steel", "Column"): "SC"}


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _built(p, frame, m=None):
    m = m or _mixed()
    m.hinge_properties[p.name] = p
    m.frames[frame].hinges = [FrameHingeAssignment(p.name, 0.0)]
    return m, next(r for r in _generated(m) if r["frame"] == frame)


# ------------------------------------------------------------------ what a standard gives
def test_every_type_offered_under_a_standard_is_that_standards(app):
    """Before: Axial, Shear, Torsion, Fiber under ASCE 41-17 / AISC 342-22 / DPT 1303-57 started from a curve that was not the
    standard's (a concrete column's torsion yielding at 1 kN m), unsaid; some could not be built at all."""
    m = _mixed()
    d = HG.HingeDefaultsDialog(None, m)
    seen = 0
    for mat in ("concrete", "steel"):
        getattr(d, mat).setChecked(True)
        for i in range(d.standard.count()):
            d.standard.setCurrentIndex(i)
            for use in [d.member.itemText(k) for k in range(d.member.count())]:
                d.member.setCurrentText(use)
                types = [d.kind.itemData(k) for k in range(d.kind.count())]
                assert not {"T", "PMM", "FPM3"} & set(types) and d.kind.currentData() == d.default_type()
                for k, t in enumerate(types):
                    d.kind.setCurrentIndex(k)
                    p = d.make()
                    _m, r = _built(p, FRAME[(mat, use)])
                    where = (mat, d.standard.currentText(), use, t)
                    assert p.dof == t and not r["error"], (where, r["error"])
                    typed = [c["points"] for c in p.pm_curves] or [p.points]
                    from structstudio.engine.nonlinear.hinge_place import USER_START
                    own = p.table or p.behavior == "brittle" or (p.par or {}).get("limits") == "table"
                    assert own or [tuple(map(float, q)) for q in typed[0]] != USER_START["points"], where
                    if (p.par or {}).get("limits") == "table":  # (the parametric tables: ASCE 41-17, AISC 342-22)
                        assert d.choice() in ("asce4117", "aisc342")
                    seen += 1
    d.user.setChecked(True)
    assert d.kind.count() == 14 and d.others.isHidden() and seen > 35
    d.deleteLater()


def test_concrete_axial_and_shear_strengths_by_hand():
    m = _mixed()
    U = m.units
    sec = m.frame_sections[m.frames["C0"].section]
    from structstudio.design.interaction import column_section
    cs = column_section(m, "C0")
    fc, fy = cs.fc / 1e6, cs.fy / 1e6
    Ag, As = sec.t3 * sec.t2 * 1e6, cs.Ast * 1e6
    Po = 0.85 * fc * (Ag - As) + fy * As
    _m, r = _built(HG.default_hinge("P", "asce4117", "P", U), "C0")
    b = r["used"]["brittle"]
    assert b["lose"] and b["fmax"] == pytest.approx(fy * As, rel=1e-6)
    assert b["fmax_neg"] == pytest.approx(0.80 * Po, rel=1e-6)  # (ties)
    # Eq. 10-3 with k_nl 0.7: alpha_Col Av fyt d / s + 0.5 sqrt(f'c) / (M / V d) sqrt(1 + N / (0.5 Ag sqrt(f'c))) 0.8 Ag
    from structstudio.design.performance import _column_parts
    from structstudio.design.slenderness import auto_lu
    from structstudio.design.hinge_limits import gravity_P
    from structstudio.mesh.mesher import build_analysis_model
    m, r = _built(HG.default_hinge("V", "asce4117", "V2", U), "C0")
    _cs, leg, legs, s, fyt = _column_parts(m, "C0", "M3", (1.0, 1.0))
    N = max(gravity_P(m, build_analysis_model(m), "C0")[0], 0.0)
    d = 0.8 * sec.t3 * 1e3
    mvd = min(max(auto_lu(m, "C0") * 1e3 / (2 * d), 2.0), 4.0)
    sd = s * 1e3 / d
    alpha = 1.0 if sd <= 0.75 else 0.0 if sd >= 1.0 else (1.0 - sd) / 0.25
    v = alpha * legs * leg * 1e6 * fyt / 1e6 * d / (s * 1e3) + 0.5 * math.sqrt(fc) / mvd * math.sqrt(
        1 + N / (0.5 * Ag * math.sqrt(fc))) * 0.8 * Ag
    assert r["used"]["brittle"]["fmax"] == pytest.approx(0.7 * v, rel=1e-6)


def test_beam_ties_far_apart_count_less():
    from structstudio.design.performance import concrete_shear_lower, concrete_shear_yield
    m = _mixed()
    v, how = concrete_shear_yield(m, "B0", "I", "V2")
    low, text = concrete_shear_lower(m, "B0", "I", "V2")
    from structstudio.design import hinges_en1998_3 as EN
    from structstudio.model.beam_lines import beam_lines
    g = EN.beam_geometry(m, "B0", beam_lines(m, ["B0"]), (1.0, 1.0))
    s = g["ends"]["I"][1][2]
    d = float(how.split("d ")[-1].split()[0]) / 1e3
    vs = float(how.split("fyt d/s ")[1].split()[0]) * 1e3
    e = min(max(2 * (1 - s / d), 0.0), 1.0)
    assert low == pytest.approx(v - (1 - e) * vs, rel=2e-3) and "10.3.4" in text


def test_steel_axial_and_shear_strengths_by_hand():
    """AISC 342-22 C2.3b.2, C3.3b: AISC 360 E3, G2.1 with the specified fy - not Fye."""
    m = _mixed()
    s, mat = m.frame_sections["WS"], m.materials["ST"]
    fy, E, L = mat.fy, mat.E, 3.0
    _m, r = _built(HG.default_hinge("P", "aisc342", "P", m.units), "SC")
    b = r["used"]["brittle"]
    A, ry = s.A, math.sqrt(s.I22 / s.A)
    Fe = math.pi ** 2 * E / (L / ry) ** 2
    Fcr = 0.658 ** (fy / Fe) * fy if fy / Fe <= 2.25 else 0.877 * Fe
    assert b["fmax"] == pytest.approx(A * fy * 1e3, rel=1e-6)
    assert b["fmax_neg"] == pytest.approx(Fcr * A * 1e3, rel=2e-3)
    _m, r = _built(HG.default_hinge("V", "aisc342", "V2", m.units), "SC")
    h_tw = (s.t3 - 2 * s.tf) / s.tw
    assert h_tw <= 2.24 * math.sqrt(E / fy)  # (Cv1 1)
    assert r["used"]["brittle"]["fmax"] == pytest.approx(0.6 * fy * s.t3 * s.tw * 1e3, rel=1e-6)
    m.materials["ST"].fye = 1.3 * fy  # (an expected yield does not raise a lower bound)
    q = dataclasses.replace(HG.default_hinge("P", "aisc342", "P", m.units))
    assert _built(q, "SC", m)[1]["used"]["brittle"]["fmax"] == pytest.approx(A * fy * 1e3, rel=1e-6)
    q = dataclasses.replace(q, lower_bound=False)
    assert _built(q, "SC", m)[1]["used"]["brittle"]["fmax"] == pytest.approx(1.3 * A * fy * 1e3, rel=1e-6)


def test_a_member_loses_its_shear_at_its_strength():
    p = HG.default_hinge("H", "aisc342", "V2", _model().units)
    p = dataclasses.replace(p, name="H", max_force_ratio=0.1)  # (0.6 fy d tw / 10: the bending elastic)
    m = _model(prop=p, dof="V2", geometric="None", target=0.2)
    m.frames["F"].hinge_no_drop = False
    r = analyze(m, ["PU"])
    F = [abs(q["BaseForce"]) for q in r.pushover_curve("PU")]
    want = 0.1 * 0.6 * 345e3 * 0.3 * 0.010
    assert want * 0.93 < max(F) <= want * (1 + 1e-6) and F[-1] < 1e-3 * want
    row = r.hinge_results("PU")[0]
    assert row["State"] == ">E" and row["Performance"] == ">CP" and row["Demand/Capacity"] == 1.0


@pytest.mark.parametrize("hysteresis", ["Isotropic", "Kinematic", "Takeda", "Pivot", "Degrading", "Concrete",
                                        "BRB Hardening", "Elastic"])
@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("lose", [True, False])
def test_a_force_controlled_hinge_holds_until_its_strength(hysteresis, sign, lose):
    """Before: with the Isotropic (the starting one) or Takeda hysteresis it lost its force in the first step, with Pivot at half.  Its two sides
    apart: 40 kN one way, 60 kN the other; 3 E I / L^3 = 403.4 kN/m."""
    p = HingeProperty("H", "V2", [(0.0, 1.0)], force_sf=1.0, max_force=40.0, max_force_neg=60.0, behavior="brittle",
                      lose_at_max=lose, acceptance=(0.5, 0.8, 1.0), hysteresis=hysteresis)
    m = _model(prop=p, dof="V2", geometric="None", target=0.2 * sign)
    m.frames["F"].hinge_no_drop = False
    r = analyze(m, ["PU"])
    c = [(q["Displacement"], abs(q["BaseForce"])) for q in r.pushover_curve("PU")]
    k = 3 * 200e6 * 1.4522682666666666e-4 / 6.0 ** 3
    top = {r_["Force"] > 0 for r_ in r.hinge_results("PU", 2)}
    lim = (40.0 if top == {True} else 60.0) if lose else math.inf
    over = [(abs(d), F) for d, F in c if k * abs(d) > 1.03 * lim]
    assert [F for d, F in c if k * abs(d) < 0.97 * lim] == pytest.approx([k * abs(d) for d, _F in c if k * abs(d) < 0.97 * lim],
                                                                         rel=0.02)
    assert max(F for _d, F in c) <= lim * (1 + 1e-6) and bool(c[-1][1] < 1e-3) is lose
    assert all(F < 1e-3 for d, F in over if d > over[0][0] + 1e-9)  # (where it fails: released there, in stages)


def test_a_file_of_before_says_which_of_its_force_controlled_hinges_were_wrong():
    m = _mixed()
    for n, h, b in (("A", "Isotropic", "brittle"), ("B", "Kinematic", "brittle"), ("C", "Takeda", "ductile"),
                    ("D", "Pivot", "brittle"), ("E", "Takeda", "brittle")):
        m.hinge_properties[n] = HingeProperty(n, "V2", [(0.0, 1.0)], force_sf=1.0, max_force=40.0, behavior=b, hysteresis=h)
    m.frames["B0"].hinges = [FrameHingeAssignment(n, 0.0) for n in "ABCD"]  # (E is on no frame)
    d = m.to_dict()
    assert d["schema_version"] == "2.21" and Model.from_dict(d).older_hinges == []
    said = [t for t in Model.from_dict({**d, "schema_version": "2.15"}).older_hinges if "Force-controlled" in t]
    assert said == ["Force-controlled hinges were wrong in earlier versions - run the analysis again: A, D"]
    m.hinge_properties["B"].lose_at_max = True  # (reported as failed from the first step on)
    said = [t for t in Model.from_dict({**m.to_dict(), "schema_version": "2.15"}).older_hinges if "Force-controlled" in t]
    assert len(said) == 1 and said[0].endswith("A, B, D")


def test_the_window_keeps_a_strength_from_the_member(app):
    m = _mixed()
    p = HG.default_hinge("V", "aisc342", "V2", m.units)
    P = {"V": p}
    d = HG.HingePropertiesDialog(Document(m), None, edit="V", props=P)
    d.bf_ratio.setValue(0.9)
    d.accept()
    q = P["V"]
    assert (q.behavior, q.yield_from_member, q.lower_bound, q.lose_at_max, q.max_force_ratio) == ("brittle", True, True, True, 0.9)
    d.deleteLater()


def test_what_is_not_used_cannot_be_typed(app, monkeypatch):
    said = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a, **k: said.append(a[2]))
    m = _mixed()
    P = {"V": HG.default_hinge("V", "aisc342", "V2", m.units)}
    d = HG.HingePropertiesDialog(Document(m), None, edit="V", props=P)
    assert d.bf_ratio.isEnabled() and not d.bf_force.isEnabled()
    d.bf_by_force.setChecked(True)
    assert d.bf_force.isEnabled() and not d.bf_ratio.isEnabled()
    d.accept()
    assert said == ["Type the maximum force."] and d.result() != QtWidgets.QDialog.Accepted
    d.bf_force.setValue(80.0)
    d.accept()
    assert P["V"].max_force == 80.0
    d.deleteLater()


def test_starting_scale_factors_are_named():
    from structstudio.engine.nonlinear.hinge_place import start_values
    m = _mixed()
    p = HG.default_hinge("T", "user", "T", m.units)
    assert any("1 kN m" in x for x in start_values(p, m.units))
    p.force_sf = 25.0
    assert not any("force SF" in x for x in start_values(p, m.units))


# ------------------------------------------------------------------ typed P values and angles
def test_typed_axial_forces_and_angles_are_kept(app, monkeypatch):
    """Before: lost on OK, unsaid, when Set Curves was not pressed."""
    said = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a, **k: said.append(a[2]))
    m = _mixed()
    P = {"I": HG.default_hinge("I", "user", "IPMM", m.units)}
    d = HG.InteractingHingeDialog(Document(m), None, "I", P)
    d.p_edit.setText("-500, 0")
    d.a_edit.setText("0; 45; 90")
    d.accept()
    assert sorted((c["P"], c["angle"]) for c in P["I"].pm_curves) == [(p, a) for p in (-500.0, 0.0) for a in (0.0, 45.0, 90.0)]
    d = HG.InteractingHingeDialog(Document(m), None, "I", P)
    d.p_edit.setText("-500, x")
    d.accept()
    assert said and d.result() != QtWidgets.QDialog.Accepted
    d.p_edit.setText("-200")  # (typed: at once in the list of curves)
    d.p_edit.editingFinished.emit()
    assert d.pick.count() == 3 and d.pick.itemText(0).startswith("P -200")
    d.deleteLater()


# ------------------------------------------------------------------ force-controlled interacting hinges
def _box(P=2000.0, M=400.0):
    return [[(-P, 0.0, 0.0), (0.0, M * c, M * s), (P, 0.0, 0.0)] for c, s in ((1, 0), (0, 1), (-1, 0), (0, -1))]


def _brittle(lose, phi, dof="IPMM", **k):
    return HingeProperty("H", dof, [(0.0, 1.0), (0.05, 1.0)], force_sf=0.0, deformation_sf=1.0, pm_surface="User",
                         pm_user_surface=_box(), behavior="brittle", max_force_ratio=phi, lose_at_max=lose,
                         acceptance=(0.5, 0.8, 1.0), **k)


@pytest.mark.parametrize("dof", ["IPMM", "P-M3"])
@pytest.mark.parametrize("phi", [1.0, 0.75])
def test_an_interacting_hinge_fails_at_its_surface(dof, phi):
    """|P| / Pn + |M| / Mn = phi: at 500 kN of 2000, M = 400 (phi - 0.25)."""
    m = _model(prop=_brittle(True, phi, dof), dof="M3", axial=500.0, geometric="None", target=0.2)
    m.frames["F"].hinge_no_drop = False
    r = analyze(m, ["G", "PU"])
    F = max(abs(q["BaseForce"]) for q in r.pushover_curve("PU"))
    assert F == pytest.approx(400.0 * (phi - 0.25) / 6.0, rel=1e-5)
    said = r.cases["PU"].history["failed"]  # (it carries the 500 kN no more)
    assert "force controlled" in said and "collapse" in said


def test_without_axial_force_the_member_goes_on_without_it():
    m = _model(prop=_brittle(True, 0.75), dof="M3", geometric="None", target=0.2)
    m.frames["F"].hinge_no_drop = False
    r = analyze(m, ["PU"])
    c = [abs(q["BaseForce"]) for q in r.pushover_curve("PU")]
    assert 0.95 * 50.0 < max(c) <= 50.0 * (1 + 1e-6) and c[-1] <= 0.0011 * 50.0
    assert r.hinge_results("PU")[0]["State"] == ">E"


def test_elastic_and_judged():
    m = _model(prop=_brittle(False, 0.75), dof="M3", axial=500.0, geometric="None", target=0.2)
    r = analyze(m, ["G", "PU"])
    n = len(r.cases["PU"].history["steps"])
    c = [abs(q["BaseForce"]) for q in r.pushover_curve("PU")][-n:]
    k = 3 * 200e6 * 1.4522682666666666e-4 / 6.0 ** 3
    assert c[-1] == pytest.approx(k * 0.2, rel=0.02)  # (elastic: 3 E I / L^3, the shear's share small)
    for i in range(n):
        x = r.hinge_results("PU", i)[0]
        want = (500.0 / 2000.0 + abs(x["M3"]) / 400.0) / 0.75
        assert x["Demand/Capacity"] == pytest.approx(want, rel=1e-6) and x["PlasticDeformation"] == 0.0
        level = "<IO" if want <= 0.5 else "IO to LS" if want <= 0.8 else "LS to CP" if want <= 1.0 else ">CP"
        assert x["Performance"] == level


def test_m2_m3_at_its_axial_force():
    p = _brittle(True, 1.0, "M2-M3", par={"P_fixed": -500.0})
    m = _model(prop=p, dof="M3", geometric="None", target=0.2)
    m.frames["F"].hinge_no_drop = False
    F = max(abs(q["BaseForce"]) for q in analyze(m, ["PU"]).pushover_curve("PU"))
    assert 0.95 * 50.0 < F <= 50.0 * (1 + 1e-6)


def test_force_control_in_the_window(app):
    m = _mixed()
    P = {"I": HG.default_hinge("I", "user", "M2-M3", m.units)}
    d = HG.InteractingHingeDialog(Document(m), None, "I", P)
    d.surf.setCurrentIndex(d.surf.findData("By material"))
    assert d.brittle_box.isHidden() and not d.curve_group.isHidden()
    d.b_brittle.setChecked(True)
    assert not d.brittle_box.isHidden() and d.curve_group.isHidden() and not d.bf_p.isHidden()
    d.bf_factor.setValue(0.8)
    d.bf_p.setValue(-300.0)
    d.bf_acc[0].setValue(0.6)
    d.accept()
    p = P["I"]
    assert (p.behavior, p.max_force_ratio, p.lose_at_max, p.lower_bound, p.acceptance, p.par["P_fixed"]) == (
        "brittle", 0.8, True, True, (0.6, 1.0, 1.0), -300.0)
    d = HG.InteractingHingeDialog(Document(m), None, "I", P)
    assert d.b_brittle.isChecked() and d.bf_factor.value() == 0.8 and d.bf_p.value() == -300.0
    d.b_ductile.setChecked(True)
    d.accept()
    assert P["I"].behavior == "ductile" and not P["I"].lower_bound and P["I"].acceptance == (0.003, 0.012, 0.015)
    d.deleteLater()


# ------------------------------------------------------------------ surfaces
def test_asce_41_17_eq_9_7_and_the_surface_by_material():
    m = _mixed()
    s = m.frame_sections["WS"]
    from structstudio.model.section_shapes import section_properties
    sp = section_properties(s, torsion=False)
    fy = m.materials["ST"].fy
    from structstudio.engine.nonlinear.hinge_place import surface_sections
    p = HingeProperty("S", "IPMM", [(0.0, 1.0), (0.01, 1.0)], force_sf=0.0, deformation_sf=1.0, pm_surface="ASCE 41-17 Eq 9-7",
                      yield_from_member=True)
    Py = s.A * fy
    for ax, Z in (("M3", sp.Z33), ("M2", sp.Z22)):
        for M, P in surface_sections(m, p, "SC")[f"P-{ax}"]:
            x = abs(P) / 1e3 / Py
            if x < 0.999:
                want = Z * fy * (1 - x / 2 if x < 0.2 else 9 / 8 * (1 - x))
                assert abs(M) / 1e3 == pytest.approx(want, rel=1e-6, abs=1e-6 * Z * fy)
    for M2, M3 in surface_sections(m, p, "SC")["M2-M3"]:  # (between the axes a straight line)
        assert abs(M2) / 1e3 / (sp.Z22 * fy) + abs(M3) / 1e3 / (sp.Z33 * fy) == pytest.approx(1.0, rel=1e-6)
    q = dataclasses.replace(p, pm_surface="By material", yield_from_member=False)
    for frame, other in (("SC", "AISC 342-22"), ("C0", "ACI 318 phi 1")):
        a = surface_sections(m, q, frame)
        b = surface_sections(m, dataclasses.replace(q, pm_surface=other, yield_from_member=frame == "SC"), frame)
        for k in b:
            assert np.array(a[k]) == pytest.approx(np.array(b[k]))


# ------------------------------------------------------------------ torsion by twist per length
def test_torsion_by_twist_per_length():
    pts = [(0.0, 1.0), (0.05, 1.1), (0.05, 0.2), (0.08, 0.2)]
    m = _model(offsets=(0.3, 0.3, 0.0))
    a = HingeProperty("H", "T", pts, force_sf=20.0, deformation_sf=1.0, curve_kind="curvature", curve_length_rel=0.1)
    m.hinge_properties["H"], m.frames["F"].hinge_no_drop = a, False
    u = _generated(m)[0]["used"]
    assert [tuple(q) for q in u["points"]] == [pytest.approx((d * 0.1 * 5.4, f * 20e3)) for d, f in pts]
    k = m.convert_units("N mm")
    assert _generated(k)[0]["used"]["points"][1] == pytest.approx(u["points"][1], rel=1e-9)


# ------------------------------------------------------------------ any type changed to any other
def test_every_type_to_every_other(app):
    m = _mixed()
    doc = Document(m)
    codes = [c for _t, c in HG.HINGE_TYPES]
    for a in codes:
        base = HG.default_hinge("H", "user", a, m.units) if a not in ("PMM", "FPM3") else \
            HG.retyped(HG.default_hinge("H", "user", "M3", m.units), a, m)
        for b in codes:
            if a == b:
                continue
            q = HG.retyped(copy.deepcopy(base), b, m)
            assert q.dof == b and q.name == "H"
            P = {"H": q}
            w = HG.window_of(b)
            d = HG.ParametricHingeDialog(doc, None, "H", P) if w == "par" else HG.InteractingHingeDialog(
                doc, None, "H", P) if w == "inter" else HG.HingePropertiesDialog(doc, None, edit="H", props=P)
            d.accept()
            assert d.result() == QtWidgets.QDialog.Accepted and P["H"].dof == b, (a, b)
            d.deleteLater()


def test_what_a_changed_type_keeps():
    m = _mixed()
    p = HG.default_hinge("H", "user", "M3", m.units)
    p.points, p.acceptance = [(0.0, 1.0), (0.03, 1.2), (0.03, 0.3), (0.05, 0.3)], (0.01, 0.02, 0.03)
    q = HG.retyped(p, "IPMM", m)
    assert q.points == p.points and q.acceptance == p.acceptance
    s = HG.default_hinge("H", "asce4117", "M3", m.units)  # (the standard's stay the standard's)
    assert HG.retyped(s, "IPMM", m).table["standard"] == s.table["standard"]
    v = HG.retyped(s, "V2", m)
    assert v.behavior == "brittle" and v.lower_bound
    assert not HG.retyped(s, "T", m).table


def test_the_type_changed_in_the_window(app, monkeypatch):
    """Another window's type picked: that window opens, the name typed stays; Cancel there leaves the property as it was."""
    m = _mixed()
    p = HG.default_hinge("H", "user", "M3", m.units)
    m.hinge_properties["H"] = p
    was = dataclasses.asdict(p)
    opened, end = [], {"ok": False}

    def shown(self):
        opened.append(type(self).__name__)
        if isinstance(self, HG.HingePropertiesDialog):
            self.name.setText("N")
            self.dof.setCurrentText("IPMM")
            self.dof.activated.emit(self.dof.currentIndex())
        elif isinstance(self, HG.InteractingHingeDialog):
            self.kind.setCurrentIndex(self.kind.findData("PARS"))
            self.kind.activated.emit(self.kind.currentIndex())
        elif end["ok"]:
            self.accept()
        else:
            self.reject()
        return self.result()
    for c in (HG.HingePropertiesDialog, HG.InteractingHingeDialog, HG.ParametricHingeDialog):
        monkeypatch.setattr(c, "exec", shown)
    d = HG.HingeListDialog(Document(m))
    d._fill("H")
    d.modify()
    assert opened == ["HingePropertiesDialog", "InteractingHingeDialog", "ParametricHingeDialog"]
    assert dataclasses.asdict(d.props["H"]) == was
    end["ok"] = True
    d._fill("H")
    d.modify()
    assert "H" not in d.props and d.props["N"].dof == "PARS"
    d.deleteLater()


# ------------------------------------------------------------------ fibers one by one
def test_the_members_fibers_typed_push_as_the_members():
    a = _column(P=400.0, target=0.06)
    b = _column(P=400.0, target=0.06)
    h = b.hinge_properties["H"]
    h.fiber_from_member, h.fibers = False, FF.fibers_of_member(b, "F", 24)
    ca, cb = ([(q["Displacement"], q["BaseForce"]) for q in analyze(m, ["G", "PU"]).pushover_curve("PU")] for m in (a, b))
    assert len(ca) == len(cb)
    assert np.array(cb) == pytest.approx(np.array(ca), rel=1e-6, abs=1e-6)


def test_a_fiber_hinge_from_a_steel_member():
    """(Before: refused - "no column bars".)  The push of the same fibers typed; the moment that of Z fy and the hardening."""
    out = []
    for fibers in ([], None):
        p = HingeProperty("H", "PMM", [], hinge_length_rule="REL", curve_length_rel=0.05, acceptance=(0.003, 0.012, 0.015))
        m = _model(prop=p, dof="M3", geometric="None", target=0.25)
        p.fiber_from_member = fibers is not None
        if fibers is None:
            p.fibers = FF.fibers_of_section(m, "WS", 24)
        out.append([abs(q["BaseForce"]) * 6.0 for q in analyze(m, ["PU"]).pushover_curve("PU")])
    assert out[0] == pytest.approx(out[1], rel=1e-6)
    Z = 0.2 * 0.016 * (0.3 - 0.016) + 0.010 * (0.3 - 0.032) ** 2 / 4
    assert 0.97 * Z * 345e3 < max(out[0]) < 1.25 * Z * 345e3


def test_steel_fibers_reach_the_plastic_moment():
    """An I section of 30 x 30 cells with 1 % hardening: the moment at 0.05 rad over 0.3 m by the fibers' own sum."""
    m = _model(geometric="None", target=0.30)
    m.materials["ST"].fye = None
    f = FF.fibers_of_section(m, "WS", 30)
    s = m.frame_sections["WS"]
    p = FF.properties(f)
    assert p["A"] == pytest.approx(s.A, rel=1e-6) and p["I33"] == pytest.approx(s.I33, rel=2e-3)
    assert abs(p["c2"]) < 1e-9 and abs(p["c3"]) < 1e-9
    m.hinge_properties["H"] = HingeProperty("H", "PMM", [], fibers=f, hinge_length_rule="REL", curve_length_rel=0.05,
                                            acceptance=(0.003, 0.012, 0.015))
    r = analyze(m, ["PU"])
    F = abs(r.pushover_curve("PU")[-1]["BaseForce"])
    y, A, E, fy = np.array([x[0] for x in f]), np.array([x[2] for x in f]), 200e6, 345e3

    def M(k):
        e = k * y
        ey = fy / E
        sig = np.where(abs(e) <= ey, E * e, np.sign(e) * (fy + 0.01 * E * (abs(e) - ey)))
        return float((sig * y * A).sum())
    EI, GA, L, lp = E * s.I33, E / 2.6 * s.As2, 6.0, 0.3
    ks = np.linspace(0.001, 0.6, 1200)
    Ms = np.array([M(k) for k in ks])
    d = Ms / L * L ** 3 / (3 * EI) + Ms / L * L / GA + (ks - Ms / EI) * lp * L
    assert F == pytest.approx(float(np.interp(0.30, d, Ms / L)), rel=0.01)


def test_fibers_in_other_units_saved_and_checked(app, tmp_path):
    m = _column()
    h = m.hinge_properties["H"]
    h.fiber_from_member, h.fibers = False, FF.fibers_of_member(m, "F", 6)
    k = m.convert_units("N mm")
    y, z, a, mat = h.fibers[3]
    assert k.hinge_properties["H"].fibers[3] == [pytest.approx(y * 1e3), pytest.approx(z * 1e3), pytest.approx(a * 1e6), mat]
    f = str(tmp_path / "f.ssj.json")
    doc = Document(m)
    doc.save(f)
    back = Document()
    back.open(f)
    assert [list(x) for x in back.model.hinge_properties["H"].fibers] == h.fibers
    h.fibers[0][3] = "nothing"
    assert any("unknown material 'nothing'" in str(x) for x in m.validate())
    h.fibers = [[0.0, 0.1 * i, 0.01, "C28"] for i in range(3)]
    with pytest.raises(ModelError, match="one line"):
        analyze(m, ["G", "PU"])


def test_fibers_of_a_section_of_any_outline():
    m = Model("s")
    m.add_material("S", E=2e11, nu=0.3)
    for n, k in (("Box", dict(t3=0.3, t2=0.2, tf=0.016, tw=0.01)), ("Pipe", dict(t3=0.3, tw=0.01)),
                 ("Rectangular", dict(t3=0.5, t2=0.3)), ("Angle", dict(t3=0.1, t2=0.1, tf=0.01, tw=0.01))):
        s = FrameSection(n, material="S", shape=n, **k)
        s.update_properties()
        m.add_frame_section(s)
        p = FF.properties(FF.fibers_of_section(m, n, 20))
        assert p["A"] == pytest.approx(s.A, rel=1e-3) and p["I33"] == pytest.approx(s.I33, rel=5e-3), n
        assert p["I22"] == pytest.approx(s.I22, rel=5e-3) and abs(p["c2"]) + abs(p["c3"]) < 1e-6
    with pytest.raises(ValueError, match="no outline"):
        FF.fibers_of_section(m, "none")


def test_the_fibers_window(app, monkeypatch):
    said = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a, **k: said.append(a[2]))
    m = _mixed()
    d = HG.FibersDialog(Document(m), None, [], "F")
    d.accept()
    assert "Add the fibers" in said.pop()
    d.source.setCurrentIndex(d.source.findText("Section WS"))
    d.cells.setValue(8)
    d.fill()
    n = d.tab.rowCount()
    assert n == len(FF.fibers_of_section(m, "WS", 8)) and float(d.props.item(0, 0).text()) == pytest.approx(
        m.frame_sections["WS"].A, rel=1e-3)
    d.add()
    assert d.tab.rowCount() == n + 1
    d.accept()
    assert said.pop() == f"Fiber {n + 1}: its area must be over 0."
    d.tab.selectRow(n)
    d.delete()
    d.take("0.001\t0.1\t0.2\tST\n0.002, -0.1, 0.05")
    assert d.fibers()[-2:] == [[0.2, 0.1, 0.001, "ST"], [0.05, -0.1, 0.002, d.materials[0]]]
    d.take("area coord")
    assert "not read" in said.pop()
    d.sort(1)
    z = [f[1] for f in d.fibers()]
    assert z == sorted(z) and len(z) == n + 2
    d.sort(0)
    y = [f[0] for f in d.fibers()]
    assert y == sorted(y)
    d.accept()
    assert d.result() == QtWidgets.QDialog.Accepted and len(d.result_fibers) == n + 2 and not said
    d.deleteLater()


def test_typed_fibers_in_the_property_window(app, monkeypatch):
    said = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a, **k: said.append(a[2]))
    m = _mixed()
    P = {"F": HG.retyped(HG.default_hinge("F", "user", "M3", m.units), "PMM", m)}
    d = HG.HingePropertiesDialog(Document(m), None, edit="F", props=P)
    assert not d.f_btn.isEnabled()
    d.f_sec.setCurrentIndex(d.f_sec.findData(HG.TYPED_FIBERS))
    d.accept()
    assert "fibers" in said.pop() and d.result() != QtWidgets.QDialog.Accepted

    def fill(self):
        self.source.setCurrentIndex(self.source.findText("Column C0 and its bars"))
        self.fill()
        self.accept()
        return self.result()
    monkeypatch.setattr(HG.FibersDialog, "exec", fill)
    d.f_btn.click()
    d.accept()
    p = P["F"]
    assert not p.fiber_from_member and p.fiber_section is None and len(p.fibers) == 100 + 8
    d = HG.HingePropertiesDialog(Document(m), None, edit="F", props=P)
    assert d.f_sec.currentData() == HG.TYPED_FIBERS and not d.f_plot.isHidden() and d.f_pic.isHidden()
    d.deleteLater()


def test_fibers_take_their_materials_to_another_model():
    from structstudio.app import commands as C
    m = _column()
    h = m.hinge_properties["H"]
    h.fiber_from_member, h.fibers = False, FF.fibers_of_member(m, "F", 4)
    take = next(getattr(C, n) for n in ("copy_selection", "make_clip", "copy_objects") if hasattr(C, n))
    clip = take(m, points=[], frames=["F"], areas=[])
    assert {"C28", "SD40"} <= set(clip.definitions["materials"])


# ------------------------------------------------------------------ force controlled in time histories and on reversal
def _shaken(prop, amp=8.0, My=60.0):
    """A mass of 20 t on a cantilever of 3 m, 4000 kN/m, no damping: the force of the column is m |absolute acceleration|."""
    from structstudio.model.nonlinear import TimeHistoryLoad
    from test_time_history_hinges_20261222 import _cantilever, _motion, _no_hinges
    m, top = _cantilever(My)
    n = _motion(m, amp)
    if prop is None:
        _no_hinges(m)
    else:
        m.hinge_properties["H"] = prop
    m.add_time_history_case("TH", [TimeHistoryLoad("Acceleration", "UX", "GM", 1.0)], n_steps=n, dt=0.01, damping="None",
                            geometric_nonlinearity="None", monitor_points=[top.name])
    r = analyze(m, ["TH"])
    _t, a = r.time_history("TH", top.name, "UX", "absolute_acceleration")
    return 20.0 * np.abs(np.asarray(a)), (r.hinge_results("TH") or [None])[0]


@pytest.mark.parametrize("dof", ["M3", "IPMM", "P-M3"])
@pytest.mark.parametrize("lose", [True, False])
def test_a_force_controlled_hinge_in_a_time_history(dof, lose):
    """60 kN m at 3 m: up to 20 kN, and no force after it, either way (before: down a slope and
    whole again on the other side; the interacting one stopped the run).  Staying elastic: as the column with no hinge, the
    demand / capacity the largest of the record."""
    kw = dict(behavior="brittle", lose_at_max=lose, acceptance=(0.5, 0.8, 1.0))
    p = HingeProperty("H", "M3", [(0.0, 1.0)], force_sf=1.0, max_force=60.0, **kw) if dof == "M3" else HingeProperty(
        "H", dof, [(0.0, 1.0), (0.05, 1.0)], force_sf=0.0, deformation_sf=1.0, pm_surface="User",
        pm_user_surface=_box(1000.0, 60.0), max_force_ratio=1.0, **kw)
    F0, _h = _shaken(None)
    F, h = _shaken(p)
    k = int(np.argmax(F0 > 20.0))
    assert len(F) == len(F0) == 601 and F[:k] == pytest.approx(F0[:k], abs=0.02)
    if lose:
        # (23 Dec 2026, Codex P0-02, on purpose: lost at the instant its strength is reached - before, held at 20 kN to the end of
        # that step; when, and what follows: test_time_history_independent_20261223)
        assert F[k] <= 20.0 * (1 + 1e-3) and F[k + 1:].max() < 1e-3
        assert (h["State"], h["Performance"], h["Demand/Capacity"]) == (">E", ">CP", 1.0)
    else:
        assert F == pytest.approx(F0, abs=0.01 * F0.max())
        assert (h["State"], h["Performance"]) == ("A to B", ">CP")
        assert h["Demand/Capacity"] == pytest.approx(F.max() / 20.0, rel=0.01)


@pytest.mark.parametrize("dof", ["V2", "P-M3"])
def test_below_its_strength_a_force_controlled_hinge_is_not_failed(dof):
    """(Before: >E and >CP from the first step on.)  The level by the share of the strength at each step."""
    kw = dict(behavior="brittle", lose_at_max=True, acceptance=(0.5, 0.8, 1.0))
    p = HingeProperty("H", "V2", [(0.0, 1.0)], force_sf=1.0, max_force=40.0, **kw) if dof == "V2" else HingeProperty(
        "H", dof, [(0.0, 1.0), (0.05, 1.0)], force_sf=0.0, deformation_sf=1.0, pm_surface="User",
        pm_user_surface=_box(2000.0, 240.0), max_force_ratio=1.0, **kw)
    m = _model(prop=p, dof=dof, geometric="None", target=0.2)
    m.frames["F"].hinge_no_drop = False
    r = analyze(m, ["PU"])
    seen = set()
    for i, q in enumerate(r.pushover_curve("PU")[1:]):  # (its first row: the start)
        h, F = r.hinge_results("PU", i)[0], abs(q["BaseForce"]) / 40.0
        if h["State"] == ">E":
            assert h["Performance"] == ">CP" and seen == {"<IO", "IO to LS", "LS to CP"}
            break
        seen.add(h["Performance"])
        assert h["State"] == "A to B" and h["Demand/Capacity"] == pytest.approx(F, abs=1e-3)
        assert h["Performance"] == ("<IO" if F <= 0.5 else "IO to LS" if F <= 0.8 else "LS to CP")
    else:
        raise AssertionError("it never failed")


@pytest.mark.parametrize("dof", ["V2", "P-M3"])
def test_a_broken_hinge_does_not_hold_the_other_way(dof):
    from structstudio.model.nonlinear import NonlinearStaticCase
    kw = dict(behavior="brittle", lose_at_max=True, acceptance=(0.5, 0.8, 1.0))
    p = HingeProperty("H", "V2", [(0.0, 1.0)], force_sf=1.0, max_force=40.0, **kw) if dof == "V2" else HingeProperty(
        "H", dof, [(0.0, 1.0), (0.05, 1.0)], force_sf=0.0, deformation_sf=1.0, pm_surface="User",
        pm_user_surface=_box(2000.0, 240.0), max_force_ratio=1.0, **kw)
    m = _model(prop=p, dof=dof, geometric="None", target=0.15)
    m.frames["F"].hinge_no_drop = False
    c = m.load_cases["PU"]
    m.load_cases["BACK"] = NonlinearStaticCase("BACK", loads={"LAT": 1.0}, control="Displacement", monitored_point="Z",
                                               monitored_dof=c.monitored_dof, target_displacement=-0.4, n_steps=20,
                                               initial_case="PU", geometric_nonlinearity="None")
    r = analyze(m, ["PU", "BACK"])
    top = max(abs(q["BaseForce"]) for q in r.pushover_curve("PU"))
    assert 38.0 < top <= 40.0 * (1 + 1e-6)
    back = r.pushover_curve("BACK")
    assert min(q["Displacement"] for q in back) < -0.1
    assert max(abs(q["BaseForce"]) for q in back) < 0.05


def test_a_limited_fall_is_the_same_in_both_kinds():
    """Hinge Overwrites, limiting negative stiffness 0.1: the force goes down over a displacement, not at once."""
    out = []
    kw = dict(behavior="brittle", lose_at_max=True, acceptance=(0.5, 0.8, 1.0))
    for p in (HingeProperty("H", "M3", [(0.0, 1.0)], force_sf=1.0, max_force=60.0, **kw),
              HingeProperty("H", "P-M3", [(0.0, 1.0), (0.05, 1.0)], force_sf=0.0, deformation_sf=1.0, pm_surface="User",
                            pm_user_surface=_box(1e6, 60.0), max_force_ratio=1.0, **kw)):
        m = _model(prop=p, dof="M3", geometric="None", target=0.3)
        m.frames["F"].hinge_no_drop, m.frames["F"].hinge_negative_stiffness = False, 0.1
        c = analyze(m, ["PU"]).pushover_curve("PU")
        out.append(np.array([abs(q["BaseForce"]) for q in c]))
        d = np.array([abs(q["Displacement"]) for q in c])
        k = 3 * 200e6 * 1.4522682666666666e-4 / 6.0 ** 3
        s = 0.1 * 4 * 200e6 * 1.4522682666666666e-4 / 6.0  # (0.1 x 4 E I / L, moment per plastic rotation)
        want = np.minimum(k * d, 10.0 - (d - 10.0 / k) / (6.0 / (s / 6.0) - 1.0 / k))
        assert out[-1] == pytest.approx(np.maximum(want, 0.0), abs=0.1)
    assert out[0] == pytest.approx(out[1], abs=0.05)


def test_a_time_history_reports_the_worst_of_the_record():
    """An elastic-plastic hinge that rotates back: its level is of the largest rotation, not of the last one."""
    def run(*acc):
        return _shaken(HingeProperty("H", "M3", [(0.0, 60.0), (0.5, 60.0)], hysteresis="Kinematic", drop_after_e=False,
                                     acceptance=acc))[1]
    h = run(0.1, 0.2, 0.3)
    top, last = max(h["MaxDeformation"], -h["MinDeformation"]), abs(h["PlasticDeformation"])
    assert h["Performance"] == "<IO" and h["State"] == "B to C" and top > 1.05 * last
    mid = 0.5 * (top + last)
    h = run(0.1 * mid, mid, 2.0 * top)
    assert h["Performance"] == "LS to CP"  # (of the last rotation: IO to LS)
