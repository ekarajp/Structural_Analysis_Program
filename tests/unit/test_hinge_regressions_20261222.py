"""22 Dec 2026 (Codex's list, items 1, 3 - 7): what already works of the hinge windows, kept - names, material and member,
rename, assign, undo, save and open, convert, the user surface - and what an input that changes nothing says."""
import dataclasses

import pytest

pytest.importorskip("PySide6")
from PySide6 import QtWidgets  # noqa: E402

from structstudio.api import analyze  # noqa: E402
from structstudio.app import hinge_dialogs as HG  # noqa: E402
from structstudio.app.document import Document  # noqa: E402
from structstudio.design import hinge_limits as HL  # noqa: E402
from structstudio.model.nonlinear import FrameHingeAssignment, HingeProperty  # noqa: E402
from test_auto_hinge_options_20261222 import _generated, _mixed  # noqa: E402
from test_hinge_place_exact_20261222 import _model  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _recommended():
    m = _mixed()
    a, b, _n = HL.recommended(m, list(m.frames))
    HL.assign_recommended(m, a, b)
    return m


def _hinges(m):
    return {f: [(h.property, h.relative_distance, dict(h.inputs or {})) for h in fr.hinges or ()] for f, fr in m.frames.items()}


# ------------------------------------------------------------------ 1. new
def test_material_and_member_give_their_hinge_whatever_the_order(app):
    d = HG.HingeDefaultsDialog(None, _mixed())
    want = {("concrete", "Beam"): "M3", ("steel", "Beam"): "M3", ("concrete", "Column"): "IPMM", ("steel", "Column"): "PARS"}
    order = list(want) + list(want)[::-1] + [("steel", "Beam"), ("concrete", "Beam"), ("steel", "Column")]
    for mat, use in order:
        getattr(d, mat).setChecked(True)
        d.member.setCurrentText(use)
        p = d.make()
        assert p.dof == want[(mat, use)] and p.source_info["material"] == mat and mat.capitalize() in d.name.text()
    d.deleteLater()


@pytest.mark.parametrize("name,ok", [("คาน ชั้น 2", True), ("Säule-β #3 (é)", True), ("A/B\\C:*?", True), ("", False),
                                     ("   ", False), ("Concrete Beam", False)])
def test_names(app, monkeypatch, tmp_path, name, ok):
    said = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a, **k: said.append(a[2]))
    m = _recommended()
    P = dict(m.hinge_properties)
    d = HG.HingePropertiesDialog(Document(m), None, edit="Steel Beam", props=P)
    d.name.setText(name)
    d.accept()
    assert (d.result() == QtWidgets.QDialog.Accepted) is ok and bool(said) is not ok
    d.deleteLater()
    if ok:
        m.hinge_properties[name] = dataclasses.replace(m.hinge_properties["Steel Beam"], name=name)
        m.frames["SB"].hinges = [FrameHingeAssignment(name, 0.0)]
        doc = Document(m)
        f = str(tmp_path / "m.ssj.json")
        doc.save(f)
        new = Document()
        new.open(f)
        assert new.model.hinge_properties[name].name == name and new.model.frames["SB"].hinges[0].property == name
        assert not next(r for r in _generated(new.model) if r["frame"] == "SB")["error"]


# ------------------------------------------------------------------ 4. rename
def test_rename_undo_redo_save_and_open(app, monkeypatch, tmp_path):
    doc = Document(_recommended())
    doc.results = object()
    new = {"Concrete Column": "CC-NEW", "CC-NEW": "CC-2", "CC-2": "CC-3"}

    def typed(self):
        self.name.setText(new[self.name.text()])
        self.accept()
        return self.result()
    monkeypatch.setattr(HG.InteractingHingeDialog, "exec", typed)
    was = _hinges(doc.model)
    d = HG.HingeListDialog(doc)
    for n in ("Concrete Column", "CC-NEW", "CC-2"):
        d._fill(n)
        d.modify()
    d.accept()

    def users(m):
        return sorted((f, k) for f, fr in m.frames.items() for k, h in enumerate(fr.hinges or ()) if h.property == "CC-3")
    assert users(doc.model) == [("C0", 0), ("C0", 1), ("C6", 0), ("C6", 1)]
    assert "Concrete Column" not in doc.model.hinge_properties and doc.results is None
    assert not any(r["error"] for r in _generated(doc.model))
    doc.undo()
    assert _hinges(doc.model) == was and "Concrete Column" in doc.model.hinge_properties
    doc.redo()
    f = str(tmp_path / "r.ssj.json")
    doc.save(f)
    back = Document()
    back.open(f)
    assert users(back.model) == users(doc.model) and set(back.model.hinge_properties) == set(doc.model.hinge_properties)


# ------------------------------------------------------------------ 5. assign
def test_assign_cancel_undo_redo_and_the_frames_not_picked(app):
    doc = Document(_recommended())
    doc.model.frames["C6"].hinges = doc.model.frames["C6"].hinges[:1]  # (another number of hinges)
    was = _hinges(doc.model)
    d = HG.AssignHingesDialog(doc, ["C0", "C6"])
    d.clear()
    d.reject()
    assert _hinges(doc.model) == was  # (Cancel)
    d = HG.AssignHingesDialog(doc, ["C0", "C6"])
    d.clear()
    d.prop.setCurrentText("Concrete Column")
    d.where_btns[3].setChecked(True)
    d.at.setValue(0.4)
    d.add_btn.click()
    d.accept()
    now = _hinges(doc.model)
    assert [h[:2] for h in now["C0"]] == [h[:2] for h in now["C6"]] == [("Concrete Column", 0.4)]
    assert {k: v for k, v in now.items() if k not in ("C0", "C6")} == {k: v for k, v in was.items() if k not in ("C0", "C6")}
    rows = [r for r in _generated(doc.model) if r["frame"] in ("C0", "C6")]
    assert all(not r["error"] and not r["moved"] for r in rows) and len(rows) == 2
    doc.undo()
    assert _hinges(doc.model) == was
    doc.redo()
    assert _hinges(doc.model) == now


def test_two_axes_at_one_place_and_the_same_twice():
    m = _model((0.4,))
    m.hinge_properties["H2"] = dataclasses.replace(m.hinge_properties["H"], name="H2", dof="M2")
    f = m.frames["F"]
    f.hinges.append(FrameHingeAssignment("H2", 0.4))
    r = analyze(m, ["PU"])
    assert [(x["DOF"], round(x["Distance"], 6)) for x in r.hinge_results("PU")] == [("M3", 2.4), ("M2", 2.4)]
    f.hinges = [FrameHingeAssignment("H", 0.4), FrameHingeAssignment("H", 0.4)]
    with pytest.raises(Exception, match="both yield in M3 at one place"):
        analyze(m, ["PU"])


# ------------------------------------------------------------------ 3. values
def test_an_input_that_changes_nothing_says_so(app):
    m = _recommended()
    d = HG.HingeValuesDialog(None, Document(m), m.hinge_properties["Steel Beam"], ["SB"], {})
    c = d.curve

    def give(key, x):
        w = c.rows[key]
        w.how.setCurrentIndex(1)
        w.edit.setText(str(x))
        w.edit.editingFinished.emit()
        return c.effect.text(), c.signature()
    c0 = c.signature()
    said, s = give("Lb", 0.2)  # (shorter than Lp: the full plastic moment as with the program's)
    lb_same = s == c0
    assert lb_same is ("no change" in said) and (not lb_same or said.startswith("Lb / L"))
    d._set({})
    assert c.effect.text() == "" and c.signature() == c0
    said, s = give("P", 1500.0)
    assert said == "" and s != c0
    d.deleteLater()


def test_unbraced_length_and_k_past_their_thresholds():
    """Lb: My = Mp up to Lp, less past it (AISC 360-16 F2.2); LC, K only where buckling or the moment's shape govern."""
    m = _recommended()
    m.points["S1"].x = m.points[m.frames["SB"].point_i].x + 14.0  # (a beam of 14 m)
    p = m.hinge_properties["Steel Beam"]
    my = [HL.member_curve(m, None, "SB", HL.with_inputs(p, {"Lb": x, "LC": 0.5}), "M3")["pos"]["My"] for x in
          (0.0, 0.05, 0.12, 0.18, 0.24)]
    assert my[0] == pytest.approx(my[1]) and my[0] >= my[2] >= my[3] >= my[4] and my[4] < 0.98 * my[0]
    m = _recommended()
    p = m.hinge_properties["Steel Column"]
    q = [HL.member_curve(m, None, "SC", HL.with_inputs(p, {"P": 1200.0, "K": k}), "M3")["pos"]["points"][1][0]
         for k in (0.5, 1.0, 4.0)]
    assert q[0] >= q[1] >= q[2]


def test_program_values_undo_save_and_units(app, tmp_path):
    doc = Document(_recommended())

    def change(m):
        m.frames["C0"].hinges[0].inputs = {"P": 300.0, "rho_t": 0.006}
    doc.edit(change)
    one = next(r for r in _generated(doc.model) if r["frame"] == "C0" and r["index"] == 0)["own"]["M3"]
    doc.undo()
    assert not doc.model.frames["C0"].hinges[0].inputs
    doc.redo()
    f = str(tmp_path / "v.ssj.json")
    doc.save(f)
    back = Document()
    back.open(f)
    assert back.model.frames["C0"].hinges[0].inputs == {"P": 300.0, "rho_t": 0.006} and not back.model.frames["C6"].hinges[0].inputs
    mm = back.model.convert_units("N mm")
    assert mm.frames["C0"].hinges[0].inputs["P"] == pytest.approx(300e3)
    two = next(r for r in _generated(mm) if r["frame"] == "C0" and r["index"] == 0)["own"]["M3"]
    assert two == pytest.approx(one, rel=1e-6)


@pytest.mark.parametrize("name,frame", [("Steel Column", "SC")])
def test_a_parametric_hinge_edited_as_user_defined_is_the_same(app, monkeypatch, name, frame):
    m = _recommended()
    m.hinge_properties[name].par["lb"] = 1.0
    x = {"P": 200.0, "K": 1.5}
    m.frames[frame].hinges = [FrameHingeAssignment(name, 0.0, inputs=x)]
    a = next(r for r in _generated(m) if r["frame"] == frame)["hinge"]
    monkeypatch.setattr(HG.ParametricHingeDialog, "exec", lambda self: self.accept() or self.result())
    d = HG.HingeValuesDialog(None, Document(m), m.hinge_properties[name], [frame], {frame: dict(x)})
    assert not d.curve.typed.isHidden()
    d._user()
    q = d.made
    assert q is not None and q.par["limits"] == "typed" and q.name != name
    m.hinge_properties[q.name] = q
    m.frames[frame].hinges = [FrameHingeAssignment(q.name, 0.0)]
    b = next(r for r in _generated(m) if r["frame"] == frame)["hinge"]
    assert b["sf"] == pytest.approx(a["sf"], rel=1e-6) and b["dsf"] == pytest.approx(a["dsf"], rel=1e-4)
    for k in ("c3", "e3", "io", "ls", "cp", "dB_bend"):
        assert b["par"][k] == pytest.approx(a["par"][k], abs=6e-4), k  # (the window's decimals)
    d.deleteLater()


# ------------------------------------------------------------------ 7. convert, the user surface
def _box(P=2000.0, M=400.0):
    """A user surface: an octahedron through +-P, +-M2, +-M3 (kN, kN m)."""
    ring = [(0.0, M * c, M * s) for c, s in ((1, 0), (0, 1), (-1, 0), (0, -1))]
    return [[(-P, 0.0, 0.0), q, (P, 0.0, 0.0)] for q in ring]


def test_a_user_surface_is_analysed_as_typed():
    def push(M):
        p = HingeProperty("H", "IPMM", [(0.0, 1.0), (0.05, 1.0)], force_sf=0.0, deformation_sf=1.0, hysteresis="Isotropic",
                          pm_surface="User", pm_user_surface=_box(M=M), drop_after_e=False)
        r = analyze(_model(prop=p, dof="M3", axial=500.0, geometric="None", target=0.5), ["G", "PU"])
        return max(abs(q["BaseForce"]) for q in r.pushover_curve("PU"))
    for M in (400.0, 300.0):  # (at 500 kN of 2000 the octahedron has 3/4 of M)
        assert push(M) == pytest.approx(0.75 * M / 6.0, rel=1e-3)


def test_an_odd_user_surface_is_said():
    from structstudio.engine.nonlinear import pmm_hinge as PH
    pts = [(a * 1e3, b * 1e3, c * 1e3) for cv in _box() for a, b, c in cv]
    dented = pts + [(500e3, 100e3, 0.0)]  # (inside the others: not convex)
    s = PH.Surface(dented, (2e6, 4e5, 4e5), PH.COMP, "User")
    assert s.pushed_in == [(500e3, 100e3, 0.0)]
    with pytest.raises(ValueError, match="origin"):
        PH.Surface([(a + 5e6, b, c) for a, b, c in pts], (2e6, 4e5, 4e5), PH.COMP, "User")


def test_converted_hinges_push_as_before_and_leave_the_original(app, tmp_path):
    m = _recommended()
    doc = Document(m)
    before = {n: dataclasses.asdict(p) for n, p in m.hinge_properties.items()}
    d = HG.HingeListDialog(doc)
    rows = _generated(m)
    names = {r["name"]: d.convert(r) for r in rows}
    d.accept()
    new = {r["name"]: r for r in _generated(doc.model)}
    for r in rows:
        q = new[r["name"]]
        assert q["property"] == names[r["name"]] and not q["error"]
        if r["used"]:
            for a, b in zip(r["used"]["points"], q["used"]["points"]):
                assert tuple(b) == pytest.approx(tuple(a), rel=1e-9)
        elif r.get("hinge"):
            assert q["hinge"]["sf"] == pytest.approx(r["hinge"]["sf"], rel=1e-9)
    for n, p in before.items():  # (the originals as they were)
        if n in doc.model.hinge_properties:
            assert dataclasses.asdict(doc.model.hinge_properties[n]) == p
    k = names["C0H1"]
    doc.model.hinge_properties[k].pm_curves[0]["acceptance"] = (0.001, 0.002, 0.003)
    assert all(dataclasses.asdict(doc.model.hinge_properties[n]) == p for n, p in before.items()
               if n in doc.model.hinge_properties)
    doc.undo()
    assert _hinges(doc.model)["C0"][0][0] == "Concrete Column"
    doc.redo()
    f = str(tmp_path / "c.ssj.json")
    doc.save(f)
    back = Document()
    back.open(f)
    assert _hinges(back.model) == _hinges(doc.model)
