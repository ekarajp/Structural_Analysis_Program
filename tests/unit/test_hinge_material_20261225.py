"""(25 Dec 2026, Codex P1-01 / C4) What a standard gives a hinge is worked out on members of the hinge's own material and use only:
a concrete column beside it changed the numbers of a steel hinge.  And a hinge on a member of the other material is told.

By hand for SC (W1, AISC 342-22 Table C3.6, no axial load): the values are compared with those of the same steel member alone, and
with the AISC function called on the section itself - not with a stored result of the window."""
import copy
import dataclasses
import os
import sys

import pytest

pytest.importorskip("PySide6")
from PySide6 import QtGui, QtWidgets  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from structstudio import analyze  # noqa: E402
from structstudio.app import hinge_dialogs as HG  # noqa: E402
from structstudio.app import standard_marks as SM  # noqa: E402
from structstudio.app.document import Document  # noqa: E402
from structstudio.design import hinge_limits as HL  # noqa: E402
from structstudio.model import Model  # noqa: E402
from structstudio.model.nonlinear import FrameHingeAssignment, NonlinearStaticCase  # noqa: E402
from test_auto_hinge_options_20261222 import _mixed  # noqa: E402
from test_standard_marks_20261225 import _made, _open, _run  # noqa: E402

STEEL, CONCRETE = ("SB", "SC"), ("B0", "C0", "C6")


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _only(*names):
    """_mixed with these frames alone."""
    m = _mixed()
    for n in [n for n in m.frames if n not in names]:
        del m.frames[n]
    return m


def _shown(d):
    return (d.shape._std or {"on": 0})["on"], d.shape.of.text(), {k: d.shape._std_words(*k) for k in ((1, 2), (3, 2), (6, 2))}


def test_a_steel_hinge_in_a_concrete_model_shows_no_value(app):
    m = _only(*CONCRETE)
    _made(m, "steel", "Column")
    d = _open(m)
    on, text, vals = _shown(d)
    assert on == 0 and set(vals.values()) == {""} and "no steel column" in text


def test_a_concrete_hinge_in_a_steel_model_shows_no_value(app):
    for use in ("Beam", "Column"):
        m = _only(*STEEL)
        _made(m, "concrete", use)
        on, text, vals = _shown(_open(m))
        assert on == 0 and set(vals.values()) == {""} and f"no concrete {use.lower()}" in text


def test_concrete_columns_do_not_change_a_steel_hinge(app):
    """Two concrete columns and a steel one: as the steel one alone; and as AISC 342-22 gives it for its section."""
    alone, mixed = _only(*STEEL), _mixed()
    got = {}
    for k, m in (("alone", alone), ("mixed", mixed)):
        _made(m, "steel", "Column")
        d = _open(m)
        assert _shown(d)[0] == 1 and "SC" in d.shape.of.text()
        got[k] = d.shape._std["pos"]
    for k in ("C", "E", "c", "ls", "cp"):  # (IO follows the unbraced length only: alike as well)
        assert got["mixed"][k] == pytest.approx(got["alone"][k], rel=1e-12), k
    assert got["mixed"]["C"][0] == got["mixed"]["C"][1] == pytest.approx(0.030756069176527914, rel=1e-12)
    assert got["mixed"]["cp"] == (0.07, 0.07)


def test_beams_of_both_materials_each_by_its_own(app):
    m = _mixed()
    for mat, name in (("steel", "SB"), ("concrete", "B0")):
        m.hinge_properties.clear()
        _made(m, mat, "Beam")
        d = _open(m)
        assert _shown(d)[0] == 1 and name in d.shape.of.text()


def test_a_column_hinge_takes_no_beam_nor_a_beam_hinge_a_column(app):
    for frames, mat, use in ((("SB",), "steel", "Column"), (("SC",), "steel", "Beam"), (("B0",), "concrete", "Column"),
                             (("C0",), "concrete", "Beam")):
        m = _only(*frames)
        _made(m, mat, use)
        on, text, vals = _shown(_open(m))
        assert on == 0 and f"no {mat} {use.lower()}" in text and set(vals.values()) == {""}, (frames, mat, use)


def test_a_model_of_nothing(app):
    for mat, use in (("steel", "Column"), ("steel", "Beam"), ("concrete", "Column"), ("concrete", "Beam")):
        m = Model("empty", "kN m")
        _made(m, mat, use)
        assert _shown(_open(m))[0] == 0


def test_a_large_model_asks_first_and_then_keeps_to_the_material(app, monkeypatch):
    m = _mixed()
    _made(m, "steel", "Column")
    monkeypatch.setattr(SM, "SMALL", 3)
    d = _open(m)
    assert d.shape.ask.isVisible() and _shown(d)[0] == 0
    d.shape.ask.click()
    _run()
    assert _shown(d)[0] == 1 and "SC" in d.shape.of.text()


def _values(m, frame="SC", name="H"):
    """What the analysis takes for the hinge (hinge_place.generated), and what Assign > Values shows, on ``frame``."""
    from structstudio.engine.nonlinear.hinge_place import generated
    from structstudio.engine.solvers import Engine
    from structstudio.mesh.mesher import build_analysis_model
    am = build_analysis_model(m)
    row = next(r for r in generated(m, am, Engine(m, am).asm) if r["frame"] == frame)
    c = HG.MemberCurve(Document(m))
    c.show_for(m.hinge_properties[name], [frame])
    return row, c.data


def test_define_assign_and_generated_agree(app):
    m = _mixed()
    _made(m, "steel", "Column")
    before = _open(m).shape._std["pos"]["C"][0]
    m.frames["SC"].hinges = [FrameHingeAssignment("H", 0.0)]
    d = _open(m)
    row, curve = _values(m)
    assert _shown(d)[0] == 1 and d.shape._std["pos"]["C"][0] == before == pytest.approx(curve["pos"]["points"][1][0], rel=1e-12)
    assert not row.get("error")


def test_the_member_changed_to_the_other_material(app, tmp_path):
    """Assigned to SC, whose section then becomes concrete: no value of it is shown for the steel hinge any more, and Check Model
    says so; undone, redone, saved and opened again alike."""
    m = _mixed()
    _made(m, "steel", "Column")
    m.frames["SC"].hinges = [FrameHingeAssignment("H", 0.0)]
    doc = Document(m)
    conc = m.frames["C0"].section

    def look(model):
        w = HG.ParametricHingeDialog(Document(model), None, "H", model.hinge_properties)
        w.show()
        _run()
        return _shown(w)[0]
    from structstudio.engine.nonlinear.hinge_place import material_issues
    assert look(doc.model) == 1 and material_issues(doc.model) == []
    doc.edit(lambda x: setattr(x.frames["SC"], "section", conc))
    assert look(doc.model) == 0
    assert [(f, h) for f, h, _t in material_issues(doc.model)] == [("SC", "H")]
    doc.undo()
    assert look(doc.model) == 1 and material_issues(doc.model) == []
    doc.redo()
    assert look(doc.model) == 0
    p = tmp_path / "x.ssj.json"
    doc.save(str(p))
    again = Document(Model("x", "kN m"))
    again.open(str(p))
    assert look(again.model) == 0 and len(material_issues(again.model)) == 1


@pytest.mark.parametrize("kind,dof,frame,other", [("dpt", "M3", "SB", "steel"), ("asce4117", "M3", "SB", "steel"),
                                                  ("concrete", "M3", "SB", "steel"), ("aisc342", "M3", "B0", "concrete")])
def test_a_hinge_on_the_other_material_is_told(app, kind, dof, frame, other):
    """(found on the way) It ran without a word: a concrete table's rotations on a steel beam."""
    from structstudio.engine.nonlinear.hinge_place import material_issues
    m = _mixed()
    p = HG.default_hinge("H", kind, dof, m.units)
    m.hinge_properties["H"] = p
    m.frames[frame].hinges = [FrameHingeAssignment("H", 0.0)]
    got = material_issues(m)
    assert len(got) == 1 and got[0][:2] == (frame, "H") and other in got[0][2]
    pat = next(iter(m.load_patterns))
    m.load_cases["PU"] = NonlinearStaticCase("PU", loads={pat: 0.01}, n_steps=1)
    r = analyze(m, cases=["PU"])
    assert any(got[0][2] in str(w) for w in r.am.warnings)
    m.frames[frame].hinges = []
    m.frames["B0" if frame == "SB" else "SB"].hinges = [FrameHingeAssignment("H", 0.0)]
    assert material_issues(m) == []


def test_a_user_defined_hinge_is_for_any_material(app):
    from structstudio.engine.nonlinear.hinge_place import material_issues
    m = _mixed()
    m.hinge_properties["H"] = HG.default_hinge("H", "user", "M3", m.units)
    m.frames["SB"].hinges = m.frames["B0"].hinges = [FrameHingeAssignment("H", 0.0)]
    assert material_issues(m) == []


def test_who_gives_the_least_and_the_most(app):
    """Two steel columns of unlike sections: the range names the one that gives each end; the members left out say why."""
    m = _mixed()
    s = copy.deepcopy(m.frame_sections["WS"])
    s = dataclasses.replace(s, name="W2", t3=s.t3 * 1.5)
    s.update_properties()
    m.add_frame_section(s)
    m.add_point(18, 0, 0, restraints=[True] * 6, name="S2")
    m.add_point(18, 0, 3, name="S3")
    m.add_frame("S2", "S3", "W2", name="SC2")
    m.frames["SC2"].type = "Column"
    _made(m, "steel", "Column")
    v = _open(m).shape._std
    each = {}
    for n in ("SC", "SC2"):
        d = HL.member_curve(m, None, n, m.hinge_properties["H"], "M3")
        e = HL.member_curve(m, None, n, m.hinge_properties["H"], "M2")
        each[n] = min(d["pos"]["points"][1][0], e["pos"]["points"][1][0])
    low = min(each, key=each.get)
    assert each["SC"] != each["SC2"]
    assert v["who"]["pos"]["C"][0] == low and v["pos"]["C"][0] == pytest.approx(each[low], rel=1e-9)
    left = dict(v["left"])
    assert "concrete" in left["C0"] and "beam" in left["SB"].lower()


def test_members_window_and_its_export(app, tmp_path):
    import csv
    m = _mixed()
    _made(m, "steel", "Column")
    d = SM.MembersDialog(Document(m), m.hinge_properties["H"])
    assert [r[0] for r in d.data if not r[-1]] == ["SC"] and {r[0] for r in d.data if r[-1]} == {"SB", *CONCRETE}
    p = tmp_path / "m.csv"
    d.write(str(p))
    rows = list(csv.reader(open(p, encoding="utf-8-sig")))
    assert rows[0] == list(d.HEAD) and rows[1][0] == "SC" and float(rows[1][4]) == pytest.approx(0.030756, abs=1e-6)


def test_auto_hinges_each_member_by_its_own_material(app):
    from structstudio.design import hinges_dpt1303 as HD
    from structstudio.engine.nonlinear.hinge_place import material_issues
    m = _mixed()
    o = HD.AutoOptions(standard="ASCE 41-17", steel_standard=HD.AISC_342)
    HD.apply(m, HD.auto_hinges(m, list(m.frames), o, HD.gravity_forces(m, HD.gravity_case_loads(m, "ASCE 41-17"))), o)
    assert m.frames["SC"].hinges and m.frames["C0"].hinges and material_issues(m) == []
    for n in m.frames:
        for h in m.frames[n].hinges:
            assert HG.prop_material(m.hinge_properties[h.property]) == ("steel" if n in STEEL else "concrete")


# ---------------------------------------------------------------------- the list of the members (Codex C4-1, P2-01)
def _seen(d):
    return [d.tab.item(r, 0).text() for r in range(d.tab.rowCount()) if not d.tab.isRowHidden(r)]


def test_the_members_used_are_shown_and_the_others_when_asked(app):
    m = _mixed()
    _made(m, "steel", "Column")
    d = SM.MembersDialog(Document(m), m.hinge_properties["H"])
    others = [n for n in m.frames if n != "SC"]
    assert _seen(d) == ["SC"] and d.said.text() == f"1 used, {len(others)} excluded" and d.tab.isColumnHidden(len(d.HEAD) - 1)
    assert d.others.text() == f"Show excluded members ({len(others)})" and not d.others.isHidden() and not d.others.isChecked()
    v = SM.standard_values(Document(m), m.hinge_properties["H"])
    assert v["pos"]["C"] == pytest.approx((0.0307560692,) * 2, abs=1e-9) and v["pos"]["cp"] == pytest.approx((0.07, 0.07))
    d.others.setChecked(True)
    assert sorted(_seen(d)) == sorted(m.frames) and not d.tab.isColumnHidden(len(d.HEAD) - 1)
    for r in range(d.tab.rowCount()):
        used = d.tab.item(r, 0).text() == "SC"
        grey = d.tab.item(r, 0).foreground().color() == d.palette().color(QtGui.QPalette.Disabled, QtGui.QPalette.Text)
        assert grey is not used and bool(d.tab.item(r, len(d.HEAD) - 1).text()) is not used
        assert used or not any(d.tab.item(r, c).text() for c in range(2, len(d.HEAD) - 1))  # (no value of theirs)
    d.others.setChecked(False)
    assert _seen(d) == ["SC"]
    d.close()


def test_no_member_it_suits(app):
    m = _mixed()
    del m.frames["SC"]
    _made(m, "steel", "Column")
    d = SM.MembersDialog(Document(m), m.hinge_properties["H"])
    assert _seen(d) == [] and d.said.text() == f"0 used, {len(m.frames)} excluded" and not SM.standard_values(Document(m), m.hinge_properties["H"])["pos"]
    d.close()


def test_a_member_of_the_list_picked_in_the_model(app):
    from structstudio.app.state import ViewState
    m = _mixed()
    _made(m, "steel", "Column")
    doc = Document(m)
    w = QtWidgets.QWidget()
    w.state = ViewState(doc)
    w.state.points = {"S0"}
    told = []
    w.state.selection_changed.connect(lambda: told.append(1))
    d = SM.MembersDialog(doc, m.hinge_properties["H"], parent=w)
    assert not d.pick.isHidden() and not d.pick.isEnabled()
    d.tab.selectRow(next(r for r in range(d.tab.rowCount()) if d.tab.item(r, 0).text() == "SC"))
    assert d.pick.isEnabled()
    d.pick.click()
    assert w.state.frames == {"SC"} and not w.state.points and told
    assert SM.MembersDialog(doc, m.hinge_properties["H"]).pick.isHidden()  # (no model window)
