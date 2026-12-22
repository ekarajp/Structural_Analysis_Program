"""22 Dec 2026 (owner: every window, menu, command and field of Frame Hinges checked against ETABS's forms): the name
changed in the property's window, Modify in Assign, the generated curve and conversion of interacting hinges, Hinge
Overwrites, a fiber hinge length relative to the member, the interaction surface shown, no other program's names or
internal notes in the windows."""
import ast
import dataclasses
import os
import re

import pytest

pytest.importorskip("PySide6")
from PySide6 import QtWidgets  # noqa: E402

from structstudio.design import hinge_limits as HL  # noqa: E402
from structstudio.design import hinges_dpt1303 as HD  # noqa: E402
from structstudio.engine.nonlinear import builder as B  # noqa: E402
from structstudio.engine.nonlinear.hinge_place import surface_sections  # noqa: E402
from structstudio.model.nonlinear import FrameHingeAssignment, HingeProperty  # noqa: E402
from test_auto_hinge_options_20261222 import _generated, _mixed  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "structstudio")


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _recommended():
    m = _mixed()
    props, given, _none = HL.recommended(m, list(m.frames))
    HL.assign_recommended(m, props, given)
    return m


def test_a_property_renamed_in_its_window_keeps_its_frames(app, monkeypatch):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    doc, new = Document(_recommended()), {}

    def typed(self):
        assert not self.name.isReadOnly()
        self.name.setText(new[self.name.text()])
        self.accept()
        return self.result()
    for c in (HG.HingePropertiesDialog, HG.InteractingHingeDialog, HG.ParametricHingeDialog):
        monkeypatch.setattr(c, "exec", typed)
    said = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a: said.append(a[2]))
    d = HG.HingeListDialog(doc)
    new.update({"Concrete Beam": "CB", "Concrete Column": "CC", "Steel Column": "SCol", "Steel Beam": "CB"})
    for n in ("Concrete Beam", "Concrete Column", "Steel Column", "Steel Beam"):  # (the last: a name in use)
        d._fill(n)
        d.modify()
    assert set(d.props) == {"CB", "CC", "SCol", "Steel Beam"} and "already" in said[0]
    new["CB"] = "CB1"  # (again)
    d._fill("CB")
    d.modify()
    assert {r["property"] for r in d._generated_rows()} == {"CB1", "CC", "SCol", "Steel Beam"}
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", lambda *a: said.append(a[2]))
    d._fill("CC")
    d.delete()  # (in use, under its new name)
    assert "CC" in d.props and "assigned" in said[-1]
    d.accept()
    m = doc.model
    assert {f: {h.property for h in fr.hinges} for f, fr in m.frames.items()} == {
        "B0": {"CB1"}, "C0": {"CC"}, "C6": {"CC"}, "SB": {"Steel Beam"}, "SC": {"SCol"}}
    assert all(p.name == n for n, p in m.hinge_properties.items())
    assert not any(r["error"] for r in _generated(m))


def test_assign_modify_and_different_hinges(app):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    doc = Document(_recommended())
    d = HG.AssignHingesDialog(doc, ["B0"])
    d.list.setCurrentItem(d.list.topLevelItem(1))
    d._picked()
    assert d.where.checkedButton().text() == "End (J)" and d.prop.currentText() == "Concrete Beam"
    d.where_btns[3].setChecked(True)
    d.at.setValue(0.75)
    d.modify()
    d.accept()
    assert [h.relative_distance for h in doc.model.frames["B0"].hinges] == [0.0, 0.75]
    # different hinges: said; Remove all takes the frames' own too
    d = HG.AssignHingesDialog(doc, ["B0", "SB"])
    assert d.sketch.empty == "Different hinges" and not d.replace.isChecked() and "4 hinge" in d.count.text()
    d.clear()
    d.accept()
    assert doc.model.frames["B0"].hinges == [] == doc.model.frames["SB"].hinges
    # Auto takes a part of the clear length only
    d.prop.setCurrentIndex(d.prop.findData("auto"))
    assert not d.loc.model().item(1).isEnabled() and d.loc.currentData() == "relative"


def test_generated_interacting_hinges_show_and_convert(app):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    m = _recommended()
    p = HG.default_hinge("MM", "asce4117", "M2-M3", m.units)
    m.hinge_properties["MM"] = p
    m.frames["C6"].hinges = [FrameHingeAssignment("MM", 0.0)]
    doc = Document(m)
    d = HG.HingeListDialog(doc)
    g = HG.GeneratedHingesDialog(m, None, doc, d.convert)
    rows = {r["name"]: r for r in g.rows}
    for i, r in enumerate(g.rows):
        g.table.selectRow(i)
        assert g.plot.series and g.convert_btn.isEnabled(), r["name"]
    text = " ".join(g.table.item(i, k).text() for i in range(g.table.rowCount()) for k in range(g.table.columnCount()))
    assert "IPMM" not in text and "PARS" not in text and "AISC 342-22 / ASCE" not in text
    made = [d.convert(rows[n]) for n in ("C0H1", "C6H1", "SCH1", "B0H1")]
    d.accept()
    new = {r["name"]: r for r in _generated(doc.model)}
    for n, k in zip(("C0H1", "C6H1", "SCH1", "B0H1"), made):
        a, b = rows[n], new[n]
        assert b["property"] == k and not b["error"]
        assert doc.model.hinge_properties[k].table == {}
        if a.get("curves"):
            for x, y in zip(a["curves"], b["curves"]):
                assert [v for q in y["points"] for v in q] == pytest.approx([v for q in x["points"] for v in q])
                assert y["acceptance"] == pytest.approx(x["acceptance"])
        elif a.get("hinge"):
            for k_ in ("c3", "e3", "dB_bend", "io", "ls", "cp", "u", "eT"):
                assert b["hinge"]["par"][k_] == pytest.approx(a["hinge"]["par"][k_])
            assert b["hinge"]["dsf"] == pytest.approx(a["hinge"]["dsf"])
    assert doc.model.hinge_properties[made[1]].par["P_fixed"] == pytest.approx(
        -rows["C6H1"]["own_P"] / m.units.factor("force"))


def test_the_parametric_curve_drawn_is_the_one_analysed(app):
    """Elastic - perfectly plastic: flat to C; trilinear: up to the table's strength there."""
    from structstudio.engine.nonlinear.pmm_hinge import param_backbone
    for shape in ("epp", "trilinear"):
        m = _recommended()
        p = m.hinge_properties["Steel Column"]
        p.par = dict(p.par, curve=shape)
        r = next(x for x in _generated(m) if x["name"] == "SCH1")
        h = r["hinge"]
        got = {n: (x * h["dsf"]["M3"], y) for n, x, y in param_backbone(h["par"], "M3")["+"] if n}
        d = HL.member_curve(m, None, "SC", p, "M3")["pos"]
        for n, (x, y) in zip("BCDE", d["points"]):
            assert (x, y / d["My"]) == pytest.approx(got[n], abs=1e-9), (shape, n)
        assert (d["points"][1][1] > d["My"] * 1.001) == (shape == "trilinear")


def _spy(m, frame, prop, name):
    made, got = getattr(B.NonlinearBuilder, name), []

    def spy(self, p, *a, **k):
        got.append(made(self, p, *a, **k))
        return got[-1]
    setattr(B.NonlinearBuilder, name, spy)
    try:
        m.hinge_properties[prop.name] = prop
        m.frames[frame].hinges = [FrameHingeAssignment(prop.name, 0.0)]
        rows = [r for r in _generated(m) if r["frame"] == frame]
        assert not rows[0]["error"], rows
        return got[-1]
    finally:
        setattr(B.NonlinearBuilder, name, made)


def test_hinge_overwrites(app, monkeypatch):
    """No drop: the force never falls; the steepest loss: the drop spread so that its slope is that part of the
    member's stiffness, 4 E I / L (0.1 without an overwrite, as before)."""
    pts = [(0.0, 1.0), (0.02, 1.1), (0.02, 0.2), (0.04, 0.2)]
    p = HingeProperty("K", "M3", points=pts, force_sf=100.0, deformation_sf=1.0, acceptance=(0.005, 0.01, 0.02))
    m = _mixed()
    widths, made = [], []
    law = B.HingeMaterial
    monkeypatch.setattr(B, "HingeMaterial", lambda *a, **k: made.append(law(*a, **k)) or made[-1])
    for ratio in (0.1, 0.05):
        m.frames["SB"].hinge_negative_stiffness = ratio
        _spy(m, "SB", dataclasses.replace(p), "hinge")
        bb = made[-1].pos
        k = next(i for i, (a, b) in enumerate(zip(bb, bb[1:])) if b[1] < 0.5 * a[1])
        widths.append(bb[k + 1][0] - bb[k][0])
    assert widths[1] == pytest.approx(2.0 * widths[0], rel=1e-6)
    m.frames["SB"].hinge_no_drop = True
    m.hinge_properties["K"] = p
    m.frames["SB"].hinges = [FrameHingeAssignment("K", 0.0)]
    u = next(r for r in _generated(m) if r["frame"] == "SB")["used"]
    f = [y for _x, y in u["points"]]
    assert f == sorted(f) and f[-1] == pytest.approx(f[1])
    # interacting and parametric too
    q_ = HL.recommended_kinds()[("Column", False, False)][0]
    m.frames["C0"].hinge_no_drop = m.frames["SC"].hinge_no_drop = True
    h = _spy(m, "C0", dataclasses.replace(q_), "coupled_hinge")
    assert all(y >= 1.0 for c in h.curves for _x, y in c["points"]) and not h.drop_after_e
    q_ = HL.recommended_kinds()[("Column", True, False)][0]
    h = _spy(m, "SC", dataclasses.replace(q_), "coupled_hinge")
    assert h.par["loss"] == "none" and h.par["e3"] > 1e6


def test_hinge_overwrites_are_saved_copied_and_in_the_menu(app, tmp_path):
    from structstudio.app.menus import iter_commands
    from structstudio.model import Model
    m = _mixed()
    assert (m.frames["B0"].hinge_no_drop, m.frames["B0"].hinge_negative_stiffness) == (False, None)
    m.frames["B0"].hinge_no_drop, m.frames["B0"].hinge_negative_stiffness = True, 0.05
    m.hinge_properties["F"] = HingeProperty("F", "PMM", fiber_from_member=True, hinge_length_rule="REL", curve_length_rel=0.08)
    path = str(tmp_path / "a.json")
    m.to_json(path)
    n = Model.from_json(path)
    assert (n.frames["B0"].hinge_no_drop, n.frames["B0"].hinge_negative_stiffness) == (True, 0.05)
    assert n.hinge_properties["F"].curve_length_rel == 0.08
    labels = {c: t for _p, t, c, *_r in iter_commands()}
    assert labels["assign.auto_hinges"] == "Auto Hinges..." and "assign.hinge_overwrites" in labels
    src = open(os.path.join(ROOT, "app", "menu_commands.py"), encoding="utf-8").read()
    assert '"assign.hinge_overwrites": self.assign_hinge_overwrites' in src


def test_fiber_hinge_length_relative_to_the_member(app):
    m = _mixed()
    p = HingeProperty("F", "PMM", fiber_from_member=True, hinge_length_rule="REL", curve_length_rel=0.08,
                      acceptance=(0.003, 0.012, 0.015))
    m.hinge_properties["F"] = p
    m.frames["C0"].hinges = [FrameHingeAssignment("F", 0.0), FrameHingeAssignment("F", 1.0)]
    from structstudio.engine.solvers import Engine
    from structstudio.mesh.mesher import build_analysis_model
    am = build_analysis_model(m)
    asm = Engine(m, am).asm
    made = []
    init = B.ForceBeamColumn.__init__

    def spy(self, *a, **k):
        init(self, *a, **k)
        made.append(self)
    B.ForceBeamColumn.__init__ = spy
    try:
        B.NonlinearBuilder(m, am, asm).frames()
    finally:
        B.ForceBeamColumn.__init__ = init
    e = next(x for x in made if getattr(x, "fiber_hinges", None))
    Lf = asm.frames[am.object_to_frames["C0"][0]].kin.Lf
    assert e.fiber_hinges[0]["lp"] == pytest.approx(0.08 * Lf)


def test_surface_sections_of_a_known_surface(app):
    """AISC 342-22 Eq. C3-4's own formula is tested elsewhere; here a user diamond: |P|/400 + |M|/50 = 1."""
    m = _mixed()
    F, M = m.units.factor("force"), m.units.factor("moment")
    cv = [[(-400.0, 0.0, 0.0), (0.0, a, b), (400.0, 0.0, 0.0)] for a, b in ((50.0, 0.0), (0.0, 50.0), (-50.0, 0.0),
                                                                               (0.0, -50.0))]
    p = HingeProperty("U", "IPMM", [(0.0, 1.0), (0.01, 1.0)], force_sf=0.0, deformation_sf=1.0, pm_surface="User",
                      pm_user_surface=cv)
    s = surface_sections(m, p, "SC")
    for what in ("P-M3", "P-M2"):
        assert all(abs(x) / (50 * M) + abs(y) / (400 * F) == pytest.approx(1.0) for x, y in s[what])
    assert all(abs(x) + abs(y) == pytest.approx(50 * M) for x, y in s["M2-M3"])
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    d = HG.HingeSurfaceDialog(None, Document(m), p, "SC")
    assert all(g.series and not g.message for g in d.plots.values())


def test_windows_name_no_other_program_and_no_internal_note():
    """The words a user reads (strings outside docstrings) in the hinge windows."""
    bad = []
    for f in ("app/hinge_dialogs.py", "app/auto_hinge_options.py", "engine/nonlinear/hinge_place.py"):
        t = ast.parse(open(os.path.join(ROOT, f), encoding="utf-8").read())
        docs = {id(n.body[0].value) for n in ast.walk(t) if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.Module))
                and n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
        bad += [(f, n.lineno, n.value) for n in ast.walk(t) if isinstance(n, ast.Constant) and isinstance(n.value, str)
                and id(n) not in docs and re.search(r"ETABS|SAP2000|\bCSI\b|Codex|pending", n.value)]
    assert bad == []


def test_advanced_of_a_ready_parametric_hinge_is_short(app):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    m = _recommended()
    w = HG.ParametricHingeDialog(Document(m), None, "Steel Column", m.hinge_properties)
    w.advanced.setChecked(True)
    f = w._forms[2]
    on = [f.labelForField(x) for x in w.w.values() if f.indexOf(x) >= 0 and f.isRowVisible(x)]
    assert 0 < len(on) <= 4 and not w.tabs.isTabVisible(w.tabs.count() - 1)
    w.w["limits"].setCurrentIndex(w.w["limits"].findData("typed"))
    assert w.tabs.isTabVisible(w.tabs.count() - 1) and f.isRowVisible(w.w["e3"])
    w.deleteLater()
