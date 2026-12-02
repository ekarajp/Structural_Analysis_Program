"""References for each story / each elevation, conveniently (after the review of 2026-11-28):

* Place by Story: a drawing for each story - or each grid line, as elevations - in one form;
  the files matched to the rows by their names ("L02", "2F", "Story2", "ELEV-A") or by the
  titles of the pages of one PDF; placed in one undo step: the first aligned, the others
  with it (or all in their own coordinates, or where another reference is);
* Same Place As (Manage References): references take the place of another one - the same
  base point, rotation, scale and unit - each keeping its own story / elevation;
* the Place form chooses an elevation by its grid line.

The window part runs in a child interpreter, as the other window tests."""
import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_references import _doc, _plan, dxf, line, pdf  # noqa: E402

from structstudio.app import cadref  # noqa: E402
from structstudio.model import ModelError  # noqa: E402

CHILD = os.environ.get("STRUCTSTUDIO_GUI_CHILD") == "1"
gui = pytest.mark.skipif(not CHILD, reason="runs in the child interpreter (test_gui_in_subprocess)")
core = pytest.mark.skipif(CHILD, reason="parent only")


def _files(tmp_path, names, unit=4):
    out = []
    for k, n in enumerate(names):
        p = tmp_path / n
        p.write_text(dxf(line(0, 0, 6000 + 1000 * k, 0) + line(0, 0, 0, 5000), insunits=unit), encoding="ascii")
        out.append(str(p))
    return out


# ------------------------------------------------------------------- matching
@core
def test_files_are_matched_to_the_stories_by_their_names(tmp_path):
    rows = [("Story3", "Story3"), ("Story2", "Story2"), ("Story1", "Story1"), ("Base", "Base")]
    f = ["L03 plan.dxf", "2F.dxf", "Story1 beams.dxf", "A-102 notes 5.dxf", "Base slab.dxf"]
    got = cadref.guess_rows(rows, [str(tmp_path / x) for x in f])
    assert {k: os.path.basename(v[0]) for k, v in got.items()} == {
        "Story3": "L03 plan.dxf", "Story2": "2F.dxf", "Story1": "Story1 beams.dxf", "Base": "Base slab.dxf"}
    # Story1 is no Story10; a number without a word of levels (a sheet number) is no story
    got = cadref.guess_rows([("Story1", "Story1")], ["Story10.dxf", "S-101.dxf"])
    assert got == {}
    # two files for one story: neither (chosen by hand)
    assert cadref.guess_rows([("Story2", "Story2")], ["L2.dxf", "Level 2 copy.dxf"]) == {}
    # Thai and ordinal titles on the pages of one PDF
    texts = {("set.pdf", 1): "FIRST PAGE 1ST FLOOR PLAN SCALE 1:100", ("set.pdf", 2): "แปลนพื้นชั้น 2",
             ("set.pdf", 3): "3RD FLOOR PLAN  GRID 12 6000"}
    got = cadref.guess_rows([("S3", "Story3"), ("S2", "Story2"), ("S1", "Story1")], ["set.pdf"], "plan", texts)
    assert got == {"S3": ("set.pdf", 3), "S2": ("set.pdf", 2), "S1": ("set.pdf", 1)}


@core
def test_files_are_matched_to_the_grid_lines_by_their_names():
    rows = [("G1:A", "A"), ("G1:B", "B"), ("G1:1", "1")]
    got = cadref.guess_rows(rows, ["ELEV-A.dxf", "Section B.dxf", "A-201 details.dxf", "ELEV 1.dxf"], "grid")
    assert {k: v[0] for k, v in got.items()} == {"G1:A": "ELEV-A.dxf", "G1:B": "Section B.dxf", "G1:1": "ELEV 1.dxf"}


@core
def test_the_rows_are_the_stories_from_the_top_and_the_grid_lines_of_a_direction():
    m = _doc().model
    assert [r[0] for r in cadref.story_rows(m)] == ["Story2", "Story1", "Base"]
    assert [(n, v) for _k, n, v in cadref.grid_rows(m, "xz")] == [("1", 0.0), ("2", 5.0)]
    assert [(n, v) for _k, n, v in cadref.grid_rows(m, "yz")] == [("A", 0.0), ("B", 6.0), ("C", 12.0)]


# ------------------------------------------------------------------- placing them together
@core
def test_several_references_are_placed_in_one_undo_step_or_none(tmp_path):
    d = _doc()
    f1, f2 = _files(tmp_path, ["a.dxf", "b.dxf"])
    steps = len(d._undo)
    names = cadref.add_references(d, [{"path": f1, "stories": ["Story1"]},
                                      {"path": f2, "stories": ["Story2"], "base": (5, 5), "origin": (1, 2),
                                       "rotation": 30.0}])
    assert len(d._undo) == steps + 1
    r1, r2 = (d.model.references[n] for n in names)
    assert (r1.stories, r1.level) == (["Story1"], 3.5)
    assert (r2.stories, r2.level, r2.base, r2.origin, r2.rotation) == (["Story2"], 7.0, (5.0, 5.0), (1.0, 2.0), 30.0)
    d.undo()
    assert not set(names) & set(d.model.references)
    # one that cannot be read: none placed, the file named
    bad = tmp_path / "bad.dxf"
    bad.write_text("not a drawing", encoding="ascii")
    with pytest.raises(ModelError) as e:
        cadref.add_references(d, [{"path": f1}, {"path": str(bad)}])
    assert "bad.dxf" in e.value.message and not d.model.references


@core
def test_references_take_the_place_of_another_one_and_keep_their_story(tmp_path):
    d = _doc()
    f1, f2, f3 = _files(tmp_path, ["s1.dxf", "s2.dxf", "s3.dxf"])
    n1 = cadref.add_reference(d, f1, stories=["Story1"])
    n2 = cadref.add_reference(d, f2, stories=["Story2"])
    n3 = cadref.add_reference(d, f3, stories=["Story2"], unit="cm")
    cadref.align_reference(d, n1, (0, 0), (3, 4), (6, 0), (3, 10))  # turned 90 deg, moved
    steps, places = len(d._undo), len(d._place_undo)
    done = cadref.copy_placement(d, [n2, n3], n1)
    # one step of where the drawings lie (their own history: the model's is untouched)
    assert done == [n2, n3] and len(d._place_undo) == places + 1 and len(d._undo) == steps
    src = d.model.references[n1]
    r = d.model.references[n2]
    assert cadref.placement_of(r) == cadref.placement_of(src) and r.stories == ["Story2"]
    # the same file coordinates lie at the same place of the plan
    assert d.model.references[n2].to_plane((6000, 0), "m") == pytest.approx(src.to_plane((6000, 0), "m"))
    # a drawing in another unit keeps it (2026-12-02, audit R02: a sheet 1:200 / a file in cm
    # took the unit and scale of the other - its size changed): the same REAL point of the
    # project at the same place - 6000 mm of the one is 600 cm of the other
    r3 = d.model.references[n3]
    assert r3.unit == "cm" and r3.stories == ["Story2"] and r3.rotation == src.rotation
    assert r3.to_plane((600, 0), "m") == pytest.approx(src.to_plane((6000, 0), "m"))
    # a PDF sheet does not take the place of a DXF drawing
    pytest.importorskip("pypdf")
    p = tmp_path / "sheet.pdf"
    p.write_bytes(pdf(["0 0 m 100 0 l S"]))
    n4 = cadref.add_reference(d, str(p), stories=["Story1"])
    with pytest.raises(ModelError):
        cadref.copy_placement(d, [n4], n1)
    assert cadref.copy_placement(d, [n2, n4], n1) == [n2]


# ------------------------------------------------------------------- the window
def test_gui_in_subprocess():
    import shutil
    pytest.importorskip("vtk")
    pytest.importorskip("PySide6.QtWidgets")
    if CHILD:
        pytest.skip("the child")
    env = dict(os.environ, STRUCTSTUDIO_GUI_CHILD="1")
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__]
    if not env.get("DISPLAY") and shutil.which("xvfb-run"):
        cmd = ["xvfb-run", "-a", "-s", "-screen 0 1600x1000x24"] + cmd
        env.pop("QT_QPA_PLATFORM", None)
    else:
        env.setdefault("QT_QPA_PLATFORM", "offscreen")
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    lines = [ln for ln in (proc.stdout + proc.stderr).splitlines() if "WARN|" not in ln]
    assert "passed" in proc.stdout and "failed" not in proc.stdout and "error" not in proc.stdout.lower(), \
        "\n".join(lines[-60:])


@pytest.fixture(scope="module")
def app():
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def win(app, tmp_path):
    from PySide6 import QtCore
    from structstudio.app.mainwindow import MainWindow
    w = MainWindow(_doc(), QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.IniFormat))
    w.resize(1500, 950)
    w.show()
    app.processEvents()
    yield w
    w.doc.dirty = False
    w.views.finalize()
    w.close()
    w.deleteLater()
    app.processEvents()


@gui
def test_several_files_in_one_import_a_row_each_the_one_shown_placed_by_points(win, app, monkeypatch, tmp_path):
    """Import Drawing with several files (Import by Story folded into it, 2026-11-29): a row each,
    matched to the stories by name; the row shown is placed by points, the others follow it."""
    from PySide6 import QtCore, QtWidgets
    from structstudio.app import ref_ui
    _plan(win, app)
    files = _files(tmp_path, ["Base.dxf", "L01 plan.dxf", "Story2.dxf"])
    seen = {}

    def run(dlg):
        dlg.show()
        app.processEvents()
        t = dlg.rows_table
        seen["files"] = [t.item(r, 1).text() for r in range(t.rowCount())]
        seen["stories"] = [t.cellWidget(r, 3).currentText() for r in range(t.rowCount())]
        seen["head"] = t.horizontalHeaderItem(3).text()
        t.item(0, 0).setCheckState(QtCore.Qt.Unchecked)  # (no drawing for the base)
        t.setCurrentCell(2, 1)  # Story2.dxf shown: the one placed by points
        app.processEvents()
        seen["shown"] = dlg.path
        dlg.pos_pick.setChecked(True)
        dlg.preview._places = [(0.0, 0.0)]
        return QtWidgets.QDialog.Accepted
    monkeypatch.setattr(ref_ui.PlaceReferenceDialog, "exec", run)
    steps = len(win.doc._undo)
    lead = win.reference_place(path=files)
    app.processEvents()
    assert seen["files"] == ["Base.dxf", "L01 plan.dxf", "Story2.dxf"] and seen["head"] == "Story"
    assert seen["stories"] == ["Base", "Story1", "Story2"] and seen["shown"].endswith("Story2.dxf")
    m = win.doc.model
    assert len(m.references) == 2 and len(win.doc._undo) == steps + 1
    r2 = m.references[lead]
    other = next(n for n in m.references if n != lead)
    r1 = m.references[other]
    assert (r2.stories, r1.stories) == (["Story2"], ["Story1"]) and r2.source_label() == "Story2.dxf"
    assert cadref.placement_of(r1) == cadref.placement_of(r2)
    # clicked in the model on the plan of its story: point 1 there - the other goes with it
    vp = win.viewport
    tool = win.state.tool
    assert vp.config.kind == "plan" and vp.plane().story == "Story2" and tool.name == "ref_put"
    tool.set_plane(vp.plane())
    tool.click((0.0, 0.0, 7.0))
    app.processEvents()
    r2, r1 = m.references[lead], m.references[other]
    assert r2.to_plane((0, 0), "m") == pytest.approx((0.0, 0.0))
    assert cadref.placement_of(r1) == cadref.placement_of(r2)
    assert win.state.tool.name == "select"
    assert not any(a.text().startswith("Import by Story") for a in win.menu_actions.values())


@gui
def test_several_files_as_elevations_in_the_same_place_as_another_reference(win, app, monkeypatch, tmp_path):
    from PySide6 import QtWidgets
    from structstudio.app import ref_ui
    _plan(win, app)
    base = cadref.add_reference(win.doc, _files(tmp_path, ["plan.dxf"])[0], stories=["Story1"])
    cadref.move_reference(win.doc, base, (0, 0), (2.0, 3.0))
    files = _files(tmp_path, ["ELEV-A.dxf", "ELEV-C.dxf"])
    seen = {}

    def run(dlg):
        dlg.on_yz.setChecked(True)  # (Y-Z at the grid lines along Y: A, B, C)
        seen["head"] = dlg.rows_table.horizontalHeaderItem(3).text()
        dlg.pos_same.setChecked(True)
        dlg.same_as.setCurrentIndex(dlg.same_as.findData(base))
        return QtWidgets.QDialog.Accepted
    monkeypatch.setattr(ref_ui.PlaceReferenceDialog, "exec", run)
    win.reference_place(path=files)
    m = win.doc.model
    names = [n for n in m.references if n != base]
    got = sorted((m.references[n].view, m.references[n].level, m.references[n].source_label()) for n in names)
    assert seen["head"] == "Grid line" and got == [("yz", 0.0, "ELEV-A.dxf"), ("yz", 12.0, "ELEV-C.dxf")]
    for n in names:
        assert cadref.placement_of(m.references[n]) == cadref.placement_of(m.references[base])


@gui
def test_same_place_as_in_manage_and_an_elevation_chosen_by_its_grid_line(win, app, monkeypatch, tmp_path):
    from PySide6 import QtCore, QtWidgets
    from structstudio.app import ref_ui
    _plan(win, app)
    f1, f2, f3 = _files(tmp_path, ["a.dxf", "b.dxf", "c.dxf"])
    n1 = cadref.add_reference(win.doc, f1, stories=["Story1"])
    n2 = cadref.add_reference(win.doc, f2, stories=["Story2"])
    cadref.rotate_reference(win.doc, n1, (0, 0), 30.0)
    dlg = ref_ui.ManageReferencesDialog(win)
    dlg.refresh(n2)
    seen = {}

    def answer(d2):
        seen["choices"] = [d2.same_as.itemData(i) for i in range(d2.same_as.count())]
        d2.pos_same.setChecked(True)
        d2.same_as.setCurrentIndex(d2.same_as.findData(n1))
        return QtWidgets.QDialog.Accepted
    monkeypatch.setattr(ref_ui.PlaceReferenceDialog, "exec", answer)
    dlg._edit()
    m = win.doc.model
    assert n1 in seen["choices"] and n2 not in seen["choices"]  # (not the one being edited)
    assert cadref.placement_of(m.references[n2]) == cadref.placement_of(m.references[n1])
    assert m.references[n2].stories == ["Story2"]
    dlg.close()
    # Place: Elevation Y-Z at the grid line B (x = 6)
    dwg = cadref.read_drawing(f3)
    pd = ref_ui.PlaceReferenceDialog(m, f3, dwg, "plan", "Story1", 0.0, True, win)
    names = [pd.grid_yz.itemText(i) for i in range(pd.grid_yz.count())]
    assert names[0] == "grid line..." and names[2].startswith("B") and pd.grid_yz.isVisibleTo(pd)
    pd.grid_yz.setCurrentIndex(2)
    pd.grid_yz.activated.emit(2)
    v = pd.values()
    assert v["view"] == "yz" and v["level"] == pytest.approx(6.0)
    # the same place as a reference placed before
    pd.pos_same.setChecked(True)
    pd.same_as.setCurrentIndex(pd.same_as.findData(n1))
    assert pd.values()["same_as"] == n1 and not pd.values()["align"]
    pd.reject()
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileNames",
                        staticmethod(lambda *a, **k: ([f3], "")))

    def place(d3):
        d3.pos_same.setChecked(True)
        d3.same_as.setCurrentIndex(d3.same_as.findData(n1))
        return QtWidgets.QDialog.Accepted
    monkeypatch.setattr(ref_ui.PlaceReferenceDialog, "exec", place)
    steps = len(win.doc._undo)
    n3 = win.reference_place()
    assert len(win.doc._undo) == steps + 1
    assert cadref.placement_of(win.doc.model.references[n3]) == cadref.placement_of(win.doc.model.references[n1])
    del QtCore
