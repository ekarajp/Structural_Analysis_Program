"""Edit menu, audit of 2026-12-02 (round 1): the cases that changed the loads or the data
an analysis takes, with the numbers of the report.

* ED01 Divide Frames (and Join, Trim ...) left a load panel naming the beams that were
  replaced: a 2 x 2 m floor, 2.5 kN/m2 = 10 kN, carried 10 kN before and 0 kN after the
  division - Validate passed, also after Save / Open and Redo.  The panel now names the
  pieces; Validate reports a panel naming a frame that does not exist (older files);
* ED02 Merge Shells of two walls facing opposite ways, each with a pressure normal to it
  (20 kN each, in opposite world directions: Ry = 0) made Ry = 40 kN.  Now not merged,
  with the reason; walls facing the same way (Ry 40) merge as before;
* ED03 Array / Replicate of four beams with their drawn load panel: 8 beams but one
  panel (10 kN instead of 20 kN).  Now the panel is copied with them;
* ED04 Paste of a beam with a plastic hinge into another model: the hinge assignment
  without its property (the model did not validate).  Now the property comes with it;
* ED05 Reverse Wall Local 3 Axis turned the floor selected with the wall too;
* ED06 Merge Shells stopped with a TypeError (panels with automatic and named beams);
* ED08 Trim in the middle of a beam of a group: the new piece was not in the group.

The window part runs in a child interpreter, as the other window tests."""
import math
import os
import subprocess
import sys

import pytest

from structstudio import Model
from structstudio.app import commands as C
from structstudio.app import shell_edit as S
from structstudio.app.document import Document
from structstudio.app.tools import divide_frames
from structstudio.mesh.panel_loads import panel_loads_to_members
from structstudio.model import FIXED
from structstudio.model.objects import Group, PanelLoadCase

sys.path.insert(0, os.path.dirname(__file__))
from test_edit_review_e01_e13 import _ring, model, panel, reactions  # noqa: E402

CHILD = os.environ.get("STRUCTSTUDIO_GUI_CHILD") == "1"
gui = pytest.mark.skipif(not CHILD, reason="runs in the child interpreter (test_gui_in_subprocess)")
core = pytest.mark.skipif(CHILD, reason="parent only")


def _floor(free=False):
    """The 2 x 2 m floor of the report on its four beams B1-B4, one-way, 2.5 kN/m2 (10 kN)."""
    m = model()
    s, fr = _ring(m)
    q = [PanelLoadCase("Q", 2.5, "Gravity")]
    if free:
        pl = m.add_panel_load([m.points[p].xyz for p in s.points], distribution="one_way", span_dir=(1, 0, 0), loads=q)
    else:
        pl = m.add_area_panel(s.name, q, distribution="one_way", span_dir=(1, 0, 0))
    pl.receivers = list(fr)
    for p in m.points.values():
        p.restraints = FIXED
    return m, fr, pl


def _carried(m, pl):
    applied, carried = panel_loads_to_members(m)[2][pl.name]["Q"]
    return round(applied, 6), round(carried, 6)


# ------------------------------------------------------------------- ED01
@core
def test_ed01_divided_receivers_keep_the_load_through_save_open_undo_redo(tmp_path):
    m, fr, pl = _floor()
    d = Document(m)
    assert reactions(m)[2] == pytest.approx(10.0) and _carried(m, pl) == (10.0, 10.0)
    pieces = divide_frames(d, fr, 2)
    assert len(pieces) == 8 and sorted(pl.receivers) == sorted(pieces)
    assert reactions(m)[2] == pytest.approx(10.0) and _carried(m, pl) == (10.0, 10.0)  # (was 0 / 0)
    assert not m.validate()
    path = tmp_path / "divided.ssj.json"
    d.save(str(path))
    d2 = Document()
    d2.open(str(path))
    pl2 = d2.model.panel_loads[pl.name]
    assert sorted(pl2.receivers) == sorted(pieces) and reactions(d2.model)[2] == pytest.approx(10.0)
    assert d.undo() and sorted(d.model.panel_loads[pl.name].receivers) == sorted(fr)
    assert reactions(d.model)[2] == pytest.approx(10.0)
    assert d.redo() and reactions(d.model)[2] == pytest.approx(10.0)  # (was 0)


@core
def test_ed01_joined_receivers_leave_no_name_behind():
    m = model()
    a = panel(m, name="A")
    fr = []
    xs = [(2, 0), (2, 2), (0, 2), (0, 0)]
    for i, (x, y) in enumerate(xs):  # two sides in two pieces each, two in one
        end = xs[(i + 1) % 4]
        if i % 2 == 0:
            mid = ((x + end[0]) / 2, (y + end[1]) / 2, 3)
            fr += [m.add_frame((x, y, 3), mid, "B").name, m.add_frame(mid, (end[0], end[1], 3), "B").name]
        else:
            m.add_frame((x, y, 3), (*end, 3), "B")
    pl = m.add_area_panel("A", [PanelLoadCase("Q", 2.5, "Gravity")], distribution="one_way", span_dir=(1, 0, 0))
    pl.receivers = list(fr)
    for p in m.points.values():
        p.restraints = FIXED
    gone = C.join_frames(Document(m), fr)
    assert gone and not [n for n in pl.receivers if n not in m.frames]  # (2 names were left)
    assert reactions(m)[2] == pytest.approx(10.0) and not m.validate()


@core
def test_ed01_validate_names_a_panel_whose_beams_are_gone():
    """(An older file: the panel names beams the model no longer has.)"""
    m, fr, pl = _floor()
    pl.receivers = ["B1", "B2", "B98", "B99"]
    errs = [e for e in m.validate() if e.code == "UNKNOWN_FRAME"]
    assert len(errs) == 1 and pl.name in str(errs[0]) and "B98, B99" in str(errs[0])


@core
def test_ed01_moving_or_copying_along_its_line_takes_no_neighbour():
    """(The pieces are frames the edit made or changed - never one it left alone.)"""
    m = model()
    b1 = m.add_frame((0, 0, 3), (4, 0, 3), "B")
    b2 = m.add_frame((4, 0, 3), (8, 0, 3), "B")
    m.groups["G"] = Group("G", frames=[b1.name])
    d = Document(m)
    C.replicate_transform(d, [b1.name], [], [], C.linear_transforms(2.0, 0, 0, 1))  # (a copy over half of it)
    assert m.groups["G"].frames == [b1.name] and b2.name not in m.groups["G"].frames


# ------------------------------------------------------------------- ED02, ED06
def _walls(opposed, value_b=5.0):
    m = model()
    for n, x in (("A", 0), ("B", 2)):
        corners = [(x, 0, 0), (x + 2, 0, 0), (x + 2, 0, 2), (x, 0, 2)]
        if n == "B" and opposed:
            corners = corners[::-1]
        m.add_area(corners, "Slab", type="Wall", name=n)
        m.add_area_load(n, "Q", 5.0 if n == "A" else value_b, direction="Local 3")
    for q in m.points.values():
        q.restraints = FIXED
    return m


@core
@pytest.mark.parametrize("order", [["A", "B"], ["B", "A"]])
def test_ed02_walls_facing_opposite_ways_are_not_merged_into_one_pressure(order):
    m = _walls(opposed=True)
    assert reactions(m)[1] == pytest.approx(0.0)  # 20 kN one way, 20 kN the other
    kept, notes = S.merge_shells(Document(m), order)
    assert kept == [] and set(m.areas) == {"A", "B"}  # (was merged: Ry = 40 kN)
    assert notes and "faces the other way" in notes[0] and "B" in notes[0]
    assert reactions(m)[1] == pytest.approx(0.0)


@core
def test_ed02_the_same_pressure_in_the_world_merges_and_keeps_its_force():
    # walls facing the same way (Ry 40): merged as before
    m = _walls(opposed=False)
    assert reactions(m)[1] == pytest.approx(40.0)
    kept, _ = S.merge_shells(Document(m), ["A", "B"])
    assert kept == ["A"] and reactions(m)[1] == pytest.approx(40.0)
    # opposite faces with opposite signs: the same world force on both - merged, still 40
    m = _walls(opposed=True, value_b=-5.0)
    assert reactions(m)[1] == pytest.approx(40.0)
    kept, _ = S.merge_shells(Document(m), ["B", "A"])
    assert kept == ["A"] and reactions(m)[1] == pytest.approx(40.0)


@core
def test_ed06_panels_with_automatic_and_named_beams_merge_without_an_error():
    m = model()
    a, b = panel(m, name="A"), panel(m, x=2, name="B")
    fr = m.add_frame(a.points[0], a.points[1], "B")
    for s in (a, b):
        for rec in (None, [fr.name]):
            q = m.add_area_panel(s.name, [PanelLoadCase("Q", 2.5, "Gravity")], distribution="one_way",
                                 span_dir=(1, 0, 0))
            q.receivers = rec
    kept, notes = S.merge_shells(Document(m), ["B", "A"])  # (was: TypeError, None < tuple)
    assert kept == ["A"] and not notes
    recs = sorted((p.receivers is None, tuple(p.receivers or ())) for p in m.panel_loads.values())
    assert recs == [(False, (fr.name,)), (True, ())]


@core
@pytest.mark.parametrize("what", ["rotational_springs", "rotational_mass", "springs"])
def test_merge_keeps_a_joint_of_the_merged_edge_that_carries_a_support(what):
    """(Found with the audit's own probe: the joint in the middle of the merged edge was
    taken out of the shell with its rotational spring left on it - a support of nothing.)"""
    m = model()
    a = panel(m, name="A")
    panel(m, x=2, name="B")
    mid = a.points[1]  # (2, 0, 3): in the middle of the merged edge 0 .. 4
    setattr(m.points[mid], what, (20.0, 0.0, 0.0))
    plain = a.points[2]  # (2, 2, 3): nothing on it - goes
    kept, _ = S.merge_shells(Document(m), ["A", "B"])
    assert kept == ["A"] and mid in m.areas["A"].points  # (was: out of the outline)
    assert plain not in m.areas["A"].points and plain not in m.points


# ------------------------------------------------------------------- ED03 (commands)
@core
def test_ed03_replicate_takes_the_drawn_panel_with_its_beams():
    m, fr, pl = _floor(free=True)
    d = Document(m)
    assert reactions(m)[2] == pytest.approx(10.0)
    made = C.replicate_transform(d, fr, [], [], C.linear_transforms(10.0, 0, 0, 1), panels=[pl.name])
    assert len(m.frames) == 8 and len(m.panel_loads) == 2
    copy = next(p for n, p in m.panel_loads.items() if n != pl.name)
    assert copy.name in made and sorted(copy.receivers) == sorted(set(m.frames) - set(fr))
    assert min(c[0] for c in copy.points) == pytest.approx(10.0)
    assert reactions(m)[2] == pytest.approx(20.0)  # (was 10)
    assert d.undo() and len(d.model.panel_loads) == 1


@core
def test_ed03_replicate_to_stories_takes_the_drawn_panel_too():
    from structstudio.app.tools import replicate_to_stories
    m, fr, pl = _floor(free=True)
    pl.story = "L1"
    for f in fr:
        m.frames[f].story = "L1"
    d = Document(m)
    replicate_to_stories(d, fr, [], [], ["L2"], panels=[pl.name])
    copy = next(p for n, p in m.panel_loads.items() if n != pl.name)
    assert copy.story == "L2" and min(c[2] for c in copy.points) == pytest.approx(6.0)
    assert all(n in m.frames and m.points[m.frames[n].point_i].z == pytest.approx(6.0) for n in copy.receivers)
    assert reactions(m)[2] == pytest.approx(20.0)


# ------------------------------------------------------------------- ED04 (commands)
def _hinged():
    from structstudio.model.nonlinear import HingeProperty
    m = model()
    f = m.add_frame((0, 0, 3), (4, 0, 3), "B")
    m.add_hinge_property(HingeProperty("M3-Q", points=[(0, 80), (.05, 100), (.06, 30), (.20, 15)]))
    m.assign_hinge(f.name, "M3-Q", .1)
    return m, f


@core
def test_ed04_paste_brings_the_hinge_property_and_converts_its_units(tmp_path):
    src, f = _hinged()
    clip = C.copy_objects(src, [f.name], [], [])
    dst = Model("Target", "kN mm")
    d = Document(dst)
    C.paste_objects(d, clip, 10000.0, 0, 0)
    assert "M3-Q" in dst.hinge_properties and not dst.validate()  # (was: unknown hinge property)
    h = dst.hinge_properties["M3-Q"]
    assert h.points[1] == pytest.approx((0.05, 100000.0))  # (a rotation stays, 100 kN m = 100 000 kN mm)
    path = tmp_path / "t.ssj.json"
    d.save(str(path))
    d2 = Document()
    d2.open(str(path))
    assert not d2.model.validate() and "M3-Q" in d2.model.hinge_properties


@core
def test_ed04_a_hinge_of_the_same_name_but_different_asks_first():
    from structstudio.model.base import ModelError
    from structstudio.model.nonlinear import HingeProperty
    src, f = _hinged()
    clip = C.copy_objects(src, [f.name], [], [])
    dst = model()
    dst.add_hinge_property(HingeProperty("M3-Q", points=[(0, 50), (.05, 60)]))
    d = Document(dst)
    with pytest.raises(ModelError) as e:
        C.paste_objects(d, clip, 10.0, 0, 0)
    assert e.value.code == "DEFINITION_CONFLICT" and "hinge property 'M3-Q'" in str(e.value)
    assert not dst.frames  # (nothing pasted)
    C.paste_objects(d, clip, 10.0, 0, 0, on_conflict="rename")
    new = next(iter(dst.frames.values()))
    assert new.hinges[0].property == "M3-Q (2)" and dst.hinge_properties["M3-Q (2)"].points[1] == (.05, 100)
    assert dst.hinge_properties["M3-Q"].points[1] == (.05, 60) and not dst.validate()


# ------------------------------------------------------------------- ED08
@core
def test_ed08_trim_keeps_both_pieces_in_the_group(tmp_path):
    from structstudio.app import modify as M
    from structstudio.app.tools import Plane
    m = model()
    f = m.add_frame((0, 0, 3), (10, 0, 3), "B", name="Main")
    for x in (4, 6):
        m.add_frame((x, -1, 3), (x, 1, 3), "B")
    m.groups["Main Beams"] = Group("Main Beams", frames=[f.name])
    d = Document(m)
    M.trim_frame(d, f.name, Plane("plan", 3), (5, 0, 3))
    pieces = sorted(n for n, g in m.frames.items() if m.points[g.point_i].y == m.points[g.point_j].y == 0)
    assert len(pieces) == 2 and sorted(m.groups["Main Beams"].frames) == pieces  # (was: Main only)
    path = tmp_path / "g.ssj.json"
    d.save(str(path))
    d2 = Document()
    d2.open(str(path))
    assert sorted(d2.model.groups["Main Beams"].frames) == pieces
    assert d.undo() and d.model.groups["Main Beams"].frames == ["Main"]
    assert d.redo() and sorted(d.model.groups["Main Beams"].frames) == pieces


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
    w = MainWindow(Document(model()), QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.IniFormat))
    w.resize(1400, 900)
    w.show()
    app.processEvents()
    w.said = []
    yield w
    w.doc.dirty = False
    w.views.finalize()
    w.close()
    w.deleteLater()
    app.processEvents()


def _load(win, app, m):
    win.doc.set_imported(m)
    win.doc.dirty = False
    win.state.set_tool("select")
    win.state.clear_selection()
    app.processEvents()


def _menu(win, app, key, answer):
    """Trigger a menu command; ``answer(dialog)`` fills and closes each form it opens
    (message boxes: OK)."""
    from PySide6 import QtCore, QtWidgets
    seen = []
    timer = QtCore.QTimer()
    timer.setInterval(50)

    def act():
        d = app.activeModalWidget()
        if d is None:
            return
        seen.append(d.windowTitle())
        if len(seen) > 6:
            d.reject()
        elif isinstance(d, QtWidgets.QMessageBox):
            d.accept()
        else:
            answer(d)
    timer.timeout.connect(act)
    timer.start()
    try:
        win.menu_actions[key].trigger()
        app.processEvents()
    finally:
        timer.stop()
    return seen


@gui
def test_ed01_divide_frames_from_the_menu_keeps_the_load(win, app):
    m, fr, pl = _floor()
    _load(win, app, m)
    win.state.set_selection(fr)

    def two(d):
        d.n.setValue(2)
        d.accept()
    assert "Divide Frames" in _menu(win, app, "edit.divide_frames", two)
    m = win.doc.model
    assert len(m.frames) == 8 and all(n in m.frames for n in m.panel_loads[pl.name].receivers)
    assert reactions(m)[2] == pytest.approx(10.0)  # (was 0)


@gui
def test_ed03_array_from_the_form_copies_the_panel_selected_with_the_beams(win, app):
    m, fr, pl = _floor(free=True)
    _load(win, app, m)
    win.state.set_selection(fr)
    win.state.panels = {pl.name}
    win.state.selection_changed.emit()

    def linear(d):
        d.tabs.setCurrentIndex(0)
        d.pages[0].set_value("dx", 10.0)
        d.accept()
    _menu(win, app, "edit.replicate", linear)
    m = win.doc.model
    assert len(m.frames) == 8 and len(m.panel_loads) == 2
    assert reactions(m)[2] == pytest.approx(20.0)  # (was 10)


@gui
def test_ed04_copy_paste_between_models_from_the_menu(win, app):
    src, f = _hinged()
    _load(win, app, src)
    win.state.set_selection([f.name])
    win.menu_actions["edit.copy"].trigger()
    target = model()
    _load(win, app, target)
    win.menu_actions["edit.paste"].trigger()
    win.state.tool.click((10, 10, 3))
    app.processEvents()
    t = win.doc.model
    assert len(t.frames) == 1 and list(t.hinge_properties) == ["M3-Q"] and not t.validate()


@gui
def test_ed05_reverse_wall_turns_the_walls_only(win, app, monkeypatch):
    said = []
    monkeypatch.setattr(type(win), "_info", lambda self, text, *a, **k: said.append(text))
    m = model()
    fl = panel(m, name="Floor")
    wall = m.add_area([(2, 2, 3), (4, 2, 3), (4, 2, 5), (2, 2, 5)], "Slab", type="Wall", name="Wall")
    _load(win, app, m)
    before = {k: list(v.points) for k, v in win.doc.model.areas.items()}
    win.state.set_selection(areas=[wall.name, fl.name])
    win.menu_actions["edit.reverse_wall"].trigger()
    app.processEvents()
    after = {k: list(v.points) for k, v in win.doc.model.areas.items()}
    assert after["Floor"] == before["Floor"] and after["Wall"] == before["Wall"][::-1]  # (the floor turned too)
    assert "1 wall(s)" in said[-1] and "1 floor" in said[-1]
    # a floor alone: nothing turned, and why
    win.state.set_selection(areas=[fl.name])
    n = len(win.doc._undo)
    win.menu_actions["edit.reverse_wall"].trigger()
    assert len(win.doc._undo) == n and "no wall selected" in said[-1]
