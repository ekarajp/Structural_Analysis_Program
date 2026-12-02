"""Edit / View / References menus checked together (2026-12-02), after the 3D Cut, the
view defaults and the reference forms were added:

* 3D Cut and selection: a member is picked, window-selected, line-selected and taken by
  Select All by the part of it that is seen - not by the part cut away; joints outside the
  box (or made invisible) are not picked in a 3-D window; a member that only touches a cut
  face from outside is not drawn as a sliver;
* a model read into the open document clears the window's cut and its invisible objects
  (they named objects of the model before);
* the visibility commands say what they did, and a window with invisible objects shows a
  "Hidden n" button (click: Show All Objects); Invert Visibility with nothing invisible no
  longer empties the window;
* Delete with nothing selected says so; Set Plan / Set Elevation say why no form opens;
* the View menu: one "Set 3D View"; the tooltips name the keys the commands have.

The window part runs in a child interpreter, as the other window tests."""
import os
import subprocess
import sys

import pytest

from structstudio.app.document import Document
from structstudio.app.templates import new_building
from structstudio.app.view_limits import ViewLimits, hidden_sets

CHILD = os.environ.get("STRUCTSTUDIO_GUI_CHILD") == "1"
gui = pytest.mark.skipif(not CHILD, reason="runs in the child interpreter (test_gui_in_subprocess)")
core = pytest.mark.skipif(CHILD, reason="parent only")


def _doc(grid_only=False):  # X 0, 6, 12 - Y 0, 5 - Z 0, 3.5, 7
    return Document(new_building(x_spacings=(6, 6), y_spacings=(5,), story_heights=(3.5, 3.5), grid_only=grid_only))


def _x(m, f):
    return m.points[f.point_i].x, m.points[f.point_j].x


# ------------------------------------------------------------------- without a window
@core
def test_the_box_clips_a_segment_and_a_polygon():
    from structstudio.app.view_limits import CutClip
    c = CutClip(ViewLimits(x=(None, 9.0), z=(1.0, None)), 1e-6)
    assert c.inside((9.0, 0.0, 1.0)) and not c.inside((9.1, 0.0, 2.0)) and not c.inside((3.0, 0.0, 0.5))
    a, b = c.seg((6.0, 0.0, 3.5), (12.0, 0.0, 3.5))  # a beam across X 9: the part 6 .. 9
    assert a == pytest.approx((6.0, 0.0, 3.5)) and b == pytest.approx((9.0, 0.0, 3.5))
    a, b = c.seg((0.0, 0.0, 0.0), (0.0, 0.0, 3.5))  # a column across Z 1: the part above
    assert a == pytest.approx((0.0, 0.0, 1.0)) and b == pytest.approx((0.0, 0.0, 3.5))
    assert c.seg((10.0, 0.0, 3.5), (12.0, 0.0, 3.5)) is None  # (all of it cut away)
    poly = c.poly([(6.0, 0.0, 3.5), (12.0, 0.0, 3.5), (12.0, 5.0, 3.5), (6.0, 5.0, 3.5)])
    assert sorted(round(p[0], 6) for p in poly) == [6.0, 6.0, 9.0, 9.0]
    assert c.poly([(10.0, 0.0, 3.5), (12.0, 0.0, 3.5), (12.0, 5.0, 3.5), (10.0, 5.0, 3.5)]) is None


@core
def test_a_member_touching_the_cut_from_outside_is_left_out():
    """Cut at X 6: the beams 6 .. 12 only touch the plane - cut there, they were a face of
    no thickness (drawn, picked).  The columns ON the plane stay."""
    m = _doc().model
    hf, ha, _ = hidden_sets(m, ViewLimits(x=(None, 6.0)))
    beyond = {n for n, f in m.frames.items() if min(_x(m, f)) >= 6.0 and max(_x(m, f)) > 6.0}
    on_plane = {n for n, f in m.frames.items() if _x(m, f) == (6.0, 6.0)}
    assert beyond and beyond <= hf and on_plane and not on_plane & hf
    across = {n for n, f in m.frames.items() if min(_x(m, f)) < 6.0}
    assert not across & hf
    slabs_beyond = {n for n, a in m.areas.items() if min(m.points[p].x for p in a.points) >= 6.0}
    assert slabs_beyond and slabs_beyond <= ha
    # the lower side the same way
    hf2, _, _ = hidden_sets(m, ViewLimits(x=(6.0, None)))
    before = {n for n, f in m.frames.items() if max(_x(m, f)) <= 6.0 and min(_x(m, f)) < 6.0}
    assert before and before <= hf2 and not on_plane & hf2


@core
def test_delete_with_nothing_selected_says_so():
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app_ = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # (held while the test runs)
    from structstudio.app.state import ViewState
    doc = _doc()
    st = ViewState(doc)
    said = []
    st.status.connect(said.append)
    n_undo = len(doc._undo)
    assert st.delete_selected() == 0
    assert said and "Nothing selected" in said[-1] and "Deleted 0" not in said[-1]
    assert len(doc._undo) == n_undo  # (no empty step to undo)
    assert app_ is not None


@core
def test_auto_strips_with_nothing_to_do_says_why_once():
    """(The form's headline is "No strip was made": the check under it said the same again.)"""
    from structstudio.app.strip_commands import auto_strips
    doc = _doc(grid_only=True)
    rep = auto_strips(doc, [])
    assert rep.warnings == ["No story of this model was chosen"] and not rep.made
    rep = auto_strips(doc, ["Story1"])  # (no slab there: the layout says so itself)
    assert rep.warnings and "No strip was made" not in rep.warnings and "no floor slab" in rep.warnings[0]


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


def _window(app, tmp_path, doc):
    from PySide6 import QtCore
    from structstudio.app.mainwindow import MainWindow
    w = MainWindow(doc, QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.IniFormat))
    w.resize(1500, 950)
    w.show()
    app.processEvents()
    return w


def _close(app, w):
    w.doc.dirty = False
    w.views.finalize()
    w.close()
    w.deleteLater()
    app.processEvents()


@pytest.fixture
def win(app, tmp_path):
    w = _window(app, tmp_path, _doc())
    w.said = []
    w.state.status.connect(w.said.append)
    yield w
    _close(app, w)


def _vp3d(win, app):
    vp = next(v for v in win.views.viewports if v.config.kind == "3d")
    vp.activate()
    vp.render()
    app.processEvents()
    return vp


def _cut(win, vp, app, **lim):
    if not vp.cut_on():
        win.act_cutbox.trigger()
    vp.set_view_limits(ViewLimits(**lim))
    vp.render()
    app.processEvents()


def _mid(vp, a, b, t=0.5):
    p = tuple(a[k] + t * (b[k] - a[k]) for k in range(3))
    return vp._display(p)


def _beam_across(m, x0=6.0, x1=12.0, y=0.0, z=7.0):
    for n, f in m.frames.items():
        a, b = m.points[f.point_i], m.points[f.point_j]
        if sorted((a.x, b.x)) == [x0, x1] and a.y == b.y == y and a.z == b.z == z:
            return n, a.xyz, b.xyz
    raise AssertionError("no such beam")


@gui
def test_a_member_across_the_cut_is_picked_by_the_part_that_is_seen(win, app):
    vp, m = _vp3d(win, app), win.doc.model
    name, a, b = _beam_across(m)  # the roof beam X 6 .. 12 on Y 0
    lo, hi = (a, b) if a[0] < b[0] else (b, a)
    _cut(win, vp, app, x=(None, 9.0))
    seen, gone = _mid(vp, lo, hi, 0.25), _mid(vp, lo, hi, 0.85)  # X 7.5 (seen), X 11.1 (cut away)
    assert vp.pick(*seen) == ("frame", name)
    hit = vp.pick(*gone)
    assert hit != ("frame", name), "picked where the beam is cut away"
    assert ("frame", name) in vp.pick_all(*seen) and ("frame", name) not in vp.pick_all(*gone)
    # the joint at X 12 is outside the box: not picked there (nor the slab cut away there)
    far = next(n for n, p in m.points.items() if p.xyz == hi)
    assert vp.pick(*vp._display(hi)) != ("point", far)
    assert far in vp.hidden_now()[2]
    # the 3D Cut off: all of it again
    vp.set_cut(False)
    vp.render()
    assert vp.pick(*_mid(vp, lo, hi, 0.85)) == ("frame", name)
    assert vp.pick(*vp._display(hi)) == ("point", far)


@gui
def test_window_crossing_and_line_selection_take_the_part_that_is_seen(win, app):
    vp, m, st = _vp3d(win, app), win.doc.model, win.state
    name, a, b = _beam_across(m)
    lo, hi = (a, b) if a[0] < b[0] else (b, a)
    _cut(win, vp, app, x=(None, 9.0))
    gx, gy = _mid(vp, lo, hi, 0.85)  # on the part cut away
    st.clear_selection()
    vp._window_select((gx - 6, gy - 6), (gx + 6, gy + 6), add=False, crossing=True)
    assert name not in st.frames, "a crossing window over the part cut away took the beam"
    st.clear_selection()
    vp._line_select((gx, gy - 12), (gx, gy + 12), add=False)
    assert name not in st.frames
    sx, sy = _mid(vp, lo, hi, 0.25)  # on the part that is seen
    st.clear_selection()
    vp._window_select((sx - 6, sy - 6), (sx + 6, sy + 6), add=False, crossing=True)
    assert name in st.frames
    st.clear_selection()
    vp._line_select((sx, sy - 12), (sx, sy + 12), add=False)
    assert name in st.frames
    # a window around all of the seen part takes the beam (its far end is cut away: the
    # whole beam never fits such a window)
    p0, p1 = vp._display(lo), vp._display((9.0, lo[1], lo[2]))
    x0, x1 = min(p0[0], p1[0]) - 5, max(p0[0], p1[0]) + 5
    y0, y1 = min(p0[1], p1[1]) - 5, max(p0[1], p1[1]) + 5
    st.clear_selection()
    vp._window_select((x0, y0), (x1, y1), add=False, crossing=False)
    assert name in st.frames
    # the joints outside the box are not taken by a window over everything
    st.clear_selection()
    vp._window_select((-10, -10), (vp.width() * 3, vp.height() * 3), add=False, crossing=True)
    assert st.points and all(m.points[p].x <= 9.0 for p in st.points)
    assert all(min(_x(m, m.frames[f])) <= 9.0 for f in st.frames)


@gui
def test_select_all_leaves_what_is_not_seen(win, app):
    vp, m, st = _vp3d(win, app), win.doc.model, win.state
    _cut(win, vp, app, x=(None, 9.0))
    st.clear_selection()
    vp.select_all()
    assert st.frames and all(min(_x(m, m.frames[f])) <= 9.0 for f in st.frames)
    assert all(m.points[p].x <= 9.0 for p in st.points)
    assert all(min(m.points[p].x for p in m.areas[a].points) <= 9.0 for a in st.areas)
    gone = {n for n, f in m.frames.items() if min(_x(m, f)) > 9.0}
    assert gone and not gone & st.frames
    # made invisible (no cut): not taken either
    vp.set_cut(False)
    one = sorted(m.frames)[0]
    st.set_selection([one], [], [])
    vp.make_selected_invisible()
    vp.select_all()
    assert one not in st.frames and len(st.frames) == len(m.frames) - 1
    # nothing hidden: everything, as before
    vp.show_all_objects()
    vp.select_all()
    assert st.frames == set(m.frames) and st.points == set(m.points) and st.areas == set(m.areas)


@gui
def test_joints_made_invisible_are_not_picked_or_snapped_to(win, app):
    from structstudio.app.viewport import view_snap_objects
    vp, m, st = _vp3d(win, app), win.doc.model, win.state
    top = [n for n, f in m.frames.items() if m.points[f.point_i].z == m.points[f.point_j].z == 7.0]
    st.set_selection(top, list(m.areas), [])
    vp.show_selected_only()  # the roof beams and the slabs: the joints below are invisible
    vp.render()
    low = next(n for n, p in m.points.items() if p.z == 0.0)
    assert low in vp.hidden[2]
    assert vp.pick(*vp._display(m.points[low].xyz)) != ("point", low)
    st.clear_selection()
    vp._window_select((-10, -10), (vp.width() * 3, vp.height() * 3), add=False, crossing=True)
    assert low not in st.points and st.points
    fr, _ar, pt = view_snap_objects(vp)
    assert pt is not None and low not in pt and fr == set(top)


@gui
def test_the_visibility_commands_say_what_they_did(win, app):
    vp, m, st = _vp3d(win, app), win.doc.model, win.state
    b = vp.hidden_button
    assert not b.isVisible() and vp.hidden_count() == 0
    # nothing selected / nothing invisible: a message, and the window left as it is
    for cmd, word in ((vp.make_selected_invisible, "nothing selected"), (vp.show_selected_only, "nothing selected"),
                      (vp.invert_visibility, "nothing is invisible"),
                      (vp.restore_previous_visibility, "no earlier visibility"),
                      (vp.show_all_objects, "nothing was made invisible")):
        win.said.clear()
        cmd()
        assert win.said and word in win.said[-1], (cmd.__name__, win.said)
        assert not any(vp.hidden) and not b.isVisible()
    # two columns made invisible
    cols = sorted(n for n, f in m.frames.items() if f.type == "Column")[:2]
    st.set_selection(cols, [], [])
    win.said.clear()
    win.menu_actions["view.hide_selected"].trigger()  # View > Make Selected Objects Invisible
    app.processEvents()
    assert vp.hidden[0] == set(cols) and b.isVisible() and b.text() == "Hidden 2"
    assert "2 object(s) invisible" in win.said[-1] and "Show All Objects" in b.toolTip()
    # inverted: only the two columns - with their joints (they were lost before: no joint to pick)
    win.said.clear()
    vp.invert_visibility()
    assert set(m.frames) - vp.hidden[0] == set(cols)
    ends = {p for n in cols for p in (m.frames[n].point_i, m.frames[n].point_j)}
    assert not ends & vp.hidden[2]
    assert b.text() == f"Hidden {len(m.frames) - 2 + len(m.areas)}" and "inverted" in win.said[-1]
    # invisible objects deleted, and brought back by Undo: the number follows the model
    vp.restore_previous_visibility()
    assert b.text() == "Hidden 2"
    from structstudio.app.tools import delete_objects
    delete_objects(win.doc, {cols[0]}, set(), set())
    app.processEvents()
    assert b.text() == "Hidden 1"
    win.doc.undo()
    app.processEvents()
    assert b.text() == "Hidden 2" and vp.hidden[0] == set(cols)
    vp.invert_visibility()
    # back one step, then the button shows everything
    vp.restore_previous_visibility()
    assert vp.hidden[0] == set(cols) and b.text() == "Hidden 2"
    win.said.clear()
    b.click()
    app.processEvents()
    assert not any(vp.hidden) and not b.isVisible() and "All objects are shown" in win.said[-1]
    # File > New in the same program: the button goes with the invisible objects
    st.set_selection(cols, [], [])
    vp.make_selected_invisible()
    assert b.isVisible()
    win.views.reset_views()
    assert not b.isVisible() and not any(vp.hidden)


@gui
def test_a_model_read_in_clears_the_cut_and_the_invisible_objects(win, app):
    vp, m, st = _vp3d(win, app), win.doc.model, win.state
    _cut(win, vp, app, x=(None, 9.0))
    st.set_selection(sorted(m.frames)[:3], [], [])
    vp.make_selected_invisible()
    assert vp.cut_on() and any(vp.hidden) and vp.hidden_button.isVisible()
    other = new_building(x_spacings=(4, 4, 4, 4), y_spacings=(4, 4), story_heights=(3.0,), grid_only=False)
    win.doc.set_imported(other)  # (File > Import: another model in the same window)
    app.processEvents()
    assert not any(vp.hidden) and not vp.hidden_button.isVisible()
    assert not vp.cut_on() and vp.config.limits is None
    assert not win.act_cutbox.isChecked() and not vp.limits_button.isVisible()
    vp.render()
    vp.select_all()
    assert st.frames == set(win.doc.model.frames)


def _labels(vp):
    import vtk
    out = {}
    props = vp.renderer.GetViewProps()
    props.InitTraversal()
    for _ in range(props.GetNumberOfItems()):
        a = props.GetNextProp()
        mp = a.GetMapper() if isinstance(a, vtk.vtkActor2D) else None
        if isinstance(mp, vtk.vtkLabelPlacementMapper) and a.GetVisibility():
            poly = mp.GetInputAlgorithm(0, 0).GetInputDataObject(0, 0)
            arr = poly.GetPointData().GetAbstractArray("labels")
            for i in range(poly.GetNumberOfPoints()):
                out[arr.GetValue(i)] = tuple(round(v, 6) for v in poly.GetPoint(i))
    return out


@gui
def test_no_label_stands_in_the_part_cut_away(win, app):
    """Object Labels with a 3D Cut: the name of a member across the cut stood at the middle
    of the whole member - out in the part cut away, with those of the levels and of the
    members that are gone.  Now at the middle of the part that is seen; nothing outside."""
    vp, m = _vp3d(win, app), win.doc.model
    win.menu_actions["view.labels"].trigger()
    app.processEvents()
    vp.render()
    before = _labels(vp)
    name, a, b = _beam_across(m, z=3.5)  # X 6 .. 12 on Y 0, the first floor
    assert before[name] == pytest.approx((9.0, 0.0, 3.5))
    _cut(win, vp, app, x=(None, 7.5), z=(None, 5.0))
    vp.render()
    now = _labels(vp)
    assert now and all(p[0] <= 7.5 + 1e-6 and p[2] <= 5.0 + 1e-6 for p in now.values()), now
    assert now[name] == pytest.approx((6.75, 0.0, 3.5))  # the middle of X 6 .. 7.5
    col = next(n for n, f in m.frames.items() if f.type == "Column"
               and sorted((m.points[f.point_i].z, m.points[f.point_j].z)) == [3.5, 7.0]
               and m.points[f.point_i].x == 0.0 and m.points[f.point_i].y == 0.0)
    assert now[col] == pytest.approx((0.0, 0.0, 4.25))  # (seen from Z 3.5 to 5)
    gone = {n for n, f in m.frames.items() if min(_x(m, f)) > 7.5}
    assert gone and not gone & set(now)
    # the cut off: every label where it was; on again: cut again
    vp.set_cut(False)
    vp.render()
    assert _labels(vp) == before
    vp.set_cut(True)
    vp.render()
    assert _labels(vp) == now


def _items(menu_, path=""):
    for a in menu_.actions():
        if a.isSeparator():
            continue
        if a.menu() is not None:
            yield from _items(a.menu(), path + a.text().replace("&", "") + " > ")
        else:
            yield path + a.text().replace("&", ""), a


def _menu(win, name):
    return next(a.menu() for a in win.menuBar().actions() if a.text().replace("&", "") == name)


@gui
def test_the_view_menu_and_the_keys_in_the_tooltips(win, app):
    view = dict(_items(_menu(win, "View")))
    assert "Set 3D View" in view and "Set 3D View..." not in view and "Set Default 3D View" not in view
    assert view["Set 3D View"].shortcut().toString() == "Ctrl+Shift+F3"
    vp = next(v for v in win.views.viewports if v.config.kind == "plan")
    vp.activate()
    view["Set 3D View"].trigger()
    app.processEvents()
    assert win.viewport.config.kind == "3d"
    # every command of the three menus with a key: a tooltip that names a key names that one
    import re
    wrong = []
    for name in ("Edit", "View", "References"):
        for label, a in _items(_menu(win, name)):
            key, tip = a.shortcut().toString(), a.toolTip()
            named = re.findall(r"\((F\d+|Ctrl\+[A-Za-z0-9+]+|Shift\+[A-Za-z0-9+]+|Alt\+[A-Za-z0-9+]+)[,)]", tip)
            if key and named and key not in named:
                wrong.append((label, key, tip))
    assert not wrong, wrong
    # no other program is named in the three menus
    for name in ("Edit", "View", "References"):
        for label, a in _items(_menu(win, name)):
            text = (label + " " + a.toolTip() + " " + a.statusTip()).lower()
            assert not any(w in text for w in ("etabs", "autocad", "archicad", "revit", "csi ")), label


@gui
def test_set_plan_and_elevation_say_why_no_form_opens(app, tmp_path, monkeypatch):
    from structstudio.app import menu_commands
    from structstudio.model.model import Model
    w = _window(app, tmp_path, Document(Model()))
    try:
        said, asked = [], []
        monkeypatch.setattr(type(w), "_info", lambda self, text, *a, **k: said.append(text))
        monkeypatch.setattr(menu_commands, "ask", lambda *a, **k: asked.append(a) or None)
        if not w.doc.model.stories:
            w.view_set_plan()
            assert said and "No stories" in said[-1] and not asked
        said.clear()
        if not [g for g in w.doc.model.grid_lines]:
            w.view_set_elevation()
            assert said and "No grid lines" in said[-1] and not asked
    finally:
        _close(app, w)


@gui
def test_commands_that_did_nothing_to_see_say_so(win, app, monkeypatch):
    said = []
    monkeypatch.setattr(type(win), "_info", lambda self, text, *a, **k: said.append(text))
    win.menu_actions["view.refresh_view"].trigger()
    assert said and "All windows drawn again" in said[-1]
    # joints on grid lines already: not "Added 0 grid line(s)"
    m = win.doc.model
    win.state.set_selection([], [], sorted(m.points)[:3])
    n = len(m.grid_lines)
    win.edit_grid_at_joints()
    assert len(win.doc.model.grid_lines) == n and "on grid lines already" in said[-1] and "Added 0" not in said[-1]


@gui
def test_set_elevation_starts_at_the_grid_line_of_the_window(win, app, monkeypatch):
    from structstudio.app import menu_commands
    asked = []
    monkeypatch.setattr(menu_commands, "ask", lambda parent, title, fields, *a, **k: asked.append(fields) or None)
    m = win.doc.model
    lines = [g.name for g in m.grid_lines if g.direction in ("X", "Y")]
    last = lines[-1]
    win.viewport.set_view("yz" if next(g for g in m.grid_lines if g.name == last).direction == "X" else "xz", grid=last)
    app.processEvents()
    win.view_set_elevation()
    assert asked and asked[-1][0][2].startswith(last + " "), asked[-1][0][2]


@gui
def test_reference_messages_name_what_the_forms_show(win, app, tmp_path, monkeypatch):
    import inspect
    from structstudio.app import ref_ui
    src = inspect.getsource(ref_ui)
    assert "tick Visible" not in src and "Manage > Stories" not in src
    assert "tick Shown (References > Manage References)" in src
    assert "References > Edit Reference" in src
