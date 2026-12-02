"""Edit / View / References, audit of 2026-12-02 (round 3): what is seen is what is taken.

* ED07 Trim cut at a member made invisible in the window (a line the person did not see);
* ED09 Move with Stretch off took the end of a line spring along (2 m became 6.3 m) - now
  the spring keeps its place (said); Stretch on stretches it (said, with its length);
* V01 in a 3-D window with the 3D Cut a beam could be drawn from points of the part cut
  away (a snap to the extension of a beam across the cut);
* V03 in a plan: a click took a beam switched off in Display Options, a load panel of the
  story above, and a window a joint made invisible - and Delete deleted them;
* V06 / V07 Measure: 10 x 10 mm at 800 km read 128 mm²; no unit; an angle at a point on
  the vertex read 90 deg; an outline crossing itself unexplained;
* V08 Make Selected Objects Invisible did nothing to a design strip;
* V11 / R07 / R08 drawings hidden in a window: per window (Drawings in This Window hid a
  drawing in every window and changed the model), back on File > New, and Zoom to
  Reference to a drawing hidden there zoomed to an empty place;
* X02 Undo of a change of units on a locked model asked to unlock (and lost the history
  of the drawings when the answer was No);
* X03 Extruded view: a 3D Cut through the concrete of a column / slab beside its axis
  took the whole member away.

The window part runs in a child interpreter, as the other window tests."""
import os
import subprocess
import sys

import numpy as np
import pytest

from structstudio.app import modify as M
from structstudio.app.document import Document
from structstudio.app.templates import new_building

sys.path.insert(0, os.path.dirname(__file__))
from test_edit_review_e01_e13 import model  # noqa: E402

CHILD = os.environ.get("STRUCTSTUDIO_GUI_CHILD") == "1"
gui = pytest.mark.skipif(not CHILD, reason="runs in the child interpreter (test_gui_in_subprocess)")
core = pytest.mark.skipif(CHILD, reason="parent only")


def _building():
    return new_building(x_spacings=(6, 6), y_spacings=(5,), story_heights=(3.5, 3.5), grid_only=False)


# ------------------------------------------------------------------- without a window
@core
def test_ed09_move_keeps_or_stretches_a_line_spring_and_says_which():
    from structstudio.model.objects import LineSpring
    for stretch in (False, True):
        m = model()
        f = m.add_frame((0, 0, 3), (4, 0, 3), "B")
        q = m.add_point(0, 2, 3)
        m.line_springs["LS"] = LineSpring("LS", f.point_i, q.name, (0, 0, 100))
        d = Document(m)
        M.transform_in_place(d, [f.name], [], [], lambda p: p + np.array((6.0, 0, 0)), stretch=stretch)
        ls = m.line_springs["LS"]
        end = m.points[ls.point_i].xyz
        said = " ".join(t for _k, t in d.notes)
        if stretch:
            assert end == (6.0, 0.0, 3.0) and "Stretch on: line spring LS now 6.325 long" in said
        else:
            assert end == (0.0, 0.0, 3.0) and m.points[m.frames[f.name].point_i].xyz == (6.0, 0.0, 3.0)  # (was 6, 0)
            assert "Stretch off: line spring LS keep their place" in said


@core
def test_v06_v07_measure_far_from_the_origin_with_units_and_undefined_angles():
    from structstudio.app.commands import measure
    b = 8e8  # 800 km in mm
    sq = lambda x, s: [(x, x, 0), (x + s, x, 0), (x + s, x + s, 0), (x, x + s, 0)]  # noqa: E731
    assert measure(sq(b, 10), "area", (1.0, "mm")).startswith("Area = 100 mm²   Perimeter = 40 mm")  # (was 128)
    assert measure(sq(b, 100), "area", (1.0, "mm")).startswith("Area = 1e+04 mm²")  # (was 9984)
    assert measure([(0, 0, 0), (3, 0, 0)], "line", (1000.0, "mm")).startswith("Length = 3000 mm")
    assert "not defined" in measure([(0, 0, 0), (0, 0, 0), (1, 0, 0)], "angle")  # (was 90 deg)
    bow = measure([(0, 0, 0), (1, 1, 0), (1, 0, 0), (0, 1, 0)], "area")
    assert bow.startswith("Area = 0") and "crosses itself" in bow
    assert "crosses" not in measure(sq(0, 1), "area")


@core
def test_x02_undo_of_a_change_of_units_keeps_the_lock_the_results_and_the_history():
    from structstudio.api import analyze
    from structstudio.engine.kernel import SciPyKernel
    from structstudio.model import FIXED
    m = model()
    f = m.add_frame((0, 0, 3), (4, 0, 3), "B")
    m.points[f.point_i].restraints = FIXED
    m.add_point_load(f.point_j, "Q", force=(0.0, 0.0, -10.0))
    m.add_linear_static_case("Q")
    d = Document(m)
    d.set_results(analyze(m, cases=["Q"], kernel=SciPyKernel()))
    assert d.locked
    asked = []
    d.ask_unlock = lambda: asked.append(1) or False
    d.change_units("kN mm")
    assert d.locked and d.results is not None
    assert d.undo() and d.model.units.length == "m"  # (was: asked to unlock; No = nothing)
    assert not asked and d.locked and d.results is not None
    rz = d.results.base_reactions("Q")[2]
    assert rz == pytest.approx(10.0)
    assert d.redo() and d.model.units.length == "mm" and d.locked and not asked
    # a real edit still asks
    with pytest.raises(Exception):
        d.edit(lambda mm: mm.add_point(9, 9, 9))
    assert asked


@core
def test_x03_extruded_cut_through_the_concrete_keeps_the_member():
    from structstudio.app.view_limits import ViewLimits, hidden_sets
    m = _building()
    col = next(n for n, f in m.frames.items() if f.type == "Column"
               and m.points[f.point_i].x == 0 and m.points[f.point_i].y == 0)
    lim = ViewLimits(x=(0.05, 0.15))  # (inside the column, beside its axis at x 0)
    assert col in hidden_sets(m, lim)[0]  # axis view: nothing of it in the box
    assert col not in hidden_sets(m, lim, solid=True)[0]  # (was: gone in the extruded view too)
    slab = next(n for n, a in m.areas.items() if a.type == "Floor" and
                all(m.points[p].z == 3.5 for p in a.points))
    t = m.shell_sections[m.areas[slab].section].thickness
    lim = ViewLimits(z=(3.5 - 0.75 * t, 3.5 - 0.25 * t))  # (inside the slab, below its level)
    assert slab not in hidden_sets(m, lim, solid=True)[1]
    far = ViewLimits(x=(3.0, 3.1))  # (between the columns: no column reaches)
    assert col in hidden_sets(m, far, solid=True)[0]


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
    w = MainWindow(Document(_building()), QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.IniFormat))
    w.resize(1300, 850)
    w.show()
    app.processEvents()
    yield w
    w.doc.dirty = False
    w.views.finalize()
    w.close()
    w.deleteLater()
    app.processEvents()


def _plan(win, app, story="Story1"):
    vp = next(v for v in win.views.viewports if v.config.kind == "plan")
    win.views.set_active(vp)
    vp.set_view("plan", story=story)
    win.menu_actions["view.full"].trigger()
    app.processEvents()
    return vp


def _click(vp, app, xyz):
    from PySide6 import QtCore, QtTest
    x, y = vp._display(xyz)
    dpr = vp._dpr()
    p = QtCore.QPoint(round(x / dpr), round(vp.vtk_widget.height() - y / dpr))
    QtTest.QTest.mouseMove(vp.vtk_widget, p)
    QtTest.QTest.mouseClick(vp.vtk_widget, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, p)
    app.processEvents()


@gui
def test_ed07_trim_cuts_at_what_the_window_shows(win, app):
    win.doc.set_imported(model())
    m = win.doc.model
    m.add_frame((0, 0, 3), (10, 0, 3), "B", name="Target")
    m.add_frame((6, -1, 3), (6, 1, 3), "B", name="Visible6")
    m.add_frame((4, -1, 3), (4, 1, 3), "B", name="Hidden4")
    win.doc._emit("model")
    vp = _plan(win, app, "L1")
    win.state.set_selection(["Hidden4"])
    win.menu_actions["view.hide_selected"].trigger()
    win.menu_actions["tool.trim"].trigger()
    app.processEvents()
    _click(vp, app, (5, 0, 3))
    pieces = sorted((m.points[f.point_i].x, m.points[f.point_j].x) for f in m.frames.values()
                    if m.points[f.point_i].y == m.points[f.point_j].y == 0)
    assert pieces == [(6.0, 10.0)]  # (was [0, 4] and [6, 10]: cut at the invisible line)


@gui
def test_v01_nothing_is_snapped_in_the_part_cut_away(win, app):
    from structstudio.app.view_limits import ViewLimits
    m = win.doc.model
    p = m.add_point(11.13, 1.63, 5.1)
    q = m.add_point(10.55, 2.78, 4.05)
    p.mass = q.mass = (1.0, 1.0, 1.0)
    win.doc._emit("model")
    vp = next(v for v in win.views.viewports if v.config.kind == "3d")
    win.views.set_active(vp)
    win.menu_actions["view.full"].trigger()
    vp.set_view_limits(ViewLimits(x=(0.0, 6.0)))
    vp.flush()
    before = set(m.frames)
    win.state.set_tool("beam")
    for pt in (p.xyz, q.xyz):
        X, Y = vp._display(pt)
        hits = vp._snap_engine(round(X), round(Y)).find(X, Y)
        assert all(h.xyz[0] <= 6.0 + 1e-6 for h in hits), hits[:3]  # (was P19 / an extension at x 13.7)
        _click(vp, app, pt)
    assert set(m.frames) == before


@gui
def test_v03_a_click_in_a_plan_takes_only_what_it_shows(win, app):
    from structstudio.model.objects import PanelLoadCase
    m = win.doc.model
    sec = next(f.section for f in m.frames.values() if f.type == "Beam")
    b = m.add_frame((16, 1.71, 3.5), (24, 1.71, 3.5), sec, type="Beam", story="Story1")
    pl = m.add_panel_load([(15, 1, 7), (21, 1, 7), (21, 6, 7), (15, 6, 7)], loads=[PanelLoadCase("Live", 2)],
                          story="Story2")
    j = m.add_point(2.127, 2.223, 3.5)
    win.doc._emit("model")
    vp = _plan(win, app)
    vp.zoom_to([[0, 0, 3.5], [24, 7, 3.5]], margin=0.2)
    o = vp.display_options
    o.beams = False
    o.load_panels = True  # (the panel is on Story2: not this plan's)
    vp.set_display_options(o)
    app.processEvents()
    x, y = vp._display((20, 1.71, 3.5))
    assert vp.pick(round(x), round(y)) != ("frame", b.name)  # (was B15: then Delete deleted it)
    x, y = vp._display((18, 3, 3.5))
    assert vp.pick(round(x), round(y)) != ("panel", pl.name)  # (was PL1 of Story2)
    win.state.set_selection([], [], [j.name])
    win.menu_actions["view.hide_selected"].trigger()
    X, Y = vp._display(j.xyz)
    vp._window_select((X - 4, Y - 4), (X + 4, Y + 4), False)
    assert j.name not in win.state.points  # (was taken back while invisible)
    # beams shown again: taken
    o.beams = True
    vp.set_display_options(o)
    x, y = vp._display((20, 1.71, 3.5))
    assert vp.pick(round(x), round(y)) == ("frame", b.name)


@gui
def test_v08_a_design_strip_made_invisible_shown_only_inverted_and_back(win, app):
    m = win.doc.model
    s = m.add_design_strip([(1, 1, 3.5), (5, 1, 3.5)], widths=(1, 1), name="ST1", story="Story1")
    s2 = m.add_design_strip([(1, 3, 3.5), (5, 3, 3.5)], widths=(1, 1), name="ST2", story="Story1")
    win.doc._emit("design")
    vp = _plan(win, app)
    o = vp.display_options
    o.design_strips = True
    vp.set_display_options(o)
    win.state.add_strips([s.name])
    win.menu_actions["view.hide_selected"].trigger()
    assert [x.name for x in vp.visible_strips()] == [s2.name] and vp.hidden_button.isVisible()  # (was both)
    vp.restore_previous_visibility()
    assert sorted(x.name for x in vp.visible_strips()) == [s.name, s2.name]
    win.state.add_strips([s.name])
    vp.show_selected_only()
    assert [x.name for x in vp.visible_strips()] == [s.name]
    vp.show_all_objects()
    assert len(vp.visible_strips()) == 2 and not vp.hidden_button.isVisible()


@gui
def test_r07_r08_v11_drawings_hidden_in_one_window(win, app, tmp_path, monkeypatch):
    import test_references as fx
    from structstudio.app import cadref
    fn = tmp_path / "p.dxf"
    fn.write_text(fx.dxf(fx.line(0, 0, 5000, 0), insunits=4), encoding="ascii")
    d = win.doc
    n = cadref.add_reference(d, str(fn), stories=["Story1", "Story2"], origin=(123, 34))
    said = []
    monkeypatch.setattr(type(win), "_info", lambda self, text, *a, **k: said.append(text))
    vp = _plan(win, app)
    other = next(v for v in win.views.viewports if v is not vp)
    other.set_view("plan", story="Story2")
    # R07: hidden here only
    win.set_drawings_here({n: False}, vp)
    assert not vp.shown_references() and [r.name for r, *_ in other.shown_references()] == [n]
    assert d.model.references[n].visible  # (was: the model changed, hidden in every window)
    # R08: zoom to it from this window: shown again here, said, and the camera on it
    win.reference_zoom(n, window=vp)
    assert [r.name for r, *_ in vp.shown_references()] == [n] and "shown again here" in said[-1]
    vp.set_references_hidden(True)
    win.reference_zoom(n, window=vp)
    assert not vp.references_hidden and [r.name for r, *_ in vp.shown_references()] == [n]
    # V11: hidden in a window - a new model starts with its drawings shown
    win.set_drawings_here({n: False}, vp)
    vp.set_references_hidden(True)
    win.views.reset_views()
    assert not vp.references_hidden and not vp.refs_off
