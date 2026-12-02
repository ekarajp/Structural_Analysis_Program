"""View > Set Building View Limits (2026-11-30): a 3-D window shows the part of the
building inside X / Y / Z limits - cut away at them (the members across are cut by the
drawing's clipping planes), or whole members inside only.  The model is not changed.
The window part runs in a child interpreter, as the other window tests."""
import os
import subprocess
import sys

import pytest

from structstudio.app.document import Document
from structstudio.app.templates import new_building
from structstudio.app.view_limits import ViewLimits, clipping_planes, hidden_sets

CHILD = os.environ.get("STRUCTSTUDIO_GUI_CHILD") == "1"
gui = pytest.mark.skipif(not CHILD, reason="runs in the child interpreter (test_gui_in_subprocess)")
core = pytest.mark.skipif(CHILD, reason="parent only")


def _doc():  # X 0, 6, 12 - Y 0, 5 - Z 0, 3.5, 7
    return Document(new_building(x_spacings=(6, 6), y_spacings=(5,), story_heights=(3.5, 3.5), grid_only=False))


def _cols(m, names):
    return {n for n in names if m.frames[n].type == "Column"}


@core
def test_what_the_limits_leave_out():
    m = _doc().model
    assert hidden_sets(m, None) == (set(), set(), set())
    # whole members: those wholly in X 0..6 (the columns on X 0 and 6, the beams between them)
    hf, ha, hp = hidden_sets(m, ViewLimits(x=(0.0, 6.0), cut=False))
    shown = set(m.frames) - hf
    xs = {(m.points[m.frames[n].point_i].x, m.points[m.frames[n].point_j].x) for n in shown}
    assert xs and all(0.0 <= a <= 6.0 and 0.0 <= b <= 6.0 for a, b in xs)
    assert any(m.points[m.frames[n].point_i].x == 12.0 for n in hf)
    assert all(m.points[p].x > 6.0 for p in hp)
    # cut away: the members across X 3 are kept (to be cut), only those wholly beyond go
    hf2, _, _ = hidden_sets(m, ViewLimits(x=(None, 3.0)))
    across = [n for n, f in m.frames.items() if m.points[f.point_i].x != m.points[f.point_j].x
              and min(m.points[f.point_i].x, m.points[f.point_j].x) < 3.0]
    assert across and not set(across) & hf2
    assert all(min(m.points[m.frames[n].point_i].x, m.points[m.frames[n].point_j].x) > 3.0 for n in hf2)
    # Z by stories: the first story only (0 .. 3.5): its columns, not those above
    hf3, _, _ = hidden_sets(m, ViewLimits(z=(0.0, 3.5), cut=False))
    upper = {n for n in _cols(m, m.frames) if m.points[m.frames[n].point_j].z > 3.6}
    assert upper and upper <= hf3 and not (_cols(m, m.frames) - upper) & hf3
    # turned off: nothing left out, the limits kept
    off = ViewLimits(x=(0.0, 6.0), on=False)
    assert hidden_sets(m, off) == (set(), set(), set()) and off.any() and not off.active()


@core
def test_the_planes_and_the_saved_form():
    assert clipping_planes(ViewLimits(x=(0.0, 6.0), cut=False)) is None  # (whole members: nothing cut)
    pl = clipping_planes(ViewLimits(x=(0.0, 6.0), z=(None, 3.5)))
    assert pl.GetNumberOfItems() == 3
    normals = sorted(tuple(pl.GetItem(i).GetNormal()) for i in range(3))
    assert normals == [(-1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0)]
    lim = ViewLimits(x=(1.0, None), cut=False)
    again = ViewLimits.from_dict(lim.to_dict())
    assert again == lim and ViewLimits.from_dict(None) is None
    assert lim.scaled(1000.0).x == (1000.0, None)
    assert lim.text(1000.0, "mm") == "X 1000.. mm (whole members inside)"


@core
def test_the_cut_faces_are_solid():
    """Cut away through the extruded members and slabs: each section filled (not a hollow
    shell) - a column cut across shows its 0.4 x 0.4 section, a slab cut along X its
    thickness x its width - with the outline, and a hair to the kept side of the plane."""
    import numpy as np
    from vtkmodules.util import numpy_support as ns
    from structstudio.app import vtk_lite as vtk
    from structstudio.app.extrude import area_solids, frame_solids
    from structstudio.app.view_limits import cut_faces, plane_list

    def area(pd):
        mp = vtk.vtkMassProperties()
        tri = vtk.vtkTriangleFilter()
        tri.SetInputData(pd)
        mp.SetInputConnection(tri.GetOutputPort())
        mp.Update()
        return mp.GetSurfaceArea()
    m = _doc().model
    cols = [n for n, f in m.frames.items() if f.type == "Column"]
    solid, _ = frame_solids(m, cols)
    polys, lines = cut_faces(solid, plane_list(ViewLimits(z=(None, 2.0))), 1e-5)
    n_cols = len([n for n in cols if m.points[m.frames[n].point_i].z < 2.0 < m.points[m.frames[n].point_j].z])
    assert n_cols == 6 and area(polys) == pytest.approx(n_cols * 0.4 * 0.4, rel=1e-6)
    assert lines.GetNumberOfCells() == n_cols * 4  # (the outline of each section)
    z = ns.vtk_to_numpy(polys.GetPoints().GetData())[:, 2]
    assert np.allclose(z, 2.0 - 1e-5)  # (just on the kept side: the plane does not take it away)
    slabs = area_solids(m, [a for a in m.areas.values() if a.type == "Floor"])
    polys, _ = cut_faces(slabs, plane_list(ViewLimits(x=(3.0, None))), 1e-5)
    n_slabs = len([a for a in m.areas.values() if a.type == "Floor"
                   and min(m.points[p].x for p in a.points) < 3.0 < max(m.points[p].x for p in a.points)])
    assert n_slabs and area(polys) == pytest.approx(n_slabs * 0.15 * 5.0, rel=1e-6)
    assert cut_faces(solid, [], 1e-5) == (None, None)


@core
def test_a_hollow_section_is_cut_hollow_and_an_opening_stays_open():
    """The cut face is the real section: the void of a box / pipe (steel or concrete) and of
    an opening in a slab is left open - its area is that of the section, not of its outline."""
    import numpy as np
    from structstudio.app import vtk_lite as vtk
    from structstudio.app.extrude import area_solids, frame_solids, section_profile
    from structstudio.app.view_limits import cut_faces, plane_list
    from structstudio.model.properties import FrameSection

    def area(pd):
        mp = vtk.vtkMassProperties()
        tri = vtk.vtkTriangleFilter()
        tri.SetInputData(pd)
        mp.SetInputConnection(tri.GetOutputPort())
        mp.Update()
        return mp.GetSurfaceArea()

    def shoelace(pc):
        x, y = pc[:, 0], pc[:, 1]
        return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    m = _doc().model
    col = next(n for n, f in m.frames.items() if f.type == "Column" and m.points[f.point_i].z == 0.0)
    mat = m.frame_sections[m.frames[col].section].material
    for sec, real in ((FrameSection("BOX", mat, shape="Box", t3=0.4, t2=0.3, tf=0.02, tw=0.015),
                       0.4 * 0.3 - 0.36 * 0.27),
                      (FrameSection("PIPE", mat, shape="Pipe", t3=0.4, tw=0.02), None),
                      (FrameSection("CBOX", mat, shape="Concrete Box", t3=1.0, t2=0.8, tf=0.2, tw=0.15),
                       1.0 * 0.8 - 0.6 * 0.5),
                      (FrameSection("WF", mat, shape="I", t3=0.4, t2=0.2, tf=0.013, tw=0.008),
                       2 * 0.2 * 0.013 + (0.4 - 0.026) * 0.008)):
        m.frame_sections[sec.name] = sec
        m.frames[col].section = sec.name
        pieces = section_profile(sec)
        expect = sum(shoelace(pc) for pc in pieces)
        if real is not None:
            assert expect == pytest.approx(real, rel=1e-9)
        solid, _ = frame_solids(m, [col])
        polys, _ = cut_faces(solid, plane_list(ViewLimits(z=(None, 1.0))), 1e-5)
        assert area(polys) == pytest.approx(expect, rel=1e-6), sec.name
    assert area(polys) < 0.4 * 0.2  # (an I: not its bounding rectangle)
    # a 1 x 1 opening in a slab 6 x 5, cut along X 3 through the opening: 5 - 1 of slab
    slab = next(a for a in m.areas.values() if a.type == "Floor"
                and {round(m.points[p].x, 6) for p in a.points} == {0.0, 6.0})
    z = m.points[slab.points[0]].z
    m.add_area([(2.5, 2.0, z), (3.5, 2.0, z), (3.5, 3.0, z), (2.5, 3.0, z)], None, name="HOLE", type="Opening")
    t = m.shell_sections[slab.section].thickness
    solid = area_solids(m, [slab])
    polys, _ = cut_faces(solid, plane_list(ViewLimits(x=(3.0, None))), 1e-5)
    assert area(polys) == pytest.approx(t * (5.0 - 1.0), rel=1e-6)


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


def _mappers(vp):
    acts = vp.renderer.GetActors()
    acts.InitTraversal()
    out = []
    for _ in range(acts.GetNumberOfItems()):
        a = acts.GetNextActor()
        if a is not None and a.GetMapper() is not None:
            out.append(a.GetMapper())
    return out


@gui
def test_limits_through_the_form_the_toolbar_and_the_window_header(win, app, monkeypatch):
    from PySide6 import QtWidgets
    from structstudio.app import view_limits
    act = win.menu_actions["view.limits"]
    assert act.isEnabled() and not act.property("planned") and act.text() == "3D Cut by Numbers..."
    view_menu = next(a.menu() for a in win.menuBar().actions() if a.text().replace("&", "") == "View")
    texts = [a.text() for a in view_menu.actions()]
    assert "3D Cut Box" in texts and not any("View Limits" in t for t in texts)  # (one way in the menu)
    assert not any("Rendered View" in t for t in texts) and texts[-1] == "Refresh All Windows"  # (2026-12-02: gone)
    assert not any(t in ("Refresh Window", "Refresh View") for t in texts)  # (one refresh, 2026-12-02)
    assert win.menu_actions["view.cut_box"] in win.findChild(QtWidgets.QToolBar, "display").actions()
    vp = win.views.active
    vp.set_view("plan", story="Story1")
    app.processEvents()
    seen = {}

    def answer(dlg):
        seen.update(title=dlg.windowTitle(), x=(dlg.lo["x"].text(), dlg.hi["x"].text()),
                    hint=(dlg.lo["x"].placeholderText(), dlg.hi["x"].placeholderText()),
                    ticked=[dlg.checks[a].isChecked() for a in "xyz"], cut=dlg.cut.isChecked())
        dlg.checks["x"].setChecked(True)
        dlg.lo["x"].setText("0")
        dlg.hi["x"].setText("3")
        dlg.story_lo.setCurrentIndex(1)  # Story1 .. Story1: Z 0 .. 3.5
        dlg.story_hi.setCurrentIndex(1)
        dlg._use_stories()
        seen["z"] = (dlg.lo["z"].text(), dlg.hi["z"].text())
        return QtWidgets.QDialog.Accepted
    monkeypatch.setattr(view_limits.ViewLimitsDialog, "exec", answer)
    m = win.doc.model
    before = (len(m.frames), len(m.areas), len(m.points))
    act.trigger()
    app.processEvents()
    vp = win.views.active
    assert vp.config.kind == "3d"  # (a plan window: turned to 3-D, the limits are for 3-D)
    # (2026-12-02: a side with no limit stays empty - open -, the model's extent shown greyed)
    assert seen["x"] == ("", "") and seen["hint"] == ("open (0)", "open (12)")
    assert seen["ticked"] == [False, False, False] and seen["cut"]
    assert seen["z"] == ("0", "3.5")
    lim = vp.view_limits
    assert lim.x == (0.0, 3.0) and lim.z == (0.0, 3.5) and lim.cut and lim.on
    assert win.menu_actions["view.cut_box"].isChecked() and vp.cut_box.active  # (numbers: the 3D Cut on)
    # the model as it was; the window: members beyond left out, those across cut by the planes
    assert (len(m.frames), len(m.areas), len(m.points)) == before
    hf, _, _ = vp.hidden_now()
    assert hf and vp.hidden == (set(), set(), set())
    vp.render()
    mps = _mappers(vp)
    assert mps and all(mp.GetClippingPlanes() is not None and mp.GetClippingPlanes().GetNumberOfItems() == 4
                       for mp in mps if hasattr(mp, "SetClippingPlanes"))
    # extruded: the cut faces filled, with their outlines; gone with the limits off
    win.act_extrude.trigger()
    assert win.act_extrude.isChecked()
    app.processEvents()
    vp.flush()
    vp.render()
    faces = [c[1] for c in vp._caps.values() if c[1] is not None]
    assert faces and all(f.GetVisibility() and not f.GetPickable() for f in faces)
    assert all(vp.renderer.HasViewProp(f) for f in faces)
    # the header: "3D Cut" while it is on; click = off (all seen, the box kept); the toolbar: on again
    b = vp.limits_button
    assert b.isVisibleTo(vp) and b.text() == "3D Cut" and "X 0..3" in b.toolTip()
    b.click()
    app.processEvents()
    vp.render()
    assert not vp.view_limits.on and vp.hidden_now() == (set(), set(), set()) and not b.isVisibleTo(vp)
    assert not vp._caps and not any(vp.renderer.HasViewProp(f) for f in faces)
    assert all(mp.GetClippingPlanes() is None or mp.GetClippingPlanes().GetNumberOfItems() == 0 for mp in _mappers(vp))
    assert not win.menu_actions["view.cut_box"].isChecked() and not vp.cut_box.active
    win.menu_actions["view.cut_box"].trigger()
    app.processEvents()
    assert vp.view_limits.active() and vp.hidden_now()[0] == hf and b.isVisibleTo(vp)  # (the box it had)
    # whole members only: no planes, those not wholly inside left out
    vp.set_view_limits(view_limits.ViewLimits(x=(0.0, 6.0), cut=False))
    app.processEvents()
    vp.render()
    vp.render()  # (the same limits again: no planes kept from before - this raised once)
    assert all(mp.GetClippingPlanes() is None or mp.GetClippingPlanes().GetNumberOfItems() == 0 for mp in _mappers(vp))
    assert vp.hidden_now()[0] == hidden_sets(m, vp.view_limits)[0]
    # Reset Box (the form's button): the box round all the building, nothing cut - the 3D Cut still on
    monkeypatch.setattr(view_limits.ViewLimitsDialog, "exec", lambda dlg: dlg._show_all() or 1)
    win.view_limits(vp)
    app.processEvents()
    lim = vp.view_limits
    assert lim.on and not lim.any() and vp.hidden_now() == (set(), set(), set()) and b.isVisibleTo(vp)
    # kept with the window's settings
    vp.set_view_limits(view_limits.ViewLimits(y=(0.0, 2.0)))
    from structstudio.app.viewport import ViewConfig
    assert ViewConfig.from_dict(vp.config.to_dict()).limits == vp.config.limits


@gui
def test_a_number_not_read_keeps_the_form_open(win, app):
    from structstudio.app.view_limits import ViewLimitsDialog
    dlg = ViewLimitsDialog(win.doc.model, None, 1.0, "m")
    dlg.checks["y"].setChecked(True)
    dlg.lo["y"].setText("abc")
    dlg._ok()
    assert "Y: 'abc' is not a number" in dlg.error.text() and dlg.result() == 0
    dlg.lo["y"].setText("4")
    dlg.hi["y"].setText("1")  # (the wrong way round: taken as 1 .. 4)
    assert dlg.values().y == (1.0, 4.0)
    dlg.deleteLater()


@gui
def test_the_cut_box_dragged_with_the_mouse(win, app, monkeypatch):
    """The toolbar's 3D Cut Box: the 3-D cut on / off (off: all seen, the box kept).  On, the
    box faint with small handles; near a handle it grows and shows its double arrow;
    dragging cuts the model there (live), holds to grid lines and story levels (Shift:
    free), the value by the cursor; let go: the members left out and the cut faces made.
    Right click on a handle: Reset Box and more.  Esc: the handles hidden, the cut stays.
    Another command running: the box not drawn."""
    act = win.menu_actions["view.cut_box"]
    assert act.isCheckable() and act.property("icon_name") == "view_limits"
    assert act.text() == "3D Cut Box"  # (the tooltip tells how)
    vp = win.views.active
    vp.set_view("plan", story="Story1")
    app.processEvents()
    act.trigger()
    app.processEvents()
    vp = win.views.active
    cb = vp.cut_box
    assert vp.config.kind == "3d" and cb.active and cb.shown() and act.isChecked() and cb.ren is not None
    lim = vp.view_limits  # (on, round all the building: nothing cut until a face is dragged)
    assert lim.on and not lim.any() and vp.hidden_now() == (set(), set(), set())
    assert vp.limits_button.isVisibleTo(vp)
    vp.fit()
    vp.render()
    b = cb.bounds()
    assert b[0] < 0.0 and b[1] > 12.0 and b[5] > 7.0  # (around the building)
    # faint edges and six small dots - no arrows until the cursor is near a handle
    names = [a.GetMapper().GetInputAlgorithm().GetClassName() if a.GetMapper().GetInputAlgorithm() else "edges"
             for a in cb.actors]
    assert names.count("vtkSphereSource") == 6 and "vtkConeSource" not in names
    assert cb.actors[0].GetProperty().GetOpacity() < 1.0
    hx = cb.face_center(b, 1)  # the X high face
    x, y = vp._display(hx)
    assert cb.handle_at(x, y) == 1 and cb.handle_at(x + 200, y + 200) != 1
    cb.move(x, y)  # near it: that handle grows, its double arrow (two heads along X)
    heads = [a for a in cb.actors if a.GetMapper().GetInputAlgorithm().GetClassName() == "vtkConeSource"]
    assert cb.hot == 1 and len(heads) == 2
    assert {tuple(abs(v) for v in h.GetMapper().GetInputAlgorithm().GetDirection()) for h in heads} == {(1.0, 0.0, 0.0)}
    cb.move(x + 300, y + 300)
    assert cb.hot is None and not any(a.GetMapper().GetInputAlgorithm().GetClassName() == "vtkConeSource"
                                      for a in cb.actors)
    assert cb.press(x, y) and vp._cut_dragging
    tx, ty = vp._display((8.3, hx[1], hx[2]))
    assert cb.move(tx, ty, free=True)
    assert vp.view_limits.x[1] == pytest.approx(8.3, abs=1e-6) and vp.view_limits.x[0] is None
    assert cb.label.GetVisibility() and "X = 8.300 m" in cb.label.GetInput()
    tx, ty = vp._display((6.12, hx[1], hx[2]))
    cb.move(tx, ty)  # near grid line 2 (X 6): held there
    assert vp.view_limits.x[1] == 6.0 and "grid" in cb.label.GetInput()
    vp.render()  # (live: the planes cut; the cut faces when it is let go)
    assert not vp._caps
    assert cb.release() and not vp._cut_dragging and not cb.label.GetVisibility()
    app.processEvents()
    vp.render()
    m = win.doc.model
    # (2026-12-02: the beams from X 6 on only touch the cut plane - left out too, not a face
    # of no thickness; the columns ON the plane stay)
    xs = {n: sorted((m.points[m.frames[n].point_i].x, m.points[m.frames[n].point_j].x)) for n in m.frames}
    assert vp.hidden_now()[0] and all(xs[n][0] >= 6.0 and xs[n][1] > 6.0 for n in vp.hidden_now()[0])
    assert not {n for n, x in xs.items() if x == [6.0, 6.0]} & vp.hidden_now()[0]
    # Z top face to a story level
    b = cb.bounds()
    zc = cb.face_center(b, 5)
    x, y = vp._display(zc)
    assert cb.press(x, y)
    tx, ty = vp._display((zc[0], zc[1], 3.55))
    cb.move(tx, ty)
    cb.release()
    assert vp.view_limits.z == (None, 3.5)
    # through the window's own mouse events: the X low face to grid line 2 as well
    x, y = vp._display(cb.face_center(cb.bounds(), 0))
    vp.interactor.SetEventInformation(int(x), int(y), 0, 0)
    vp._on_left_press(None, None)
    assert cb.drag is not None and cb.drag["face"] == 0
    tx, ty = vp._display((5.9, hx[1], hx[2]))
    vp.interactor.SetEventInformation(int(tx), int(ty), 0, 0)
    vp._on_mouse_move(None, None)
    vp._on_left_release(None, None)
    assert vp.view_limits.x[0] < 6.0 and vp.view_limits.x[1] == 6.0  # (never past the other face)
    cb.reset_face(0)
    assert vp.view_limits.x == (None, 6.0)
    # the right-click menu on a handle (the same as the window's 3D Cut button)
    x, y = vp._display(cb.face_center(cb.bounds(), 5))
    seen = [a.text() for a in vp.make_cut_box_menu(int(x), int(y)).actions() if a.text()]
    assert seen == ["Reset Box (all the building)", "This Face Back to the Building (Z high)", "Set by Numbers...",
                    "Cut Away at the Faces", "Whole Members Only", "Hide Handles", "Turn 3D Cut Off"]
    cb.reset_face(5)
    assert vp.view_limits.z is None and vp.view_limits.x == (None, 6.0)
    # another command running: the box not drawn, its handles not taken (the cut stays)
    win.state.set_tool("beam")
    app.processEvents()
    assert win.state.tool.name == "beam"
    assert not cb.shown() and cb.actors == [] and not cb.press(x, y)
    win.state.set_tool("select")
    app.processEvents()
    assert cb.shown() and cb.actors
    # Esc: the handles hidden - the cut stays, the button still down; shown again from the header's menu
    vp.interactor.SetKeySym("Escape")
    vp._on_key(None, None)
    assert cb.active and not cb.shown() and cb.actors == [] and act.isChecked() and vp.view_limits.x == (None, 6.0)
    act.trigger()  # the toolbar's button: the handles back (not off) - still on
    assert cb.shown() and cb.actors and act.isChecked() and vp.cut_on()
    vp._on_key(None, None)  # Esc again; this time from the window's 3D Cut button
    assert not cb.shown()
    vp._fill_cut_menu(vp._limits_menu, None)
    show = next(a for a in vp._limits_menu.actions() if a.text() == "Show Handles")
    show.trigger()
    assert cb.shown() and cb.actors
    # its colours: Options > Graphics Colors (Interaction)
    from structstudio.app import scene, theme
    keys = [k for k, _l, g in theme.COLOR_ITEMS if g == "Interaction"]
    assert "cut_box" in keys and "cut_box_hot" in keys
    was = dict(scene.COLORS)
    try:
        scene.COLORS["cut_box"] = (0.0, 0.8, 0.0)
        vp.render()  # (the box drawn again in the new colour)
        assert cb.actors[0].GetProperty().GetColor() == pytest.approx((0.0, 0.8, 0.0))
    finally:
        scene.COLORS.clear()
        scene.COLORS.update(was)
        vp.render()
    # Reset Box: the box round all the building, nothing cut, still on
    cb.reset_box()
    assert vp.view_limits.on and not vp.view_limits.any() and vp.hidden_now() == (set(), set(), set())
    vp.set_view_limits(ViewLimits(x=(None, 6.0)))
    app.processEvents()
    # off from the toolbar: nothing cut, all seen; on again: the box it had
    act.trigger()
    assert not act.isChecked() and not cb.active and vp.hidden_now() == (set(), set(), set())
    act.trigger()
    assert act.isChecked() and cb.active and vp.view_limits.x == (None, 6.0) and vp.view_limits.active()
    # a plan: the box goes (the cut kept for 3-D); back to 3-D: the box again
    vp.set_view("plan", story="Story1")
    assert not cb.active
    vp.set_view("3d")
    assert cb.active and vp.view_limits.x == (None, 6.0)
