"""Importing and adjusting references, after the try-out of 2026-11-29:

* "Import" (not "Place") in the menus and the forms;
* the unit (or the plot scale) from a dimension dragged on the drawing and its real length
  typed with its unit;
* placed by points: picked on the drawing first, then clicked in the model;
* Adjust Reference, apart from the model: a panel that stays open (arrows / steps / typed
  values / the mouse tools) while the model is locked and faded, the drawing adjusted
  stands out, and where the drawings lie has an undo history of its own - Undo of the
  model never moves a drawing.

The window part runs in a child interpreter, as the other window tests."""
import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_references import _click, _doc, _plan, dxf, line, pdf  # noqa: E402

from structstudio.app import cadref  # noqa: E402
from structstudio.model import ModelError  # noqa: E402

CHILD = os.environ.get("STRUCTSTUDIO_GUI_CHILD") == "1"
gui = pytest.mark.skipif(not CHILD, reason="runs in the child interpreter (test_gui_in_subprocess)")
core = pytest.mark.skipif(CHILD, reason="parent only")


def _file(tmp_path, name="plan.dxf", unit=4, lines=((0, 0, 6000, 0), (0, 0, 0, 5000))):
    p = tmp_path / name
    p.write_text(dxf("".join(line(*q) for q in lines), insunits=unit), encoding="ascii")
    return str(p)


def _add_point(d):
    d.edit(lambda m: m.add_point(1.0, 2.0, 0.0, name="PX", merge=False))


# ------------------------------------------------------------------- the unit from a length
@core
def test_the_unit_a_measured_length_means():
    from structstudio.app.ref_ui import unit_for
    assert unit_for(0.001) == ("mm", 1.0)
    assert unit_for(0.0254 * 1.003) == ("in", 1.0)  # (within 0.5 %: the unit itself)
    u, extra = unit_for(0.002)  # no unit of drawings: the nearest, and the rest as a scale
    assert u == "mm" and extra == pytest.approx(2.0)
    u, extra = unit_for(6.096 / 6000)  # 20 ft measured over 6000 units
    assert u == "mm" and extra == pytest.approx(1.016)


# ------------------------------------------------------------------- where the drawings lie: a history of its own
@core
def test_undo_of_the_model_never_moves_a_drawing(tmp_path):
    d = _doc()
    name = cadref.add_reference(d, _file(tmp_path), stories=["Story1"])
    d._mark_saved()
    steps = len(d._undo)
    _add_point(d)
    cadref.move_reference(d, name, (0.0, 0.0), (3.0, 4.0))
    cadref.rotate_reference(d, name, (3.0, 4.0), 90.0)
    ref = lambda: d.model.references[name]  # noqa: E731
    assert len(d._undo) == steps + 1 and d.placement_undo_name() == "Rotate Reference"
    # the model's Undo takes back the point, the drawing stays where it was put
    assert d.undo() and "PX" not in d.model.points
    assert ref().to_plane((0, 0), "m") == pytest.approx((3.0, 4.0)) and ref().rotation == pytest.approx(90.0)
    assert d.redo() and "PX" in d.model.points and ref().rotation == pytest.approx(90.0)
    # the drawing's own history
    assert d.undo_placement() and ref().rotation == pytest.approx(0.0)
    assert d.undo_placement() and ref().to_plane((0, 0), "m") == pytest.approx((0.0, 0.0))
    assert not d.undo_placement() and d.redo_placement() and ref().to_plane((0, 0), "m") == pytest.approx((3.0, 4.0))
    # back as saved (model and drawings): no star
    assert d.undo_placement() and d.undo() and not d.dirty
    assert d.redo_placement() and d.dirty


@core
def test_a_model_step_that_also_moved_a_drawing_takes_back_only_its_own_change(tmp_path):
    d = _doc()
    name = cadref.add_reference(d, _file(tmp_path), stories=["Story1"])
    ref = lambda: d.model.references[name]  # noqa: E731
    assert ref().unit == "mm"
    cadref.change_reference(d, name, "Reference", color="layers", unit="cm")  # (a model step: not only where it lies)
    cadref.move_reference(d, name, (0.0, 0.0), (2.0, 0.0))
    assert d.undo()  # its colour and unit back - the move after it stays
    assert ref().color != "layers" and ref().unit == "mm" and tuple(ref().origin) != (0.0, 0.0)
    assert d.redo() and ref().unit == "cm" and ref().color == "layers"
    # pin / unpin is where it lies too
    places = len(d._place_undo)
    cadref.change_reference(d, name, "Pin Reference", pinned=True)
    assert len(d._place_undo) == places + 1 and d.undo_placement() and not ref().pinned


@core
def test_while_a_drawing_is_adjusted_the_model_is_locked(tmp_path):
    d = _doc()
    name = cadref.add_reference(d, _file(tmp_path), stories=["Story1"])
    _add_point(d)
    d.reference_lock = "Adjust Reference"
    with pytest.raises(ModelError) as e:
        _add_point(d)
    assert e.value.code == "ADJUSTING_REFERENCE"
    cadref.change_reference(d, name, color="layers")  # (the drawings themselves can still be changed)
    cadref.move_reference(d, name, (0.0, 0.0), (1.0, 1.0))
    # Undo / Redo: of the drawings while it is locked
    assert d.can_undo and d.undo_name() == "Move Reference"
    assert d.undo() and tuple(d.model.references[name].origin) == (0.0, 0.0) and "PX" in d.model.points
    assert d.redo() and tuple(d.model.references[name].origin) == (1.0, 1.0)
    d.reference_lock = None
    assert d.undo_name() != "Move Reference" and d.undo() and d.model.references[name].color != "layers"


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
    dlg = getattr(w, "_adjust_dlg", None)
    if dlg is not None:
        try:
            dlg.close()
        except RuntimeError:
            pass
    w.doc.dirty = False
    w.views.finalize()
    w.close()
    w.deleteLater()
    app.processEvents()


@gui
def test_import_is_the_word_and_a_dragged_dimension_sets_the_unit(win, app, tmp_path):
    from structstudio.app import ref_ui
    assert ref_ui.PLACE_TITLE == "Import Drawing"
    assert win.menu_actions["ref.place"].text() == "Import Drawing (DXF / PDF)..."
    # a DXF that does not say its unit: 6000 units measured are 6 m -> millimetres
    f = _file(tmp_path, "nounit.dxf", unit=0)
    dwg = cadref.read_drawing(f)
    m = win.doc.model
    dlg = ref_ui.PlaceReferenceDialog(m, f, dwg, "plan", "Story1", 0.0, True, win)
    assert [dlg.real_unit.itemData(i) for i in range(dlg.real_unit.count())][:3] == ["mm", "cm", "m"]
    dlg._click_mode("measure")
    dlg.preview._pick = [(0.0, 0.0), (6000.0, 0.0)]
    dlg.real.setText("6")
    dlg.real_unit.setCurrentIndex(dlg.real_unit.findData("m"))
    dlg._calibrate()
    assert dlg.unit.currentData() == "mm" and dlg._extra == 1.0 and "measured" in dlg.unit_note.text()
    # the same length typed as 600 cm, then as 20 ft (no unit of drawings: the nearest and a scale)
    dlg.preview._pick = [(0.0, 0.0), (6000.0, 0.0)]
    dlg.real.setText("600")
    dlg.real_unit.setCurrentIndex(dlg.real_unit.findData("cm"))
    dlg._calibrate()
    assert dlg.unit.currentData() == "mm" and dlg._extra == 1.0
    dlg.preview._pick = [(0.0, 0.0), (6000.0, 0.0)]
    dlg.real.setText("20")
    dlg.real_unit.setCurrentIndex(dlg.real_unit.findData("ft"))
    dlg._calibrate()
    v = dlg.values()
    assert v["unit"] == "mm" and v["scale"] == pytest.approx(1.016) and "nearest" in dlg.unit_note.text()
    dlg.reject()
    # a sheet: 60 mm on the paper measured, 6 m real -> plotted 1:100
    pytest.importorskip("pypdf")
    p = tmp_path / "sheet.pdf"
    p.write_bytes(pdf(["0 0 m 170.0787 0 l 0 0 m 0 141.732 l S"]))
    sheet = cadref.read_drawing(str(p))
    pd = ref_ui.PlaceReferenceDialog(m, str(p), sheet, "plan", "Story1", 0.0, False, win, plot_scale=50.0)
    pd.preview._pick = [(0.0, 0.0), (60.0, 0.0)]
    pd.real.setText("6000")
    pd.real_unit.setCurrentIndex(pd.real_unit.findData("mm"))
    pd._calibrate()
    assert pd.plot_scale() == pytest.approx(100.0)
    pd.reject()


def _import_by_points(win, monkeypatch, path, places):
    from PySide6 import QtWidgets
    from structstudio.app import ref_ui

    def run(dlg):
        dlg.pos_pick.setChecked(True)
        dlg.align.setChecked(True)
        dlg.preview._places = list(places)
        return QtWidgets.QDialog.Accepted
    monkeypatch.setattr(ref_ui.PlaceReferenceDialog, "exec", run)
    return win.reference_place(path=path)


@gui
def test_points_picked_on_the_drawing_then_clicked_in_the_model(win, app, monkeypatch, tmp_path):
    vp = _plan(win, app)
    m = win.doc.model
    name = _import_by_points(win, monkeypatch, _file(tmp_path), [(0.0, 0.0), (6000.0, 0.0)])
    tool = win.state.tool
    assert tool.name == "ref_put" and tool.ref == name and "point 1" in tool.step()
    tool.set_plane(vp.plane())
    z = vp.plane().value
    tool.click((3.0, 4.0, z))  # point 1 of the drawing is here
    assert m.references[name].to_plane((0, 0), "m") == pytest.approx((3.0, 4.0)) and "point 2" in tool.step()
    tool.click((3.0, 10.0, z))  # and point 2 here: turned (the same distance - no question)
    r = m.references[name]
    assert r.to_plane((6000, 0), "m") == pytest.approx((3.0, 10.0)) and r.rotation == pytest.approx(90.0)
    assert r.pinned
    win.state.set_tool("select")
    # one point only: moved there, pinned
    n2 = _import_by_points(win, monkeypatch, _file(tmp_path, "b.dxf"), [(6000.0, 5000.0)])
    tool = win.state.tool
    tool.set_plane(vp.plane())
    tool.click((12.0, 5.0, z))
    r2 = m.references[n2]
    assert r2.to_plane((6000, 5000), "m") == pytest.approx((12.0, 5.0)) and r2.rotation == 0.0 and r2.pinned
    # placed: the command is over - back to Select, no further click moves it
    app.processEvents()
    assert win.state.tool.name == "select" and not tool._preset
    tool.click((20.0, 9.0, z))
    assert m.references[n2].to_plane((6000, 5000), "m") == pytest.approx((12.0, 5.0))
    # Esc before the click: the command ends, the drawing stays where it was imported (not pinned)
    n3 = _import_by_points(win, monkeypatch, _file(tmp_path, "c.dxf"), [(0.0, 0.0)])
    assert win.state.tool.name == "ref_put"
    win.state.tool.set_plane(vp.plane())
    win.state.tool.preview((1.0, 1.0, z))  # (point 1 follows the cursor)
    at = m.references[n3].to_plane((0, 0), "m")
    win.views.active.escape()
    app.processEvents()
    assert win.state.tool.name == "select" and not m.references[n3].pinned
    assert m.references[n3].to_plane((0, 0), "m") == pytest.approx(at)


@gui
def test_the_clicks_that_put_it_in_place_are_on_the_plan_it_is_for(win, app, monkeypatch, tmp_path):
    from PySide6 import QtCore
    vp = _plan(win, app, story="Story2")

    def run_on_story1(dlg):
        for i in range(dlg.stories.count()):
            it = dlg.stories.item(i)
            it.setCheckState(QtCore.Qt.Checked if it.text() == "Story1" else QtCore.Qt.Unchecked)
        dlg.pos_pick.setChecked(True)
        dlg.preview._places = [(0.0, 0.0)]
    from PySide6 import QtWidgets
    from structstudio.app import ref_ui
    monkeypatch.setattr(ref_ui.PlaceReferenceDialog, "exec",
                        lambda dlg: (run_on_story1(dlg), QtWidgets.QDialog.Accepted)[1])
    name = win.reference_place(path=_file(tmp_path))
    act = win.views.active
    assert win.state.tool.name == "ref_put" and act.config.kind == "plan" and act.plane().story == "Story1"
    assert win._shows_reference(act, name)
    win.state.set_tool("select")
    # a plan left at a level of its own (no story): turned to the story too
    vp.set_view("plan", story="Story2")
    vp.set_view("plan", z=vp.plane().value + 0.37)
    win.reference_tool("ref_move", name)
    assert win.views.active.plane().story == "Story1" and win._shows_reference(win.views.active, name)
    win.state.set_tool("select")


@gui
def test_adjust_reference_apart_from_the_model(win, app, tmp_path):
    from PySide6 import QtCore
    vp = _plan(win, app)
    d = win.doc
    name = cadref.add_reference(d, _file(tmp_path), stories=["Story1"], pinned=False)
    other = cadref.add_reference(d, _file(tmp_path, "o.dxf", lines=((3000, 2500, 9000, 2500),)), stories=["Story1"],
                                 pinned=False)
    steps = len(d._undo)
    win.state.set_selection(frames=list(d.model.frames)[:2])
    assert win.state.count
    dlg = win.reference_adjust(name)
    app.processEvents()
    vp.flush()
    # locked: no selection, the tool that only chooses a drawing, the model faded, this drawing in full colour
    assert d.reference_lock and win.state.tool.name == "ref_adjust" and not win.state.count
    assert getattr(vp, "_adjust_orig", {}) and cadref.FOCUS_COLOR in repr(vp._ref_sig)
    win.state.set_tool("line")  # (a drawing command waits until the panel is closed)
    assert win.state.tool.name == "ref_adjust"
    with pytest.raises(ModelError):
        _add_point(d)
    r = lambda n=name: d.model.references[n]  # noqa: E731
    at = lambda: r().to_plane((0, 0), "m")  # noqa: E731
    x0 = at()
    dlg.step.setText("0.5")
    assert dlg.nudge(1, 0) and at() == pytest.approx((x0[0] + 0.5, x0[1]))
    assert dlg.nudge(0, 1, 10.0) and at() == pytest.approx((x0[0] + 0.5, x0[1] + 5.0))
    dlg.astep.setText("15")
    assert dlg.turn(1) and r().rotation == pytest.approx(15.0)
    dlg.angle.setText("30")
    dlg._set_angle()
    assert r().rotation == pytest.approx(30.0)
    dlg.factor.setText("2")
    dlg._resize()
    assert r().scale == pytest.approx(2.0)
    dlg.du.setText("1")
    dlg.dv.setText("-1")
    before = at()
    dlg._move_by()
    assert at() == pytest.approx((before[0] + 1.0, before[1] - 1.0))
    # the keys: Right = a step
    from PySide6 import QtGui
    before = at()
    dlg.setFocus()
    dlg.keyPressEvent(QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_Right, QtCore.Qt.NoModifier))
    assert at() == pytest.approx((before[0] + 0.5, before[1]))
    # pinned: nothing moves
    dlg.c_pin.click()
    assert r().pinned and not dlg.nudge(1, 0) and "pinned" in dlg.note.text()
    dlg.c_pin.click()
    # a click on a line of the other drawing in the window makes it the one adjusted (nothing of
    # the model is selected)
    _click(vp, app, (6.0, 2.5, vp.plane().value))
    assert dlg.current() == other and win.state.reference_focus == other and not win.state.count
    assert win.state.tool.name == "ref_adjust"
    dlg.choose(name)
    assert win.state.reference_focus == name
    # Undo / Redo here: of the drawings only - the model's history is untouched
    assert len(d._undo) == steps
    assert d.undo_name() == "Unpin Reference" or d.undo_name() == "Pin Reference"
    n = len(d._place_undo)
    win.act_undo.trigger()  # (the window's Undo too, while the panel is open)
    assert len(d._place_undo) == n - 1 and len(d._undo) == steps
    assert dlg.undo() and dlg.redo()
    # closed: the model can be edited again, nothing faded, Undo is the model's
    dlg.close()
    app.processEvents()
    vp.flush()
    assert d.reference_lock is None and win.state.tool.name == "select" and not getattr(vp, "_adjust_orig", {})
    assert cadref.FOCUS_COLOR not in repr(vp._ref_sig)
    _add_point(d)
    assert d.undo() and "PX" not in d.model.points and r().scale == pytest.approx(2.0)
    # opened from Manage References: its list closes, the panel opens on its reference
    from structstudio.app import ref_ui
    from PySide6 import QtWidgets

    def manage(md):
        md.refresh(other)
        md._adjust()
        return QtWidgets.QDialog.Accepted
    orig = ref_ui.ManageReferencesDialog.exec
    ref_ui.ManageReferencesDialog.exec = manage
    try:
        win.reference_manage()
    finally:
        ref_ui.ManageReferencesDialog.exec = orig
    assert win._adjust_dlg.isVisible() and win._adjust_dlg.current() == other and d.reference_lock
    win._adjust_dlg.close()
    assert d.reference_lock is None


@core
def test_a_change_of_units_and_its_undo_keep_the_drawings_where_they_lie(tmp_path):
    d = _doc()
    name = cadref.add_reference(d, _file(tmp_path), stories=["Story1"])
    cadref.move_reference(d, name, (0.0, 0.0), (3.0, 4.0))
    d.change_units("kN mm")
    r = lambda: d.model.references[name]  # noqa: E731
    assert r().to_plane((0, 0), "mm") == pytest.approx((3000.0, 4000.0))
    assert not d.can_undo_placement  # (its history was in the other units)
    assert d.undo() and d.model.units.length == "m" and r().to_plane((0, 0), "m") == pytest.approx((3.0, 4.0))
    assert d.redo() and r().to_plane((0, 0), "mm") == pytest.approx((3000.0, 4000.0))


@gui
def test_the_picture_snaps_zooms_and_esc_ends_only_the_command(win, app, tmp_path):
    from PySide6 import QtCore, QtTest
    from structstudio.app import ref_ui
    f = _file(tmp_path, "snap.dxf", lines=((0, 0, 6000, 0), (1500, -1000, 1500, 4000), (0, 2000, 6000, 2000)))
    dwg = cadref.read_drawing(f)
    dlg = ref_ui.PlaceReferenceDialog(win.doc.model, f, dwg, "plan", "Story1", 0.0, True, win)
    dlg.resize(1300, 800)
    dlg.show()
    app.processEvents()
    pv = dlg.preview
    dlg._click_mode("measure")
    app.processEvents()

    def near(xy, dx=2.0, dy=-2.0, prev=None):
        x, y = pv.to_widget(xy)
        return pv.snap_hit(x + dx, y + dy, prev)

    (p, kind) = near((1500.0, 0.0))
    assert kind == "intersection" and p == pytest.approx((1500.0, 0.0))
    assert near((3000.0, 0.0))[1] == "midpoint" and near((3000.0, 0.0))[0] == pytest.approx((3000.0, 0.0))
    assert near((6000.0, 2000.0))[1] == "end"
    p, kind = near((4500.0, 0.0), dx=0.0, dy=-2.0)
    assert kind == "nearest" and p[1] == pytest.approx(0.0)
    # from a point on the line y = 2000: the foot of the perpendicular on y = 0 (the distance between the two)
    p, kind = near((4500.0, 0.0), dx=1.0, dy=-2.0, prev=(4500.0, 2000.0))
    assert kind == "perpendicular" and p == pytest.approx((4500.0, 0.0))
    # a kind ticked off, then snapping off (F3)
    dlg.snap_actions["intersection"].setChecked(False)
    assert near((1500.0, 0.0))[1] != "intersection"
    dlg.snap_actions["intersection"].setChecked(True)
    pv.setFocus()
    QtTest.QTest.keyClick(pv, QtCore.Qt.Key_F3)
    assert not pv.snap_on and near((1500.0, 0.0))[1] is None
    QtTest.QTest.keyClick(pv, QtCore.Qt.Key_F3)
    assert pv.snap_on
    # the drawing's coordinates under the mouse (the snap point when one is shown), its 0, 0 marked
    x, y = pv.to_widget((1500.0, 0.0))
    QtTest.QTest.mouseMove(pv, QtCore.QPoint(round(x) + 1, round(y)))
    app.processEvents()
    assert pv.coord_unit == "mm" and pv._cursor is not None and pv._cursor[0] == pytest.approx(1500.0, abs=0.02 * 6000)
    assert pv._hover == pytest.approx((1500.0, 0.0))
    pv.repaint()
    ox, oy = pv.to_widget((0.0, 0.0))
    assert 0 <= ox <= pv.width() and 0 <= oy <= pv.height()
    # zoom in / out / fit, full screen and back
    k = pv._scale
    pv._buttons["in"].click()
    assert pv._scale == pytest.approx(k * 1.5) and not pv._fitted
    pv._buttons["out"].click()
    assert pv._scale == pytest.approx(k)
    pv._buttons["in"].click()
    pv._buttons["fit"].click()
    assert pv._fitted and pv._scale == pytest.approx(k)
    QtTest.QTest.keyClick(pv, QtCore.Qt.Key_Plus)
    assert pv._scale == pytest.approx(k * 1.5)
    QtTest.QTest.keyClick(pv, QtCore.Qt.Key_Home)
    pv._buttons["full"].click()
    app.processEvents()
    assert pv.is_full_screen() and dlg.windowState() & QtCore.Qt.WindowMaximized
    pv._buttons["full"].click()
    app.processEvents()
    assert not pv.is_full_screen() and not dlg.windowState() & QtCore.Qt.WindowMaximized
    app.processEvents()
    # Esc: first the length half measured, then the command - never the form
    x, y = pv.to_widget((1500.0, 0.0))
    QtTest.QTest.mouseClick(pv, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, QtCore.QPoint(round(x) + 1, round(y)))
    assert len(pv._pick) == 1 and pv._pick[0] == pytest.approx((1500.0, 0.0))
    QtTest.QTest.keyClick(pv, QtCore.Qt.Key_Escape)
    assert not pv._pick and pv.mode() == "measure" and dlg.isVisible() and dlg.b_measure.isChecked()
    QtTest.QTest.keyClick(pv, QtCore.Qt.Key_Escape)
    assert pv.mode() == "none" and not dlg.b_measure.isChecked() and not dlg.b_pickpts.isChecked()
    assert dlg.isVisible()
    dlg.real.setFocus()
    QtTest.QTest.keyClick(dlg.real, QtCore.Qt.Key_Escape)
    app.processEvents()
    assert dlg.isVisible()
    # no command: a click picks nothing
    QtTest.QTest.mouseClick(pv, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, QtCore.QPoint(round(x) + 1, round(y)))
    assert not pv._pick and not pv.picked_places()
    dlg.pos_own.setChecked(True)  # (not by points: picking them is greyed)
    assert not dlg.b_pickpts.isEnabled()
    dlg.pos_pick.setChecked(True)
    assert dlg.b_pickpts.isEnabled() and dlg.b_pickpts.isChecked() and pv.mode() == "pick"
    # point 1 offered from the start (the drawing's own 0, 0 lies on it), moved where clicked
    assert pv.places() == [pytest.approx((0.0, 0.0))] and not pv.picked_places() and "offered" in dlg.places_text.text()
    assert dlg.values()["pick"] == [pytest.approx((0.0, 0.0))]
    QtTest.QTest.mouseClick(pv, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, QtCore.QPoint(round(x) + 1, round(y)))
    assert pv.places() == [pytest.approx((1500.0, 0.0))]
    x2, y2 = pv.to_widget((6000.0, 2000.0))
    QtTest.QTest.mouseClick(pv, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, QtCore.QPoint(round(x2) - 1, round(y2)))
    assert pv.places() == [pytest.approx((1500.0, 0.0)), pytest.approx((6000.0, 2000.0))]
    dlg.b_clear.click()
    assert pv.places() == [pytest.approx((0.0, 0.0))]
    QtTest.QTest.mouseClick(pv, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, QtCore.QPoint(round(x) + 1, round(y)))
    # what belongs to a choice not made is greyed
    dlg.on_plan.setChecked(True)
    assert dlg.stories.isEnabled() and not dlg.y_at.isEnabled() and not dlg.x_at.isEnabled()
    dlg.on_xz.setChecked(True)
    assert not dlg.stories.isEnabled() and dlg.y_at.isEnabled() and not dlg.x_at.isEnabled()
    assert dlg.grid_xz.isEnabled() and not dlg.grid_yz.isEnabled()
    dlg.on_plan.setChecked(True)
    dlg.reject()
    assert not dlg.isVisible()


@gui
def test_move_and_rotate_choose_the_drawing_one_or_all_together(win, app, tmp_path):
    """Several drawings on one plan: Move / Rotate always ask which (2026-11-29: the line clicked
    may be of another drawing than the one to move) - the one clicked first and ready, any
    other, or all together."""
    from structstudio.app.ref_tools import RefTool
    vp = _plan(win, app)
    d = win.doc
    a = cadref.add_reference(d, _file(tmp_path, "arch.dxf", lines=((0, 0, 12000, 0), (0, 0, 0, 5000))),
                             stories=["Story1"])
    s = cadref.add_reference(d, _file(tmp_path, "str.dxf", lines=((0, 0, 12000, 0), (6000, 0, 6000, 5000))),
                             stories=["Story1"])
    m = d.model
    at = lambda n, xy=(0, 0): m.references[n].to_plane(xy, "m")  # noqa: E731
    z = vp.plane().value
    asked = []
    answer = {"pick": None}

    def ask(self, names, near, clicked=None):
        asked.append((list(names), near, clicked))
        return answer["pick"](names)
    RefTool.ask_which, keep = ask, RefTool.ask_which
    RefTool.confirm_unpin, keep_unpin = (lambda self, n: True), RefTool.confirm_unpin  # (pinned once moved)
    try:
        # a line of one drawing: still asked - that one first and ready; it drawn in full colour
        answer["pick"] = lambda names: [names[0]]
        win.reference_tool("ref_move")
        tool = win.state.tool
        tool.set_plane(vp.plane())
        _click(vp, app, (6.0, 2.5, z))
        assert asked[-1] == ([s, a], True, s) and tool.ref == s and win.state.reference_focus == [s]
        vp.flush()
        assert cadref.FOCUS_COLOR in repr(vp._ref_sig)
        _click(vp, app, (7.0, 2.5, z))
        assert at(s) == pytest.approx((1.0, 0.0), abs=0.05) and at(a) == pytest.approx((0.0, 0.0), abs=0.05)
        # done: the next move chooses again (nothing highlighted meanwhile)
        assert tool.ref is None and not win.state.reference_focus
        # where lines of both meet: which one - the list (here: the architect's only)
        answer["pick"] = lambda names: [a]
        _click(vp, app, (3.0, 0.0, z))
        assert sorted(asked[-1][0]) == sorted([a, s]) and asked[-1][1:] == (True, None)
        assert tool.ref == a and tool.others == []
        _click(vp, app, (3.0, 1.0, z))
        assert at(a) == pytest.approx((0.0, 1.0), abs=0.05) and at(s) == pytest.approx((1.0, 0.0), abs=0.05)
        # the line of one clicked, but the other one moved: chosen from the list
        answer["pick"] = lambda names: [names[1]]
        _click(vp, app, (0.0, 1.0, z))  # (on a line of the architect's only)
        assert asked[-1] == ([a, s], True, a) and tool.ref == s
        tool.cancel()
        # ... or all together: one step of the drawings' history
        answer["pick"] = lambda names: list(names)
        n_steps = len(d._place_undo)
        _click(vp, app, (9.0, 5.0, z))  # on no line: the list of all the drawings here
        assert sorted(asked[-1][0]) == sorted([a, s]) and asked[-1][1:] == (False, None)
        assert sorted(tool.names) == sorted([a, s])
        _click(vp, app, (9.0, 7.0, z))
        assert at(a) == pytest.approx((0.0, 3.0), abs=0.05) and at(s) == pytest.approx((1.0, 2.0), abs=0.05)
        assert len(d._place_undo) == n_steps + 1 and d.placement_undo_name() == "Move Reference"
        # nothing chosen: nothing moves
        answer["pick"] = lambda names: None
        _click(vp, app, (9.0, 5.0, z))
        assert tool.points == [] and tool.ref is None
        win.state.set_tool("select")
        # Rotate both together about a point
        answer["pick"] = lambda names: list(names)
        win.reference_tool("ref_rotate")
        tool = win.state.tool
        tool.set_plane(vp.plane())
        for nm in (a, s):
            cadref.change_reference(d, nm, "Pin Reference", pinned=False)
        _click(vp, app, (20.0, 20.0, z))  # (no line: the list - all)
        _click(vp, app, (21.0, 20.0, z))
        vp._typed = "90"
        vp._apply_typed()
        app.processEvents()
        assert m.references[a].rotation == pytest.approx(90.0) and m.references[s].rotation == pytest.approx(90.0)
        win.state.set_tool("select")
    finally:
        RefTool.ask_which = keep
        RefTool.confirm_unpin = keep_unpin


@gui
def test_each_drawing_of_the_window_shown_or_hidden_on_its_own(win, app, tmp_path):
    """References > Drawings in This Window: a row a drawing (ticked = shown), Only, Show / Hide
    All Here - not all the window's drawings at once."""
    from PySide6 import QtWidgets
    vp = _plan(win, app)
    d = win.doc
    a = cadref.add_reference(d, _file(tmp_path, "arch.dxf"), stories=["Story1"])
    s = cadref.add_reference(d, _file(tmp_path, "str.dxf"), stories=["Story1"])
    other = cadref.add_reference(d, _file(tmp_path, "up.dxf"), stories=["Story2"])
    m = d.model
    assert win.drawings_here() == [a, s]  # (the plan's - not Story2's)
    menu = win.ref_here_menu
    win.fill_drawings_here(menu)
    rows = {wa.defaultWidget().findChild(QtWidgets.QCheckBox).text().split()[0]: wa.defaultWidget()
            for wa in menu.actions() if isinstance(wa, QtWidgets.QWidgetAction)}
    assert sorted(rows) == sorted([a, s])
    box = lambda n: rows[n].findChild(QtWidgets.QCheckBox)  # noqa: E731
    only = lambda n: rows[n].findChild(QtWidgets.QToolButton)  # noqa: E731
    box(s).setChecked(False)  # one hidden, the other still shown
    vp.flush()
    assert not m.references[s].visible and m.references[a].visible and len(vp._ref_actors) == 1
    box(s).setChecked(True)
    only(s).click()  # it alone
    assert m.references[s].visible and not m.references[a].visible and not box(a).isChecked()
    assert m.references[other].visible  # (another story's: untouched)
    texts = [x.text() for x in menu.actions() if x.text()]
    next(x for x in menu.actions() if x.text() == "Show All Here").trigger()
    assert m.references[a].visible and m.references[s].visible and "Hide All Here" in texts
    next(x for x in menu.actions() if x.text() == "Hide All Here").trigger()  # (both were shown)
    assert not m.references[a].visible and not m.references[s].visible
    assert d.undo() and d.model.references[a].visible and d.model.references[s].visible  # (one step: both back)
    # the window hiding all its drawings (Ctrl+Alt+R): said in the list; ticking one shows the window's again
    vp.set_references_hidden(True)
    win.fill_drawings_here(menu)
    assert any("all hidden in this window" in x.text() for x in menu.actions())
    win.set_drawings_shown({a: True})
    assert not vp.references_hidden
    assert win.menu_actions["ref.here"].menu() is menu
    # the window's own header: a CAD button (shown when its plan has drawings) - click = all here
    # on / off, the arrow = the same list for this window
    app.processEvents()
    b = vp.ref_button
    assert b.isVisibleTo(vp) and b.isChecked()
    b.click()
    assert vp.references_hidden and not b.isChecked() and vp._ref_actors == []
    b.click()
    assert not vp.references_hidden and len(vp._ref_actors) == 2
    win.set_drawings_shown({a: False})
    app.processEvents()
    assert b.text() == "CAD 1/2"
    vp._fill_ref_button_menu()
    assert sum(isinstance(x, QtWidgets.QWidgetAction) for x in b.menu().actions()) == 2
    vp.set_view("plan", story="Story2")  # (Story2: one drawing)
    app.processEvents()
    assert b.isVisibleTo(vp) and b.text() == "CAD"
    vp.set_view("3d")
    app.processEvents()
    assert not b.isVisibleTo(vp)
