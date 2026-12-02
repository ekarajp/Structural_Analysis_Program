"""Importing and adjusting references, after the try-out of 2026-11-29:

* "Import" (not "Place") in the menus and the forms;
* the unit (or the plot scale) from a dimension dragged on the drawing and its real length
  typed with its unit;
* placed by points: picked on the drawing first, then clicked in the model;
* Adjust Reference, apart from the model: a panel that stays open (arrows / steps / typed
  values / the mouse tools) while the model is locked and faded, the drawing adjusted
  stands out; where the drawings lie is kept apart from the model's snapshots, but Undo
  takes back the model's edits and the drawings' moves in the order they were done
  (one history since 2026-12-02: a model edit undone never moves a drawing moved after it).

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


# ------------------------------------------------------------------- one Undo, in the order of the work
@core
def test_undo_takes_back_the_model_and_the_drawings_in_the_order_they_were_done(tmp_path):
    d = _doc()
    name = cadref.add_reference(d, _file(tmp_path), stories=["Story1"])
    d._mark_saved()
    steps = len(d._undo)
    ref = lambda: d.model.references[name]  # noqa: E731
    cadref.move_reference(d, name, (0.0, 0.0), (3.0, 4.0))  # 1 the drawing
    _add_point(d)                                            # 2 the model
    cadref.rotate_reference(d, name, (3.0, 4.0), 90.0)      # 3 the drawing
    # (the moves keep the model, its lock and its results: not model snapshots)
    assert len(d._undo) == steps + 1 and len(d._place_undo) == 2
    assert d.can_undo and d.undo_name() == "Rotate Reference"
    assert d.undo() and ref().rotation == pytest.approx(0.0) and "PX" in d.model.points  # 3
    assert d.undo_name() != "Rotate Reference" and d.undo() and "PX" not in d.model.points  # 2
    assert ref().to_plane((0, 0), "m") == pytest.approx((3.0, 4.0))  # (the move before it stays)
    assert d.undo_name() == "Move Reference" and d.undo()  # 1
    assert ref().to_plane((0, 0), "m") == pytest.approx((0.0, 0.0))
    assert not d.dirty  # back as saved (model and drawings): no star
    # Redo in the same order: move, point, rotation
    assert d.redo_name() == "Move Reference" and d.redo() and "PX" not in d.model.points
    assert ref().to_plane((0, 0), "m") == pytest.approx((3.0, 4.0)) and d.dirty
    assert d.redo() and "PX" in d.model.points and ref().rotation == pytest.approx(0.0)
    assert d.redo_name() == "Rotate Reference" and d.redo() and ref().rotation == pytest.approx(90.0)
    assert not d.can_redo
    # a new step after an Undo ends what could be redone - of both kinds
    assert d.undo() and d.undo() and d.can_redo  # (the rotation and the point undone)
    cadref.move_reference(d, name, (3.0, 4.0), (5.0, 5.0))
    assert not d.can_redo and not d.redo()
    assert d.undo() and d.undo() and d.can_redo  # (that move and the first one)
    _add_point(d)
    assert not d.can_redo and not d.redo()


@core
def test_import_then_move_then_undo_takes_back_the_move_first(tmp_path):
    """The try-out case: a drawing imported and moved - Ctrl+Z took back the import (the
    drawing was gone) and left the move to a command of its own."""
    d = _doc()
    name = cadref.add_reference(d, _file(tmp_path), stories=["Story1"])
    cadref.move_reference(d, name, (0.0, 0.0), (2.0, 1.0))
    assert d.undo() and name in d.model.references and tuple(d.model.references[name].origin) == (0.0, 0.0)
    assert d.undo() and name not in d.model.references  # then the import
    assert d.redo() and d.redo() and tuple(d.model.references[name].origin) == (2.0, 1.0)


@core
def test_a_model_step_that_also_moved_a_drawing_takes_back_only_its_own_change(tmp_path):
    d = _doc()
    name = cadref.add_reference(d, _file(tmp_path), stories=["Story1"])
    ref = lambda: d.model.references[name]  # noqa: E731
    assert ref().unit == "mm"
    cadref.change_reference(d, name, "Reference", color="layers", unit="cm")  # (a model step: not only where it lies)
    cadref.move_reference(d, name, (0.0, 0.0), (2.0, 0.0))
    moved = tuple(ref().origin)
    assert d.undo() and tuple(ref().origin) != moved and ref().color == "layers"  # the move first
    assert d.undo()  # its colour and unit back - and where it lay before (the step's own change)
    assert ref().color != "layers" and ref().unit == "mm"
    assert d.redo() and ref().unit == "cm" and ref().color == "layers"
    assert d.redo() and tuple(ref().origin) == moved
    # a scale alone is where it lies too
    places = len(d._place_undo)
    cadref.change_reference(d, name, "Reference Scale", scale=2.0)
    assert len(d._place_undo) == places + 1 and d.undo_name() == "Reference Scale" and d.undo()
    assert ref().scale == 1.0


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
    d.reference_lock = None  # (one history again: the move is the latest step, then the colour)
    assert d.undo_name() == "Move Reference" and d.undo() and tuple(d.model.references[name].origin) == (0.0, 0.0)
    assert d.undo() and d.model.references[name].color != "layers"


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
    win.state.set_tool("select")
    # one point only: moved there
    n2 = _import_by_points(win, monkeypatch, _file(tmp_path, "b.dxf"), [(6000.0, 5000.0)])
    tool = win.state.tool
    tool.set_plane(vp.plane())
    tool.click((12.0, 5.0, z))
    r2 = m.references[n2]
    assert r2.to_plane((6000, 5000), "m") == pytest.approx((12.0, 5.0)) and r2.rotation == 0.0
    # placed: the command is over - back to Select, no further click moves it
    app.processEvents()
    assert win.state.tool.name == "select" and not tool._preset
    tool.click((20.0, 9.0, z))
    assert m.references[n2].to_plane((6000, 5000), "m") == pytest.approx((12.0, 5.0))
    # Esc before the click: the command ends, the drawing stays where it was imported
    n3 = _import_by_points(win, monkeypatch, _file(tmp_path, "c.dxf"), [(0.0, 0.0)])
    assert win.state.tool.name == "ref_put"
    win.state.tool.set_plane(vp.plane())
    win.state.tool.preview((1.0, 1.0, z))  # (point 1 follows the cursor)
    at = m.references[n3].to_plane((0, 0), "m")
    win.views.active.escape()
    app.processEvents()
    assert win.state.tool.name == "select"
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
def test_edit_reference_is_the_import_form_again(win, app, monkeypatch, tmp_path):
    """2026-11-29: Adjust / Scale / Pin are gone - Manage References > Edit (or a double click
    on its row) opens the import form as the reference is: where it lies in numbers, its own
    coordinates, the same place as another, or by points (then the clicks in the model)."""
    from PySide6 import QtWidgets
    from structstudio.app import ref_ui
    _plan(win, app)
    d = win.doc
    name = cadref.add_reference(d, _file(tmp_path), stories=["Story1"])
    cadref.move_reference(d, name, (0.0, 0.0), (2.0, 3.0))
    cadref.rotate_reference(d, name, (2.0, 3.0), 30.0)
    r = lambda: d.model.references[name]  # noqa: E731
    seen = {}

    def answer(mode, **typed):
        def run(dlg):
            seen.update(keep=dlg.pos_keep.isChecked(), x=dlg.keep_x.text(), y=dlg.keep_y.text(),
                        a=dlg.keep_angle.text(), title=dlg.windowTitle())
            getattr(dlg, mode).setChecked(True)
            for k, v in typed.items():
                getattr(dlg, k).setText(v)
            if mode == "pos_pick":
                dlg.preview._places = [(0.0, 0.0)]
            return QtWidgets.QDialog.Accepted
        return run
    # the numbers it lies at now: kept as they are (OK changes nothing of where it is)
    monkeypatch.setattr(ref_ui.PlaceReferenceDialog, "exec", answer("pos_keep"))
    steps = len(d._undo)
    assert win.reference_edit(name) == "done"
    assert seen["keep"] and (seen["x"], seen["y"], seen["a"]) == ("2", "3", "30")  # (edited: where it is) and "Edit Reference" in seen["title"]
    assert r().to_plane((0, 0), "m") == pytest.approx((2.0, 3.0)) and r().rotation == pytest.approx(30.0)
    assert len(d._undo) == steps  # (nothing changed: no step)
    # OK as the form opens (where it is): nothing to click in the model afterwards
    monkeypatch.setattr(ref_ui.PlaceReferenceDialog, "exec", lambda dlg: QtWidgets.QDialog.Accepted)
    assert win.reference_edit(name) == "done" and win.state.tool.name == "select"
    assert r().to_plane((0, 0), "m") == pytest.approx((2.0, 3.0)) and len(d._undo) == steps
    # typed numbers
    monkeypatch.setattr(ref_ui.PlaceReferenceDialog, "exec", answer("pos_keep", keep_x="5", keep_y="1", keep_angle="0"))
    win.reference_edit(name)
    assert r().to_plane((0, 0), "m") == pytest.approx((5.0, 1.0)) and r().rotation == pytest.approx(0.0)
    # its own coordinates
    monkeypatch.setattr(ref_ui.PlaceReferenceDialog, "exec", answer("pos_own"))
    win.reference_edit(name)
    assert r().to_plane((0, 0), "m") == pytest.approx((0.0, 0.0)) and r().rotation == 0.0
    # Cancel: nothing changes
    monkeypatch.setattr(ref_ui.PlaceReferenceDialog, "exec", lambda dlg: QtWidgets.QDialog.Rejected)
    n = len(d._undo)
    assert win.reference_edit(name) is None and len(d._undo) == n
    # by points, from Manage References: the list closes, the clicks in the model put it in place
    monkeypatch.setattr(ref_ui.PlaceReferenceDialog, "exec", answer("pos_pick"))

    def manage(md):
        md.refresh(name)
        md._edit()
        return QtWidgets.QDialog.Accepted
    monkeypatch.setattr(ref_ui.ManageReferencesDialog, "exec", manage)
    win.reference_manage()
    app.processEvents()
    tool = win.state.tool
    assert tool.name == "ref_put" and "point 1" in tool.step()
    act = win.views.active  # (the plan the drawing is for)
    tool.set_plane(act.plane())
    tool.click((4.0, 4.0, act.plane().value))
    app.processEvents()
    assert r().to_plane((0, 0), "m") == pytest.approx((4.0, 4.0))
    assert win.state.tool.name == "select"


@core
def test_a_change_of_units_and_its_undo_keep_the_drawings_where_they_lie(tmp_path):
    d = _doc()
    name = cadref.add_reference(d, _file(tmp_path), stories=["Story1"])
    cadref.move_reference(d, name, (0.0, 0.0), (3.0, 4.0))
    d.change_units("kN mm")
    r = lambda: d.model.references[name]  # noqa: E731
    assert r().to_plane((0, 0), "mm") == pytest.approx((3000.0, 4000.0))
    # (2026-12-02, audit X02: the move before it stays in the history - put in the new units)
    assert d.can_undo_placement
    assert d.undo() and d.model.units.length == "m" and r().to_plane((0, 0), "m") == pytest.approx((3.0, 4.0))
    assert d.undo() and r().to_plane((0, 0), "m") == pytest.approx((0.0, 0.0))  # the move, in m
    assert d.redo() and r().to_plane((0, 0), "m") == pytest.approx((3.0, 4.0))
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
    # (the move sent to the widget itself: QTest.mouseMove on Windows moves the real cursor and
    # the event comes when the system sends it - an inactive window may get it late or not at
    # all, audit 2026-12-02; the same point and snap either way)
    from PySide6 import QtGui, QtWidgets
    pos = QtCore.QPointF(round(x) + 1, round(y))
    ev = QtGui.QMouseEvent(QtCore.QEvent.MouseMove, pos, QtCore.QPointF(pv.mapToGlobal(pos.toPoint())),
                           QtCore.Qt.NoButton, QtCore.Qt.NoButton, QtCore.Qt.NoModifier)
    QtWidgets.QApplication.sendEvent(pv, ev)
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
        _click(vp, app, (20.0, 20.0, z))  # (no line: the list - all)
        _click(vp, app, (21.0, 20.0, z))
        vp._typed = "90"
        vp._apply_typed()
        app.processEvents()
        assert m.references[a].rotation == pytest.approx(90.0) and m.references[s].rotation == pytest.approx(90.0)
        win.state.set_tool("select")
    finally:
        RefTool.ask_which = keep


@gui
def test_each_drawing_of_the_window_shown_or_hidden_on_its_own(win, app, tmp_path):
    """References > Drawings in This Window: a row a drawing (ticked = shown), Only, Show / Hide
    All Here - not all the window's drawings at once."""
    from PySide6 import QtGui, QtWidgets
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
    # (2026-12-02, audit R07: in THIS window - the model and the other windows untouched)
    steps = len(d._undo)
    box(s).setChecked(False)  # one hidden, the other still shown
    vp.flush()
    assert s in vp.refs_off and a not in vp.refs_off and len(vp._ref_actors) == 1
    assert all(r.visible for r in m.references.values()) and len(d._undo) == steps  # (the model as it was)
    box(s).setChecked(True)
    only(s).click()  # it alone
    assert vp.refs_off == {a} and not box(a).isChecked()
    assert other not in vp.refs_off and m.references[other].visible  # (another story's: untouched)
    texts = [x.text() for x in menu.actions() if x.text()]
    next(x for x in menu.actions() if x.text() == "Show All Here").trigger()
    assert not vp.refs_off and "Hide All Here" in texts
    next(x for x in menu.actions() if x.text() == "Hide All Here").trigger()  # (both were shown)
    assert vp.refs_off == {a, s} and all(r.visible for r in m.references.values())
    vp2 = next(w for w in win.views.viewports if w is not vp)
    vp2.set_view("plan", story="Story1")
    assert {r.name for r, *_ in vp2.shown_references()} == {a, s}  # (another window: its own)
    next(x for x in menu.actions() if x.text() == "Show All Here").trigger()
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
    assert b.text() == "Ref 1/2"
    vp._fill_ref_button_menu()
    assert sum(isinstance(x, QtWidgets.QWidgetAction) for x in b.menu().actions()) == 2
    # (the names read in the menu's colour - not the header's white, which left them blank, 2026-11-30)
    boxes = [w for x in b.menu().actions() if isinstance(x, QtWidgets.QWidgetAction)
             for w in x.defaultWidget().findChildren(QtWidgets.QCheckBox)]
    for box in boxes:
        box.ensurePolished()
        assert box.text() and box.palette().color(box.foregroundRole()) != QtGui.QColor("white")
    assert [x.text() for x in b.menu().actions()][-1] == "Manage References..."
    win.ref_here_menu.aboutToShow.emit()
    assert "Manage References..." not in [x.text() for x in win.ref_here_menu.actions()]  # (just below it)
    vp.set_view("plan", story="Story2")  # (Story2: one drawing)
    app.processEvents()
    assert b.isVisibleTo(vp) and b.text() == "Ref"
    vp.set_view("3d")
    app.processEvents()
    assert not b.isVisibleTo(vp)
