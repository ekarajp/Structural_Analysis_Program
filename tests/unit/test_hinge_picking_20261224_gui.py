"""24 Dec 2026 (Codex's Windows retest, P2-01, P2-03): several hinges at one place in the model window - how many, which, and from the
window to Hinge Results and back.  The harness reads the hinges from the analysis and from what the renderer holds, not from the words
of the legend."""
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

CHILD = os.environ.get("STRUCTSTUDIO_GUI_CHILD") == "1"
gui = pytest.mark.skipif(not CHILD, reason="runs in the child interpreter (test_gui_in_subprocess)")
core = pytest.mark.skipif(CHILD, reason="parent only")


@core
def test_gui_in_subprocess():
    pytest.importorskip("PySide6.QtWidgets")
    env = dict(os.environ, STRUCTSTUDIO_GUI_CHILD="1")
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__]
    if not env.get("DISPLAY") and shutil.which("xvfb-run"):
        cmd = ["xvfb-run", "-a", "-s", "-screen 0 1600x1000x24"] + cmd
        env.pop("QT_QPA_PLATFORM", None)
    else:
        env.setdefault("QT_QPA_PLATFORM", "offscreen")
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    lines = [ln for ln in (proc.stdout + proc.stderr).splitlines() if "WARN|" not in ln]
    assert "passed" in proc.stdout and "failed" not in proc.stdout and "error" not in proc.stdout.lower(), "\n".join(lines[-60:])


@pytest.fixture(scope="module")
def app():
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


KINDS = {"two": ("V2",), "three": ("V2", "T"), "mixed": ("V2", "V3")}


@pytest.fixture(scope="module")
def results():
    from test_fiber_with_hinges_20261224 import column, flat, pushed
    kept = {}

    def get(kind):
        if kind not in kept:
            cap = {"V2": 2.0, "V3": 50.0, "T": 50.0}  # (V2 yields with the fibers; the others stay elastic)
            m = column("PMM", [(flat(f"S{d}", d, cap[d], acceptance=(0.0001, 0.0005, 0.001)), 0.0) for d in KINDS[kind]], n=20)
            m.add_frame(m.points["Z"], m.add_point(3.0, 0, 6.0), "C", name="ARM")
            kept[kind] = pushed(m)[0]
        return kept[kind]
    return get


@pytest.fixture
def win(app, tmp_path, results):
    from PySide6 import QtCore
    from structstudio.app import scene
    from structstudio.app.document import Document
    from structstudio.app.mainwindow import MainWindow
    was = dict(scene.DISPLAY)
    scene.DISPLAY.update(hinges="state", nl_step={})
    made = []

    def make(kind):
        r = results(kind)
        w = MainWindow(Document(r.model), QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.IniFormat))
        made.append(w)  # (closed whatever fails after this)
        w.resize(1500, 950)
        w.show()
        w.doc.set_results(r)
        w.views.show_windows(2)
        w.views.set_active(next(v for v in w.views.visible_viewports() if v.config.kind == "3d"))
        app.processEvents()
        return w
    yield make
    for w in made:
        w.doc.dirty = False
        d = getattr(w, "_hinge_results_window", None)
        if d is not None:
            d.close()
        w.views.finalize()
        w.close()
        w.deleteLater()
    app.processEvents()
    scene.DISPLAY.clear()
    scene.DISPLAY.update(was)


def _open(w, app):
    w.display_hinge_results()
    d = w._hinge_results_window
    d.colours.setCurrentIndex(d.colours.findData("state"))
    app.processEvents()
    return d, w.viewport


def _drawn(vp):
    """(dots: [(colour, points)], halos, words beside points) held by the window's renderer."""
    from structstudio.app import vtk_lite as vtk
    dots, halos, words = [], 0, []
    held = vp.renderer.GetViewProps()
    for a in vp._overlay_actors:
        assert held.IsItemPresent(a)
        if isinstance(a, vtk.vtkBillboardTextActor3D):
            words.append(a.GetInput())
        elif isinstance(a, vtk.vtkActor) and a.GetProperty().GetRenderPointsAsSpheres():
            n = a.GetMapper().GetInput().GetNumberOfPoints()
            if a.GetProperty().GetPointSize() == 11:
                dots.append((tuple(round(255 * c) for c in a.GetProperty().GetColor()), n))
            elif a.GetProperty().GetPointSize() == 24:
                halos += n
    return dots, halos, words


def _pointer(vp):
    """Display place of the only place with hinges."""
    (xyz, _rows), = vp._hinge_places
    return vp._display(xyz)


@gui
@pytest.mark.parametrize("kind", sorted(KINDS))
def test_every_hinge_of_a_place_is_told(win, app, kind):
    from structstudio.app import hinge_colours as HC
    w = win(kind)
    d, vp = _open(w, app)
    for step in (20, 1):
        d.step.setValue(step)
        app.processEvents()
        rows = w.doc.results.hinge_results("PU", step - 1)
        assert len(rows) == 1 + len(KINDS[kind])
        yielded = [r for r in rows if r["State"] != "A to B"]
        dots, _h, words = _drawn(vp)
        assert len(yielded) == (2 if step == 20 else 0) and sum(n for _c, n in dots) == bool(yielded)
        if not yielded:
            continue
        order = HC.order("state")
        worst = max((HC.category("state", r["State"], r["Performance"]) for r in yielded), key=order.index)
        assert dots[0][0] == tuple(HC.rgb("state", worst)) and f"\u00d7{len(rows)}" in words
        x, y = _pointer(vp)
        tip = vp.hinge_tip(x + 4, y - 3).splitlines()
        assert tip[0].startswith(f"{len(rows)} hinges here") and len(tip) == 1 + len(rows)
        assert vp.hinge_tip(x + 60, y) == ""
        for r, line in zip(sorted(rows, key=lambda q: q["Name"]), sorted(tip[1:])):
            assert line.startswith(r["Name"]) and f"[{r['Hinge']}]" in line and f"State {r['State']}" in line
            assert f"Status {r['Performance'] or '-'}" in line
        v2 = next(t for t in tip if "V2" in t)
        assert " 2 kN," in v2


@gui
def test_from_the_window_to_the_results_and_back(win, app):
    w = win("three")
    d, vp = _open(w, app)
    names = [r["Name"] for r in w.doc.results.hinge_results("PU")]
    assert len(names) == 3
    for i in range(d.table.rowCount()):  # a row: its hinge marked in the model window
        d.table.selectRow(i)
        app.processEvents()
        _dots, halos, words = _drawn(vp)
        assert halos == 1 and (d.rows[i]["Name"]) in words
    x, y = _pointer(vp)
    d.only.setChecked(True)
    d.type_f.setCurrentIndex(d.type_f.findData("PMM"))
    assert [r["DOF"] for r in d.rows] == ["PMM"]
    rows = vp.hinges_at(x, y)
    torsion = next(r for r in rows if r["DOF"] == "T")
    vp.hinge_requested.emit(torsion, False)  # (hidden by the filters: they go)
    assert d.rows[d.table.currentRow()]["Name"] == torsion["Name"] and not d.only.isChecked()
    assert torsion["Name"] in _drawn(vp)[2] and d.detail.rowCount() > 0
    # a click on the dot itself
    vp._click_select(int(x), int(y), False)
    assert d.rows[d.table.currentRow()]["Name"] == rows[0]["Name"]
    d.close()
    app.processEvents()
    assert _drawn(vp)[1] == 0  # (the mark goes with the window)
    vp.hinge_requested.emit(torsion, False)
    assert not w._hinge_results_window.isVisible()  # (a click alone opens nothing)
    vp.hinge_requested.emit(torsion, True)
    app.processEvents()
    d = w._hinge_results_window
    assert d.isVisible() and d.rows[d.table.currentRow()]["Name"] == torsion["Name"]


@gui
def test_filters_by_type_property_and_state(win, app):
    w = win("mixed")
    d, _vp = _open(w, app)
    every = list(d.rows)
    for box, col, values in ((d.type_f, "DOF", {"PMM", "V2", "V3"}), (d.prop_f, "Hinge", {"H", "SV2", "SV3"}),
                             (d.level_f, "State", {"A to B", "B to C"})):
        for v in values:
            box.setCurrentIndex(box.findData(v))
            assert d.rows == [r for r in every if r[col] == v] and d.rows
        box.setCurrentIndex(0)
    d.colours.setCurrentIndex(d.colours.findData("performance"))
    assert d.level_f.findData("B to C") < 0 and d.level_f.findData(">CP") > 0
    d.level_f.setCurrentIndex(d.level_f.findData(">CP"))
    assert d.rows == [r for r in every if r["Performance"] == ">CP"]
    assert len(d.export_list()) == len(d.rows)


@gui
def test_the_legend_is_readable_over_the_model(win, app):
    """Its ground hides a member behind it; the words themselves as before."""
    from structstudio.app import vtk_lite as vtk
    w = win("two")
    _d, vp = _open(w, app)
    texts = [a for a in vp._overlay_actors if isinstance(a, vtk.vtkTextActor)]
    assert texts and all(a.GetTextProperty().GetBackgroundOpacity() >= 0.8 for a in texts)
    assert texts[0].GetInput().startswith("Hinge state (B, C, D, E): number of hinges, step 20 of 20")
    assert np.isfinite([a.GetPosition() for a in texts]).all()
