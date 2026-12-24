"""The program starts at the defaults (2026-11-30): what the windows showed the last time
(object visibility, extruded view, labels, results, view limits, the story) does not come
back when the program is started again, nor for a new model - only the arrangement of the
windows and their kinds of view (plan / 3-D / elevation).  The window part runs in a child
interpreter, as the other window tests."""
import json
import os
import subprocess
import sys

import pytest

from structstudio.app.viewport import ViewConfig
from structstudio.app.workspace import fresh_config

CHILD = os.environ.get("STRUCTSTUDIO_GUI_CHILD") == "1"
gui = pytest.mark.skipif(not CHILD, reason="runs in the child interpreter (test_gui_in_subprocess)")
core = pytest.mark.skipif(CHILD, reason="parent only")


@core
def test_a_window_as_it_starts():
    used = ViewConfig("plan", story="Story3", results=False, display={"extrude": True, "beams": False},
                      limits={"x": [0, 3], "y": None, "z": None, "cut": True, "on": True}, z=4.0)
    assert fresh_config(used) == ViewConfig("plan")
    assert fresh_config(ViewConfig("xz", grid="B", ordinate=2.0)) == ViewConfig("xz")
    assert fresh_config(ViewConfig("odd")) == ViewConfig("3d")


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


def _window(settings):
    from structstudio.app.document import Document
    from structstudio.app.mainwindow import MainWindow
    from structstudio.app.templates import new_building
    w = MainWindow(Document(new_building(x_spacings=(6, 6), y_spacings=(5,), story_heights=(3.5, 3.5),
                                         grid_only=False)), settings)
    w.resize(1500, 950)
    w.show()
    return w


def _close(w, app):
    w.doc.dirty = False
    w.close()
    w.deleteLater()
    app.processEvents()


@gui
def test_started_again_the_windows_show_the_defaults(app, tmp_path):
    from PySide6 import QtCore
    from structstudio.app.view_limits import ViewLimits
    ini = str(tmp_path / "s.ini")
    s = QtCore.QSettings(ini, QtCore.QSettings.IniFormat)
    w = _window(s)
    app.processEvents()
    vp3 = next(v for v in w.views.viewports if v.config.kind == "3d")
    plan = next(v for v in w.views.viewports if v.config.kind == "plan")
    w.views.set_active(vp3) if hasattr(w.views, "set_active") else vp3.activate()
    w.act_extrude.trigger()  # extruded, beams hidden, limits, the second story, no results
    o = plan.display_options
    o.beams = False
    plan.set_display_options(o)
    plan.set_view("plan", story="Story1")
    plan.results_box.setChecked(False)
    vp3.set_view_limits(ViewLimits(x=(0.0, 6.0)))
    assert vp3.display_options.extrude and not plan.display_options.beams
    _close(w, app)  # (the windows are saved as the program closes)
    saved = json.loads(QtCore.QSettings(ini, QtCore.QSettings.IniFormat).value("windows/configs"))
    assert any(c.get("limits") for c in saved) and any(c.get("display") for c in saved)
    # started again with the same settings: the kinds of view as they were, all else the defaults
    w = _window(QtCore.QSettings(ini, QtCore.QSettings.IniFormat))
    app.processEvents()
    # (24 Dec 2026: the closed windows are made when they are opened; config_of: what they will show)
    assert [w.views.config_of(k).kind for k in range(len(saved))] == [c["kind"] for c in saved]
    w0 = _window(QtCore.QSettings(str(tmp_path / "first.ini"), QtCore.QSettings.IniFormat))  # (a first start)
    app.processEvents()
    first = {v.config.kind: v.config for v in w0.views.viewports}
    _close(w0, app)
    for v in w.views.viewports:
        assert v.config == first.get(v.config.kind, ViewConfig(v.config.kind))
    assert next(v for v in w.views.viewports if v.config.kind == "plan").config.story != "Story1"
    vp3 = next(v for v in w.views.viewports if v.config.kind == "3d")
    assert not vp3.display_options.extrude and vp3.view_limits is None and not vp3.limits_button.isVisibleTo(vp3)
    assert not w.act_extrude.isChecked()
    _close(w, app)


@gui
def test_a_new_model_shows_as_the_windows_start(app, tmp_path):
    from PySide6 import QtCore
    from structstudio.app.view_limits import ViewLimits
    w = _window(QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.IniFormat))
    app.processEvents()
    vp3 = next(v for v in w.views.viewports if v.config.kind == "3d")
    vp3.activate()
    w.act_extrude.trigger()
    vp3.set_view_limits(ViewLimits(z=(None, 3.5)))
    vp3.hidden = ({"B1"}, set(), set())
    w.act_cutbox.trigger()
    assert vp3.cut_box.active
    w.views.reset_views()
    w._sync_display_actions()
    assert vp3.config == ViewConfig("3d") and vp3.hidden == (set(), set(), set()) and not vp3.cut_box.active
    assert not w.act_extrude.isChecked() and not w.act_cutbox.isChecked()
    _close(w, app)
