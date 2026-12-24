"""24 Dec 2026: the program starts with the model windows that are open only - each one starts the graphics driver again, most of
the 15 - 18 s of a start on Windows (Codex's stacks: in 27 of 28 slow starts the program stood in making the window, 23 times in its
model windows; two of the four made were never seen).  A window made later is the window it would have been, and its right clicks
work (windows 5 to 9 had none)."""
import json
import os
import shutil
import subprocess
import sys

import pytest

CHILD = os.environ.get("STRUCTSTUDIO_GUI_CHILD") == "1"
gui = pytest.mark.skipif(not CHILD, reason="runs in the child interpreter (test_gui_in_subprocess)")
core = pytest.mark.skipif(CHILD, reason="parent only")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _screen(cmd, env):
    if shutil.which("xvfb-run"):
        env.pop("QT_QPA_PLATFORM", None)
        return ["xvfb-run", "-a", "-s", "-screen 0 1600x1000x24"] + cmd
    return cmd


def _needs_screen():
    pytest.importorskip("PySide6.QtWidgets")
    if os.environ.get("DISPLAY") is None and not shutil.which("xvfb-run") and sys.platform != "win32":
        pytest.skip("needs a screen (xvfb-run)")


@core
def test_gui_in_subprocess():
    _needs_screen()
    env = dict(os.environ, STRUCTSTUDIO_GUI_CHILD="1")
    cmd = _screen([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__], env)
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    lines = [ln for ln in (proc.stdout + proc.stderr).splitlines() if "WARN|" not in ln]
    assert "passed" in proc.stdout and "failed" not in proc.stdout and "error" not in proc.stdout.lower(), "\n".join(lines[-60:])


@core
def test_the_start_is_timed_and_the_build_is_logged_after_the_window(tmp_path):
    """The log says where the start's time went; the build (every program file read for it) comes after the window."""
    _needs_screen()
    code = ("import sys\nfrom PySide6 import QtCore\nfrom structstudio.app import main, mainwindow\n"
            "show = mainwindow.MainWindow.show\n"
            "def shown(self):\n    show(self)\n    QtCore.QTimer.singleShot(500, self.close)\n"
            "mainwindow.MainWindow.show = shown\n"
            "sys.exit(main.main(['studio', '--no-wizard']))\n")
    env = dict(os.environ, HOME=str(tmp_path), XDG_CONFIG_HOME=str(tmp_path), LOCALAPPDATA=str(tmp_path), PYTHONPATH=ROOT)
    p = subprocess.run(_screen([sys.executable, "-c", code], env), env=env, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    log = next(tmp_path.rglob("structstudio.log")).read_text(encoding="utf-8").splitlines()
    begins = next(k for k, ln in enumerate(log) if "start studio --no-wizard" in ln)
    took = next(ln for ln in log if "start took" in ln)
    build = next(k for k, ln in enumerate(log) if " build " in ln)
    assert begins == 0 and build > 0
    windows = took.split("model windows ")[1].split(",")[0].split(" + ")
    assert len(windows) == 2 and all(float(t) >= 0 for t in windows), took


@pytest.fixture(scope="module")
def app():
    from PySide6 import QtWidgets
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def start(app, tmp_path):
    """start(settings values) -> a program window started with them; all closed at the end."""
    from PySide6 import QtCore

    from structstudio.app.document import Document
    from structstudio.app.mainwindow import MainWindow
    from structstudio.app.templates import new_building
    made = []

    def one(**values):
        ini = QtCore.QSettings(str(tmp_path / f"s{len(made)}.ini"), QtCore.QSettings.IniFormat)
        for k, v in values.items():
            ini.setValue("windows/" + k, v)
        w = MainWindow(Document(new_building(x_spacings=(6, 6), y_spacings=(5,), story_heights=(3.5, 3.5))), ini)
        w.resize(1500, 900)
        w.show()
        app.processEvents()
        made.append(w)
        return w
    yield one
    for w in made:
        w.doc.dirty = False
        w.views.finalize()
        w.close()
        w.deleteLater()
    app.processEvents()


def _saved(w):
    w.views.save()
    s = w.qsettings
    return s.value("windows/layout"), s.value("windows/configs"), s.value("windows/docks")


@gui
def test_only_the_open_windows_are_made(start):
    w = start()
    assert [v.config.kind for v in w.views.viewports] == ["plan", "3d"]
    assert [w.views.config_of(k).kind for k in range(6)] == ["plan", "3d", "xz", "yz", "plan", "3d"]
    # what the others will show is kept in the settings as before
    assert [c["kind"] for c in json.loads(_saved(w)[1])] == ["plan", "3d", "xz", "yz"]


@gui
def test_the_windows_of_the_last_time_come_back(start, app):
    a = start()
    a.views.set_layout("4")
    app.processEvents()
    a.views.viewports[2].set_view("yz")
    a.views.docks[1].close()  # windows 1, 3 and 4 open
    a.views.docks[3].close()  # windows 1 and 3
    app.processEvents()
    layout, configs, docks = _saved(a)
    b = start(layout=layout, configs=configs, docks=docks)
    v = b.views
    assert len(v.viewports) == 3  # (up to the last one open)
    assert [k for k, d in enumerate(v.docks) if not d.isHidden()] == [0, 2]
    assert v.viewports[2].config.kind == "yz" and v.layout_name == "custom"
    v.set_layout("4")
    app.processEvents()
    assert [x.config.kind for x in v.visible_viewports()] == ["plan", "3d", "yz", "yz"]


@gui
def test_an_arrangement_by_hand_comes_back(start, app):
    """Two windows stacked by hand, the lower one larger: at the next start the same (before: the quick layout again)."""
    a = start()
    v = a.views
    v.move_window(v.viewports[1], v.viewports[0], "above")
    v.host.resizeDocks([v.docks[1], v.docks[0]], [200, 500], __import__("PySide6.QtCore").QtCore.Qt.Vertical)
    app.processEvents()
    was = [d.geometry() for d in v.docks]
    assert was[1].bottom() < was[0].top() and was[0].height() > 1.5 * was[1].height()
    layout, configs, docks = _saved(a)
    assert layout == "custom"
    b = start(layout=layout, configs=configs, docks=docks).views
    now = [d.geometry() for d in b.docks]
    assert b.layout_name == "custom" and len(b.visible_viewports()) == 2
    for x, y in zip(was, now):
        assert abs(x.top() - y.top()) <= 25 and abs(x.height() - y.height()) <= 25 and abs(x.width() - y.width()) <= 25
    # a quick layout comes back as itself; a damaged arrangement: the quick layout
    a.views.set_layout("3")
    app.processEvents()
    c = start(**dict(zip(("layout", "configs", "docks"), _saved(a)))).views
    assert c.layout_name == "3" and len(c.visible_viewports()) == 3 == len(c.viewports)
    d = start(layout="2v", docks='{"version": 3, "count": 2, "state": "????", "open": [0, 1]}').views
    assert d.layout_name == "2v" and len(d.visible_viewports()) == 2


@gui
def test_a_window_opened_later_has_what_was_set_for_all(start, app):
    w = start()
    w.views.set_option_all("frame_labels", True)
    w.toggle_axes(False) if not w.act_axes.isChecked() else w.act_axes.trigger()  # View > Show Axes off
    w.views.set_layout("4")
    app.processEvents()
    late = w.views.viewports[2:]
    assert [v.config.kind for v in late] == ["xz", "yz"]
    assert all(v.display_options.frame_labels for v in late)
    assert not any(v.orientation.GetEnabled() for v in late)
    # and a 3-D window opened later shades the plan at work, like the first one
    vp = w.views.viewports[1]
    w.views.set_active(w.views.viewports[0])
    w.views._new_window()
    six = w.views._new_window()
    assert six.config.kind == "3d" and vp.highlight_plane is not None
    assert six.highlight_plane == vp.highlight_plane
    assert app.overrideCursor() is None


@gui
def test_right_clicks_work_in_every_window(start, app):
    w = start()
    w.views.arrange(9)
    app.processEvents()
    asked = []
    w._pending_right_click  # (the program's own)
    for vp in w.views.viewports:
        assert vp.intercept_right_click == w._pending_right_click
        for sig in ("object_info_requested(QString,QString)", "background_menu_requested(PyObject,int,int)",
                    "panel_requested(PyObject)"):
            asked.append(vp.receivers("2" + sig))
    assert len(asked) == 27 and all(n == 1 for n in asked)  # (once each, not twice)


@gui
def test_a_new_model_starts_the_waiting_windows_fresh(start):
    w = start()
    w.views.set_option_all("extrude", True)
    w.views.reset_views()
    assert all(not w.views.config_of(k).display for k in (2, 3))
    assert [w.views.config_of(k).kind for k in range(4)] == ["plan", "3d", "xz", "yz"]


@gui
def test_the_arrange_window_reads_the_waiting_ones(start, app):
    from structstudio.app.workspace import WindowsDialog
    w = start()
    d = WindowsDialog(w.views, w)
    assert [d.rows[k][0].currentData() for k in range(4)] == ["plan", "3d", "xz", "yz"]
    d.count.setValue(3)
    d.rows[2][0].setCurrentIndex(3)  # Elevation Y-Z
    d.accept()
    app.processEvents()
    assert [v.config.kind for v in w.views.visible_viewports()] == ["plan", "3d", "yz"]


@gui
def test_what_needs_a_kind_of_view_takes_an_open_window(start, app):
    """A drawing for an elevation, 3-D Cut: in a window that is open - not in a closed one, where nobody sees it."""
    w = start()
    w.views.set_layout("4")
    w.views.set_layout("2")  # (the elevations made, and closed)
    app.processEvents()
    w.views.set_active(w.views.viewports[0])
    vp = w._window_for({"view": "xz", "level": 5.0})
    assert vp in w.views.visible_viewports() and vp.config.kind == "xz" and vp.config.ordinate == 5.0
    w.views.set_layout("1")
    app.processEvents()
    vp = w._limits_window()
    assert vp in w.views.visible_viewports() and vp.config.kind == "3d"
    vp = w._window_for({"view": "plan", "stories": ["Story1"]})  # (only a 3-D window open)
    assert vp in w.views.visible_viewports() and (vp.config.kind, vp.config.story) == ("plan", "Story1")
