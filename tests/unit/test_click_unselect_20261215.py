"""(2026-12-15) In a model view, a click on an object already selected takes it out of the
selection (the others stay); a click on another object selects only it, as before; Ctrl + click
still adds / removes; a double-click keeps the object selected."""
import os
import subprocess
import sys

import pytest

pytest.importorskip("vtk")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

CHILD = os.environ.get("STRUCTSTUDIO_GUI_CHILD") == "1"
gui = pytest.mark.skipif(not CHILD, reason="runs in the child interpreter (test_gui_in_subprocess)")


@pytest.mark.skipif(CHILD, reason="parent only")
def test_gui_in_subprocess():
    """(the program window in a child interpreter, as the other window tests)"""
    import shutil
    env = dict(os.environ, STRUCTSTUDIO_GUI_CHILD="1")
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__]
    if not env.get("DISPLAY") and shutil.which("xvfb-run"):
        cmd = ["xvfb-run", "-a", "-s", "-screen 0 1600x1000x24"] + cmd
        env.pop("QT_QPA_PLATFORM", None)
    else:
        env.setdefault("QT_QPA_PLATFORM", "offscreen")
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    out = proc.stdout + proc.stderr
    assert "passed" in proc.stdout and "failed" not in proc.stdout and "error" not in proc.stdout.lower(), \
        "\n".join(out.splitlines()[-60:])


@pytest.fixture
def window():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from structstudio.app.document import Document
    from structstudio.app.mainwindow import MainWindow
    from structstudio.app.templates import build_model
    w = MainWindow(Document(build_model(structure="rc_frame", x_ordinates=(0, 8, 16), y_ordinates=(0, 6, 12))))
    w.resize(1400, 900)
    w.show()
    app.processEvents()
    yield w
    w.doc.dirty = False
    w.views.finalize()
    w.close()
    w.deleteLater()
    app.processEvents()


def _display(vp, x, y, z):
    vp.renderer.SetWorldPoint(x, y, z, 1.0)
    vp.renderer.WorldToDisplay()
    d = vp.renderer.GetDisplayPoint()
    return int(round(d[0])), int(round(d[1]))


def _click(vp, x, y, z, ctrl=False, double=False):
    vp.interactor.SetEventPosition(*_display(vp, x, y, z))
    vp.interactor.SetRepeatCount(1 if double else 0)
    vp.interactor.SetControlKey(1 if ctrl else 0)
    vp.style.InvokeEvent("LeftButtonPressEvent")
    vp.style.InvokeEvent("LeftButtonReleaseEvent")
    vp.interactor.SetControlKey(0)


@gui
def test_a_second_click_unselects(window):
    vp = window.views.viewports[0]
    vp.set_view("plan", story="Story1")
    window.views.set_active(vp)
    QtWidgets.QApplication.processEvents()
    z = window.doc.model.stories["Story1"].elevation
    st = window.state
    st.set_tool("select")
    hit_a = vp.pick(*_display(vp, 4, 0, z))  # (the beam along grid A, between x 0 and 8)
    hit_b = vp.pick(*_display(vp, 12, 0, z))
    assert hit_a and hit_b and hit_a[0] == "frame" and hit_a != hit_b
    _click(vp, 4, 0, z)
    assert st.frames == {hit_a[1]}
    _click(vp, 4, 0, z)  # (again: out of the selection)
    assert st.frames == set()
    _click(vp, 4, 0, z)
    _click(vp, 12, 0, z, ctrl=True)  # (Ctrl: added)
    assert st.frames == {hit_a[1], hit_b[1]}
    _click(vp, 12, 0, z)  # (a selected one clicked: only it goes, the other stays)
    assert st.frames == {hit_a[1]}
    _click(vp, 12, 0, z)  # (another object: only it, as before)
    assert st.frames == {hit_b[1]}
    _click(vp, 12, 0, z, double=True)  # (a double-click's second click: kept)
    assert st.frames == {hit_b[1]}
