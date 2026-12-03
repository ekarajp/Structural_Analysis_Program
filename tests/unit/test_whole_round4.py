"""Whole-program audit of 2026-12-03, round 4: the Select menu and hidden objects.

* Select All and Invert act on what the active window shows (Invert took the whole model:
  hidden objects selected, then Delete removed what was not seen);
* Select by type / property / group / label / story take the whole model, as named, and
  the status bar says how many of them the window hides;
* Delete asks before removing hidden objects (Yes: all, No: only those shown, Cancel)."""
import os
import shutil
import subprocess
import sys
from unittest.mock import patch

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
    from structstudio.app.document import Document
    from structstudio.app.mainwindow import MainWindow
    from structstudio.app.templates import new_building
    doc = Document(new_building(x_spacings=(6, 6), y_spacings=(5,), story_heights=(3.5, 3.5), grid_only=False))
    w = MainWindow(doc, QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.IniFormat))
    w.resize(1300, 850)
    w.show()
    app.processEvents()
    yield w
    w.doc.dirty = False
    w.views.finalize()
    w.close()
    w.deleteLater()
    app.processEvents()


def _3d(win, app):
    vp = next(v for v in win.views.viewports if v.config.kind == "3d")
    win.views.set_active(vp)
    app.processEvents()
    return vp


def _hide_columns(win, vp):
    m = win.doc.model
    cols = {f.name for f in m.frames.values() if f.type == "Column"}
    vp._set_hidden(cols, set(), set())
    return cols


@gui
def test_select_all_and_invert_leave_hidden_objects_alone(win, app):
    vp = _3d(win, app)
    m = win.doc.model
    cols = _hide_columns(win, vp)
    st = win.state
    win.menu_actions["select.add.all"].trigger() if "select.add.all" in win.menu_actions else vp.select_all()
    assert st.frames and not (st.frames & cols)
    st.set_selection([next(iter(set(m.frames) - cols))])
    one = set(st.frames)
    win.menu_actions["select.invert"].trigger()
    assert not (st.frames & cols)  # (was: every hidden column selected)
    assert st.frames == set(m.frames) - cols - one
    # a hidden object already selected (by group, say) is not dropped by Invert either
    c = next(iter(cols))
    st.set_selection([c])
    win.menu_actions["select.invert"].trigger()
    assert c in st.frames and st.frames - {c} == set(m.frames) - cols


@gui
def test_select_by_property_takes_the_whole_model_and_says_what_is_hidden(win, app):
    from structstudio.app import dialogs
    vp = _3d(win, app)
    m = win.doc.model
    cols = _hide_columns(win, vp)
    sec = m.frames[next(iter(cols))].section
    st = win.state
    st.clear_selection()

    class Pick:
        def __init__(self, *a, **k):
            pass

        def exec(self):
            return 1

        def values(self):
            return [sec]
    with patch.object(dialogs, "MultiChoiceDialog", Pick):
        win.select_by_property("add", "frame_section")
    with_sec = {f.name for f in m.frames.values() if f.section == sec}
    assert st.frames == with_sec and cols & with_sec
    msg = win.statusBar().currentMessage()
    assert f"{len(cols & with_sec)} of them hidden" in msg


@gui
@pytest.mark.parametrize("answer, expect", [("No", "shown"), ("Yes", "all"), ("Cancel", "none")])
def test_delete_asks_before_removing_hidden_objects(win, app, answer, expect):
    from PySide6 import QtWidgets
    vp = _3d(win, app)
    m = win.doc.model
    cols = _hide_columns(win, vp)
    beams = {f.name for f in m.frames.values() if f.type == "Beam"}
    st = win.state
    st.set_selection(cols | beams)
    asked = []
    B = QtWidgets.QMessageBox
    with patch.object(B, "question", lambda *a, **k: asked.append(a[2]) or getattr(B, answer)):
        st.delete_selected()
    assert asked and f"{len(cols)} of the" in asked[0] and "hidden" in asked[0]
    left = set(m.frames)
    if expect == "shown":
        assert cols <= left and not (beams & left)
    elif expect == "all":
        assert not (cols & left) and not (beams & left)
    else:
        assert (cols | beams) <= left


@gui
def test_delete_of_shown_objects_only_does_not_ask(win, app):
    from PySide6 import QtWidgets
    vp = _3d(win, app)
    m = win.doc.model
    _hide_columns(win, vp)
    beams = {f.name for f in m.frames.values() if f.type == "Beam"}
    win.state.set_selection(beams)
    with patch.object(QtWidgets.QMessageBox, "question", lambda *a, **k: pytest.fail("asked")):
        win.state.delete_selected()
    assert not (beams & set(m.frames))


@gui
def test_invert_in_a_plan_stays_in_that_plan(win, app):
    m = win.doc.model
    vp = next(v for v in win.views.viewports if v.config.kind == "plan")
    win.views.set_active(vp)
    vp.set_view("plan", story="Story1")
    app.processEvents()
    st = win.state
    st.clear_selection()
    win.menu_actions["select.invert"].trigger()
    on1 = {f.name for f in m.frames.values() if f.story == "Story1" and f.type == "Beam"}
    other = {f.name for f in m.frames.values() if f.story == "Story2"}
    assert on1 <= st.frames and not (st.frames & other)  # (was: the whole model)
