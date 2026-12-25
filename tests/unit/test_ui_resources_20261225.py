"""What the program's windows leave behind (25 Dec 2026, Codex's round 2: P1-01, and 4.5 of its list).

_ui_rounds.py opens the windows of a set in the running program and leaves them by OK, Cancel, Esc and the X in turn; after a round
as many windows, widgets and threads must be alive as after the one before.  By hand, any number of rounds:

    python tests/unit/_ui_rounds.py tests/unit 20 springs        (or rebar, menus)
"""
import gc
import json
import os
import shutil
import subprocess
import sys
import time
import weakref
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
from PySide6 import QtCore, QtWidgets  # noqa: E402

HERE = Path(__file__).resolve().parent
SCREEN = sys.platform == "win32" or shutil.which("xvfb-run")


@pytest.fixture(scope="module")
def app():
    yield QtWidgets.QApplication.instance() or QtWidgets.QApplication(["test"])


def settle():
    for _ in range(3):
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        QtWidgets.QApplication.processEvents()


# at least so many windows a round: the drive down to the nested forms worked
@pytest.mark.skipif(not SCREEN, reason="needs a screen (xvfb-run)")
@pytest.mark.parametrize("which, least", [("springs", 60), ("rebar", 8), ("menus", 90)])
def test_windows_leave_nothing_behind(tmp_path, which, least):
    cmd = [sys.executable, str(HERE / "_ui_rounds.py"), str(HERE), "3", which]
    if sys.platform != "win32":
        cmd = ["xvfb-run", "-a", "-s", "-screen 0 1600x1000x24"] + cmd
    env = dict(os.environ, HOME=str(tmp_path), XDG_CONFIG_HOME=str(tmp_path), LOCALAPPDATA=str(tmp_path), PYTHONPATH=str(HERE.parents[1]))
    env.pop("QT_QPA_PLATFORM", None)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1500, env=env, cwd=str(tmp_path))
    lines = r.stdout.splitlines()
    rounds = [json.loads(ln[6:]) for ln in lines if ln.startswith("round ")]
    failed = [json.loads(ln[7:]) for ln in lines if ln.startswith("failed ")]
    assert r.returncode == 0 and lines[-1] == "main 0 left 0" and failed == [[]], (r.returncode, r.stdout[-900:], r.stderr[-400:])
    a, b = rounds[1:]
    assert len(rounds) == 3 and min(k["windows"] for k in rounds) >= least
    assert (a["widgets"], a["top_level"], a["threads"]) == (b["widgets"], b["top_level"], b["threads"]), rounds
    assert [ln for ln in lines if ln.startswith("loose ")] == ["loose {}"]  # (no widget without a window while any stood open: none can be left)
    assert [k["errors"] for k in rounds] == [0, 0, 0], r.stderr[-900:]
    assert b["orphans"] == {} and b["MB"] < a["MB"] + 20, rounds


def test_the_window_guard_holds_no_closed_window(app):
    """A window closed and deleted while its place was still to be looked at again (60, 250 ms) is let go there and then, not when
    that time is up."""
    from structstudio.app import fit
    fit.install_guard(app)
    top = QtWidgets.QMainWindow()
    top.show()
    t = time.perf_counter()
    d = QtWidgets.QDialog(top)
    d.held = QtWidgets.QLabel("no parent")  # (what stayed on in Qt with it)
    dead, held = weakref.ref(d), weakref.ref(d.held)
    d.show()
    settle()
    d.close()
    d.deleteLater()
    del d
    settle()
    gc.collect()
    took = time.perf_counter() - t
    assert dead() is None and held() is None, f"after {took * 1000:.0f} ms"
    top.close()


def test_a_members_curve_leaves_no_input_loose(app):
    """(P1-01) Every input of a hinge's curve belongs to its box, whichever kind of member it shows; going through the kinds again and again
    makes nothing new, and all of it goes with the window."""
    from test_auto_hinge_options_20261222 import _mixed
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    from structstudio.design import hinge_limits as HL
    m = _mixed()
    a, b, _n = HL.recommended(m, list(m.frames))
    HL.assign_recommended(m, a, b)
    before = {id(w) for w in app.allWidgets()}
    w = HG.MemberCurve(Document(m))
    inside = set(map(id, w.findChildren(QtWidgets.QWidget)))
    for k in (*w.rows.values(), *w.row_labels.values(), w.facts):
        assert k.parent() is w.box and not k.isWindow()
    kinds, counts = set(), []
    for _ in range(3):
        for p in m.hinge_properties.values():
            if not HG.HL_own(p):
                continue
            w.show_for(p)
            for i in range(w.frame.count()):
                w.frame.setCurrentIndex(i)
            kinds.add(w.kind())
            shown = [k for k, r in w.rows.items() if not r.isHidden()]
            assert shown and all(not w.row_labels[k].isHidden() for k in shown)
        counts.append(len(w.findChildren(QtWidgets.QWidget)))
    assert kinds >= {"steel", "beam", "column"} and counts[0] == counts[1] == counts[2]
    assert len(inside) > 21
    del k, w
    gc.collect()
    settle()
    assert [x for x in app.topLevelWidgets() if id(x) not in before and x.parent() is None and type(x).__name__ in ("_Input", "QLabel")] == []


def test_a_button_made_by_a_helper_does_not_keep_its_window(app):
    """``b.clicked.connect(lambda _=False: slot())`` with ``slot`` = a method of the window: every spring window stayed in memory for it.
    A window whose method somebody else keeps is still left alone."""
    from structstudio.app import dialog_release
    dialog_release.install()

    def button(text, slot):
        b = QtWidgets.QPushButton(text)
        b.clicked.connect(lambda _=False: slot())
        return b

    class Form(QtWidgets.QDialog):
        def __init__(self, parent, keep=None):
            super().__init__(parent)
            QtWidgets.QVBoxLayout(self).addWidget(button("Add", self.add))
            if keep is not None:
                keep.append(button)
                slot = self.add
                keep.append(lambda: slot())

        def add(self):
            pass

    top = QtWidgets.QMainWindow()
    top.show()
    kept = []
    for keep, left in ((None, 0), (kept, 1)):
        d = Form(top, keep)
        QtCore.QTimer.singleShot(0, d.reject)
        d.exec()
        del d
        for _ in range(3):
            settle()
        assert len(top.findChildren(Form)) == left
    kept.clear()
    top.close()


def test_windows_replaced_by_another_are_gone(app):
    from structstudio.app.dialog_release import retire
    top = QtWidgets.QMainWindow()
    d = QtWidgets.QDialog(top)
    d.show()
    retire(d)
    assert not d.isVisible()
    settle()
    assert top.findChildren(QtWidgets.QDialog) == []
    retire(d)  # (gone already)
    retire(None)
