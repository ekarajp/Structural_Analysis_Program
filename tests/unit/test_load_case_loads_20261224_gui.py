"""24 Dec 2026 (Codex's second retest on Windows, B8, C): the loads of a time history whole as its form opens on a small screen
- 1366 x 768 at 125 % (1093 x 614 points) and at 150 % (911 x 512) - and the program started with an option, a model or both."""
import json
import os
import shutil
import subprocess
import sys

import pytest

CHILD = os.environ.get("STRUCTSTUDIO_GUI_CHILD") == "1"
gui = pytest.mark.skipif(not CHILD, reason="runs in the child interpreter (test_gui_in_subprocess)")
core = pytest.mark.skipif(CHILD, reason="parent only")
HERE = os.path.dirname(os.path.abspath(__file__))


@core
@pytest.mark.parametrize("screen", ["1093x614", "911x512", "1920x1080"])
def test_gui_in_subprocess(screen):
    pytest.importorskip("PySide6.QtWidgets")
    if os.environ.get("DISPLAY") is None and not shutil.which("xvfb-run") and sys.platform != "win32":
        pytest.skip("needs a screen (xvfb-run)")
    env = dict(os.environ, STRUCTSTUDIO_GUI_CHILD="1")
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__]
    if shutil.which("xvfb-run"):
        cmd = ["xvfb-run", "-a", "-s", f"-screen 0 {screen}x24"] + cmd
        env.pop("QT_QPA_PLATFORM", None)
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    lines = [ln for ln in (proc.stdout + proc.stderr).splitlines() if "WARN|" not in ln]
    assert "passed" in proc.stdout and "failed" not in proc.stdout and "error" not in proc.stdout.lower(), "\n".join(lines[-60:])


@pytest.fixture(scope="module")
def app():
    from PySide6 import QtWidgets

    from structstudio.app import fit
    from structstudio.app.main import start_look
    start_look()
    a = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    fit.install_guard(a)
    return a


def _wait(app, n=8):
    from PySide6 import QtTest
    for _ in range(n):
        app.processEvents()
        QtTest.QTest.qWait(5)


@gui
@pytest.mark.parametrize("method", ["DirectIntegration", "FNA"])
@pytest.mark.parametrize("points", [9, 11])
def test_the_loads_are_whole_as_the_form_opens(app, method, points):
    """Every header with its unit in sight without scrolling, OK and Cancel too; the same when opened again."""
    from PySide6 import QtCore, QtGui, QtWidgets

    import test_time_history_independent_20261223 as T
    from structstudio.app.dialogs import DefineDialog
    from structstudio.app.document import Document
    from structstudio.model.nonlinear import TimeHistoryLoad
    m, _top = T._cantilever(T.MY)
    T._motion(m, 8.0)
    m.add_time_history_case("TH0", [TimeHistoryLoad("Acceleration", "UX", "GM", 9.80665)], method=method, n_steps=3, dt=0.01)
    was = app.font()
    app.setFont(QtGui.QFont(was.family(), points))
    try:
        sizes = []
        for _again in range(2):
            d = DefineDialog(Document(m), "load_cases", "Load Cases", lambda n, _m: None)
            d.show()
            d.list.setCurrentItem(d.list.findItems("TH0", QtCore.Qt.MatchExactly)[0])
            _wait(app)
            t = d.form.editors["loads"].table
            hh, fm = t.horizontalHeader(), t.horizontalHeader().fontMetrics()
            assert t.horizontalScrollBar().maximum() == 0, (t.horizontalScrollBar().maximum(), t.viewport().width())
            scroll = t
            while not isinstance(scroll, QtWidgets.QScrollArea):
                scroll = scroll.parentWidget()
            for c, text in enumerate(["Type", "Name", "Function", "Scale [m/s2]", "Angle [deg]"]):
                assert t.horizontalHeaderItem(c).text() == text
                x0 = hh.sectionViewportPosition(c)
                assert hh.sectionSize(c) >= fm.horizontalAdvance(text) + 6
                for x in (x0, x0 + hh.sectionSize(c) - 1):
                    assert scroll.viewport().rect().contains(hh.viewport().mapTo(scroll.viewport(), QtCore.QPoint(x, 3))), text
            assert scroll.horizontalScrollBar().maximum() == 0
            room = d.screen().availableGeometry()
            for b in d.findChildren(QtWidgets.QDialogButtonBox)[-1].buttons():
                p = b.mapToGlobal(b.rect().bottomRight())
                assert room.contains(p) and d.frameGeometry().contains(p), b.text()
            sizes.append(d.size())
            if os.environ.get("SHOT"):
                d.grab().save(f"{os.environ['SHOT']}-{method}-{points}-{room.width()}.png")
            d.reject()
            _wait(app)
        assert sizes[0] == sizes[1]
    finally:
        app.setFont(was)


START = """
import json, sys
from PySide6 import QtCore, QtWidgets
from structstudio.app import main as MAIN
from structstudio.app.mainwindow import MainWindow
seen = {"import": [], "box": []}
MainWindow.offer_recovery = lambda self: None
MainWindow.import_csi = lambda self, path, **k: seen["import"].append(path)
MainWindow.show_start_page = lambda self: seen.update(start=True)
for kind in ("critical", "warning"):
    setattr(QtWidgets.QMessageBox, kind, lambda *a, **k: seen["box"].append(a[2]))
show = MainWindow.show
def shown(self):
    show(self)
    QtCore.QTimer.singleShot(300, lambda: (seen.update(points=len(self.doc.model.points)), self.close()))
MainWindow.show = shown
rc = MAIN.main(["studio"] + json.loads(sys.argv[1]))
print("seen", json.dumps(seen))
sys.exit(rc)
"""


@core
@pytest.mark.parametrize("words,opened,wizard", [(["--no-wizard"], False, False), (["MODEL"], True, False), (["--no-wizard", "MODEL"], True, False),
                                                 (["MODEL", "--no-wizard"], True, False), ([], False, True)])
def test_the_program_started_with_an_option_a_model_or_both(tmp_path, words, opened, wizard):
    if sys.platform != "win32" and not shutil.which("xvfb-run"):
        pytest.skip("needs a screen (xvfb-run)")
    sys.path.insert(0, HERE)
    import test_time_history_independent_20261223 as T
    m, _top = T._cantilever(T.MY)
    path = str(tmp_path / "a model.ssj.json")
    m.to_json(path)
    cmd = [sys.executable, "-c", START, json.dumps([path if w == "MODEL" else w for w in words])]
    if sys.platform != "win32":
        cmd = ["xvfb-run", "-a", "-s", "-screen 0 1600x1000x24"] + cmd
    env = dict(os.environ, HOME=str(tmp_path), XDG_CONFIG_HOME=str(tmp_path), LOCALAPPDATA=str(tmp_path),
               PYTHONPATH=os.path.dirname(os.path.dirname(HERE)))
    env.pop("QT_QPA_PLATFORM", None)
    env.pop("STRUCTSTUDIO_GUI_CHILD", None)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=env, cwd=str(tmp_path))
    line = next((ln for ln in r.stdout.splitlines() if ln.startswith("seen ")), None)
    assert r.returncode == 0 and line, (r.returncode, r.stderr[-600:])
    seen = json.loads(line[5:])
    assert seen["import"] == [] and seen["box"] == [] and bool(seen.get("start")) == wizard
    assert (seen["points"] == len(m.points)) == opened
