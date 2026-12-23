"""23 Dec 2026 (Codex's retest, P2-01): at 1366 x 768 and 125 % (1093 x 614 points) the time history's load table showed "Sca" and
"Angl": columns shared the width whatever their headers were.  Headers whole, what is chosen in a cell too, the table scrolling
sideways when there is no room; OK and Cancel in sight; a window opens as it was left."""
import os
import shutil
import subprocess
import sys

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
        cmd = ["xvfb-run", "-a", "-s", "-screen 0 1093x614x24"] + cmd
        env.pop("QT_QPA_PLATFORM", None)
    else:
        env.setdefault("QT_QPA_PLATFORM", "offscreen")
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    lines = [ln for ln in (proc.stdout + proc.stderr).splitlines() if "WARN|" not in ln]
    assert "passed" in proc.stdout and "failed" not in proc.stdout and "error" not in proc.stdout.lower(), \
        "\n".join(lines[-60:])


@pytest.fixture(scope="module")
def app():
    from PySide6 import QtWidgets

    from structstudio.app import fit
    a = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    fit.install_guard(a)
    return a


def _wait(app, n=6):
    from PySide6 import QtTest
    for _ in range(n):
        app.processEvents()
        QtTest.QTest.qWait(5)


def _whole(t):
    """Every header and every widget of the table has the width it needs; the columns fill the table."""
    hh = t.horizontalHeader()
    fm = hh.fontMetrics()
    for c in range(t.columnCount()):
        text = t.horizontalHeaderItem(c).text()
        assert t.columnWidth(c) >= fm.horizontalAdvance(text) + 6, (text, t.columnWidth(c))
        assert t.horizontalHeaderItem(c).toolTip()
        w = t.cellWidget(0, c) if t.rowCount() else None
        if w is not None:
            assert t.columnWidth(c) >= min(w.sizeHint().width(), 180), text
    assert sum(t.columnWidth(c) for c in range(t.columnCount())) >= t.viewport().width() - 1


NAMES = ["LAT", "A pattern with a long name of its own", "แรงแผ่นดินไหวทิศทาง X ชั้นหลังคา"]


@gui
@pytest.mark.parametrize("points", [0, 14])
@pytest.mark.parametrize("width", [1000, 460, 260])
def test_the_time_history_loads(app, width, points):
    from PySide6 import QtGui

    from structstudio.app.panels import TimeLoadTable
    w = TimeLoadTable([], NAMES, ["Ramp", "บันทึกคลื่นแผ่นดินไหว 2475 ปี"], "m/s2")
    if points:
        w.setFont(QtGui.QFont(app.font().family(), points))
    w.resize(width, 200)
    w.show()
    w.add_row()
    _wait(app)
    _whole(w.table)
    if width == 260:
        assert w.table.horizontalScrollBar().maximum() > 0  # (to be reached, not cut)
    w.close()


@gui
def test_the_other_small_tables(app):
    from structstudio.app.panels import ModeLoadTable, ScaleTable
    for w in (ModeLoadTable([], ["MODAL"], {"MODAL": 12}), ScaleTable({}, NAMES)):
        w.resize(240, 200)
        w.show()
        w.add_row()
        _wait(app)
        _whole(w.table)
        w.close()


@gui
def test_the_fibers_window_on_the_small_screen(app):
    """Its buttons in sight, its tables' headers whole."""
    from PySide6 import QtWidgets
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    from test_fiber_hinge_independent_20261223 import _model
    doc = Document(_model(typed=True, cells=8))
    d = HG.FibersDialog(doc, None, doc.model.hinge_properties["H"].fibers)
    d.show()
    _wait(app)
    room = d.screen().availableGeometry()
    assert d.frameGeometry().width() <= room.width() and d.frameGeometry().height() <= room.height()
    _whole(d.tab)
    bb = d.findChildren(QtWidgets.QDialogButtonBox)[-1]
    for b in bb.buttons():
        p = b.mapToGlobal(b.rect().bottomRight())
        assert d.frameGeometry().contains(p) and room.contains(p), b.text()
    d.close()


@gui
def test_a_window_opens_as_it_was_left(app):
    from PySide6 import QtCore

    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    from test_fiber_hinge_independent_20261223 import _model
    doc = Document(_model())

    def opened():
        d = HG.GeneratedHingesDialog(doc.model)
        d.show()
        _wait(app)
        return d
    a = opened()
    first = a.size()
    a.close()
    b = opened()
    assert b.size() == first  # (nobody touched it: as it opens)
    b.resize(700, 420)
    b.move(40, 30)
    _wait(app)
    was = QtCore.QRect(b.pos(), b.size())
    b.close()
    _wait(app)
    c = opened()
    assert (c.size(), c.pos()) == (was.size(), was.topLeft())
    c.move(5000, 5000)  # (a screen that is gone)
    c.close()
    _wait(app)
    e = opened()
    assert e.screen().availableGeometry().contains(e.frameGeometry().center())
    e.close()
