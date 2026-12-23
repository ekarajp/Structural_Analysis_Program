"""Run by test_program_closes_20261223: the program itself (main), every hinge window opened, turned, switched and closed in
its ways, some just before the program is; prints what it did and ends with the program's own exit code."""
import sys

from PySide6 import QtCore, QtTest, QtWidgets

sys.path[:0] = sys.argv[1:2]
from structstudio.app import hinge_dialogs as HG  # noqa: E402
from structstudio.app import main as MAIN  # noqa: E402
from structstudio.app.document import Document  # noqa: E402
from structstudio.app.mainwindow import MainWindow  # noqa: E402
from structstudio.api import analyze  # noqa: E402

ROUNDS = int(sys.argv[2])
WAYS = ("accept", "reject", "escape", "close")


def _models():
    from test_hinge_windows_screens_20261222 import _windows
    from test_time_history_independent_20261223 import _frame, _motion
    from structstudio.model.nonlinear import TimeHistoryLoad
    from structstudio.design import hinge_limits as HL
    from test_auto_hinge_options_20261222 import _mixed
    m = _mixed()
    a, b, _n = HL.recommended(m, list(m.frames))
    HL.assign_recommended(m, a, b)
    for k in ("M3", "P", "V2", "P-M3", "M2-M3", "PARS", "PMM"):
        p = HG.default_hinge("U " + k, "user", "M3" if k == "PMM" else k, m.units)
        if k == "PMM":
            p.dof, p.fiber_from_member, p.table, p.yield_from_member = k, True, {}, False
        m.hinge_properties[p.name] = p
    t, top = _frame(1, 1)
    _motion(t, 20.0)
    t.add_time_history_case("TH", [TimeHistoryLoad("Acceleration", "UX", "GM", 1.0)], n_steps=200, dt=0.01, damping="None",
                            geometric_nonlinearity="None", monitor_points=[top])
    return Document(m), t, _windows


def _leave(d, way):
    if way in ("accept", "reject"):
        getattr(d, way)()
    elif way == "escape":
        QtTest.QTest.keyClick(d, QtCore.Qt.Key_Escape)
    else:
        d.close()  # (the window's X, Alt+F4)
    if d.isVisible():
        d.reject()


def _work(win):
    app = QtWidgets.QApplication.instance()
    # a question a form asks is answered by its default
    asks = QtCore.QTimer(win)
    asks.timeout.connect(lambda: isinstance(app.activeModalWidget(), QtWidgets.QMessageBox) and app.activeModalWidget().reject())
    asks.start(50)
    try:
        doc, t, windows = _models()
        d2 = Document(t)
        d2.results = analyze(t, ["TH"])
        n = 0
        for r in range(ROUNDS):
            forms = [(k, f) for k, f in windows(doc)] + [("results", lambda: HG.HingeResultsDialog(d2, win))]
            for i, (name, make) in enumerate(forms):
                d = make()
                if d.parent() is None and i % 2:
                    d.setParent(win, d.windowFlags())

                def turn(d=d, way=WAYS[(i + r) % 4]):
                    for p in d.findChildren(QtWidgets.QWidget):
                        if hasattr(p, "az") and p.isVisible():  # (a 3D view)
                            at = QtCore.QPoint(p.width() // 2, p.height() // 2)
                            QtTest.QTest.mousePress(p, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, at)
                            QtTest.QTest.mouseMove(p, at + QtCore.QPoint(30, 12))
                            QtTest.QTest.mouseRelease(p, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, at + QtCore.QPoint(30, 12))
                    if isinstance(d, HG.HingeResultsDialog):
                        d.table.selectRow(0)
                    _leave(d, way)
                QtCore.QTimer.singleShot(0, turn)
                d.exec()
                n += 1
        print("windows", n, flush=True)
    except Exception:  # noqa: BLE001 (said, and the exit code is not 0)
        import traceback
        traceback.print_exc()
        app.exit(5)
        return
    win.close()


show = MainWindow.show


def shown(self):
    show(self)
    QtCore.QTimer.singleShot(200, lambda: _work(self))


MainWindow.show = shown
MainWindow.offer_recovery = lambda self: None
rc = MAIN.main(["studio", "--no-wizard"])
print("main", rc, "left", len(QtWidgets.QApplication.topLevelWidgets()), flush=True)
sys.exit(rc)
