"""How the program holds out over many rounds of its hinge windows (23 Dec 2026, Codex's retest, P1-04) - a new harness beside
_close_program.py, which opens them all within one event.  Each window here is a step of the event loop of its own, as a person
opens them, so what is measured is the program's: per round the time, the longest the loop stood still and in which window,
memory, threads, windows and widgets alive; then the exit code.

    python tests/unit/_close_rounds.py tests/unit ROUNDS [main | own | bare]

main: through structstudio.app.main, which ends with shut_down.  own: a QApplication of a harness's own that calls shut_down in
its ``finally`` - what a harness has to do, for a form without a parent is nobody's to delete before the interpreter ends - and lets go of
closed forms as the program does (dialog_release.install, which MainWindow calls).  bare: own without that install, as it was
until 24 Dec 2026: what the program's release of closed forms is worth.

First line, ``start``: seconds from the start to the first round (of it: the models analysed) and what
window, if any, stood open over the program's own."""
import gc
import json
import sys
import threading
import time

from PySide6 import QtCore, QtTest, QtWidgets

sys.path[:0] = sys.argv[1:2]
ROUNDS = int(sys.argv[2]) if len(sys.argv) > 2 else 1
MODE = sys.argv[3] if len(sys.argv) > 3 else "main"
import _close_program_models as M  # noqa: E402
from structstudio.app import hinge_dialogs as HG  # noqa: E402
from structstudio.app import main as MAIN  # noqa: E402
from structstudio.app.mainwindow import MainWindow  # noqa: E402

T0 = time.perf_counter()
WAYS = ("accept", "reject", "escape", "close")


def memory() -> float:
    """MB in use by the process (no package needed)."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                                               "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
        c = Counters(cb=ctypes.sizeof(Counters))
        k = ctypes.WinDLL("kernel32")
        k.GetCurrentProcess.restype = wintypes.HANDLE
        k.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return c.WorkingSetSize / 2 ** 20
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * 4096 / 2 ** 20


class Rounds(QtCore.QObject):
    def __init__(self, win, done):
        super().__init__(win)
        self.win, self.done = win, done
        t = time.perf_counter()
        self.doc, self.d2, self.windows = M.ready()
        print("start", json.dumps({"mode": MODE, "to_first_round_s": round(time.perf_counter() - T0, 2),
                                   "of_it_models_s": round(time.perf_counter() - t, 2),
                                   "modal": type(QtWidgets.QApplication.activeModalWidget()).__name__}), flush=True)
        self.round = self.at = 0
        self.beat = QtCore.QTimer(self)
        self.beat.timeout.connect(self._beat)
        self.now = "start"
        self.asks = QtCore.QTimer(self)  # (a question a form asks is answered by its default)
        self.asks.timeout.connect(self._answer)
        self.asks.start(50)
        self._new()

    def _answer(self):
        w = QtWidgets.QApplication.activeModalWidget()
        if isinstance(w, QtWidgets.QMessageBox):
            w.reject()

    def _beat(self):
        t = time.perf_counter()
        if t - self.last > self.still[0]:
            self.still = (t - self.last, self.now)
        self.last = t

    def _new(self):
        self.forms = [(k, f) for k, f in self.windows(self.doc)] + [("results", lambda: HG.HingeResultsDialog(self.d2, self.win))]
        self.at, self.t0, self.last, self.still = 0, time.perf_counter(), time.perf_counter(), (0.0, "")
        self.beat.start(10)
        QtCore.QTimer.singleShot(0, self._next)

    def _next(self):
        try:
            if self.at >= len(self.forms):
                self._end()
                return
            i, (name, make) = self.at, self.forms[self.at]
            self.at += 1
            self.now = name
            d = self.form = make()
            self.way = WAYS[(i + self.round) % 4]
            if d.parent() is None:  # (in the program every form has the window it was opened from)
                d.setParent(self.win, d.windowFlags())
            QtCore.QTimer.singleShot(0, self._turn)
            d.exec()
        except Exception:  # noqa: BLE001 (said, and the exit code is not 0)
            import traceback
            traceback.print_exc()
            QtWidgets.QApplication.instance().exit(5)
            return
        QtCore.QTimer.singleShot(0, self._next)

    def _turn(self):
        d, way = self.form, self.way
        self.form = None  # (nothing here holds it: whether it is let go is the program's doing)
        for p in d.findChildren(QtWidgets.QWidget):
            if hasattr(p, "az") and p.isVisible():  # (a 3D view)
                at = QtCore.QPoint(p.width() // 2, p.height() // 2)
                QtTest.QTest.mousePress(p, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, at)
                QtTest.QTest.mouseMove(p, at + QtCore.QPoint(30, 12))
                QtTest.QTest.mouseRelease(p, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, at + QtCore.QPoint(30, 12))
        if isinstance(d, HG.HingeResultsDialog):
            d.table.selectRow(0)
        if way in ("accept", "reject"):
            getattr(d, way)()
        elif way == "escape":
            QtTest.QTest.keyClick(d, QtCore.Qt.Key_Escape)
        else:
            d.close()  # (the window's X, Alt+F4)
        if d.isVisible():
            d.reject()

    def _end(self):
        self.beat.stop()
        took = time.perf_counter() - self.t0
        gc.collect()
        app = QtWidgets.QApplication
        app.instance().sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        self.round += 1
        print("round", json.dumps({"n": self.round, "windows": len(self.forms), "s": round(took, 2), "longest_still_s": round(self.still[0], 3),
                                   "in": self.still[1], "MB": round(memory(), 1), "threads": threading.active_count(),
                                   "top_level": len(app.topLevelWidgets()), "widgets": len(app.allWidgets())}), flush=True)
        if self.round < ROUNDS:
            self._new()
        else:
            self.done()


def by_main() -> int:
    show = MainWindow.show

    def shown(self):
        show(self)
        QtCore.QTimer.singleShot(200, lambda: setattr(self, "_rounds", Rounds(self, self.close)))
    MainWindow.show = shown
    MainWindow.offer_recovery = lambda self: None
    return MAIN.main(["studio", "--no-wizard"])


def by_own() -> int:
    app = QtWidgets.QApplication(["studio"])
    if MODE != "bare":
        from structstudio.app import dialog_release
        dialog_release.install()
    left = [QtWidgets.QWidget()]
    left[0].show()
    try:
        r = Rounds(left[0], app.quit)
        return app.exec() if r is not None else 5
    finally:
        print("before shut_down", len(app.topLevelWidgets()), flush=True)
        r = None
        MAIN.shut_down(app, left)


if __name__ == "__main__":
    rc = by_main() if MODE == "main" else by_own()
    print("main", rc, "left", len(QtWidgets.QApplication.topLevelWidgets()), flush=True)
    sys.exit(rc)
