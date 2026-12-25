"""What the program's windows leave behind (25 Dec 2026, Codex 4.5) - beside _close_rounds.py, which does it for the hinge windows.
Per round every window of a set is opened from its menu command in the running program, worked down to its innermost form and
left, innermost first, in one of four ways: OK, Cancel, Esc, the X - another one each round.

    python tests/unit/_ui_rounds.py tests/unit ROUNDS [springs | rebar | menus]

springs: the lists, forms, matrices and calculators of Spring Properties, up to four windows deep, and the three Assign windows.
rebar: the windows of the Detailing menu.  menus: every command of every menu that opens a window.

After each round: widgets and windows alive, threads, memory, and ``orphans``: widgets that belong to no window (no parent, not a
window themselves) - and which were found while a window stood open (``loose``), for those are the ones that can be left;
and ``errors``, the lines VTK has written of what went wrong."""
import collections
import gc
import json
import os
import sys
import tempfile
import threading
import time

sys.path[:0] = sys.argv[1:2]
ROUNDS = int(sys.argv[2]) if len(sys.argv) > 2 else 1
SET = sys.argv[3] if len(sys.argv) > 3 else "springs"
from PySide6 import QtCore, QtGui, QtTest, QtWidgets  # noqa: E402

import _close_rounds as CR  # noqa: E402  (its measure of memory)
from structstudio.app import main as MAIN  # noqa: E402
from structstudio.app.mainwindow import MainWindow  # noqa: E402
from structstudio.model import ShellSection  # noqa: E402
from test_springs_model import building  # noqa: E402

WAYS = ("accept", "reject", "escape", "close")
W = QtWidgets


def vtk_errors() -> int:
    """What VTK has said so far (25 Dec 2026: "wglMakeCurrent failed" went by unseen here, rounds before the program came down for it)."""
    path = os.path.join(os.path.dirname(MAIN.log_path()), "vtk-messages.log")
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8", errors="replace") as fh:
        return sum("ERR" in ln for ln in fh)


def button(text, nth=0):
    """Press the ``nth`` button whose words begin with ``text``."""
    def press(d):
        got = [b for b in d.findChildren(W.QPushButton) if b.isVisibleTo(d) and b.isEnabled() and b.text().replace("&", "").startswith(text)]
        if len(got) <= nth:
            raise AssertionError(f"{d.windowTitle()}: no button {text}")
        got[nth].click()
    return press


def row(name):
    def pick(d):
        d.table.selectRow(next(r for r in range(d.table.rowCount()) if name in [d.table.item(r, c).text() for c in range(
            d.table.columnCount()) if d.table.item(r, c)]))
    return pick


def link_type(t):
    def pick(d):
        d.on[0].setChecked(True)
        d.type[0].setCurrentIndex(d.type[0].findData(t))
    return pick


def other_way(d):
    d.by_link.toggle() if not d.by_link.isChecked() else d.by_values.toggle()


MOD = button("Modify/Show")
SPRINGS = [("define.point_springs", [MOD]), ("define.point_springs", [MOD, button("Link Properties"), button("Add New")]),
           ("define.line_springs", [MOD, other_way]), ("define.area_springs", [MOD, other_way]),
           ("define.area_springs", [MOD, button("From Soil Profile"), button("Soil Profiles"), MOD]),
           ("define.link_properties", [MOD, lambda d: d.coupled["k_matrix"][0].setChecked(True), button("Matrix")]), ("define.soil", [MOD]), ("define.soil", [button("Add New")])] + [
    ("define.link_properties", [MOD, link_type(t), lambda d: d.more[0].click()])
    for t in ("Gap", "Hook", "Wen", "Damper", "ElasticPP", "MultiLinear", "MultiLinearElastic")] + [
    ("assign.point_springs", []), ("assign.line_springs", []), ("assign.area_springs", [])]
PICK = {"assign.point_springs": ([], [], ["G"]), "assign.line_springs": (["GB"], [], []), "assign.area_springs": ([], ["MAT"], []),
        "design.concrete.add_beam": (["B0"], [], []), "design.concrete.add_column": (["C0"], [], []),
        "design.concrete.copy_beam": (["B0"], [], []), "design.concrete.copy_column": (["C0"], [], []),
        "detail.wall_rebar": ([], ["W"], []), "design.concrete.rebar_3d": ([], [], [])}
REBAR = [("design.concrete.add_beam", []), ("design.concrete.add_beam", [button("Manual Rebar")]), ("design.concrete.add_column", []),
         ("design.concrete.add_column", [button("Edit Bars")])] + [
    (c, []) for c in ("detail.wall_rebar", "design.concrete.copy_beam", "design.concrete.copy_column", "design.concrete.rebar_3d")]


def with_bars():
    """Two spans of a beam on three columns, with bars, and a wall."""
    from test_beam_hand_bars import _two
    m = _two([])
    m.add_shell_section(ShellSection("WS", next(iter(m.materials)), thickness=0.25))
    x = max(p.x for p in m.points.values()) + 4.0
    for n, (dx, z) in {"W1": (0, 0), "W2": (3, 0), "W3": (3, 3), "W4": (0, 3)}.items():
        m.add_point(x + dx, 0, z, name=n)
    m.add_area(["W1", "W2", "W3", "W4"], "WS", name="W", type="Wall")
    return m


MODEL = with_bars if SET == "rebar" else building


class Rounds(QtCore.QObject):
    def __init__(self, win, done):
        super().__init__(win)
        self.win, self.done, self.round, self.loose = win, done, 0, collections.Counter()
        self.failed = []
        if SET == "menus":
            skip = ("exit", "about", "check for update", "web", "recent", "(planned)", "new model", "open", "save", "close")
            self.steps = [(cid, []) for cid, a in win.menu_actions.items() if a.isEnabled() and not a.isCheckable()
                          and not a.property("planned") and not any(k in a.text().lower() for k in skip) and not cid.startswith("draw.")]
        else:
            self.steps = SPRINGS if SET == "springs" else REBAR
        QtCore.QTimer.singleShot(0, self._new)

    def _new(self):
        self.at, self.opened, self.t0, self.running = 0, 0, time.perf_counter(), False
        if self.round:  # (what a command changed: every round starts from the same model)
            self.win.doc.dirty = False
            self.win.doc.set_new(MODEL())
        QtCore.QTimer.singleShot(0, self._next)

    def _next(self):
        if self.at >= len(self.steps):
            QtCore.QTimer.singleShot(400, self._end)  # (past the last look at a window's place)
            return
        cid, plan = self.steps[self.at]
        self.at += 1
        self.now, self.plan, self.way, self.depth = cid, list(plan), WAYS[(self.at + self.round) % 4], 0
        if os.environ.get("UI_TRACE"):
            print("  ", cid, self.way, file=sys.stderr, flush=True)
        self.win.state.set_selection(*PICK.get(cid, ([], [], [])))
        self.running = True
        QtCore.QTimer.singleShot(0, self._drive)
        try:
            self.win.menu_actions[cid].trigger()
        except Exception as exc:  # noqa: BLE001 (said at the end)
            self.failed.append(f"{cid}: {type(exc).__name__} {exc}")
        self.running = False
        QtCore.QTimer.singleShot(0, self._after)

    def _after(self):
        """The windows that are not modal, and the tool the command left."""
        for d in W.QApplication.topLevelWidgets():
            if d.isVisible() and d is not self.win and isinstance(d, (W.QDialog, W.QMainWindow)):
                self._look(d)
                self._leave(d)
        self.win.state.set_tool("select")
        if self.now == "analyze.run":
            self._results()
        QtCore.QTimer.singleShot(0, self._next)

    def _results(self):
        """Left by Cancel, Esc or the X the analysis is stopped, and the windows of results then only say so: it is run once more, to its
        end, that every round opens them (until 25 Dec 2026 one round in four did: 121 windows, then 111)."""
        loop, w = QtCore.QEventLoop(), self.win
        for again in (False, True):
            if again:
                w.run_analysis()
            t = time.perf_counter()
            while w._worker is not None and w._worker.isRunning() and time.perf_counter() - t < 120:
                loop.processEvents(QtCore.QEventLoop.AllEvents, 50)
            loop.processEvents()
            if w.doc.results is not None:
                break
        for d in W.QApplication.topLevelWidgets():
            if d.isVisible() and d is not w and isinstance(d, W.QDialog):
                d.accept()
        if w.doc.results is None:
            self.failed.append("analyze.run: no results")

    def _drive(self):
        d = W.QApplication.activeModalWidget()
        if d is None:
            if self.running:  # (a progress bar in between, a message still to come)
                QtCore.QTimer.singleShot(20, self._drive)
            return
        if os.environ.get("UI_TRACE") and isinstance(d, W.QMessageBox):
            print("     says", d.text()[:150], file=sys.stderr, flush=True)
        if isinstance(d, (W.QMessageBox, W.QFileDialog, W.QInputDialog, W.QColorDialog, W.QProgressDialog)):
            QtCore.QTimer.singleShot(0, self._drive)
            d.reject()
            return
        self._look(d)
        if self.plan:
            QtCore.QTimer.singleShot(0, self._drive)
            step = self.plan.pop(0)
            try:
                step(d)
            except Exception as exc:  # noqa: BLE001
                self.failed.append(f"{self.now}: {type(exc).__name__} {exc}")
            return
        QtCore.QTimer.singleShot(0, self._drive)
        self._leave(d)

    def _look(self, d):
        """What is loose while a window stands open."""
        if os.environ.get("UI_TRACE"):
            print("     opened", type(d).__name__, d.windowTitle(), file=sys.stderr, flush=True)
        self.opened += 1
        for w in W.QApplication.topLevelWidgets():
            if w.parent() is None and not isinstance(w, (W.QDialog, W.QMainWindow, W.QMenu)) and w is not self.win and not w.isVisible() \
                    and w.windowType() == QtCore.Qt.Window and not isinstance(w, W.QListWidget):
                self.loose[f"{type(d).__name__} {d.windowTitle()}: {type(w).__name__}"] += 1
                if os.environ.get("UI_TRACE"):
                    print("     loose", type(w).__name__, repr(getattr(w, "text", str)()), w.toolTip()[:60], w.accessibleName(), [
                        type(h).__name__ + (" " + ",".join(map(str, list(h)[:4])) if isinstance(h, dict) else "") for h in gc.get_referrers(w)
                    ][:6], file=sys.stderr, flush=True)

    def _leave(self, d):
        way = self.way
        if way in ("accept", "reject") and hasattr(d, way):
            getattr(d, way)()
        elif way == "escape":
            QtTest.QTest.keyClick(d, QtCore.Qt.Key_Escape)
        else:
            d.close()
        if d.isVisible():  # (OK refused, or Esc not taken)
            d.reject() if hasattr(d, "reject") else d.close()
        if d.isVisible():
            d.hide()

    def _end(self):
        app = W.QApplication
        self.round += 1
        gc.collect()
        app.instance().sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        gc.collect()
        dead = collections.Counter()
        import shiboken6
        for o in gc.get_objects():
            if isinstance(o, W.QDialog) and not shiboken6.isValid(o):
                dead[type(o).__name__] += 1
        o = None  # noqa: F841 (the loop's last one)
        orphans = collections.Counter(type(w).__name__ for w in app.topLevelWidgets() if w.parent() is None and not isinstance(
            w, (W.QDialog, W.QMainWindow, W.QMenu)) and w.windowType() == QtCore.Qt.Window)
        kept = collections.Counter(type(w).__name__ for w in app.topLevelWidgets() if isinstance(w, W.QDialog) and not w.isVisible())
        print("round", json.dumps({"n": self.round, "windows": self.opened, "s": round(time.perf_counter() - self.t0, 1),
                                   "MB": round(CR.memory(), 1), "threads": threading.active_count(), "top_level": len(app.topLevelWidgets()),
                                   "widgets": len(app.allWidgets()), "errors": vtk_errors(), "orphans": dict(orphans), "kept": dict(kept), "dead": dict(dead)}),
              flush=True)
        if self.round < ROUNDS:
            self._new()
            return
        print("loose", json.dumps(self.loose, ensure_ascii=False), flush=True)
        print("failed", json.dumps(sorted(set(self.failed))), flush=True)
        self.win.doc.dirty = False
        self.done()


def run() -> int:
    show = MainWindow.show
    os.chdir(tempfile.mkdtemp())

    def shown(self):
        show(self)
        self.doc.set_new(MODEL())
        QtCore.QTimer.singleShot(300, lambda: setattr(self, "_rounds", Rounds(self, self.close)))
    MainWindow.show = shown
    MainWindow.offer_recovery = lambda self: None
    QtGui.QDesktopServices.openUrl = staticmethod(lambda *_: True)
    return MAIN.main(["studio", "--no-wizard"])


if __name__ == "__main__":
    rc = run()
    print("main", rc, "left", len(QtWidgets.QApplication.topLevelWidgets()), flush=True)
    sys.exit(rc)
