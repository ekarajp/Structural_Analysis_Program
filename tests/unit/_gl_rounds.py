"""The OpenGL contexts of the program's windows (25 Dec 2026, Codex P0 and P3-02): Rebar 3D opened and left - OK, Cancel, Esc, the X -
beside the model windows, on a real screen.

    python tests/unit/_gl_rounds.py tests/unit ROUNDS

A round leaves Rebar 3D in the four ways.  Before and after each: the buffers, textures, programs and vertex arrays of every model window
are still its own (``lost``: those that are gone), its picture is what it was, Rebar 3D itself showed something.  Between them the tools
Select and Draw Frame, the undeformed and the deformed shape, plan / elevation / 3-D, one to four windows, a window taken out and put
back, another model.  ``errors``: what VTK said (vtk-messages.log and this process) - none may be said."""
import ctypes
import gc
import json
import os
import sys
import tempfile
import threading
import time

sys.path[:0] = sys.argv[1:2]
ROUNDS = int(sys.argv[2]) if len(sys.argv) > 2 else 1
import numpy as np  # noqa: E402
from PySide6 import QtCore, QtGui, QtTest, QtWidgets  # noqa: E402
from vtkmodules.util.numpy_support import vtk_to_numpy  # noqa: E402
from vtkmodules.vtkRenderingCore import vtkWindowToImageFilter  # noqa: E402

import _close_rounds as CR  # noqa: E402  (its measure of memory)
from structstudio.app import main as MAIN  # noqa: E402
from structstudio.app.mainwindow import MainWindow  # noqa: E402
from structstudio.app.rebar_3d_view import Rebar3DWindow  # noqa: E402

W = QtWidgets


def vtk_errors() -> int:
    """What VTK has said so far."""
    path = os.path.join(os.path.dirname(MAIN.log_path()), "vtk-messages.log")
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8", errors="replace") as fh:
        return sum("ERR" in ln for ln in fh)


WAYS = ("accept", "reject", "escape", "close")
KINDS = ("glIsBuffer", "glIsTexture", "glIsProgram", "glIsVertexArray")
_GL = {}


def gl(name):
    """An OpenGL function of the context current now (the same for all contexts of a driver)."""
    if name not in _GL:
        if sys.platform == "win32":
            lib = ctypes.WinDLL("opengl32")
            lib.wglGetProcAddress.restype, lib.wglGetProcAddress.argtypes = ctypes.c_void_p, [ctypes.c_char_p]
            at = lib.wglGetProcAddress(name.encode())
            f = ctypes.WINFUNCTYPE(ctypes.c_ubyte, ctypes.c_uint)(at) if at else getattr(lib, name)
        else:
            f = getattr(ctypes.CDLL("libGL.so.1"), name)
        if not hasattr(f, "restype") or f.restype is not ctypes.c_ubyte:
            f.restype, f.argtypes = ctypes.c_ubyte, [ctypes.c_uint]
        _GL[name] = f
    return _GL[name]


def names(vp):
    vp.vtk_widget.GetRenderWindow().MakeCurrent()
    return {k: {i for i in range(1, 3000) if gl(k)(i)} for k in KINDS}


def picture(rw):
    f = vtkWindowToImageFilter()
    f.SetInput(rw)
    f.ReadFrontBufferOff()
    f.Update()
    return vtk_to_numpy(f.GetOutput().GetPointData().GetScalars()).copy()


def with_bars():
    from test_beam_hand_bars import _two
    m = _two([])
    m.add_load_pattern("LP", "Other")
    m.add_linear_static_case("LP")
    m.add_frame_distributed_load("B0", "LP", 10.0)
    return m


class Ends(QtCore.QObject):
    """When Qt is about to destroy the native window of a picture: is its context still there?"""

    def __init__(self, vtk_widget, said):
        super().__init__(W.QApplication.instance())
        self.rw, self.said = vtk_widget.GetRenderWindow(), said
        vtk_widget.windowHandle().installEventFilter(self)

    def eventFilter(self, obj, ev):
        if ev.type() == QtCore.QEvent.PlatformSurface \
                and ev.surfaceEventType() == QtGui.QPlatformSurfaceEvent.SurfaceAboutToBeDestroyed:
            self.said.append(bool(self.rw.GetInitialized()))
            self.rw = None
            self.deleteLater()
        return False


class Rounds:
    def __init__(self, win):
        self.win, self.bad = win, []

    def wait(self, ms=60):
        QtTest.QTest.qWait(ms)

    def views(self):
        return self.win.views.visible_viewports()

    def check(self, what, ok, said=""):
        if not ok:
            self.bad.append(f"{what} {said}".strip())

    def leave(self, way, during=None):
        """Rebar 3D opened, looked at and left; the model windows looked at before and after."""
        win, app = self.win, W.QApplication.instance()
        win.menu_actions["design.concrete.rebar_3d"].trigger()
        self.wait(150)
        d = next(w for w in app.topLevelWidgets() if isinstance(w, Rebar3DWindow) and w.isVisible())
        d._render()
        self.check(way, picture(d.vtk.GetRenderWindow()).std() > 1.0, "Rebar 3D shows nothing")
        for v in self.views():
            v.render()
        before = [(v, names(v), picture(v.vtk_widget.GetRenderWindow())) for v in self.views()]
        self.check(way, sum(map(len, before[0][1].values())) > 0, "no OpenGL names read")
        late = []
        Ends(d.vtk, late)
        if way == "escape":
            QtTest.QTest.keyClick(d, QtCore.Qt.Key_Escape)
        else:
            getattr(d, way)()
        self.check(way, not d.isVisible(), "still there")
        del d
        before[self.at % len(before)][0].render()  # (another context current while Qt deletes the window: as on Windows)
        app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        self.check(way, late == [False], f"the context at the native window's end: {late} (False: let go before)")
        if self.at % 2:
            gc.collect()
        for v, n, p in before:
            now = names(v)
            lost = {k: len(n[k] - now[k]) for k in KINDS if n[k] - now[k]}
            v.render()
            q = picture(v.vtk_widget.GetRenderWindow())
            other = 100.0 * float((p != q).any(axis=1).mean()) if p.shape == q.shape else 100.0
            self.check(way, not lost, f"lost in a model window: {lost}")
            self.check(way, other < 0.5 and q.std() > 1.0, f"a model window's picture: {other:.1f} % other, std {q.std():.1f}")
        self.at += 1

    def shown(self, what):
        """Every model window has a picture."""
        self.wait(120)
        for v in self.views():
            v.render()
            self.check(what, picture(v.vtk_widget.GetRenderWindow()).std() > 1.0, "a model window shows nothing")

    def form(self, cid):
        """A command whose form is taken as it stands."""
        def ok():
            d = W.QApplication.activeModalWidget()
            if d is not None:
                QtCore.QTimer.singleShot(0, ok)
                d.accept()
        QtCore.QTimer.singleShot(50, ok)
        self.win.menu_actions[cid].trigger()
        self.wait(100)
        for d in W.QApplication.topLevelWidgets():
            if d.isVisible() and d is not self.win and isinstance(d, W.QDialog):
                d.close()

    def run(self):
        from structstudio import analyze
        win, V = self.win, self.win.views
        for r in range(ROUNDS):
            t0, self.at = time.perf_counter(), r
            win.doc.dirty = False
            win.doc.set_new(with_bars())
            V.show_windows(2)
            self.shown("a new model")
            self.leave(WAYS[r % 4])
            win.state.set_tool("frame")
            win.state.set_tool("select")
            self.shown("Draw, Select")
            win.doc.results = analyze(win.doc.model)
            win.doc._emit("results")
            self.leave(WAYS[(r + 1) % 4])
            self.form("display.deformed")
            self.shown("the deformed shape")
            win.menu_actions["display.undeformed"].trigger()
            win.state.set_tool("select")  # (where it came down on Windows)
            self.shown("the undeformed shape")
            V.show_windows(1 + (r + 2) % 4)
            for v, kind in zip(self.views(), ("3d", "plan", "3d", "plan")):
                v.set_view(kind)
            self.shown("2-D / 3-D, several windows")
            self.leave(WAYS[(r + 2) % 4])
            k = V.viewports.index(self.views()[0])
            V.docks[k].setFloating(True)
            self.shown("a window taken out")
            self.leave(WAYS[(r + 3) % 4])
            V.docks[k].setFloating(False)
            self.shown("a window put back")
            gc.collect()
            app = W.QApplication
            app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
            print("round", json.dumps({"n": r + 1, "windows": 4, "s": round(time.perf_counter() - t0, 1), "MB": round(CR.memory(), 1),
                                       "threads": threading.active_count(), "top_level": len(app.topLevelWidgets()),
                                       "widgets": len(app.allWidgets()), "errors": vtk_errors()}), flush=True)
        self.without_a_word()
        print("failed", json.dumps(self.bad), flush=True)

    def without_a_word(self):
        """A picture whose window goes with nobody calling release - its parent deleted - lets its context go in time all the same; and on
        Windows one that Qt gives another native window goes on in that one."""
        from structstudio.app import gl_widget
        from structstudio.app import vtk_lite as vtk

        def picture_in(parent):
            w = gl_widget.GLWidget(parent)
            r = vtk.vtkRenderer()
            r.SetBackground(0.9, 0.2, 0.2)
            src, m, a = vtk.vtkSphereSource(), vtk.vtkPolyDataMapper(), vtk.vtkActor()
            m.SetInputConnection(src.GetOutputPort())
            a.SetMapper(m)
            r.AddActor(a)
            w.GetRenderWindow().AddRenderer(r)
            return w
        n = len(gl_widget._WATCHED)
        p = W.QWidget()
        W.QVBoxLayout(p).addWidget(picture_in(p))
        p.resize(300, 300)
        p.show()
        self.wait(200)
        rw = p.layout().itemAt(0).widget().GetRenderWindow()
        rw.Render()
        self.check("parent deleted", rw.GetInitialized() and len(gl_widget._WATCHED) == n + 1, "nothing drawn to begin with")
        self.views()[0].render()
        p.deleteLater()
        del p
        W.QApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        self.check("parent deleted", not rw.GetInitialized() and len(gl_widget._WATCHED) == n, "its context stayed")
        if QtGui.QGuiApplication.platformName() == "windows":
            w = picture_in(None)
            w.resize(300, 300)
            w.show()
            self.wait(200)
            w.setWindowFlag(QtCore.Qt.WindowStaysOnTopHint, True)
            w.show()
            self.wait(300)
            w.GetRenderWindow().Render()
            self.check("another native window", not w.released and picture(w.GetRenderWindow()).std() > 1.0, "nothing drawn in it")
            w.release()
            w.close()
            w.deleteLater()
        self.shown("after them")


def run() -> int:
    show = MainWindow.show
    os.chdir(tempfile.mkdtemp())

    def shown(self):
        show(self)

        def go():
            try:
                Rounds(self).run()
            except BaseException as exc:  # noqa: BLE001 (said, and the program ends)
                import traceback
                traceback.print_exc()
                print("failed", json.dumps([f"{type(exc).__name__}: {exc}"]), flush=True)
            self.doc.dirty = False
            self.close()
        QtCore.QTimer.singleShot(400, go)
    MainWindow.show = shown
    MainWindow.offer_recovery = lambda self: None
    QtGui.QDesktopServices.openUrl = staticmethod(lambda *_: True)
    return MAIN.main(["studio", "--no-wizard"])


if __name__ == "__main__":
    rc = run()
    print("errors", vtk_errors(), flush=True)  # (those of the end too)
    print("main", rc, "left", len(QtWidgets.QApplication.topLevelWidgets()), flush=True)
    sys.exit(rc)
