"""A VTK picture in a Qt window, and the end of its OpenGL context (25 Dec 2026, Codex P0).

The context lives in the native window Qt made for the widget and must be let go while that window is there.  VTK lets go of it later
too, but by then Windows refuses the dead window ("wglMakeCurrent failed ... The handle is invalid") and VTK goes on deleting its
buffers, textures and programs all the same: from whichever context is current - that of a model window, whose own objects of the same
numbers went.  The model window turned black, and the next frame drawn in it was an access violation in the driver.

Rebar 3D let go in closeEvent, which Qt gives a dialog for the X only: OK, Cancel and Esc go through QDialog.done without one.  So:
:meth:`GLWidget.release` is what a window calls when it is left, whichever way; and should any window go without (its parent deleted,
the native window made anew), the watch on the native window does it in the last moment there is, before Qt destroys it."""
from __future__ import annotations

from PySide6 import QtCore, QtGui
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor

_WATCHED: set = set()  # (a watch outlives the Python side of its widget: until the native window is gone)


class _SurfaceWatch(QtCore.QObject):
    """Holds the picture (not the widget) and ends its context when the native window is about to go."""

    def __init__(self, window: QtGui.QWindow, picture):
        super().__init__()
        self.picture = picture
        self.gone = False
        _WATCHED.add(self)
        window.installEventFilter(self)

    def eventFilter(self, obj, ev):
        if ev.type() == QtCore.QEvent.PlatformSurface and not self.gone \
                and ev.surfaceEventType() == QtGui.QPlatformSurfaceEvent.SurfaceAboutToBeDestroyed:
            # (``obj`` is half gone when its widget is being deleted: nothing is asked of it)
            self.gone = True
            picture, self.picture = self.picture, None
            picture.Finalize()  # (nothing when it was let go before)
            _WATCHED.discard(self)
        return False


class GLWidget(QVTKRenderWindowInteractor):
    """QVTKRenderWindowInteractor whose context ends with, never after, its native window."""

    def __init__(self, parent=None, **kw):
        self._released = False
        self._watch = None
        super().__init__(parent, **kw)
        self._attach()

    def _attach(self):
        """Watch the native window the picture is in now."""
        self.winId()  # (made, if it was not)
        self._watch = _SurfaceWatch(self.windowHandle(), self._RenderWindow)

    @property
    def released(self) -> bool:
        return self._released

    def release(self):
        """The window is left: the context goes now, and nothing draws here again (a frame drawn would make a new one)."""
        if self._released:
            return
        self._released = True
        self._Timer.stop()
        self._RenderWindow.Finalize()

    def follow_window(self):
        """Qt gave the widget another native window (the watch on the one before has ended): the picture goes on in that one."""
        if self._released or self._watch is None or not self._watch.gone:
            return
        if QtGui.QGuiApplication.platformName() != "windows":
            self._released = True  # (VTK on X11 crashes when a picture is drawn again after its context went: left empty)
            return
        self._RenderWindow.SetWindowInfo(str(int(self.winId())))
        self._attach()

    def event(self, ev):
        if ev.type() == QtCore.QEvent.WinIdChange and self.internalWinId():
            self.follow_window()
        return super().event(ev)

    def closeEvent(self, ev):
        self.release()

    def paintEvent(self, ev):
        if not self._released:
            super().paintEvent(ev)
