"""What Windows does with a window that is shown, for the tests on other systems (25 Dec 2026, Codex P0-01): it is the active one at
once - the field being typed in loses the keyboard, and a number box then writes its number out whole - and when it goes, the window
before it is active again.  Not done for menus, tips and lists.  ``shown``: the widgets that became windows without being made as one."""
from PySide6 import QtCore, QtWidgets

WINDOWS = (QtWidgets.QDialog, QtWidgets.QMainWindow, QtWidgets.QMenu)
SMALL = (QtCore.Qt.Popup, QtCore.Qt.ToolTip, QtCore.Qt.Drawer)


class AsWindows(QtCore.QObject):
    def __init__(self, app):
        super().__init__(app)
        self.app, self.shown, self._now, self._was = app, [], None, None
        app.installEventFilter(self)

    def eventFilter(self, o, ev):  # noqa: N802 (Qt)
        t = ev.type()
        if t == QtCore.QEvent.Show and isinstance(o, QtWidgets.QWidget) and o.isWindow() and not ev.spontaneous() \
                and not isinstance(o, WINDOWS) and o.windowType() not in SMALL:
            self.shown.append(f"{type(o).__name__} {o.text() if isinstance(o, (QtWidgets.QLabel, QtWidgets.QAbstractButton)) else ''}")
            self._was, self._now = self.app.activeWindow(), o
            self.app.setActiveWindow(o)
        elif o is self._now and t in (QtCore.QEvent.ParentChange, QtCore.QEvent.Hide, QtCore.QEvent.Destroy):
            was, self._now, self._was = self._was, None, None
            if was is not None:
                self.app.setActiveWindow(was)
        return False


def watch(app) -> AsWindows:
    """The one of ``app``, with nothing seen so far."""
    w = getattr(app, "_as_windows", None)
    if w is None:
        w = app._as_windows = AsWindows(app)
    w.shown.clear()
    return w
