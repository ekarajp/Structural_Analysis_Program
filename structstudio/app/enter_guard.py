"""Enter in a window never presses its OK (owner's ask, 17 Dec 2026).

People type a value into a field and press Enter to finish it; a dialog's default button would
then close the window.  An application-wide event filter takes the Enter / Return key press that
reaches a dialog itself - that is, one no field used - so the default button (OK, Run, Next ...)
is pressed only by clicking it, or by Enter while it has the focus (a push button takes the key
itself, before the dialog).  Fields still get the key first: a spin box or line edit finishes its
value, a table finishes its cell, a text box starts a new line.  Message boxes and file dialogs
are left as Qt makes them (their buttons are the point of them)."""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets

ENTER_KEYS = (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter)


class EnterGuard(QtCore.QObject):
    def eventFilter(self, obj, ev):  # noqa: N802 (Qt)
        if (ev.type() == QtCore.QEvent.KeyPress and ev.key() in ENTER_KEYS
                and isinstance(obj, QtWidgets.QDialog)
                and not isinstance(obj, (QtWidgets.QMessageBox, QtWidgets.QFileDialog))):
            ev.accept()
            return True  # (no field took it: the dialog does not press its default button)
        return False


def install(app: QtWidgets.QApplication) -> EnterGuard:
    """Install the guard once on ``app`` (kept on it, so it lives as long as the app)."""
    guard = getattr(app, "_enter_guard", None)
    if guard is None:
        guard = EnterGuard(app)
        app.installEventFilter(guard)
        app._enter_guard = guard
    return guard
