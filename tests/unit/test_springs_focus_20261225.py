"""Tab through Link Property (25 Dec 2026, Codex: once, right after the screen's resolution was changed, no field had the focus from the 5th
Tab on; twice not).  Seen on X11 as well, in 110 of 150 openings when the keys come at once: each time the main window was the active one,
made so by the window manager just after the form had been; the form kept its field and had the focus again within 0.2 s.  So the keys
here wait until the form stays the active one (``_settled``) - whether each Tab has a field is asked as before.  All of its fields are reached either way round, after a nested form too; and with another window made the active one
in the middle - then no field of the program has the focus, as Codex saw - the form keeps its place and goes on from it."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pytest

pytest.importorskip("PySide6")
from PySide6 import QtCore, QtTest, QtWidgets  # noqa: E402
from test_springs_model import building  # noqa: E402

KEY = QtTest.QTest.keyClick


@pytest.fixture
def form():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(["test"])
    from structstudio.app import spring_dialogs as D
    from structstudio.app.document import Document
    top = QtWidgets.QMainWindow()
    top.show()
    dr = D.Draft(Document(building()).model)
    f = D.LinkForm(top, "link", dr, dr.tables["link"]["LK1"], "LK1", [])
    f.show()
    _settled(f)
    f.name.setFocus()
    yield app, f
    f.reject()
    top.close()


def _settled(f):
    """The form has been the active window for 0.2 s on end (5 s at most)."""
    f.activateWindow()
    since = 0
    for _ in range(250):
        QtTest.QTest.qWait(20)
        since = since + 1 if f.isActiveWindow() else 0
        if since >= 10:
            return
    raise AssertionError("the form does not become the active window")


def _round(app, back=False):
    seen = []
    for _ in range(80):
        assert app.focusWidget() is not None, f"no focus after {len(seen)}"
        KEY(app.focusWidget(), QtCore.Qt.Key_Tab, QtCore.Qt.ShiftModifier if back else QtCore.Qt.NoModifier)
        w = app.focusWidget()
        assert w is not None, f"no focus after {len(seen)}"
        if w in seen:
            break
        seen.append(w)
    return seen


def test_every_field_is_reached_again_after_a_nested_form(form):
    app, f = form
    there, back = _round(app), _round(app, back=True)
    assert len(there) > 15 and set(there) == set(back) and f.name in there
    f.on[0].setChecked(True)
    f.coupled["k_matrix"][0].setChecked(True)
    QtCore.QTimer.singleShot(50, lambda: app.activeModalWidget().reject())
    f.coupled["k_matrix"][1].click()
    QtTest.QTest.qWait(50)
    _settled(f)
    f.name.setFocus()
    again = _round(app)
    lost = [w for w in there if w not in again]
    assert [w.accessibleName() for w in lost] == ["U1 stiffness"] and not lost[0].isEnabled()  # (the matrix holds it now: greyed)


def test_the_field_is_kept_while_another_window_is_the_active_one(form):
    app, f = form
    for _ in range(4):
        KEY(app.focusWidget(), QtCore.Qt.Key_Tab)
    at = app.focusWidget()
    other = QtWidgets.QWidget()
    other.show()
    other.activateWindow()
    QtTest.QTest.qWait(50)
    assert not f.isActiveWindow() and app.focusWidget() is None and f.focusWidget() is at  # (what the first run saw)
    other.close()
    _settled(f)
    assert app.focusWidget() is at and len(_round(app)) > 15
