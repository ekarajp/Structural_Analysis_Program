"""Forms run with exec() are freed when nothing holds them any more (every opening of
Define > Frame Sections kept about 4 MB until the program closed)."""
import gc
import weakref

import shiboken6
from PySide6 import QtCore, QtWidgets

from structstudio.app import dialog_release


class _Form(QtWidgets.QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.button = QtWidgets.QPushButton("x", self)
        self.button.clicked.connect(lambda: self.setWindowTitle("clicked"))  # a callback over the form
        self.edit = QtWidgets.QLineEdit(self)
        self.edit.textChanged.connect(self.setWindowTitle)  # a bound method of the form


def _run(form):
    QtCore.QTimer.singleShot(0, form.reject)
    form.exec()


def _settle(app):
    for _ in range(3):
        app.processEvents()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    gc.collect()


def test_a_form_nobody_holds_is_deleted_and_a_held_one_is_kept():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    dialog_release.install()
    parent = QtWidgets.QWidget()

    def open_and_forget():
        f = _Form(parent)
        _run(f)
        return weakref.ref(f)
    ref = open_and_forget()
    _settle(app)
    assert ref() is None or not shiboken6.isValid(ref())
    assert not parent.findChildren(_Form)

    kept = _Form(parent)  # a form a command still holds (an attribute, a variable)
    _run(kept)
    _settle(app)
    assert shiboken6.isValid(kept) and kept.button.text() == "x"

    def open_and_keep_a_callback(holder):
        f = _Form(parent)
        holder.append((lambda form: (lambda: form.windowTitle()))(f))  # kept by something else
        _run(f)
        return weakref.ref(f)
    holder = []
    ref2 = open_and_keep_a_callback(holder)
    _settle(app)
    assert shiboken6.isValid(ref2()) and holder[0]() == ""
    parent.deleteLater()


class _Helper:
    def __init__(self, form):
        self.form = form


def test_a_form_whose_own_parts_point_back_at_it_is_deleted_too():
    """The fit-to-screen filter, a helper object and a child widget each keep a
    reference to their form; with a callback over the form on top, Python's collector
    cannot free it - it is deleted like any other form nobody holds."""
    from structstudio.app import fit
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    dialog_release.install()
    parent = QtWidgets.QWidget()

    def open_and_forget():
        f = _Form(parent)
        fit.install(f)
        f.helper = _Helper(f)
        f.button.owner = f
        _run(f)
        return weakref.ref(f)
    ref = open_and_forget()
    _settle(app)
    assert ref() is None or not shiboken6.isValid(ref())
    assert not parent.findChildren(_Form)
    parent.deleteLater()


class _Nested(QtWidgets.QDialog):
    """As the beam / column bar windows and the grid window connect their buttons."""

    def __init__(self, parent):
        super().__init__(parent)
        b, c = QtWidgets.QPushButton(self), QtWidgets.QPushButton(self)

        def edit(value):
            self.setWindowTitle(str(value))
        b.clicked.connect(lambda: edit(1))  # a slot that calls a function of the form
        for f in (self.again,):
            c.clicked.connect(lambda _=False, f=f: f())  # a method as the default of a slot
        self.edit_one = b

    def again(self):
        self.setWindowTitle("again")


def test_a_form_with_slots_that_call_its_functions_is_deleted():
    """(23 Dec 2026) Every opening of Add/Edit Beam Rebar stayed in memory: 8 MB each."""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    dialog_release.install()
    parent = QtWidgets.QWidget()
    _run(_Nested(parent))
    _settle(app)
    assert not parent.findChildren(_Nested)
    holder = []

    def open_and_keep_its_method():
        f = _Nested(parent)
        holder.append(f.again)  # (a list of callbacks of somebody else: in use)
        _run(f)
    open_and_keep_its_method()
    _settle(app)
    assert len(parent.findChildren(_Nested)) == 1
    holder[0]()
    parent.deleteLater()
