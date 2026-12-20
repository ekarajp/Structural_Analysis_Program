"""22 Dec 2026 (owner: the hinge windows took too much room - make them compact as ETABS's): Define > Frame
Hinges is a short list (Add New / Add Copy / Modify/Show / Delete, as ETABS 21's Define Frame/Wall Hinge
Properties seen 22 Dec 2026) and each property opens in its own window; Assign and Auto in fewer rows."""
import os
import sys

import pytest
from PySide6 import QtCore, QtWidgets

sys.path.insert(0, os.path.dirname(__file__))


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture()
def doc():
    from test_fema440_performance_20261221 import _frame2
    from structstudio.app.document import Document
    from structstudio.design import hinges_dpt1303 as HD
    m = _frame2()
    grav = HD.gravity_forces(m, HD.gravity_case_loads(m))
    HD.apply(m, HD.auto_hinges(m, list(m.frames), HD.AutoOptions(), grav), HD.AutoOptions())
    return Document(m)


def _settle(app, d):
    d.show()
    for _ in range(3):
        app.processEvents()


def test_list_window_is_small_and_lists_the_properties(app, doc):
    from structstudio.app.hinge_dialogs import HingeListDialog
    d = HingeListDialog(doc)
    _settle(app, d)
    assert d.width() <= 600 and d.height() <= 420
    assert d.table.rowCount() == len(doc.model.hinge_properties)
    assert [d.buttons[k].text() for k in ("add", "copy", "modify", "delete")] == \
        ["Add New...", "Add Copy...", "Modify/Show...", "Delete"]
    d.close()


def test_property_window_is_compact(app, doc):
    from structstudio.app.hinge_dialogs import HingePropertiesDialog
    name = sorted(doc.model.hinge_properties)[0]
    d = HingePropertiesDialog(doc, edit=name, props=dict(doc.model.hinge_properties))
    _settle(app, d)
    assert d.height() <= 520 and d.width() <= 960, d.size()
    assert d.list.isHidden() and d.name.text() == name
    d.close()
    full = HingePropertiesDialog(doc)
    _settle(app, full)
    assert full.height() <= 560 and full.width() <= 1200, full.size()
    full.close()


def test_modify_then_cancel_keeps_the_property(app, doc, monkeypatch):
    from structstudio.app import hinge_dialogs as HG
    d = HG.HingeListDialog(doc)
    name = d.current()
    before = d.props[name].acceptance

    def fake_exec(self):
        self._store()
        self.tab_pos[2][0].setValue(0.0123)
        self._store()
        return QtWidgets.QDialog.Rejected
    monkeypatch.setattr(HG.HingePropertiesDialog, "exec", fake_exec)
    d.modify()
    assert d.props[name].acceptance == before  # Cancel: the property as it was

    def fake_ok(self):
        self.tab_pos[2][0].setValue(0.0123)
        self.accept()
        return QtWidgets.QDialog.Accepted
    monkeypatch.setattr(HG.HingePropertiesDialog, "exec", fake_ok)
    d.modify()
    assert d.props[name].acceptance[0] == pytest.approx(0.0123)
    assert doc.model.hinge_properties[name].acceptance == before  # not in the model before OK
    d.accept()
    assert doc.model.hinge_properties[name].acceptance[0] == pytest.approx(0.0123)


def test_add_new_cancelled_adds_nothing_and_ok_adds(app, doc, monkeypatch):
    from structstudio.app import hinge_dialogs as HG
    d = HG.HingeListDialog(doc)
    n0 = len(d.props)
    monkeypatch.setattr(HG.HingePropertiesDialog, "exec", lambda self: QtWidgets.QDialog.Rejected)
    assert d.add() is None and len(d.props) == n0
    monkeypatch.setattr(HG.HingePropertiesDialog, "exec", lambda self: (self.accept(), QtWidgets.QDialog.Accepted)[1])
    n = d.add()
    assert n in d.props and len(d.props) == n0 + 1 and d.table.rowCount() == n0 + 1
    c = d.copy()
    assert c != n and c in d.props
    d.reject()
    assert n not in doc.model.hinge_properties  # Cancel of the list: the model as it was


def test_delete_refuses_an_assigned_property(app, doc, monkeypatch):
    from structstudio.app import hinge_dialogs as HG
    d = HG.HingeListDialog(doc)
    said = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", lambda *a, **k: said.append(a[2]))
    n = d.current()
    d.delete()
    assert n in d.props and said and "assigned" in said[0]


def test_define_menu_opens_the_list(app, doc, monkeypatch):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.menu_commands import MenuCommandsMixin
    opened = []

    class Stub:
        def __init__(self, *a, **k):
            opened.append(a[0])

        def exec(self):
            return 0
    monkeypatch.setattr(HG, "HingeListDialog", Stub)
    fake = type("F", (), {"doc": doc, "state": type("S", (), {"frames": []})()})()
    MenuCommandsMixin.define_hinges(fake)
    assert opened == [doc]


def test_assign_and_auto_windows_are_short(app, doc):
    from structstudio.app.hinge_dialogs import AssignHingesDialog, AutoHingesDialog
    a = AssignHingesDialog(doc, ["B0", "C0"])
    _settle(app, a)
    assert a.height() <= 420, a.size()
    a.close()
    u = AutoHingesDialog(doc)
    _settle(app, u)
    assert u.height() <= 360, u.size()
    assert u.info.toolTip() == u.info.text()  # the long text whole in the tooltip
    u.close()
