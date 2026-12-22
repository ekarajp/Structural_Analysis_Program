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
    # (changed on purpose 23 Dec 2026, owner: as ETABS 21's Define Frame/Wall Hinge Properties, 853 x 421 in
    # Codex's screen 17a - its words and checkboxes; was <= 600 x 420 with short words)
    assert d.width() <= 880 and d.height() <= 440
    assert d.table.rowCount() == len(doc.model.hinge_properties)
    assert [d.buttons[k].text() for k in ("add", "copy", "modify", "delete")] == \
        ["Add New Property...", "Add Copy of Property...", "Modify/Show Property...", "Delete Property"]
    assert d.listgroup.title() == "Defined Hinge Props" and d.table.isColumnHidden(1)
    d.show_details.setChecked(True)
    assert not d.table.isColumnHidden(1) and d.table.item(0, 2).text() in ("Deformation Controlled", "Force Controlled")
    d.close()


def test_property_window_is_compact(app, doc):
    from structstudio.app.hinge_dialogs import HingePropertiesDialog
    name = sorted(doc.model.hinge_properties)[0]
    d = HingePropertiesDialog(doc, edit=name, props=dict(doc.model.hinge_properties))
    _settle(app, d)
    # (changed on purpose 23 Dec 2026, owner: as detailed as ETABS's Hinge Property Data, 900 x 635 in Codex's
    # ETABS 21.1 screen 03c - all its groups; was <= 960 x 520 when the owner asked for it compact)
    assert d.height() <= 720 and d.width() <= 960, d.size()
    assert d.list.isHidden() and d.name.text() == name
    for g in ("dgroup", "sfgroup", "agroup", "typegroup", "egroup", "hgroup"):
        assert not getattr(d, g).isHidden(), g
    d.close()
    full = HingePropertiesDialog(doc)
    _settle(app, full)
    assert full.height() <= 760 and full.width() <= 1200, full.size()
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
    # (changed on purpose 23 Dec 2026: Add New opens ETABS's small Hinge Property Data first)
    # (22 Dec 2026, changed on purpose - owner: material, standard, member and type in one window)
    monkeypatch.setattr(HG.HingeDefaultsDialog, "exec", lambda self: QtWidgets.QDialog.Rejected)
    assert d.add() is None and len(d.props) == n0
    monkeypatch.setattr(HG.HingeDefaultsDialog, "exec", lambda self: QtWidgets.QDialog.Accepted)
    monkeypatch.setattr(HG.HingePropertiesDialog, "exec",
                        lambda self: (self.accept(), QtWidgets.QDialog.Accepted)[1])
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
    # (22 Dec 2026, changed on purpose - owner: no line of explanation; the tables are in the tooltips)
    u.standard.setCurrentIndex(u.standard.findData("ASCE 41-17"))
    assert "10-8" in u.standard.toolTip() and "C3.6" in u.steel_std.toolTip() and not hasattr(u, "info")
    u.close()


def test_add_new_type_window_and_generated_rows(app, doc, monkeypatch):
    """(23 Dec 2026, ETABS's Hinge Property Data and Show Generated Props) the type picked sets the property; the
    types not done are listed but cannot be picked; the generated hinges show grey, read only, and convert."""
    from structstudio.app import hinge_dialogs as HG
    d = HG.HingeListDialog(doc)
    seen = {}

    def fake(self):
        # (22 Dec 2026, changed on purpose - owner: the types in the one window; brittle in the property's data)
        self.user.setChecked(True)
        seen["types"] = [self.kind.itemText(i) for i in range(self.kind.count())]
        seen["disabled"] = [self.kind.itemText(i) for i in range(self.kind.count())
                            if not self.kind.model().item(i).isEnabled()]
        self.kind.setCurrentIndex(self.kind.findText("Axial P"))
        self.name.setText("MYP")
        self.accept()
        return QtWidgets.QDialog.Accepted
    monkeypatch.setattr(HG.HingeDefaultsDialog, "exec", fake)

    def data(self):
        self.b_brittle.setChecked(True)
        self.accept()
        return QtWidgets.QDialog.Accepted
    monkeypatch.setattr(HG.HingePropertiesDialog, "exec", data)
    n = d.add()
    assert n == "MYP" and d.props[n].dof == "P" and d.props[n].behavior == "brittle"
    assert seen["types"][:6] == ["Axial P", "Shear V2", "Shear V3", "Torsion T", "Moment M2", "Moment M3"]
    # (changed on purpose 23 Dec 2026: the interacting hinges are done; again 24 Dec 2026: Parametric P-M2-M3 and
    # Fiber P-M3 are done - no hinge type waits)
    assert "Interacting P-M3" not in seen["disabled"] and "Fiber P-M2-M3" not in seen["disabled"]
    assert "Parametric Steel P-M2-M3" not in seen["disabled"] and seen["disabled"] == []
    n_def = d.table.rowCount()
    d.show_generated_box.setChecked(True)
    assert d.listgroup.title() == "All Hinge Props" and d.table.rowCount() > n_def
    d.table.selectRow(n_def)
    assert not d.buttons["delete"].isEnabled() and d.convert_btn.isEnabled() and d.current() is None
    gen_name = d.table.item(n_def, 0).text()
    made = d._convert_picked()
    names = [d.table.item(i, 0).text() for i in range(d.table.rowCount())]
    assert made in d.props and names.count(gen_name) == 1  # (now a user property, no longer a generated row)
    assert d._rowinfo[names.index(gen_name)] is None
