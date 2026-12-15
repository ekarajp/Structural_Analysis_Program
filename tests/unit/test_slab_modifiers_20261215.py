"""(2026-12-15) Define > Slab / Wall Sections > Property Modifiers: multipliers on a slab
section's stiffness, mass and weight, set in the definitions window (OK writes them, Cancel
does not; undoable) - and taken by the analysis: a thin plate with its bending stiffness
halved (m11 = m22 = m12 = 0.5) deflects twice as much (w ~ 1 / D)."""
import dataclasses
import os
from unittest.mock import patch

import pytest
from PySide6 import QtWidgets

from structstudio import Model, analyze
from structstudio.model import FIXED
from structstudio.model.properties import ShellModifiers, ShellSection


@pytest.fixture(scope="module")
def app():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _plate():
    """A 3 m x 1 m plate 150 thick, ShellThin, fixed along x = 0, 1 kN down at the far corners."""
    m = Model("plate", "kN m")
    m.add_material("C", E=25e6, nu=0.2, weight_density=0)
    m.add_shell_section(ShellSection("S15", "C", type="Slab", model_type="ShellThin", thickness=0.15))
    pts = [(m.add_point(x, y, 0, restraints=FIXED) if x == 0 else m.add_point(x, y, 0)).name
           for x, y in ((0, 0), (3, 0), (3, 1), (0, 1))]
    m.add_area(pts, "S15", type="Floor")
    m.add_load_pattern("P", "Other", self_weight_multiplier=0)
    for p in pts[1:3]:
        m.add_point_load(p, "P", force=(0, 0, -1.0))
    m.add_linear_static_case("P", {"P": 1.0})
    return m, pts


def _tip(m, pts):
    r = analyze(m)
    return r.joint_displacement(pts[1], "P")[2]


def test_the_analysis_takes_them():
    m, pts = _plate()
    w1 = _tip(m, pts)
    m.shell_sections["S15"].modifiers = ShellModifiers(m11=0.5, m22=0.5, m12=0.5)
    w2 = _tip(m, pts)
    assert w1 < 0 and w2 / w1 == pytest.approx(2.0, rel=1e-6)


def test_set_in_the_definitions_window(app):
    from structstudio.app.document import Document
    from structstudio.app.dialogs import DefineDialog, shell_section_factory
    m, _pts = _plate()
    doc = Document(m)
    d = DefineDialog(doc, "shell_sections", "Slab / Wall Sections", shell_section_factory)
    assert d.mod_button is not None and d.mod_state.text() == "Default"
    new = ShellModifiers(m11=0.25, m22=0.25, m12=0.25)
    with patch("structstudio.app.section_manager.edit_shell_modifiers", return_value=new):
        d.edit_shell_modifiers()
    assert d.mod_state.text() == "m11 0.25, m22 0.25, m12 0.25"
    assert doc.model.shell_sections["S15"].modifiers == ShellModifiers()  # (not before OK)
    d.accept()
    assert doc.model.shell_sections["S15"].modifiers == new
    assert doc.undo() and doc.model.shell_sections["S15"].modifiers == ShellModifiers()
    # Cancel: nothing changed
    d = DefineDialog(doc, "shell_sections", "Slab / Wall Sections", shell_section_factory)
    with patch("structstudio.app.section_manager.edit_shell_modifiers", return_value=new):
        d.edit_shell_modifiers()
    d.reject()
    assert doc.model.shell_sections["S15"].modifiers == ShellModifiers()
    assert dataclasses.asdict(doc.model.shell_sections["S15"].modifiers)["mass"] == 1.0


def test_a_negative_modifier_is_refused(app):
    from structstudio.app.section_manager import edit_shell_modifiers
    from structstudio.app import forms

    class Fake:
        def __init__(self, *a, **k):
            pass

        def exec(self):
            return QtWidgets.QDialog.Accepted

        def values(self):
            return {"f11": 1, "f22": 1, "f12": 1, "m11": -0.5, "m22": 1, "m12": 1, "v13": 1, "v23": 1,
                    "mass": 1, "weight": 1}
    with patch.object(forms, "FormDialog", Fake), patch.object(QtWidgets.QMessageBox, "warning") as warn:
        assert edit_shell_modifiers(None, ShellModifiers()) is None
    assert warn.called
