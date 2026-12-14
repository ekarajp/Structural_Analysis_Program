"""Catalog review must identify the actual differing fields, including mass alone."""
import os
from unittest.mock import patch

import pytest

from structstudio import Model
from structstudio.catalog import rebar_catalog


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def review(size, unit):
    from structstudio.app.document import Document
    from structstudio.app.rebar_manager import RebarSizesDialog
    m = Model("Catalog review")
    m.rebar_sizes = {size.name: size}
    doc = Document(m.convert_units(unit))
    dlg = RebarSizesDialog(doc)
    dlg.table.selectRow(0)
    return doc, dlg


def five(standard="ASTM A615"):
    name = "#5" if standard == "ASTM A615" else "#5 (in)"
    return next(e for e in rebar_catalog()[standard] if e.name == name).rebar_size(Model("SI").units)


@pytest.mark.parametrize("unit", ["kN m", "N mm", "kip in"])
@pytest.mark.parametrize("standard,expected", [
    ("ASTM A615", 1.552),  # ACI CODE-318M-25 Appendix D
    ("ASTM A615 (inch-pound)", round(1.043 * .45359237 / .3048, 4)),
])
@pytest.mark.parametrize("old", [None, 1.55])
def test_mass_alone_requires_explicit_consent_and_is_undoable(app, unit, standard, expected, old):
    from PySide6.QtWidgets import QMessageBox as Msg
    size = five(standard)
    size.mass = old
    doc, dlg = review(size, unit)
    before = doc.model.to_json()
    try:
        assert dlg.btn_nominal.isEnabled()
        assert not dlg.table.item(0, 4).icon().isNull()
        assert dlg.table.item(0, 2).icon().isNull()
        with patch.object(Msg, "question", return_value=Msg.No) as prompt:
            dlg.btn_nominal.click()
            assert "Mass [kg/m]" in prompt.call_args.args[2]
            assert prompt.call_args.args[-1] == Msg.No
            assert dlg.sizes[size.name].mass == old
        with patch.object(Msg, "question", return_value=Msg.Yes):
            dlg.btn_nominal.click()
        assert not dlg.btn_nominal.isEnabled() and doc.model.to_json() == before
        dlg.ok_button.click()
        assert doc.model.rebar_sizes[size.name].mass == expected
        assert doc.undo() and doc.model.to_json() == before
        assert doc.redo() and doc.model.rebar_sizes[size.name].mass == expected
    finally:
        dlg.reject()
        dlg.deleteLater()


def test_an_area_change_marks_area_instead_of_diameter(app):
    size = five()
    size.area = .0002
    doc, dlg = review(size, "kN m")
    try:
        assert not dlg.table.item(0, 3).icon().isNull()
        assert "199" in dlg.table.item(0, 3).toolTip()
        assert dlg.table.item(0, 2).icon().isNull()
    finally:
        dlg.reject()
        dlg.deleteLater()


def test_confirming_catalog_dimensions_preserves_project_notes(app):
    from PySide6.QtWidgets import QMessageBox as Msg
    size = five()
    size.notes = "Project-specific mark 17"
    size.area = .0002
    doc, dlg = review(size, "kN m")
    try:
        with patch.object(Msg, "question", return_value=Msg.Yes):
            dlg.btn_nominal.click()
        dlg.ok_button.click()
        saved = Model.from_json(doc.model.to_json()).rebar_sizes["#5"]
        assert saved.area * 1e6 == pytest.approx(199)
        assert saved.notes == "Project-specific mark 17"
        assert doc.undo() and doc.model.rebar_sizes["#5"].notes == saved.notes
    finally:
        dlg.reject()
        dlg.deleteLater()
