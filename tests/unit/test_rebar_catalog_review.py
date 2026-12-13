"""Regression of ASTM diameter conversion, explicit repair and pre-edit warnings."""
import os
from unittest.mock import patch

import pytest

from structstudio import Model
from structstudio.catalog import rebar_catalog
from structstudio.model import project_settings as ps
from structstudio.units import PRESETS


def _model(old):
    m = Model("size review")
    m.display_units.update(section_dim="mm", section_area="mm^2")
    for entry in rebar_catalog()["ASTM A615"]:
        m.rebar_sizes[entry.name] = entry.rebar_size(m.units)
    if old:
        m.rebar_sizes["#6"].diameter = .019
        m.design.project.detailing_own = {"#6": {"hook_bend": .114}}
    return m


@pytest.fixture(scope="module")
def app():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize("unit", list(PRESETS))
def test_ds02_builtin_astm_diameters_are_listed_across_units(unit):
    m = Model.from_json(_model(False).convert_units(" ".join(unit)).to_json())
    rows = ps.detailing_rows(m)
    assert len(rows) == 11
    assert [r["db"] * 1000 for r in rows] == pytest.approx(
        [9.5, 12.7, 15.9, 19.1, 22.2, 25.4, 28.7, 32.3, 35.8, 43., 57.3])
    assert all(not r["hook_status"]["review"] for r in rows)
    assert rows[3]["hook_bend"] == pytest.approx(.1146)
    assert rows[3]["tie_bend"] == pytest.approx(.1146)


@pytest.mark.parametrize("units", ["kN m", "N mm", "kip in"])
def test_ds02_old_catalog_diameter_only_changes_by_consent(app, units):
    from PySide6.QtWidgets import QMessageBox as Msg
    from structstudio.app.document import Document
    from structstudio.app.rebar_manager import RebarSizesDialog
    doc = Document(Model.from_json(_model(True).convert_units(units).to_json()))
    before = doc.model.to_json()
    orig = doc.model.rebar_sizes["#6"]
    assert ps.hook_status(doc.model, "#6")["review"]
    w = RebarSizesDialog(doc)
    try:
        w.table.selectRow(list(w.sizes).index("#6"))
        assert w.btn_nominal.isEnabled()
        with patch.object(Msg, "question", return_value=Msg.No) as prompt:
            w.btn_nominal.click()
            assert "19.1" in prompt.call_args.args[2] and "Project Settings" in prompt.call_args.args[2]
            assert w.sizes["#6"] == orig
        with patch.object(Msg, "question", return_value=Msg.Yes):
            w.btn_nominal.click()
        assert doc.model.to_json() == before
        assert not w.btn_nominal.isEnabled()
        w._ok()
        after = Model.from_json(doc.model.to_json())
        size = after.rebar_sizes["#6"]
        assert size.diameter * after.units.factor("length") == pytest.approx(.0191)
        assert (size.area, size.mass) == pytest.approx((orig.area, orig.mass))
        status = ps.hook_status(after, "#6")
        assert status["number"] == 19 and status["below"] == ("hook_bend",)
        assert after.design.project.detailing_own["#6"]["hook_bend"] == .114
        assert doc.undo() and doc.model.to_json() == before
        assert doc.redo() and doc.model.to_json() == after.to_json()
    finally:
        w.reject()


def test_ds02_never_guess_a_custom_size_or_relabel_a_renamed_entry(app):
    from structstudio.app.document import Document
    from structstudio.app.rebar_manager import RebarSizesDialog
    m = _model(True)
    m.rebar_sizes["#6"].standard = ""
    doc = Document(m)
    w = RebarSizesDialog(doc)
    try:
        w.table.selectRow(list(w.sizes).index("#6"))
        assert not w.btn_nominal.isEnabled()
        w.table.item(list(w.sizes).index("#5"), 0).setText("other")
        assert not w.btn_nominal.isEnabled()
        w.refresh()
        assert not w.btn_nominal.isEnabled()
    finally:
        w.reject()


@pytest.mark.parametrize("tie,field", [(False, "hook_bend"), (True, "ext135")])
def test_ds02_unlisted_manual_shortfall_is_visible_without_claiming_a_code(tie, field):
    m = _model(True)
    status = ps.hook_status(m, "#6", tie=tie, own={"#6": {field: .101}})
    assert status["review"] and status["number"] is None
    assert not status["below"]
    assert status["below_estimate"] == (field,) and "estimate" in status["note"]


def test_pi_lap_warning_is_present_before_edit_and_clears_on_row_change(app):
    from structstudio.app.document import Document
    from structstudio.app.project_settings_dialog import ProjectSettingsDialog
    w = ProjectSettingsDialog(Document(_model(False)), page="Rebar")
    try:
        rows = {r["size"]: i for i, r in enumerate(w._rows)}
        c = 2 + [k for k, label in ps.DETAIL_KEYS].index("lap")
        for col in (c, c + 1):
            w.detail.setCurrentCell(rows["#14"], col)
            assert "No lap above No. 36" in w.hook_note.text()
            assert "No lap above No. 36" in w.detail.item(rows["#14"], col).toolTip()
            assert not w.detail.item(rows["#14"], col).icon().isNull()
            assert "#14" not in w.own
            w.detail.setCurrentCell(rows["#11"], col)
            assert "No lap above No. 36" not in w.hook_note.text()
    finally:
        w.reject()
