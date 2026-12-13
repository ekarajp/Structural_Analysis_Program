"""DS02: distinguish a drawing assumption from a listed ACI 318M-19 hook size."""
import math
import os

import pytest

from structstudio import Model
from structstudio.app.rebar_3d import hooks_of
from structstudio.model import project_settings as ps
from structstudio.model.properties import RebarSize
from structstudio.units import PRESETS


def project(name, mm, standard=""):
    model = Model("hook-size")
    model.add_material("C28", E=25e6, fc=28000.0)
    model.add_material("SD40", E=200e6, type="Rebar", fy=400000.0, fu=560000.0)
    db = mm / 1000
    model.rebar_sizes[name] = RebarSize(name, db, math.pi * db * db / 4, standard)
    model.display_units["section_dim"] = "mm"
    return model


@pytest.mark.parametrize("name,no,mm,bend,tie", [
    ("#3", 10, 9.5, 6, 4), ("#4", 13, 12.7, 6, 4), ("#5", 16, 15.9, 6, 4),
    ("#6", 19, 19.1, 6, 6), ("#7", 22, 22.2, 6, 6), ("#8", 25, 25.4, 6, 6),
    ("#9", 29, 28.7, 8, None), ("#10", 32, 32.3, 8, None), ("#11", 36, 35.8, 8, None),
    ("#14", 43, 43., 10, None), ("#18", 57, 57.3, 10, None)])
def test_ds02_appendix_b_sizes_and_tie_scope(name, no, mm, bend, tie):
    for unit in PRESETS:
        m = Model.from_json(project(name, mm, "ASTM A615").convert_units(" ".join(unit)).to_json())
        row, = ps.detailing_rows(m)
        assert row["hook_bend"] * 1000 == pytest.approx(mm * bend)
        assert row["hook_status"] == ps.hook_status(m, name)
        assert row["hook_status"]["number"] == no and not row["hook_status"]["review"]
        assert row["tie_status"] == ps.hook_status(m, name, tie=True)
        if tie:
            assert row["tie_bend"] * 1000 == pytest.approx(mm * tie)
            assert not row["tie_status"]["review"]
        else:
            assert row["tie_status"]["review"] and "No. 25" in row["tie_status"]["note"]


@pytest.mark.parametrize("mm,multiple", [(25.499, 6), (25.5, 6), (25.501, 8), (36.5, 8), (36.501, 10)])
def test_ds02_custom_geometry_is_an_estimate_in_every_unit(mm, multiple):
    for units in PRESETS:
        m = Model.from_json(project("special", mm).convert_units(" ".join(units)).to_json())
        row, = ps.detailing_rows(m)
        assert row["hook_status"]["review"] and row["hook_status"]["number"] is None
        assert row["tie_status"]["review"]
        assert row["hook_bend"] * 1000 == pytest.approx(mm * multiple)
        assert hooks_of(m, "special", row["db"])["bend"] == pytest.approx(row["hook_bend"])


@pytest.mark.parametrize("name,mm,standard", [("#6", 19., "ASTM A615"), ("#8", 25.4, ""), ("#8", 28.7, "ASTM A615"),
                                               ("DB25", 25.4, "TIS 24 (deformed)"), ("CUSTOM", 25.4, "ASTM A615"),
                                               ("RB9", 9., "TIS 20 (round, SR24)")])
def test_ds02_neither_name_nor_diameter_certifies_a_bar(name, mm, standard):
    m = project(name, mm, standard)
    for tie in (False, True):
        status = ps.hook_status(m, name, tie=tie)
        assert status["review"] and status["number"] is None
    assert ps.hook_status(m, "missing")["review"]


def test_ds02_check_the_edition_and_each_manual_value():
    m = project("#8", 25.4, "ASTM A615")
    assert ps.detailing_rows(m, code="ACI 318-14")[0]["hook_status"]["review"]
    m.design.project.detailing_own = {"#8": {"hook_bend": 0.1524, "ext90": 0.304, "ext135": 0.15}}
    row, = ps.detailing_rows(m)
    assert row["hook_status"]["below"] == ("ext90",)
    assert row["tie_status"]["below"] == ("ext135",)
    assert row["hook_status"]["review"] and row["tie_status"]["review"]
    assert row["hook_bend"] == .1524 and row["ext90"] == .304
    assert not ps.detailing_rows(m, own={})[0]["hook_status"]["review"]


@pytest.fixture(scope="module")
def app():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_ds02_geometry_warning_tracks_row_edition_and_user_entry(app):
    from structstudio.app.document import Document
    from structstudio.app.project_settings_dialog import ProjectSettingsDialog
    m = project("odd", 25.5)
    m.rebar_sizes.update(project("#8", 25.4, "ASTM A615").rebar_sizes)
    doc = Document(m)
    w = ProjectSettingsDialog(doc, page="Rebar")
    w.show()
    app.processEvents()
    try:
        c = 2 + [k for k, _ in ps.DETAIL_KEYS].index("hook_bend")
        w.detail.setCurrentCell(1, c)
        assert w.hook_note.isVisible() and "25.5 mm" in w.hook_note.text()
        assert w.picture.review and not w.detail.item(1, c).icon().isNull()
        assert "Review" in w.detail.item(1, c).toolTip() and "25.5" in w.detail.item(1, 1).text().replace(",", ".")
        w.detail.item(1, c).setText("204")
        assert w.own["odd"]["hook_bend"] == .204
        assert "by hand" in w.hook_note.text()
        w.detail.setCurrentCell(0, c)
        assert "No. 25" in w.hook_note.text() and "by hand" not in w.hook_note.text()
        assert not w.picture.review and w.detail.item(0, c).icon().isNull()
        w.detail_code.setCurrentText("ACI 318-14")
        assert "Review" in w.hook_note.text()
        w.detail_code.setCurrentText("ACI 318-19")
        w.detail.item(0, c).setText("120")
        assert "below" in w.hook_note.text() and w.picture.review
        assert "minimum" in w.detail.item(0, c).toolTip()
        w.detail.item(0, c).setText("")
        assert "below" not in w.hook_note.text()
        w.detail.setCurrentCell(1, c)
        w.detail.item(1, c).setText("153")
        assert w.own["odd"]["hook_bend"] == .153
        w.detail.item(1, c).setText("204")
        w.accept()
        restored = Model.from_json(doc.model.to_json())
        assert ps.hook_status(restored, "odd")["review"]
        assert hooks_of(restored, "odd", .0255)["bend"] == .204
    finally:
        w.close()
        w.deleteLater()
