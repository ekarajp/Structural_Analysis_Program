"""Define > Project Settings (2026-12-10): the standards, the materials new objects start from,
the covers and the ACI 318-19 development / lap lengths and hooks, the seismic switch - kept
with the model (schema 2.13) - and Project Information opened from the window."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_rebar_qa import _model  # noqa: E402
from PySide6 import QtWidgets  # noqa: E402

from structstudio.model.properties import Material  # noqa: E402
from structstudio.model.model import Model  # noqa: E402
from structstudio.model.project_settings import (default_material, detailing_rows, hooked_development,  # noqa: E402
                                                 materials_of, standard_hook, tie_hook)


@pytest.fixture(scope="module")
def app():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _two_of_each():
    m = _model()
    m.add_material("C35", E=28e6, fc=35e3)
    m.materials["SD50"] = Material("SD50", type="Rebar", E=200e6, fy=500e3, fu=620e3)
    return m


def test_hooks_and_hooked_development():
    """Tables 25.3.1 / 25.3.2 and 25.4.3.1 (psi_r 1.6, psi_o 1.25, psi_c f'c/105 + 0.6)."""
    h = standard_hook(0.020)
    assert h["bend"] == pytest.approx(0.120) and h["ext90"] == pytest.approx(0.240)
    assert h["ext180"] == pytest.approx(0.080)
    assert standard_hook(0.028)["bend"] == pytest.approx(8 * 0.028)
    assert standard_hook(0.040)["bend"] == pytest.approx(10 * 0.040)
    assert standard_hook(0.012)["ext180"] == pytest.approx(0.065)  # (65 mm least)
    t = tie_hook(0.009)
    assert t["bend"] == pytest.approx(0.036) and t["ext90"] == pytest.approx(0.054)
    assert t["ext135"] == pytest.approx(0.075)  # (75 mm least)
    assert tie_hook(0.020)["bend"] == pytest.approx(0.120) and tie_hook(0.020)["ext135"] == pytest.approx(0.120)
    # 390 MPa, 24 MPa, DB20: 390*1.6*1.25*(24/105+0.6) / (23 sqrt 24) * 20^1.5 = 513 mm
    assert hooked_development(0.020, 390, 24) == pytest.approx(0.5134, abs=5e-4)
    assert hooked_development(0.010, 240, 40) == pytest.approx(0.150)  # (150 mm least)
    assert hooked_development(0.020, 0, 24) == 0.0


def test_default_materials_and_detailing_rows():
    m = _two_of_each()
    assert materials_of(m, "concrete_frame") == ["C28", "C35"]
    assert materials_of(m, "tie")[0] == "SR24"  # (plain bars first)
    assert default_material(m, "concrete_frame") == "C28" and default_material(m, "steel") == "S275"
    m.design.project.concrete_frame, m.design.project.rebar = "C35", "SD50"
    assert default_material(m, "concrete_frame") == "C35" and default_material(m, "rebar") == "SD50"
    m.design.project.rebar = "GONE"  # (a name no longer in the model: the first of the type)
    assert default_material(m, "rebar") == "SD40"
    m.design.project.rebar = "SD50"
    rows = detailing_rows(m)
    assert [r["size"] for r in rows] == ["RB9", "RB10", "DB12", "DB16", "DB20"]
    r = rows[-1]
    assert r["fc"] == pytest.approx(35) and r["fy"] == pytest.approx(500)
    assert r["ld_top"] > r["ld"] > 0 and r["lap"] >= r["ld"] and r["ldh"] == pytest.approx(
        hooked_development(0.020, 500, 35))
    # other materials than the defaults (the window before OK)
    assert detailing_rows(m, "C28", "SD40")[-1]["fc"] == pytest.approx(28)


def test_new_objects_start_from_the_defaults(app):
    from structstudio.app.dialogs import shell_section_factory
    from structstudio.app.reinforcement_dialogs import default_set
    from structstudio.app.section_manager import material_for
    m = _two_of_each()
    m.design.project.concrete_frame, m.design.project.concrete_slab = "C35", "C35"
    m.design.project.rebar, m.design.project.tie = "SD50", "SD40"
    assert material_for(m, "Concrete") == "C35" and material_for(m, "Steel") == "S275"
    assert shell_section_factory("S1", m).material == "C35"
    d = default_set(m, "Beam", "x")
    assert d.long_material == "SD50" and d.tie_material == "SD40"


def test_kept_with_the_model():
    m = _two_of_each()
    m.design.project.concrete_frame, m.design.project.seismic_code = "C35", "DPT 1301/1302-61"
    m.design.concrete_frame.slab_cover = 0.025
    m2 = Model.from_dict(m.to_dict())
    assert m2.design.project.concrete_frame == "C35" and m2.design.project.seismic_code == "DPT 1301/1302-61"
    assert m2.design.concrete_frame.slab_cover == pytest.approx(0.025)
    assert m.to_dict()["schema_version"] == "2.13"
    # a file of before: the settings as new
    d = m.to_dict()
    d["design"].pop("project", None)
    assert Model.from_dict(d).design.project.concrete_frame == ""


def test_window_keeps_everything_in_one_edit(app):
    from structstudio.app.concrete_prefs_dialog import ConcretePrefsDialog
    from structstudio.app.document import Document
    from structstudio.app.project_settings_dialog import PAGES, ProjectSettingsDialog
    from structstudio.model.rebar_defaults import default_cover
    from structstudio.model.seismic import frame_kind
    doc = Document(_two_of_each())
    w = ProjectSettingsDialog(doc)
    assert w.stack.currentIndex() == 0
    assert ConcretePrefsDialog(doc).stack.currentIndex() == PAGES.index("Rebar")
    assert w.detail.rowCount() == 5 and w.detail.item(4, 0).text() == "DB20"
    assert "C28" in w.detail_basis.text()
    w.materials["concrete_frame"].setCurrentText("C35")  # (the table follows the choice)
    assert "C35" in w.detail_basis.text()
    w.materials["rebar"].setCurrentText("SD50")
    w.codes["seismic_code"].setCurrentText("DPT 1301/1302-61")
    w.slab.set_model_value(0.025)
    w.frame.setCurrentIndex(w.frame.findData("intermediate"))
    n = len(doc._undo)
    w.accept()
    m = doc.model
    assert len(doc._undo) == n + 1
    assert default_material(m, "concrete_frame") == "C35" and default_material(m, "rebar") == "SD50"
    assert m.design.project.seismic_code == "DPT 1301/1302-61"
    assert default_cover(m, "Slab") == pytest.approx(0.025) and frame_kind(m) == "intermediate"
    # nothing changed: no edit
    n = len(doc._undo)
    ProjectSettingsDialog(doc).accept()
    assert len(doc._undo) == n


def test_project_information_from_the_window(app, monkeypatch):
    from structstudio.app import project_info
    from structstudio.app.document import Document
    from structstudio.app.project_settings_dialog import ProjectSettingsDialog
    doc = Document(_two_of_each())
    w = ProjectSettingsDialog(doc)
    monkeypatch.setattr(project_info, "edit_project_info",
                        lambda values, parent=None: dict(values, name="Tower A", engineer="E. P."))
    w.info_btn.click()
    assert doc.model.info.name == "Tower A" and w.info_labels["name"].text() == "Tower A"
    assert w.info_labels["engineer"].text() == "E. P."


def test_menu_entry():
    from structstudio.app.menus import ETABS_MENUS as MENUS
    define = next(items for title, items in MENUS if title == "&Define")
    assert define[0] == ("Project Settings...", "define.project_settings")
