"""Define > Project Settings (2026-12-10): the standards, the materials new objects start from,
the covers and the ACI 318-19 development / lap lengths and hooks, the seismic switch - kept
with the model (schema 2.13) - and Project Information opened from the window."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_rebar_qa import _model  # noqa: E402
from PySide6 import QtCore, QtWidgets  # noqa: E402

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
    # (2026-12-11, on purpose - QA P02: Table 25.3.2 of ACI 318M-19, a 90-degree hook to No. 16
    # runs the greater of 6 db and 75 mm, not 6 db)
    assert t["bend"] == pytest.approx(0.036) and t["ext90"] == pytest.approx(0.075)
    assert tie_hook(0.016)["ext90"] == pytest.approx(0.096) and tie_hook(0.020)["ext90"] == pytest.approx(0.240)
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
    assert m.to_dict()["schema_version"] == "2.14"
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


def test_detailing_by_the_standard_chosen_and_by_hand():
    """(2026-12-10) ACI 318-14: no psi_g (318-19 25.4.2.5) and its own ldh; values typed by hand
    are each bar size's for every member (set_lengths: the Rebar windows, the tables)."""
    from structstudio.model.beam_rebar import span_rows, write_span
    from structstudio.model.reinforcement import development, rename_rebar_size
    from test_beam_rebar import _bars, _span
    # fy 500: psi_g 1.15 by 318-19, none by 318-14 (simplified 25.4.2.2)
    a, b = development(0.020, 500, 28), development(0.020, 500, 28, code="ACI 318-14")
    assert a["ld"] == pytest.approx(1.15 * b["ld"]) and b["method"] == "25.4.2.2"
    assert hooked_development(0.020, 400, 28, code="ACI 318-14") == pytest.approx(0.24 * 400 / 28 ** 0.5 * 0.020)
    m = _two_of_each()
    write_span(m, _span(m, "B0"), _bars())
    lap = next(r for r in span_rows(m) if "DB16" in r.get("lap", ""))["lap"]
    m.design.project.detailing_own = {"DB16": {"ld": 0.700, "lap": 0.950}}
    rows = detailing_rows(m)
    r16 = next(r for r in rows if r["size"] == "DB16")
    assert r16["ld"] == pytest.approx(0.700) and r16["own"] == {"ld", "lap"}
    assert r16["code"]["ld"] == pytest.approx(0.576, abs=1e-3)
    lap2 = next(r for r in span_rows(m) if "DB16" in r.get("lap", ""))["lap"]
    assert lap2 != lap and "ld 700" in lap2 and "lap 950" in lap2 and "by hand" in lap2
    # a size renamed: its values go with it
    rename_rebar_size(m.design, "DB16", "D16", m.frames)
    assert "D16" in m.design.project.detailing_own and "DB16" not in m.design.project.detailing_own


def test_cold_formed_and_local_regulations():
    from structstudio.app.section_manager import material_for
    from structstudio.model.project_settings import CODES, stricter
    m = _two_of_each()
    m.materials["CF"] = Material("CF", type="ColdFormed", E=200e6, fy=345e3, fu=450e3)
    assert "cold_formed_code" in CODES and default_material(m, "cold_formed") == "CF"
    assert material_for(m, "Steel", "Lipped Channel") == "CF" and material_for(m, "Steel", "I") == "S275"
    # a local regulation: none - the standard's; one taken - the stricter; silent - the standard's
    from structstudio.model.project_settings import LOCAL_LAWS, local_law_names, local_law_provisions
    assert stricter(m, 10.0, 12.0) == 10.0
    assert "Thailand" in LOCAL_LAWS and local_law_names(m) == list(LOCAL_LAWS)
    m.design.project.local_laws = [{"name": "Country X", "provisions": [["5.1", "Cover", "40 mm"]]}]
    assert local_law_names(m)[-1] == "Country X"
    assert local_law_provisions(m, "Country X") == [("5.1", "Cover", "40 mm")]
    m.design.project.also_meet = ["Thailand"]
    assert stricter(m, 10.0, 12.0) == 12.0 and stricter(m, 10.0, 8.0, larger_is_stricter=False) == 8.0
    assert stricter(m, 10.0, None) == 10.0
    # several taken: the strictest of those taken (one not taken does not count)
    m.design.project.also_meet = ["Thailand", "Country X"]
    assert stricter(m, 10.0, {"Thailand": 11.0, "Country X": 13.0, "Other": 20.0}) == 13.0
    assert stricter(m, 10.0, {"Thailand": 9.0, "Country X": 8.0}, larger_is_stricter=False) == 8.0
    assert stricter(m, 10.0, {"Other": 20.0}) == 10.0
    assert "wind_code" in CODES and m.design.project.wind_code == "ASCE 7-16"


def test_window_hand_values_units_and_picture(app):
    from structstudio.app.document import Document
    from structstudio.app.project_settings_dialog import DETAIL_COLS, ProjectSettingsDialog
    from structstudio.model.project_settings import project_units
    from structstudio.units import UnitSystem
    doc = Document(_two_of_each())
    switched = []
    w = ProjectSettingsDialog(doc, apply_units=lambda u, d: (switched.append((u, d)), doc.change_units(u, d)))
    w.detail_code.setCurrentText("ACI 318-14")
    col = DETAIL_COLS.index("Lap B")
    w.detail.item(3, col).setText("0.9")  # (DB16, in m: the display unit here)
    QtWidgets.QApplication.processEvents()
    assert w.own == {"DB16": {"lap": pytest.approx(0.9)}}
    assert w.picture.kind in ("lap", "ld", "ldh", "hook", "tie")
    w.detail.setCurrentCell(3, col)
    assert w.picture.kind == "lap" and w.picture.size == "DB16"
    w.units.set_units(UnitSystem("kN", "m", "C"), {"section_dim": "mm"})
    w.law_list.item(0).setCheckState(QtCore.Qt.Checked)
    assert w.law_table.rowCount() == len(__import__("structstudio.model.project_settings",
                                                     fromlist=["LOCAL_LAWS"]).LOCAL_LAWS["Thailand"])
    w.accept()
    m = doc.model
    assert m.design.project.detailing_code == "ACI 318-14" and m.design.project.also_meet == ["Thailand"]
    assert m.design.project.detailing_own["DB16"]["lap"] == pytest.approx(0.9)
    u, d = project_units(m)
    assert u.text == "kN, m, C" and d == {"section_dim": "mm"}
    assert switched and m.display_units == {"section_dim": "mm"}
    # Reset to code clears the hand values
    w = ProjectSettingsDialog(doc)
    assert w.reset_own.isEnabled()
    w.reset_own.click()
    w.accept()
    assert doc.model.design.project.detailing_own == {}


def test_units_button_project_default(app):
    from structstudio.app.units_ui import UnitsButton
    from structstudio.units import UnitSystem
    state = {"u": UnitSystem("kN", "m", "C"), "d": {}, "p": None}
    saved = []
    btn = UnitsButton(lambda: state["u"], lambda u: state.update(u=u), lambda: None,
                      get_display=lambda: state["d"], set_display=lambda d, u=None: state.update(d=d, u=u or state["u"]),
                      get_project=lambda: state["p"], save_project=lambda: saved.append(1))
    menu = btn.menu()
    btn._fill(menu)
    names = [a.objectName() for a in menu.actions()]
    assert "project_units" not in names and "save_project_units" in names
    state["p"] = (UnitSystem("tonf", "m", "C"), {"section_dim": "cm"})
    btn._fill(menu)
    a = next(a for a in menu.actions() if a.objectName() == "project_units")
    assert "tonf, m, C" in a.text() and not a.isChecked()
    a.trigger()
    assert state["u"] == UnitSystem("tonf", "m", "C") and state["d"] == {"section_dim": "cm"}
    next(a for a in menu.actions() if a.objectName() == "save_project_units").trigger()
    assert saved == [1]


def test_own_local_regulation_in_the_window(app, monkeypatch):
    """(2026-12-10) Other countries' regulations can be added (name, clause, what, note), kept
    with the project; the built-in ones are not edited or removed."""
    from structstudio.app import project_settings_dialog as psd
    from structstudio.app.document import Document
    doc = Document(_two_of_each())
    w = psd.ProjectSettingsDialog(doc)
    assert w.also_meet() == [] and w.law_list.currentItem().text() == "Thailand"
    assert not w.law_edit.isEnabled() and not w.law_remove.isEnabled()
    w.law_list.item(0).setCheckState(QtCore.Qt.Checked)

    class Fake:
        def __init__(self, law, taken, parent):
            assert "Thailand" in taken

        def exec(self):
            return QtWidgets.QDialog.Accepted

        def result_law(self):
            return {"name": "Country X", "provisions": [["5.1", "Minimum cover", "40 mm"]]}
    monkeypatch.setattr(psd, "LocalLawDialog", Fake)
    w.law_add.click()
    assert w.law_list.currentItem().text() == "Country X" and w.law_edit.isEnabled()
    assert w.law_table.item(0, 1).text() == "Minimum cover"
    assert w.also_meet() == ["Thailand", "Country X"]  # (several; a new one ticked)
    w.accept()
    p = doc.model.design.project
    assert p.also_meet == ["Thailand", "Country X"] and p.local_laws[0]["provisions"] == [["5.1", "Minimum cover", "40 mm"]]
    from structstudio.model.model import Model
    assert Model.from_dict(doc.model.to_dict()).design.project.local_laws == p.local_laws
    # the dialog itself: a name is needed, not one taken
    monkeypatch.undo()
    d = psd.LocalLawDialog(None, {"Thailand"})
    d.name.setText("Thailand")
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a, **k: None)
    d.accept()
    assert d.result() != QtWidgets.QDialog.Accepted
    d.name.setText("Country Y")
    d.table.item(0, 0).setText("1")
    d.accept()
    d.table.item(0, 3).setText("cover = 40 mm; 50 mm")
    assert d.result_law() == {"name": "Country Y", "provisions": [["1", "", "", "cover = 40 mm\n50 mm"]]}


def test_define_materials_from_the_window(app):
    """(2026-12-10) Materials page: Define Materials... opens the materials window; the lists
    then show the materials as they are."""
    from structstudio.app.document import Document
    from structstudio.app.project_settings_dialog import ProjectSettingsDialog
    doc = Document(_two_of_each())
    assert not ProjectSettingsDialog(doc).define_mats.isEnabled()  # (no window to open)

    def define():
        doc.edit(lambda m: m.add_material("C40", E=30e6, fc=40e3))
    w = ProjectSettingsDialog(doc, define_materials=define)
    w.materials["concrete_frame"].setCurrentText("C35")
    w.define_mats.click()
    cb = w.materials["concrete_frame"]
    assert [cb.itemText(i) for i in range(cb.count())] == ["C28", "C35", "C40"]
    assert cb.currentText() == "C35"  # (the choice kept)


def test_regulation_values_can_be_looked_at(app, monkeypatch):
    """(2026-12-10) Each regulation ticked: Values... (or a double-click) shows what each
    provision sets - for Thailand as MR 2566 writes it; the user's own from its Values."""
    from structstudio.app import project_settings_dialog as psd
    from structstudio.app.document import Document
    from structstudio.model.project_settings import law_details
    m = _two_of_each()
    th = {c: v for c, _w, _u, v in law_details(m, "Thailand")}
    phi = dict((i, v) for i, v, _n in th["MR 2566 · 8"])
    assert phi["RC axial compression, tied column"] == "0.70 / 0.60"
    assert phi["RC axial compression, spiral column"] == "0.75 / 0.625"
    assert ("Dead + live", "1.4 D + 1.7 L", "") in th["MR 2566 · 7"]
    live = dict((i, v) for i, v, _n in th["MR 2566 · 11-12"])
    assert live["Office areas"] == "250" and live["Parking: buses, empty trucks"] == "800"
    assert any(v.startswith("1.6 kN") for _i, v, _n in th["MR 2566 · 17"])
    assert th["MR 2564"] == []
    m.design.project.local_laws = [{"name": "Country X", "provisions": [["5.1", "Cover", "", "beams = 40 mm\n45 mm"]]}]
    assert law_details(m, "Country X")[0][3] == [("beams", "40 mm", ""), ("", "45 mm", "")]
    shown = []
    monkeypatch.setattr(psd.LawValuesDialog, "exec", lambda self: shown.append(self) or 0)
    w = psd.ProjectSettingsDialog(Document(m))
    assert w.law_list.currentItem().text() == "Thailand" and w.law_view.isEnabled()
    w.law_table.cellDoubleClicked.emit(2, 0)
    t = shown[-1].tree
    assert t.topLevelItemCount() == len(th) and t.currentItem() is t.topLevelItem(2)
    assert t.topLevelItem(2).childCount() == len(th["MR 2566 · 8"])
