"""Deck / Precast Sections, the owner's asks of 17 Dec 2026: the section's dimensions drawn, read-only
fields grey, Check / No check, the computed table over a span range at a button, typical starting
values per kind (a plank 50 + 50 mm to start from), the fy of the mesh and of the bars (ACI 318-19
24.4.3.2 for every fy, Table 20.2.2.4(a) at most 690 MPa), the double-T no longer offered, Enter
never pressing a window's OK, the menu's icon."""
from __future__ import annotations

import json
import math
import os

import pytest
from PySide6 import QtCore, QtTest, QtWidgets

from structstudio.app.templates import new_building
from structstudio.design import deck_check as DC
from structstudio.design import precast as PC
from structstudio.model import deck as D

HC_CAT = {
    "format": D.CATALOG_FORMAT, "version": 1, "country": "Testland", "company": "Synthetic Precast Co",
    "title": "Synthetic hollow core", "units": {"length": "mm", "span": "m", "load": "kgf/m2", "weight": "kgf/m2"},
    "products": [
        {"name": "HC150x1200", "kind": "hollow_core", "geometry": {"h": 150, "width": 1200},
         "self_weight": 200, "topping_weights": {"50": 320},
         "load_tables": [{"variant": "8 strands", "topping": 50, "shoring": "unshored", "spans": [4.0, 5.0],
                          "loads": [900, 600]}]},
        {"name": "DT old", "kind": "double_tee", "geometry": {"h": 500, "width": 2400},
         "load_tables": [{"variant": "x", "topping": 50, "spans": [8.0], "loads": [500]}]}]}


@pytest.fixture(scope="module")
def app():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def cats(tmp_path, monkeypatch):
    d = tmp_path / "cats"
    d.mkdir()
    (d / "hc.json").write_text(json.dumps(HC_CAT), encoding="utf-8")
    monkeypatch.setenv("STRUCTSTUDIO_DECK_CATALOGS", str(d))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "user"))
    return d


def _doc():
    from structstudio.app.document import Document
    return Document(new_building(x_spacings=(3.0,), y_spacings=(5.4,), story_heights=(3.0,), grid_only=False))


def test_typical_values_with_their_sources():
    """The typical plank: CPAC's 350 x 50 + 50 mm, 5 wires of 4 mm (TIS 95-2540 Table 2: 12.6 mm2,
    1670 N/mm2, proof / strength 17.9 / 21.0 = 0.85 -> gamma_p 0.40 of ACI 318-19 Table 20.3.2.3.1)."""
    from structstudio.units import UnitSystem
    u = UnitSystem()
    d = D.typical_deck("solid_plank", u)
    assert (d.width, d.h, d.topping, d.strands) == (pytest.approx(0.35), pytest.approx(0.05), pytest.approx(0.05), 5)
    assert d.strand_area == pytest.approx(12.6e-6) and d.strand_fpu == pytest.approx(1670e3)  # kN/m2
    assert 17.9 / 21.0 >= 0.85 and d.strand_gamma_p == 0.40
    assert d.unit_fc == pytest.approx(350 * 98.0665) and "TIS 95-2540" in d.source and "assumed" in d.source
    hc = D.typical_deck("hollow_core", u)
    # the cores of CPAC HC 120 x 600 sized from its area 478 cm2: 5 cores
    assert hc.core_d == pytest.approx(math.sqrt((0.12 * 0.6 - 478e-4) / 5 * 4 / math.pi), abs=1e-3)
    md = D.typical_deck("metal_deck", u)
    dev = (0.305 - 0.178 + 0.127 + 2 * math.hypot(0.051, 0.0255)) / 0.305
    assert md.unit_weight == pytest.approx(7850 * 9.80665 * 0.0009 * dev / 1e3)
    for kind in D.DECK_KINDS:
        assert kind in D.TYPICAL and D.TYPICAL_SOURCES[kind]


def test_a_plank_to_start_from_and_typical_values_per_kind(app, tmp_path, monkeypatch):
    from structstudio.app.deck_dialog import DeckSectionsDialog
    monkeypatch.setenv("STRUCTSTUDIO_DECK_CATALOGS", str(tmp_path))  # (no catalog)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "user"))
    doc = _doc()
    dl = DeckSectionsDialog(doc)
    assert dl.current == "PLANK" and dl.typed.isChecked()
    d = dl._deck_from_form()
    assert d.kind == "solid_plank" and d.h == pytest.approx(0.05) and d.topping == pytest.approx(0.05)
    assert PC.designable(d) and "Computed" in dl.cap_label.text() and dl.cap_table.rowCount() == 3
    # another kind in Manual: its typical values
    dl.kind.setCurrentIndex(dl.kind.findData("hollow_core"))
    d = dl._deck_from_form()
    assert d.kind == "hollow_core" and d.cores == 5 and d.strands == 4 and d.h == pytest.approx(0.12)  # (4: 20 Dec)
    # the double-T is not offered
    assert dl.kind.findData("double_tee") < 0
    dl.accept()
    assert "PLANK" in doc.model.shell_sections
    # opened again: the plank is there, no second one
    dl2 = DeckSectionsDialog(doc)
    assert dl2.list.count() == 1
    dl2.reject()


def test_span_range_and_calculate(app, tmp_path, monkeypatch):
    from structstudio.app.deck_dialog import DeckSectionsDialog
    monkeypatch.setenv("STRUCTSTUDIO_DECK_CATALOGS", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "user"))
    dl = DeckSectionsDialog(_doc())
    assert not dl.span_row.isHidden()
    dl.span_from.setValue(2.0)
    dl.span_to.setValue(3.0)
    dl.span_step.setValue(0.5)
    dl.calc_btn.click()
    heads = [dl.cap_table.horizontalHeaderItem(k).text() for k in range(dl.cap_table.columnCount())]
    assert heads == ["2", "2.5", "3"]
    # the table is the module's, at those spans (by hand: precast.load_table)
    d = dl._deck_from_form()
    mat = dl.model.materials[dl.material.currentText()]
    ps = PC.from_deck(d, dl.model.units, mat.fc)
    rows = PC.load_table(ps, D.deck_weight(d, mat.weight_density) * 1e3, [2.0, 2.5, 3.0])
    assert [dl.cap_table.item(0, k).text() for k in range(3)] == [f"{r[1] / 1e3:.3g}" for r in rows]
    # No check: no range, no table
    dl.check_off.setChecked(True)
    assert dl.span_row.isHidden() and dl.cap_table.isHidden() and "No check" in dl.cap_label.text()
    assert dl._deck_from_form().design is False and dl.check_group.exclusive()
    dl.reject()


def test_catalog_fields_grey_and_strands_filled_in_manual(app, cats):
    from structstudio.app.deck_dialog import READ_ONLY_STYLE, DeckSectionsDialog
    dl = DeckSectionsDialog(_doc())
    dl.add()
    assert dl.from_cat.isChecked()
    names = [dl.product.itemText(i) for i in range(dl.product.count())]
    assert names == ["HC150x1200  (Hollow core)"]  # (the double-T product left out)
    w = dl.geo[("topping", "t")]
    assert w.isReadOnly() and w.styleSheet() == READ_ONLY_STYLE and dl.name.styleSheet() == READ_ONLY_STYLE
    dl.typed.setChecked(True)
    assert not w.isReadOnly() and w.styleSheet() == ""
    d = dl._deck_from_form()
    assert d.h == pytest.approx(0.15) and d.strands == 4 and d.unit_fc == pytest.approx(350 * 98.0665)  # (4: 20 Dec)
    dl.reject()


def test_mesh_and_bar_fy(app, tmp_path, monkeypatch):
    """0.0018 for every fy (ACI 318-19 24.4.3.2, R24.4.3.2); fy at most 690 MPa (Table 20.2.2.4(a))."""
    req, smax, dc, ok = PC.crack_control(0.05, 100e-6, 0.2, 700e6)
    assert req == pytest.approx(90e-6) and dc < 1 and not ok
    assert PC.crack_control(0.05, 100e-6, 0.2, 690e6)[3] and PC.crack_control(0.05, 100e-6, 0.2)[3]
    from structstudio.app.deck_dialog import DeckSectionsDialog
    monkeypatch.setenv("STRUCTSTUDIO_DECK_CATALOGS", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "user"))
    doc = _doc()
    doc.model.add_material("SD40", E=200e6, nu=0.3, type="Rebar", fy=392e3)  # kN, m
    dl = DeckSectionsDialog(doc)
    assert dl.mesh.currentData() == "mesh" and not dl.mesh_fy.isHidden() and dl.bar_fy.isHidden()
    dl.mesh_d.setValue(6.0)
    assert "fy not given" in dl.mesh_info.text() and "OK" in dl.mesh_info.text()
    dl.mesh_fy.setValue(700e3)  # kN/m2
    assert "over 690 MPa" in dl.mesh_info.text() and "200, 30, 30" in dl.mesh_info.styleSheet()
    dl.mesh.setCurrentIndex(dl.mesh.findData("bars"))  # the bars: the project's rebar fy to start from
    assert not dl.bar_fy.isHidden() and dl.mesh_fy.isHidden() and dl.bar_fy.value() == pytest.approx(392e3)
    d = dl._deck_from_form()
    assert d.mesh_fy == pytest.approx(700e3) and d.bar_fy > 0
    dl.reject()


def test_legacy_double_tee_reads_and_status_renamed():
    m = new_building(x_spacings=(6.0,), y_spacings=(4.8,), story_heights=(3.0,), grid_only=False)
    D.check_catalog(HC_CAT)  # (a catalog with a double-T still reads)
    d = D.DeckData(kind="double_tee", h=0.5, width=2.4, flange_t=0.05, stem_top=0.15, stem_bottom=0.1, topping=0.06,
                   design=False)
    import copy
    sec = copy.deepcopy(next(iter(m.shell_sections.values())))
    sec.name, sec.deck = "DT", d
    D.apply_deck(m, sec)
    m.shell_sections["DT"] = sec
    for a in m.areas.values():
        a.section = "DT"
    assert {r.status for r in DC.deck_checks(m)} == {"Not checked"}


def test_enter_never_presses_ok(app):
    from structstudio.app import enter_guard
    enter_guard.install(app)
    assert enter_guard.install(app) is app._enter_guard  # (once)
    dlg = QtWidgets.QDialog()
    lay = QtWidgets.QVBoxLayout(dlg)
    sp = QtWidgets.QDoubleSpinBox()
    ed = QtWidgets.QLineEdit()
    bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
    for w in (sp, ed, bb):
        lay.addWidget(w)
    done = []
    bb.accepted.connect(lambda: done.append("ok"))
    bb.accepted.connect(dlg.accept)
    dlg.show()
    app.processEvents()
    sp.setFocus()
    sp.selectAll()
    QtTest.QTest.keyClicks(sp, "12.5")
    QtTest.QTest.keyClick(sp, QtCore.Qt.Key_Return)
    QtTest.QTest.keyClick(ed, QtCore.Qt.Key_Enter)
    QtTest.QTest.keyClick(dlg, QtCore.Qt.Key_Return)
    app.processEvents()
    assert done == [] and dlg.isVisible() and sp.value() == pytest.approx(12.5)  # (the field took its value)
    ok = bb.button(QtWidgets.QDialogButtonBox.Ok)
    ok.setFocus()
    QtTest.QTest.keyClick(ok, QtCore.Qt.Key_Return)  # Enter on the OK button itself presses it
    app.processEvents()
    assert done == ["ok"]
    # message boxes keep theirs
    box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Information, "t", "x", QtWidgets.QMessageBox.Ok)
    assert not enter_guard.EnterGuard().eventFilter(box, _key())
    assert enter_guard.EnterGuard().eventFilter(QtWidgets.QDialog(), _key())


def _key():
    from PySide6 import QtGui
    return QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_Return, QtCore.Qt.NoModifier)


def test_deck_icon(app):
    from PySide6 import QtGui
    from structstudio.app import icons
    assert "deck_sections" in icons.ICON_NAMES
    img = icons.icon("deck_sections").pixmap(32, 32).toImage()
    red = sum(1 for x in range(32) for y in range(32)
              if QtGui.QColor(img.pixel(x, y)).red() > 180 and QtGui.QColor(img.pixel(x, y)).green() < 110)
    assert red > 3  # (the strands drawn: not the fallback lettering)


def test_preview_draws_every_dimension(app, monkeypatch):
    """The drawing writes each field's symbol with its value."""
    from structstudio.app.deck_dialog import DeckPreview
    from structstudio.units import UnitSystem
    u = UnitSystem()
    texts = []
    from PySide6 import QtGui
    orig = QtGui.QPainter.drawText

    def grab(self, *a):
        for x in a:
            if isinstance(x, str):
                texts.append(x)
        return orig(self, *a)
    monkeypatch.setattr(QtGui.QPainter, "drawText", grab)
    w = DeckPreview()
    w.resize(800, 260)
    for kind, want in (("solid_plank", ("b = 350", "h = 50", "t = 50", "c = 25", "ds = 4")),
                       ("hollow_core", ("b = 600", "D = 78", "n = 5 cores")),
                       ("metal_deck", ("b = 914", "hr = 51", "tc = 49", "bt = 178", "bb = 127", "p = 305",
                                       "ts = 0.9"))):
        texts.clear()
        w.set_deck(D.typical_deck(kind, u))
        w.grab()
        for s in want:
            assert any(t.startswith(s) for t in texts), (kind, s, texts)
