"""Regression cases for the bar identity, numeric and navigation problems in Deep QA."""
from __future__ import annotations

import math
import os
from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("PySide6")
from PySide6 import QtCore as C, QtWidgets as W, QtTest

from structstudio.app import numbers
from structstudio.app.document import Document
from structstudio.app.project_settings_dialog import ProjectSettingsDialog
from structstudio.app.rebar_manager import RebarSizesDialog
from structstudio.catalog import CatalogError, read_rebar
from structstudio.model import Model
from structstudio.units import PRESETS
from structstudio.model.project_settings import DETAIL_KEYS, settings

SAMPLE = Path(__file__).parents[1] / "data/fix60/detail/input-two-storey.ssj.json"
QTest, K = QtTest.QTest, C.Qt.Key


@pytest.fixture
def doc():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = W.QApplication.instance() or W.QApplication([])
    old = numbers.mode()
    numbers.set_mode("point")
    m = Model.from_json(str(SAMPLE))
    m.display_units.update(section_dim="mm", section_area="mm^2")
    p = settings(m)
    p.detailing_own = {"DB20": {"lap": 0.85}}
    m.design.project = p
    try:
        yield Document(m)
    finally:
        numbers.set_mode(old)
        app.processEvents()


def cell(w, name, col=0):
    return w.table.item(list(w.sizes).index(name), col)


def reopen(doc, tmp):
    path = str(tmp / "deep.ssj.json")
    doc.model.to_json(path)
    return Model.from_json(path)


@pytest.mark.parametrize("via", ["add", "csv"])
def test_rb01_reused_spelling_cannot_capture_old_references(doc, via, tmp_path):
    w = RebarSizesDialog(doc)
    cell(w, "DB20").setText("Core20")
    if via == "add":
        w.add()
        cell(w, "Bar1").setText("DB20")
    else:
        w.add_entries(read_rebar("name,diameter\nDB20,12\n"))
    cell(w, "DB20").setText("Extra12")
    w._ok()
    for m in (doc.model, reopen(doc, tmp_path)):
        assert m.frames["C0"].rebar.bar_size == "Core20"
        assert m.rebar_sizes["Extra12"].diameter == pytest.approx(.012)
        assert m.rebar_sizes["Core20"].diameter == pytest.approx(.020)
        assert settings(m).detailing_own == {"Core20": {"lap": .85}}
    assert doc.undo() and doc.model.frames["C0"].rebar.bar_size == "DB20"
    assert doc.redo() and doc.model.frames["C0"].rebar.bar_size == "Core20"


def test_rb02_duplicate_cannot_delete_another_row_or_hide_errors(doc):
    w = RebarSizesDialog(doc)
    w.table.selectRow(list(w.sizes).index("DB20"))
    cell(w, "DB20").setText("DB16")
    w.btn_delete.click()
    assert "DB16" in w.sizes and "DB20" in w.sizes
    w._ok()
    assert not w.result()
    cell(w, "DB20").setText("Core20")
    w.table.selectRow(list(w.sizes).index("Core20"))
    w.btn_delete.click()
    assert "Core20" in w.sizes and "C0" in w.error.text()
    w._ok()
    assert doc.model.frames["C0"].rebar.bar_size == "Core20"


def test_rb02_prevent_removal_of_referenced_size_without_override(doc):
    settings(doc.model).detailing_own.clear()
    w = RebarSizesDialog(doc)
    w.table.selectRow(list(w.sizes).index("DB20"))
    w.btn_delete.click()
    assert "DB20" in w.sizes and "C0" in w.error.text()


def test_rb03_keep_both_suppliers_and_original(doc, tmp_path):
    doc.model.rebar_sizes["DB20"].standard = "Supplier Original"
    w = RebarSizesDialog(doc)
    for source, diameter in [("Original", 12), ("Two", 25), ("Two", 25)]:
        w.add_entries(read_rebar(f"name,standard,diameter\nDB20,Supplier {source},{diameter}\n"))
    w._ok()
    m = reopen(doc, tmp_path)
    assert sorted(b.diameter * 1000 for n, b in m.rebar_sizes.items() if n.startswith("DB20")) == [12, 20, 25]
    assert m.rebar_sizes[m.frames["C0"].rebar.bar_size].diameter == pytest.approx(.020)


@pytest.mark.parametrize("source", [
    "name,diameter, diameter\nDB20,20,12", "name,diameter,area,area\nD,16,-1,314",
    "name,diameter\nA,20\nB,1e200", "name,diameter\nA,20\nB,1e-200",
    "name,diameter,area\nMi,16,3,14", 'name,diameter\n"broken,16',
])
def test_rb04_reject_whole_malformed_csv_with_location(source):
    with pytest.raises(CatalogError, match=r"line \d"):
        read_rebar(source)
    assert read_rebar("name,diameter,area\nD16,16,")[0].area == pytest.approx(64 * math.pi)


@pytest.mark.parametrize("bad", ["1,408", "1e200", "1e-200", "NaN", "0"])
def test_rb06_block_ok_and_export_until_repaired(doc, bad):
    w = RebarSizesDialog(doc)
    cell(w, "DB20", 2).setText(bad)
    assert w.error.text() and not w.btn_export.isEnabled()
    w._ok()
    assert not w.result() and w.sizes["DB20"].diameter == pytest.approx(.020)
    cell(w, "DB20", 2).setText("21")
    w._ok()
    assert w.result() and doc.model.rebar_sizes["DB20"].diameter == pytest.approx(.021)


def events():
    for _ in range(4):
        W.QApplication.processEvents()


def show(w):
    w.setAttribute(C.Qt.WA_DontShowOnScreen)
    w.show()
    events()
    return w


def project(doc):
    w = ProjectSettingsDialog(doc)
    w.open_page("Rebar")
    return show(w)


def select(w, key):
    row = next(i for i, r in enumerate(w._rows) if r["size"] == "DB20")
    col = [k for k, _ in DETAIL_KEYS].index(key) + 2
    t = w.detail
    t.setCurrentCell(row, col)
    t.scrollToItem(t.item(row, col))
    t.setFocus()
    events()
    t.editItem(t.item(row, col))
    events()
    return row, col


def editor(w):
    return next((e for e in w.detail.findChildren(W.QLineEdit) if e.isVisible()), None)


def type_keys(w, text, end=K.Key_Return, mod=C.Qt.NoModifier):
    e = editor(w)
    if e:
        e.selectAll()
    for char in text:
        QTest.keyClicks(editor(w) or w.detail, char)
        events()
    if end:
        QTest.keyClick(editor(w) or w.detail, end, mod)
        events()


@pytest.mark.parametrize("mode,value,answer", [
    ("point", "1,250", 1.25), ("comma", "1.250", 1.25), ("point", "1,250.5", 1.2505),
    ("comma", "1.250,5", 1.2505), ("point", "1 250", 1.25),
    ("point", "+", .85), ("comma", ",", .85), ("point", ".", .85),
    ("point", "+.", .85), ("point", "-.", .85), ("point", "1e-400", .85),
    ("point", "1,2,50", .85), ("point", "0", None), ("comma", "-0,0", None),
])
def test_rb05_p04_v6_real_editor_and_reopen(doc, mode, value, answer, tmp_path):
    numbers.set_mode(mode)
    w = project(doc)
    select(w, "lap")
    type_keys(w, value)
    if answer == .85:
        assert w.detail_error.isVisible()
    w.accept()
    assert settings(reopen(doc, tmp_path)).detailing_own.get("DB20", {}).get("lap") == answer


@pytest.mark.parametrize("unit,scale", [("mm", .001), ("in", .0254)])
@pytest.mark.parametrize("mode,text", [("point", "854.65"), ("comma", "854,65")])
def test_v3_v9_all_hand_lengths_match_drawing_and_locale(doc, unit, scale, mode, text):
    doc.model.display_units["section_dim"] = unit
    numbers.set_mode(mode)
    w = project(doc)
    for key, _ in DETAIL_KEYS:
        i, j = select(w, key)
        type_keys(w, text)
        assert w.picture.texts[key] == w.detail.item(i, j).text() == text
        assert w.own["DB20"][key] == pytest.approx(854.65 * scale)
    assert w.detail_error.isVisible()
    w.reject()


@pytest.mark.parametrize("via", ["Tab", "backwards", "mouse"])
def test_v2_v8_repeated_edits_reach_different_cells(doc, via, tmp_path):
    w = project(doc)
    back = via == "backwards"
    i, j = select(w, "lap_top" if back else "lap")
    target = j - 1 if back else j + 1
    if via == "mouse":
        type_keys(w, "870", None)
        pos = w.detail.visualItemRect(w.detail.item(i, target)).center()
        QTest.mouseClick(w.detail.viewport(), C.Qt.LeftButton, pos=pos)
        events()
    else:
        type_keys(w, "1125" if back else "870", K.Key_Backtab if back else K.Key_Tab,
                  C.Qt.ShiftModifier if back else C.Qt.NoModifier)
    assert (w.detail.currentRow(), w.detail.currentColumn()) == (i, target)
    type_keys(w, "870" if back else "1125")
    w.accept()
    assert settings(reopen(doc, tmp_path)).detailing_own["DB20"] == {"lap": .87, "lap_top": 1.125}


def test_v4_cancel_reset_does_not_discard_work(doc):
    settings(doc.model).detailing_own["DB16"] = {"ld": .75}
    w = project(doc)
    with patch.object(W.QMessageBox, "question", return_value=W.QMessageBox.No):
        w.reset_own.click()
        assert len(w.own) == 2
    with patch.object(W.QMessageBox, "question", return_value=W.QMessageBox.Yes):
        w.reset_own.click()
        assert not w.own
    w.reject()
    assert len(settings(doc.model).detailing_own) == 2


@pytest.mark.parametrize("kind", ["beam", "column"])
def test_v7_no_action_on_empty_schedule(doc, kind):
    from structstudio.app.reinforcement_dialogs import BeamScheduleDialog, ColumnScheduleDialog
    w = show((BeamScheduleDialog if kind == "beam" else ColumnScheduleDialog)(doc))
    assert not w._current and not w.show_btn.isEnabled()
    field = w.corner_top if kind == "beam" else w.bar_size
    assert not field.isEnabled()
    w.reject()


@pytest.mark.parametrize("pt", [9, 13.5])
@pytest.mark.parametrize("index", range(6))
def test_v1_visible_buttons_at_small_logical_screen(doc, pt, index):
    from structstudio.app.beam_rebar_dialog import BeamRebarDialog
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    from structstudio.app.reinforcement_dialogs import BeamScheduleDialog, ColumnScheduleDialog
    previous = W.QApplication.font()
    custom = W.QApplication.font()
    custom.setPointSizeF(pt)
    W.QApplication.setFont(custom)
    try:
        w = [lambda: BeamRebarDialog(doc, ["B0"]), lambda: ColumnRebarDialog(doc, ["C0", "U0"]),
             lambda: BeamScheduleDialog(doc), lambda: ColumnScheduleDialog(doc),
             lambda: RebarSizesDialog(doc), lambda: project(doc)][index]()
        if hasattr(w, "checks") and hasattr(w.checks, "btn"):
            w.checks.btn.setChecked(True)
        show(w)
        for width, height in [(1024, 580), (1280, 680), (1366, 720)]:
            w.resize(width, height)
            events()
            assert w.width() <= width and w.height() <= height
            button = w.findChild(W.QDialogButtonBox).button(W.QDialogButtonBox.Ok)
            assert button.isVisible() and w.rect().contains(button.mapTo(w, button.rect().bottomRight()))
        w.reject()
    finally:
        W.QApplication.setFont(previous)


@pytest.mark.parametrize("unit", ["kN m", "N mm", "kip ft"])
@pytest.mark.parametrize("below,above,offset,matched", [
    (3, 3, 0, 8), (2, 3, 0, 4), (3, 2, 0, 4), (3, 3, .04, 0), (3, 3, .07, 0),
])
def test_rb07_cd02_every_drawn_connector_has_two_real_bar_axes(unit, below, above, offset, matched):
    from structstudio.app.rebar_3d import model_bars
    from structstudio.model import FrameSection
    from structstudio.model.checks import geometry_issues
    from structstudio.model.column_rebar import column_splice
    m = Model.from_json(str(SAMPLE))
    m.design.concrete_frame.seismic = False
    m.add_frame_section(FrameSection.rectangular("C650", "C28", .65, .65))
    for key, count in (("C0", below), ("U0", above)):
        frame = m.frames[key]
        frame.section = "C650"
        r = frame.rebar
        r.bar_size, r.bars_2, r.bars_3 = "No14", count, count
        r.tie_legs_2, r.tie_legs_3 = 2, 2
    m.frames["U0"].rebar.cover += offset
    m = m.convert_units(unit)
    view = model_bars(m, ["C0", "U0"])

    def axes(bars, owner, end):
        return [tuple(round(x * m.units.factor("length"), 9) for x in p[end, :2])
                for p, _, name, _ in bars if name == owner]

    lo = axes(view.long, "C0", -1)
    hi = axes(view.long, "U0", 0)
    drawn = axes(view.splice, "C0", 0)
    assert len(lo) == 4 * (below - 1) and len(hi) == 4 * (above - 1)
    assert len(drawn) == matched and sorted(drawn) == sorted(set(lo).intersection(hi))
    row = column_splice(m, "C0", "U0")
    warning = max(len(lo), len(hi)) > matched
    assert row["matched"] == matched and bool(row["problems"]) == warning
    assert any("25.5.7" in note for note in row["notes"])
    assert row["lower_only"] == len(lo) - matched and row["upper_only"] == len(hi) - matched
    assert any(i.code == "REBAR_COLUMN_SPLICE" for i in geometry_issues(m)) == warning


def test_v5_tension_lap_override_warns_before_ok_and_keeps_problem(doc):
    from structstudio.model.column_rebar import column_splice
    for key in ("C0", "U0"):
        doc.model.frames[key].rebar.bar_size = "No14"
    w = project(doc)
    i = next(i for i, row in enumerate(w._rows) if row["size"] == "No14")
    j = [key for key, _ in DETAIL_KEYS].index("lap") + 2
    w.detail.item(i, j).setText("1350")
    events()
    assert w.lap_warn.isVisible() and "No14" in w.lap_warn.text()
    assert w.detail_error.isVisible() and "despite the restriction" in w.detail_error.text()
    w.accept()
    splice = column_splice(doc.model, "C0", "U0")
    assert splice["kind"] == "lap" and splice["length"] == pytest.approx(1.35)
    assert any("25.5.1.1" in msg for msg in splice["problems"])


def test_v10_strength_status_is_separate_from_detailing_and_digits_match(doc):
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    w = ColumnRebarDialog(doc, ["C0", "U0"])
    w.setLocale(C.QLocale("th_TH"))
    show(w)
    assert w.checks.strength_status.isVisible() and w.checks.strength_status.text() == "Strength not checked"
    assert "No detailing issues found" in w.checks.summary_text()
    for box in w.findChildren(W.QAbstractSpinBox):
        assert all(c.isascii() for c in box.text() if c.isdecimal())
    w.reject()


def test_rb03_export_failure_preserves_both_existing_files(doc, tmp_path):
    from structstudio import provenance
    target = tmp_path / "เหล็ก.csv"
    meta = tmp_path / "เหล็ก.csv.meta.json"
    target.write_text("earlier", encoding="utf8")
    meta.write_text("source", encoding="utf8")
    w = RebarSizesDialog(doc)
    with patch.object(W.QFileDialog, "getSaveFileName", return_value=(str(target), "")):
        with patch.object(provenance, "write_sidecar", side_effect=OSError("no space")), \
                patch.object(W.QMessageBox, "warning") as warning:
            w.export_file()
            assert warning.called
        assert target.read_text(encoding="utf8") == "earlier" and meta.read_text(encoding="utf8") == "source"
        w.export_file()
    import hashlib
    import json
    assert read_rebar(target.read_text(encoding="utf8"))
    assert json.loads(meta.read_text(encoding="utf8"))["file"]["sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()


def test_cd04_only_a_valid_new_diameter_replaces_its_rows_invalid_area(doc):
    w = RebarSizesDialog(doc)
    for name in ("DB20", "DB16"):
        cell(w, name, 3).setText("1,408")
    cell(w, "DB20", 2).setText("+")
    assert cell(w, "DB20", 3).text() == "1,408"
    cell(w, "DB20", 2).setText("21")
    assert w.sizes["DB20"].area == pytest.approx(math.pi * .021 ** 2 / 4)
    assert cell(w, "DB20", 3).text() != "1,408"
    assert cell(w, "DB16", 3).text() == "1,408"
    assert w.error.text() and not w.ok_button.isEnabled()
    cell(w, "DB16", 2).setText("17")
    assert not w.error.text() and w.ok_button.isEnabled()
    w.reject()


@pytest.mark.parametrize("unit", PRESETS)
def test_cd05_csv_preserves_every_catalog_entry_in_all_unit_presets(unit):
    from structstudio.catalog import rebar_catalog, rebar_csv
    from structstudio.units import UnitSystem
    u = UnitSystem(*unit)
    for standard, entries in rebar_catalog().items():
        copied = read_rebar(rebar_csv([e.rebar_size(u) for e in entries], u))
        assert copied == entries, (standard, unit)
    own = read_rebar("name,diameter,area,mass\nX,12.3456789,120.6789123,0.94732945678")[0]
    reread = read_rebar(rebar_csv([own.rebar_size(u)], u))[0]
    assert reread.mass == own.mass
    assert reread.diameter == pytest.approx(own.diameter, rel=1e-14)
    assert reread.area == pytest.approx(own.area, rel=1e-14)


@pytest.mark.parametrize("mode", ["point", "comma"])
def test_cd05_table_displays_full_nominal_mass(doc, mode):
    from structstudio.catalog import rebar_catalog
    numbers.set_mode(mode)
    w = RebarSizesDialog(doc)
    entries = [e for standard in rebar_catalog().values() for e in standard if e.name in ("#14", "#18", "Ø50")]
    w.add_entries(entries)
    assert len(entries) == 3
    for e in entries:
        text = cell(w, e.name, 4).text()
        assert numbers.parse_number(text) == e.mass
        assert numbers.parse_number(cell(w, e.name, 3).text()) == e.area
        assert numbers.decimal_sign() in text
    w.reject()


@pytest.mark.parametrize("shape", [{"b": .4, "h": .4}, {"d": .45}])
def test_v1_large_font_column_dimensions_and_joint_notes_fit(doc, shape):
    from PySide6 import QtGui
    from structstudio.app.reinforcement_views import ColumnSectionView
    calls = []

    class Capture(QtGui.QPainter):
        def drawText(self, *args):
            if len(args) == 3 and isinstance(args[0], C.QRectF):
                box, flags, message = args
                needed = self.boundingRect(box, int(flags), message)
                calls.append((box, needed, message))
            return super().drawText(*args)

    view = ColumnSectionView()
    font = view.font()
    font.setPointSizeF(13.5)
    view.setFont(font)
    view.resize(240, 275)
    view.set_data(shape, 3, 3, 8, .020, .009, .04, 3, 3, 1000, "mm")
    view.set_marks([], "Joint with U0: 4 in line, 4 alone (x)")
    view.set_free(True, [], "Inspect the spacing and the cover before use.")
    with patch.object(QtGui, "QPainter", Capture):
        view.grab()
    assert len(calls) == 3
    for box, needed, text in calls:
        assert view.rect().contains(box.toAlignedRect()), text
        assert box.adjusted(-1, -1, 1, 1).contains(needed), text
    assert any("8 bars" in text for _, _, text in calls)
    assert all(not a[0].intersects(b[0]) for a, b in zip(calls, calls[1:]))


@pytest.mark.parametrize("member", ["U0", "B0"])
@pytest.mark.parametrize("action", ["cancel", "ok", "own", "project"])
def test_rb07_cover_conflict_preserved_until_explicit_choice(doc, member, action, tmp_path):
    from structstudio.app.beam_rebar_dialog import BeamRebarDialog
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    from structstudio.model.rebar_defaults import default_cover
    r = doc.model.frames[member].rebar
    r.cover, r.cover_own = .070, False
    doc = Document(reopen(doc, tmp_path))
    column = member == "U0"
    op = ColumnRebarDialog if column else BeamRebarDialog
    project_value = default_cover(doc.model, "Column" if column else "Beam")
    w = op(doc, [member])
    w.redraw()
    assert w.cover.model_value() == pytest.approx(.070)
    assert not w.cover_own.isChecked()
    assert any("Stored cover" in it["text"] for it in w.checks.items)
    if action in ("own", "project"):
        w.cover_own.click()
        if action == "project":
            w.cover_own.click()
        w.redraw()
        assert not any("Stored cover" in it["text"] for it in w.checks.items)
    assert doc.model.frames[member].rebar.cover == pytest.approx(.070)
    if action == "cancel":
        w.reject()
    else:
        w.accept()
    current = reopen(doc, tmp_path).frames[member].rebar
    assert current.cover == pytest.approx(project_value if action == "project" else .070)
    assert current.cover_own == (action == "own")


def test_rb07_cover_conflict_not_cleared_by_settings_or_multi_selection(doc):
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    r = doc.model.frames["U0"].rebar
    r.cover, r.cover_own = .070, False
    for value in (.040, .055):
        w = ProjectSettingsDialog(doc)
        w.column.set_model_value(value)
        # (changed on purpose 15 Dec 2026: the seismic switch is one choice - None / Special here)
        from structstudio.model.seismic import seismic_on
        w.frame.setCurrentIndex(w.frame.findData("none" if seismic_on(doc.model) else "special"))
        w.accept()
        assert doc.model.frames["U0"].rebar.cover == pytest.approx(.070)
        assert doc.model.frames["C0"].rebar.cover == pytest.approx(value)
    w = ColumnRebarDialog(doc, ["C0", "U0"])
    assert w.column_value("U0").cover == pytest.approx(.070)
    assert w.column_value("C0").cover == pytest.approx(.055)
    w.accept()
    assert doc.model.frames["U0"].rebar.cover == pytest.approx(.070)
