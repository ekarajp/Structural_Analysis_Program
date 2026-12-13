"""UI batch 7 (the audit of 11 Dec 2026: C2, D1 - D8, E2) and the owner's decisions of
13 Dec 2026: Import / Export entries name the program and the file type; the "%" of the
mesh form is an error limit, the sizes are lengths.  Each test says what it was before.
"""
import os
import re
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("vtk")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6 import QtCore, QtGui  # noqa: E402

from structstudio import Model, analyze  # noqa: E402

DATA = Path(__file__).parents[1] / "data" / "fix60"


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def two_storey() -> Model:
    return Model.from_json(str(DATA / "detail" / "input-two-storey.ssj.json"))


def _window(app, model):
    from structstudio.app.document import Document
    from structstudio.app.mainwindow import MainWindow
    w = MainWindow(Document(model))
    w.doc.ask_unlock = lambda: True
    app.processEvents()  # (not shown: nothing here needs a drawn view)
    return w


def _close(app, w):
    w.doc.dirty = False
    w.views.finalize()
    w.close()
    w.deleteLater()
    app.processEvents()


@pytest.fixture
def window(app):
    w = _window(app, two_storey())
    yield w
    _close(app, w)


def _entries(window, top, sub):
    for a in window.menuBar().actions():
        if a.text().replace("&", "") == top:
            for b in a.menu().actions():
                if b.menu() is not None and b.text().replace("&", "").replace(" (planned)", "") == sub:
                    return [c.text().replace("&", "").replace(" (planned)", "") for c in b.menu().actions()
                            if not c.isSeparator()]
    raise AssertionError(f"{top} > {sub} not found")


# ------------------------------------------------------------------ Import / Export names
def test_every_import_and_export_entry_names_its_program_and_its_file_type(window):
    """Owner's decision (13 Dec 2026): the entries keep the names of the programs - the user
    must know which program a file is of - and each says its file type.  Before: "CSI
    Database Tables (Excel / Access / text)", "DXF/DWG Floor Plan", "IFC File", "Model to
    Excel", "Results (JSON)" - five without a file type, six without the program."""
    imports, exports = _entries(window, "File", "Import"), _entries(window, "File", "Export")
    assert len(imports) == 7 and len(exports) == 6
    for text in imports + exports:
        assert re.search(r"\(\.[a-z$0-9.]+( \.[a-z$0-9.]+)*\)\.\.\.$", text), text  # "(.ext .ext)..."
    for text in imports:  # where the file comes from
        assert re.match(r"(ETABS / SAP2000 / SAFE|AutoCAD|IFC|Revit) ", text), text
    assert "ETABS / SAP2000 / SAFE Database Tables (.xlsx .xls .mdb .accdb .txt)..." in imports
    assert "AutoCAD Floor Plan (.dxf .dwg)..." in imports and "Revit Structure Model (.exr)..." in imports
    assert exports == ["Results (.json)...", "Model Tables, Text (.tables.txt)...", "ETABS Model Text File (.e2k)...",
                       "Model Tables, Excel (.xlsx)...", "AutoCAD Drawing (.dxf .dwg)...", "IFC Model (.ifc)..."]
    # the names stay in Import / Export only: no other menu names another program
    named = re.compile(r"ETABS|SAP2000|SAFE\b|CSI\b|AutoCAD|Revit|OpenSees|CYPE|ArchiCAD", re.I)

    def walk(menu, path):
        for a in menu.actions():
            t = a.text().replace("&", "")
            if a.menu() is not None:
                if path + [t.replace(" (planned)", "")] in (["File", "Import"], ["File", "Export"]):
                    continue
                walk(a.menu(), path + [t])
            elif not a.isSeparator():
                assert not named.search(t), " > ".join(path + [t])
    for a in window.menuBar().actions():
        walk(a.menu(), [a.text().replace("&", "")])


# ------------------------------------------------------------------ the mesh form
def test_mesh_sizes_are_lengths_and_the_percent_is_an_error_limit_with_undo(app, window):
    """Slab Auto Mesh Options: the sizes are given as lengths - "Default = max 0.5 m", the
    manual size in m - and the one "%" is the allowed error of Find Fine Mesh (its tooltip says
    it is not a size).  Changing it is one undo step that keeps the results; before, it was
    written straight into the model: no undo, and Undo of the next edit did not bring it back."""
    from structstudio.app.mesh_dialog import AreaMeshDialog
    doc = window.doc
    m = doc.model
    d = AreaMeshDialog("Slab", m, "auto", None, lambda: None, window)
    assert d.default.text() == "Default = max 0.5 m" and d.tol.suffix() == " %"
    assert "not a size" in d.tol.toolTip() and d.tol.value() == pytest.approx(2.0)
    labels = [x.text() for x in d.findChildren(QtWidgets.QLabel)]
    assert "m" in labels and any("allowed deflection error" in t for t in labels)
    mm = m.convert_units("N-mm")  # (another unit system: the size in its own length unit)
    assert AreaMeshDialog("Slab", mm, "auto", None, lambda: None, window).default.text() == "Default = max 500 mm"
    # through the command: an undoable step, results kept
    doc.results = object()
    doc.dirty = False

    def set_tol(t):
        with doc.named("Fine Mesh Allowed Error"):
            doc.edit_design(lambda x: setattr(x.options, "mesh_refine_tolerance", float(t)))
    d.set_tolerance = set_tol
    d.tol.setValue(5.0)
    assert d.apply_tolerance() is True
    assert doc.model.options.mesh_refine_tolerance == pytest.approx(0.05) and doc.results is not None and doc.dirty
    assert doc.undo_name() == "Fine Mesh Allowed Error"
    doc.undo()
    assert doc.model.options.mesh_refine_tolerance == pytest.approx(0.02)
    again = AreaMeshDialog("Slab", doc.model, "auto", None, lambda: None, window)
    assert again.tol.value() == pytest.approx(2.0) and again.apply_tolerance() is False  # (nothing changed: no step)
    doc.results = None
    src = (Path(__file__).parents[2] / "structstudio" / "app" / "menu_commands.py").read_text(encoding="utf-8")
    assert "dlg.set_tolerance = set_tolerance" in src and "changed_outside()\n                return v" not in src


# ------------------------------------------------------------------ D1 rebar labels
def test_d1_a_member_with_bars_and_no_tag_is_labelled_by_its_bars(app):
    """Before: every untagged member with bars was labelled "rebar"."""
    from structstudio.app import scene
    m = two_storey()
    col = m.frames["C0"]
    assert not col.rebar.label
    text = scene.untagged_text(m, col, col.rebar)
    assert text == f"{col.rebar.bar_count()}-{col.rebar.bar_size}" == "8-DB20"
    beam = next(f for f in m.frames.values() if f.type == "Beam" and getattr(f, "rebar", None) is not None)
    z = beam.rebar.zones.get("mid") or next(iter(beam.rebar.zones.values()))
    assert scene.untagged_text(m, beam, beam.rebar) == f"T {z.top_text()}, B {z.bottom_text()}"
    col.rebar.label = "C1"
    with patch.object(scene, "_text_labels", lambda pts, texts, *a, **k: [texts.GetValue(i) for i in range(texts.GetNumberOfValues())]):
        got = scene.build_rebar_set_labels(m)
        every = [t for v in got.values() for t in v]
        assert "C1" in every and "8-DB20" in every and "rebar" not in every and not any(t.startswith("rebar") for t in every)
        # "N.A" on the members without bars is the owner's choice (9 Dec) - and can be turned off
        bare = next(f for f in m.frames.values() if f.type == "Beam")
        bare.rebar = None
        assert "N.A" in scene.build_rebar_set_labels(m).get("rebar_none", [])
        assert "rebar_none" not in scene.build_rebar_set_labels(m, none=False)


def test_d1_the_n_a_labels_have_their_own_display_option():
    from structstudio.app.display import DisplayOptions
    o = DisplayOptions()
    assert o.rebar_none is True and DisplayOptions.from_dict(o.to_dict()).rebar_none is True
    assert DisplayOptions.from_dict({"rebar_sets": True}).rebar_none is True  # (older arrangements: as before)
    src = (Path(__file__).parents[2] / "structstudio" / "app" / "display.py").read_text(encoding="utf-8")
    assert '("rebar_none", "Rebar labels: N.A where none")' in src


# ------------------------------------------------------------------ D2 column window
def test_d2_the_stack_labels_are_not_cut_and_say_no_tag(app, window):
    """Before: "ties RB9 @ 0.1, ends @ 0...." cut with dots, and "rebar (no tag)"."""
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    d = ColumnRebarDialog(window.doc, ["C0", "U0"], window)
    try:
        rows = d.stack_data() if hasattr(d, "stack_data") else None
        src = (Path(__file__).parents[2] / "structstudio" / "app")
        assert 'name = r.label or "no tag"' in (src / "column_rebar_dialog.py").read_text(encoding="utf-8")
        views = (src / "reinforcement_views.py").read_text(encoding="utf-8")
        assert 'fitted += [(part, False) for part in t.split(", ")]' in views
        t = d.tab_of["C0"]
        assert t.end_length.text() == "0.45 m"  # (lo: was "0.483333 m" before 11 Dec; stays rounded)
    finally:
        d.reject()


# ------------------------------------------------------------------ D3 rotations
def test_d3_rotations_in_the_results_table_have_six_decimals(app):
    """Before: 8.37002e-05.  Now 0.000084 - and a rotation too small for six decimals keeps
    its digits rather than reading 0."""
    from structstudio.app.panels import _RowsModel, table_places
    m = two_storey()
    places = table_places(m, "Joint displacements")
    assert places["Rx"] == places["Ry"] == places["Rz"] == 6 and places["Ux"] == table_places(m, "Joint displacements")["Uy"]
    mr = _RowsModel()
    mr.set_rows([{"Point": "P", "Ux": 0.0003, "Ry": 8.37002e-05, "Rz": 4.2e-9, "Rx": 0.0}]) if hasattr(mr, "set_rows") else None
    if not getattr(mr, "rows", None):
        mr.beginResetModel(); mr.rows = [{"Point": "P", "Ux": 0.0003, "Ry": 8.37002e-05, "Rz": 4.2e-9, "Rx": 0.0}]
        mr.cols = ["Point", "Ux", "Ry", "Rz", "Rx"]; mr._base_cols = list(mr.cols); mr.endResetModel()
    mr.places = places
    cell = lambda c: mr.index(0, mr.cols.index(c)).data()
    assert cell("Ry") == "0.000084" and cell("Rx") == "0.000000" and cell("Rz") == "0.0000000042"
    assert "e-" not in cell("Ry") + cell("Rz")
    assert "Rx" not in table_places(m, "Joint reactions")


# ------------------------------------------------------------------ D4 decimals
def test_d4_number_boxes_show_the_decimals_of_their_unit(app, window):
    """Before: the load tools' boxes showed four decimals whatever the unit ("0.0000") and the
    strips form "0.300 m".  What is typed is kept (0.075 stays 0.075)."""
    from structstudio.app.forms import UnitSpin
    from structstudio.app.strip_dialog import AutoStripsDialog
    from structstudio.display_units import DisplayUnits
    s = UnitSpin(2)
    s.setRange(-1e9, 1e9)
    s.setValue(0.0)
    assert s.text() == "0.00"
    s.setValue(12.5)
    assert s.text() == "12.50"
    s.setValue(0.075)
    assert s.text() == "0.075" and s.value() == pytest.approx(0.075)  # (not rounded to 0.08)
    s0 = UnitSpin(0)
    s0.setRange(0, 1e9)
    s0.setValue(250.0)
    assert s0.text() == "250"
    d = AutoStripsDialog(window.doc.model, None, window)
    places = DisplayUnits.of(window.doc.model).decimals("coordinates")
    assert isinstance(d.tol, UnitSpin) and d.tol.places == places == 2 and d.tol.text() == "0.30 m"
    src = (Path(__file__).parents[2] / "structstudio" / "app" / "object_props.py").read_text(encoding="utf-8")
    assert "sp = UnitSpin(du.decimals(item)" in src and "sp.setDecimals(4)" not in src


# ------------------------------------------------------------------ D5 menu tick
def test_d5_show_rebar_labels_in_the_menu_is_ticked_as_the_toolbar_button(app, window):
    """Before: the menu entry had no tick (the toolbar button had)."""
    a = window.menu_actions["design.concrete.sets_show"]
    window._sync_display_actions()
    assert a.isCheckable() and a.isChecked() is False and window.act_rebar_labels.isChecked() is False
    window.toggle_rebar_set_labels()
    window._sync_display_actions()
    assert a.isChecked() and window.act_rebar_labels.isChecked()
    a.trigger()  # (from the menu: off again, both)
    window._sync_display_actions()
    assert not a.isChecked() and not window.act_rebar_labels.isChecked()
    assert not any(v.display_options.rebar_sets for v in window.views.viewports)


# ------------------------------------------------------------------ D6 forms
def test_d6_load_case_fields_are_chosen_not_typed(app):
    """Before: "Acceleration loads", "Stiffness from", "Design type" (load cases) and "Auto
    load" (load patterns) were empty boxes to type into, with no word on what to type."""
    import dataclasses
    from structstudio.app.panels import NO_CHOICE, ScaleTable, _parse, field_editor
    from structstudio.model.loads import LinearStaticCase, LoadPattern
    m = two_storey()
    if not m.load_patterns:
        m.add_load_pattern("P")
    pat = next(iter(m.load_patterns))
    m.add_linear_static_case("Wind", {pat: 1.0})
    m.add_pdelta_case("PD", {pat: 1.0})
    case = m.load_cases["Wind"]
    f = {x.name: x for x in dataclasses.fields(LinearStaticCase)}
    assert field_editor(case, f["design_type"], case.design_type, 1.0, m) is None  # (kept with the file, not typed)
    assert field_editor(m.load_patterns[pat], {x.name: x for x in dataclasses.fields(LoadPattern)}["auto_load"],
                        None, 1.0, m) is None
    acc = field_editor(case, f["acceleration_loads"], case.acceleration_loads, 1.0, m)
    assert isinstance(acc, ScaleTable) and acc.choices == ["UX", "UY", "UZ"]
    acc.add_row("UX", "0.2")
    assert _parse(acc, case.acceleration_loads) == {"UX": 0.2}
    acc.add_row("UQ", "1")
    with pytest.raises(ValueError):
        _parse(acc, case.acceleration_loads)  # (a direction that is not one of the three)
    st = field_editor(case, f["stiffness_from"], case.stiffness_from, 1.0, m)
    items = [st.itemText(i) for i in range(st.count())]
    assert isinstance(st, QtWidgets.QComboBox) and items == ["(none)", "PD"] and st.currentText() == "(none)"
    assert _parse(st, None) is None  # (none: its own stiffness)
    st.setCurrentText("PD")
    assert _parse(st, None) == "PD"
    case.stiffness_from = "Gone"  # (a name from an older file that is not there: shown, not dropped)
    st = field_editor(case, f["stiffness_from"], "Gone", 1.0, m)
    assert st.currentText() == "Gone (not defined)" and _parse(st, "Gone") == "Gone"
    assert f["stiffness_from"].metadata["label"] == "Stiffness of P-Delta case"
    # the values are kept in the file as before
    case.design_type = "Dead"
    assert Model.from_dict(m.to_dict()).load_cases["Wind"].design_type == "Dead"


def test_d6_mass_source_patterns_are_a_table(app, window):
    """Before: one line of text "name=multiplier, ..." to type."""
    from structstudio.app.dialogs import MassSourceDialog
    m = window.doc.model
    if not m.load_patterns:
        m.add_load_pattern("Dead")
        m.add_load_pattern("Live")
    pats = list(m.load_patterns)
    ms = next(iter(m.mass_sources.values()))
    ms.load_patterns = {pats[0]: 1}
    d = MassSourceDialog(m, ms, window)
    t = d.patterns.table
    assert [t.horizontalHeaderItem(c).text() for c in range(2)] == ["Load pattern", "Multiplier"]
    assert t.rowCount() == 1 and t.cellWidget(0, 0).currentText() == pats[0] and t.item(0, 1).text() == "1"
    assert not [e for e in d.findChildren(QtWidgets.QLineEdit) if "=" in (e.placeholderText() + e.text())]
    v = d.values()
    assert v["patterns"] == {pats[0]: 1.0} and v["element"] is bool(ms.include_element_mass)
    d.patterns.add_row("no such pattern", "1")
    with patch.object(QtWidgets.QMessageBox, "warning") as said:
        d.accept()
    assert "is not defined" in said.call_args[0][2] and d.result() != QtWidgets.QDialog.Accepted


# ------------------------------------------------------------------ D7
def test_d7_auto_tag_says_what_the_floor_number_is_for():
    src = (Path(__file__).parents[2] / "structstudio" / "app" / "menu_commands.py").read_text(encoding="utf-8")
    assert '"Beams: floor number in front (2B1, 2B2 ... 3B1)"' in src and '"Beams: floor number of the base level"' in src
    assert re.search(r'A column has one tag for its "\s+"whole stack\."', src)


# ------------------------------------------------------------------ D8
def test_d8_diagram_labels_of_the_same_value_at_one_place_are_one():
    """Before: two members meeting at a joint with the same moment were both labelled there -
    one "-17.41" printed on the other."""
    from structstudio.app.scene import merge_same_labels
    a, b = np.array([3.0, 0.0, 3.0]), np.array([0.0, 0.0, 3.0])
    out = merge_same_labels([a, a + 1e-9, a, b], ["-17.41", "-17.41", "+5.00", "-17.41"], [1.0, 3.0, 2.0, 1.0], 1e-6)
    assert [(t, w) for _p, t, w in out] == [("-17.41", 3.0), ("+5.00", 2.0), ("-17.41", 1.0)]
    assert np.allclose(out[0][0], a) and np.allclose(out[2][0], b)


def test_d8_edits_made_from_forms_are_named_in_undo(app, window):
    """Before: Undo read "Undo Edit" after every edit made from a form."""
    doc = window.doc
    with doc.named("Column Rebar"):
        doc.edit_design(lambda m: setattr(m.frames["C0"].rebar, "label", "C9"))
    assert doc.undo_name() == "Column Rebar"
    window._sync_undo_names()
    assert window.act_undo.text() == "Undo Column Rebar"
    doc.command_name = "Move"  # (a command that names itself keeps its name)
    with doc.named("Column Rebar"):
        doc.edit_design(lambda m: setattr(m.frames["C0"].rebar, "label", "C8"))
    assert doc.undo_name() == "Move" and doc.command_name == "Move"
    doc.command_name = None
    doc.undo(); doc.undo()
    assert window.doc.model.frames["C0"].rebar.label in ("", None)
    for name, path in (("Beam Rebar", "beam_rebar_dialog.py"), ("Column Rebar", "column_rebar_dialog.py"),
                       ("Project Settings", "project_settings_dialog.py"), ("Rebar Sizes", "rebar_manager.py")):
        src = (Path(__file__).parents[2] / "structstudio" / "app" / path).read_text(encoding="utf-8")
        assert f'self.doc.named("{name}")' in src, path


def test_d8_show_loads_ok_as_it_opens_shows_the_first_pattern(app):
    """Before: nothing was ticked, and OK warned "Tick at least one load pattern"."""
    from structstudio.app.load_display import ShowLoadsDialog
    m = Model.from_json(str(DATA / "outputs" / "winds-new.ssj.json"))
    first = next(iter(m.load_patterns))
    d = ShowLoadsDialog(m, {"joint", "frame", "area", "panel"}, {}, "", None)
    assert d.selection() == ({first: 1.0}, first)
    with patch.object(QtWidgets.QMessageBox, "warning", side_effect=AssertionError("warned")):
        d.accept()
    assert d.result() == QtWidgets.QDialog.Accepted
    shown = {list(m.load_patterns)[-1]: 1.0}  # (what is shown already stays the choice)
    assert ShowLoadsDialog(m, {"joint"}, shown, "", None).selection()[0] == shown


def test_d8_tolerances_have_their_unit(app, window):
    """Before: "Merge tolerance 0.01" with no unit."""
    from structstudio.app import menu_commands as MC
    asked = []
    window.state.set_selection(list(window.doc.model.points)[:2]) if hasattr(window.state, "set_selection") else None

    def ask(_parent, title, fields, **_k):
        asked.append((title, fields))
        return None
    with patch.object(MC, "ask", ask):
        window.state.points = set(list(window.doc.model.points)[:2])
        window.menu_commands()["edit.merge_joints"]()
        window.options_tolerances() if hasattr(window, "options_tolerances") else None
    fields = [f for _t, fs in asked for f in fs]
    assert fields and all(len(f) > 3 and f[3].get("item") == "coordinates" for f in fields if "tolerance" in f[1].lower())
    from structstudio.app.forms import FormDialog
    d = FormDialog("Merge Selected Joints", asked[0][1], window)
    assert "Merge tolerance [m]" in [x.text() for x in d.findChildren(QtWidgets.QLabel)]


def test_d8_window_title_bars_follow_the_theme(app):
    src = (Path(__file__).parents[2] / "structstudio" / "app" / "workspace.py").read_text(encoding="utf-8")
    assert "pal = QtWidgets.QApplication.palette()" in src and "self.label.setPalette(lp)" in src


# ------------------------------------------------------------------ C2
def test_c2_the_colour_and_size_forms_open_quickly(app, window):
    """The audit measured 2.5 - 7 s to open Graphics Colors / Sizes.  Measured again on
    13 Dec 2026: 0.04 - 0.07 s (no change was needed).  The limit here is wide on purpose -
    it catches a return to seconds, not a slow machine."""
    for tab in range(3):
        t0 = time.perf_counter()
        with patch.object(QtWidgets.QDialog, "exec", lambda d: 0):
            window.edit_colors_tab(tab)
        assert time.perf_counter() - t0 < 2.0, tab


# ------------------------------------------------------------------ E2
def test_e2_hints_are_short(app, window):
    """Before (characters): the Assign hint 150, the Select guide 205, the Auto Design Strips
    note 262, the line of Rebar 3D 130+."""
    from structstudio.app.strip_dialog import AutoStripsDialog
    from structstudio.app.tools import SelectTool
    guide = SelectTool.hint(window.state.tool) if isinstance(window.state.tool, SelectTool) else ""
    assert guide and len(guide) < 125 and "Tab = next object under the cursor" in guide
    d = AutoStripsDialog(window.doc.model, None, window)
    note = next(x for x in d.findChildren(QtWidgets.QLabel) if "Column strips" in x.text())
    assert len(note.text().split("\n")[0]) < 130 and note.toolTip()
    src = Path(__file__).parents[2] / "structstudio" / "app"
    props = (src / "object_props.py").read_text(encoding="utf-8")
    assert 'f"Pick {tool.plural()}: click / window."' in props and "Apply = assign and pick the" not in props
    r3 = (src / "rebar_3d_view.py").read_text(encoding="utf-8")
    assert "to turn, middle drag to pan" not in r3 and '" · click a bar to name it"' in r3 and "Right drag: turn." in r3
    drift = (src / "slab_drift_dialog.py").read_text(encoding="utf-8")
    assert "(none ticked: default)" in drift and "(none ticked: all)" in drift
