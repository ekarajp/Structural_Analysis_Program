"""Whole-program audit of 2026-12-03, round 3: panel loads (CIV-05, CIV-06), SAFE text field
names (CIV-07), forms and results (UI-01 - UI-07) and Options > Number Format.

* CIV-05 Loads on Panel showed a "3" (Local 3) load as Gravity: OK untouched reversed it;
* CIV-06 a value it could not read (39..24) or a varying load with one end left empty: OK
  dropped the whole row;
* CIV-07 quoted multi-word field names ("Subgrade Modulus"=...) were read as their last word:
  springs (and a whole .$sf model) lost;
* UI-01 the load case factors were one text line: "P=1,5" kept 1.0, a part without "=" was
  dropped, a name twice kept the last;
* UI-02 the combination form had no cases / factors to edit;
* UI-03 the Base reactions table had FX FY FZ of the maximum only (no min, moments, case);
* UI-04 the problems of one project stayed listed (and located) in the next one;
* UI-05 Mode Shape offered static cases and modes 1-999 (999 drew mode 2);
* UI-06 Export Results had neither combinations nor shell forces;
* UI-07 Capture said "Picture saved" when nothing could be written."""
import json
import os
import shutil
import subprocess
import sys
from unittest.mock import patch

import pytest

from structstudio import Model, analyze
from structstudio.engine.kernel import SciPyKernel
from structstudio.model import FIXED, FrameSection, ShellSection
from structstudio.model.objects import PanelLoad, PanelLoadCase

CHILD = os.environ.get("STRUCTSTUDIO_GUI_CHILD") == "1"
gui = pytest.mark.skipif(not CHILD, reason="runs in the child interpreter (test_gui_in_subprocess)")
core = pytest.mark.skipif(CHILD, reason="parent only")
HERE = os.path.dirname(__file__)
SAFE = os.path.join(HERE, "..", "verification", "data", "safe")


@pytest.fixture(scope="module")
def app():
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(autouse=True)
def _close_forms():
    """The forms of a test are closed and deleted before the next one (none left for the
    interpreter's exit)."""
    yield
    try:
        from PySide6 import QtWidgets
    except ImportError:
        return
    qa = QtWidgets.QApplication.instance()
    if qa is None:
        return
    for w in qa.topLevelWidgets():
        if isinstance(w, QtWidgets.QDialog):
            w.close()
            w.deleteLater()
    qa.processEvents()


@pytest.fixture
def mode():
    from structstudio.app import numbers as N
    yield N
    N.set_mode("auto")


def cantilever():
    """A 3 m cantilever, 10 kN down in P and 20 kN down in L at the tip."""
    m = Model("Cantilever", "kN m")
    m.add_material("S", E=200e6, nu=.3, weight_density=0, type="Steel")
    m.add_frame_section(FrameSection("Eq", "S", A=.01, I22=1e-4, I33=1e-4, J=1e-4, As2=0, As3=0))
    a, b = m.add_point(0, 0, 0, restraints=FIXED), m.add_point(3, 0, 0)
    m.add_frame(a, b, "Eq", name="B1")
    for p, f in (("P", 10.0), ("L", 20.0)):
        m.add_load_pattern(p, "Other")
        m.add_point_load(b.name, p, force=(0, 0, -f))
    m.add_linear_static_case("P", {"P": 1})
    m.add_linear_static_case("L", {"L": 1})
    return m


def fz(m, case):
    r = analyze(m, cases=list(m.load_cases), kernel=SciPyKernel())
    return float(r.base_reaction_envelope(case).max[2])


# --------------------------------------------------------------------------- numbers
@core
def test_number_format_setting_reads_the_ambiguous_number_one_way(mode):
    N = mode
    N.set_mode("point")
    assert N.parse_number("1,000") == 1000 and N.parse_number("1.000") == 1.0 and N.format_number(1.5) == "1.5"
    N.set_mode("comma")
    assert N.parse_number("1,000") == 1.0 and N.parse_number("1.000") == 1000 and N.format_number(1.5) == "1,5"
    for m in ("point", "comma"):  # what can be read one way only is read so in both
        N.set_mode(m)
        assert N.parse_number("1,5") == 1.5 and N.parse_number("39,24") == 39.24 and N.parse_number("1.234,5") == 1234.5
        with pytest.raises(ValueError):
            N.parse_number("39..24")

    class S:
        def __init__(self, v):
            self.v = v

        def value(self, k, d=None):
            return self.v
    assert N.load_mode(S("comma")) == "comma" and N.decimal_sign() == ","
    assert N.load_mode(S("nonsense")) == "auto"


# --------------------------------------------------------------------------- UI-01 / UI-02
def _define(app, model, attr):
    from structstudio.app.dialogs import DefineDialog, combo_factory, static_case_factory
    from structstudio.app.document import Document
    doc = Document(model)
    fac = combo_factory if attr == "load_combinations" else static_case_factory
    return doc, DefineDialog(doc, attr, attr, fac)


def _table(dlg, field):
    from structstudio.app.panels import ScaleTable
    ed = dlg.form.editors[field]
    assert isinstance(ed, ScaleTable)
    return ed


def _set(t, rows):
    while t.table.rowCount():
        t.table.removeRow(0)
    for name, sc in rows:
        r = t.add_row()
        t.table.cellWidget(r, 0).setCurrentText(name)
        t.table.item(r, 1).setText(sc)


@gui
@pytest.mark.parametrize("rows, bad", [
    ([("P", "1,5")], None),              # (was 1.0)
    ([("P", "1.5")], None),
    ([("P", "1.2"), ("Lx", "1.6")], "'Lx' is not defined"),  # (a misspelt name: was dropped)
    ([("P", "1"), ("P", "2")], "listed twice"),            # (was 2 alone)
    ([("P", "1..5")], "is not a number"),
])
def test_ui01_load_case_factors_are_rows_checked_on_ok(app, mode, rows, bad):
    from PySide6 import QtWidgets
    mode.set_mode("point")
    m = cantilever()
    doc, dlg = _define(app, m, "load_cases")
    dlg.list.setCurrentRow(list(dlg.table).index("P"))
    _set(_table(dlg, "loads"), rows)
    with patch.object(QtWidgets.QMessageBox, "warning", lambda *a: a[2]) as w:
        msgs = []
        w.side_effect = None
        with patch.object(QtWidgets.QMessageBox, "warning", lambda *a: msgs.append(a[2])):
            dlg.accept()
    if bad is None:
        assert not msgs and doc.model.load_cases["P"].loads == {"P": 1.5}
        assert fz(doc.model, "P") == pytest.approx(15.0)
    else:
        assert msgs and bad in msgs[0] and dlg.result() != QtWidgets.QDialog.Accepted
        assert doc.model.load_cases["P"].loads == {"P": 1.0}  # nothing changed
        assert _table(dlg, "loads").table.rowCount() == len(rows)  # what was typed is still there


@gui
def test_ui02_a_new_combination_gets_its_cases_and_factors(app, mode, tmp_path):
    from PySide6 import QtWidgets
    m = cantilever()
    doc, dlg = _define(app, m, "load_combinations")
    with patch.object(QtWidgets.QInputDialog, "getText", lambda *a, **k: ("ทดสอบ 1.2P+1.6L", True)):
        dlg.add()
    t = _table(dlg, "items")
    assert t.choices == ["P", "L"] and t.table.rowCount() == 1
    _set(t, [("P", "1.2"), ("L", "1.6")])
    dlg.accept()
    c = doc.model.load_combinations["ทดสอบ 1.2P+1.6L"]
    assert [(i.name, i.scale, i.is_combo) for i in c.items] == [("P", 1.2, False), ("L", 1.6, False)]
    path = tmp_path / "c.ssj.json"
    doc.model.to_json(str(path))
    m2 = Model.from_json(str(path))
    assert fz(m2, "ทดสอบ 1.2P+1.6L") == pytest.approx(44.0)  # (was 10)
    # opened again: the form shows 1.2 and 1.6
    doc2, dlg2 = _define(app, m2, "load_combinations")
    dlg2.list.setCurrentRow(0)
    t2 = _table(dlg2, "items")
    assert [(t2.table.cellWidget(r, 0).currentText(), t2.table.item(r, 1).text()) for r in range(2)] == \
        [("P", "1.2"), ("L", "1.6")]


@gui
def test_ui01_ask_form_keeps_an_unreadable_number_open(app, mode):
    from PySide6 import QtWidgets
    from structstudio.app.forms import FormDialog
    d = FormDialog("T", [("a", "Angle", 1.0)])
    d._widgets["a"].setText("1..2")
    msgs = []
    with patch.object(QtWidgets.QMessageBox, "warning", lambda *a: msgs.append(a[2])):
        d.accept()
    assert msgs and "1..2" in msgs[0] and d.result() != QtWidgets.QDialog.Accepted
    d._widgets["a"].setText("2,5")
    d.accept()
    assert d.values()["a"] == 2.5


# --------------------------------------------------------------------------- CIV-05 / CIV-06
def _panel_model():
    m = Model("Panel", "kN m")
    m.add_material("C", E=25e6, nu=.2, weight_density=0)
    m.add_shell_section(ShellSection("S", "C", thickness=.2))
    m.add_load_pattern("LIVE", "Live")
    m.add_load_pattern("W", "Wind")
    return m


@gui
@pytest.mark.parametrize("direction", ["3", "Local 3", "local3", "normal", "Normal", "Gravity", "-z", "X", "-Y",
                                       "XProjected"])
def test_civ05_ok_on_an_untouched_panel_form_changes_nothing(app, mode, direction):
    from structstudio.app.panel_dialog import PanelLoadDialog
    m = _panel_model()
    pts = [(0, 0, 0), (8, 0, 0), (8, 8, 0), (0, 8, 0)]
    loads = [PanelLoadCase("LIVE", 3.0, direction), PanelLoadCase("W", 1.25, "X")]
    p = PanelLoad("PL1", pts, "shells", None, loads)
    d = PanelLoadDialog(m, p)
    assert d.table.cellWidget(0, 1).currentText() != "Gravity" or direction.lower() in ("gravity", "-z")
    d.accept()
    out = d.value()
    assert [(ld.pattern, ld.value, ld.direction, ld.varying) for ld in out.loads] == \
        [(ld.pattern, ld.value, ld.direction, ld.varying) for ld in loads]  # (3: was Gravity, -192 -> +192 kN)


@gui
@pytest.mark.parametrize("lower, upper, why", [("39..24", "0", "not a number"), ("39,24", "0", None),
                                               ("39.24", "", "both the lower and the upper")])
def test_civ06_a_value_that_cannot_be_read_keeps_the_form_and_the_row(app, mode, lower, upper, why):
    from PySide6 import QtWidgets
    from structstudio.app.panel_dialog import PanelLoadDialog
    mode.set_mode("point")
    m = _panel_model()
    wall = [(0, 0, 0), (5, 0, 0), (5, 0, 4), (0, 0, 4)]
    p = PanelLoad("PL1", wall, "shells", None, [PanelLoadCase("LIVE", 19.62, "Normal", True, 39.24, 0.0)])
    d = PanelLoadDialog(m, p)
    d.table.item(0, 3).setText(lower)
    d.table.item(0, 4).setText(upper)
    msgs = []
    with patch.object(QtWidgets.QMessageBox, "warning", lambda *a: msgs.append(a[2])):
        d.accept()
    if why:
        assert msgs and why in msgs[0] and d.result() != QtWidgets.QDialog.Accepted  # (was: closed, 0 rows)
        assert d.table.rowCount() == 1 and d.table.currentColumn() in (3, 4)
    else:
        assert not msgs and d.value().loads[0].value_lower == pytest.approx(39.24)


@gui
def test_civ06_an_existing_row_emptied_is_refused_a_new_empty_row_is_not_a_load(app, mode):
    from PySide6 import QtWidgets
    from structstudio.app.panel_dialog import PanelLoadDialog
    m = _panel_model()
    p = PanelLoad("PL1", [(0, 0, 0), (4, 0, 0), (4, 4, 0), (0, 4, 0)], "shells", None, [PanelLoadCase("LIVE", 2.0)])
    d = PanelLoadDialog(m, p)
    d._add_row()  # a new row left empty
    assert len(d.value().loads) == 1
    d.table.item(0, 2).setText("")
    msgs = []
    with patch.object(QtWidgets.QMessageBox, "warning", lambda *a: msgs.append(a[2])):
        d.accept()
    assert msgs and "Delete" in msgs[0]
    d.table.setCurrentCell(0, 2)
    d.table.removeRow(0)  # removed on purpose (the Delete button)
    d.table.removeRow(0)
    d.accept()
    assert d.value().loads == []


# --------------------------------------------------------------------------- CIV-07
@core
def test_civ07_quoted_field_names_are_read_whole():
    from structstudio.io.csi_tables import _parse_record
    assert _parse_record('   Name=SOIL   "Subgrade Modulus"=20000   "Nonlinear Option"="Compression Only"') == \
        [("Name", "SOIL"), ("Subgrade Modulus", "20000"), ("Nonlinear Option", "Compression Only")]
    assert _parse_record('UniqueName="2"   "Spring Property"="1"  X=') == \
        [("UniqueName", "2"), ("Spring Property", "1"), ("X", "")]


@core
def test_civ07_display_name_file_imports_as_the_field_key_file(tmp_path):
    from structstudio.io.importers import import_model
    src = open(os.path.join(SAFE, "S06a-Thick.$sf"), encoding="utf-8", errors="replace").read()
    a = import_model(os.path.join(SAFE, "S06a-Thick.$sf"))
    b = import_model(os.path.join(SAFE, "S06a-Thick.SAFE.tables.txt"))
    ma, mb = a.model if hasattr(a, "model") else a, b.model if hasattr(b, "model") else b
    assert (len(ma.points), len(ma.areas), len(ma.frames)) == (len(mb.points), len(mb.areas), len(mb.frames)) == (39, 16, 4)
    assert sorted(x.spring for x in ma.areas.values()) == sorted(x.spring for x in mb.areas.values())  # (was 1 point)
    assert len(ma.line_springs) == len(mb.line_springs) == 4
    assert any("compression only" in w for w in a.warnings)
    # a soil property with display names: k kept, compression only reported
    code = src  # (any SAFE text with a soil property)
    f2k = tmp_path / "soil.f2k"
    f2k.write_text('TABLE:  "PROGRAM CONTROL"\n   ProgramName=SAFE   Version=12.3.2   CurrUnits="KN, m, C"\n\n'
                   'TABLE:  "OBJ GEOM - POINT COORDINATES"\n' +
                   "".join(f"   Point={i + 1}   GlobalX={x}   GlobalY={y}   GlobalZ=0\n"
                           for i, (x, y) in enumerate([(0, 0), (8, 0), (8, 8), (0, 8)])) +
                   '\nTABLE:  "MATERIAL PROPERTIES 02 - BASIC MECHANICAL PROPERTIES"\n'
                   '   Material=C30   UnitWeight=24   E1=25000000   U12=0.2\n\n'
                   'TABLE:  "SLAB PROPERTIES 02 - SOLID SLABS"\n   Slab=S25   Type=Slab   MatProp=C30   Thickness=0.25\n\n'
                   'TABLE:  "OBJ GEOM - AREAS 01 - GENERAL"\n   Area=1   NumPoints=4   Point1=1   Point2=2   Point3=3   Point4=4\n\n'
                   'TABLE:  "SLAB PROPERTY ASSIGNMENTS"\n   Area=1   SlabProp=S25\n\n'
                   'TABLE:  "SOIL PROPERTIES"\n   Name=SOIL   "Subgrade Modulus"=20000   "Nonlinear Option"="Compression Only"\n\n'
                   'TABLE:  "SOIL PROPERTY ASSIGNMENTS"\n   Area=1   SoilProp=SOIL\n', encoding="utf-8")
    r = import_model(str(f2k))
    mm = r.model if hasattr(r, "model") else r
    assert len(mm.areas) == 1 and next(iter(mm.areas.values())).spring == 20000  # (was 0, "Skipped")
    assert any("compression only" in w for w in r.warnings)
    del code


# --------------------------------------------------------------------------- UI-03 / UI-06
def _envelope_model():
    m = cantilever()
    m.load_cases["L"].loads = {"L": -1.0}  # uplift 20 kN
    m.add_combination("SERVICE ENV", {"P": 1.0, "L": 1.0}, type="Envelope")
    return m


@gui
def test_ui03_base_reactions_table_has_both_extremes_moments_and_the_case(app, tmp_path):
    from structstudio.app.document import Document
    from structstudio.app.panels import ResultsPanel, export_rows
    m = _envelope_model()
    doc = Document(m)
    doc.results = analyze(m, kernel=SciPyKernel())
    env = doc.results.base_reaction_envelope("SERVICE ENV")
    assert (env.min[2], env.max[2]) == pytest.approx((-20.0, 10.0))
    p = ResultsPanel(doc)
    p.show()
    p._on_change("results")
    p.table_box.setCurrentText("Base reactions")
    p.case_box.setCurrentText("SERVICE ENV")
    p.refresh()
    rows = p._rows
    assert [r["Case"] for r in rows] == ["SERVICE ENV"] * 2 and [r["Step"] for r in rows] == ["Max", "Min"]
    fzc = next(k for k in rows[0] if k.startswith("FZ"))
    myc = next(k for k in rows[0] if k.startswith("MY"))
    assert (rows[0][fzc], rows[1][fzc]) == pytest.approx((10.0, -20.0))  # (was FZ +10 only)
    assert sorted((rows[0][myc], rows[1][myc])) == pytest.approx(sorted(env.max[4:5].tolist() + env.min[4:5].tolist()))
    path = tmp_path / "base.csv"
    export_rows(rows, str(path))
    text = path.read_text(encoding="utf-8-sig")
    assert "SERVICE ENV" in text and "Min" in text and "MY" in text
    p.case_box.setCurrentText("P")  # a static case: one row, min = max
    p.refresh()
    assert len(p._rows) == 1 and p._rows[0]["Step"] == "Value"


@core
def test_ui06_export_has_combinations_and_shell_forces():
    m = _envelope_model()
    m.add_shell_section(ShellSection("SL", "S", thickness=.2))
    a = m.add_area([(0, 2, 0), (2, 2, 0), (2, 4, 0), (0, 4, 0)], "SL", name="Slab")
    a.mesh_divisions = (7, 7)
    for p in m.points.values():
        if p.y == 2 and p.x == 0:
            p.restraints = FIXED
    m.add_area_load(a.name, "P", 1.0)
    for name in list(m.points):
        if m.points[name].y == 4:
            m.points[name].restraints = FIXED
    r = analyze(m, kernel=SciPyKernel())
    d = json.loads(json.dumps(r.to_dict(shells=True)))
    assert set(d["combinations"]) == {"SERVICE ENV"} and "frame_forces" in d["combinations"]["SERVICE ENV"]
    assert d["combinations"]["SERVICE ENV"]["base_reaction"]["min"][2] == pytest.approx(
        float(r.base_reaction_envelope("SERVICE ENV").min[2]))
    n = len(r.shell_forces_table("P"))
    assert n == 196 and len(d["cases"]["P"]["shell_forces"]) == n  # 49 elements x 4 corners
    assert d["contents"]["shell_forces"] is True
    d0 = r.to_dict()  # the default: combinations, no shell rows
    assert "combinations" in d0 and "shell_forces" not in d0["cases"]["P"]


# --------------------------------------------------------------------------- UI-07
@gui
def test_ui07_capture_says_saved_only_when_written(app, tmp_path):
    from PySide6 import QtGui, QtWidgets
    from structstudio.app.capture import save_picture

    class Win:
        msgs = []

        def statusBar(self):  # noqa: N802
            return self

        def showMessage(self, t, ms=0):  # noqa: N802
            self.msgs.append(t)
    w = Win()
    pm = QtGui.QPixmap(20, 20)
    pm.fill()
    bad = str(tmp_path / "gone" / "x.png")
    good = str(tmp_path / "x.png")
    answers = iter([(bad, ""), (good, "")])
    warned = []
    with patch.object(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: next(answers)), \
            patch.object(QtWidgets.QMessageBox, "warning",
                         lambda *a: warned.append(a[2]) or QtWidgets.QMessageBox.Retry):
        out = save_picture(w, pm, "Capture", "x.png")
    assert warned and "not saved" in warned[0] and "does not exist" in warned[0]
    assert out == good and os.path.isfile(good)
    assert w.msgs[0].startswith("Picture NOT saved") and w.msgs[-1] == f"Picture saved: {good}"


# --------------------------------------------------------------------------- the window
@core
def test_gui_in_subprocess():
    pytest.importorskip("PySide6.QtWidgets")
    env = dict(os.environ, STRUCTSTUDIO_GUI_CHILD="1")
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__]
    if not env.get("DISPLAY") and shutil.which("xvfb-run"):
        cmd = ["xvfb-run", "-a", "-s", "-screen 0 1600x1000x24"] + cmd
        env.pop("QT_QPA_PLATFORM", None)
    else:
        env.setdefault("QT_QPA_PLATFORM", "offscreen")
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    lines = [ln for ln in (proc.stdout + proc.stderr).splitlines() if "WARN|" not in ln]
    assert "passed" in proc.stdout and "failed" not in proc.stdout and "error" not in proc.stdout.lower(), \
        "\n".join(lines[-60:])


@pytest.fixture
def win(app, tmp_path):
    from PySide6 import QtCore
    from structstudio.app.document import Document
    from structstudio.app.mainwindow import MainWindow
    w = MainWindow(Document(cantilever()), QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.IniFormat))
    w.resize(1300, 850)
    w.show()
    app.processEvents()
    yield w
    w.doc.dirty = False
    w.views.finalize()
    w.close()
    w.deleteLater()
    app.processEvents()


@gui
def test_ui04_problems_belong_to_their_project(win, app, tmp_path):
    from structstudio.app import analysis_ui
    a = cantilever()
    a.frames["B1"].section = "NOPE"
    pa, pb = tmp_path / "A.ssj.json", tmp_path / "B.ssj.json"
    a.to_json(str(pa))
    cantilever().to_json(str(pb))
    win.doc.open(str(pa))
    app.processEvents()
    issues = win.validate_model()
    assert any(i.severity == "error" for i in issues) and win._current_issues()
    win.doc.open(str(pb))
    app.processEvents()
    assert win._current_issues() == []  # (was: A's UNKNOWN_SECTION, located on B's B1)
    shown = []
    with patch.object(analysis_ui, "IssuesDialog", lambda *a, **k: shown.append(a)):
        win.show_analysis_issues()
    assert not shown
    assert win.validate_model() == [] and win._current_issues() == []


@gui
def test_ui05_mode_shape_offers_modal_cases_and_their_modes(win, app):
    from PySide6 import QtWidgets
    from structstudio.app import menu_commands
    m = win.doc.model
    m.add_modal_case("Modal", max_modes=2)
    m.points["P2"].mass = (1.0, 1.0, 1.0) if "P2" in m.points else None
    for p in m.points.values():
        if not any(p.restraints):
            p.mass = (1.0, 1.0, 1.0)
    win.doc.results = analyze(m, kernel=SciPyKernel())
    win.doc._emit("results")
    app.processEvents()
    seen, answers = [], iter([{"case": "Modal", "mode": 999}, {"case": "Modal", "mode": 2}])

    def fake_ask(parent, title, fields, note=None):
        seen.append(([f for f in fields if f[0] == "case"][0][3]["choices"], note))
        return next(answers)
    warned = []
    with patch.object(menu_commands, "ask", fake_ask), \
            patch.object(QtWidgets.QMessageBox, "warning", lambda *a: warned.append(a[2])):
        win.display_mode_shape()
    assert seen[0][0] == ["Modal"]  # (static cases and combinations were offered)
    assert warned and "2 mode(s)" in warned[0]  # (999 drew mode 2 silently)
    assert win.case_box.currentText() == "Modal" and win.mode_box.value() == 2


@gui
def test_number_format_menu_saves_the_choice(win, app):
    from structstudio.app import menu_commands
    from structstudio.app import numbers as N
    with patch.object(menu_commands, "ask", lambda *a, **k: {"mode": dict(N.MODES)["comma"]}):
        win.options_number_format()
    try:
        assert N.mode() == "comma" and win.settings_store().value(N.SETTINGS_KEY) == "comma"
        assert "options.number_format" in win.menu_actions
    finally:
        N.set_mode("auto")
