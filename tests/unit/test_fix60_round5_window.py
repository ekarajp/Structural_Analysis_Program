"""The 60-item list of 12 Dec 2026, fifth round: what needs the main window or a screen of a
given size (U07, the commands of CD07, the status line of P-F, About and the exports of P-K /
P-N).  GUI tests run in a child interpreter under xvfb / offscreen, like
tests/unit/test_app_window.py; the small screens are virtual ones (xvfb) - not a real
monitor, not Windows, not a scaled display.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("vtk")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6 import QtCore, QtGui  # noqa: E402

from structstudio import Model, analyze  # noqa: E402
from structstudio.model import FrameSection  # noqa: E402

CHILD = os.environ.get("STRUCTSTUDIO_GUI_CHILD") == "1"
gui = pytest.mark.skipif(not CHILD, reason="runs in the child interpreter (test_gui_in_subprocess)")
DATA = Path(__file__).parents[1] / "data" / "fix60"
SCREENS = ["1024x560", "1280x700", "1920x1040"]


def _child(screen: str, select: str = "", scale: float = 1.0):
    env = dict(os.environ, STRUCTSTUDIO_GUI_CHILD="1")
    env.pop("STRUCTSTUDIO_SCREEN", None)
    env.pop("STRUCTSTUDIO_SCALE", None)
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__]
    if select:
        cmd += ["-k", select]
    if shutil.which("xvfb-run"):
        cmd = ["xvfb-run", "-a", "-s", f"-screen 0 {screen}x24"] + cmd
        env.pop("QT_QPA_PLATFORM", None)
        env.pop("DISPLAY", None)
        if scale == 1.0:
            env["STRUCTSTUDIO_SCREEN"] = screen
        else:  # (the display scale of this process only, as Windows' 125 % ... 250 %)
            env["QT_SCALE_FACTOR"] = f"{scale:g}"
            env["STRUCTSTUDIO_SCALE"] = f"{scale:g}"
    else:
        env.setdefault("QT_QPA_PLATFORM", "offscreen")
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    lines = [ln for ln in (proc.stdout + proc.stderr).splitlines() if "WARN|" not in ln]
    assert "passed" in proc.stdout and "failed" not in proc.stdout and "error" not in proc.stdout.lower(), \
        "\n".join(lines[-60:])


@pytest.mark.skipif(CHILD, reason="parent only")
def test_gui_in_subprocess():
    _child("1600x1000")


@pytest.mark.skipif(CHILD, reason="parent only")
@pytest.mark.skipif(not shutil.which("xvfb-run"), reason="needs a virtual screen of a given size (xvfb-run)")
@pytest.mark.parametrize("screen", SCREENS)
def test_u07_forms_on_a_screen_of(screen):
    """Slab-Column Drift Check, Project Settings and Column Rebar on a 1024 x 560 work area,
    on 1280 x 700 and on a large one: the window and its main buttons are on the screen."""
    _child(screen, "u07")


@pytest.mark.skipif(CHILD, reason="parent only")
@pytest.mark.skipif(not shutil.which("xvfb-run"), reason="needs a virtual screen (xvfb-run)")
@pytest.mark.parametrize("scale", [1.25, 1.5, 1.75, 2.0, 2.5])
def test_pj_forms_at_a_display_scale_of(scale):
    """A 2560 x 1400 screen at 125 ... 250 % (250 %: a work area of 1024 x 560 as the forms
    see it): the same three forms and their buttons stay on the screen, the keys work."""
    _child("2560x1400", "u07", scale)


def two_storey() -> Model:
    return Model.from_json(str(DATA / "detail" / "input-two-storey.ssj.json"))


@pytest.fixture(scope="module")
def app():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def window(app, tmp_path, monkeypatch):
    from structstudio.app.document import Document
    from structstudio.app.mainwindow import MainWindow
    monkeypatch.setenv("STRUCTSTUDIO_RECOVERY_DIR", str(tmp_path / "recovery"))
    w = MainWindow(Document(two_storey()))
    w.doc.ask_unlock = lambda: True
    app.processEvents()
    yield w
    w.doc.dirty = False
    w.views.finalize()
    w.close()
    w.deleteLater()
    app.processEvents()


def _open_winds(window, app, tmp_path):
    """The reviewer's two-winds model opened in the window (a copy) with its results."""
    path = tmp_path / "winds.ssj.json"
    shutil.copyfile(DATA / "outputs" / "winds-new.ssj.json", path)
    window.doc.open(str(path))
    window.doc.results = analyze(window.doc.model)
    window.doc._emit("results")  # (as the end of an analysis tells the window)
    app.processEvents()
    return window.doc.model


def _pump(app, n=8):
    for _ in range(n):
        app.processEvents()
        QtCore.QThread.msleep(25)


# ------------------------------------------------------------------ U07
@gui
def test_u07_the_three_forms_and_their_buttons_are_on_this_screen(app, window):
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    from structstudio.app.project_settings_dialog import ProjectSettingsDialog
    from structstudio.app.slab_drift_dialog import SlabColumnDriftDialog
    if os.environ.get("DISPLAY") is None:
        pytest.skip("no screen of a size here (offscreen)")
    window.show()
    _pump(app)
    scr = QtGui.QGuiApplication.primaryScreen().availableGeometry()
    want = os.environ.get("STRUCTSTUDIO_SCREEN")
    if want:
        assert f"{scr.width()}x{scr.height()}" == want
    scale = float(os.environ.get("STRUCTSTUDIO_SCALE", "1"))
    if scale != 1.0:  # (the screen as the forms see it: smaller by the scale)
        assert QtGui.QGuiApplication.primaryScreen().devicePixelRatio() == pytest.approx(scale)
        assert abs(scr.width() - 2560 / scale) <= 1 and abs(scr.height() - 1400 / scale) <= 1
    forms = [(SlabColumnDriftDialog(window), ("Run Check", "Copy Table", "Close")),
             (ProjectSettingsDialog(window.doc, window), ("OK", "Cancel")),
             (ColumnRebarDialog(window.doc, ["C0", "U0"], window), ("OK", "Cancel"))]
    for form, names in forms:
        form.show()
        _pump(app)
        frame = form.frameGeometry()
        assert scr.contains(frame), (type(form).__name__, frame, scr)
        found = set()
        for b in form.findChildren(QtWidgets.QAbstractButton):
            text = b.text().replace("&", "")
            if text in names and b.isVisible():
                rect = QtCore.QRect(b.mapToGlobal(b.rect().topLeft()), b.size())
                assert scr.contains(rect), (type(form).__name__, text, rect, scr)
                found.add(text)
        assert found == set(names), (type(form).__name__, found)
        if scr.width() >= 1900:  # (room to spare: the size the form asks for, not a corner)
            assert frame.center().x() > scr.width() / 4
        form.close()
        _pump(app, 2)


@gui
def test_u07_keys_reach_the_main_buttons_of_the_drift_form(app, window):
    """Run Check is the default button - pressed by Enter with it in focus (17 Dec 2026: Enter in a
    field no longer presses it), Esc closes: the keyboard works whatever the size."""
    from PySide6 import QtTest
    from structstudio.app.slab_drift_dialog import SlabColumnDriftDialog
    if os.environ.get("DISPLAY") is None:
        pytest.skip("no screen here (offscreen)")
    window.show()
    _pump(app)
    d = SlabColumnDriftDialog(window)
    ran = []
    d.run = lambda *a: ran.append(1)
    d.run_btn.clicked.disconnect()
    d.run_btn.clicked.connect(d.run)
    d.show()
    _pump(app)
    assert d.run_btn.isDefault()
    # (changed on purpose 17 Dec 2026, owner's ask: Enter in a window never presses its default
    # button - only a click, or Enter with the button itself in focus)
    QtTest.QTest.keyClick(d, QtCore.Qt.Key_Return)
    _pump(app, 2)
    assert ran == []
    d.run_btn.setFocus()
    QtTest.QTest.keyClick(d.run_btn, QtCore.Qt.Key_Return)
    _pump(app, 2)
    assert ran == [1]
    QtTest.QTest.keyClick(d, QtCore.Qt.Key_Escape)
    _pump(app, 2)
    assert not d.isVisible()


# ------------------------------------------------------------------ CD07
def _steel_targets(m):
    for frame, like, sec in (("U0", "C40", "X-col"), ("RoofBeam", "B30x60", "X-beam")):
        src = m.frame_sections[like]
        m.add_frame_section(FrameSection.rectangular(sec, "S275", src.t3, src.t2))
        m.frames[frame].section = sec
        m.frames[frame].rebar = None
    m.frames["U6"].rebar = None


@gui
def test_cd07_the_copy_commands_skip_steel_and_say_so(app, window):
    """Copy Column Rebar from C0 to U0 (steel, the same size) and U6 (concrete): "1 column(s)
    copied", U0 named as skipped with its material; Copy Beam Rebar onto a steel beam: 0
    spans.  Undo / Redo: only the concrete column's bars come and go."""
    from structstudio.model.checks import geometry_issues
    from structstudio.model.column_rebar import own_bars
    window.doc.edit(_steel_targets, "model")
    said = []
    window.state.status.connect(said.append)
    window.state.set_selection(frames=["U0", "U6"])
    assert set(window.state.frames) == {"U0", "U6"}
    window._copy_column_rebar_to("C0")
    m = window.doc.model
    assert said[-1].startswith("1 column(s) copied from C0; skipped: U0 (not concrete (Steel S275))")
    assert m.frames["U0"].rebar is None and own_bars(m.frames["U6"]) is not None
    window.doc.undo()
    assert window.doc.model.frames["U6"].rebar is None and window.doc.model.frames["U0"].rebar is None
    window.doc.redo()
    assert own_bars(window.doc.model.frames["U6"]) is not None and window.doc.model.frames["U0"].rebar is None
    window.state.set_selection(frames=["RoofBeam"])
    window._copy_beam_rebar_to("B0")
    assert said[-1].startswith("0 span(s) copied") and "not concrete (Steel S275)" in said[-1]
    assert window.doc.model.frames["RoofBeam"].rebar is None
    assert not [i for i in geometry_issues(window.doc.model) if i.code == "REBAR_SET_NOT_CONCRETE"]


# ------------------------------------------------------------------ P-F
@gui
def test_pf_the_status_line_names_what_the_deformed_shape_shows(app, window, tmp_path):
    _open_winds(window, app, tmp_path)
    assert window.case_box.findText("Two winds") >= 0
    said = []
    window.state.status.connect(said.append)
    window.case_box.setCurrentText("Two winds")
    assert window.displacement_trace_text() == ""  # (no deformed shape shown: nothing claimed)
    window.act_deformed.setChecked(True)
    window._display_changed()
    text = window.displacement_trace_text()
    assert text.startswith("5.372 mm at Top | UX +5.372, UY +0, UZ +0 mm | Two winds > Wind+X | envelope")
    assert said[-1] == "Max displacement: " + text
    window.act_deformed.setChecked(False)
    window._display_changed()
    assert window.displacement_trace_text() == ""


# ------------------------------------------------------------------ P-K / P-N
@gui
def test_pk_about_and_the_exported_results_name_one_build(app, window, tmp_path):
    from structstudio.provenance import build_id, model_hash
    b = build_id()
    about = window.about_text()
    assert f"Structural Studio {b['version']}" in about and f"Build {b['build']}" in about
    program = os.path.dirname(os.path.dirname(os.path.abspath(sys.modules["structstudio"].__file__)))
    assert program in about  # (where this program runs from: two installations are told apart)
    m = _open_winds(window, app, tmp_path)
    out = tmp_path / "results.json"
    with patch("structstudio.app.forms.ask", return_value={"combos": True, "shells": False}), \
            patch.object(QtWidgets.QFileDialog, "getSaveFileName", return_value=(str(out), "JSON (*.json)")):
        window.export_results()
    data = json.loads(out.read_text(encoding="utf-8"))  # (any JSON reader)
    info = data["provenance"]
    assert (info["build"], info["version"]) == (b["build"], b["version"])
    assert info["model"]["sha256"] == model_hash(m) and info["units"] == {"force": "kN", "length": "m", "temperature": "C"}
    assert set(info["results"]["cases"]) >= {"Wind+X", "Wind-Y"} and "cases" in data and data["units"] == "kN-m"


@gui
def test_pn_a_table_exported_from_the_results_panel_is_traced(app, window, tmp_path):
    import csv
    from structstudio.provenance import build_id
    if os.environ.get("DISPLAY") is None:
        pytest.skip("the panel fills when it is on a screen (not offscreen)")
    window.show()
    _pump(app)
    _open_winds(window, app, tmp_path)
    panel = next((p for p in window.findChildren(QtWidgets.QWidget) if type(p).__name__ == "ResultsPanel"), None)
    assert panel is not None
    dock = panel.parentWidget()
    while dock is not None and not isinstance(dock, QtWidgets.QDockWidget):
        dock = dock.parentWidget()
    if dock is not None:
        dock.show()
        dock.raise_()
    _pump(app)
    panel.refresh()
    assert panel.isVisible() and panel._rows, "the results panel shows no table"
    out = tmp_path / "table.csv"
    with patch.object(QtWidgets.QFileDialog, "getSaveFileName", return_value=(str(out), "CSV (*.csv)")):
        panel.export_table()
    with open(out, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    side = json.loads((tmp_path / "table.csv.meta.json").read_text(encoding="utf-8"))
    assert rows and side["build"] == build_id()["build"] and side["columns"] == list(rows[0].keys())
    assert side["table"] and side["case"] == panel.case_box.currentText() and side["results"]["status"] in ("current", "partial")


# ------------------------------------------------------------------ P-M
@gui
def test_pm_every_command_is_available_by_context_or_planned_and_says_so(app, window):
    """The reviewer counted 227 planned places in the menus.  226 after round 5 (Options >
    Auto Save Model built, P-B), 225 after round 7 (Define > Functions > Time History built,
    P-G); each of the others has "(planned)" in its own text (a command that is only off for
    now is grey too, and is not marked); 561 places in all (559 + Help > Installation Check
    and Support Bundle of round 7), 560 since Define > Slab Sections and Wall Sections became
    one item (2026-12-16, the owner's choice: they opened the same window); 561 with Design >
    Deck / Precast Floor Check, Define > Deck / Precast Sections built (224 planned), 562 with Concrete
    Frame Design > Interaction Diagram, 563 with Assign > Slab > Deck / Precast Layout (220 planned
    since Define > Nonlinear Hinges > Frame Hinges, Assign > Frame > Hinges, Display > Static Pushover Curve
    and Hinge Results were built, 2026-12-20; 565 / 221 with Assign > Frame > Auto Hinges and the
    planned Define > Nonlinear Hinges > Wall Hinges; 565 / 219 with Assign > Wall > Wall Hinge and Define >
    Nonlinear Hinges > Wall Hinges built, 2026-12-22) - the list of recent files left out - Equilibrium Check (round 2) and Feature Status among them."""
    import re
    from structstudio.app import feature_status as fs
    rows = fs.inventory(window.menuBar())
    s = fs.summary(rows)
    # (2026-12-22, on purpose: 566 / 219 with Detailing > Add/Edit Wall Rebar - available)
    # (2026-12-22, on purpose: 218 planned since Assign > Frame > Hinge Overwrites was built)
    # (2026-12-23, on purpose: 217 planned since Analyze > Analysis Model for Nonlinear Hinges was built)
    # (2026-12-23, on purpose: 567 with Display > Nonlinear Case Summary - available)
    # (2026-12-24, on purpose: 205 planned since Define > Spring Properties - Point, Line, Area Springs and Soil Profiles -,
    # Assign > Frame > Line Springs and Select / Deselect by them were built; Isolated Column Footings taken out (the owner:
    # a module of their own); 567 with Define > Spring Properties > Link Properties)
    assert s[fs.PLANNED] == 205 and s["commands"] == 567
    assert s[fs.AVAILABLE] + s[fs.CONTEXT] + s[fs.PLANNED] == s["commands"]
    paths = [r["path"] for r in rows]
    assert "Analyze > Equilibrium Check..." in paths and "Help > Feature Status..." in paths
    marked = 0

    def walk(menu):
        nonlocal marked
        for a in menu.actions():
            if a.isSeparator():
                continue
            if a.menu() is not None:
                walk(a.menu())
            elif a.property("planned"):
                assert a.text().endswith(" (planned)") and not a.isEnabled(), a.text()
                marked += 1
            else:
                assert "(planned)" not in a.text(), a.text()
    for a in window.menuBar().actions():
        walk(a.menu())
    assert marked == 205
    assert "Options > Auto Save Model..." in [r["path"] for r in rows if r["status"] == fs.AVAILABLE]
    off = [r["path"] for r in rows if r["status"] == fs.CONTEXT]
    assert "Edit > Undo" in off and all("(planned)" not in p for p in off)
    d = fs.FeatureStatusDialog(window)
    assert f"{s['commands']} commands: {s[fs.AVAILABLE]} available, {s[fs.CONTEXT]} by context, 205 planned" in d.head.text()
    d.show_box.setCurrentText(fs.PLANNED)
    assert d.table.rowCount() == 205
    d.find.setText("equilibrium")
    d.show_box.setCurrentText("All")
    assert d.table.rowCount() == 1 and d.table.item(0, 1).text() == fs.AVAILABLE
    assert any(line.startswith("Analysis cases: ") and "time history" in line for line in fs.limits())
    d.reject()
    doc = (Path(__file__).parents[2] / "docs" / "FEATURE-STATUS.md").read_text(encoding="utf-8")
    line = re.search(r"Commands: (\d+) - available (\d+), by context (\d+), planned (\d+)", doc)
    assert line and [int(v) for v in line.groups()] == [s["commands"], s[fs.AVAILABLE], s[fs.CONTEXT], s[fs.PLANNED]]
    listed = set(re.findall(r"^- (.+?)(?:  `[^`]*`)?$", doc.split("## Planned")[1].split("## ")[0], re.M))
    assert listed == {r["path"] for r in rows if r["status"] == fs.PLANNED}  # (the document names the same commands)


@gui
def test_pm_shortcuts_are_those_of_the_menus(app, window):
    """No two commands share a shortcut (one command standing in two menus has its own in both)."""
    from structstudio.app import feature_status as fs
    rows = [r for r in fs.inventory(window.menuBar()) if r["shortcut"] and r["status"] != fs.PLANNED]
    assert len(rows) > 20
    by_key = {}
    for r in rows:
        by_key.setdefault(r["shortcut"], set()).add(r["command"])
    assert {k: len(v) for k, v in by_key.items() if len(v) > 1} == {}
    same = [r["path"] for r in rows if r["shortcut"] == "S"]
    assert same == ["Draw > Select Object", "Select > Select > Select Object"]  # (one command, two menus)


# ------------------------------------------------------------------ P-K
@gui
def test_pk_a_file_with_a_thai_name_and_spaces_opens_from_the_entry_argument(app, window, tmp_path):
    folder = tmp_path / "งาน ลูกค้า ก"
    folder.mkdir()
    path = folder / "อาคาร สองชั้น.ssj.json"
    shutil.copyfile(DATA / "detail" / "input-two-storey.ssj.json", path)
    window.doc.dirty = False
    window._open(str(path))  # (what main() does with the file a shortcut or a double-click passes)
    assert window.doc.path == str(path) and "C0" in window.doc.model.frames
    assert "อาคาร สองชั้น" in window.windowTitle()


# ------------------------------------------------------------------ P-B
@gui
def test_pb_the_time_between_recovery_points_is_set_in_options(app, window):
    """Options > Auto Save Model: minutes between recovery points of unsaved work, 0 for none;
    a number that is no time is refused and the setting kept."""
    from structstudio.app.recovery import MINUTES
    assert window._recovery_minutes() == MINUTES == 5.0
    with patch("structstudio.app.menu_commands.ask", return_value={"minutes": 2}) as asked:
        window.options_autosave()
    assert asked.call_args[0][2][0][2] == 5.0  # (the form opens with the value in use)
    assert window._recovery_minutes() == 2.0
    with patch("structstudio.app.menu_commands.ask", return_value={"minutes": 0}):
        window.options_autosave()
    assert window._recovery_minutes() == 0.0
    window.doc.dirty = True
    assert window._recovery_tick() is False  # (0: no point is written by the timer)
    window.doc.dirty = False
    for bad in (-1, float("nan"), 5000):
        with patch("structstudio.app.menu_commands.ask", return_value={"minutes": bad}), \
                patch.object(QtWidgets.QMessageBox, "warning", return_value=None) as warned:
            window.options_autosave()
        assert warned.called and window._recovery_minutes() == 0.0
    with patch("structstudio.app.menu_commands.ask", return_value=None):  # (Cancel)
        window.options_autosave()
    assert window._recovery_minutes() == 0.0
