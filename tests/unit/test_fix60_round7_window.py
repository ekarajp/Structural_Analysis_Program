"""The 60-item list of 12 Dec 2026, round 7: what needs the main window or a screen (the record
screen of P-G, the joint in Rebar 3D of P-I, the status line of P-F, the Help commands of
P-L / P-M / P-N, Tab and nested forms of P-J).  GUI tests run in a child interpreter under a
virtual screen (xvfb), like the other *_window files - not a real monitor, not Windows.
"""
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

pytest.importorskip("vtk")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6 import QtCore, QtGui  # noqa: E402

from structstudio import Model, analyze  # noqa: E402

CHILD = os.environ.get("STRUCTSTUDIO_GUI_CHILD") == "1"
gui = pytest.mark.skipif(not CHILD, reason="runs in the child interpreter (test_gui_in_subprocess)")
DATA = Path(__file__).parents[1] / "data" / "fix60"


def _child(screen: str, select: str = ""):
    env = dict(os.environ, STRUCTSTUDIO_GUI_CHILD="1")
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__]
    if select:
        cmd += ["-k", select]
    if shutil.which("xvfb-run"):
        cmd = ["xvfb-run", "-a", "-s", f"-screen 0 {screen}x24"] + cmd
        env.pop("QT_QPA_PLATFORM", None)
        env.pop("DISPLAY", None)
        env["STRUCTSTUDIO_SCREEN"] = screen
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
def test_new_forms_on_a_small_screen():
    """The forms of this round on a 1024 x 560 work area: on the screen, buttons in reach."""
    _child("1024x560", "small_screen")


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


def _pump(app, n=8):
    for _ in range(n):
        app.processEvents()
        QtCore.QThread.msleep(25)


def _need_screen():
    if os.environ.get("DISPLAY") is None:
        pytest.skip("no screen here (offscreen)")


# ------------------------------------------------------------------ P-G / P-L / P-M: forms on the screen
@gui
def test_small_screen_the_new_forms_and_their_buttons_are_on_it(app, window):
    from structstudio.app.feature_status import FeatureStatusDialog
    from structstudio.app.record_dialog import RecordDialog
    _need_screen()
    window.show()
    _pump(app)
    scr = QtGui.QGuiApplication.primaryScreen().availableGeometry()
    want = os.environ.get("STRUCTSTUDIO_SCREEN")
    if want:
        assert f"{scr.width()}x{scr.height()}" == want
    rec = RecordDialog(window.doc, window)
    rec.set_file(str(DATA / "dynamics" / "irregular.txt"))
    for form, names in ((rec, ("Read File...", "Add Function", "Close")), (FeatureStatusDialog(window), ("Copy", "Close"))):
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
        form.close()
        _pump(app, 2)


@gui
def test_pg_the_command_opens_the_record_screen_and_the_graph_is_drawn(app, window):
    """Define > Functions > Time History is a command of this build; the screen draws the
    file's points and those used - the picture is not blank where the record is."""
    from structstudio.app import feature_status as fs
    from structstudio.app.record_dialog import RecordDialog
    rows = {r["path"]: r for r in fs.inventory(window.menuBar())}
    assert rows["Define > Functions > Time History..."]["status"] == fs.AVAILABLE
    assert rows["Define > Functions > Response Spectrum..."]["status"] == fs.PLANNED
    seen = {}

    def run(dlg):
        seen["kind"] = type(dlg).__name__
        return 0
    with patch.object(RecordDialog, "exec", run):
        window.define_th_functions()
    assert seen["kind"] == "RecordDialog"
    _need_screen()
    d = RecordDialog(window.doc, window)
    d.set_file(str(DATA / "dynamics" / "irregular.txt"))
    d.show()
    _pump(app)
    blue = QtGui.QColor("#1f6fb2")

    def blues():
        img = d.plot.grab().toImage()
        return sum(1 for x in range(img.width()) for y in range(img.height())
                   if abs(img.pixelColor(x, y).red() - blue.red()) < 40 and abs(img.pixelColor(x, y).blue() - blue.blue()) < 40
                   and abs(img.pixelColor(x, y).green() - blue.green()) < 40)
    resampled = blues()
    assert resampled > 0  # (the points used, in blue, over the file's own in grey)
    d.set_file(str(DATA / "dynamics" / "two-with-step.txt"))  # (a constant step: used as it is - no second line)
    _pump(app, 2)
    assert d.view["regular"] and blues() == 0
    d.close()


# ------------------------------------------------------------------ P-M / P-L / P-N: Help
@gui
def test_pm_the_list_counts_this_build_and_shows_the_experimental_part(app, window):
    """561 places: Time History functions built (225 planned), Installation Check and Support
    Bundle added; 560 since Define > Slab / Wall Sections became one item (2026-12-16); 561 with Design >
    Deck / Precast Floor Check, Define > Deck / Precast Sections built (224 planned); 562 with Concrete Frame
    Design > Interaction Diagram; 563 with Assign > Slab > Deck / Precast Layout.  "Experimental" shows the one command through which the beta reader is
    reached, with the note; the heading counts it as a part, not as a fourth kind of command."""
    from structstudio.app import feature_status as fs
    rows = fs.inventory(window.menuBar())
    s = fs.summary(rows)
    # (563 / 224 before the hinge commands, 2026-12-20; 565 / 219 with the wall hinge commands, 2026-12-22)
    # (2026-12-22, on purpose: 566 / 219 with Detailing > Add/Edit Wall Rebar - available)
    # (2026-12-23, on purpose: 217 planned since Analyze > Analysis Model for Nonlinear Hinges was built)
    # (2026-12-23, on purpose: 567 with Display > Nonlinear Case Summary - available)
    # (2026-12-24, on purpose: 205 planned since Define > Spring Properties and what assigns and selects them were built)
    assert (s["commands"], s[fs.PLANNED]) == (567, 205) and s[fs.AVAILABLE] + s[fs.CONTEXT] + s[fs.PLANNED] == 567
    paths = [r["path"] for r in rows if r["status"] == fs.AVAILABLE]
    assert "Help > Installation Check..." in paths and "Help > Support Bundle..." in paths
    noted = [r for r in rows if r["note"]]
    assert len(noted) == 1 and noted[0]["path"].startswith("File > Import >") and noted[0]["status"] == fs.AVAILABLE
    d = fs.FeatureStatusDialog(window)
    assert "205 planned; 1 experimental part(s)" in d.head.text()
    d.show_box.setCurrentText(fs.EXPERIMENTAL)
    assert d.table.rowCount() == 1 and "experimental" in d.table.item(0, 3).text()
    assert d.limits.toPlainText().startswith("Experimental: Keyword text files of versions 6-7 (.s2k) - read by the beta reader")
    d.show_box.setCurrentText(fs.PLANNED)
    assert d.table.rowCount() == 205  # (springs built, 2026-12-24)
    assert "\tAvailable\t" in fs.as_text(rows) and "Experimental: Keyword text files" in fs.as_text(rows)
    d.reject()
    import re
    doc = (Path(__file__).parents[2] / "docs" / "FEATURE-STATUS.md").read_text(encoding="utf-8")
    line = re.search(r"Commands: (\d+) - available (\d+), by context (\d+), planned (\d+)", doc)
    assert [int(v) for v in line.groups()] == [s["commands"], s[fs.AVAILABLE], s[fs.CONTEXT], s[fs.PLANNED]]


@gui
def test_pl_the_installation_check_is_shown_from_help(app, window):
    seen = {}

    def run(dlg):
        seen["title"] = dlg.windowTitle()
        seen["text"] = dlg.findChild(QtWidgets.QPlainTextEdit).toPlainText()
        seen["rows"] = dlg.check_rows
        return 0
    with patch.object(QtWidgets.QDialog, "exec", run):
        window.show_installation_check()
    assert seen["title"] == "Installation Check" and "OK     Solver (default)" in seen["text"]
    assert "OK     PDF sheets: control sheet read: 1 page, 4 lines, 155.222 mm" in seen["text"]
    assert not [r for r in seen["rows"] if r["ok"] is False]


@gui
def test_pn_the_support_bundle_is_saved_from_help_and_hides_the_customer_by_default(app, window, tmp_path):
    """Help > Support Bundle with its box left ticked: a zip where chosen, the project's name
    and file not in it; Cancel writes nothing; the model in the window is not changed."""
    B = QtWidgets.QMessageBox
    path = tmp_path / "ACME secret job.ssj.json"
    window.doc.model.info.name = "ACME secret job"
    window.doc.model.info.company = "ACME Design"
    window.doc.save(str(path))
    out = tmp_path / "bundle.zip"
    with patch.object(B, "exec", return_value=B.Cancel), \
            patch.object(QtWidgets.QFileDialog, "getSaveFileName", side_effect=AssertionError("not asked")):
        assert window.save_support_bundle() is None and not out.exists()
    boxes = []

    def run(box):
        boxes.append((box.checkBox().text(), box.checkBox().isChecked()))
        return B.Save
    with patch.object(B, "exec", run), \
            patch.object(QtWidgets.QFileDialog, "getSaveFileName", return_value=(str(out), "Zip (*.zip)")):
        done = window.save_support_bundle()
    assert boxes == [("Hide project information and file names", True)] and done["path"] == str(out)
    with zipfile.ZipFile(out) as z:
        texts = {n: z.read(n).decode("utf-8") for n in z.namelist()}
    assert {"README.txt", "check.txt", "machine.json", "model.ssj.json", "provenance.json"} <= set(texts)
    for n, t in texts.items():
        assert "ACME" not in t and "secret job" not in t, n
    assert json.loads(texts["provenance.json"])["model"]["customer_data"] == "hidden"
    assert set(Model.from_dict(json.loads(texts["model.ssj.json"])).frames) == set(window.doc.model.frames)
    assert window.doc.model.info.company == "ACME Design" and not window.doc.dirty
    # never over the open project
    with patch.object(B, "exec", return_value=B.Save), patch.object(B, "warning", return_value=B.Ok), \
            patch.object(B, "critical", return_value=B.Ok), \
            patch.object(QtWidgets.QFileDialog, "getSaveFileName", return_value=(str(path), "")):
        assert window.save_support_bundle() is None
    assert Model.from_json(str(path)).info.name == "ACME secret job"


# ------------------------------------------------------------------ P-F
@gui
def test_pf_a_picked_joint_and_a_diagram_say_what_they_show(app, window, tmp_path):
    """The reviewer's two-winds model: with the deformed shape on, picking joint Top says
    its own displacement (5.372 mm, from Wind+X); with the M3 diagram on, the status names
    the largest moment with its sign, the member and the place, and the item it comes from."""
    path = tmp_path / "winds.ssj.json"
    shutil.copyfile(DATA / "outputs" / "winds-new.ssj.json", path)
    window.doc.open(str(path))
    window.doc.results = analyze(window.doc.model)
    window.doc._emit("results")
    app.processEvents()
    said = []
    window.state.status.connect(said.append)
    window.case_box.setCurrentText("Two winds")
    window.state.select(points=["Top"]) if hasattr(window.state, "select") else None
    assert window.joint_trace_text("Top") == ""  # (no deformed shape shown: nothing claimed)
    window.act_deformed.setChecked(True)
    window._display_changed()
    text = window.joint_trace_text("Top")
    assert text.startswith("5.372 mm at Top | UX +5.372, UY +0, UZ +0 mm | Two winds > Wind+X | envelope")
    base = window.joint_trace_text(next(n for n, p in window.doc.model.points.items() if any(p.restraints)))
    assert base.startswith("0 mm at ")  # (any joint: a support does not move)
    window._selection_changed()
    if window.state.points == {"Top"} or list(window.state.points) == ["Top"]:
        assert said[-1] == "Displacement: " + text
    assert window.diagram_trace_text() == ""
    window.diagram_box.setCurrentText("M3")
    window._display_changed()
    d = window.diagram_trace_text()
    r = window.doc.results
    t = r.frame_trace("Two winds", "M3")
    assert d.startswith(f"M3 {t['value']:+.4g} kN-m at {t['frame']} at ") and "Two winds > " in d and "envelope" in d
    assert abs(t["value"]) == pytest.approx(30.0, abs=1e-6)  # (10 kN at 3 m: statics)
    assert said[-1].startswith("Max displacement: ") and "  ||  Largest: M3 " in said[-1]
    window.diagram_box.setCurrentText("M11")  # (no shells in this model: nothing claimed, no zero)
    window._display_changed()
    assert window.diagram_trace_text() == ""


# ------------------------------------------------------------------ P-I
@gui
def test_pi_a_joint_is_marked_in_the_rebar_3d_window(app):
    """8 bars below and 4 above (CD02): 4 green balls where a bar goes on, 4 red where it
    does not, at the floor; the line below the picture says so; the marks follow a rebuild
    of the picture and go when asked."""
    sys.path.insert(0, str(Path(__file__).parent))
    from test_fix60_round5 import _no14_columns
    from structstudio.app.document import Document
    from structstudio.app.rebar_3d import column_joint
    from structstudio.app.rebar_3d_view import Rebar3DWindow
    _need_screen()
    m = _no14_columns(3, 2)
    j = column_joint(m, "C0", "U0")
    n_in, n_alone = len(j["pairs"]), len(j["lower_only"]) + len(j["upper_only"])
    w = Rebar3DWindow(Document(m), None)
    w.show()
    _pump(app)
    text = w.mark_joint("C0", "U0")
    assert text.startswith(f"Joint C0 / U0: {n_in} bars in line; alone below {len(j['lower_only'])}") and w.info.text() == text
    assert len(w.joint_actors) == n_in + n_alone and w.joint == ("C0", "U0", n_in, n_alone)
    colors = [a.GetProperty().GetColor() for a in w.joint_actors]
    assert sum(1 for c in colors if c[0] > 0.8) == n_alone and sum(1 for c in colors if c[1] > 0.6) == n_in
    top = max(m.points[m.frames["C0"].point_i].z, m.points[m.frames["C0"].point_j].z)
    zs = [a.GetMapper().GetInputConnection(0, 0).GetProducer().GetCenter()[2] for a in w.joint_actors]
    assert np.allclose(zs, top)
    shown = set(w.ren.GetActors())
    assert all(a in shown for a in w.joint_actors)
    w._rebuild()  # (a display option changed: the picture is made again, the marks with it)
    assert len(w.joint_actors) == n_in + n_alone and all(a in set(w.ren.GetActors()) for a in w.joint_actors)
    assert w.mark_joint() == "" and w.joint_actors == [] and w.joint is None
    assert w.mark_joint("C0", "none") == ""
    w.close()
    _pump(app, 2)


# ------------------------------------------------------------------ P-J
def _tab_stops(form):
    kinds = (QtWidgets.QLineEdit, QtWidgets.QComboBox, QtWidgets.QAbstractSpinBox, QtWidgets.QAbstractButton,
             QtWidgets.QAbstractItemView, QtWidgets.QPlainTextEdit, QtWidgets.QTabBar)
    out = []
    for w in form.findChildren(QtWidgets.QWidget):
        if isinstance(w, kinds) and w.isVisible() and w.isEnabled() and (w.focusPolicy() & QtCore.Qt.TabFocus):
            if isinstance(w.parentWidget(), (QtWidgets.QAbstractSpinBox, QtWidgets.QComboBox)):
                continue  # (the line inside a box: the box is the stop)
            if isinstance(w, QtWidgets.QRadioButton) and not w.isChecked():
                continue  # (a group of radio buttons is one stop: its checked one)
            out.append(w)
    return out


@gui
def test_pj_tab_goes_through_every_field_and_back_and_esc_closes(app, window):
    """Tab from field to field in the forms of this work: every field and button that can be
    used is reached before the focus comes round again, never leaving the form; Shift+Tab
    goes back to where it was; Esc closes without changing the model."""
    from PySide6 import QtTest
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    from structstudio.app.feature_status import FeatureStatusDialog
    from structstudio.app.project_settings_dialog import ProjectSettingsDialog
    from structstudio.app.record_dialog import RecordDialog
    from structstudio.app.slab_drift_dialog import SlabColumnDriftDialog
    _need_screen()
    window.show()
    _pump(app)
    before = json.dumps(window.doc.model.to_dict(), sort_keys=True, default=str)
    for make in (lambda: SlabColumnDriftDialog(window), lambda: ProjectSettingsDialog(window.doc, window),
                 lambda: ColumnRebarDialog(window.doc, ["C0", "U0"], window), lambda: RecordDialog(window.doc, window),
                 lambda: FeatureStatusDialog(window)):
        form = make()
        name = type(form).__name__
        form.show()
        form.activateWindow()
        _pump(app)
        stops = _tab_stops(form)
        assert len(stops) >= 3, name
        stops[0].setFocus()
        _pump(app, 1)
        seen, cur = [], form.focusWidget()
        for _ in range(4 * len(stops) + 20):
            assert cur is not None and (cur is form or form.isAncestorOf(cur)), (name, cur)
            seen.append(cur)
            QtTest.QTest.keyClick(cur, QtCore.Qt.Key_Tab)
            cur = form.focusWidget()
            if cur is seen[0]:
                break
        else:
            raise AssertionError(f"{name}: Tab never came round")
        missed = [w for w in stops if w not in seen and not any(w.isAncestorOf(s) or s.isAncestorOf(w) for s in seen)]
        assert not missed, (name, [type(w).__name__ + ":" + (getattr(w, "text", lambda: "")() or w.objectName()) for w in missed])
        at = seen[min(2, len(seen) - 1)]
        at.setFocus()
        QtTest.QTest.keyClick(at, QtCore.Qt.Key_Tab)
        nxt = form.focusWidget()
        QtTest.QTest.keyClick(nxt, QtCore.Qt.Key_Backtab, QtCore.Qt.ShiftModifier)
        assert form.focusWidget() is at, name  # (Shift+Tab: back where it was)
        QtTest.QTest.keyClick(form, QtCore.Qt.Key_Escape)
        _pump(app, 2)
        assert not form.isVisible(), name
    assert json.dumps(window.doc.model.to_dict(), sort_keys=True, default=str) == before and not window.doc.dirty


@gui
def test_pj_a_value_being_typed_stays_when_a_form_opened_from_the_form_is_cancelled(app, window):
    """Column Rebar: "7" typed in the number of bars (not yet entered), New Section opened
    and cancelled - the 7 is still there, the other fields are as they were, and OK uses it."""
    from PySide6 import QtTest
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    _need_screen()
    window.show()
    _pump(app)
    d = ColumnRebarDialog(window.doc, ["C0", "U0"], window)
    d.show()
    _pump(app)
    t = d.tab_of["C0"]
    others = (t.bars_3.value(), t.bar_size.currentText(), t.tie_spacing.value())
    assert t.bars_2.value() != 7
    edit = t.bars_2.lineEdit()
    edit.selectAll()
    QtTest.QTest.keyClicks(edit, "7")  # (typed; Enter not pressed)
    asked = []

    def cancel(*a, **k):
        asked.append(1)
        return None
    with patch("structstudio.app.section_manager.new_section_like", cancel):
        t.new_section_btn.click()
    _pump(app, 2)
    assert asked == [1]
    assert edit.text().strip().startswith("7") and t.bars_2.value() == 7
    assert (t.bars_3.value(), t.bar_size.currentText(), t.tie_spacing.value()) == others
    assert d.column_value("C0").bars_2 == 7
    d.reject()
    _pump(app, 2)
