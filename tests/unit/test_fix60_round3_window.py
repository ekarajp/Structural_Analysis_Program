"""The 60-item list of 12 Dec 2026, third round: what needs the main window (P-D, the gate of
an import that left something out, the code page asked at import).  GUI tests run in a child
interpreter under xvfb / offscreen, like tests/unit/test_app_window.py.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("vtk")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from structstudio import Model, analyze  # noqa: E402
from structstudio.model import FIXED, FrameSection  # noqa: E402

CHILD = os.environ.get("STRUCTSTUDIO_GUI_CHILD") == "1"
gui = pytest.mark.skipif(not CHILD, reason="runs in the child interpreter (test_gui_in_subprocess)")
IMP = Path(__file__).parents[1] / "data" / "fix60" / "imports"


@pytest.mark.skipif(CHILD, reason="parent only")
def test_gui_in_subprocess():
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


def small(name="small"):
    m = Model(name, "kN m")
    m.add_material("Steel", E=200e6, nu=0.3, weight_density=0, type="Steel")
    m.add_frame_section(FrameSection.general("Beam", "Steel", A=0.018, I33=0.0002, I22=0.0002, J=0.0003))
    m.add_point(0, 0, 0, name="A", restraints=FIXED)
    m.add_point(3, 0, 0, name="B")
    m.add_frame("A", "B", "Beam", name="F", type="Beam")
    for pat in ("P", "Q"):
        m.add_load_pattern(pat, "Live")
        m.add_linear_static_case(pat)
    m.add_point_load("B", "P", force=(0.0, 0.0, -10.0))
    m.add_point_load("B", "Q", force=(5.0, 0.0, 0.0))
    return m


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
    w = MainWindow(Document())
    w.doc.ask_unlock = lambda: True
    app.processEvents()
    yield w
    w.doc.dirty = False
    w.views.finalize()
    w.close()
    w.deleteLater()
    app.processEvents()


def _wait(app, cond, seconds=30.0):
    import time
    end = time.time() + seconds
    while not cond() and time.time() < end:
        app.processEvents()
        time.sleep(0.01)
    assert cond()


# ------------------------------------------------------------------ P-D
def _state(window):
    return window.results_label.property("state"), window.results_label.text()


@gui
def test_pd_the_state_of_the_results_is_always_in_sight(window, app, tmp_path):
    """The label at the right of the status bar says what the results are to the model as it
    is now.  A load changed after the analysis: "No results - model changed" - and it stays
    there while messages of a selection come and go, through Undo, until the model is analysed
    again; old results are not exported meanwhile.  Another project: "No results"."""
    d = window.doc
    assert _state(window) == ("none", "No results")
    d.set_new(small())
    d.set_results(analyze(d.model))
    assert _state(window) == ("current", "Results: current")
    assert window.results_label.parent() is window.statusBar() and not window.results_label.isHidden()
    window.statusBar().showMessage("Frame F selected")
    assert _state(window) == ("current", "Results: current")  # (the message is beside it, not over it)
    d.edit(lambda m: m.add_point_load("B", "P", force=(0.0, 0.0, -1.0)))
    app.processEvents()
    assert d.results is None and _state(window) == ("changed", "No results - model changed")
    for text in ("Joint B selected", "2 objects selected", ""):
        window.statusBar().showMessage(text)
        app.processEvents()
        assert _state(window) == ("changed", "No results - model changed")
    out = tmp_path / "old.results.json"
    with patch.object(QtWidgets.QFileDialog, "getSaveFileName", return_value=(str(out), "")), \
            patch.object(QtWidgets.QMessageBox, "information", return_value=None) as said:
        window.export_results()
    assert said.called and "Run the analysis" in said.call_args[0][2] and not out.exists()
    assert d.undo() and _state(window)[0] == "changed"  # (the results are not brought back by Undo)
    d.set_results(analyze(d.model))
    assert _state(window) == ("current", "Results: current")
    other = tmp_path / "other.ssj.json"
    small("other").to_json(str(other))
    d.dirty = False
    window._open(str(other))
    assert _state(window) == ("none", "No results")


@gui
def test_pd_units_only_keep_the_results_and_cases_without_results_are_counted(window, app):
    """A change of units only: the results stay (current) and are the same physical values -
    10 kN is 2.248089 kip.  Results of one case of two: said as 1 of 2."""
    d = window.doc
    d.set_new(small())
    d.set_results(analyze(d.model))
    fz_kn = float(d.results.base_reaction_envelope("P").max[2])
    assert fz_kn == pytest.approx(10.0)
    d.change_units("kip in")
    app.processEvents()
    assert _state(window) == ("current", "Results: current")
    assert float(d.results.base_reaction_envelope("P").max[2]) == pytest.approx(10.0 / 4.4482216152605, rel=1e-9)
    d.set_results(analyze(d.model, ["P"]))
    assert _state(window) == ("partial", "Results: 1 of 2 cases")


# ------------------------------------------------------------------ CI04 / CI05 at Run Analysis
def _answer(label):
    """Message boxes answered by the button of this text (None: Cancel)."""
    B = QtWidgets.QMessageBox
    seen = {}

    def run(box):
        seen["text"], seen["detail"] = box.text() + "\n" + box.informativeText(), box.detailedText()
        seen["hit"] = next((b for b in box.buttons() if b.text() == label), None)
        return 0
    return patch.object(B, "exec", run), patch.object(B, "clickedButton", lambda box: seen.get("hit")), seen


@gui
def test_ci05_run_analysis_asks_about_what_the_import_left_out(window, app):
    from structstudio.io.importers import import_model
    res = import_model(str(IMP / "orphan.s2k"))
    window.doc.set_imported(res.model, res.report)
    assert window.doc.model.import_issues
    p1, p2, seen = _answer(None)
    with p1, p2:
        assert window._accept_import_issues() is False
    assert "1 item(s) of the imported file are not in the model" in seen["text"] and "Joint 12345" in seen["detail"]
    assert window.doc.model.import_issues  # (cancelled: nothing accepted, nothing analysed)
    with p1, p2, patch.object(window, "model_check_issues", side_effect=AssertionError("not reached")):
        window.run_analysis()
    assert window._worker is None or not window._worker.isRunning()
    p1, p2, seen = _answer("Analyse Without Them")
    with p1, p2:
        assert window._accept_import_issues() is True
    assert not window.doc.model.import_issues and window.doc.can_undo
    assert not [e for e in window.doc.model.validate() if e.code == "IMPORT_INCOMPLETE"]
    assert window._accept_import_issues() is True  # (nothing left to ask)


# ------------------------------------------------------------------ I02 at File > Import
@gui
@pytest.mark.parametrize("choice", ["cp874", None])
def test_i02_import_asks_the_code_page_of_a_file_that_does_not_say_it(window, app, tmp_path, choice):
    from structstudio.app.encoding_dialog import EncodingDialog
    text = (IMP / "present.s2k").read_text(encoding="utf-8")
    text = text.replace("Joint=2 ", "Joint=Pข ").replace("JointJ=2", "JointJ=Pข")
    path = tmp_path / "thai.s2k"
    path.write_bytes(text.encode("cp874"))
    shown = {}

    def run(dlg):
        shown["rows"] = [dlg.list.item(i).text() for i in range(dlg.list.count())]
        if choice is None:
            return 0
        dlg.list.setCurrentRow(next(i for i, c in enumerate(dlg.choices) if c[0] == choice))
        return 1

    with patch.object(EncodingDialog, "exec", run), patch.object(QtWidgets.QMessageBox, "information", return_value=None):
        window.import_csi(str(path), asked=True)
        assert any("Pข" in r for r in shown["rows"])
        if choice is None:
            assert not window._import_running() and "Pข" not in window.doc.model.points  # (cancelled)
            return
        _wait(app, lambda: not window._import_running())
        window._import_worker.wait(5000)
        app.processEvents()
    assert "Pข" in window.doc.model.points and len(window.doc.model.frames) == 1


@gui
def test_i02_control_a_file_in_utf8_is_imported_without_a_question(window, app):
    from structstudio.app.encoding_dialog import EncodingDialog
    with patch.object(EncodingDialog, "exec", side_effect=AssertionError("not asked")), \
            patch.object(QtWidgets.QMessageBox, "information", return_value=None):
        window.import_csi(str(IMP / "present.s2k"), asked=True)
        _wait(app, lambda: not window._import_running())
        window._import_worker.wait(5000)
        app.processEvents()
    assert len(window.doc.model.frames) == 1
