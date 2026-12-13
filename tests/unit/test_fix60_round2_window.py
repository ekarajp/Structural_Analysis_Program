"""The 60-item list of 12 Dec 2026, second round: what needs the main window (CW01, CW03,
P-A, P-B at the window).  GUI tests run in a child interpreter under xvfb / offscreen, like
tests/unit/test_app_window.py.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("vtk")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from structstudio import Model, analyze  # noqa: E402
from structstudio.model import FIXED, FrameSection  # noqa: E402

CHILD = os.environ.get("STRUCTSTUDIO_GUI_CHILD") == "1"
gui = pytest.mark.skipif(not CHILD, reason="runs in the child interpreter (test_gui_in_subprocess)")
S2K = Path(__file__).parents[1] / "data" / "import" / "sap2000_v23_portal.s2k"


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


def small(name="small", tip=3.0):
    m = Model(name, "kN m")
    m.add_material("Steel", E=200e6, nu=0.3, weight_density=0, type="Steel")
    m.add_frame_section(FrameSection.general("Beam", "Steel", A=0.018, I33=0.0002, I22=0.0002, J=0.0003))
    m.add_point(0, 0, 0, name="A", restraints=FIXED)
    m.add_point(tip, 0, 0, name="B")
    m.add_frame("A", "B", "Beam", name="F", type="Beam")
    m.add_load_pattern("P", "Live")
    m.add_linear_static_case("P")
    m.add_point_load("B", "P", force=(0.0, 0.0, -10.0))
    return m


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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


# ------------------------------------------------------------------ CW01
class _SlowImport:
    """The file is being read until ``go`` is set (the real reader runs then)."""

    def __init__(self):
        import structstudio.io.importers as imp
        self.go, self.real, self.imp = threading.Event(), imp.import_model, imp

    def __enter__(self):
        def slow(path):
            self.go.wait(30)
            return self.real(path)
        self.p = patch.object(self.imp, "import_model", slow)
        self.p.start()
        return self

    def __exit__(self, *a):
        self.go.set()
        self.p.stop()


@gui
def test_cw01_nothing_opens_while_an_import_runs(window, app, tmp_path):
    """Ctrl+O while project A's import is still reading: refused and said; the model on
    screen is the one the import was started for, and the import then opens."""
    b = tmp_path / "B.ssj.json"
    small("Project B").to_json(str(b))
    with _SlowImport() as slow, patch.object(QtWidgets.QMessageBox, "information", return_value=None) as said:
        worker = window._import_async(str(S2K))
        app.processEvents()
        assert window._import_running()
        assert window._open(str(b)) is None  # (was: B opened, then replaced by the import)
        window.open_model()
        window.new_model()
        assert said.call_count == 3 and "import is running" in said.call_args[0][2]
        assert window.doc.path is None and window.doc.model.info.name != "Project B"
        slow.go.set()
        _wait(app, lambda: not window._import_running())
        worker.wait(5000)
    assert not window.doc.path and window.doc.dirty and len(window.doc.model.frames) > 0  # (the import, opened)


@gui
def test_cw01_an_import_finishing_late_does_not_replace_another_project(window, app, tmp_path):
    """Project B opened and a joint drawn at (33, 44) while A was still being read (here
    through the document, past the window's refusal): when A is done B is still there with
    its joint, unsaved, and Undo takes the joint back - before, B was replaced by A and the
    undo history emptied."""
    b = tmp_path / "B.ssj.json"
    small("Project B").to_json(str(b))
    with _SlowImport() as slow, patch.object(QtWidgets.QMessageBox, "information", return_value=None) as said:
        worker = window._import_async(str(S2K))
        app.processEvents()
        window.doc.open(str(b))
        window.doc.edit(lambda m: m.add_point(33.0, 44.0, 0.0, name="NEW"))
        slow.go.set()
        _wait(app, lambda: not window._import_running())
        worker.wait(5000)
        app.processEvents()
        assert said.called and "not opened" in said.call_args[0][2]
    d = window.doc
    assert d.path == str(b) and d.model.info.name == "Project B" and d.dirty
    p = d.model.points["NEW"]
    assert (p.x, p.y) == (33.0, 44.0) and len(d._undo) == 1
    assert d.undo() and "NEW" not in d.model.points and not d.dirty
    assert "NEW" not in Model.from_json(str(b)).points  # (B on disk as it was)


@gui
@pytest.mark.parametrize("change", ["edit", "undo"])
def test_cw01_the_same_project_changed_meanwhile(window, app, change):
    """The same project, edited (or an edit undone) while the import read: not replaced."""
    window.doc.set_new(small("mine"))
    window.doc.edit(lambda m: m.add_point(1.0, 1.0, 0.0, name="E1"))
    with _SlowImport() as slow, patch.object(QtWidgets.QMessageBox, "information", return_value=None) as said:
        worker = window._import_async(str(S2K))
        app.processEvents()
        if change == "edit":
            window.doc.edit(lambda m: m.add_point(2.0, 2.0, 0.0, name="E2"))
        else:
            window.doc.undo()
        slow.go.set()
        _wait(app, lambda: not window._import_running())
        worker.wait(5000)
        app.processEvents()
        assert said.called
    assert window.doc.model.info.name == "mine"
    assert ("E2" in window.doc.model.points) == (change == "edit")
    assert window.doc.can_undo or window.doc.can_redo


@gui
def test_cw01_a_failed_import_leaves_the_window_free(window, app, tmp_path):
    bad = tmp_path / "bad.s2k"
    bad.write_text("not a model\n", encoding="utf-8")
    with patch.object(QtWidgets.QMessageBox, "critical", return_value=None) as said:
        worker = window._import_async(str(bad))
        _wait(app, lambda: not window._import_running())
        worker.wait(5000)
        app.processEvents()
        assert said.called
    b = tmp_path / "B.ssj.json"
    small("Project B").to_json(str(b))
    assert window._open(str(b)) == str(b)


# ------------------------------------------------------------------ CW03
def _saved_twice(tmp_path):
    from structstudio.app.document import Document
    path = tmp_path / "regular.ssj.json"
    small("Version A").to_json(str(path))
    d = Document()
    d.open(str(path))
    d.edit(lambda m: setattr(m.info, "name", "Version B"))
    d.save()
    return path, Path(str(path) + ".bak")


@gui
def test_cw03_the_programs_own_backup_opens_as_a_copy(window, app, tmp_path):
    """File > Open of regular.ssj.json.bak: the model of the backup (Version A) opens - as a
    new unsaved model, so Save asks for a name; neither the project nor the backup is written.
    Before: "not a recognised ... model file"."""
    path, bak = _saved_twice(tmp_path)
    main_before, bak_before = sha(path), sha(bak)
    with patch.object(QtWidgets.QMessageBox, "critical", return_value=None) as failed:
        assert window._open(str(bak)) == str(bak)
        assert not failed.called
    d = window.doc
    assert d.model.info.name == "Version A" and d.path is None and d.dirty
    renamed = tmp_path / "recovery-copy.ssj.json"
    shutil.copyfile(bak, renamed)
    assert d.model.to_dict() == Model.from_json(str(renamed)).to_dict()  # (as the copy renamed opens)
    want = str(tmp_path / "regular-from-backup.ssj.json")
    assert d.suggested_path == want
    asked = []

    def choose(parent, title, start, flt):
        asked.append(start)
        return start, flt

    with patch.object(QtWidgets.QFileDialog, "getSaveFileName", choose):
        assert window.save_model() is True  # (no file of its own: Save As)
    assert asked == [want] and d.path == want and not d.dirty
    assert Model.from_json(want).info.name == "Version A"
    assert sha(path) == main_before and sha(bak) == bak_before


@gui
def test_cw03_the_open_form_lists_backups(window):
    seen = {}

    def choose(parent, title, start, flt):
        seen["filter"] = flt
        return "", ""

    with patch.object(QtWidgets.QFileDialog, "getOpenFileName", choose):
        window.open_model()
    assert "*.ssj.json.bak" in seen["filter"]


@gui
def test_cw03_a_damaged_backup_is_said_and_nothing_changes(window, app, tmp_path):
    path, bak = _saved_twice(tmp_path)
    bak.write_text(bak.read_text(encoding="utf-8")[:200], encoding="utf-8")
    main_before, bak_before = sha(path), sha(bak)
    window.doc.open(str(path))
    with patch.object(QtWidgets.QMessageBox, "critical", return_value=None) as failed:
        assert window._open(str(bak)) is None
        assert failed.called and "No file was changed" in failed.call_args[0][2]
    assert window.doc.path == str(path) and window.doc.model.info.name == "Version B" and not window.doc.dirty
    assert sha(path) == main_before and sha(bak) == bak_before


# ------------------------------------------------------------------ P-A (CW06)
def _with_results(window, tmp_path):
    path = tmp_path / "tower.ssj.json"
    small("tower").to_json(str(path))
    window.doc.open(str(path))
    window.doc.save()  # (a backup beside it)
    window.doc.results = analyze(window.doc.model)
    return path


def _export(window, target):
    with patch("structstudio.app.forms.ask", return_value={"combos": True, "shells": False}), \
            patch.object(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), "JSON (*.json)")), \
            patch.object(QtWidgets.QMessageBox, "warning", return_value=None) as warned:
        window.export_results()
    return warned


@gui
@pytest.mark.parametrize("target", ["project", "link", "backup"])
def test_pa_results_are_not_exported_over_the_open_project(window, app, tmp_path, target):
    """Export Results (JSON) chosen onto the project that is open - also by another spelling
    of the same file - or onto its backup: refused whatever the form asked, another name
    proposed; the project opens as before.  Before: the model file became a results file."""
    path = _with_results(window, tmp_path)
    bak = Path(str(path) + ".bak")
    before, bak_before = sha(path), sha(bak)
    if target == "project":
        chosen = path
    elif target == "backup":
        chosen = bak
    else:
        chosen = tmp_path / "other-name.json"
        os.link(path, chosen)  # (one file under two names: as TOWER.SSJ.JSON is on Windows)
    warned = _export(window, chosen)
    assert warned.called and "tower.results.json" in warned.call_args[0][2]
    assert sha(path) == before and sha(bak) == bak_before
    assert Model.from_json(str(path)).info.name == "tower"


@gui
def test_pa_control_export_to_another_file_works(window, app, tmp_path):
    path = _with_results(window, tmp_path)
    out = tmp_path / "tower.results.json"
    seen = {}

    def choose(parent, title, start, flt):
        seen["start"] = start
        return str(out), flt

    with patch("structstudio.app.forms.ask", return_value={"combos": True, "shells": False}), \
            patch.object(QtWidgets.QFileDialog, "getSaveFileName", choose), \
            patch.object(QtWidgets.QMessageBox, "warning", return_value=None) as warned:
        window.export_results()
    assert not warned.called and seen["start"] == str(out)  # (the name proposed: beside the project)
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data and not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
    assert Model.from_json(str(path)).info.name == "tower"


def test_pa_the_same_file_in_other_letter_case(tmp_path):
    """On a drive that does not tell case apart TOWER.SSJ.JSON is tower.ssj.json."""
    from structstudio.app import file_guard
    p = tmp_path / "tower.ssj.json"
    p.write_text("{}", encoding="utf-8")
    upper = str(tmp_path / "TOWER.SSJ.JSON")
    # Check the real drive first, including the common Windows case.
    assert file_guard.same_file(str(p), upper) == os.path.exists(upper)
    # On a case-sensitive volume two spellings can refer to two distinct files.
    # Give the second spelling its own backing file even on case-insensitive drives.
    distinct = tmp_path / "distinct.ssj.json"
    distinct.write_text("{}", encoding="utf-8")
    native_samefile = os.path.samefile

    def case_sensitive_samefile(a, b):
        def backing(path):
            return distinct if os.fspath(path) == upper else path
        return native_samefile(backing(a), backing(b))

    with patch.object(os.path, "normcase", os.fspath), patch.object(os.path, "samefile", case_sensitive_samefile):
        assert not file_guard.same_file(str(p), upper)
    with patch.object(os.path, "normcase", lambda s: os.fspath(s).replace("/", "\\").lower()):
        assert file_guard.same_file(str(p), upper)  # (as Windows compares)
        assert "open" in file_guard.export_refusal(upper, [str(p)])
        assert "backup" in file_guard.export_refusal(upper + ".BAK", [str(p)])
    assert file_guard.export_refusal(str(tmp_path / "tower.results.json"), [str(p)]) is None
    assert file_guard.suggest(str(p)) == "tower.results.json"


# ------------------------------------------------------------------ P-B at the window
@gui
def test_pb_the_window_writes_and_clears_its_recovery_point(window, app, tmp_path):
    from structstudio.app import recovery
    path = tmp_path / "work.ssj.json"
    small("Version B").to_json(str(path))
    window.doc.open(str(path))
    assert window._recovery_tick(force=True) is False  # (nothing unsaved: nothing written)
    window.doc.edit(lambda m: setattr(m.info, "name", "Version C"))
    assert window._recovery_tick() is False  # (not yet time)
    window._recovery_last -= 10 * 60
    assert window._recovery_tick() is True
    folder = Path(os.environ["STRUCTSTUDIO_RECOVERY_DIR"])
    meta = json.loads((folder / f"{window.recovery.id}.meta.json").read_text(encoding="utf-8"))
    assert meta["name"] == "Version C" and meta["project"] == str(path)
    assert Model.from_json(str(folder / meta["file"])).info.name == "Version C"
    assert Model.from_json(str(path)).info.name == "Version B"  # (the project: not written)
    assert recovery.found(str(folder)) == []  # (this program runs: its point is not "left behind")
    window._recovery_last -= 10 * 60
    assert window._recovery_tick() is False  # (the same state: not written again)
    window.doc.save()
    app.processEvents()
    assert list(folder.iterdir()) == []  # (saved: nothing to recover)


@gui
def test_pb_work_left_by_a_crash_is_offered_and_opens_as_a_copy(window, app, tmp_path):
    """A program that died left a point of Version C (main file B, backup A): the form shows
    when / which project / what is in it; Open Copy opens C unsaved - B and A are as they were."""
    from structstudio.app import recovery
    from structstudio.app.recovery_ui import RecoveryDialog
    folder = Path(os.environ["STRUCTSTUDIO_RECOVERY_DIR"])
    path = tmp_path / "regular.ssj.json"
    env = dict(os.environ, STRUCTSTUDIO_RECOVERY_DIR=str(folder), QT_QPA_PLATFORM="offscreen")
    code = (
        "import os, sys\n"
        f"sys.path.insert(0, {str(Path(__file__).parents[2])!r}); sys.path.insert(0, {str(Path(__file__).parent)!r})\n"
        "from structstudio.app.document import Document\n"
        "from structstudio.app.recovery import RecoveryPoint\n"
        "from test_fix60_round2_window import small\n"
        f"path = {str(path)!r}\n"
        "small('Version A').to_json(path)\n"
        "d = Document(); d.open(path)\n"
        "d.edit(lambda m: setattr(m.info, 'name', 'Version B')); d.save()\n"
        "d.edit(lambda m: (setattr(m.info, 'name', 'Version C'), m.add_point(9.0, 9.0, 0.0, name='C1')))\n"
        "assert RecoveryPoint(d).write()\n"
        "os._exit(3)\n")
    assert subprocess.run([sys.executable, "-c", code], env=env, stderr=subprocess.DEVNULL).returncode == 3
    main_before, bak_before = sha(path), sha(str(path) + ".bak")
    entries = recovery.found(str(folder))
    assert len(entries) == 1 and entries[0]["name"] == "Version C" and not entries[0]["damaged"]
    text = recovery.preview(entries[0])
    assert "Version C" in text and str(path) in text and "3 joints" in text and entries[0]["time"][:4] in text
    seen = {}

    def run(dlg):
        seen["rows"] = dlg.list.count()
        seen["text"] = dlg.list.item(0).text()
        dlg._open()
        return 1

    with patch.object(RecoveryDialog, "exec", run):
        assert window.offer_recovery() == 1
    d = window.doc
    assert seen["rows"] == 1 and "Version C" in seen["text"]
    assert d.model.info.name == "Version C" and "C1" in d.model.points and d.path is None and d.dirty
    assert d.suggested_path == str(tmp_path / "regular-recovered.ssj.json")
    assert sha(path) == main_before and sha(str(path) + ".bak") == bak_before
    assert Model.from_json(str(path)).info.name == "Version B"
    assert Model.from_json(str(path) + ".bak").info.name == "Version A"
    # the dead program's point is gone only because this window holds the work in one of its own
    assert recovery.found(str(folder)) == []
    mine = json.loads((folder / f"{window.recovery.id}.meta.json").read_text(encoding="utf-8"))
    assert mine["name"] == "Version C"


@gui
def test_cw01_a_window_closed_while_an_import_runs(app, tmp_path, monkeypatch):
    """Exit is not held up by an import: the window closes, the reader's thread is kept until
    it ends and what it read is opened nowhere."""
    from structstudio.app import mainwindow
    from structstudio.app.document import Document
    monkeypatch.setenv("STRUCTSTUDIO_RECOVERY_DIR", str(tmp_path / "recovery"))
    w = mainwindow.MainWindow(Document())
    with _SlowImport() as slow:
        worker = w._import_async(str(S2K))
        app.processEvents()
        assert w._import_running()
        applied = []
        w.doc.set_imported = lambda *a, **k: applied.append(a)
        w.views.finalize()
        w.close()
        app.processEvents()
        assert not w._import_running() and worker in mainwindow._ABANDONED and worker.isRunning()
        slow.go.set()
        assert worker.wait(20000)
        app.processEvents()
    assert not applied and worker not in mainwindow._ABANDONED
    w.deleteLater()
    app.processEvents()
