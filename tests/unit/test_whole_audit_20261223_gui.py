"""Whole-program audit of 2026-12-23 (the windows).

* Assign with objects that differ says so and leaves alone what was not touched;
* a command of slabs (walls) takes slabs (walls) only;
* Define lists: rename, several diaphragms (rigid / semi-rigid), modal and P-Delta cases;
* groups without losing the results;
* Delete takes supports picked on their own."""
import os
import shutil
import subprocess
import sys

import pytest

CHILD = os.environ.get("STRUCTSTUDIO_GUI_CHILD") == "1"
gui = pytest.mark.skipif(not CHILD, reason="runs in the child interpreter (test_gui_in_subprocess)")
core = pytest.mark.skipif(CHILD, reason="parent only")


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


@pytest.fixture(scope="module")
def app():
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(scope="module")
def window(app, tmp_path_factory):
    from PySide6 import QtCore
    from structstudio.app.document import Document
    from structstudio.app.mainwindow import MainWindow
    from structstudio.app.templates import build_model
    m = build_model(structure="core_frame", stories=(("Story1", 3.5), ("Story2", 3.5)))
    text = m.to_json()
    w = MainWindow(Document(m), QtCore.QSettings(str(tmp_path_factory.mktemp("s") / "s.ini"), QtCore.QSettings.IniFormat))
    w.resize(1500, 950)
    w.show()
    app.processEvents()
    yield w, text
    w.doc.dirty = False
    w.views.finalize()
    w.close()
    w.deleteLater()
    app.processEvents()


@pytest.fixture
def win(window, app):
    from structstudio.model import Model
    w, text = window
    w.doc.set_new(Model.from_json(text))
    w.state.set_tool("select")
    w.state.clear_selection()
    app.processEvents()
    return w


def _action(win, path):
    menu = win.menuBar()
    parts = path.split(" > ")
    for i, part in enumerate(parts):
        a = next(x for x in menu.actions() if x.text().replace("&", "").split("\t")[0].strip() == part)
        if i == len(parts) - 1:
            return a
        menu = a.menu()


def _open(win, app, path, **sel):
    win.state.set_tool("select")
    win.state.set_selection(**sel)
    _action(win, path).trigger()
    app.processEvents()
    return win.assign_window.panel


class _InDialog:
    """Runs ``steps`` (one per modal window that opens) while a command is on."""

    def __init__(self, app, *steps):
        from PySide6 import QtCore
        self.app, self.steps, self.error = app, list(steps), None
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.tick)

    def tick(self):
        d = self.app.activeModalWidget()
        if d is None:
            return
        self.timer.stop()
        try:
            if not self.steps:
                raise AssertionError(f"an unexpected window: {d.windowTitle()} {getattr(d, 'text', str)()}")
            self.steps.pop(0)(d)
        except Exception as e:  # (an error in a timer would only be printed)
            self.error = e
            d.reject()
        self.timer.start(20)

    def __enter__(self):
        self.timer.start(20)
        return self

    def __exit__(self, *exc):
        self.timer.stop()
        if self.error is not None:
            raise self.error
        assert exc[0] is not None or not self.steps, "a window did not open"


@gui
def test_property_modifiers_of_frames_that_differ_keep_their_own(win, app):
    from PySide6.QtTest import QTest
    from structstudio.model.properties import FrameModifiers
    F = list(win.doc.model.frames)[:3]
    win.doc.edit(lambda m: [setattr(m.frames[F[0]], "modifiers", FrameModifiers(I33=0.35, I22=0.5)),
                            setattr(m.frames[F[1]], "modifiers", FrameModifiers(I33=0.7)),
                            setattr(m.frames[F[2]], "modifiers", FrameModifiers())])
    n = len(win.doc._undo)
    p = _open(win, app, "Assign > Frame > Property Modifiers...", frames=F)
    assert p.mixed_label.text()  # says that they differ
    p.apply_button.click()  # nothing touched: nothing changed (it gave all of them the first one's)
    assert [win.doc.model.frames[f].modifiers.I33 for f in F] == [0.35, 0.7, 1.0]
    assert len(win.doc._undo) == n
    area = p._form._widgets["A"]
    area.selectAll()
    QTest.keyClicks(area, "0.9")
    p.apply_button.click()
    mods = [win.doc.model.frames[f].modifiers for f in F]
    assert [x.A for x in mods] == [0.9] * 3
    assert [x.I33 for x in mods] == [0.35, 0.7, 1.0] and mods[0].I22 == 0.5
    assert len(win.doc._undo) == n + 1  # one step
    win.assign_window.close()


@gui
def test_restraints_of_joints_that_differ_are_not_overwritten(win, app):
    m = win.doc.model
    before = {n: tuple(p.restraints) for n, p in m.points.items()}
    p = _open(win, app, "Assign > Joint > Restraints...", points=list(m.points))
    with _InDialog(app, lambda d: d.reject()):  # (a box asks to choose first)
        p.apply_button.click()
    assert {n: tuple(q.restraints) for n, q in win.doc.model.points.items()} == before
    win.assign_window.close()


@gui
def test_sections_that_differ_must_be_chosen(win, app):
    m = win.doc.model
    before = {n: f.section for n, f in m.frames.items()}
    assert len(set(before.values())) > 1
    p = _open(win, app, "Assign > Frame > Section Property...", frames=list(m.frames))
    with _InDialog(app, lambda d: d.reject()):
        p.apply_button.click()
    assert {n: f.section for n, f in win.doc.model.frames.items()} == before
    win.assign_window.close()


@gui
def test_slab_diaphragm_leaves_the_walls_alone(win, app):
    m = win.doc.model
    walls = {n: a.diaphragm for n, a in m.areas.items() if a.type == "Wall"}
    assert walls
    with _InDialog(app, lambda d: (d.add_named("D9"), d.accept())):
        _action(win, "Define > Diaphragms...").trigger()
    p = _open(win, app, "Assign > Slab > Diaphragms...", areas=list(m.areas))
    p._form.set_value("diaphragm", "D9") if "diaphragm" in getattr(p._form, "_widgets", {}) else None
    p.apply_button.click()
    assert {n: a.diaphragm for n, a in win.doc.model.areas.items() if a.type == "Wall"} == walls
    win.assign_window.close()


@gui
def test_diaphragms_modal_cases_and_renaming_in_the_lists(win, app):
    def diaphragms(d):
        first = list(win.doc.model.diaphragms)[0]
        d.list.setCurrentRow(0)
        assert d.rename_to("ROOF")
        assert d.add_named("D2")
        d.form.editors["rigid"].setCurrentIndex(1) if hasattr(d.form.editors["rigid"], "setCurrentIndex") \
            else d.form.editors["rigid"].setChecked(False)
        d.accept()
        assert first != "ROOF"

    used = {a.diaphragm for a in win.doc.model.areas.values() if a.diaphragm}
    with _InDialog(app, diaphragms):
        _action(win, "Define > Diaphragms...").trigger()
    m = win.doc.model
    assert list(m.diaphragms) == ["ROOF", "D2"] and m.diaphragms["ROOF"].rigid and not m.diaphragms["D2"].rigid
    if used:
        assert {a.diaphragm for a in m.areas.values() if a.diaphragm} == {"ROOF"}
    assert not m.validate()

    def modal(d):
        assert list(d.table) == ["Modal"]  # only the modal cases
        assert d.add_named("Modal2")
        d.accept()

    n = m.load_cases["Modal"].max_modes
    with _InDialog(app, modal):
        _action(win, "Define > Modal Cases...").trigger()
    m = win.doc.model
    assert m.load_cases["Modal"].max_modes == n and "Modal2" in m.load_cases  # the first one stays


@gui
def test_renamed_patterns_may_swap_names_and_cancel_changes_nothing(win, app):
    m = win.doc.model
    a = next(iter(m.areas))
    win.doc.edit(lambda mm: mm.add_area_load(a, "Live", 2.0))
    win.state.settings.load_pattern = "Live"

    def swap(d):
        names = list(d.table)
        i, j = names.index("Dead"), names.index("Live")
        d.list.setCurrentRow(j)
        assert d.rename_to("tmp")
        d.list.setCurrentRow(i)
        assert d.rename_to("Live")
        d.list.setCurrentRow(j)
        assert d.rename_to("Dead")
        d.accept()

    with _InDialog(app, swap):
        _action(win, "Define > Load Patterns...").trigger()
    m = win.doc.model
    assert m.load_patterns["Dead"].type == "Live" and m.load_patterns["Live"].type == "Dead"
    assert win.state.settings.load_pattern == "Dead"  # the pattern in use is still the live load
    assert not m.validate()
    text = m.to_json()
    with _InDialog(app, lambda d: (d.list.setCurrentRow(0), d.rename_to("ZZ"), d.reject())):
        _action(win, "Define > Load Combinations...").trigger()
    assert win.doc.model.to_json() == text


@gui
def test_a_p_delta_case_can_be_defined_and_run(win, app):
    from structstudio import analyze

    def cases(d):
        assert d.add_named("PD", "P-Delta")
        d.accept()

    with _InDialog(app, cases):
        _action(win, "Define > Load Cases...").trigger()
    m = win.doc.model
    assert type(m.load_cases["PD"]).__name__ == "PDeltaCase" and m.load_cases["PD"].loads
    assert "PD" in analyze(m).case_names


@gui
def test_groups_keep_the_results(win, app):
    from structstudio import analyze
    win.doc.set_results(analyze(win.doc.model))
    F = list(win.doc.model.frames)[:4]
    win.state.set_selection(frames=F)
    _action(win, "Define > Group Definitions...").trigger()
    app.processEvents()
    g = win._groups_dialog
    with _InDialog(app, lambda d: (d.setTextValue("COLS"), d.accept())):
        g.buttons["add"].click()
    assert "COLS" in win.doc.model.groups and win.doc.results is not None
    with _InDialog(app, lambda d: (d.setTextValue("G2"), d.accept())):
        g.buttons["rename"].click()
    assert "COLS" not in win.doc.model.groups and "G2" in win.doc.model.groups
    win.state.clear_selection()
    g.buttons["select"].click()
    assert set(win.state.selected_frames) == set(F) if hasattr(win.state, "selected_frames") else win.state.count == len(F)
    win.doc.undo()
    win.doc.undo()
    assert "COLS" not in win.doc.model.groups and win.doc.results is not None
    g.close()
    win.doc.clear_results() if hasattr(win.doc, "clear_results") else None


@gui
def test_delete_supports_picked_on_their_own(win, app):
    m = win.doc.model
    held = [n for n, p in m.points.items() if any(p.restraints)]
    win.state.select_all()
    _action(win, "Edit > Delete").trigger()
    assert set(win.doc.model.points) == set(held)  # the supports stay with the first Delete ...
    assert "support" in win.statusBar().currentMessage().lower()  # ... and the program says so
    win.state.select_all()
    _action(win, "Edit > Delete").trigger()
    assert not win.doc.model.points


@gui
def test_partial_fixity_in_the_releases_form(win, app):
    from PySide6.QtTest import QTest
    F = [n for n, f in win.doc.model.frames.items() if f.type == "Beam"][:2]
    p = _open(win, app, "Assign > Frame > Releases/Partial Fixity...", frames=F)
    form = p._form
    spring = form._widgets["si5"]
    spring.selectAll()
    QTest.keyClicks(spring, "5000")
    with _InDialog(app, lambda d: d.reject()):  # a spring needs the release
        p.apply_button.click()
    assert not any(win.doc.model.frames[F[0]].fixity_i_rot)
    form._widgets["i5"].click()
    p.apply_button.click()
    for n in F:
        f = win.doc.model.frames[n]
        assert f.releases_i == (False,) * 5 + (True,) and tuple(f.fixity_i_rot) == (0.0, 0.0, 5000.0)
    # the drop-down of Properties of Object: Pinned is pinned, without the spring
    win.assign_window.close()
    win.state.set_tool("select")
    win.state.set_selection(frames=F)
    app.processEvents()
    from PySide6 import QtWidgets
    box = next(b for b in win.findChildren(QtWidgets.QComboBox)
               if b.isVisible() and b.findText("Pinned at start") >= 0 and b.findText("Continuous") >= 0)
    assert box.currentText() == "(partial fixity)"
    box.setCurrentText("Pinned")
    f = win.doc.model.frames[F[0]]
    assert all(f.releases_i[4:]) and not any(f.fixity_i_rot)


@gui
def test_help_opens_in_the_program(win, app):
    _action(win, "Help > Structural Studio Help").trigger()
    d = win._help_window
    assert d.isVisible() and "New Model" in d.page.toPlainText()
    d.open_topic("Keyboard shortcuts")
    text = d.page.toPlainText()
    assert "Run Analysis" in text and "Change Language" not in text  # (planned: its key does nothing)
    d.close()


@gui
def test_a_modal_case_shows_its_first_mode_at_once(win, app):
    from structstudio import analyze
    win.doc.set_results(analyze(win.doc.model))
    win.case_box.setCurrentText("Modal")
    assert win.mode_box.value() == 1 and win.state.display_mode == 1
    win.case_box.setCurrentText("Dead")
    assert win.mode_box.value() == 0


@gui
def test_snap_steps_follow_the_units_of_the_model_opened(win, app):
    from structstudio.app.snap import SnapOptions
    from structstudio.app.templates import build_model
    assert win.state.snap.fine_spacing == pytest.approx(0.5)
    win.doc.set_new(build_model(structure="rc_frame").convert_units("kgf cm"))
    assert win.state.snap.fine_spacing == pytest.approx(50.0)  # (stayed 0.5 - of a cm - until the first edit)
    assert win.state.snap.length_steps == [pytest.approx(50.0)]
    text = win.state.snap.to_json(win.doc.model.units.factor("length"))
    assert SnapOptions.from_json(text, 1.0).fine_spacing == pytest.approx(0.5)  # the next start, a model in m
    assert SnapOptions.from_json(SnapOptions().to_json(), 1.0).fine_spacing == 0.5  # an older setting


@gui
def test_dark_mode_changes_the_labels_made_before(win, app):
    from PySide6 import QtGui
    p = _open(win, app, "Assign > Frame > Property Modifiers...", frames=list(win.doc.model.frames)[:1])
    try:
        for name, dark in (("dark", True), ("light", False)):
            win.set_theme(name)
            app.processEvents()
            for lab in (p.title, p.picked_label):
                assert (lab.palette().color(QtGui.QPalette.WindowText).lightness() > 128) == dark, name
    finally:
        win.set_theme("light")
    win.assign_window.close()


@gui
def test_the_direction_shown_is_the_one_used(win, app):
    """"Local 1" of a frame load came along to the area load: the box showed Gravity, the load was
    "Local 1", and the analysis stopped (Unknown panel load direction)."""
    from PySide6 import QtWidgets
    m = win.doc.model
    floor = next(n for n, a in m.areas.items() if a.type == "Floor")

    def box(panel, text):
        return [b for b in panel.findChildren(QtWidgets.QComboBox) if b.findText(text) >= 0 and b.findText("X") >= 0][-1]
    p = _open(win, app, "Load > Frame Load", frames=list(m.frames)[:1])
    box(p, "Local 1").setCurrentText("Local 1")
    win.state.settings.load_value = 2.0
    p = _open(win, app, "Load > Area Load (Floors / Walls)", areas=[floor])
    assert box(p, "Normal").currentText() == "Gravity"
    win.state.settings.load_value = 3.0
    p.apply_button.click()
    loads = [c for q in win.doc.model.panel_loads.values() if q.area == floor for c in q.loads]
    assert [c.direction for c in loads] == ["Gravity"]
    # a value that is not in the list is shown as it is
    win.doc.edit(lambda mm: setattr(next(c for q in mm.panel_loads.values() if q.area == floor for c in q.loads),
                                    "direction", "-X"))
    p = _open(win, app, "Load > Area Load (Floors / Walls)", areas=[floor])
    assert box(p, "Normal").currentText() == "-X"
    win.state.set_tool("select")


@gui
def test_a_refused_division_keeps_the_selection(win, app, monkeypatch):
    """Divide Shells on a locked model, "No" to unlocking it: said "divided into 0 piece(s)", let go of
    the selection and warned once more."""
    from PySide6 import QtWidgets
    from structstudio.app.divide_dialog import DivideShellsDialog
    slab = next(n for n, a in win.doc.model.areas.items() if a.type == "Floor")
    boxes, said = [], []
    monkeypatch.setattr(DivideShellsDialog, "exec", lambda self: 1)
    monkeypatch.setattr(DivideShellsDialog, "choice", lambda self: ("equal", {"n1": 2, "n2": 2}))
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a, **k: boxes.append(a))
    monkeypatch.setattr(win, "_info", lambda t, *a: said.append(t))
    monkeypatch.setattr(win.doc, "ask_unlock", lambda: False)
    n = len(win.doc.model.areas)
    win.state.set_selection(areas=[slab])
    win.doc.lock()
    try:
        win.edit_divide_shells()
        assert len(win.doc.model.areas) == n and list(win.state.areas) == [slab]
        assert not boxes and not said
    finally:
        win.doc.unlock()
    win.edit_divide_shells()
    assert len(win.doc.model.areas) == n + 3 and "4 piece" in said[-1]
