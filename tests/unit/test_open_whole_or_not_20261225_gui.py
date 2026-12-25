"""(25 Dec 2026, Codex P0-02) A file takes the place of the model here wholly or not at all, and a joint whose supports are null in it
is a free joint.  A model of a script (``add_point(..., restraints=None)``) was said not to open - and was there, half drawn, under
its own name, to be run and saved over."""
import copy
import dataclasses
import json
import os
import shutil
import subprocess
import sys

import pytest

pytest.importorskip("PySide6")
from PySide6 import QtCore, QtWidgets  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from structstudio import analyze  # noqa: E402
from structstudio.app.document import Document  # noqa: E402
from structstudio.model import Model, ModelError  # noqa: E402
from test_auto_hinge_options_20261222 import _mixed  # noqa: E402
from test_axial_limits_20261224 import bar  # noqa: E402

CHILD = os.environ.get("STRUCTSTUDIO_GUI_CHILD") == "1"
gui = pytest.mark.skipif(not CHILD, reason="runs in the child interpreter (test_gui_in_subprocess)")
core = pytest.mark.skipif(CHILD, reason="parent only")
FREE = (False,) * 6


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@core
@pytest.mark.parametrize("scale", ("1", "1.5"))
def test_gui_in_subprocess(scale):
    env = dict(os.environ, STRUCTSTUDIO_GUI_CHILD="1", QT_SCALE_FACTOR=scale)
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__]
    if not env.get("DISPLAY") and shutil.which("xvfb-run"):
        cmd = ["xvfb-run", "-a", "-s", "-screen 0 2560x1440x24"] + cmd
        env.pop("QT_QPA_PLATFORM", None)
    else:
        env.setdefault("QT_QPA_PLATFORM", "offscreen")
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    lines = [ln for ln in (proc.stdout + proc.stderr).splitlines() if "WARN|" not in ln]
    assert "passed" in proc.stdout and "failed" not in proc.stdout and "error" not in proc.stdout.lower(), "\n".join(lines[-60:])


def _file(tmp_path, m, change=None, name="b.ssj.json"):
    d = json.loads(m.to_json()) if isinstance(m, Model) else m
    if change:
        change(d)
    f = tmp_path / name
    f.write_text(json.dumps(d), encoding="utf-8")
    return str(f)


def _null_supports(d):
    """As the files of the kit: null for every joint that is not held (also where a file keeps it under its defaults)."""
    for p in d["points"].values():
        if not any(p.get("restraints") or ()):
            p["restraints"] = None


# ---------------------------------------------------------------------- what null means
@core
@pytest.mark.parametrize("schema", ("2.19", "2.21", "2.24", None))
def test_null_supports_are_none(tmp_path, schema):
    """The analysis has always taken them so (``node.restraints |= array(None)``): the same model, results and drawing as with six False."""
    def older(d):
        _null_supports(d)
        if schema:
            d["schema_version"] = schema
    m = Model.from_json(_file(tmp_path, bar(control="Load", load=150.0, n=8), older))
    assert [p.restraints for p in m.points.values()] == [(True,) * 6, FREE] and m.empty_values == ["points.P2.restraints"]
    m2 = bar(control="Load", load=150.0, n=8)
    m2.points["P2"].restraints = FREE
    assert m.to_dict()["points"] == m2.to_dict()["points"]
    a, b = (analyze(x, ["PU"]).pushover_curve("PU", "UZ") for x in (m, m2))
    assert a == b and len(a) > 2
    m.to_json(str(tmp_path / "c.ssj.json"))
    back = json.loads((tmp_path / "c.ssj.json").read_text(encoding="utf-8"))
    assert all(p.get("restraints", 0) is not None for p in back["points"].values())  # (written as what it is)


@core
def test_none_given_by_a_script_is_none_there(app):
    from structstudio.app import scene
    m = Model("s", "kN m")
    m.add_point(0, 0, 0, name="A", restraints=None, springs=None, mass=None)
    m.add_point(1, 0, 0, name="B", restraints=[True] * 6)
    m.points["B"].restraints = None
    m.points["A"].rotational_springs = m.points["A"].rotational_mass = None
    for p in m.points.values():
        assert p.restraints == FREE and p.springs == p.mass == p.rotational_springs == p.rotational_mass == (0.0, 0.0, 0.0)
    assert dataclasses.replace(m.points["A"], restraints=None).restraints == FREE and copy.deepcopy(m.points["A"]) == m.points["A"]
    scene.build_model_actors(m, False, False, set())


# ---------------------------------------------------------------------- files that are not whole
BROKEN = {
    "cut": (None, "not whole"),
    "no such joint": (lambda d: d["frames"]["SC"].update(point_j="gone"), "frames.SC.point_j: joint 'gone'"),
    "no joint": (lambda d: d["frames"]["SC"].pop("point_j"), "frames.SC: point_j missing"),
    "null joint": (lambda d: d["frames"]["SC"].update(point_i=None), "frames.SC.point_i"),
    "no coordinate": (lambda d: d["points"]["S0"].update(x=None), "points.S0.x"),
    "a word for a coordinate": (lambda d: d["points"]["S0"].update(z="three"), "points.S0.z"),
    "endless": (lambda d: d["points"]["S0"].update(z=float("inf")), "S0"),
    "three supports": (lambda d: d["points"]["S0"].update(restraints=[True] * 3), "points.S0.restraints: 6 values"),
    "a number for supports": (lambda d: d["points"]["S0"].update(restraints=5), "points.S0.restraints"),
    "a list of joints": (lambda d: d.update(points=[1, 2]), "points"),
    "a joint that is a number": (lambda d: d["points"].update(S0=5), "points.S0"),
    "newer": (lambda d: d.update(schema_version="99.0"), "newer version"),
    "another program's": (lambda d: (d.clear(), d.update(editor=1)), "no Structural Studio model"),
}


def _broken(tmp_path, what):
    change, words = BROKEN[what]
    f = _file(tmp_path, _mixed(), change)
    if change is None:
        with open(f, encoding="utf-8") as fh:
            half = fh.read()
        with open(f, "w", encoding="utf-8") as fh:
            fh.write(half[:len(half) // 2])
    return f, words


@core
@pytest.mark.parametrize("what", BROKEN)
def test_a_broken_file_says_what_and_where(tmp_path, what):
    f, words = _broken(tmp_path, what)
    doc = Document(_mixed())
    was = doc.model
    with pytest.raises(ModelError) as e:
        doc.open(f)
    assert words in str(e.value) and doc.model is was and doc.path is None


@core
def test_any_value_left_empty_is_read_or_refused_in_words(app, tmp_path):
    """Each field of each kind of object null in turn: opened (and drawn and checked), or refused with a ModelError - never a fault of
    the program's own."""
    from structstudio.app import scene
    from structstudio.model import ShellSection
    from structstudio.model.checks import geometry_issues
    m = _mixed()
    m.add_shell_section(ShellSection("WS2", next(iter(m.materials)), thickness=0.2))
    m.add_area(["S0", "S1", m.frames["SB"].point_i], "WS2", name="A")
    base = json.loads(m.to_json())
    full = m.to_dict()
    n = refused = 0
    for table in ("points", "frames", "areas", "materials", "frame_sections", "shell_sections", "load_patterns", "stories"):
        for name in list(full.get(table) or {})[-1:]:
            for k in full[table][name]:
                if k == "_type" or full[table][name][k] is None:
                    continue
                d = copy.deepcopy(base)
                d[table][name][k] = None
                n += 1
                try:
                    got = Model.from_dict(d)
                except ModelError as e:
                    assert table in str(e) and name in str(e), e
                    refused += 1
                    continue
                assert f"{table}.{name}.{k}" in got.empty_values or getattr(getattr(got, table)[name], k) is None  # (one that may be)
                scene.build_model_actors(got, True, False, set())
                geometry_issues(got)
    assert n > 100 and refused < n / 5


# ---------------------------------------------------------------------- a document alone
def _worked(tmp_path):
    """A document in the middle of work: saved, changed twice, one step undone."""
    doc = Document(_mixed())
    doc.save(str(tmp_path / "a.ssj.json"))
    for z in (3.5, 3.6):
        doc.edit(lambda m, z=z: setattr(m.points["S1"], "z", z))
    doc.undo()
    return doc


def _held(doc):
    return (id(doc.model), doc.model.to_json(), doc.path, doc.title, doc.dirty, doc.locked, id(doc.results), list(map(id, doc._undo)),
            list(map(id, doc._redo)), doc._state, doc._saved_state, doc._file_stamp, doc.project_serial if hasattr(doc, "project_serial") else 0,
            list(doc.notes), doc.suggested_path)


@core
@pytest.mark.parametrize("how", ("open", "import", "new", "new form"))
@pytest.mark.parametrize("when", ("replaced", "model"))
def test_a_window_s_fault_puts_all_back(tmp_path, how, when):
    doc = _worked(tmp_path)
    f = _file(tmp_path, bar())
    seen, faulty = [], [1]

    def listener(what):
        seen.append((what, doc.model.info.name))
        if what == when and faulty and doc.model is not was:
            raise RuntimeError("no surface")
    was = doc.model
    doc.on_change(listener)
    held, revision = _held(doc), doc.revision
    with pytest.raises(RuntimeError, match="no surface"):
        {"open": lambda: doc.open(f), "import": lambda: doc.set_imported(bar()), "new": doc.new, "new form": lambda: doc.set_new(bar())}[how]()
    assert _held(doc) == held and doc.revision > revision
    assert seen[-2:] == [("model", was.info.name), ("results", was.info.name)]  # (told: the windows draw it again)
    # ... and works on: undo, redo, edit, save
    faulty.clear()
    assert doc.can_redo and doc.can_undo
    doc.redo()
    assert doc.model.points["S1"].z == 3.6
    doc.undo()
    doc.undo()
    assert doc.model.points["S1"].z == 3.0 and not doc.dirty
    doc.edit(lambda m: setattr(m.points["S1"], "z", 3.2))
    doc.save()
    assert Model.from_json(str(tmp_path / "a.ssj.json")).points["S1"].z == 3.2


@core
def test_a_fault_that_stays_is_told_and_all_else_is_back(tmp_path):
    doc = _worked(tmp_path)
    held = _held(doc)

    def always(_what):
        raise RuntimeError("no surface")
    doc.on_change(always)
    with pytest.raises(RuntimeError) as e:
        doc.open(_file(tmp_path, bar()))
    assert _held(doc) == held and any("going back" in x for x in e.value.__notes__)


# ---------------------------------------------------------------------- the real window
def _window(app, tmp_path, model=None):
    from structstudio.app.mainwindow import MainWindow
    w = MainWindow(Document(model or Model()), QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.IniFormat))
    w.resize(1500, 900)
    w.show()
    app.processEvents()
    return w


def _leave(app, w):
    w.doc.dirty = False
    w.close()
    w.deleteLater()
    app.processEvents()


@pytest.fixture
def said(monkeypatch):
    out = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", staticmethod(lambda _p, t, x, *a: out.append((t, x))))
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", staticmethod(lambda _p, t, x, *a: out.append((t, x))))
    return out


@gui
def test_the_file_of_codex_opens_and_runs(app, tmp_path, said):
    """grey-mixed there, limit-load-150kN opened with File > Open, PU run: 100 / 150 kN, 66.7 %, red also after its message is gone."""
    w = _window(app, tmp_path)
    assert w._open(_file(tmp_path, _mixed(), name="grey-mixed.ssj.json"), asked=True)
    f = _file(tmp_path, bar(control="Load", load=150.0, n=8), _null_supports, "limit-load-150kN.ssj.json")
    before = open(f, "rb").read()
    assert w._open(f, asked=True) == f
    app.processEvents()
    assert [s for s in said if "failed" in s[0]] == [] and list(w.doc.model.frames) == ["F0"] and "limit-load-150kN" in w.windowTitle()
    assert not w.doc.dirty and open(f, "rb").read() == before
    w._analysis_done(analyze(w.doc.model, ["PU"]))
    w.case_box.setCurrentText("PU")
    w.statusBar().clearMessage()
    app.processEvents()
    lab = w.results_label
    assert lab.text() == "Incomplete: PU 66.7 % (axial limit)" and "c0392b" in lab.styleSheet() and "100 / 150 kN" in lab.toolTip()
    # the other way round, and every window of a model without a support drawn
    assert w._open(str(tmp_path / "grey-mixed.ssj.json"), asked=True) and set(w.doc.model.frames) >= {"SC", "SB"}
    _leave(app, w)


def _busy(app, tmp_path):
    """The main window in the middle of work: a saved model changed, analysed, locked; members picked, one hidden, a case shown."""
    m = bar(control="Load", load=150.0, n=8, parts=2)
    m.add_linear_static_case("L", {"P": 1.0})
    w = _window(app, tmp_path, m)
    w.doc.save(str(tmp_path / "mine.ssj.json"))
    w.doc.edit(lambda mm: setattr(mm.points["P3"], "x", 0.01))
    w._analysis_done(analyze(w.doc.model, ["PU", "L"]))
    w.case_box.setCurrentText("L")
    w.diagram_box.setCurrentIndex(1)
    w.act_deformed.setChecked(True)
    w._display_changed()
    w.state.frames, w.state.points = {"F0"}, {"P3"}
    w.state.selection_changed.emit()
    vp = w.views.viewports[0]
    vp.hidden = ({"F1"}, set(), set())
    vp.invalidate("scene", "overlays")
    app.processEvents()
    return w


def _all(w):
    vps = w.views.viewports
    return dict(doc=_held(w.doc), title=w.windowTitle(), picked=(set(w.state.frames), set(w.state.points), set(w.state.areas)),
                boxes=[b.currentText() for b in (w.case_box, w.load_box, w.diagram_box, w.frame_color_box)], mode=w.mode_box.value(),
                ticks=(w.act_deformed.isChecked(), w.act_reactions.isChecked()), display=w.state.window_display(),
                label=(w.results_label.text(), w.results_label.styleSheet()), locked=w.doc.locked,
                views=[(vp.config.to_dict(), copy.deepcopy(vp.result_display), vp.hidden, vp.where_box.currentText(),
                        [round(x, 9) for x in vp.renderer.GetActiveCamera().GetPosition()], len(vp._scene_actors), len(vp._overlay_actors),
                        sorted(vp._scene_keys), set(vp._dirty)) for vp in vps])


@gui
@pytest.mark.parametrize("what", ("cut", "no such joint", "three supports", "newer"))
def test_a_file_that_cannot_be_read_changes_nothing(app, tmp_path, said, what):
    w = _busy(app, tmp_path)
    was = _all(w)
    f, words = _broken(tmp_path, what)
    assert w._open(f, asked=True) is None
    app.processEvents()
    assert said[-1][0] == "Open failed" and words in said[-1][1]
    assert _all(w) == was
    _leave(app, w)


@gui
@pytest.mark.parametrize("where", ("scene", "layer", "header", "drawings", "grid"))
def test_a_file_that_cannot_be_drawn_changes_nothing(app, tmp_path, said, monkeypatch, where):
    """A fault in the windows while the new model is put in them: the message, and the work as it was - to be edited, run and saved."""
    from structstudio.app import scene, viewport
    w = _busy(app, tmp_path)
    was, mine = _all(w), w.doc.model
    owner, name = {"scene": (scene, "build_model_actors"), "layer": (viewport.ModelViewport, "_build_layer"),
                   "header": (viewport.ModelViewport, "_fill_header"), "drawings": (viewport.ModelViewport, "update_overlays"),
                   "grid": (type(w), "_sync_grid_mode")}[where]
    real = getattr(owner, name)

    def faulty(*a, **k):
        if w.doc.model is not mine:
            raise TypeError("'NoneType' object is not iterable")
        return real(*a, **k)
    monkeypatch.setattr(owner, name, faulty)
    f = _file(tmp_path, _mixed(), name="other.ssj.json")
    if where == "layer":  # (drawn by a signal, whose fault Qt keeps: the file is opened then or the work is back, nothing between)
        monkeypatch.setattr(sys, "excepthook", lambda *a: None)
    got = w._open(f, asked=True)
    app.processEvents()
    if got is None:
        assert "not iterable" in said[-1][1] and _all(w) == was
        monkeypatch.undo()
        w.doc.results, w.doc.locked = None, False
        w.doc.undo()
        assert w.doc.model.points["P3"].x == 0.0
        w.doc.redo()
        w._analysis_done(analyze(w.doc.model, ["PU"]))
        assert w.doc.results is not None
        w.doc.save()
        assert Model.from_json(str(tmp_path / "mine.ssj.json")).points["P3"].x == 0.01 and list(w.doc.model.frames) == ["F0", "F1"]
        assert set(Model.from_json(f).frames) == set(_mixed().frames)  # (the other file as it was)
    else:
        assert where == "layer" and w.doc.path == f
    _leave(app, w)
