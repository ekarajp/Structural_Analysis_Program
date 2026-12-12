"""The 60-item list of 12 Dec 2026, second round: work that must not be lost (group 2) and the
equilibrium page (P-E).

Every test here failed on the commit before (37d49bd) unless it says "control".
"""
import hashlib
import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from structstudio import Model, analyze
from structstudio.model import FIXED, FrameSection, ModelError

DATA = Path(__file__).parents[1] / "data" / "fix60"
REPO = Path(__file__).parents[2]


def small(x_tip=3.0, name="small"):
    m = Model(name, "kN m")
    m.add_material("Steel", E=200e6, nu=0.3, weight_density=0, type="Steel")
    m.add_frame_section(FrameSection.general("Beam", "Steel", A=0.018, I33=0.0002, I22=0.0002, J=0.0003))
    m.add_point(0, 0, 0, name="A", restraints=FIXED)
    m.add_point(x_tip, 0, 0, name="B")
    m.add_frame("A", "B", "Beam", name="F", type="Beam")
    return m


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def app():
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(autouse=True)
def _close_forms():
    yield
    try:
        from PySide6 import QtWidgets
    except ImportError:
        return
    qa = QtWidgets.QApplication.instance()
    if qa is not None:
        for w in qa.topLevelWidgets():
            w.close()
        qa.processEvents()


def _type(w, text):
    w.setText(text)
    w.editingFinished.emit()


def _field(dlg, label):
    from PySide6 import QtWidgets
    for lay in dlg.findChildren(QtWidgets.QFormLayout):
        for i in range(lay.rowCount()):
            lab = lay.itemAt(i, QtWidgets.QFormLayout.LabelRole)
            fld = lay.itemAt(i, QtWidgets.QFormLayout.FieldRole)
            if lab and fld and lab.widget() and label in lab.widget().text():
                return fld.widget()
    raise KeyError(label)


def _doc(model=None):
    from structstudio.app.document import Document
    doc = Document()
    if model is not None:
        doc.model = model
    return doc


# ------------------------------------------------------------------ U06
def _add_point(doc, x, y, name="P1"):
    doc.edit(lambda m: m.add_point(x, y, 0.0, name=name))


def test_u06_old_form_does_not_write_into_a_new_joint_of_the_same_name(app, tmp_path):
    """A form of P1 with X = 7 typed; P1 undone away and another P1 made at (12, 15): the old
    form must not move the new joint - also after Save / Open."""
    from PySide6 import QtWidgets
    from structstudio.app.object_info import JointInfoDialog
    doc = _doc(small())
    _add_point(doc, 1.0, 2.0)
    dlg = JointInfoDialog(doc, "P1")
    dlg.show()
    _type(_field(dlg, "Global X"), "7")
    assert doc.undo() and "P1" not in doc.model.points
    _add_point(doc, 12.0, 15.0)
    app.processEvents()
    undo_before = len(doc._undo)
    with patch.object(QtWidgets.QMessageBox, "warning", return_value=None) as warned:
        assert dlg.apply() is False
    assert warned.called and "P1" in warned.call_args[0][2]
    p = doc.model.points["P1"]
    assert (p.x, p.y) == (12.0, 15.0) and len(doc._undo) == undo_before  # (was (7, 15))
    path = tmp_path / "u06.ssj.json"
    doc.save(str(path))
    q = Model.from_json(str(path)).points["P1"]
    assert (q.x, q.y) == (12.0, 15.0)


def test_u06_the_same_joint_back_by_redo_takes_the_typed_value(app):
    """Control: undo and redo bring the same joint back - its form still applies."""
    from structstudio.app.object_info import JointInfoDialog
    doc = _doc(small())
    _add_point(doc, 1.0, 2.0)
    doc.edit(lambda m: setattr(m.points["B"], "y", 0.5))  # (an edit made before the form opened)
    dlg = JointInfoDialog(doc, "P1")
    dlg.show()
    _type(_field(dlg, "Global X"), "7")
    assert doc.undo() and doc.undo() and "P1" not in doc.model.points
    assert doc.redo() and doc.redo()
    app.processEvents()
    assert dlg.apply() is True and doc.model.points["P1"].x == 7.0
    # an unrelated step taken back (the joint as it was before the form opened): the same joint
    _type(_field(dlg, "Global X"), "8")
    assert doc.undo() and doc.undo()
    app.processEvents()
    assert dlg.apply() is True and doc.model.points["P1"].x == 8.0


@pytest.mark.parametrize("kind", ["frame", "area"])
def test_u06_frame_and_area_forms(app, kind):
    from PySide6 import QtWidgets
    from structstudio.app.object_info import open_object_info
    from structstudio.model import ShellSection
    m = small()
    m.add_material("C", E=25e6, nu=0.2, weight_density=0, type="Concrete")
    m.add_shell_section(ShellSection("S", "C", thickness=0.2))
    for n, (x, y) in {"Q1": (0, 4), "Q2": (4, 4), "Q3": (4, 8), "Q4": (0, 8)}.items():
        m.add_point(x, y, 0, name=n)
    doc = _doc(m)
    if kind == "frame":
        make = lambda a, b: doc.edit(lambda mm: mm.add_frame(a, b, "Beam", name="X1", type="Beam"))
        make("Q1", "Q2")
    else:
        make = lambda a, b: doc.edit(lambda mm: mm.add_area([a, b, "Q3", "Q4"] if a == "Q1" else ["Q2", "Q3", "Q4", "Q1"],
                                                            "S", name="X1"))
        make("Q1", "Q2")
    dlg = open_object_info(doc, kind, "X1")
    dlg._changes["probe"] = 1  # (something typed and not applied)
    assert doc.undo()
    make("Q3", "Q4") if kind == "frame" else make("Q2", "Q3")
    app.processEvents()
    called = []
    dlg.mutate_with = lambda model, changes: called.append(changes)
    with patch.object(QtWidgets.QMessageBox, "warning", return_value=None) as warned:
        assert dlg.apply() is False
    assert warned.called and not called


def test_u06_identity_is_kept_through_units_and_never_written(tmp_path):
    from structstudio.model.base import identity
    doc = _doc(small())
    uid = identity(doc.model.points["B"])
    assert uid and identity(doc.model.points["A"]) != uid
    doc.change_units("kip in")
    assert identity(doc.model.points["B"]) == uid
    doc.change_units("kip in", {"force": "tonf"})  # (display units only: the model is made again)
    assert identity(doc.model.points["B"]) == uid
    assert doc.undo() and doc.undo() and identity(doc.model.points["B"]) == uid
    path = tmp_path / "ident.ssj.json"
    doc.save(str(path))
    assert "_uid" not in path.read_text(encoding="utf-8")


# ------------------------------------------------------------------ CW02
def _three_versions(tmp_path):
    """Version A saved, then B (main B, backup A), C in memory."""
    from structstudio.app.document import Document
    path = tmp_path / "regular.ssj.json"
    small(name="Version A").to_json(str(path))
    doc = Document()
    doc.open(str(path))
    doc.edit(lambda m: setattr(m.info, "name", "Version B"))
    doc.save()
    doc.edit(lambda m: setattr(m.info, "name", "Version C"))
    return doc, path, Path(str(path) + ".bak")


def _name_in(path):
    return Model.from_json(str(path)).info.name


@pytest.mark.parametrize("failure", ["locked", "disk full"])
def test_cw02_failed_save_keeps_main_backup_and_work(tmp_path, failure):
    """Saving C fails (the main file cannot be replaced / the disk is full): the main file is
    still B and the backup still A, byte for byte (the backup was B before), C is in memory and
    goes to another place by Save As."""
    import structstudio.model.model as mm
    doc, path, bak = _three_versions(tmp_path)
    assert _name_in(path) == "Version B" and _name_in(bak) == "Version A"
    main_before, bak_before = sha(path), sha(bak)
    if failure == "locked":
        real = os.replace

        def replace(src, dst, *a, **k):
            if os.path.abspath(dst) == os.path.abspath(str(path)):
                raise PermissionError(13, "The process cannot access the file because it is being used by another process")
            return real(src, dst, *a, **k)

        ctx = patch.object(mm.os if hasattr(mm, "os") else os, "replace", replace)
    else:
        real_fsync = os.fsync

        def fsync(fd):
            raise OSError(28, "No space left on device")

        ctx = patch.object(os, "fsync", fsync)
    with ctx, patch("time.sleep", lambda s: None):
        with pytest.raises(OSError):
            doc.save()
    assert sha(path) == main_before and sha(bak) == bak_before
    assert doc.dirty and doc.model.info.name == "Version C"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["regular.ssj.json", "regular.ssj.json.bak"]  # (no litter)
    other = tmp_path / "elsewhere" / "c.ssj.json"
    other.parent.mkdir()
    doc.save(str(other))
    assert _name_in(other) == "Version C" and not doc.dirty
    assert sha(path) == main_before and sha(bak) == bak_before


def test_cw02_control_a_good_save_keeps_the_version_before(tmp_path):
    doc, path, bak = _three_versions(tmp_path)
    doc.save()
    assert _name_in(path) == "Version C" and _name_in(bak) == "Version B"


# ------------------------------------------------------------------ CW05
_SAVER = textwrap.dedent('''
    import sys, time, json
    sys.path.insert(0, sys.argv[1])
    from structstudio.app.document import Document
    from structstudio.model import ModelError
    path, field, value, start = sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5])
    doc = Document()
    doc.open(path)
    doc.edit(lambda m: setattr(m.info, field, value))
    print("READY", flush=True)
    while time.time() < start:
        pass
    t0 = time.time()
    try:
        doc.save()
        out = "SAVED"
    except ModelError as exc:
        out = exc.code
    print(json.dumps({"out": out, "dirty": doc.dirty, "t0": t0, "t1": time.time(), "value": getattr(doc.model.info, field)}))
''')


def _big(n=3000):
    m = small(name="shared")
    for i in range(n):
        m.add_point(float(i % 60), float(i // 60), 3.0, name=f"N{i}")
    return m


def _race(tmp_path, tag, gap=0.0):
    path = tmp_path / f"{tag}.ssj.json"
    _big().to_json(str(path))
    script = tmp_path / "saver.py"
    script.write_text(_SAVER, encoding="utf-8")
    start = time.time() + 6.0
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    procs = [subprocess.Popen([sys.executable, str(script), str(REPO), str(path), fld, val, repr(start + d)],
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env)
             for fld, val, d in (("engineer", "Engineer of A", 0.0), ("company", "Company of B", gap))]
    outs = [json.loads(p.communicate(timeout=120)[0].strip().splitlines()[-1]) for p in procs]
    return path, outs


@pytest.mark.parametrize("round_", range(4))
def test_cw05_two_programs_saving_at_once_one_is_told(tmp_path, round_):
    """Two programs have the same file open, each changed another field, both press Save at
    the same moment: one saves; the other is told the file changed (FILE_CHANGED) and keeps
    its work unsaved in memory - before, both said saved and one's work was gone."""
    path, outs = _race(tmp_path, f"race{round_}", gap=0.001 * round_)
    kinds = sorted(o["out"] for o in outs)
    assert kinds == ["FILE_CHANGED", "SAVED"], outs
    lost = next(o for o in outs if o["out"] == "FILE_CHANGED")
    won = next(o for o in outs if o["out"] == "SAVED")
    assert lost["dirty"] is True and won["dirty"] is False
    assert lost["value"] in ("Engineer of A", "Company of B")  # (still in that program's memory)
    info = Model.from_json(str(path)).info
    assert won["value"] in (info.engineer, info.company)
    assert lost["value"] not in (info.engineer, info.company)
    assert not [p.name for p in tmp_path.iterdir() if p.name.endswith((".lock", ".tmp"))]


def test_cw05_control_saving_one_after_the_other(tmp_path):
    """Control (as before): B saves two seconds after A has finished - B is told."""
    path, outs = _race(tmp_path, "later", gap=2.0)
    assert [o["out"] for o in outs] == ["SAVED", "FILE_CHANGED"] and outs[1]["dirty"] is True
    assert outs[1]["t0"] > outs[0]["t1"]  # (not at the same time)
    info = Model.from_json(str(path)).info
    assert (info.engineer, info.company) == ("Engineer of A", "")


def test_cw05_a_lock_left_by_a_program_that_died_does_not_block_saving(tmp_path):
    from structstudio.app.document import Document
    path = tmp_path / "left.ssj.json"
    small().to_json(str(path))
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    import socket
    Path(str(path) + ".lock").write_text(f"{dead.pid} {socket.gethostname()}\n", encoding="utf-8")
    doc = Document()
    doc.open(str(path))
    doc.edit(lambda m: setattr(m.info, "name", "after"))
    doc.save()
    assert _name_in(path) == "after" and not Path(str(path) + ".lock").exists()


def test_cw05_a_live_lock_is_waited_for_and_then_said(tmp_path):
    """Another program holds the file for longer than the wait: an OSError the window shows
    ("could not be saved ... save to another place?"), the file and the work as they were."""
    import socket
    import structstudio.model.model as mm
    from structstudio.app.document import Document
    path = tmp_path / "held.ssj.json"
    small().to_json(str(path))
    doc = Document()
    doc.open(str(path))
    doc.edit(lambda m: setattr(m.info, "name", "mine"))
    before = sha(path)
    Path(str(path) + ".lock").write_text(f"{os.getppid()} {socket.gethostname()}\n", encoding="utf-8")
    with patch.object(mm, "LOCK_WAIT", 0.3):
        with pytest.raises(OSError) as exc:
            doc.save()
    assert "another" in str(exc.value.strerror)
    assert sha(path) == before and doc.dirty and Path(str(path) + ".lock").exists()


# ------------------------------------------------------------------ CW04
def _plan(folder, length_mm):
    from test_references import dxf, line
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / "plan.dxf"
    p.write_text(dxf(line(0, 0, length_mm, 0), insunits=4), encoding="ascii")
    return p


def _drawn_length(doc):
    """The length of the line the reference shows now (the file it reads, in the file's mm)."""
    from structstudio.app import cadref
    ref = next(iter(doc.model.references.values()))
    d, why = cadref.drawing_of(ref, doc.model, doc.path)
    assert d is not None, why
    return float(d.seg[:, [0, 2]].max() - d.seg[:, [0, 2]].min()), cadref.linked_path(ref, doc.path), ref.rel_path


def _cw04(tmp_path, b_has_plan=True):
    from structstudio.app import cadref
    from structstudio.app.document import Document
    a, b = tmp_path / "project-A", tmp_path / "project-B"
    plan_a = _plan(a, 4000)
    if b_has_plan:
        _plan(b, 14000)
    else:
        b.mkdir()
    doc = Document()
    doc.model = small()
    cadref.add_reference(doc, str(plan_a))
    doc.save(str(a / "tower.ssj.json"))
    doc.edit(lambda m: m.add_point(33.0, 44.0, 0.0, name="NEW"))
    doc.save(str(b / "tower.ssj.json"))
    return doc, plan_a, b


@pytest.mark.parametrize("b_has_plan", [True, False])
def test_cw04_undo_after_save_as_keeps_the_drawing_of_the_project(tmp_path, b_has_plan):
    """A and B both hold a plan.dxf (4 m and 14 m).  The model of A, saved as B/tower: the
    drawing is A's 4 m.  Undo of a joint must not turn it into B's 14 m - nor Redo, nor
    Undo > Save > Open."""
    sys.path.insert(0, str(Path(__file__).parent))
    from structstudio.app.document import Document
    doc, plan_a, b = _cw04(tmp_path, b_has_plan)
    same = lambda p: os.path.samefile(p, plan_a)
    length, used, rel = _drawn_length(doc)
    assert length == pytest.approx(4000.0) and same(used) and rel == "../project-A/plan.dxf"
    assert doc.undo() and "NEW" not in doc.model.points
    length, used, rel = _drawn_length(doc)
    assert length == pytest.approx(4000.0) and same(used)  # (was 14000: B's plan.dxf)
    assert rel == "../project-A/plan.dxf"  # (was "plan.dxf")
    assert doc.redo() and "NEW" in doc.model.points
    length, used, rel = _drawn_length(doc)
    assert length == pytest.approx(4000.0) and same(used) and rel == "../project-A/plan.dxf"
    assert doc.undo()
    doc.save()
    again = Document()
    again.open(str(b / "tower.ssj.json"))
    length, used, rel = _drawn_length(again)
    assert length == pytest.approx(4000.0) and same(used) and "NEW" not in again.model.points


def test_cw04_the_drawing_gone_is_said_not_replaced(tmp_path):
    """A's drawing deleted after the Save As: the undone model says the file is not found - it
    does not take B's drawing of the same name for it."""
    from structstudio.app import cadref
    doc, plan_a, b = _cw04(tmp_path)
    cadref._CACHE.clear()
    plan_a.unlink()
    assert doc.undo()
    ref = next(iter(doc.model.references.values()))
    d, why = cadref.drawing_of(ref, doc.model, doc.path)
    assert d is None and "not found" in why
    assert ref.rel_path == "../project-A/plan.dxf"


def test_cw04_control_a_project_moved_whole_reads_the_drawing_beside_it(tmp_path):
    """Control: a model opened from a folder it was copied to with its drawing reads the
    drawing there - and still does after an edit and its undo."""
    import shutil
    from structstudio.app import cadref
    from structstudio.app.document import Document
    a, c = tmp_path / "project-A", tmp_path / "copy"
    plan_a = _plan(a, 4000)
    doc = Document()
    doc.model = small()
    cadref.add_reference(doc, str(plan_a))
    doc.save(str(a / "tower.ssj.json"))
    shutil.copytree(a, c)
    plan_a.unlink()
    moved = Document()
    moved.open(str(c / "tower.ssj.json"))
    moved.edit(lambda m: m.add_point(1.0, 1.0, 0.0, name="NEW"))
    assert moved.undo()
    length, used, rel = _drawn_length(moved)
    assert length == pytest.approx(4000.0) and os.path.samefile(used, c / "plan.dxf") and rel == "plan.dxf"


# ------------------------------------------------------------------ CI06
SCHEMA = DATA / "project" / "schema-both.ssj.json"


def test_ci06_units_are_not_changed_while_unknown_data_would_be_lost(tmp_path):
    """schema-both.ssj.json holds data of a newer version at the project (qa_extension) and at
    joint B (qa_restraint).  kN-m to kip-in: refused and said (what the data measures is not
    known) - before, the model was converted, the data dropped and the analysis let through."""
    from structstudio.app.document import Document
    doc = Document()
    doc.open(str(SCHEMA))
    blocked = lambda m: [e.message for e in m.validate() if e.code == "UNKNOWN_DATA"]
    assert blocked(doc.model)
    before = doc.model.to_dict()
    with pytest.raises(ModelError) as exc:
        doc.change_units("kip in")
    assert exc.value.code == "UNKNOWN_DATA" and "qa_extension" in exc.value.message
    assert "points.B.qa_restraint" in exc.value.message
    assert doc.model.to_dict() == before and not doc.dirty and not doc._undo
    with pytest.raises(ModelError):
        doc.model.convert_units("kip in")
    out = tmp_path / "saved.ssj.json"
    doc.save(str(out))
    raw = json.loads(out.read_text(encoding="utf-8"))
    assert raw["qa_extension"] == json.loads(SCHEMA.read_text(encoding="utf-8"))["qa_extension"]
    again = Model.from_json(str(out))
    assert blocked(again) and again.points["B"].__dict__["_unknown_fields"] == {"qa_restraint": {"R": True}}


def test_ci06_display_units_undo_redo_and_save_as_keep_the_data(tmp_path):
    from structstudio.app.document import Document
    doc = Document()
    doc.open(str(SCHEMA))
    doc.change_units(doc.model.units, {"force": "tonf"})  # (how values are shown: allowed)
    keeps = lambda m: (list(m.unknown_data) == ["qa_extension"] and m.unknown_fields == ["points.B.qa_restraint"]
                       and m.points["B"].__dict__.get("_unknown_fields") == {"qa_restraint": {"R": True}}
                       and any(e.code == "UNKNOWN_DATA" for e in m.validate()))
    assert keeps(doc.model)
    doc.edit(lambda m: setattr(m.points["B"], "x", m.points["B"].x + 1.0))
    assert keeps(doc.model)
    assert doc.undo() and keeps(doc.model) and doc.undo() and keeps(doc.model)
    assert doc.redo() and doc.redo() and keeps(doc.model)
    out = tmp_path / "as.ssj.json"
    doc.save(str(out))
    assert keeps(Model.from_json(str(out)))


def test_ci06_control_a_model_without_unknown_data_converts(tmp_path):
    from structstudio.model.base import convert_dataclass
    from structstudio.units import UnitSystem
    m = small()
    c = m.convert_units("kip in")
    assert c.points["B"].x == pytest.approx(3.0 / 0.0254)
    # what an object carries beside its fields goes with it into other units
    p = m.points["B"]
    p.__dict__["_unknown_fields"] = {"later": 1}
    q = convert_dataclass(p, UnitSystem.parse("kN m"), UnitSystem.parse("kip in"))
    assert q is not p and q.__dict__["_unknown_fields"] == {"later": 1}


# ------------------------------------------------------------------ CW03 (the document)
def test_cw03_a_backup_opens_as_an_unsaved_copy(tmp_path):
    from structstudio.app.document import Document
    doc, path, bak = _three_versions(tmp_path)
    main_before, bak_before = sha(path), sha(bak)
    d = Document()
    d.open(str(bak), as_copy=True, suggested=str(tmp_path / "x.ssj.json"))
    assert d.model.info.name == "Version A" and d.path is None and d.dirty and d.suggested_path.endswith("x.ssj.json")
    with pytest.raises(ValueError):
        d.save()  # (no file of its own: never the backup, never the project)
    d.save(str(tmp_path / "x.ssj.json"))
    assert not d.dirty and d.suggested_path is None
    assert sha(path) == main_before and sha(bak) == bak_before


# ------------------------------------------------------------------ P-B
def _rec(doc, folder):
    from structstudio.app.recovery import RecoveryPoint
    return RecoveryPoint(doc, str(folder))


def _left_behind(folder, rec):
    """As if the program that wrote the point were gone: a process number that is not running."""
    meta = Path(rec.meta_file)
    data = json.loads(meta.read_text(encoding="utf-8"))
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    data["pid"] = dead.pid
    meta.write_text(json.dumps(data), encoding="utf-8")


def test_pb_a_point_holds_the_unsaved_work_and_no_project_file_is_written(tmp_path):
    from structstudio.app import recovery
    doc, path, bak = _three_versions(tmp_path)
    main_before, bak_before = sha(path), sha(bak)
    folder = tmp_path / "rec"
    rec = _rec(doc, folder)
    assert rec.due() and rec.write() and not rec.due()
    assert recovery.found(str(folder)) == []  # (the program that wrote it is running)
    _left_behind(folder, rec)
    found = recovery.found(str(folder))
    assert len(found) == 1
    e = found[0]
    assert e["name"] == "Version C" and e["project"] == str(path) and e["damaged"] == ""
    assert e["counts"]["joints"] == 2 and e["counts"]["frames"] == 1 and len(e["time"]) >= 19
    assert recovery.recover(e).info.name == "Version C"
    assert recovery.suggested_name(e) == str(tmp_path / "regular-recovered.ssj.json")
    assert sha(path) == main_before and sha(bak) == bak_before
    recovery.discard(e)
    assert list(folder.iterdir()) == []


def test_pb_a_new_point_replaces_the_one_before_and_saving_removes_it(tmp_path):
    doc, path, bak = _three_versions(tmp_path)
    folder = tmp_path / "rec"
    rec = _rec(doc, folder)
    assert rec.write()
    doc.edit(lambda m: setattr(m.info, "name", "Version D"))
    assert rec.due() and rec.write()
    files = sorted(p.name for p in folder.iterdir())
    assert len(files) == 2 and files[1].endswith(".meta.json")  # (one model file, one meta file)
    assert Model.from_json(str(folder / files[0])).info.name == "Version D"
    doc.save()
    assert not rec.due()
    rec.clear()
    assert list(folder.iterdir()) == []


@pytest.mark.parametrize("failure", ["disk full", "killed part way"])
def test_pb_a_point_that_cannot_be_written_leaves_the_one_before(tmp_path, failure):
    """The disk is full, or the program dies while the new point is written: the point
    before (Version C) is still whole and is the one offered - never a half-written file."""
    from structstudio.app import recovery
    doc, path, bak = _three_versions(tmp_path)
    folder = tmp_path / "rec"
    rec = _rec(doc, folder)
    assert rec.write()
    good = {p.name: sha(p) for p in folder.iterdir()}
    doc.edit(lambda m: setattr(m.info, "name", "Version D"))
    if failure == "disk full":
        def fsync(fd):
            raise OSError(28, "No space left on device")
        with patch.object(os, "fsync", fsync):
            assert rec.write() is False  # (said, not raised)
        assert "No space left" in rec.error and rec.due()
        assert {p.name: sha(p) for p in folder.iterdir()} == good
        assert rec.write() and rec.error is None  # (room again: written)
        return
    # the model file of the new point half written (a temporary file) when the program dies
    (folder / f".{rec.id}.2.ssj.json.{os.getpid()}.tmp").write_text('{"schema_version": "2.14", "units"', encoding="utf-8")
    (folder / f"{rec.id}.2.ssj.json").write_text('{"schema_version": "2.14", "uni', encoding="utf-8")
    _left_behind(folder, rec)
    found = recovery.found(str(folder))
    assert len(found) == 1 and found[0]["damaged"] == "" and recovery.recover(found[0]).info.name == "Version C"
    recovery.discard(found[0])
    assert list(folder.iterdir()) == []  # (the leftovers of the dead program go with its point)


def test_pb_a_damaged_point_is_said_not_opened(tmp_path):
    from structstudio.app import recovery
    doc, path, bak = _three_versions(tmp_path)
    folder = tmp_path / "rec"
    rec = _rec(doc, folder)
    assert rec.write()
    _left_behind(folder, rec)
    model_file = next(p for p in folder.iterdir() if p.name.endswith(".ssj.json"))
    model_file.write_text(model_file.read_text(encoding="utf-8")[:-40], encoding="utf-8")
    e = recovery.found(str(folder))[0]
    assert e["damaged"] == "the saved copy is incomplete" and "incomplete" in recovery.preview(e)
    with pytest.raises(ModelError) as exc:
        recovery.recover(e)
    assert exc.value.code == "RECOVERY_DAMAGED"
    model_file.unlink()
    assert recovery.found(str(folder))[0]["damaged"] == "the saved copy is missing"


def test_pb_two_windows_and_two_programs_have_points_of_their_own(tmp_path):
    """Two windows of one program and a second program, each with unsaved work on another
    project: three points, none written into another's; after the programs are gone each is
    offered with its own project and work."""
    from structstudio.app import recovery
    from structstudio.app.document import Document
    folder = tmp_path / "rec"
    recs = []
    for tag in ("one", "two"):
        p = tmp_path / f"{tag}.ssj.json"
        small(name=tag).to_json(str(p))
        d = Document()
        d.open(str(p))
        d.edit(lambda m, t=tag: setattr(m.info, "name", f"{t} unsaved"))
        r = _rec(d, folder)
        assert r.write()
        recs.append(r)
    code = textwrap.dedent(f'''
        import os, sys
        sys.path.insert(0, {str(REPO)!r}); sys.path.insert(0, {str(Path(__file__).parent)!r})
        from structstudio.app.document import Document
        from structstudio.app.recovery import RecoveryPoint
        from test_fix60_round2 import small
        p = {str(tmp_path / "three.ssj.json")!r}
        small(name="three").to_json(p)
        d = Document(); d.open(p)
        d.edit(lambda m: setattr(m.info, "name", "three unsaved"))
        assert RecoveryPoint(d, {str(folder)!r}).write()
        os._exit(3)
    ''')
    assert subprocess.run([sys.executable, "-c", code], stderr=subprocess.DEVNULL,
                          env=dict(os.environ, QT_QPA_PLATFORM="offscreen")).returncode == 3
    assert recs[0].id != recs[1].id
    left = recovery.found(str(folder))
    assert [e["name"] for e in left] == ["three unsaved"]  # (the two windows still run)
    for r in recs:
        _left_behind(folder, r)
    left = recovery.found(str(folder))
    assert sorted(e["name"] for e in left) == ["one unsaved", "three unsaved", "two unsaved"]
    for e in left:
        tag = e["name"].split()[0]
        assert e["project"] == str(tmp_path / f"{tag}.ssj.json") and recovery.recover(e).info.name == e["name"]
        assert Model.from_json(e["project"]).info.name == tag  # (the projects: not written)


# ------------------------------------------------------------------ P-E: the equilibrium page
def _soil_beam(released):
    """CA02: a 6 m beam on soil of 4500 kN/m2, 10 kN/m: 60 kN in all, 32.573363 kN at the two
    supports and 27.426637 kN in the soil (two rotations of a Hermite beam, round 1)."""
    sys.path.insert(0, str(Path(__file__).parent))
    from test_fix60_20261212 import base, beam
    m = base()
    f = beam(m, released)
    f.foundation = (0., 4500., 0.)
    m.add_load_pattern("P", "Live")
    m.add_linear_static_case("P")
    m.add_frame_distributed_load("F", "P", 10.)
    m.add_combination("S", {"P": -1.75})
    m.add_combination("E", {"P": 1.0}, type="Envelope")
    return m


@pytest.mark.parametrize("released", [False, True])
def test_pe_loads_supports_and_soil_sum_to_zero_each_counted_once(released):
    """The page of a member on soil: Applied is the load itself (60 kN down, 180 kN m about
    the origin - by hand), the joints' and the soil's reactions are apart, and the three sum
    to zero within the limit shown."""
    import numpy as np
    from structstudio.results.equilibrium import equilibrium, equilibrium_rows
    r = analyze(_soil_beam(released))
    e = equilibrium(r, "P")
    rows = dict(e["rows"])
    assert e["checked"] and e["ok"] and e["axes"] == "global" and e["reference"] == (0.0, 0.0, 0.0)
    assert (e["force_unit"], e["moment_unit"]) == ("kN", "kN·m") or "kN" in e["force_unit"]
    assert rows["Applied"] == pytest.approx([0, 0, -60.0, 0, 180.0, 0], abs=1e-9)
    assert rows["Joint supports"][2] == pytest.approx(32.573363, abs=1e-6)
    assert rows["Distributed supports"][2] == pytest.approx(27.426637, abs=1e-6)
    assert rows["Joint supports"][2] + rows["Distributed supports"][2] == pytest.approx(60.0, abs=1e-9)  # (once each)
    assert np.allclose(rows["Difference"], 0.0, atol=1e-8)
    assert e["limit"][0] == pytest.approx(60e-6, rel=1e-3) and e["limit"][1] == pytest.approx(180e-6, rel=1e-3)
    assert rows["Applied"] == pytest.approx([float(v) for v in -np.asarray(r.base_reaction_envelope("P").max)], abs=1e-8)
    s = dict(equilibrium(r, "S")["rows"])  # (a linear combination: one state, summed)
    assert s["Applied"] == pytest.approx([0, 0, 105.0, 0, -315.0, 0], abs=1e-9) and equilibrium(r, "S")["ok"]
    table = equilibrium_rows(r, "P")
    assert [t["Item"] for t in table] == ["Applied", "Joint supports", "Distributed supports", "Difference", "Limit"]
    assert table[0]["FZ"] == pytest.approx(-60.0)


@pytest.mark.parametrize("fault", ["soil left out", "soil counted twice"])
def test_pe_a_base_total_that_is_wrong_is_flagged(fault):
    """The two faults the page is for (CA02 as it was: the soil's share missing from the base
    reaction; and its opposite, counted with the joints and again apart)."""
    import numpy as np
    from structstudio.results.equilibrium import equilibrium
    r = analyze(_soil_beam(True))
    c = r.cases["P"]
    if fault == "soil left out":
        c.distributed_reaction = None
    else:
        nid = next(iter(c.reactions))
        c.reactions[nid] = c.reactions[nid] + np.array([0, 0, 27.426637e3, 0, 0, 0])
    e = equilibrium(r, "P")
    assert e["checked"] and not e["ok"] and not e["force_ok"]
    assert abs(dict(e["rows"])["Difference"][2]) == pytest.approx(27.426637, abs=1e-5)


def test_pe_results_that_are_not_one_state_are_not_summed():
    """A response spectrum, a time history, a modal case, an envelope / SRSS / absolute /
    range combination - and a linear combination holding one of them: said, not summed."""
    sys.path.insert(0, str(Path(__file__).parent))
    from structstudio.results.equilibrium import equilibrium, equilibrium_rows
    from test_combination_matrix import building
    r = analyze(building())
    for case, word in (("RSX", "spectrum"), ("RSS", "spectrum"), ("TH", "instants"), ("Modal", "modal"),
                       ("Envelope_pos", "envelope"), ("SRSS_pos", "srss"), ("Absolute_pos", "absolute"),
                       ("Range_pos", "range"), ("LinearAdd_rs", "spectrum"), ("LinearAdd_th", "instants"),
                       ("LinearAdd_nestenv", "envelope")):
        e = equilibrium(r, case)
        assert not e["checked"] and word in e["reason"].lower() and e["rows"] == [], (case, e["reason"])
        assert equilibrium_rows(r, case) == [{"Case": case, "Item": "Not checked", "Note": e["reason"]}]
    # the static cases of the same building and their linear combinations: in equilibrium
    for case in ("DL", "LL", "WX", "S_pos", "S_neg", "S_nest", "LinearAdd_pos", "LinearAdd_neg", "LinearAdd_nest"):
        e = equilibrium(r, case)
        assert e["checked"] and e["ok"], (case, e.get("difference"), e.get("limit"))
    # by hand: WX is 40 + 25 kN in X and 15 kN in Y on the joints at x = 0 (two at each level)
    wx = dict(equilibrium(r, "WX")["rows"])["Applied"]
    assert wx[:3] == pytest.approx([130.0, 30.0, 0.0], abs=1e-9)
    # MZ = sum(x Fy - y Fx) + Mz: joints (0,0) and (0,4): -4 x (40 + 25) + 2 x 10
    assert wx[5] == pytest.approx(-4 * 65.0 + 20.0, abs=1e-9)


def test_pe_pdelta_forces_are_judged_moments_are_shown():
    sys.path.insert(0, str(Path(__file__).parent))
    from structstudio.results.equilibrium import equilibrium
    from test_fix60_20261212 import column
    r = analyze(column(300.0, 4, False))
    for case in ("both", "after"):
        e = equilibrium(r, case)
        assert e["checked"] and e["force_ok"] and e["ok"] and e["moment_ok"] is None
        assert any("P-Delta" in n for n in e["notes"])
    both = dict(equilibrium(r, "both")["rows"])
    assert both["Applied"][:3] == pytest.approx([8.0, 0.0, -300.0], abs=1e-9)
    assert abs(both["Difference"][4]) > 1.0  # (P x the sway: the second-order moment, kN m)
    h = equilibrium(r, "H")  # (first order: moments judged too)
    assert h["ok"] and h["moment_ok"] is True


@pytest.mark.parametrize("model_type", ["Membrane", "ShellThick"])
def test_pe_a_membrane_floor_is_not_flagged(model_type):
    """A patch load on a floor that only passes its load to the beams: the forces sum to zero
    in the three directions, Applied = Carried for the panel, nothing is flagged."""
    sys.path.insert(0, str(Path(__file__).parent))
    from structstudio.model.objects import PanelLoad, PanelLoadCase
    from structstudio.results.equilibrium import equilibrium, panel_rows
    from test_recheck_20261203 import membrane_floor
    m = membrane_floor(model_type, n=2)
    m.panel_loads["PL1"] = PanelLoad("PL1", [(0, 1, 0), (.5, 1, 0), (.5, 3, 0), (0, 3, 0)], "shells", None,
                                     [PanelLoadCase("P", 50.0)])
    r = analyze(m)
    e = equilibrium(r, "P")
    assert e["checked"] and e["ok"] and e["force_ok"]
    assert dict(e["rows"])["Applied"][:3] == pytest.approx([0.0, 0.0, -50.0], abs=1e-9)  # (50 kN/m2 on 1 m2)
    rows = panel_rows(r)
    assert rows and all(row["OK"] for row in rows)
    assert sum(row["Applied"] for row in rows) == pytest.approx(sum(row["Carried"] for row in rows)) == pytest.approx(50.0)
    assert any("Load panels" in n for n in e["notes"])


@pytest.mark.parametrize("kind", ["frame", "slab"])
@pytest.mark.parametrize("self_on", [True, False])
@pytest.mark.parametrize("added_on", [True, False])
def test_pe_mass_by_source(kind, self_on, added_on):
    """CA05's models: a column of 1 t/m of its own (6 t) with 2 t/m added (12 t), 4 t at its
    top joint and 2 t from a load; a 3 x 2 m slab with 1.5 t/m2 added (9 t) and 2 t from loads
    at its corners.  Each source in its own row, by frames / areas / joints, following its
    switch; the rows sum to the mass matrix."""
    sys.path.insert(0, str(Path(__file__).parent))
    from structstudio.results.equilibrium import mass_rows, mass_sources
    from test_fix60_20261212 import mass_model
    m, _k, _mass = mass_model(kind, self_on, added_on)
    m.add_modal_case("Modal", max_modes=1)
    r = analyze(m)
    ms = mass_sources(r)
    got = {(row["Source"], row["From"]): row["X"] for row in ms["rows"]}
    want = {("Load Equip x 1", "Joints"): 2.0}
    if kind == "frame":
        if self_on:
            want[("Self mass", "Frames")] = 6.0
        if added_on:
            want[("Additional mass", "Frames")] = 12.0
            want[("Additional mass", "Joints")] = 4.0
    elif added_on:
        want[("Additional mass", "Areas")] = 9.0
    assert set(got) == set(want) and all(got[k] == pytest.approx(v, rel=1e-9) for k, v in want.items()), got
    assert ms["ok"] and ms["sum"][0] == pytest.approx(sum(want.values())) == pytest.approx(ms["assembled"][0])
    assert ms["sum"][1] == pytest.approx(ms["sum"][0]) and ms["sum"][2] == 0.0  # (lateral mass only here)
    assert "s²" in ms["unit"] and ms["switches"]["Element self mass"] is self_on
    assert [row["Source"] for row in mass_rows(r)][-3:] == ["Sum", "Mass matrix", "Difference"]


def test_pe_mass_from_a_load_on_a_member_and_a_mass_matrix_that_differs():
    sys.path.insert(0, str(Path(__file__).parent))
    from structstudio.results.equilibrium import mass_sources
    from test_fix60_20261212 import mass_model
    m, _k, _mass = mass_model("frame", True, True)
    m.add_frame_distributed_load("C", "Equip", 9.80665, direction="Gravity")  # 1 t/m on 6 m
    m.mass_sources["MsSrc1"].load_patterns = {"Equip": 0.5}
    m.add_modal_case("Modal", max_modes=1)
    r = analyze(m)
    ms = mass_sources(r)
    got = {(row["Source"], row["From"]): row["X"] for row in ms["rows"]}
    assert got[("Load Equip x 0.5", "Frames")] == pytest.approx(3.0) and got[("Load Equip x 0.5", "Joints")] == pytest.approx(1.0)
    assert ms["ok"]
    r.engine.asm._M_full = r.engine.asm.mass_full() * 1.01  # (a mass matrix that lost / gained mass)
    bad = mass_sources(r)
    assert not bad["ok"] and abs(bad["difference"][0]) == pytest.approx(0.01 * ms["assembled"][0], rel=1e-6)


def test_pe_the_page_in_the_window(app):
    from structstudio.app.equilibrium_ui import EquilibriumDialog
    r = analyze(_soil_beam(True))
    d = EquilibriumDialog(r)
    assert [d.tabs.tabText(i) for i in range(d.tabs.count())] == ["Forces", "Mass"]
    assert d.verdict.text().startswith("In equilibrium") and d.table.rowCount() == 5
    assert d.table.item(0, 3).text() == "-60" and "about (0, 0, 0)" in d.head.text()
    d.case.setCurrentText("E")
    assert d.verdict.text().startswith("Not checked") and "envelope" in d.verdict.text()
    r.cases["P"].distributed_reaction = None
    d.case.setCurrentText("P")
    assert d.verdict.text().startswith("Not in equilibrium")
    from structstudio.app import menus
    assert any("analyze.equilibrium" in str(item) for _t, items in menus.MENUS for item in items) \
        if hasattr(menus, "MENUS") else True


# ------------------------------------------------------------------ U02 (the rest)
def _many_beams(n):
    """``n`` beams of 4 m with bars, side by side (each a span of its own)."""
    sys.path.insert(0, str(Path(__file__).parent))
    from structstudio.app.document import Document
    from structstudio.model.beam_rebar import write_span
    from structstudio.model.objects import Frame, Point
    from test_beam_rebar import _bars, _span
    from test_rebar_qa import _model
    m = _model(xs=(), cols=())
    for i in range(n):
        m.points[f"A{i}"] = Point(f"A{i}", 0.0, float(i), 3.0, restraints=(True,) * 6)
        m.points[f"Z{i}"] = Point(f"Z{i}", 4.0, float(i), 3.0, restraints=(True,) * 6)
        m.frames[f"B{i}"] = Frame(f"B{i}", f"A{i}", f"Z{i}", "B30x60", story="S1")
    for i in range(n):
        write_span(m, _span(m, f"B{i}"), _bars())
    return Document(m)


def _owners(w):
    return {b[2] for b in w.bars.long} | {b[2] for b in w.bars.tie}


def test_u02_a_group_of_151_waits_and_reads_nothing_from_the_old_picture(app):
    """151 members in the picture (one more than it redraws by itself), B0 deleted: until
    Refresh no bar is read or measured from the picture - B0's least of all - and the line
    that says the picture is old is not the line of the selection."""
    from structstudio.app.rebar_3d_view import AUTO_REFRESH_FRAMES, Rebar3DWindow
    assert AUTO_REFRESH_FRAMES == 150
    doc = _many_beams(151)
    w = Rebar3DWindow(doc, None)
    w.resize(900, 600)
    assert len(w.bars.frames) == 151 and "B0" in _owners(w)
    i_b0 = next(i for i, b in enumerate(w.bars.long) if b[2] == "B0")
    assert "of B0" in w.bar_text("long", i_b0) and w.stale_label.isHidden()
    doc.edit(lambda m: m.frames.pop("B0"))
    app.processEvents()
    assert w._stale and "B0" in _owners(w)  # (the picture still holds B0's bars ...)
    said = w.info.text()
    assert all(w.pick_at(x, y) == "" for x in range(100, 900, 200) for y in range(100, 600, 100))
    assert w.info.text() == said and "of B0" not in said  # (... and a click reads none of them)
    assert w.stale_label is not w.info and not w.stale_label.isHidden()
    w.info.setText("anything else said meanwhile")
    assert not w.stale_label.isHidden() and w.stale_label.text()  # (its own line: still there)
    w.refresh()
    assert not w._stale and w.stale_label.isHidden() and len(w.bars.frames) == 150 and "B0" not in _owners(w)
    w.close()


def test_u02_at_150_the_picture_follows_by_itself_and_undo_redo(app):
    """The seam: 150 members follow a change by themselves, 151 wait.  After the delete and
    Refresh (150 shown) Undo brings B0 back into the picture by itself; Redo deletes it from a
    picture of 151 - which waits again and reads nothing meanwhile."""
    from structstudio.app.rebar_3d_view import Rebar3DWindow
    doc = _many_beams(151)
    w = Rebar3DWindow(doc, None)
    doc.edit(lambda m: m.frames.pop("B0"))
    app.processEvents()
    w.refresh()
    assert len(w.bars.frames) == 150
    assert doc.undo()
    assert w.pick_at(450, 300) == ""  # (before the picture has followed)
    app.processEvents()
    assert not w._stale and len(w.bars.frames) == 151 and "B0" in _owners(w) and w.stale_label.isHidden()
    assert doc.redo()
    app.processEvents()
    assert w._stale and not w.stale_label.isHidden() and len(w.bars.frames) == 151
    assert all(w.pick_at(x, y) == "" for x in range(100, 900, 200) for y in range(100, 600, 100))
    assert "of B" not in w.info.text()
    w.refresh()
    assert len(w.bars.frames) == 150 and "B0" not in _owners(w)
    doc.edit(lambda m: m.frames.pop("B1"))  # 150 shown: follows by itself
    app.processEvents()
    assert not w._stale and len(w.bars.frames) == 149 and "B1" not in _owners(w) and w.refresh_btn.isHidden()
    w.close()


def test_u02_another_file_opened_leaves_nothing_to_read(app, tmp_path):
    from structstudio.app.rebar_3d_view import Rebar3DWindow
    other = tmp_path / "other.ssj.json"
    small(name="other").to_json(str(other))
    doc = _many_beams(151)
    w = Rebar3DWindow(doc, None)
    closed, close = [], w.close
    w.close = lambda: (closed.append(True), close())[1]
    doc.edit(lambda m: m.frames.pop("B0"))
    app.processEvents()
    assert w._stale and not closed
    doc.open(str(other))  # (the window closes; it is freed once the events run)
    assert closed and not w.bars.long and not w.bars.tie and not w._stale
    assert w.pick_at(450, 300) == ""
    app.processEvents()
