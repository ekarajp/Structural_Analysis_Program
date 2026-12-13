"""Drawing placement has its own undo history, independent of model edits."""
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
from structstudio.app.document import Document
from structstudio.app.recovery import RecoveryPoint
from structstudio.model import Model
from structstudio.model.references import CadReference


def _drawing():
    doc = Document()
    doc.model.references["Plan"] = CadReference("Plan")
    return doc


def _move(doc, x):
    assert doc.edit_placement(lambda m: setattr(m.references["Plan"], "origin", (x, 0.0)))


def test_cw01_import_token_expires_after_cad_placement_and_undo():
    from structstudio.app.mainwindow import MainWindow
    doc = _drawing()
    win = SimpleNamespace(doc=doc)
    before = MainWindow._doc_key(win)
    _move(doc, 5.0)
    moved = MainWindow._doc_key(win)
    assert moved != before
    doc.undo()
    assert MainWindow._doc_key(win) not in (before, moved)


def test_ff01_recovery_tracks_each_placement_and_undo_redo(tmp_path):
    doc = _drawing()
    rec = RecoveryPoint(doc, str(tmp_path))
    for action, x in [(lambda: _move(doc, 5.), 5.), (lambda: _move(doc, 10.), 10.),
                      (doc.undo, 5.), (doc.redo, 10.)]:
        action()
        assert rec.due() and rec.write() and not rec.due()
        saved = Model.from_json(rec._file)
        assert tuple(saved.references["Plan"].origin) == (x, 0.)


def test_ff04_recovery_directory_failure_keeps_previous_point(tmp_path):
    doc = _drawing()
    _move(doc, 5.)
    rec = RecoveryPoint(doc, str(tmp_path))
    assert rec.write()
    previous = Path(rec._file)
    original = previous.read_bytes()
    _move(doc, 10.)
    rec.folder = str(previous / "invalid")
    assert not rec.write() and rec.error and rec.due()
    assert previous.read_bytes() == original


def test_ff02_recovered_copy_uses_the_project_drawing(tmp_path):
    from structstudio.app.cadref import linked_path
    orig = tmp_path / "original.dxf"
    project = tmp_path / "moved"
    project.mkdir()
    local = project / "plan.dxf"
    orig.write_text("original", encoding="utf8")
    local.write_text("local", encoding="utf8")
    doc = _drawing()
    ref = doc.model.references["Plan"]
    ref.path, ref.rel_path = str(orig), "plan.dxf"
    doc.path = str(project / "job.ssj.json")
    rec = RecoveryPoint(doc, str(tmp_path / "recovery"))
    assert rec.write()
    copy = Document()
    copy.open(rec._file, as_copy=True, suggested=str(project / "copy.ssj.json"))
    assert copy.path is None
    assert Path(linked_path(copy.model.references["Plan"], copy.path)) == local


@pytest.mark.parametrize("overlap", [True, False])
def test_ff03_reader_does_not_overwrite_a_concurrent_save(tmp_path, overlap):
    import os
    from unittest.mock import patch
    from structstudio.model import ModelError
    path = tmp_path / "project.ssj.json"
    doc = Document()
    doc.model.info.name = "A"
    doc.save(str(path))
    before = path.stat()
    reader = Document()
    load = Model.from_json

    def concurrent(*args, **kw):
        result = load(*args, **kw)
        doc.edit(lambda m: setattr(m.info, "name", "B"))
        doc.save()
        return result

    if overlap:
        with patch.object(Model, "from_json", side_effect=concurrent):
            reader.open(str(path))
    else:
        reader.open(str(path))
        concurrent(str(path))
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        assert path.stat().st_size == before.st_size
    reader.edit(lambda m: setattr(m.info, "name", "C"))
    with pytest.raises(ModelError) as caught:
        reader.save()
    assert caught.value.code == "FILE_CHANGED" and reader.dirty
    assert load(str(path)).info.name == "B"


def test_ff05_recovery_rechecks_bytes_after_listing(tmp_path):
    import json
    from structstudio.model import ModelError
    from structstudio.app.recovery import recover
    doc = _drawing()
    point = RecoveryPoint(doc, str(tmp_path))
    assert point.write()
    entry = json.loads(Path(point.meta_file).read_text(encoding="utf8"))
    entry.update(path=point._file, damaged="")
    doc.model.info.name = "substituted"
    doc.model.to_json(point._file)
    with pytest.raises(ModelError) as caught:
        recover(entry)
    assert caught.value.code == "RECOVERY_DAMAGED"
    target = Document()
    old = target.model
    with pytest.raises(ModelError) as caught:
        target.open(point._file, as_copy=True, recovery_entry=entry)
    assert caught.value.code == "RECOVERY_DAMAGED" and target.model is old


def test_ff02_recovered_save_as_ignores_same_named_unrelated_drawing(tmp_path):
    import json
    from structstudio.app.cadref import linked_path
    home, other = tmp_path / "home", tmp_path / "other"
    for folder, content in [(home, "14 m"), (other, "4 m")]:
        folder.mkdir()
        (folder / "plan.dxf").write_text(content, encoding="utf8")
    doc = _drawing()
    doc.model.references["Plan"].rel_path = "plan.dxf"
    doc.path = str(home / "job.ssj.json")
    rec = RecoveryPoint(doc, str(tmp_path / "recovery"))
    assert rec.write()
    entry = json.loads(Path(rec.meta_file).read_text(encoding="utf8"))
    entry.update(path=rec._file, damaged="")
    copy = Document()
    copy.open(rec._file, as_copy=True, recovery_entry=entry)
    copy.save(str(other / "copy.ssj.json"))
    reopened = Document()
    reopened.open(copy.path)
    assert Path(linked_path(reopened.model.references["Plan"], reopened.path)) == home / "plan.dxf"


def test_ff03_unverifiable_last_save_keeps_conflict_guard(tmp_path):
    from unittest.mock import patch
    from structstudio.model import ModelError
    doc = Document()
    path = str(tmp_path / "job.ssj.json")
    # Both the initial (absent) file and the file just written have no readable stamp.
    with patch("structstudio.app.document._stamp", return_value=None):
        doc.save(path)
    writer = Document()
    writer.open(path)
    writer.edit(lambda m: setattr(m.info, "name", "newer"))
    writer.save()
    doc.edit(lambda m: setattr(m.info, "name", "older"))
    with pytest.raises(ModelError) as caught:
        doc.save()
    assert caught.value.code == "FILE_CHANGED" and doc.dirty
    assert Model.from_json(path).info.name == "newer"
