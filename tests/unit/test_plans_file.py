"""Recovery point ownership and provenance of support files, including interrupted saves."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import zipfile

import pytest

from structstudio import Model
from structstudio.app import recovery
from structstudio.model.references import CadReference
from structstudio import provenance, support


def point(folder):
    doc = SimpleNamespace(model=Model("unsaved"), path=None)
    rec = recovery.RecoveryPoint(doc, str(folder))
    assert rec.write()
    meta = Path(rec.meta_file)
    payload = json.loads(meta.read_text(encoding="utf-8"))
    payload["host"] = "other-host"
    meta.write_text(json.dumps(payload), encoding="utf-8")
    return meta, Path(rec._file)


def test_pb_a_model_sidecar_in_the_same_folder_is_not_a_recovery_point(tmp_path):
    foreign = tmp_path / "survey.csv.meta.json"
    foreign.write_text('{"file": {"name":"survey.csv"}}', encoding="utf-8")
    assert recovery.found(str(tmp_path)) == []


def test_pb_a_changed_selection_cannot_discard_the_newer_copy(tmp_path):
    meta, first = point(tmp_path)
    previous, = recovery.found(str(tmp_path))
    data = json.loads(meta.read_text(encoding="utf-8"))
    fresh = first.with_name(first.name.replace(".1.ssj.json", ".2.ssj.json"))
    fresh.write_bytes(Model("newer").to_json().encode("utf-8"))
    data.update(file=fresh.name, sha256=hashlib.sha256(fresh.read_bytes()).hexdigest())
    meta.write_text(json.dumps(data), encoding="utf-8")
    assert recovery.discard(previous) is False
    current, = recovery.found(str(tmp_path))
    assert recovery.recover(current).info.name == "newer"


@pytest.mark.parametrize("damage", ["different-copy", "bad-id", "bad-counts"])
def test_pb_damaged_index_cannot_remove_another_documents_files(tmp_path, damage):
    meta, own = point(tmp_path)
    other, other_model = point(tmp_path)
    before = other.read_bytes(), other_model.read_bytes()
    data = json.loads(meta.read_text(encoding="utf8"))
    if damage == "different-copy":
        data["file"] = other_model.name
    if damage == "bad-id":
        data["id"] = "*"
    if damage == "bad-counts":
        data["counts"] = "not a summary"
    meta.write_text(json.dumps(data), encoding="utf-8")
    old = next(x for x in recovery.found(str(tmp_path)) if x["meta_path"] == str(meta))
    assert old["damaged"] and recovery.preview(old)
    recovery.discard(old)
    assert (other.read_bytes(), other_model.read_bytes()) == before


def test_pb_only_point_files_owned_by_the_document_are_cleaned(tmp_path):
    meta, model = point(tmp_path)
    entry, = recovery.found(str(tmp_path))
    unrelated = tmp_path / (entry["id"] + ".notes.txt")
    unrelated.write_text("keep", encoding="utf-8")
    recovery.discard(entry)
    assert not meta.exists() and not model.exists()
    assert unrelated.read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize("where", ["model", "index"])
def test_pb_process_exit_immediately_before_publish_preserves_last_checkpoint(tmp_path, where):
    # Kill only the isolated test process, after the temp file has reached disk.
    child = """
import os, sys
from types import SimpleNamespace
from structstudio import Model
from structstudio.app import recovery
folder, where = sys.argv[1:]
doc = SimpleNamespace(model=Model("first"), path=None)
point = recovery.RecoveryPoint(doc, folder)
assert point.write()
doc.model = Model("second")
rename = os.replace
def stop(temp, dest):
    if str(dest).endswith(".meta.json" if where == "index" else ".ssj.json"):
        os._exit(77)
    return rename(temp, dest)
os.replace = stop
point.write()
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).parents[2]) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    result = subprocess.run([sys.executable, "-B", "-c", child, str(tmp_path), where], env=env, timeout=120)
    assert result.returncode == 77
    entry, = recovery.found(str(tmp_path))
    assert recovery.recover(entry).info.name == "first"
    recovery.discard(entry)
    assert not list(tmp_path.iterdir())


def test_pn_support_cleans_repeated_identifiers_in_messages_notes_and_warnings(tmp_path):
    m = Model("PrivateBuilding")
    m.info.company = "ProjectPartner"
    m.info.owner = "OwnerIdentity"
    m.references["floor"] = CadReference(name="floor", path=r"F:\ProjectPartner\privateplan.dxf")
    text = "PrivateBuilding ProjectPartner OwnerIdentity F:/ProjectPartner/privateplan.dxf"
    results = SimpleNamespace(case_names=[], issues=[SimpleNamespace(text=lambda: text)])
    log = tmp_path / "log.txt"
    log.write_text(text, encoding="utf-8")
    output = tmp_path / "support.zip"
    support.write_bundle(str(output), m, results, log_path=str(log), note=text, checks=[])
    with zipfile.ZipFile(output) as z:
        for name in z.namelist():
            body = z.read(name).decode("utf-8")
            assert all(word not in body for word in ("PrivateBuilding", "ProjectPartner", "OwnerIdentity",
                                                      "privateplan.dxf")), (name, body)
    assert m.info.name == "PrivateBuilding" and m.info.company == "ProjectPartner"
    assert m.references["floor"].path == r"F:\ProjectPartner\privateplan.dxf"


def test_pn_unique_staging_preserves_a_preexisting_sibling(tmp_path):
    output = tmp_path / "support.zip"
    unrelated = Path(f"{output}.{os.getpid()}.tmp")
    unrelated.write_text("other work", encoding="utf8")
    support.write_bundle(str(output), Model("small"), checks=[])
    assert zipfile.is_zipfile(output) and unrelated.read_text(encoding="utf8") == "other work"


@pytest.mark.parametrize("case", ["", "P", "S"])
def test_pn_result_exports_include_solver_case_warnings(case):
    m = Model("small")
    cases = {x: SimpleNamespace(warnings=[f"issue in {x}"]) for x in ("P", "Q")}
    for key in ("P","Q"):
        m.add_load_pattern(key, "Live")
        m.add_linear_static_case(key)
    m.add_combination("S", {"P": 1, "Q": 2})
    results = SimpleNamespace(case_names=["P", "Q"], cases=cases, issues=[])
    out = provenance.provenance(m, results, case=case)
    assert "P: issue in P" in out["results"]["warnings"]
    if case != "P":
        assert "Q: issue in Q" in out["results"]["warnings"]
