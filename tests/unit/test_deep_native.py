"""Regression controls for independent model reads and lossless exports."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, local

import json
import pytest

from structstudio import Model
from structstudio.model import ModelError
from structstudio.model import model as codec


def compact_model():
    m = Model("compact", "kN m")
    m.add_point(0, 0, 0, name="A")
    return json.loads(m.to_json())


@pytest.mark.parametrize("where", ["defaults.Point", "defaults.Other", "info", "options", "units"])
def test_nx01_metadata_preserved_but_unsafe_use_blocked(where):
    data = compact_model()
    obj = data
    for part in where.split("."):
        obj = obj.setdefault(part, {})
    value = {"k": 12.5, "flags": [True, None]}
    obj["future_option"] = value
    m = Model.from_dict(data)
    for compact in [False, True]:
        saved = json.loads(m.to_json(compact=compact))
        dest = saved
        for part in where.split("."):
            dest = dest[part]
        assert dest["future_option"] == value
        duplicate = Model.from_dict(saved)
        assert any(e.code == "UNKNOWN_DATA" for e in duplicate.validate())
        with pytest.raises(ModelError) as caught:
            duplicate.convert_units("N mm")
        assert caught.value.code == "UNKNOWN_DATA"


def test_nx02_same_unit_copy_is_detached():
    m = Model.from_dict(compact_model())
    m.add_material("M", E=10.)
    m.add_load_pattern("Q", "Other", self_weight_multiplier=0)
    m.add_linear_static_case("Q", {"Q": 1.})
    old = m.to_json()
    fresh = m.convert_units(m.units)
    fresh.points["A"].x += 4
    fresh.materials["M"].E = 20.
    fresh.load_cases["Q"].loads["Q"] = 2.
    assert m.to_json() == old


def test_nx03_read_context_is_local_even_when_reads_overlap(monkeypatch):
    sync, state = Barrier(2), local()
    original = codec._from_dict

    def together(d, *args, **kw):
        if isinstance(d, dict) and d.get("_type") == "Point" and not getattr(state, "already", False):
            state.already = True
            sync.wait(10)
        return original(d, *args, **kw)

    monkeypatch.setattr(codec, "_from_dict", together)

    def read(flag):
        data = compact_model()
        data["defaults"]["Point"]["restraints"] = [flag] * 6
        data["points"]["A"]["extra" + str(flag)] = flag
        m = Model.from_dict(data)
        return tuple(m.points["A"].restraints), m.unknown_fields

    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(read, [False, True])) == [
            ((flag,) * 6, ["points.A.extra" + str(flag)]) for flag in (False, True)]


def test_out01_spreadsheet_exports_literal_labels(tmp_path):
    from structstudio.app.panels import export_rows
    openpyxl = pytest.importorskip("openpyxl")
    path = tmp_path / "labels.xlsx"
    export_rows([{"=label": "=1+2", "Load": -3.0}, {"=label": "0012", "Load": 1}], str(path))
    wb = openpyxl.load_workbook(path)
    try:
        assert wb.active["A1"].data_type == wb.active["A2"].data_type == "s"
        assert wb.active["A2"].value == "=1+2"
        assert wb.active["A3"].value == "0012"
        assert wb.active["B2"].data_type == "n" and wb.active["B2"].value == -3
    finally:
        wb.close()


@pytest.mark.parametrize("ext", ["csv", "xlsx"])
def test_out02_incomplete_export_does_not_replace_an_existing_table(tmp_path, ext):
    from structstudio.app.panels import export_rows

    def fail():
        yield {"X": 2}
        raise RuntimeError("interrupted")

    path = tmp_path / ("table." + ext)
    path.write_bytes(b"old content")
    with pytest.raises(RuntimeError, match="interrupted"):
        export_rows(fail(), str(path), cols=["X"])
    assert path.read_bytes() == b"old content"
    assert list(tmp_path.iterdir()) == [path]


def test_out02_csv_and_metadata_survive_locked_destination(tmp_path, monkeypatch):
    from structstudio.app.panels import export_rows
    import os
    path = tmp_path / "x.csv"
    export_rows([{"A": 4}], path, info={"project": "old"})
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    replace = os.replace

    def locked(src, dst):
        if str(dst) == str(path):
            raise PermissionError("locked")
        replace(src, dst)

    monkeypatch.setattr(os, "replace", locked)
    with pytest.raises(PermissionError):
        export_rows([{"A": 7}], path, info={"project": "new"})
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}


@pytest.mark.parametrize("parent", ["", "points.A", "info", "display_units", "options", "units"])
def test_nx01_opaque_values_are_not_compacted_as_model_objects(parent):
    raw = compact_model()
    dest = raw
    for part in parent.split(".") if parent else ():
        dest = dest[part]
    obj = {"_type": "Point", "restraints": [False] * 6, "x": 7}
    dest["extension"] = obj
    m = Model.from_dict(raw)
    assert "UNKNOWN_DATA" in [e.code for e in m.validate()]
    saved = json.loads(m.to_json())
    for part in parent.split(".") if parent else ():
        saved = saved[part]
    assert saved["extension"] == obj
