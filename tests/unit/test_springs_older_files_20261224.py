"""24 Dec 2026 (Codex, P2-03): files of every earlier version that saved springs, opened by this one.  tests/data/springs_old was
written by those versions themselves (schemas 2.2 to 2.22, one commit each), and answers.json holds the displacements they
worked out - so what the springs did then is what is compared, not what this version thinks they did.  Synthetic models."""
import json
import os

import pytest

from structstudio import analyze
from structstudio.app.document import Document
from structstudio.model import Model
from structstudio.model.base import to_dict
from structstudio.model.springs import AreaSpringProperty, PointSpringProperty, own_values, own_values_to_properties

HERE = os.path.join(os.path.dirname(__file__), "..", "data", "springs_old")
ANSWERS = json.load(open(os.path.join(HERE, "answers.json"), encoding="utf-8"))
DOFS = ("UX", "UY", "UZ", "RX", "RY", "RZ")


def _file(schema):
    return os.path.join(HERE, f"springs-schema-{schema}.ssj.json")


def _opened(path):
    doc = Document(Model("x", "kN m"))
    doc.open(str(path), gather_springs=True)
    return doc


def _same(res, answer, rel=1e-6):
    for n, u in answer.items():
        top = max(abs(v) for v in u) or 1.0
        assert [float(v) for v in res.joint_displacement(n, "P")] == pytest.approx(u, rel=rel, abs=1e-9 * top), n


def _springs(m):
    return ({n: p.spring_property for n, p in m.points.items()}, {n: a.spring_property for n, a in m.areas.items()},
            to_dict(m.point_spring_properties), to_dict(m.area_spring_properties))


@pytest.mark.parametrize("schema", list(ANSWERS))
def test_an_older_file_keeps_what_its_springs_did(schema, tmp_path):
    """Opened, saved, opened again, three times over: one property for each different set of values, never a second one; the
    displacements are those the older version worked out."""
    with open(_file(schema), encoding="utf-8") as f:
        assert json.load(f)["schema_version"] == schema
    before = open(_file(schema), "rb").read()
    doc = _opened(_file(schema))
    m = doc.model
    assert not [n for n, p in m.points.items() if own_values("point", p)] and not own_values("area", m.areas["SL"])
    assert {p.stiffness + p.rotational for p in m.point_spring_properties.values()} == {
        (100.0, 200.0, 500.0, 40.0, 50.0, 60.0), (300.0, 300.0, 900.0, 1000.0, 1000.0, 1000.0), (0.0, 0.0, 250.0, 0.0, 0.0, 0.0),
        (10.0, 10.0, 0.0, 0.0, 0.0, 0.0)} and len(m.point_spring_properties) == 4
    assert [p.stiffness for p in m.area_spring_properties.values()] == [(0.0, 0.0, 12000.0)]
    assert m.points["A"].spring_property == m.points["B"].spring_property != m.points["H"].spring_property
    _same(analyze(m), ANSWERS[schema])
    was, path = _springs(m), None
    for k in range(3):
        path = tmp_path / f"again{k}.ssj.json"
        doc.save(str(path))
        doc = _opened(path)
        assert _springs(doc.model) == was and doc.springs_moved == []
    _same(analyze(doc.model), ANSWERS[schema])
    assert open(_file(schema), "rb").read() == before  # (the file it came from: not written)


def test_every_schema_with_springs_is_here():
    from structstudio.model.model import SCHEMA_VERSION
    assert list(ANSWERS) == [f"2.{k}" for k in range(2, 23)] and SCHEMA_VERSION == "2.23"


@pytest.mark.parametrize("schema", ["2.2", "2.21"])
@pytest.mark.parametrize("units", ["kip in", "tonf m"])
def test_units_changed_before_and_after_opening(schema, units, tmp_path):
    """The file converted first and its springs gathered after, or the other way round: the same stiffness, the same answer."""
    a = Model.from_json(_file(schema))
    a.convert_units(units)
    own_values_to_properties(a)
    b = _opened(_file(schema)).model
    b.convert_units(units)
    pa, pb = (sorted(p.stiffness + p.rotational for p in m.point_spring_properties.values()) for m in (a, b))
    for x, y in zip(pa, pb):
        assert x == pytest.approx(y, rel=1e-9)
    ra, rb = analyze(a), analyze(b)
    for n in a.points:
        assert ra.joint_displacement(n, "P") == pytest.approx(rb.joint_displacement(n, "P"), rel=1e-7, abs=1e-12)


def test_names_already_there_and_values_beside_a_property(tmp_path):
    """PS1, PS2 and AS1 defined already (AS1 one-way): theirs are not touched; a joint with a property and values of its own has
    one property that is both; beside a one-way area spring the value stays, with the reason."""
    m = Model.from_json(_file("2.21"))
    m.point_spring_properties["PS1"] = PointSpringProperty("PS1", (1.0, 2.0, 3.0))
    m.point_spring_properties["PS2"] = PointSpringProperty("PS2", (0.0, 0.0, 70.0), color="#123456")
    m.area_spring_properties["AS1"] = AreaSpringProperty("AS1", (0.0, 0.0, 500.0), nonlinear3="Compression Only")
    m.points["I"].spring_property, m.areas["SL"].spring_property = "PS2", "AS1"
    before = analyze(m)
    path = tmp_path / "mixed.ssj.json"
    m.to_json(str(path))
    doc = _opened(path)
    q = doc.model
    assert q.point_spring_properties["PS1"].stiffness == (1.0, 2.0, 3.0) and q.point_spring_properties["PS2"].stiffness == (0.0, 0.0, 70.0)
    new = q.points["I"].spring_property
    assert new not in ("PS1", "PS2") and q.point_spring_properties[new].stiffness == (0.0, 0.0, 320.0)
    assert q.areas["SL"].spring_property == "AS1" and q.areas["SL"].spring == 12000.0
    left = [r for r in doc.springs_moved if r["property"] is None]
    assert [(r["objects"], r["values"], r["was"]) for r in left] == [(["SL"], (12000.0,), "AS1")] and "one-way" in left[0]["why"]
    moved = next(r for r in doc.springs_moved if r["property"] == new)
    assert moved["was"] == "PS2" and moved["values"] == (0.0, 0.0, 250.0, 0.0, 0.0, 0.0)  # (as it was given)
    after = analyze(q)
    for n in q.points:
        assert after.joint_displacement(n, "P") == pytest.approx(before.joint_displacement(n, "P"), rel=1e-9, abs=1e-12)
    doc.save(str(tmp_path / "2.ssj.json"))
    again = _opened(tmp_path / "2.ssj.json")
    assert list(again.model.point_spring_properties) == list(q.point_spring_properties)  # (what stays makes nothing new)


def test_turned_joints_and_frames_of_an_import_stay_and_say_why():
    m = Model.from_json(_file("2.21"))
    m.points["A"].local_axes = (30.0, 0.0, 0.0)  # (100 and 200 along turned axes: no global property says that)
    m.points["H"].local_axes = (30.0, 0.0, 0.0)  # (300, 300, 900: not alike in every direction)
    m.frames["HI"].foundation = (0.0, 40.0, 0.0)
    before = analyze(m)
    res = own_values_to_properties(m)
    why = {n: r["why"] for r in res["rows"] for n in r["objects"] if r["why"]}
    assert set(why) == {"A", "H", "HI"} and "turned axes" in why["A"] and "own stiffness" in why["HI"]
    assert m.points["A"].springs == (100.0, 200.0, 500.0) and m.frames["HI"].foundation == (0.0, 40.0, 0.0)
    after = analyze(m)
    for n in m.points:
        assert after.joint_displacement(n, "P") == pytest.approx(before.joint_displacement(n, "P"), rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("kinds, moved", [(100, True), (101, False)])
def test_a_hundred_kinds_become_properties_a_hundred_and_one_stay(kinds, moved):
    m = Model("many", "kN m")
    for k in range(kinds):
        m.add_point(k, 0, 0, name=f"Q{k}").springs = (0.0, 0.0, 1.0 + k)
    res = own_values_to_properties(m)
    assert len(m.point_spring_properties) == (kinds if moved else 0)
    assert all(bool(p.spring_property) == moved and bool(own_values("point", p)) != moved for p in m.points.values())
    assert moved or {r["why"] for r in res["rows"]} == {"101 different values, more than 100"}


def test_undo_and_redo_after_opening_an_older_file():
    doc = _opened(_file("2.10"))
    name = doc.model.points["H"].spring_property

    def stiffer(m):
        m.point_spring_properties[name].stiffness = (300.0, 300.0, 1800.0)
    doc.edit(stiffer)
    soft, stiff = ANSWERS["2.10"], analyze(doc.model)
    doc.undo()
    assert doc.model.point_spring_properties[name].stiffness == (300.0, 300.0, 900.0)
    _same(analyze(doc.model), soft)
    doc.redo()
    assert analyze(doc.model).joint_displacement("I", "P") == pytest.approx(stiff.joint_displacement("I", "P"), rel=1e-12)
    assert len(doc.springs_moved) == 5  # (what was moved can still be looked at)
    other = Document(Model("n", "kN m"))
    doc.set_new(other.model)
    assert doc.springs_moved == []


def test_the_message_of_an_older_file():
    doc = Document(Model("x", "kN m"))
    said = []
    doc.note = lambda text, level="info": said.append(text)
    doc.open(_file("2.5"), gather_springs=True)
    text = " ".join(said)
    assert "PS1 (2 joints)" in text and "Moved Values" in text and "AS1 (1 shell)" in text
