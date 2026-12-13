"""Reinforcement schedules are part of a frame's definition graph."""
import math

import pytest

from test_reinforcement import _frame_model, BeamZone, BarLayer, BeamReinforcement, ColumnReinforcement
from structstudio import Model
from structstudio.app import commands as c
from structstudio.app.document import Document
from structstudio.model import ModelError


def marked(n):
    m = _frame_model()
    zone = BeamZone(top=BarLayer(n, "DB20"), bottom=BarLayer(2, "DB16"),
                    stirrup_size="RB9", stirrup_spacing=.15)
    m.design.beam_reinforcement["B1"] = BeamReinforcement("B1", "SD40", "SR24", .03, {"end": zone})
    m.design.column_reinforcement["C1"] = ColumnReinforcement(
        "C1", "SD40", "SR24", .04, "DB20", n, n, tie_size="RB9", tie_spacing=.15)
    m.frames["B0"].reinforcement = "B1"
    m.frames["C0"].reinforcement = "C1"
    return m


def get_mark(model, name):
    frame = model.frames[name]
    marks = (model.design.beam_reinforcement if frame.type == "Beam"
             else model.design.column_reinforcement)
    return marks[frame.reinforcement]


def put(doc, src, name, assigns, decision=None):
    if assigns:
        c.paste_assigns(doc, c.copy_assigns(src, "frame", name), [name], on_conflict=decision)
        return name
    clip = c.copy_objects(src, [name], [], [])
    return c.paste_objects(doc, clip, 0., 8., 0., on_conflict=decision)[0][0]


@pytest.mark.parametrize("units", ["kN m", "N mm", "kip in"])
@pytest.mark.parametrize("assigns", [True, False])
@pytest.mark.parametrize("name", ["B0", "C0"])
def test_reinforcement_schedules_require_a_choice_and_keep_bar_counts(tmp_path, units, assigns, name):
    src, dst = marked(4).convert_units(units), marked(2)
    if assigns:
        dst.frames[name].reinforcement = None
    doc = Document(dst)
    before = dst.to_json()
    with pytest.raises(ModelError) as ex:
        put(doc, src, name, assigns)
    assert ex.value.code == "DEFINITION_CONFLICT"
    assert doc.model.to_json() == before and not doc.dirty and not doc.undo()
    f = put(doc, src, name, assigns, "rename")
    path = str(tmp_path / "เหล็กข้ามโครงการ.ssj.json")
    doc.save(path)
    for m in (doc.model, Model.from_json(path)):
        mark = get_mark(m, f)
        assert mark.name == m.frames[f].reinforcement
        if name == "B0":
            assert mark.zones["end"].top.count == 4 and mark.cover == pytest.approx(.03)
            assert mark.zones["end"].stirrup_spacing == pytest.approx(.15)
            assert m.design.beam_reinforcement["B1"].zones["end"].top.count == 2
        else:
            assert mark.bar_count() == 12 and mark.cover == pytest.approx(.04)
            assert mark.tie_spacing == pytest.approx(.15)
            assert m.design.column_reinforcement["C1"].bar_count() == 4
        assert not m.validate()
    assert doc.undo() and doc.model.to_json() == before and doc.redo()
    assert get_mark(doc.model, f).name == mark.name
    other = Document(marked(2))
    use = get_mark(other.model, put(other, src, name, assigns, "existing"))
    assert (use.zones["end"].top.count if name == "B0" else use.bar_count()) == (2 if name == "B0" else 4)


@pytest.mark.parametrize("assigns", [True, False])
@pytest.mark.parametrize("name", ["B0", "C0"])
def test_mark_alone_carries_its_sizes_and_steel_into_a_new_project(assigns, name):
    src = marked(4)
    dst = _frame_model()
    dst.rebar_sizes.clear()
    for mat in ("SD40", "SR24"):
        del dst.materials[mat]
    doc = Document(dst)
    f = put(doc, src, name, assigns)
    m = doc.model
    mark = get_mark(m, f)
    assert m.materials[mark.long_material].fy == src.materials["SD40"].fy
    assert m.rebar_sizes["DB20"].diameter == src.rebar_sizes["DB20"].diameter
    assert "RB9" in m.rebar_sizes and not m.validate()
    assert doc.undo() and not doc.model.rebar_sizes and not doc.model.design.beam_reinforcement
    assert not doc.model.design.column_reinforcement and "SD40" not in doc.model.materials


@pytest.mark.parametrize("assigns", [True, False])
def test_equal_schedule_follows_renamed_sizes_steel_and_section_key(assigns):
    src, dst = marked(4), marked(4)
    section = src.frames["B0"].section
    for m in (src, dst):
        zones = m.design.beam_reinforcement["B1"].zones
        zones["end|" + section] = zones.pop("end")
    dst.frame_sections[section].t3 *= 1.1
    dst.materials["SD40"].fy *= .5
    dst.rebar_sizes["DB20"].diameter = .012
    dst.rebar_sizes["DB20"].area = math.pi * .012**2 / 4
    doc = Document(dst)
    f = put(doc, src, "B0", assigns, "rename")
    m = doc.model
    mark = get_mark(m, f)
    assert mark.name != "B1"
    assert m.frames[f].section != section and m.materials[mark.long_material].fy == src.materials["SD40"].fy
    size = mark.zones["end|" + m.frames[f].section].top.size
    assert m.rebar_sizes[size].diameter == .020 and m.rebar_sizes["DB20"].diameter == .012


def test_cannot_assign_a_beam_schedule_to_a_column():
    doc = Document(marked(2))
    before = doc.model.to_json()
    with pytest.raises(ModelError) as ex:
        c.paste_assigns(doc, c.copy_assigns(marked(4), "frame", "B0"), ["C0"], on_conflict="rename")
    assert ex.value.code == "REBAR_MARK_KIND"
    assert doc.model.to_json() == before and not doc.dirty


@pytest.mark.parametrize("missing", ["mark", "material", "size"])
def test_an_incomplete_mark_is_not_silently_repaired_by_the_destination(missing):
    src = marked(4)
    if missing == "mark":
        del src.design.beam_reinforcement["B1"]
    elif missing == "material":
        del src.materials["SD40"]
    else:
        del src.rebar_sizes["DB20"]
    for copy in (lambda: c.copy_objects(src, ["B0"], [], []), lambda: c.copy_assigns(src, "frame", "B0")):
        with pytest.raises(ModelError) as ex:
            copy()
        assert ex.value.code == "MISSING_DEFINITION"
