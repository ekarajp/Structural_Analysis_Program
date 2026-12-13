"""Cross-project nonprismatic section dependencies for both kinds of paste."""
import math

import pytest

from structstudio import Model, analyze
from structstudio.app import commands as c
from structstudio.app.document import Document
from structstudio.engine.kernel import SciPyKernel
from structstudio.model import FIXED, FrameSection, ModelError


def _segment(start="S1", end="S2"):
    return dict(start=start, end=end, length=1., length_type="Variable", ei33="Linear", ei22="Linear")


def _beam(multiplier=1.):
    m = Model("Cantilever", "kN m")
    m.add_material("Steel", E=200e6, nu=.3, weight_density=0., type="Steel")
    for name, inertia in (("S1", 2e-4*multiplier), ("S2", 1e-4*multiplier), ("NP", 2e-4)):
        m.add_frame_section(FrameSection.general(name, "Steel", A=.01, I33=inertia, I22=inertia, J=1e-6))
    m.frame_sections["NP"].nonprismatic = [_segment()]
    base = m.add_point(0., 0., 0., restraints=FIXED)
    tip = m.add_point(4., 0., 0.)
    m.add_frame(base, tip, "NP", name="F")
    m.add_load_pattern("P", "Other")
    m.add_point_load(tip, "P", force=(0., 0., -10.))
    m.add_linear_static_case("P")
    return m


def _tip(m, name):
    return analyze(m, kernel=SciPyKernel()).joint_displacement(m.frames[name].point_j, "P")[2]


@pytest.mark.parametrize("assign", [True, False])
@pytest.mark.parametrize("units", ["kN m", "N mm", "kip in"])
def test_nonprismatic_rename_keeps_tip_displacement_and_existing_sections(assign, units):
    src, dst = _beam().convert_units(units), _beam(10.)
    if assign:
        dst.frames["F"].section = "S2"
    doc = Document(dst)
    before = doc.model.to_json()
    if assign:
        clip = c.copy_assigns(src, "frame", "F")
        paste = lambda **kw: c.paste_assigns(doc, clip, ["F"], **kw)
    else:
        clip = c.copy_objects(src, ["F"], [], [])
        paste = lambda **kw: c.paste_objects(doc, clip, 0., 8., 0., **kw)
    with pytest.raises(ModelError) as exc:
        paste()
    assert exc.value.code == "DEFINITION_CONFLICT"
    assert doc.model.to_json() == before and not doc.dirty and not doc.undo()
    made = paste(on_conflict="rename")
    name = "F" if assign else made[0][0]
    m = Model.from_json(doc.model.to_json())
    assert m.frame_sections["NP"].nonprismatic == [_segment()]
    assert m.frame_sections["S2"].I33 == 1e-3
    copied = m.frame_sections[m.frames[name].section].nonprismatic[0]
    assert copied["start"] != "S1" and copied["end"] != "S2"
    # -P L³/(E I) times integral from 0 to 1 of x²/(1+x), I(x) = I (1+x).
    exact = -10.*4**3/(200e6*1.e-4) * (math.log(2.) - .5)
    assert _tip(m, name) == pytest.approx(exact, rel=1.e-8)
    assert doc.undo() and doc.model.to_json() == before
    assert doc.redo() and _tip(doc.model, name) == pytest.approx(exact, rel=1.e-8)


def test_existing_uses_destination_nonprismatic_sections_only_by_explicit_choice():
    doc = Document(_beam(10.))
    clip = c.copy_objects(_beam(), ["F"], [], [])
    assert set(c.definition_conflicts(doc.model, clip)) == {("frame_sections", k) for k in ("S1", "S2", "NP")}
    new = c.paste_objects(doc, clip, 0., 8., 0., on_conflict="existing")[0][0]
    assert doc.model.frames[new].section == "NP"
    assert _tip(doc.model, new) == pytest.approx(_tip(doc.model, "F"), rel=1.e-8)


def test_nested_and_shared_segments_carry_materials_without_extra_copies():
    src, dst = _beam(), _beam()
    src.add_material("Other", E=170e6, nu=.3, weight_density=0., type="Steel")
    src.add_frame_section(FrameSection.general("Deep", "Other", A=.01, I33=1e-4, I22=1e-4, J=1e-6))
    src.frame_sections["S1"].nonprismatic = [_segment("Deep", "S2")]
    dst.add_material("Other", E=190e6, nu=.3, weight_density=0., type="Steel")
    del dst.frame_sections["S2"]
    del dst.frame_sections["NP"]
    dst.frames["F"].section = "S1"
    doc = Document(dst)
    clip = c.copy_objects(src, ["F"], [], [])
    name = c.paste_objects(doc, clip, 0., 8., 0., on_conflict="rename")[0][0]
    sections = doc.model.frame_sections
    parent = sections[doc.model.frames[name].section].nonprismatic[0]
    child = sections[parent["start"]].nonprismatic[0]
    assert parent["end"] == child["end"] == "S2" and "S2" in sections
    assert doc.model.materials[sections[child["start"]].material].E == 170e6
    assert doc.model.materials["Other"].E == 190e6


@pytest.mark.parametrize("broken", ["missing", "blank", "self", "indirect"])
@pytest.mark.parametrize("assign", [True, False])
def test_bad_segment_dependency_blocks_copy_without_side_effects(assign, broken):
    m = _beam()
    if broken == "missing":
        del m.frame_sections["S1"]
    elif broken == "blank":
        m.frame_sections["NP"].nonprismatic[0]["end"] = ""
    elif broken == "self":
        m.frame_sections["NP"].nonprismatic[0]["end"] = "NP"
    else:
        m.frame_sections["S2"].nonprismatic = [_segment("S1", "NP")]
    before = m.to_json()
    with pytest.raises(ModelError) as exc:
        if assign:
            c.copy_assigns(m, "frame", "F")
        else:
            c.copy_objects(m, ["F"], [], [])
    assert exc.value.code == ("CYCLIC_DEFINITION" if broken in ("self", "indirect") else "MISSING_DEFINITION")
    assert m.to_json() == before


def test_incomplete_clipboard_never_binds_a_missing_segment_to_a_same_named_destination():
    clip = c.copy_objects(_beam(), ["F"], [], [])
    clip.definitions["frame_sections"].pop("S2", None)
    doc = Document(_beam(10.))
    before = doc.model.to_json()
    with pytest.raises(ModelError) as exc:
        c.paste_objects(doc, clip, 0., 8., 0., on_conflict="rename")
    assert exc.value.code == "MISSING_DEFINITION"
    assert doc.model.to_json() == before and not doc.dirty and not doc.undo()
