"""Cross-project property dependencies and data that cannot be safely copied."""
import pytest

from test_qa1853_workflow import twin
from structstudio import Model, analyze
from structstudio.app.document import Document
from structstudio.app import commands as c
from structstudio.model import ModelError


def _stiffness(m, name):
    return m.materials[m.frame_sections[m.frames[name].section].material].E


@pytest.mark.parametrize("units", ["kN m", "N mm", "kip in"])
def test_nested_material_conflict_also_rebinds_equal_named_section(units):
    src = twin()
    src.add_point_load("B", "W", force=(10., 0., 0.))
    ref = analyze(src).joint_displacement("B", "W")[0]
    dst = twin()
    dst.materials["M"].E *= 2.
    doc = Document(dst)
    clip = c.copy_objects(src.convert_units(units), ["FA"], [], [])
    frames, _, _ = c.paste_objects(doc, clip, 10., 0., 0., on_conflict="rename")
    name, = frames
    m = doc.model
    assert _stiffness(m, name) == pytest.approx(25e6)
    assert _stiffness(m, "FA") == pytest.approx(50e6)
    assert m.frames[name].section != m.frames["FA"].section
    assert analyze(m).joint_displacement(m.frames[name].point_j, "W")[0] == pytest.approx(ref)
    assert doc.undo() and name not in doc.model.frames
    assert doc.redo() and _stiffness(doc.model, name) == pytest.approx(25e6)


@pytest.mark.parametrize("units", ["kN m", "N mm", "kip in"])
def test_assigns_material_clash_requires_a_choice_and_keeps_it_on_disk(tmp_path, units):
    src = twin().convert_units(units)
    dst = twin()
    dst.materials["M"].E *= 2.
    doc = Document(dst)
    clip = c.copy_assigns(src, "frame", "FA")
    before = dst.to_json()
    with pytest.raises(ModelError) as ex:
        c.paste_assigns(doc, clip, ["FC"])
    assert ex.value.code == "DEFINITION_CONFLICT"
    assert doc.model.to_json() == before and not doc.dirty and not doc.undo()
    assert c.paste_assigns(doc, clip, ["FC"], on_conflict="rename") == 1
    assert _stiffness(doc.model, "FC") == pytest.approx(25e6)
    assert _stiffness(doc.model, "FA") == 50e6
    assert doc.undo() and _stiffness(doc.model, "FC") == 50e6
    assert doc.redo() and _stiffness(doc.model, "FC") == pytest.approx(25e6)
    path = str(tmp_path / "เสาต่างโครงการ.ssj.json")
    doc.save(path)
    assert _stiffness(Model.from_json(path), "FC") == pytest.approx(25e6)
    assert _stiffness(src.convert_units("kN m"), "FA") == pytest.approx(25e6)
    c.paste_assigns(doc, clip, ["FC"], on_conflict="existing")
    assert _stiffness(doc.model, "FC") == 50e6


def test_new_section_carries_material_and_undo_removes_both():
    src = twin()
    src.add_material("New", E=35e6, nu=.2, weight_density=0.)
    from structstudio.model import FrameSection
    src.add_frame_section(FrameSection.rectangular("New section", "New", .5, .3))
    src.frames["FA"].section = "New section"
    doc = Document(twin())
    c.paste_assigns(doc, c.copy_assigns(src, "frame", "FA"), ["FC"])
    assert _stiffness(doc.model, "FC") == pytest.approx(35e6)
    assert doc.undo()
    assert "New section" not in doc.model.frame_sections and "New" not in doc.model.materials


def test_load_conflict_only_matters_when_pasting_loads():
    src, dst = twin(), twin()
    src.add_point_load("B", "W", force=(10., 0., 0.))
    dst.load_patterns["W"].self_weight_multiplier = 1.
    doc = Document(dst)
    clip = c.copy_assigns(src, "point", "B")
    c.paste_assigns(doc, clip, ["D"], loads=False)
    assert not doc.model.points["D"].loads
    with pytest.raises(ModelError) as ex:
        c.paste_assigns(doc, clip, ["D"])
    assert ex.value.code == "DEFINITION_CONFLICT"
    c.paste_assigns(doc, clip, ["D"], on_conflict="rename")
    copied = doc.model.points["D"].loads[0].pattern
    assert copied != "W" and doc.model.load_patterns[copied].self_weight_multiplier == 0.
    assert doc.model.load_patterns["W"].self_weight_multiplier == 1.


@pytest.mark.parametrize("future", ["project", "point", "import"])
@pytest.mark.parametrize("operation", ["copy", "assign"])
def test_unresolved_data_cannot_disappear_through_clipboard(future, operation):
    src = twin()
    raw = src.to_dict()
    if future == "import":
        raw["import_issues"] = ["unknown load in source"]
    else:
        where = raw if future == "project" else raw["points"]["B"]
        where["future_force"] = {"pattern": "W", "magnitude": 10}
    m = Model.from_dict(raw)
    before = m.to_json()
    with pytest.raises(ModelError) as ex:
        if operation == "copy":
            c.copy_objects(m, [], [], ["B"])
        else:
            c.copy_assigns(m, "point", "B")
    assert ex.value.code == ("IMPORT_INCOMPLETE" if future == "import" else "UNKNOWN_DATA")
    assert m.to_json() == before


def test_assigns_must_not_erase_opaque_data_in_the_destination():
    dst = twin()
    dst.add_point_load("D", "W", force=(0., 0., 3.))
    raw = dst.to_dict()
    raw["points"]["D"]["loads"][0]["future_eccentricity"] = [1., 2., 3.]
    doc = Document(Model.from_dict(raw))
    before = doc.model.to_json()
    assert "future_eccentricity" in before
    with pytest.raises(ModelError) as ex:
        c.paste_assigns(doc, c.copy_assigns(twin(), "point", "B"), ["D"])
    assert ex.value.code == "UNKNOWN_DATA" and doc.model.to_json() == before
    assert not doc.dirty and not doc.undo()


@pytest.mark.parametrize("units", ["kN m", "N mm", "kip in"])
def test_area_assignment_renames_conflicting_material_and_panel_load(units):
    from structstudio.model import ShellSection
    from structstudio.model.objects import PanelLoadCase

    src = twin()
    src.add_shell_section(ShellSection("S", "M", thickness=0.2, model_type="Membrane"))
    coords = [(0., 0.), (4., 0.), (4., 4.), (0., 4.)]
    src.add_area([src.add_point(x, y, 5.) for x, y in coords], "S", name="P", type="Floor")
    src.add_area_panel("P", [PanelLoadCase("W", 10.)], distribution="one_way", span_dir=(1, 0, 0))
    dst = Model.from_dict(src.to_dict())
    dst.materials["M"].E *= 2
    dst.load_patterns["W"].self_weight_multiplier = 1.
    doc = Document(dst)
    clip = c.copy_assigns(src.convert_units(units), "area", "P")
    notes = []
    c.paste_assigns(doc, clip, ["P"], on_conflict="rename", notes=notes)
    m = doc.model
    sec = m.shell_sections[m.areas["P"].section]
    assert sec.name != "S" and sec.material != "M"
    assert m.materials[sec.material].E == pytest.approx(25e6)
    panel, = [p for p in m.panel_loads.values() if p.area == "P"]
    assert panel.loads[0].value == pytest.approx(10.)
    assert panel.loads[0].pattern != "W"
    assert m.load_patterns[panel.loads[0].pattern].self_weight_multiplier == 0.
    assert any("load case" in n.lower() for n in notes)
    assert doc.undo() and doc.model.areas["P"].section == "S"


def test_unknown_field_blocks_base_unit_conversion_but_survives_display_change(tmp_path):
    payload = twin().to_dict()
    payload["future_action"] = {"pattern": "W", "magnitude": 4}
    doc = Document(Model.from_dict(payload))
    path = str(tmp_path / "future.ssj.json")
    doc.save(path)
    doc.open(path)
    previous = doc.model.to_json()
    with pytest.raises(ModelError) as exc:
        doc.change_units("N mm")
    assert exc.value.code == "UNKNOWN_DATA"
    assert doc.model.to_json() == previous and not doc.dirty and not doc.undo()
    doc.change_units(doc.model.units, {"force": "N"})
    assert doc.model.display_units["force"] == "N"
    doc.save(path)
    doc.open(path)
    assert doc.model.to_dict()["future_action"] == payload["future_action"]
    from structstudio.diagnostics import AnalysisError
    with pytest.raises(AnalysisError) as failed:
        analyze(doc.model, ["W"])
    assert "UNKNOWN_DATA" in str(failed.value)


def test_existing_assignment_of_identical_values_keeps_saved_state_and_redo():
    src = twin().convert_units("kip in")
    dst = twin()
    dst.materials["M"].E *= 2.
    doc = Document(dst)
    doc.edit(lambda m: setattr(m.frames["FC"], "angle", 20.))
    assert doc.undo() and not doc.dirty
    before = doc.model.to_json()
    c.paste_assigns(doc, c.copy_assigns(src, "frame", "FA"), ["FC"], on_conflict="existing")
    assert doc.model.to_json() == before
    assert not doc.dirty and doc.redo() and doc.model.frames["FC"].angle == 20.
