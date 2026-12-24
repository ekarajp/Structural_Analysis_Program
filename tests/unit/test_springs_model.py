"""Define > Spring Properties, the definitions (24 Dec 2026): what is typed stays - saved and opened, in other units, renamed,
copied to another model, undone - and what Check Model says before a run.  No window here (test_springs_windows_gui.py)."""
import itertools
import math

import numpy as np
import pytest

from structstudio import Model, analyze
from structstudio.app import commands as C
from structstudio.app.document import Document
from structstudio.model import FrameSection, ModelError, ShellSection
from structstudio.model import springs as SM
from structstudio.model.checks import geometry_issues
from structstudio.model.nonlinear import LinkDOF, LinkProperty
from structstudio.model.objects import GroundDisplacement
from structstudio.model.springs import (ONE_WAY, AreaSpringProperty, LineSpringProperty, PointSpringProperty, SoilLayer,
                                        SoilProfile, SpringLink)
from structstudio.units import UnitSystem

FULL = (True,) * 6


def soil():
    return SoilProfile("SP1", [
        SoilLayer("Soft", 0.0, unit_weight=16.0, poisson=0.45, cohesion=15.0, friction_angle=0.0, shear_wave_velocity=100.0),
        SoilLayer("Sand", -15.0, unit_weight=20.0, shear_modulus=1.0e5, poisson=0.3, friction_angle=35.0)],
        g_reduction=0.5, damping_ratio=0.03, notes="borehole 1")


def building():
    """A frame on a mat, a grade beam and a joint with links: every kind of spring property, assigned."""
    m = Model("springs", "kN m")
    m.add_material("C", E=25e6, nu=0.2, weight_density=0.0)
    m.add_frame_section(FrameSection.rectangular("B", "C", 0.5, 0.3))
    m.add_shell_section(ShellSection("S", "C", thickness=0.4))
    m.add_load_pattern("P", "Other")
    m.add_linear_static_case("P")
    xy = [(0, 0), (4, 0), (4, 3), (0, 3)]
    for i, (x, y) in enumerate(xy):
        m.add_point(x, y, 0, name=f"B{i}")
        m.add_point(x, y, 3, name=f"T{i}")
        m.add_frame(f"B{i}", f"T{i}", "B", name=f"C{i}", type="Column")
    for i in range(4):
        m.add_frame(f"T{i}", f"T{(i + 1) % 4}", "B", name=f"BM{i}", type="Beam")
    m.add_area([f"B{i}" for i in range(4)], "S", name="MAT", type="Floor").mesh_divisions = (4, 4)
    m.add_point(7, 0, 0, name="G")
    m.add_frame("B1", "G", "B", name="GB", type="Beam")
    M = [[0.0] * 6 for _ in range(6)]
    M[1][1], M[2][2], M[1][2], M[2][1] = 900.0, 700.0, 100.0, 100.0
    m.link_properties["LK1"] = LinkProperty("LK1", [LinkDOF("U1", "Linear", k=500.0)], ref_length=0.5, ref_area=2.0,
                                            color="#112233", notes="pad", weight=1.5, mass=0.2)
    m.link_properties["LK2"] = LinkProperty("LK2", [LinkDOF("U1", "Gap", k=800.0, open=0.001), LinkDOF("U2"), LinkDOF("U3")],
                                            k_matrix=M)
    m.point_spring_properties["PS1"] = PointSpringProperty("PS1", (100.0, 200.0, 3000.0), (5.0, 6.0, 7.0),
                                                           [SpringLink("LK1", "+X", 30.0), SpringLink("LK1", "-Z", 0.0)],
                                                           color="#2ca02c", notes="pile")
    m.line_spring_properties["LS1"] = LineSpringProperty("LS1", (50.0, 9000.0, 60.0), 12.0, nonlinear2="Compression Only")
    m.line_spring_properties["LS2"] = LineSpringProperty("LS2", link="LK1")
    m.area_spring_properties["AS1"] = AreaSpringProperty("AS1", (400.0, 500.0, 20000.0), nonlinear3="Compression Only")
    m.soil_profiles["SP1"] = soil()
    m.points["G"].spring_property, m.frames["GB"].spring_property, m.areas["MAT"].spring_property = "PS1", "LS1", "AS1"
    for b in ("BM0", "BM2"):  # (over both edges of the mat: it stays on its one-way soil)
        m.add_frame_distributed_load(b, "P", 20.0)
    m.add_point_load("G", "P", force=(3.0, 2.0, -40.0))
    return m


def totals(res, case="P"):
    return {(r["Type"], r["Object"], r["Property"]): r for r in res.table("Spring totals", case)}


# ------------------------------------------------------------------ kept as typed
def test_everything_typed_is_there_after_save_and_open(tmp_path):
    m = building()
    n = 0
    for a, b in itertools.product(ONE_WAY, ONE_WAY):  # the nine of a line
        n += 1
        m.line_spring_properties[f"L{n}"] = LineSpringProperty(f"L{n}", (n, 10.0 + n, 20.0 + n), 0.5 * n, nonlinear2=a, nonlinear3=b)
    for i, a in enumerate(ONE_WAY):  # the three of a shell
        m.area_spring_properties[f"A{i}"] = AreaSpringProperty(f"A{i}", (1.0, 2.0, 3.0 + i), nonlinear3=a)
    path = tmp_path / "m.ssj.json"
    m.to_json(str(path))
    q = Model.from_json(str(path))
    for t in ("point_spring_properties", "line_spring_properties", "area_spring_properties", "link_properties", "soil_profiles"):
        assert getattr(q, t) == getattr(m, t) and list(getattr(q, t)) == list(getattr(m, t))
    assert (q.points["G"].spring_property, q.frames["GB"].spring_property, q.areas["MAT"].spring_property) == ("PS1", "LS1", "AS1")
    assert {(p.nonlinear2, p.nonlinear3) for k, p in q.line_spring_properties.items() if k[1:].isdigit()} == \
        set(itertools.product(ONE_WAY, ONE_WAY))
    a, b = totals(analyze(m)), totals(analyze(q))
    assert a.keys() == b.keys() and all(a[k]["FZ"] == pytest.approx(b[k]["FZ"], rel=1e-9) for k in a)


def test_a_model_without_springs_is_saved_as_before(tmp_path):
    m = Model("plain", "kN m")
    d = m.to_dict()
    assert not [k for k in d if "spring_prop" in k or "soil" in k]


@pytest.mark.parametrize("units", ["kip ft", "N mm", "kgf cm"])
def test_other_units_the_same_structure(units):
    """The whole model converted: the values follow by their own factor (worked out here), the forces come out the same."""
    m = building()
    U0, U1 = m.units, UnitSystem.parse(units)
    q = m.convert_units(units)
    kN = {"kip ft": 1 / 4.4482216152605, "N mm": 1e3, "kgf cm": 1e3 / 9.80665}[units]
    L = {"kip ft": 1 / 0.3048, "N mm": 1e3, "kgf cm": 100.0}[units]
    p, ln, ar, lk = (q.point_spring_properties["PS1"], q.line_spring_properties["LS1"], q.area_spring_properties["AS1"],
                     q.link_properties["LK1"])
    assert p.stiffness[2] == pytest.approx(3000 * kN / L, rel=1e-9)
    assert p.rotational[0] == pytest.approx(5 * kN * L, rel=1e-9)
    assert ln.stiffness[1] == pytest.approx(9000 * kN / L ** 2, rel=1e-9)
    assert ln.rotational == pytest.approx(12 * kN, rel=1e-9)
    assert ar.stiffness[2] == pytest.approx(20000 * kN / L ** 3, rel=1e-9)
    assert (lk.ref_length, lk.ref_area) == (pytest.approx(0.5 * L), pytest.approx(2 * L ** 2))
    assert q.link_properties["LK2"].k_matrix[1][2] == pytest.approx(100 * kN / L, rel=1e-9)
    s = q.soil_profiles["SP1"]
    assert s.layers[1].top == pytest.approx(-15 * L) and s.layers[1].shear_modulus == pytest.approx(1e5 * kN / L ** 2)
    assert s.layers[0].friction_angle == 0.0 and s.layers[1].friction_angle == 35.0 and s.layers[1].shear_wave_velocity is None
    assert U0 != U1
    a, b = totals(analyze(m)), totals(analyze(q))
    for k in a:
        assert b[k]["FZ"] == pytest.approx(a[k]["FZ"] * kN, rel=1e-6, abs=1e-6 * kN)


# ------------------------------------------------------------------ names
def test_a_renamed_property_stays_on_its_objects_and_a_link_in_its_rows():
    from structstudio.model.rename import rename_many
    m = building()
    rename_many(m, "area_spring_properties", [("AS1", "Clay")])
    rename_many(m, "link_properties", [("LK1", "Pad")])
    assert m.areas["MAT"].spring_property == "Clay" and "AS1" not in m.area_spring_properties
    assert [r.link for r in m.point_spring_properties["PS1"].links] == ["Pad", "Pad"]
    assert m.line_spring_properties["LS2"].link == "Pad"
    assert m.validate() == []


def test_names_of_different_kinds_do_not_mix():
    """A point spring and a line spring of the same name are two things (no list takes the other's name)."""
    m = building()
    m.line_spring_properties["PS1"] = LineSpringProperty("PS1", (0.0, 1.0, 0.0))
    assert m.validate() == []
    from structstudio.model.rename import rename_many
    rename_many(m, "line_spring_properties", [("PS1", "X")])
    assert m.points["G"].spring_property == "PS1" and "X" in m.line_spring_properties


# ------------------------------------------------------------------ copies, undo
def test_a_copy_into_another_model_brings_the_properties_and_their_links():
    m, doc = building(), Document(Model("other", "kN m"))
    clip = C.copy_objects(m, list(m.frames), list(m.areas), list(m.points))
    C.paste_objects(doc, clip, 0, 0, 0)
    q = doc.model
    assert set(q.point_spring_properties) == {"PS1"} and set(q.line_spring_properties) == {"LS1"}
    assert q.link_properties["LK1"] == m.link_properties["LK1"]
    assert q.validate() == [] or not [e for e in q.validate() if "SPRING" in e.code or "LINK" in e.code]
    assert sum(1 for p in q.points.values() if p.spring_property == "PS1") == 1
    doc.undo()
    assert not doc.model.point_spring_properties and not doc.model.points
    doc.redo()
    assert set(doc.model.area_spring_properties) == {"AS1"}


def test_assign_and_undo():
    doc = Document(building())
    C.assign(doc, "area", ["MAT"], spring_property=None)
    assert doc.model.areas["MAT"].spring_property is None
    doc.undo()
    assert doc.model.areas["MAT"].spring_property == "AS1"


def test_a_property_in_use_cannot_go():
    doc = Document(building())
    with pytest.raises(ModelError):
        C.checked_edit(doc, lambda m: m.area_spring_properties.pop("AS1"))
    with pytest.raises(ModelError):
        C.checked_edit(doc, lambda m: m.link_properties.pop("LK1"))
    assert "AS1" in doc.model.area_spring_properties and "LK1" in doc.model.link_properties


def test_draft_renames_in_a_ring_and_undoes_in_one_step():
    """The windows' copy of the definitions: A and B exchange names, a link is renamed, one property is new - one undo step."""
    pytest.importorskip("PySide6.QtWidgets")
    from structstudio.app.spring_dialogs import Draft
    m = building()
    m.area_spring_properties["AS2"] = AreaSpringProperty("AS2", (0.0, 0.0, 7.0))
    doc = Document(m)
    before = doc.model.to_dict()
    d = Draft(doc.model)
    d.rename("area", "AS1", "tmp")
    d.rename("area", "AS2", "AS1")
    d.rename("area", "tmp", "AS2")
    d.rename("link", "LK1", "Pad")
    d.tables["frame"]["LS9"] = LineSpringProperty("LS9", (0.0, 5.0, 0.0))
    assert doc.model.to_dict() == before  # nothing before OK
    assert d.commit(doc)
    q = doc.model
    assert q.areas["MAT"].spring_property == "AS2" and q.area_spring_properties["AS2"].stiffness[2] == 20000.0
    assert q.area_spring_properties["AS1"].stiffness[2] == 7.0
    assert q.point_spring_properties["PS1"].links[0].link == "Pad" and "LS9" in q.line_spring_properties
    assert q.validate() == []
    doc.undo()
    assert doc.model.to_dict() == before
    assert not Draft(doc.model).commit(doc)  # nothing changed: no undo step


def test_replicated_and_merged_joints_keep_their_springs():
    doc = Document(building())
    C.replicate_transform(doc, ["GB"], [], ["B1", "G"], [lambda v: np.asarray(v, float) + np.array([0.0, 10.0, 0.0])])
    assert sorted(f.spring_property for f in doc.model.frames.values() if f.spring_property) == ["LS1", "LS1"]
    assert sum(p.spring_property == "PS1" for p in doc.model.points.values()) == 2


# ------------------------------------------------------------------ soil
def test_shear_modulus_and_wave_velocity():
    """G = (unit weight / g) Vs²: 18 kN/m³ and 200 m/s give 18 / 9.80665 x 40000 = 73 419.6 kPa; in ksf, ft/s the same soil."""
    a = SoilLayer("x", 0.0, unit_weight=18.0, shear_wave_velocity=200.0)
    kN = UnitSystem.parse("kN m")
    g = SM.shear_modulus_from_velocity(a, kN)
    assert g == pytest.approx(73419.6, rel=1e-5)
    b = SoilLayer("x", 0.0, unit_weight=18.0, shear_modulus=g)
    assert SM.velocity_from_shear_modulus(b, kN) == pytest.approx(200.0, rel=1e-9)
    ft = UnitSystem.parse("kip ft")
    c = SoilLayer("x", 0.0, unit_weight=18 / 4.4482216152605 * 0.3048 ** 3, shear_wave_velocity=200 / 0.3048)
    assert SM.shear_modulus_from_velocity(c, ft) == pytest.approx(73419.6 / 47.88025898, rel=1e-5)
    assert SM.shear_modulus_from_velocity(SoilLayer("x", 0.0, shear_wave_velocity=200.0), kN) is None


@pytest.mark.parametrize("change, word", [
    (dict(poisson=0.5), "Poisson"), (dict(unit_weight=-1.0), "negative"), (dict(unit_weight=0.0), "unit weight is 0"),
    (dict(friction_angle=90.0), "friction"), (dict(top=5.0), "not below"), (dict(cohesion=math.nan), "not a number"),
    (dict(shear_modulus=5e5, shear_wave_velocity=100.0), "disagree")])
def test_soil_values_no_soil_has(change, word):
    p = soil()
    for k, v in change.items():
        setattr(p.layers[1], k, v)
    assert any(word in t for _s, t in SM.soil_problems(p, UnitSystem.parse("kN m")))


def test_soil_is_data_only():
    """The profile changes no result (nothing is worked out from it), and a missing value stays missing - not 0."""
    m = building()
    a = totals(analyze(m))
    m.soil_profiles.clear()
    b = totals(analyze(m))
    assert all(a[k]["FZ"] == b[k]["FZ"] for k in a)
    assert soil().layers[0].shear_modulus is None


# ------------------------------------------------------------------ said before the run
def notes(m):
    return [(g.severity, g.message) for g in geometry_issues(m) if g.code == "SPRINGS"]


def test_check_model_tells_what_a_spring_does_not_do():
    m = building()
    assert any(s == "info" and "act both ways" in t for s, t in notes(m))  # one-way springs, linear case
    m.points["G"].springs = (1.0, 0.0, 0.0)
    assert any("both act" in t for _s, t in notes(m))
    m.points["G"].restraints = (True, False, False, False, False, False)
    assert any("restrained" in t and "G" in t for _s, t in notes(m))
    m.area_spring_properties["AS1"].stiffness = (400.0, 500.0, 0.0)
    assert any(s == "warning" and "stiffness is 0" in t for s, t in notes(m))


def test_check_model_tells_a_soil_spring_the_wrong_way_round():
    """Tension Only under a horizontal beam holds it down, not up - said, not changed (a tie to the ground is one)."""
    m = building()
    assert not any("moving up only" in t for _s, t in notes(m))
    m.line_spring_properties["LS1"].nonlinear2 = "Tension Only"
    assert any(s == "warning" and "moving up only" in t and "GB" in t for s, t in notes(m))
    m.line_spring_properties["LS1"].nonlinear2 = "Compression Only"
    m.frames["GB"].angle = 180.0  # (turned over: axis 2 points down)
    assert any("moving up only" in t for _s, t in notes(m))


def test_a_base_on_springs_is_a_supported_base():
    m = building()
    assert not [g for g in geometry_issues(m) if g.code == "BASE_NOT_SUPPORTED"]
    m.points["B0"].restraints = (False,) * 6
    m.areas["MAT"].spring_property = None
    m.points["G"].restraints = FULL
    assert [g for g in geometry_issues(m) if g.code == "BASE_NOT_SUPPORTED"]


def test_the_mesh_check_is_out_of_date_when_a_spring_changes():
    from structstudio.api import mesh_signature
    m = building()
    a = mesh_signature(m)
    assert mesh_signature(m.convert_units("kip ft")) == a
    m.area_spring_properties["AS1"].stiffness = (400.0, 500.0, 30000.0)
    assert mesh_signature(m) != a


def test_only_springs_is_a_model():
    """One joint on a point spring property alone: 40 kN on 3000 kN/m = 13.333 mm."""
    m = Model("one", "kN m")
    m.add_load_pattern("P", "Other")
    m.add_linear_static_case("P")
    m.add_point(0, 0, 0, name="G", restraints=(False, False, False, True, True, True))
    m.point_spring_properties["PS"] = PointSpringProperty("PS", (100.0, 200.0, 3000.0))
    m.points["G"].spring_property = "PS"
    m.add_point_load("G", "P", force=(0, 0, -40.0))
    assert analyze(m).joint_displacement("G", "P")[2] == pytest.approx(-40.0 / 3000.0, rel=1e-9)


# ------------------------------------------------------------------ export
def test_the_exported_table_is_the_table(tmp_path):
    """Define > Export: the CSV has the totals the results have, in the display units, with the unit in the heading."""
    pytest.importorskip("PySide6.QtWidgets")
    import csv

    from structstudio.app.panels import export_rows, table_in_display_units
    m = building()
    r = analyze(m)
    rows = r.table("Spring totals", "P")
    shown = table_in_display_units(m, "Spring totals", rows)
    fz = next(c for c in shown[0] if c.startswith("FZ"))
    assert "[" in fz
    path = tmp_path / "t.csv"
    export_rows(shown, str(path))
    got = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    assert [float(x[fz]) for x in got] == pytest.approx([x[fz] for x in shown], rel=1e-6)
    # in balance with the loads: 2 x 20 kN/m x 4 m + 40 kN down
    assert sum(x["FZ"] for x in rows) == pytest.approx(200.0, rel=1e-6)
    assert sum(x["FX"] for x in rows) == pytest.approx(-3.0, rel=1e-6)
    assert r.to_dict()["cases"]["P"]["spring_forces"]


def test_pressure_is_force_over_share():
    m = building()
    rows = [x for x in analyze(m).table("Spring forces", "P") if x["Object"] == "MAT"]
    assert sum(x["Area"] for x in rows) == pytest.approx(12.0, rel=1e-9)
    for x in rows:
        assert x["Pressure"] == pytest.approx(x["F3"] / x["Area"], rel=1e-9)
        assert x["F3"] == pytest.approx(-20000.0 * x["Area"] * x["U3"], rel=1e-6, abs=1e-9)


def test_properties_of_object_names_the_springs():
    pytest.importorskip("PySide6.QtWidgets")
    from structstudio.app.object_props import selection_summary
    m = building()
    m.points["G"].springs = (1.0, 0.0, 0.0)
    for args, row in ((([], [], ["G"]), ("Springs", "PS1 + own values")), ((["GB"], [], []), ("Line spring", "LS1")),
                      (([], ["MAT"], []), ("Area spring", "AS1"))):
        assert row in selection_summary(m, *args)[1]


# ------------------------------------------------------------------ one place for the values (the owner, 24 Dec 2026)
def old_file_model():
    """Springs as they were given before: values on the joints and the shell, none in Define."""
    m = building()
    m.point_spring_properties.clear(), m.line_spring_properties.clear(), m.area_spring_properties.clear()
    m.link_properties.clear()
    for o in (m.points["G"], m.frames["GB"], m.areas["MAT"]):
        o.spring_property = None
    m.areas["MAT"].spring = 20000.0
    for n in ("B0", "B1", "B2"):
        m.points[n].springs = (100.0, 200.0, 0.0)
    m.points["G"].springs, m.points["G"].rotational_springs = (500.0, 500.0, 500.0), (5.0, 5.0, 5.0)
    m.points["G"].local_axes = (30.0, 0.0, 0.0)  # (alike in every direction: the turned axes say nothing)
    m.points["G"].ground_displacements.append(GroundDisplacement("P", (0.002, 0.0, -0.01)))  # (its ground settles)
    return m


def test_values_given_on_objects_become_properties_and_nothing_moves():
    from structstudio.model.springs import own_values_to_properties
    m = old_file_model()
    before = analyze(m)
    res = own_values_to_properties(m)
    assert res["point"] == {"PS1": ["B0", "B1", "B2"], "PS2": ["G"]} and res["area"] == {"AS1": ["MAT"]}
    assert not any(res["left"].values()) and m.validate() == []
    assert m.point_spring_properties["PS1"].stiffness == (100.0, 200.0, 0.0) and m.points["B0"].springs == (0.0, 0.0, 0.0)
    assert m.area_spring_properties["AS1"].stiffness == (0.0, 0.0, 20000.0) and not m.areas["MAT"].spring
    after = analyze(m)
    for n in m.points:
        assert after.joint_displacement(n, "P") == pytest.approx(before.joint_displacement(n, "P"), rel=1e-9, abs=1e-12)
    a, b = after.joint_reactions("P"), before.joint_reactions("P")
    assert [x["Point"] for x in a] == [x["Point"] for x in b]
    for x, y in zip(a, b):
        assert [x[k] for k in ("FX", "FY", "FZ", "MX", "MY", "MZ")] == pytest.approx([y[k] for k in ("FX", "FY", "FZ", "MX", "MY", "MZ")],
                                                                                      rel=1e-8, abs=1e-7)
    assert own_values_to_properties(m)["point"] == {}  # (once)


def test_values_beside_a_property_are_one_property_after():
    from structstudio.model.springs import own_values_to_properties
    m = building()
    m.points["G"].springs = (1.0, 2.0, 3.0)
    m.areas["MAT"].spring = 1000.0
    before = totals(analyze(m))
    res = own_values_to_properties(m)
    new = m.points["G"].spring_property
    assert new != "PS1" and m.point_spring_properties[new].stiffness == (101.0, 202.0, 3003.0)
    assert len(m.point_spring_properties[new].links) == 2 and m.point_spring_properties["PS1"].stiffness == (100.0, 200.0, 3000.0)
    # a linear modulus beside a one-way spring: no property says both - left as it was
    assert res["left"]["area"] == ["MAT"] and m.areas["MAT"].spring == 1000.0 and m.areas["MAT"].spring_property == "AS1"
    after = totals(analyze(m))
    assert sum(r["FZ"] for r in after.values()) == pytest.approx(sum(r["FZ"] for r in before.values()), rel=1e-9)


def test_what_a_property_cannot_say_stays_on_the_joint():
    from structstudio.model.springs import own_values_to_properties
    m = building()
    m.points["T0"].springs, m.points["T0"].local_axes = (100.0, 0.0, 0.0), (30.0, 0.0, 0.0)
    m.frames["GB"].foundation = (0.0, 10.0, 0.0)
    for k in range(120):  # (a spring of its own at every joint of an import: no list of 120 kinds)
        m.add_point(20 + k, 0, 0, name=f"Q{k}").springs = (0.0, 0.0, 1.0 + k)
    res = own_values_to_properties(m)
    assert res["point"] == {} and len(res["left"]["point"]) == 121 and res["left"]["frame"] == ["GB"]
    assert m.points["T0"].springs == (100.0, 0.0, 0.0) and m.points["Q7"].springs == (0.0, 0.0, 8.0)


def test_opening_an_older_file_says_what_became_of_its_springs(tmp_path):
    from structstudio.api import mesh_signature
    m = old_file_model()
    m.options.fine_mesh_signature = mesh_signature(m)
    path = tmp_path / "old.ssj.json"
    m.to_json(str(path))
    doc = Document(Model("x", "kN m"))
    said = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(Document, "note", lambda self, text, level="info": said.append((text, level)))
        doc.open(str(path))
        assert doc.model.points["B0"].springs == (100.0, 200.0, 0.0)  # (a script: as it is in the file)
        doc.open(str(path), gather_springs=True)  # (the main window)
    assert doc.model.points["B0"].spring_property == "PS1" and doc.model.areas["MAT"].spring_property == "AS1"
    assert any("Define > Spring Properties > Point Springs: PS1 (3 joints), PS2 (1 joint)" in t for t, _l in said)
    assert doc.model.options.fine_mesh_signature == mesh_signature(doc.model)  # (the mesh check still stands)
    assert Model.from_json(str(path)).points["B0"].springs == (100.0, 200.0, 0.0)  # (the file itself: untouched until saved)


def test_a_beam_line_rests_on_a_joint_with_a_spring_property():
    from structstudio.model.beam_lines import _support_kinds
    m = building()
    assert _support_kinds(m)["G"] == "restraint"
    m.point_spring_properties["PS1"].stiffness, m.point_spring_properties["PS1"].links = (100.0, 200.0, 0.0), []
    assert "G" not in _support_kinds(m)
