"""Whole-program audit of 2026-12-23 (model and analysis side).

* rename a definition with everything that names it;
* loads and one-way floors turn with the member / floor (Reverse, Mirror, Rotate);
* springs along a joint's local axes on a joint of a rigid diaphragm;
* results of a building do not change when the whole building is turned."""
import dataclasses

import numpy as np
import pytest

from structstudio import analyze
from structstudio.model import FIXED, Model
from structstudio.model import rename
from structstudio.model.base import ModelError
from structstudio.model.objects import FrameLoad, PointLoad
from structstudio.model.properties import FrameSection


def _names(obj, out, path=""):
    """Every string in the model with where it is."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            _names(getattr(obj, f.name), out, f"{path}.{type(obj).__name__}.{f.name}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _names(k, out, path + "<key>")
            _names(v, out, path)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _names(v, out, path)
    elif isinstance(obj, str):
        out.append((path, obj))
    return out


def _all_names(m):
    out = []
    for attr in ("materials", "frame_sections", "shell_sections", "diaphragms", "groups", "load_patterns", "load_cases",
                 "load_combinations", "mass_sources", "points", "frames", "areas", "panel_loads", "design",
                 "hinge_properties", "tendons"):
        _names(getattr(m, attr, None), out, attr)
    return out


def _full_model():
    from structstudio.app.templates import new_building
    m = new_building(x_spacings=(6, 6), y_spacings=(5,), story_heights=(3.5, 3.5), grid_only=False)
    a = next(a.name for a in m.areas.values() if a.type == "Floor")
    f = next(iter(m.frames))
    m.add_area_load(a, "Live", 2.0)
    m.add_frame_distributed_load(f, "Live", 3.0)
    m.points[next(iter(m.points))].loads.append(PointLoad("Live", (1, 0, 0)))
    if not m.diaphragms:
        m.add_diaphragm("D1")
    m.areas[a].diaphragm = next(iter(m.diaphragms))
    return m


@pytest.mark.parametrize("kind", ["materials", "shell_sections", "load_patterns", "load_cases", "load_combinations",
                                  "diaphragms"])
def test_a_renamed_definition_leaves_no_old_name_behind(kind):
    m = _full_model()
    table = getattr(m, kind)
    if not table:
        pytest.skip("none in this model")
    order = list(table)
    before = Model.from_json(m.to_json())
    for old in order:
        new = f"new {kind} {old}"
        rename.rename(m, kind, old, new)
        assert not [e for e in m.validate()], [str(e) for e in m.validate()][:3]
    assert [f"new {kind} {o}" for o in order] == list(getattr(m, kind))  # (their order kept)
    if kind in ("materials", "shell_sections", "diaphragms"):  # (cases are named like their patterns)
        left = [(p, s) for p, s in _all_names(m) if s in order and not p.endswith((".grade", ".kind", ".type"))]
        assert not left, left[:5]
    # and back: the model is the one it was
    for old in order:
        rename.rename(m, kind, f"new {kind} {old}", old)
    assert m.to_json() == before.to_json()


def test_renamed_pattern_and_case_give_the_same_results():
    m = _full_model()
    r0 = analyze(Model.from_json(m.to_json()))
    rename.rename(m, "load_patterns", "Live", "LL")
    rename.rename(m, "load_cases", "Live", "LL case")
    rename.rename(m, "materials", next(iter(m.materials)), "concrete of ours")
    r1 = analyze(m)
    assert np.allclose(r0.base_reactions("Live"), r1.base_reactions("LL case"))
    for c in m.load_combinations:
        assert np.allclose(r0.base_reactions(c), r1.base_reactions(c))


def test_rename_refuses_a_used_or_empty_name():
    m = _full_model()
    with pytest.raises(ModelError):
        rename.rename(m, "load_patterns", "Live", "Dead")
    with pytest.raises(ModelError):
        rename.rename(m, "load_patterns", "Live", "  ")
    if m.load_combinations:  # results are asked for by name: a case cannot have the name of a combination
        with pytest.raises(ModelError):
            rename.rename(m, "load_cases", "Live", next(iter(m.load_combinations)))
    assert "Live" in m.load_patterns


# ---------------------------------------------------------------- reversed / turned members
def _member(ld, vertical, angle):
    m = Model("t", "kN m")
    m.add_material("C", E=27e6, nu=0.2, weight_density=24)
    m.add_frame_section(FrameSection.rectangular("B", "C", depth=0.6, width=0.3))
    m.options.frame_auto_end_offsets = False
    a = m.add_point(0, 0, 0)
    b = m.add_point(*((0, 0, 4) if vertical else (3, 4, 0)))
    a.restraints = FIXED
    f = m.add_frame(a, b, "B", type="Column" if vertical else "Beam")
    f.angle = angle
    m.add_load_pattern("L", "Live")
    f.loads.append(ld)
    m.add_linear_static_case("L")
    m.set_stories([("S", 4.0)])
    return m, f.name, b.name


DIRECTIONS = ["Local 1", "Local 2", "Local 3", "X", "-X", "Y", "-Y", "Z", "Gravity", "vec:0.6,0.8,0"]


@pytest.mark.parametrize("vertical,angle", [(True, 0), (True, 30), (False, 0), (False, 30)])
def test_reverse_keeps_what_every_load_does(vertical, angle):
    from structstudio.app import commands
    from structstudio.app.document import Document
    for d in DIRECTIONS:
        for kw in (dict(kind="distributed", value_a=5, value_b=8, rel_a=0.1, rel_b=0.6),
                   dict(kind="point", value_a=5, rel_a=0.3),
                   dict(kind="point", load_type="Moment", value_a=5, rel_a=0.3)):
            m, f, tip = _member(FrameLoad(pattern="L", direction=d, **kw), vertical, angle)
            u0 = np.array(analyze(m).joint_displacement(tip, "L"))
            doc = Document(m)
            commands.reverse_frames(doc, [f])
            u1 = np.array(analyze(doc.model).joint_displacement(tip, "L"))
            assert np.abs(u0 - u1).max() <= 1e-9 * max(np.abs(u0).max(), 1e-12), (d, kw)


def _turned(m, angle=90.0):
    from structstudio.app import modify
    from structstudio.app.document import Document
    doc = Document(Model.from_json(m.to_json()))
    q = doc.model
    T = modify.rotation((3.0, 4.0, 0.0), (0, 0, 1), angle)
    modify.transform_in_place(doc, list(q.frames), list(q.areas), list(q.points), T, merge=False)
    return doc.model


@pytest.mark.parametrize("d", DIRECTIONS)
def test_loads_turn_with_a_rotated_member(d):
    m, f, tip = _member(FrameLoad(pattern="L", kind="distributed", direction=d, value_a=5, value_b=8), False, 30)
    u0 = np.array(analyze(m).joint_displacement(tip, "L"))
    u1 = np.array(analyze(_turned(m)).joint_displacement(tip, "L"))
    R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    want = np.concatenate([R @ u0[:3], R @ u0[3:]])
    assert np.abs(want - u1).max() <= 1e-9 * np.abs(u0).max()


def test_a_one_way_floor_turns_with_the_building():
    """The span of a one-way slab is along its local axis 1: turned 90 degrees, it still goes to
    the same beams."""
    from structstudio.app.templates import new_building
    m = new_building(x_spacings=(6,), y_spacings=(4,), story_heights=(3.5,), grid_only=False)
    for s in m.shell_sections.values():
        if any(a.section == s.name and a.type == "Floor" for a in m.areas.values()):
            s.model_type, s.one_way_load = "Membrane", True
    for a in [a.name for a in m.areas.values() if a.type == "Floor"]:
        m.add_area_load(a, "Live", 3.0)
    r0, r1 = analyze(m), analyze(_turned(m))
    for f in m.frames.values():
        if f.type != "Beam":
            continue
        a, b = r0.frame_forces(f.name, "Live"), r1.frame_forces(f.name, "Live")
        assert np.isclose(a.max_abs("M3"), b.max_abs("M3"), rtol=1e-6, atol=1e-9), f.name


# ---------------------------------------------------------------- joint axes on a diaphragm
def _portal(diaphragm, springs=(0, 0, 0), axes=None, rot=(0, 0, 0), restraints=None, ground=None):
    m = Model("t", "kN m")
    m.add_material("C", E=27e6, nu=0.2, weight_density=24)
    m.add_frame_section(FrameSection.rectangular("B", "C", depth=0.4, width=0.4))
    m.set_stories([("S", 4.0)])
    a, b, c, e = m.add_point(0, 0, 0), m.add_point(0, 0, 4), m.add_point(3, 0, 0), m.add_point(3, 0, 4)
    a.restraints = c.restraints = FIXED
    b.springs, b.rotational_springs, b.local_axes = springs, rot, axes
    if restraints:
        b.restraints = restraints
    m.add_load_pattern("L", "Live")
    if ground is not None:
        from structstudio.model.objects import GroundDisplacement
        b.ground_displacements.append(GroundDisplacement("L", ground, (0, 0, 0)))
    b.story = e.story = "S"
    if diaphragm:
        m.add_diaphragm("D1")
        b.diaphragm = e.diaphragm = "D1"
    m.add_frame(a, b, "B", type="Column")
    m.add_frame(c, e, "B", type="Column")
    b.loads.append(PointLoad("L", (10, 7, 0)))
    m.add_linear_static_case("L")
    r = analyze(m)
    return (np.array(r.joint_displacement(b.name, "L")), np.array(r.base_reactions("L")),
            np.array(r.joint_reaction(b.name, "L")) if hasattr(r, "joint_reaction") else None)


@pytest.mark.parametrize("diaphragm", [False, True])
def test_springs_act_along_the_joints_axes_on_a_diaphragm_too(diaphragm):
    """A spring along local 1 of a joint turned 90 degrees is a spring along Y (on a joint of a
    rigid diaphragm the axes were dropped and it went on acting along X)."""
    y = _portal(diaphragm, (0, 5000, 0))
    turned = _portal(diaphragm, (5000, 0, 0), (90, 0, 0))
    x = _portal(diaphragm, (5000, 0, 0))
    assert np.allclose(turned[0], y[0], rtol=1e-9, atol=1e-15)
    assert np.allclose(turned[1], y[1], atol=1e-9)
    assert not np.allclose(turned[0], x[0], rtol=1e-3)
    assert np.allclose(_portal(diaphragm, rot=(5000, 0, 0), axes=(90, 0, 0))[0],
                       _portal(diaphragm, rot=(0, 5000, 0))[0], rtol=1e-9, atol=1e-15)
    # 5000 along both axes of the plan is the same spring whichever way the joint is turned
    assert np.allclose(_portal(diaphragm, (5000, 5000, 0), (30, 0, 0))[0], _portal(diaphragm, (5000, 5000, 0))[0],
                       rtol=1e-9, atol=1e-15)
    # the reactions balance the 10, 7 kN load
    assert np.allclose(_portal(diaphragm, (5000, 0, 0), (30, 0, 0))[1][:3], (-10, -7, 0), atol=1e-8)


def test_ground_displacement_of_a_turned_spring():
    """(the ground moves 10 mm along the spring, whichever way that is written)"""
    a = _portal(True, (0, 5000, 0), ground=(0, 0.01, 0))
    b = _portal(True, (5000, 0, 0), (90, 0, 0), ground=(0, 0.01, 0))
    assert np.allclose(a[0], b[0], rtol=1e-9, atol=1e-15)
    assert np.allclose(a[1], b[1], atol=1e-9)
    assert np.abs(a[0][1]) > 1e-3


# ---------------------------------------------------------------- result tables
def _cells(kind, rows, model=None):
    pytest.importorskip("PySide6.QtWidgets")
    from PySide6 import QtCore
    from structstudio.app.panels import _RowsModel, table_in_display_units, table_places
    m = model or Model("t", "kN m")
    t = _RowsModel()
    t.places = table_places(m, kind)
    t.set_rows(table_in_display_units(m, kind, rows))
    head = [t.headerData(c, QtCore.Qt.Horizontal) for c in range(t.columnCount())]
    return head, [[t.data(t.index(r, c)) for c in range(t.columnCount())] for r in range(t.rowCount())]


def test_rounding_errors_are_shown_as_zero():
    head, rows = _cells("Base reactions", [{"Case": "Live", "FX": -6e-12, "FY": 0.004, "FZ": 908.0, "MX": 4070.0,
                                            "MY": -8172.0, "MZ": -4.9e-10}])
    assert rows[0] == ["Live", "0.00", "0.004", "908.00", "4070.00", "-8172.00", "0.00"]
    head, rows = _cells("Modal mass ratios", [{"Mode": 1, "Period": 0.0900229, "UX": 0.341362, "UY": 3.8e-25,
                                               "SumUX": 0.341362, "SumUY": 3.8e-25}])
    assert head[1] == "Period [s]" and rows[0][1:] == ["0.0900", "0.34136", "0.00000", "0.34136", "0.00000"]


def test_small_displacements_and_drifts_keep_their_digits():
    head, rows = _cells("Joint displacements", [{"Point": "P1", "Ux": 0.0, "Uz": -0.000123, "Rx": 1e-4}])
    assert "[m]" in head[1] and "[rad]" in head[3]
    assert rows[0] == ["P1", "0.00000", "-0.00012", "0.000100"]  # ("-0.0001")
    _, rows = _cells("Story drifts", [{"Story": "S1", "Drift": 6.38e-19}, {"Story": "S2", "Drift": 0.001234}])
    assert [r[1] for r in rows] == ["0.000000", "0.001234"]


def test_partial_fixity_by_hand():
    """A beam with rotational springs k at its ends under w: M = wL²/12 / (1 + 2EI / kL)."""
    m = Model("t", "kN m")
    m.add_material("C", E=25e6, nu=0.2, weight_density=0)
    m.add_frame_section(FrameSection.rectangular("B", "C", depth=0.5, width=0.3))
    m.options.frame_auto_end_offsets = False
    a, b = m.add_point(0, 0, 0), m.add_point(6, 0, 0)
    a.restraints = b.restraints = FIXED
    f = m.add_frame(a, b, "B", type="Beam")
    m.add_load_pattern("L", "Live")
    m.add_frame_distributed_load(f.name, "L", 10.0)
    m.add_linear_static_case("L")
    f.releases_i = f.releases_j = (False,) * 5 + (True,)
    k, EI = 20000.0, 25e6 * 0.3 * 0.5 ** 3 / 12
    f.fixity_i_rot = f.fixity_j_rot = (0.0, 0.0, k)
    M = analyze(m).frame_forces(f.name, "L").forces[0, 5]
    assert M == pytest.approx(-10 * 36 / 12 / (1 + 2 * EI / (k * 6)), rel=1e-9)


@pytest.mark.parametrize("gap", [0.1, 0.15])
def test_columns_inside_each_others_section(gap):
    """Two 0.4 m columns 0.1 m apart (one drawn beside the other by mistake, or a pair): each slab rigid
    zone held the other's joint - "Constraint loop at node P2".  Analysed, and said."""
    m = Model("t", "kN m")
    m.add_material("C", E=25e6, nu=0.2, weight_density=24)
    m.add_frame_section(FrameSection.rectangular("C40", "C", depth=0.4, width=0.4))
    from structstudio.model.properties import ShellSection
    m.add_shell_section(ShellSection("S", "C", thickness=0.2, model_type="ShellThick"))
    m.set_stories([("S1", 3.0)])
    top = []
    for x, y in ((0, 0), (6, 0), (6, 6), (0, 6), (gap, 0)):
        a, b = m.add_point(x, y, 0), m.add_point(x, y, 3)
        a.restraints, b.story = FIXED, "S1"
        m.add_frame(a, b, "C40", type="Column")
        top.append(b.name)
    floor = m.add_area(top[:4], "S")
    floor.type, floor.story = "Floor", "S1"
    m.add_load_pattern("L", "Live")
    m.add_linear_static_case("L")
    m.add_area_load(floor.name, "L", 5.0)
    r = analyze(m)
    assert np.allclose(r.base_reactions("L")[:3], (0, 0, 180), atol=1e-6)
    assert any("inside the section" in w for w in r.am.warnings)


@pytest.mark.parametrize("zero", [("f11",), ("f22",), ("f11", "f12"), ("f11", "f22", "f12"), ("m11", "m22", "m12")])
def test_a_slab_modifier_of_zero_is_analysed(zero):
    """f11 = 0 (nothing carried in the plane of the slab that way) stopped the analysis: "Singular matrix"."""
    from structstudio.model.properties import ShellModifiers, ShellSection
    m = Model("t", "kN m")
    m.add_material("C", E=25e6, nu=0.2, weight_density=24)
    m.add_frame_section(FrameSection.rectangular("B", "C", depth=0.5, width=0.3))
    m.add_shell_section(ShellSection("S", "C", thickness=0.2, model_type="ShellThick"))
    m.set_stories([("S1", 3.0)])
    top = []
    for x, y in ((0, 0), (6, 0), (6, 6), (0, 6)):
        a, b = m.add_point(x, y, 0), m.add_point(x, y, 3)
        a.restraints, b.story = FIXED, "S1"
        m.add_frame(a, b, "B", type="Column")
        top.append(b.name)
    for i in range(4):
        m.add_frame(top[i], top[(i + 1) % 4], "B", type="Beam")
    floor = m.add_area(top, "S")
    floor.type, floor.story = "Floor", "S1"
    m.add_load_pattern("L", "Live")
    m.add_linear_static_case("L")
    m.add_area_load(floor.name, "L", 5.0)
    m.points[top[0]].loads.append(PointLoad("L", (50, 20, 0)))
    floor.modifiers = ShellModifiers(**{k: 0.0 for k in zero})
    r = analyze(m)
    assert np.allclose(r.base_reactions("L")[:3], (-50, -20, 180), atol=1e-5)
    u0 = np.array(r.joint_displacement(top[0], "L"))
    floor.modifiers = ShellModifiers(**{k: 1e-5 for k in zero})  # the limit it goes to
    u1 = np.array(analyze(m).joint_displacement(top[0], "L"))
    assert np.abs(u0 - u1).max() <= 2e-2 * np.abs(u1).max()


def test_negative_modifiers_and_masses_are_refused():
    from structstudio.app import commands
    from structstudio.app.document import Document
    from structstudio.model.properties import FrameModifiers, ShellModifiers
    doc = Document(_full_model())
    f, a = next(iter(doc.model.frames)), next(iter(doc.model.areas))
    text = doc.model.to_json()
    for kind, name, values in (("frame", f, dict(modifiers=FrameModifiers(I33=-0.35))),
                               ("area", a, dict(modifiers=ShellModifiers(f12=-1.0))),
                               ("frame", f, dict(mass_per_length=-1.0)), ("area", a, dict(mass_per_area=-1.0)),
                               ("area", a, dict(spring=-5.0)), ("frame", f, dict(rigid_factor=1.5))):
        with pytest.raises(ModelError):
            commands.assign(doc, kind, [name], **values)
    assert doc.model.to_json() == text and not doc._undo
    doc.model.frames[f].modifiers = FrameModifiers(A=-1.0)
    assert any("cannot be negative" in str(e) for e in doc.model.validate())


def test_a_node_is_tied_only_where_it_lies():
    """The Newton iteration of the place of a point in a skewed element may stop anywhere: a node outside
    was tied to a place inside, 40 mm away, and the moments of the building were out of balance."""
    from structstudio.mesh.mesher import _bilinear_weights
    up = np.array([0, 0, 1.0])
    P = np.array([[6.0, 4.8, 0], [6.0, 4.9, 0], [5.9333, 4.8667, 0], [5.9, 4.8, 0]])  # (the elements of that model)
    assert _bilinear_weights(P, np.array([5.9333, 4.9, 0]), up, 1e-3) is None
    rng = np.random.default_rng(1)
    n = 0
    while n < 1500:
        a, r = np.sort(rng.uniform(0, 2 * np.pi, 4)), rng.uniform(0.3, 1, 4)
        P = np.c_[r * np.cos(a), r * np.sin(a), np.zeros(4)]
        e = np.roll(P, -1, axis=0) - P
        turn = e[:, 0] * np.roll(e, -1, axis=0)[:, 1] - e[:, 1] * np.roll(e, -1, axis=0)[:, 0]
        if turn.min() <= 1e-3:
            continue  # (convex ones only)
        n += 1
        s, t = rng.uniform(0, 1, 2)
        x = np.array([(1 - s) * (1 - t), s * (1 - t), s * t, (1 - s) * t]) @ P
        w = _bilinear_weights(P, x, up, 1e-3)
        assert w is not None and np.linalg.norm(w @ P - x) < 1e-6  # every point inside is found
        x = np.array([*rng.uniform(-1.2, 1.2, 2), 0])
        w = _bilinear_weights(P, x, up, 1e-3)
        assert w is None or np.linalg.norm(w @ P - x) < 5e-3


def test_a_temperature_load_is_no_applied_force():
    """Equilibrium Check: 20 degrees on a 3 m column were counted as 60 N·m of applied torsion ("not in
    equilibrium" for every model with a temperature load)."""
    from structstudio.results import equilibrium as eq
    m = _full_model()
    for f in list(m.frames.values())[:6]:
        f.loads.append(FrameLoad(pattern="Live", kind="temperature", load_type="Temperature", value_a=20, value_b=20))
    e = eq.equilibrium(analyze(m), "Live")
    assert e["ok"] and abs(dict(e["rows"])["Applied"][5]) < 1e-9


def _membrane_floor(released):
    """A membrane floor with a girder in two pieces that meet in mid span under a cross beam."""
    from structstudio.model.properties import ShellSection
    m = Model("t", "kN m")
    m.add_material("C", E=25e6, nu=0.2, weight_density=24)
    m.add_material("ST", E=200e6, nu=0.3, weight_density=77)
    m.add_frame_section(FrameSection.rectangular("B", "C", depth=0.5, width=0.3))
    m.add_frame_section(FrameSection.i_section("H", "ST", depth=0.3, width=0.15, tf=0.009, tw=0.0065)
                        if hasattr(FrameSection, "i_section") else FrameSection.rectangular("H", "ST", depth=0.2, width=0.02))
    m.add_shell_section(ShellSection("S", "C", thickness=0.1, model_type="Membrane"))
    m.set_stories([("S1", 3.0)])
    P = {}
    for k, (x, y) in enumerate(((0, 0), (6, 0), (6, 6), (0, 6), (3.4, 0), (3, 6), (3.2, 3))):
        b = P[k] = m.add_point(x, y, 3)
        b.story = "S1"
        if k < 6:
            a = m.add_point(x, y, 0)
            a.restraints = FIXED
            m.add_frame(a, b, "B", type="Column")
    for i, j in ((0, 4), (4, 1), (1, 2), (2, 5), (5, 3), (3, 0)):
        m.add_frame(P[i], P[j], "B", type="Beam")
    g1, g2 = m.add_frame(P[4], P[6], "H", type="Beam"), m.add_frame(P[6], P[5], "H", type="Beam")
    if released:
        for g in (g1, g2):
            g.releases_i = g.releases_j = (False,) * 5 + (True,)
    for c in ((0, 4, 6, 5, 3), (4, 1, 2, 5, 6)):
        a = m.add_area([P[k].name for k in c], "S")
        a.type, a.story = "Floor", "S1"
        m.add_area_load(a.name, "Live" if "Live" in m.load_patterns else m.add_load_pattern("Live", "Live").name, 3.0)
    m.add_linear_static_case("Live")
    return m


def test_moments_balance_with_a_membrane_floor_on_steel_beams():
    from structstudio.results import equilibrium as eq
    r = analyze(_membrane_floor(False))
    e = eq.equilibrium(r, "Live")
    assert e["ok"], e["difference"]
    text = [i.text() for i in r.issues if i.severity == "warning"]
    assert not [t for t in text if "Null DOF" in t or "Mechanism" in t], text


def test_a_mechanism_only_a_tiny_stiffness_holds_is_said():
    r = analyze(_membrane_floor(True))
    text = [i.text() for i in r.issues if i.severity == "warning"]
    assert any("Mechanism" in t and "not usable" in t for t in text), text


# --------------------------------------------------------------- balance: soil, offsets, odd meshes
def _on_soil(held=True, **frame):
    """A two-bay frame whose ground beams lie on soil, with column sections deep enough for end zones."""
    m = Model("t", "kN m")
    m.add_material("C", E=25e6, nu=0.2, weight_density=24)
    m.add_frame_section(FrameSection.rectangular("B", "C", depth=0.6, width=0.3))
    m.add_frame_section(FrameSection.rectangular("K", "C", depth=0.8, width=0.8))
    m.set_stories([("S1", 3.0)])
    lo = [m.add_point(x, 0, 0) for x in (0.0, 5.0, 11.0)]
    hi = [m.add_point(x, 0, 3) for x in (0.0, 5.0, 11.0)]
    for a, b in zip(lo, hi):
        m.add_frame(a, b, "K", type="Column")
        a.springs = (1e4, 1e4, 2e3)
    lo[0].restraints = (True, True, False, held, False, True)
    ground = [m.add_frame(a, b, "B", type="Beam") for a, b in zip(lo, lo[1:])]
    for a, b in zip(hi, hi[1:]):
        m.add_frame(a, b, "B", type="Beam")
    m.add_load_pattern("Live", "Live")
    for g in ground:
        g.foundation = (500.0, 2e3, 8e3)
        g.loads.append(FrameLoad(pattern="Live", kind="distributed", load_type="Force", direction="Gravity",
                                 value_a=20, value_b=35))
        for k, v in frame.items():
            setattr(g, k, v)
    hi[1].loads.append(PointLoad("Live", (30, 5, -100), (0, 0, 0)))
    if "Live" not in m.load_cases:
        m.add_linear_static_case("Live")
    return m


@pytest.mark.parametrize("frame", [{}, {"releases_i": (False,) * 5 + (True,)},
                                   {"joint_offset_i": (0.05, 0.0, 0.15), "offsets_in_analysis": True}])
def test_a_beam_on_soil_with_rigid_ends_balances(frame):
    """The soil's reactions were taken with the joints' displacements for those of the faces of the
    columns, and on the rigid ends too: the supports did not add up to the load."""
    from structstudio.results import equilibrium as eq
    r = analyze(_on_soil(**frame))
    assert any(f.rigid_i or f.rigid_j for f in r.am.frames)
    for case in ("Dead", "Live"):
        if case in r.model.load_cases:
            e = eq.equilibrium(r, case)
            assert e["ok"], (case, e["difference"], e["limit"])


def _piece(**kw):
    """A frame element 5 m along X with the rest of its properties set."""
    from structstudio.mesh.analysis_model import FrameElement
    v = dict(id=0, object="B1", node_i=0, node_j=1, E=25e9, G=10e9, A=0.18, As2=0.15, As3=0.15, J=4e-3, I22=1.35e-3,
             I33=5.4e-3, mass_per_length=0.0, weight_per_length=0.0, axes=np.eye(3))
    v.update(kw)
    return FrameElement(**v)


def test_the_forces_along_a_beam_on_soil_follow_from_the_end_forces():
    """The bending moment diagram of a ground beam with rigid ends did not end at the end moment."""
    from structstudio.engine.elements.frame import FrameFormulation
    fe = FrameFormulation(_piece(rigid_i=0.4, rigid_j=0.3, foundation=np.array([5e5, 2e6, 8e6])),
                          np.zeros(3), np.array([5.0, 0, 0]))
    u = np.random.default_rng(3).normal(scale=1e-3, size=12)
    F = fe.end_forces_local(u, [])
    N = fe.internal_forces(u, [], np.array([fe.kin.L]))[0]
    assert np.allclose(np.abs(N), np.abs(F[6:]), rtol=0, atol=1e-6 * np.abs(F).max())


def test_a_piece_a_little_off_the_axis_of_its_member_has_forces_in_balance():
    """An offset at one end only / nodes merged within the tolerance: the pieces keep the member's
    axes, their end forces were not in line and the moments of the building did not add up."""
    from structstudio.engine.elements.frame import FrameFormulation
    xi, xj = np.zeros(3), np.array([0.9, 0.012, -0.02])
    fe = FrameFormulation(_piece(), xi, xj)
    u = np.random.default_rng(5).normal(scale=1e-3, size=12)
    F = fe.stiffness_global() @ u
    assert np.allclose(F[:3] + F[6:9], 0, atol=1e-6 * np.abs(F).max())
    assert np.allclose(F[3:6] + F[9:] + np.cross(xj, F[6:9]), 0, atol=1e-6 * np.abs(F).max())


def test_a_support_that_settles_under_a_floor_on_soil():
    """The soil spring under a restrained joint of the floor was left out of the sum of the supports."""
    from structstudio.model.objects import GroundDisplacement
    from structstudio.model.properties import ShellSection
    from structstudio.results import equilibrium as eq
    m = Model("t", "kN m")
    m.add_material("C", E=25e6, nu=0.2, weight_density=24)
    m.add_shell_section(ShellSection("S", "C", thickness=0.3, model_type="ShellThick"))
    P = [m.add_point(x, y, 0) for x, y in ((0, 0), (6, 0), (6, 5), (0, 5))]
    P[0].restraints = (True, True, True, False, False, True)
    P[2].restraints = (False, False, True, False, False, False)
    m.add_load_pattern("Live", "Live")
    P[2].ground_displacements.append(GroundDisplacement("Live", (0, 0, -0.01), (0, 0, 0)))
    a = m.add_area([p.name for p in P], "S")
    a.type, a.spring = "Floor", 2e4
    if "Live" not in m.load_cases:
        m.add_linear_static_case("Live")
    e = eq.equilibrium(analyze(m), "Live")
    assert e["ok"], (e["difference"], e["limit"])


def test_a_polygon_with_a_corner_twice_or_no_area():
    from structstudio.mesh.geometry import polygon_polar_inertia
    sq = np.array([[0, 0, 0], [2, 0, 0], [2, 3, 0], [0, 3, 0]], float)
    exact = 2 * 3 * (4 + 9) / 12
    c = np.array([1, 1.5, 0.0])
    assert polygon_polar_inertia(sq, c) == pytest.approx(exact)
    assert polygon_polar_inertia(np.insert(sq, 2, sq[1], axis=0), c) == pytest.approx(exact)
    assert polygon_polar_inertia(np.array([[0, 0, 0], [2, 0, 0], [1, 0, 0]], float), c) == 0.0


def test_a_folded_element_is_meshed_again(monkeypatch):
    """Two mesh lines a hair further apart than the merge tolerance folded an element: "non-positive
    Jacobian" stopped the whole analysis.  Meshed again with another tolerance, and said."""
    from structstudio import api
    m = _full_model()
    tol = m.options.merge_tolerance
    real, seen = api.build_analysis_model, []

    def build(model, *a, **k):
        am = real(model, *a, **k)
        seen.append(model.options.merge_tolerance)
        if len(seen) == 1:  # (fold one: its third corner to the other side of the diagonal)
            sh = am.shells[0]
            p = [am.nodes[n].xyz for n in sh.nodes]
            am.nodes[sh.nodes[2]].xyz = p[0] - 0.2 * (p[2] - p[0])
            assert api._folded(am)
        return am
    monkeypatch.setattr(api, "build_analysis_model", build)
    r = analyze(m)
    assert seen[:2] == [tol, 0.5 * tol] and m.options.merge_tolerance == tol
    assert any("merged within" in t for t in r.am.info)


def test_a_tied_node_turns_with_the_place_it_is_tied_to():
    """A node tied to a shell within the merge tolerance (not exactly on it): turning the whole
    model as a rigid body leaves no force."""
    from structstudio.engine.assembly import Assembler
    from structstudio.mesh import build_analysis_model
    m = _full_model()
    am = build_analysis_model(m, None)
    if not am.ties:
        from structstudio.mesh.analysis_model import Tie
        sh = am.shells[0]
        free = next(n.id for n in am.nodes if n.id not in sh.nodes and not any(n.restraints))
        am.nodes[free].xyz = np.mean([am.nodes[k].xyz for k in sh.nodes], axis=0)
        am.ties.append(Tie(free, [(k, 0.25) for k in sh.nodes], sh.object))
    t = am.ties[0]
    am.nodes[t.node].xyz = am.nodes[t.node].xyz + np.array([4e-4, -3e-4, 0.0])
    am.constraints = [c for c in am.constraints if not c.rigid]
    am.bodies = []
    for n in am.nodes:
        n.restraints = np.zeros(6, bool)
    dofs = Assembler(am).dofs
    X, w = am.coords(), np.array([0.3, -0.2, 0.5])
    U = np.hstack([np.cross(np.broadcast_to(w, X.shape), X), np.broadcast_to(w, X.shape)]).ravel()
    red = U[np.where(dofs.reduced_of_full >= 0)[0]]
    got = (dofs.T @ red).reshape(-1, 6)[t.node]
    assert np.allclose(got, U.reshape(-1, 6)[t.node], atol=1e-12)


def test_the_direction_of_a_mechanism_is_the_one_it_moves_in():
    """A frame free to fall over sideways was told "can move freely in UX" (the frame's own plane)."""
    with pytest.raises(Exception) as e:
        analyze(_on_soil(held=False))
    assert "in UY/RX" in str(e.value) and "UX" not in str(e.value)


def test_two_cuts_on_either_side_of_a_joint_are_one():
    """Joints 0.7 mm before and 0.9 mm after another on a beam: each within the tolerance of that one, not
    of each other - a piece from the joint to itself stopped the analysis ("the mesh has zero length")."""
    from structstudio.results import equilibrium as eq
    m = Model("t", "kN m")
    m.add_material("C", E=25e6, nu=0.2, weight_density=24)
    m.add_frame_section(FrameSection.rectangular("B", "C", depth=0.5, width=0.3))
    a, b = m.add_point(0, 0, 0), m.add_point(6, 0, 0)
    a.restraints = b.restraints = FIXED
    f = m.add_frame(a, b, "B", type="Beam")
    for x, near in ((2.0, 2.0), (2.5, 1.9993), (3.0, 2.0009)):
        p, q = m.add_point(x, 0, 0), m.add_point(x, 2, 0)
        q.restraints = FIXED
        m.add_frame(p, q, "B", type="Beam")
        p.x = near
    m.add_load_pattern("Live", "Live")
    f.loads.append(FrameLoad(pattern="Live", kind="distributed", load_type="Force", direction="Gravity",
                             value_a=10, value_b=10))
    if "Live" not in m.load_cases:
        m.add_linear_static_case("Live")
    r = analyze(m)
    assert all(e.node_i != e.node_j for e in r.am.frames)
    e = eq.equilibrium(r, "Live")
    assert e["ok"] and dict(e["rows"])["Applied"][2] == pytest.approx(-60.0)
