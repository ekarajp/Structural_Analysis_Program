"""Codex QA report Recheck-1853 (12 Dec 2026), workflow group - reproduced on the build of
13 Dec, then fixed.

WF01  Paste Assigns after the units changed pasted the numbers as they were (10 kN -> 10 N)
WF04  Paste Assigns left out local axes, frame foundations, ground displacements
WF05  a pasted area load kept the receiving frames of the area copied from
WF02  Reverse Frame Connectivity moved a beam's support bars to its other end
WF03  bars pasted into another project lost their size / steel, or took that project's
"""
import copy
import itertools
import math
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")

from structstudio import Model, analyze  # noqa: E402
from structstudio.app import commands as C  # noqa: E402
from structstudio.app.document import Document  # noqa: E402
from structstudio.model import FIXED, FrameSection  # noqa: E402
from structstudio.model.objects import GroundDisplacement  # noqa: E402

UNITS = ("kN m", "N mm", "kip in", "kip ft", "kgf cm", "tonf m", "N m", "lb in")


def twin() -> Model:
    """Two alike cantilever columns A-B and C-D (3 m), a load pattern W."""
    m = Model("twin", "kN m")
    m.add_material("M", E=25e6, nu=0.2, weight_density=0.0)
    m.add_frame_section(FrameSection.rectangular("R", "M", 0.4, 0.3))
    m.add_load_pattern("W", "Other", self_weight_multiplier=0)
    m.add_linear_static_case("W", {"W": 1})
    for a, b, x in (("A", "B", 0.0), ("C", "D", 5.0)):
        m.add_point(x, 0, 0, name=a, restraints=FIXED)
        m.add_point(x, 0, 3, name=b)
        m.add_frame(a, b, "R", name=f"F{a}", auto_end_offsets=False)
    return m


def _doc(m):
    d = Document(m)
    d.ask_unlock = lambda: True
    return d


def _paste(m, kind, src, dst, target=None, loads=True, notes=None):
    d = _doc(m)
    clip = C.copy_assigns(d.model, kind, src)
    if target:
        d.change_units(target)
    C.paste_assigns(d, clip, [dst], loads=loads, notes=notes)
    return d


def _si(m: Model) -> Model:
    return m.convert_units("kN m")


# ------------------------------------------------------------------ WF01
@pytest.mark.parametrize("src,dst", [p for p in itertools.permutations(UNITS, 2)])
def test_wf01_paste_assigns_keeps_the_physical_values_in_every_pair_of_units(src, dst):
    """Copy in ``src`` units, change the model to ``dst``, paste: the joint pasted to carries the
    same physical loads, springs and masses as the one copied (before: the same numbers - a
    force 1000 times off between kN and N)."""
    m = twin()
    b = m.points["B"]
    m.add_point_load("B", "W", force=(10, 0, -4), moment=(0, 2, 0))
    b.springs = (2000, 3000, 4000)
    b.rotational_springs = (5, 6, 7)
    b.mass = (0.15, 0.25, 0.35)  # (kN s2 / m)
    m = m.convert_units(src)
    d = _paste(m, "point", "B", "D", target=dst)
    si = _si(d.model)
    pb, pd = si.points["B"], si.points["D"]
    assert pd.springs == pytest.approx(pb.springs, rel=1e-9) and pd.springs == pytest.approx((2000, 3000, 4000), rel=1e-9)
    assert pd.rotational_springs == pytest.approx((5, 6, 7), rel=1e-9)
    assert pd.mass == pytest.approx((0.15, 0.25, 0.35), rel=1e-9)
    assert pd.loads[0].force == pytest.approx((10, 0, -4), rel=1e-9, abs=1e-12)
    assert pd.loads[0].moment == pytest.approx((0, 2, 0), rel=1e-9, abs=1e-12)


def test_wf01_base_reaction_after_paste_across_units_and_undo_redo_save_open(tmp_path):
    """10 kN on each column top: the base shear is 20 kN (it was 10.01 kN)."""
    m = twin()
    m.add_point_load("B", "W", force=(10, 0, 0))
    m.add_frame_distributed_load("FA", "W", 4.0, direction="X") if hasattr(m, "add_frame_distributed_load") else None
    d = _paste(m, "point", "B", "D", target="N mm")
    C.paste_assigns(d, C.copy_assigns(d.model, "frame", "FA"), ["FC"])

    def base(model):
        r = analyze(_si(model), ["W"])
        return abs(float(r.base_reaction_envelope("W").min[0]))
    want = base(d.model)
    assert want == pytest.approx(2 * (10 + 4 * 3), rel=1e-9)
    assert d.model.points["D"].loads[0].force[0] == pytest.approx(10000.0)
    d.undo()
    assert d.model.frames["FC"].loads == []
    d.redo()
    assert base(d.model) == pytest.approx(want)
    path = str(tmp_path / "wf01.ssj.json")
    d.save(path)
    again = Document(Model("x"))
    again.open(path)
    assert base(again.model) == pytest.approx(want)


@pytest.mark.parametrize("dst", ["N mm", "kip in", "kgf cm"])
def test_wf01_frame_and_area_assigns_across_units(dst):
    from structstudio.model import ShellSection
    from structstudio.model.objects import PanelLoadCase
    m = twin()
    f = m.frames["FA"]
    f.end_offset_i, f.end_offset_j, f.mass_per_length = 0.25, 0.1, 0.05
    f.foundation = (0.0, 3000.0, 3000.0)
    f.joint_offset_i = (0.1, 0.0, 0.02)
    m.add_frame_distributed_load("FA", "W", 4.0)
    d = _paste(m, "frame", "FA", "FC", target=dst)
    a, c = (_si(d.model).frames[n] for n in ("FA", "FC"))
    assert (c.end_offset_i, c.end_offset_j, c.mass_per_length) == pytest.approx((0.25, 0.1, 0.05), rel=1e-9)
    assert c.foundation == pytest.approx((0.0, 3000.0, 3000.0), rel=1e-9) and c.joint_offset_i == pytest.approx((0.1, 0, 0.02))
    assert len(c.loads) == len(a.loads) == 1
    assert (c.loads[0].value_a, c.loads[0].value_b) == pytest.approx((4.0, 4.0), rel=1e-9)
    assert (a.loads[0].value_a, a.loads[0].value_b) == pytest.approx((4.0, 4.0), rel=1e-9)
    # an area load: 10 kN/m2 on 4 x 4 m, copied to another panel -> 320 kN in all (it was 160,160)
    m = Model("slabs")
    m.add_material("M", E=25e6, nu=0.2, weight_density=0)
    m.add_frame_section(FrameSection.rectangular("R", "M", 0.4, 0.3))
    m.add_shell_section(ShellSection("S", "M", thickness=0.2, model_type="Membrane"))
    m.add_load_pattern("W", "Other", self_weight_multiplier=0)
    m.add_linear_static_case("W", {"W": 1})
    for b, y in (("P", 0), ("Q", 8)):
        p = [m.add_point(X, Y + y, 0, name=f"J{b}{i}", restraints=FIXED) for i, (X, Y) in
             enumerate([(0, 0), (4, 0), (4, 4), (0, 4)])]
        for i in range(4):
            m.add_frame(p[i], p[(i + 1) % 4], "R", name=f"{b}{i}", auto_end_offsets=False)
        m.add_area(p, "S", name=b, type="Floor").mesh_divisions = (2, 2)
    m.add_area_panel("P", [PanelLoadCase("W", 10)], distribution="one_way", span_dir=(1, 0, 0))
    d = _paste(m, "area", "P", "Q", target=dst)
    si = _si(d.model)
    q = next(t for t in si.panel_loads.values() if t.area == "Q")
    assert q.loads[0].value == pytest.approx(10.0, rel=1e-9)
    r = analyze(si, ["W"])
    assert float(r.base_reaction_envelope("W").max[2]) == pytest.approx(320.0, rel=1e-9)


# ------------------------------------------------------------------ WF04
def test_wf04_local_axes_ground_displacements_and_foundation_are_pasted():
    m = twin()
    m.points["B"].springs = (4000, 0, 0)
    m.points["B"].local_axes = (90, 0, 0)  # (the spring acts along global Y)
    m.add_point_load("B", "W", force=(0, 20, 0))
    d = _paste(m, "point", "B", "D")
    assert d.model.points["D"].local_axes == (90, 0, 0)
    r = analyze(d.model, ["W"])
    uy = [float(r.joint_displacement(n, "W")[1]) for n in ("B", "D")]
    assert uy[1] == pytest.approx(uy[0], rel=1e-12) and uy[0] > 0
    m = twin()
    m.points["A"].ground_displacements = [GroundDisplacement("W", (0, 0, -0.01))]
    m.points["C"].ground_displacements = [GroundDisplacement("W", (0, 0, -0.02))]
    d = _paste(copy.deepcopy(m), "point", "A", "C")
    assert d.model.points["C"].ground_displacements == [GroundDisplacement("W", (0, 0, -0.01))]
    keep = _paste(m, "point", "A", "C", loads=False)  # (without loads: the settlement stays)
    assert keep.model.points["C"].ground_displacements == [GroundDisplacement("W", (0, 0, -0.02))]
    assert "foundation" in C.ASSIGN_FIELDS["frame"] and "lateral_modifiers" in C.ASSIGN_FIELDS["area"]


# ------------------------------------------------------------------ WF05
def test_wf05_a_pasted_area_load_is_received_by_the_frames_of_its_own_area():
    from structstudio.model import ShellSection
    from structstudio.model.objects import PanelLoadCase
    m = Model("slabs")
    m.add_material("M", E=25e6, nu=0.2, weight_density=0)
    m.add_frame_section(FrameSection.rectangular("R", "M", 0.4, 0.3))
    m.add_shell_section(ShellSection("S", "M", thickness=0.2, model_type="Membrane"))
    m.add_load_pattern("W", "Other", self_weight_multiplier=0)
    m.add_linear_static_case("W", {"W": 1})
    for b, y in (("P", 0), ("Q", 8)):
        p = [m.add_point(X, Y + y, 0, name=f"J{b}{i}", restraints=FIXED) for i, (X, Y) in
             enumerate([(0, 0), (4, 0), (4, 4), (0, 4)])]
        for i in range(4):
            m.add_frame(p[i], p[(i + 1) % 4], "R", name=f"{b}{i}", auto_end_offsets=False)
        m.add_area(p, "S", name=b, type="Floor").mesh_divisions = (2, 2)
    pl = m.add_area_panel("P", [PanelLoadCase("W", 10)], distribution="one_way", span_dir=(1, 0, 0))
    pl.receivers = ["P1", "P3"]
    notes = []
    d = _paste(copy.deepcopy(m), "area", "P", "Q", notes=notes)
    q = next(t for t in d.model.panel_loads.values() if t.area == "Q")
    assert q.receivers == ["Q1", "Q3"] and notes == []  # (it was ["P1", "P3"]: half the load lost)
    r = analyze(d.model, ["W"])
    assert float(r.base_reaction_envelope("W").max[2]) == pytest.approx(320.0, rel=1e-9)
    # the frame is not there on the area pasted to: said, and no frame of the other area named
    m2 = copy.deepcopy(m)
    del m2.frames["Q3"]
    d = _paste(m2, "area", "P", "Q", notes=notes)
    q = next(t for t in d.model.panel_loads.values() if t.area == "Q")
    assert q.receivers is None and len(notes) == 1 and "Q" in notes[0]


# ------------------------------------------------------------------ WF02
def _beam_model() -> Model:
    from structstudio.model.beam_rebar import SpanRebar
    m = Model.from_json(os.path.join(os.path.dirname(__file__), "..", "data", "fix60", "detail",
                                     "input-two-storey.ssj.json"))
    f = next(x for x in m.frames.values() if x.type == "Beam" and isinstance(x.rebar, SpanRebar))
    return m, f.name


def test_wf02_reversing_a_beam_keeps_its_support_bars_at_their_joints():
    m, name = _beam_model()
    f = m.frames[name]
    r = f.rebar
    r.zone("start").top.count, r.zone("end").top.count = 4, 2
    r.start_kind, r.end_kind = "moment", "pinned"
    r.start_reach, r.end_reach, r.start_reach_len = "custom", "auto", 1.2

    def at(model):
        g = model.frames[name]
        return {g.point_i: (g.rebar.zones["start"].top.count, g.rebar.start_kind, g.rebar.start_reach),
                g.point_j: (g.rebar.zones["end"].top.count, g.rebar.end_kind, g.rebar.end_reach)}
    before, ends, bars = at(m), (f.point_i, f.point_j), copy.deepcopy(r)
    d = _doc(m)
    C.reverse_frames(d, [name])
    g = d.model.frames[name]
    assert (g.point_i, g.point_j) == (ends[1], ends[0])
    assert at(d.model) == before  # (before the fix: the 4 and the 2 bars had changed joints)
    assert g.rebar.end_reach_len == pytest.approx(1.2) and g.rebar.start_reach_len == 0.0
    C.reverse_frames(d, [name])
    assert at(d.model) == before and d.model.frames[name].rebar == bars
    d.undo(); d.undo()
    assert at(d.model) == before


def test_wf02_beams_that_follow_a_zone_of_a_reversed_beam_follow_the_same_bars():
    from structstudio.model.frame_ops import refer_reversed
    m, name = _beam_model()
    other = next(n for n, x in m.frames.items() if x.type == "Beam" and n != name and x.rebar is not None)
    m.frames[other].rebar.same_as = {"mid": f"{name}:start", "end": f"{name}:mid"}
    refer_reversed(m, [name])
    assert m.frames[other].rebar.same_as == {"mid": f"{name}:end", "end": f"{name}:mid"}


# ------------------------------------------------------------------ WF03
def test_wf03_bars_pasted_into_another_project_bring_their_sizes_and_steel():
    from structstudio.model.properties import Material, RebarSize
    m, name = _beam_model()
    col = next(n for n, x in m.frames.items() if x.type == "Column" and x.rebar is not None)
    clip = C.copy_objects(m, [name, col], [], [])
    assert {"DB20", "DB16", "RB9"} & set(clip.definitions["rebar_sizes"])
    steel = m.frames[col].rebar.long_material
    fy, dia = m.materials[steel].fy, m.rebar_sizes[m.frames[col].rebar.bar_size].diameter
    # an empty project: the definitions come with the bars (before: the bars named sizes that
    # were not there)
    dest = Model("dest", "N mm")
    d = _doc(dest)
    C.paste_objects(d, clip, 0, 0, 0)
    r = d.model.frames[next(n for n, x in d.model.frames.items() if x.type == "Column")].rebar
    si = _si(d.model)
    assert si.materials[r.long_material].fy == pytest.approx(fy) and si.rebar_sizes[r.bar_size].diameter == pytest.approx(dia)
    # a project whose DB20 is another bar and whose steel is weaker: not pasted silently
    clash = Model("clash")
    clash.materials[steel] = Material(steel, type="Rebar", E=200e6, fy=235e3, fu=380e3)
    clash.rebar_sizes[m.frames[col].rebar.bar_size] = RebarSize(m.frames[col].rebar.bar_size, 0.012, math.pi * 0.012 ** 2 / 4)
    assert {("materials", steel), ("rebar_sizes", m.frames[col].rebar.bar_size)} <= set(C.definition_conflicts(clash, clip))
    d = _doc(clash)
    with pytest.raises(Exception) as e:
        C.paste_objects(d, clip, 0, 0, 0)
    assert "bar size" in str(e.value) and "under the same name but different" in str(e.value)
    C.paste_objects(d, clip, 0, 0, 0, on_conflict="rename")  # (brought under new names: its own values)
    r = d.model.frames[next(n for n, x in d.model.frames.items() if x.type == "Column")].rebar
    assert r.bar_size != m.frames[col].rebar.bar_size and r.long_material != steel
    assert d.model.materials[r.long_material].fy == pytest.approx(fy)
    assert d.model.rebar_sizes[r.bar_size].diameter == pytest.approx(dia)
    assert d.model.materials[steel].fy == pytest.approx(235e3)  # (the project's own: untouched)


# Include every metric, US and gravitational force/length combination of the
# independent workflow matrix, with the original temperature scale.
_DEEP_UNITS = tuple(f"{force} {length} {temp}"
                    for force, lengths, temp in (("kgf", ("cm", "m", "mm"), "C"),
                                                 ("kip", ("in", "ft"), "F"),
                                                 ("kN", ("m", "mm"), "C"),
                                                 ("lb", ("in", "ft"), "F"),
                                                 ("N", ("m", "mm"), "C"),
                                                 ("tonf", ("cm", "m", "mm"), "C"))
                    for length in lengths)


@pytest.mark.parametrize("src,dst", list(itertools.permutations(_DEEP_UNITS, 2)))
def test_deep_wf01_undo_redo_round_trip_and_settlement(tmp_path, src, dst):
    m = twin()
    b = m.points["B"]
    m.add_point_load("B", "W", force=(10, -2, -4), moment=(-1, 2, 3))
    b.springs = (2000, 3000, 4000)
    b.rotational_springs = (5, 6, 7)
    b.mass = (.15, .25, .35)
    b.rotational_mass = (.2, .4, .6)
    b.ground_displacements = [GroundDisplacement("W", (.004, -.012, .03), (.01, .02, .03))]
    m.frames["FA"].foundation = (0., 2000., 3000.)
    m.add_frame_distributed_load("FA", "W", 4.)
    m.add_frame_point_load("FA", "W", -7., rel=1.75, absolute=True)
    d = _doc(m.convert_units(src))
    point = C.copy_assigns(d.model, "point", "B")
    frame = C.copy_assigns(d.model, "frame", "FA")
    d.change_units(dst)
    C.paste_assigns(d, point, ["D"], loads=True)
    C.paste_assigns(d, frame, ["FC"], loads=True)

    def check(model):
        v = _si(model)
        p, f = v.points["D"], v.frames["FC"]
        for key in ("springs", "rotational_springs", "mass", "rotational_mass"):
            assert getattr(p, key) == pytest.approx(getattr(b, key), rel=1e-9)
        assert p.loads[0].force == pytest.approx((10, -2, -4), rel=1e-9)
        assert p.loads[0].moment == pytest.approx((-1, 2, 3), rel=1e-9)
        g, = p.ground_displacements
        assert g.translations == pytest.approx((.004, -.012, .03), rel=1e-9)
        assert g.rotations == pytest.approx((.01, .02, .03), rel=1e-9)
        assert f.foundation == pytest.approx((0., 2000., 3000.), rel=1e-9)
        q, t = f.loads
        assert (q.value_a, q.value_b, t.value_a, t.rel_a) == pytest.approx((4., 4., -7., 1.75), rel=1e-9)
        assert t.absolute

    check(d.model)
    d.undo()
    d.undo()
    assert not d.model.points["D"].loads and not d.model.frames["FC"].loads
    d.redo()
    d.redo()
    check(d.model)
    path = str(tmp_path / "pair.ssj.json")
    d.save(path)
    fresh = _doc(Model())
    fresh.open(path)
    check(fresh.model.convert_units(src).convert_units(dst))
