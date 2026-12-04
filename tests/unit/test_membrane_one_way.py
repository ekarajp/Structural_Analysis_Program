"""One-way load distribution of membrane floors (a slab property, as the "special one-way
load distribution" of other programs): the loads normal to a membrane floor whose section
has ``one_way_load`` go only to the beams crossing the area's local 1 axis, the floor
spanning simply supported between them; two-way (tributary areas) otherwise.

Synthetic 4 x 4 m floor on four beams (B1 y = 0, B2 x = 4, B3 y = 4, B4 x = 0, fixed
corners), 10 kPa: 160 kN."""
import math

import numpy as np
import pytest

from structstudio import Model, analyze
from structstudio.engine.kernel import SciPyKernel
from structstudio.mesh.panel_loads import panel_loads_to_members
from structstudio.model import FIXED, FrameSection, ShellSection
from structstudio.model.checks import geometry_issues
from structstudio.model.objects import PanelLoad, PanelLoadCase


def base(r, case="P"):
    U = r.U
    f = np.array([U.factor("force")] * 3 + [U.factor("moment")] * 3) / 1000.0
    return np.asarray(r.base_reaction_envelope(case).max) * f


def floor(one_way=True, model_type="Membrane", angle=0.0, ramp=False, density=0.0, beams=(0, 1, 2, 3),
          outline=None, n=2):
    m = Model("M", "kN m")
    m.add_material("C", E=25e6, nu=0.2, weight_density=density)
    m.add_frame_section(FrameSection("B", "C", A=.1, I22=5.2e-4, I33=1.33e-3, J=1.27e-3, As2=.083, As3=.083))
    m.add_shell_section(ShellSection("A", "C", thickness=.2, model_type=model_type, one_way_load=one_way))
    xyz = [(0, 0, 0), (4, 0, 0), (4, 4, 4), (0, 4, 4)] if ramp else [(0, 0, 0), (4, 0, 0), (4, 4, 0), (0, 4, 0)]
    pts = [m.add_point(*p, restraints=FIXED) for p in xyz]
    for i in range(4):
        if i in beams:
            m.add_frame(pts[i], pts[(i + 1) % 4], "B", name=f"B{i + 1}", auto_end_offsets=False)
    a = m.add_area(outline or xyz, "A", name="A", type="Ramp" if ramp else "Floor")
    a.angle = angle
    a.mesh_divisions = (n, n)
    m.add_load_pattern("P", "Other", self_weight_multiplier=1.0 if density else 0.0)
    m.add_linear_static_case("P")
    return m


def beam_totals(m):
    """Force on each beam (kN) from the panel / membrane loads."""
    fl, _, rep = panel_loads_to_members(m)
    out = {}
    for name, loads in fl.items():
        f = m.frames[name]
        L = float(np.linalg.norm(np.subtract(m.points[f.point_j].xyz, m.points[f.point_i].xyz)))
        out[name] = sum(0.5 * (ld.value_a + ld.value_b) * (ld.rel_b - ld.rel_a) * L
                        for ld in loads if ld.kind == "distributed" and ld.load_type == "Force")
    return out, rep


def lost_warning(r):
    return [w for w in r.am.warnings if "of the load is not applied" in w]


def solve(m):
    return analyze(m, cases=["P"], kernel=SciPyKernel())


@pytest.mark.parametrize("angle, carriers, others", [(0.0, ("B2", "B4"), ("B1", "B3")),
                                                      (90.0, ("B1", "B3"), ("B2", "B4"))])
def test_one_way_goes_only_to_the_beams_crossing_local_1(angle, carriers, others, tmp_path):
    m = floor(angle=angle)
    m.add_area_panel("A", [PanelLoadCase("P", 10.0)])
    tot, rep = beam_totals(m)
    assert [tot.get(b, 0.0) for b in carriers] == pytest.approx([80.0, 80.0])
    assert [tot.get(b, 0.0) for b in others] == pytest.approx([0.0, 0.0], abs=1e-9)
    assert rep["PL1"]["P"] == pytest.approx((160.0, 160.0))
    m.to_json(str(tmp_path / "f.ssj.json"))
    m2 = Model.from_json(str(tmp_path / "f.ssj.json"))
    assert m2.shell_sections["A"].one_way_load is True
    for mm in (m, m2):  # live and after Save / Open
        r = solve(mm)
        assert base(r) == pytest.approx([0, 0, 160, 320, -320, 0], abs=1e-6)
        assert not lost_warning(r)


def test_two_way_is_unchanged_without_the_option():
    m = floor(one_way=False)
    m.add_area_panel("A", [PanelLoadCase("P", 10.0)])
    tot, _ = beam_totals(m)
    assert sorted(tot) == ["B1", "B2", "B3", "B4"]
    assert sum(tot.values()) == pytest.approx(160.0)
    # the 45-degree triangles: a sample on a diagonal is shared by the two bars (it all went to
    # the first bar: 41.25 / 40 / 40 / 38.75)
    assert [tot[b] for b in ("B1", "B2", "B3", "B4")] == pytest.approx([40.0] * 4, abs=1e-9)


@pytest.mark.parametrize("reverse", [False, True])
def test_two_way_does_not_depend_on_the_order_of_the_beams(reverse):
    m = floor(one_way=False)
    if reverse:  # the same beams, made in the other order
        frames = list(m.frames.values())[::-1]
        m.frames.clear()
        for f in frames:
            m.frames[f.name] = f
    m.add_area_panel("A", [PanelLoadCase("P", 10.0)])
    tot, _ = beam_totals(m)
    assert [tot[b] for b in ("B1", "B2", "B3", "B4")] == pytest.approx([40.0] * 4, abs=1e-9)
    fl, _, _ = panel_loads_to_members(m)
    peak = max(max(ld.value_a, ld.value_b) for ld in fl["B1"])
    assert peak == pytest.approx(20.0, rel=0.03)  # q L / 2 at mid span (41 stations: 19.6)
    r = solve(m)
    assert base(r) == pytest.approx([0, 0, 160, 320, -320, 0], abs=1e-6)


def test_an_oblique_span_shares_by_the_strips_and_keeps_the_totals():
    m = floor(angle=30.0)
    m.add_area_panel("A", [PanelLoadCase("P", 10.0)])
    tot, rep = beam_totals(m)
    assert sum(tot.values()) == pytest.approx(160.0, rel=1e-5)
    assert tot["B2"] > tot["B1"] > 0  # mostly to the beams across X
    r = solve(m)
    assert base(r)[:3] == pytest.approx([0, 0, 160], rel=1e-5)
    assert not lost_warning(r)


def test_self_weight_goes_one_way_too():
    m = floor(density=25.0)  # 0.2 m x 25 kN/m3 = 5 kPa: 80 kN
    tot, rep = beam_totals(m)
    assert [tot.get(b, 0.0) for b in ("B1", "B2", "B3", "B4")] == pytest.approx([0, 40, 0, 40], abs=1e-9)
    (key,) = [k for k in rep if k.startswith("A (membrane")]
    assert rep[key]["P"] == pytest.approx((80.0, 80.0))
    assert base(solve(m))[2] == pytest.approx(80.0 + 4 * 4 * 0.1 * 25.0)  # + the beams' own weight


def test_a_patch_keeps_its_place_along_the_span():
    """A one-way strip is a simple span: a 1 m2 patch at x = 0.25 gives the moment of the real
    place of the load (My -12.5, Mx 100), unlike the nearest-beam rule."""
    m = floor()
    m.panel_loads["PL1"] = PanelLoad("PL1", [(0, 1, 0), (.5, 1, 0), (.5, 3, 0), (0, 3, 0)], "shells", None,
                                     [PanelLoadCase("P", 50.0)])
    tot, rep = beam_totals(m)
    assert (tot["B4"], tot["B2"]) == pytest.approx((50 * (1 - .25 / 4), 50 * .25 / 4))
    assert rep["PL1"]["P"] == pytest.approx((50.0, 50.0))
    r = solve(m)
    assert base(r) == pytest.approx([0, 0, 50, 100, -12.5, 0], abs=1e-6)
    assert not lost_warning(r)


def test_an_opening_carries_nothing():
    outline = [(0, 0, 0), (4, 0, 0), (4, 4, 0), (0, 4, 0)]
    m = floor(outline=outline)
    m.add_area([(1.5, 1.5, 0), (2.5, 1.5, 0), (2.5, 2.5, 0), (1.5, 2.5, 0)], None, name="H", type="Opening")
    m.add_area_panel("A", [PanelLoadCase("P", 10.0)])
    tot, rep = beam_totals(m)
    assert (tot["B2"], tot["B4"]) == pytest.approx((75.0, 75.0))
    assert rep["PL1"]["P"] == pytest.approx((150.0, 150.0))
    r = solve(m)
    assert base(r)[:3] == pytest.approx([0, 0, 150])
    assert not lost_warning(r)


def test_a_ramp_spans_along_its_horizontal_local_1():
    """Ramp y = z: local 1 = X (horizontal); 40 -> 0 kPa normal to it: Ry +320, Rz -320, all of it
    on the sloping beams B2 / B4."""
    m = floor(ramp=True, n=1)
    m.add_area_panel("A", [PanelLoadCase("P", 20.0, "Normal", True, 40.0, 0.0)])
    tot, rep = beam_totals(m)
    assert tot.get("B1", 0.0) == pytest.approx(0.0) and tot.get("B3", 0.0) == pytest.approx(0.0)
    assert rep["PL1"]["P"] == pytest.approx((160 * math.sqrt(8),) * 2)
    r = solve(m)
    assert base(r)[:3] == pytest.approx([0, 320, -320], abs=1e-6)
    # along the beams the pressure keeps its place: the moment of the real load, within the
    # line-load stations of the beams (41 per beam: -853.92, 0.07 %; 11 gave -861.4)
    assert base(r)[3] == pytest.approx(-853.333, rel=1e-3)
    assert not lost_warning(r)


def test_a_cantilever_past_the_last_beam_keeps_its_root_moment():
    """6 x 4 m floor on a 4 x 4 m frame, one-way along X: 80 kN of the 240 kN hang 1 m past
    the beam at x = 4; base My = -240 x 3 = -720 exactly (the force alone would give -640)."""
    outline = [(0, 0, 0), (6, 0, 0), (6, 4, 0), (0, 4, 0)]
    m = floor(outline=outline)
    m.areas["A"].mesh_divisions = (3, 2)
    m.add_area_panel("A", [PanelLoadCase("P", 10.0)])
    r = solve(m)
    assert base(r)[:5] == pytest.approx([0, 0, 240, 480, -720], abs=1e-6)
    assert not lost_warning(r)


def test_no_beam_across_the_span_is_a_check_model_error_and_warns():
    m = floor(beams=(0, 2))  # only B1 / B3, parallel to the span (X)
    m.add_area_panel("A", [PanelLoadCase("P", 10.0)])
    bad = [i for i in geometry_issues(m) if i.code == "MEMBRANE_NO_BEAMS"]
    assert len(bad) == 1 and "one-way" in bad[0].message and bad[0].severity == "error"
    m.areas["A"].angle = 90.0  # turned: B1 / B3 cross the span
    assert not [i for i in geometry_issues(m) if i.code == "MEMBRANE_NO_BEAMS"]
    m.shell_sections["A"].one_way_load = False  # two-way: the beams take it
    assert not [i for i in geometry_issues(m) if i.code == "MEMBRANE_NO_BEAMS"]


def test_one_way_on_a_shell_section_is_ignored_with_a_warning():
    ref = floor(one_way=False, model_type="ShellThick", n=4)
    ref.add_area_panel("A", [PanelLoadCase("P", 10.0)])
    m = floor(one_way=True, model_type="ShellThick", n=4)
    m.add_area_panel("A", [PanelLoadCase("P", 10.0)])
    r0, r1 = solve(ref), solve(m)
    assert base(r1) == pytest.approx(base(r0))
    assert [w for w in r1.am.warnings if "one-way load distribution applies to membrane" in w]
    assert not [w for w in r0.am.warnings if "one-way load distribution" in w]


def test_a_one_way_or_two_way_load_panel_keeps_its_own_distribution():
    """A panel drawn with its own distribution is not changed by the floor's setting."""
    m = floor()  # one-way along X
    m.add_area_panel("A", [PanelLoadCase("P", 10.0)], distribution="two_way")
    tot, _ = beam_totals(m)
    assert sorted(tot) == ["B1", "B2", "B3", "B4"]


def test_old_files_open_two_way(tmp_path):
    m = floor(one_way=False)
    p = tmp_path / "old.ssj.json"
    m.to_json(str(p))
    import json
    d = json.loads(p.read_text())
    for s in d["shell_sections"].values() if isinstance(d["shell_sections"], dict) else d["shell_sections"]:
        s.pop("one_way_load", None)
    p.write_text(json.dumps(d))
    assert Model.from_json(str(p)).shell_sections["A"].one_way_load is False


@pytest.mark.parametrize("path", ["tests/verification/data/etabs/Example05.e2k",
                                  "tests/verification/data/etabs/tables/Example 05.ETABS.tables.txt"])
def test_import_reads_the_one_way_option(path):
    """Both the text model (ONEWAYLOADDIST "Yes", modifiers on a second SHELLPROP line) and the
    database tables (OneWayLoad=Yes) give the membrane PLANK1 one-way, f11 0.01."""
    from structstudio.io import import_model
    r = import_model(path)
    m = getattr(r, "model", r)
    s = m.shell_sections["PLANK1"]
    assert (s.model_type, s.one_way_load) == ("Membrane", True)
    assert s.modifiers.f11 == pytest.approx(0.01)
    assert m.shell_sections["SLAB1"].one_way_load is False


def test_the_span_arrow_is_drawn_for_membrane_floors_only():
    pytest.importorskip("vtk")
    from structstudio.app.scene import _one_way_span_actor
    m = floor()
    assert _one_way_span_actor(m, list(m.areas.values())) is not None
    # (2026-12-05) a two-way membrane floor gets crossed double arrows (told from a shell)
    m.shell_sections["A"].one_way_load = False
    assert _one_way_span_actor(m, list(m.areas.values())) is not None
    m.shell_sections["A"].model_type = "ShellThin"  # a shell floor: no arrow
    assert _one_way_span_actor(m, list(m.areas.values())) is None
