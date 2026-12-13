"""Deep CP01-04: signed transfer, coverage, physical units and warning parity."""
import math

import numpy as np
import pytest

from structstudio import Model, analyze
from structstudio.mesh.panel_loads import panel_loads_to_members
from structstudio.model import FIXED, FrameSection, ShellSection
from structstudio.model.objects import PanelLoad, PanelLoadCase
from structstudio.results.equilibrium import panel_rows


def _ramp(model_type="Membrane", angle=0., holes=()):
    m = Model("ramp", "kN m C")
    m.add_material("S", E=200e6, nu=.3, weight_density=0., type="Steel")
    m.add_frame_section(FrameSection.general("F", "S", A=.018, I33=.0002, I22=.0002, J=.0003))
    m.add_shell_section(ShellSection("S1", "S", thickness=.2, model_type=model_type))
    a = math.radians(angle)

    def xyz(x, y):
        return (x * math.cos(a) - y * math.sin(a) - (1 if angle else 0),
                x * math.sin(a) + y * math.cos(a) + (3 if angle else 0), .75 * y + (2 if angle else 0))

    corners = [m.add_point(*xyz(x, y), restraints=FIXED) for x, y in [(0, 0), (4, 0), (4, 4), (0, 4)]]
    for i in range(4):
        m.add_frame(corners[i], corners[(i + 1) % 4], "F", auto_end_offsets=False)
    ramp = m.add_area(corners, "S1", name="A", type="Ramp")
    ramp.mesh_divisions = (1, 1)
    for n, (x, y, X, Y) in enumerate(holes):
        ids = [m.add_point(*xyz(u, v), restraints=FIXED) for u, v in [(x, y), (X, y), (X, Y), (x, Y)]]
        m.add_area(ids, "S1", name=f"opening{n}", type="Opening")
    m.add_load_pattern("P", "Other")
    m.add_linear_static_case("P")
    return m, xyz


def _vary(a, b):
    return PanelLoadCase("P", (a + b) / 2., "Normal", True, a, b)


def _check(r, expected, pair, ok=True):
    f = r.U.factor("force") / 1000
    row = panel_rows(r)[0]
    assert r.base_reactions("P")[:3] * f == pytest.approx(expected, abs=1e-6, rel=1e-7)
    assert [row["Applied"] * f, row["Carried"] * f] == pytest.approx(pair, abs=1e-6, rel=1e-7)
    assert row["OK"] is ok
    assert any("of the load is not applied" in w for w in r.am.warnings) != ok
    return row


@pytest.mark.parametrize("unit", ["kN m C", "N mm C", "kip in F", "kgf cm C", "tonf m C"])
@pytest.mark.parametrize("delta", [-.001, 0., .001])
def test_cp01_opening_before_cancellation(unit, delta):
    m, _ = _ramp(holes=[(1., .5, 3., 1.5)])
    m.add_area_panel("A", [_vary(20., -20. + delta)])
    # Whole 20 m2 ramp, less 2.5 m2 hole at y=1. Normal is (0,-.6,.8).
    p = 20. * delta / 2 - 2.5 * (10. + delta / 4)
    _check(analyze(m.convert_units(unit)), [0., .6 * p, -.8 * p], [p, p])


@pytest.mark.parametrize("angle", [0., 37.])
def test_cp01_overlapping_reversed_and_edge_openings_take_union(angle):
    holes = [(1., .5, 2.5, 1.5), (3., .5, 1.5, 1.5), (3.5, .5, 5., 1.5)]
    m, _ = _ramp(angle=angle, holes=holes)
    m.add_area_panel("A", [_vary(20., -20.)])
    frames, _, report = panel_loads_to_members(m)
    expected = -2.5 * 1.25 * 10.
    assert next(iter(report.values()))["P"] == pytest.approx([expected, expected])
    assert frames


@pytest.mark.parametrize("dist", ["shells", "one_way", "two_way"])
def test_cp02_missing_per_direction_does_not_cancel(dist):
    m, xyz = _ramp()
    pts = [xyz(x, y) for x, y in [(5, 0), (9, 0), (9, 4), (5, 4)]]
    m.panel_loads["PL"] = PanelLoad("PL", pts, dist, (1, 0, 0) if dist == "one_way" else None,
                                   [PanelLoadCase("P", 10., "X"), PanelLoadCase("P", -10., "Y")])
    row = _check(analyze(m), [0., 0., 0.], [0., 0.], ok=False)
    assert row["Missing"] == pytest.approx(400.)
    assert row["AppliedXYZ"] == pytest.approx([200., -200., 0.])
    assert row["CarriedXYZ"] == pytest.approx([0.] * 3)
    assert len(row["Items"]) == 2 and all(not i["OK"] for i in row["Items"])


@pytest.mark.parametrize("mt", ["Membrane", "ShellThick"])
def test_cp02_uncovered_couple_detected_even_if_net_force_matches(mt):
    m, xyz = _ramp(mt)
    pts = [xyz(x, y) for x, y in [(0, 0), (4, 0), (4, 8), (0, 8)]]
    m.panel_loads["PL"] = PanelLoad("PL", pts, "shells", None, [_vary(-30., 10.)])
    r = analyze(m)
    row = _check(r, [0., -240., 320.], [-400., -400.], ok=False)
    assert row["Missing"] == pytest.approx(20 * 10 / 2)
    assert row["Items"][0]["Bounds"][0][1] == pytest.approx(4.)
    if mt == "ShellThick":
        # Integrate (y, .75 y) cross the base force on the supported part.
        assert r.base_reaction_envelope("P").max[3] == pytest.approx(1.25 * 20 * 4 * (30 + 2 * 10) / 6, abs=1e-5)


@pytest.mark.parametrize("sign", [1., -1.])
@pytest.mark.parametrize("top", [-20., -19.999])
def test_cp03_triangle_transfers_both_signed_parts(sign, top):
    m, xyz = _ramp()
    pts = [xyz(x, y) for x, y in [(0, 0), (4, 0), (0, 4)]]
    m.panel_loads["PL"] = PanelLoad("PL", pts, "shells", None, [_vary(sign * 10., sign * top)])
    p = sign * 10 * (20. + top) / 3.
    r = analyze(m)
    _check(r, [0., .6 * p, -.8 * p], [p, p])
    # The zero resultant must not erase both signs of the underlying force field.
    frame_loads, _, _ = panel_loads_to_members(m)
    vals = [v.value_a for group in frame_loads.values() for v in group]
    assert min(vals) < 0 < max(vals)


@pytest.mark.parametrize("unit", ["N mm C", "kgf cm C"])
def test_cp04_no_false_alarm_on_rotated_fully_carried_couple(unit):
    m, _ = _ramp(angle=37.)
    m.add_area_panel("A", [_vary(20., -20.)])
    _check(analyze(m.convert_units(unit)), [0.] * 3, [0.] * 2)


def test_cp02_overlap_cannot_hide_an_equal_gap():
    # A duplicate receiving half and an uncovered half would give equal scalar totals.
    from structstudio.mesh.panel_balance import coverage
    from structstudio.mesh.panel_loads import polygon_frame
    poly = np.array([[0, 0, 0], [4, 0, 0], [4, 4, 0], [0, 4, 0]], float)
    half = poly * np.array([.5, 1., 1.])
    total, lost, extra, bounds = coverage(polygon_frame(poly), poly, lambda p: 10., [(half, []), (half, [])])
    assert (total, lost, extra) == pytest.approx((160., 80., 80.))
    assert bounds[0] == pytest.approx([2., 0., 0.])
    assert bounds[1] == pytest.approx([4., 4., 0.])


def test_cp03_faceted_sector_force_on_sloped_plane():
    from structstudio.mesh.panel_loads import distribute
    n, radius = 18, 4.
    a = np.linspace(0., math.pi / 2., n + 1)
    x, y = radius * np.cos(a), radius * np.sin(a)
    poly = np.vstack([[0., 0., 0.], np.column_stack([x, y, .75 * y])])
    ends = {"first": (poly[0], poly[1]), "last": (poly[0], poly[-1])}
    load = dict(varying=True, z0=0., z1=3., value_lower=10., value_upper=-20.)
    result = distribute(poly, "two_way", None, load, (0., -.6, .8), ends)
    # The polygon represents a circular edge by straight chords, so sum the
    # exact linear pressure on each of the 18 equal-area triangular facets.
    area = .5 * radius**2 * math.sin(math.pi / (2 * n)) * 1.25
    q = 10. - 30. * y / radius
    expected = area * sum(10. + q[i] + q[i + 1] for i in range(n)) / 3.
    assert result.applied_total == pytest.approx(expected, abs=1e-6, rel=1e-7)
    assert result.carried_total == pytest.approx(expected, abs=1e-6, rel=1e-7)
