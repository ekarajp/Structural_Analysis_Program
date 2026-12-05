"""One-way membrane floors (2026-12-04): floor edges outside a beam along the span cantilever
sideways to that beam (force + root moment, info note); an inner band with no beam across
the span is not carried (warning); the drawn bands come from the same layout as the loads
and their areas are the areas the loads use."""
import re

import numpy as np
import pytest

from structstudio import analyze
from structstudio.app.templates import new_building
from structstudio.model.objects import PanelLoadCase
from structstudio.mesh import panel_loads as pl

from test_rigid_links import _bay, _area


def _one_way_bay():
    m = _bay(model_type="Membrane")
    m.shell_sections[m.areas["F1"].section].one_way_load = True
    return m


def _edge_forces():
    out = {}
    for t in pl.EDGE_NOTES:
        b = re.search(r"from beam (\S+) ", t).group(1)
        out[b] = float(re.search(r"\): ([-0-9.eE+]+) to that beam", t).group(1))
    return out


def test_edge_strips_carried_by_the_edge_beams_with_info():
    m = _one_way_bay()
    m.add_area_load("F1", "Live", 2.0)
    r = analyze(m)
    assert abs(r.base_reactions("Live")[2] - 2.0 * _area(m, "F1")) < 1e-6
    assert not any("no beam across the span" in w for w in r.am.warnings)
    infos = [i for i in r.am.info if "cantilevering sideways" in i]
    assert any("beam B1" in i for i in infos) and any("beam B2" in i for i in infos)
    assert all("root moment" in i for i in infos)


def test_drawn_edge_bands_are_the_loaded_areas():
    m = _one_way_bay()
    lay = pl.one_way_layout(m, "F1")
    assert lay is not None and not lay.gaps
    bands = {b: a for b, _, a, _ in lay.edges}
    assert set(bands) == {"B1", "B2"}
    assert abs(bands["B1"] - 7.0 * 0.5) < 1e-9 and abs(bands["B2"] - 7.0 * 0.5) < 1e-9
    m.add_area_load("F1", "Live", 2.0)
    pl.panel_loads_to_members(m)
    # (the self weight of the floor gives its own notes: the Live pattern is the 2.0 one)
    for b, a in bands.items():
        vals = [float(x) for t in pl.EDGE_NOTES if f"beam {b} " in t
                for x in re.findall(r"\): ([-0-9.eE+]+) to that beam", t)]
        assert any(abs(abs(v) - 2.0 * a) < 1e-3 * 2.0 * a for v in vals), (b, vals, a)
    # an arrow from the beam (offset 0.35 out of the grid) to the free edge
    for b, _, _, (p0, p1) in lay.edges:
        assert abs(abs(p1[1] - p0[1]) - 0.15) < 1e-9
        assert (p1[1] < p0[1]) if b == "B1" else (p1[1] > p0[1])


def _gap_floor():
    """A 6 x 10 one-way floor (span X) with beams across the span only for y in 0..4 and
    6..10: the band 4..6 between the beams along the span at y = 4 and y = 6 is not carried."""
    m = new_building(x_spacings=(6,), y_spacings=(4, 2, 4), story_heights=(3.0,), grid_only=False)
    for n in [n for n, a in m.areas.items()]:
        del m.areas[n]
    sec = next(iter(m.shell_sections.values()))
    sec.model_type = "Membrane"
    sec.one_way_load = True
    pts = [m.add_point(x, y, 3.0).name for x, y in ((0, 0), (6, 0), (6, 10), (0, 10))]
    m.add_area(pts, sec.name, type="Floor")
    # the beams across the span (along y) between y = 4 and 6 removed
    for fn, f in list(m.frames.items()):
        a, b = m.points[f.point_i].xyz, m.points[f.point_j].xyz
        if f.type == "Beam" and abs(a[0] - b[0]) < 1e-9 and min(a[1], b[1]) > 3.9 and max(a[1], b[1]) < 6.1:
            del m.frames[fn]
    return m


def test_inner_gap_not_carried_and_drawn_red_with_its_area():
    m = _gap_floor()
    fl = next(n for n, a in m.areas.items() if a.type == "Floor")
    lay = pl.one_way_layout(m, fl)
    assert lay is not None and lay.gaps and not lay.edges
    gap = sum(a for _, a in lay.gaps)
    assert abs(gap - 6.0 * 2.0) < 1e-9
    m.add_area_load(fl, "Live", 2.0)
    _, _, rep = pl.panel_loads_to_members(m)
    applied, carried = next(v["Live"] for v in rep.values() if "Live" in v)  # (the area load's panel)
    assert abs((applied - carried) - 2.0 * gap) < 1e-6 * applied
    assert any("no beam across the span" in t for t in pl.NOTES)


def test_two_way_has_no_layout():
    m = _bay(model_type="Membrane")
    assert pl.one_way_layout(m, "F1") is None


def test_scene_draws_the_bands():
    pytest.importorskip("vtk")
    from structstudio.app import scene
    m = _one_way_bay()
    acts = scene._one_way_band_actors(m, [m.areas["F1"]])
    assert len(acts) == 1  # the arrows (the floor keeps its colour)
    m = _gap_floor()
    fl = [a for a in m.areas.values() if a.type == "Floor"]
    acts = scene._one_way_band_actors(m, fl)
    assert len(acts) == 2  # the red band and its hatch


def test_layout_cached_and_follows_model_changes():
    m = _one_way_bay()
    a = pl.one_way_layout(m, "F1")
    assert pl.one_way_layout(m, "F1") is a  # cached
    del m.frames["B1"]  # the edge beam gone: that edge has nothing (inner side stays carried)
    b = pl.one_way_layout(m, "F1")
    assert b is not a
    assert [e[0] for e in b.edges] == ["B2"] and b.gaps
    assert abs(sum(g[1] for g in b.gaps) - 7.0 * 0.5) < 1e-9


def test_codex_control_beam_far_beyond_cut_off_cross_beams_still_not_carried():
    # a beam along the span 2 m past the end of the beams across: the band between is a gap
    m = _gap_floor()
    fl = next(n for n, a in m.areas.items() if a.type == "Floor")
    lay = pl.one_way_layout(m, fl)
    assert not lay.edges


def _bay_keep(keep):
    m = _one_way_bay()
    for b in ("B1", "B2", "B3", "B4"):
        if b not in keep:
            del m.frames[b]
    return m


def test_no_beam_across_the_span_whole_floor_red_and_said():
    m = _bay_keep(("B1", "B2"))  # only the beams along the span (X)
    lay = pl.one_way_layout(m, "F1")
    assert lay.no_beam_across and not lay.edges and not lay.cantilevers
    assert abs(sum(a for _, a in lay.gaps) - 7.0 * 6.0) < 1e-9
    m.add_area_load("F1", "Live", 2.0)
    pl.panel_loads_to_members(m)
    notes = [t for t in pl.NOTES if "no beam across its span anywhere" in t]
    assert any(t.startswith("F1, Live:") and "84 not carried" in t and "+ 90" in t for t in notes)
    from structstudio.app import scene
    assert len(scene._one_way_band_actors(m, [m.areas["F1"]])) == 2  # red fill + hatch
    assert scene._one_way_span_actor(m, [m.areas["F1"]]) is not None  # the span still shown (why)


def test_not_carried_bands_said_one_by_one():
    m = _bay_keep(("B3", "B4"))  # beams across the span only, the 0.5 m edges past their ends
    m.add_area_load("F1", "Live", 2.0)
    pl.panel_loads_to_members(m)
    notes = [t for t in pl.NOTES if t.startswith("F1, Live:") and "not carried, between" in t]
    assert len(notes) == 2
    assert any("(3, -0.5, 3) and (3, 0, 3)" in t for t in notes)
    assert any("(3, 5, 3) and (3, 5.5, 3)" in t for t in notes)
    assert all(re.search(r": 7 not carried", t) for t in notes)


def test_cantilever_along_the_span_drawn_with_its_area_and_no_double_arrow():
    # a floor only past beam B4 (x = 6.35 real axis) along the span X: a cantilever to it
    m = _one_way_bay()
    ar = m.areas["F1"]
    ar.points = [m.add_point(x, y, 3.0).name for x, y in ((6.35, 0.5), (8.35, 0.5), (8.35, 4.5), (6.35, 4.5))]
    lay = pl.one_way_layout(m, "F1")
    assert not lay.spanning and not lay.gaps
    assert [c[0] for c in lay.cantilevers] == ["B4"]
    assert abs(lay.cantilevers[0][2] - 2.0 * 4.0) < 1e-9
    p_beam, p_free = lay.cantilevers[0][3]
    assert abs(p_beam[0] - 6.35) < 1e-9 and abs(p_free[0] - 8.35) < 1e-9
    m.add_area_load("F1", "Live", 2.0)
    r = analyze(m)
    assert abs(r.base_reactions("Live")[2] - 2.0 * 8.0) < 1e-6
    from structstudio.app import scene
    assert scene._one_way_span_actor(m, [m.areas["F1"]]) is None  # its own arrow, not "spans between"
    assert len(scene._one_way_band_actors(m, [m.areas["F1"]])) == 1


def test_spanning_floor_keeps_the_double_arrow():
    m = _one_way_bay()
    assert pl.one_way_layout(m, "F1").spanning
    from structstudio.app import scene
    assert scene._one_way_span_actor(m, [m.areas["F1"]]) is not None


def _corner_balcony():
    """A 2.5 x 2.5 m two-way membrane balcony at the corner of a bay, on two cantilever
    beams at 90 degrees (along its two inner edges)."""
    m = new_building(x_spacings=(6,), y_spacings=(5,), story_heights=(3.0,), grid_only=False)
    sec = next(x for x in m.shell_sections.values() if x.type == "Slab")
    sec.model_type = "Membrane"
    bs = next(f.section for f in m.frames.values() if f.type == "Beam")
    c = next(p.name for p in m.points.values() if abs(p.x - 6) < 1e-9 and abs(p.y) < 1e-9 and abs(p.z - 3) < 1e-9)
    e1, e2 = m.add_point(8.5, 0, 3.0).name, m.add_point(6, -2.5, 3.0).name
    m.add_frame(c, e1, bs, type="Beam", name="BX")
    m.add_frame(c, e2, bs, type="Beam", name="BY")
    m.add_area([(6, -2.5, 3.0), (8.5, -2.5, 3.0), (8.5, 0, 3.0), (6, 0, 3.0)], sec.name, name="K1", type="Floor")
    return m


def test_two_way_corner_balcony_arrows_to_both_beams():
    m = _corner_balcony()
    lay = pl.two_way_layout(m, "K1")
    assert lay is not None and not lay.spanning
    got = {c[0]: c for c in lay.cantilevers}
    assert set(got) == {"BX", "BY"}
    (fx, (bx0, bx1), sx), (fy, (by0, by1), sy) = got["BX"], got["BY"]
    assert bx1[1] < bx0[1] and abs(bx1[0] - bx0[0]) < 1e-6  # from BX (y = 0) out to -y
    assert by1[0] > by0[0] and abs(by1[1] - by0[1]) < 1e-6  # from BY (x = 6) out to +x
    assert abs(sx + sy - 1.0) < 1e-6
    from structstudio.app import scene
    assert scene._one_way_span_actor(m, [m.areas["K1"]]) is None  # no 2-way cross: it only cantilevers
    assert len(scene._one_way_band_actors(m, [m.areas["K1"]])) == 1  # the two arrows


def test_two_way_spanning_floor_has_the_cross_and_shell_floor_nothing():
    m = _bay(model_type="Membrane")
    lay = pl.two_way_layout(m, "F1")
    assert lay.spanning and not lay.cantilevers  # 0.5 m edges: small, not drawn
    from structstudio.app import scene
    assert scene._one_way_span_actor(m, [m.areas["F1"]]) is not None
    m = _bay(model_type="ShellThick")
    assert pl.two_way_layout(m, "F1") is None
    assert scene._one_way_span_actor(m, [m.areas["F1"]]) is None
    assert scene._one_way_band_actors(m, [m.areas["F1"]]) == []


def test_arrow_heads_are_seen():
    from structstudio.app import scene
    m = _bay(model_type="Membrane")
    assert abs(scene._arrow_head(m, 4.0) - 0.6) < 1e-12  # 15 % of a long arrow
    assert abs(scene._arrow_head(m, 0.8) - 0.15) < 1e-12  # at least 0.15 m
    assert scene._arrow_head(m, 0.3) <= 0.4 * 0.3 + 1e-12


def _issues(m):
    from structstudio.model.checks import geometry_issues
    return [g for g in geometry_issues(m) if g.code == "ONE_WAY_NOT_CARRIED"]


def test_check_model_warns_of_not_carried_bands_before_the_run():
    assert not _issues(_one_way_bay())  # all carried
    m = _bay_keep(("B3", "B4"))  # the 0.5 m edges past the ends of the beams across
    iss = _issues(m)
    assert len(iss) == 1 and iss[0].severity == "warning" and iss[0].areas == ["F1"]
    assert "3.5" not in iss[0].message and "7 m2 (17 %) in 2 band(s)" in iss[0].message
    # no beam across at all: the error MEMBRANE_NO_BEAMS says it, not this warning
    assert not _issues(_bay_keep(("B1", "B2")))


def _panel_on(m):
    P = [m.points[p].xyz for p in m.areas["F1"].points]
    m.add_panel_load(P, "one_way", span_dir=(1, 0, 0), loads=[PanelLoadCase("Live", 2.0)])
    return next(iter(m.panel_loads))


def test_drawn_one_way_panel_layout_bands_and_check():
    m = _bay(model_type="ShellThick")
    pn = _panel_on(m)
    lay = pl.panel_one_way_layout(m, pn)
    assert sorted(e[0] for e in lay.edges) == ["B1", "B2"] and not lay.gaps
    from structstudio.app import scene
    acts = scene.build_panel_actors(m)
    assert len(acts) == 2 + 1  # fill + outline, the edge arrows
    assert not _issues(m)
    for b in ("B3", "B4"):  # nothing across its span
        del m.frames[b]
    lay = pl.panel_one_way_layout(m, pn)
    assert lay.no_beam_across
    iss = _issues(m)
    assert len(iss) == 1 and "no beam across its span at all" in iss[0].message
    assert len(scene.build_panel_actors(m)) == 2 + 2  # + the red band and its hatch


def test_visibility_switches_for_arrows_and_red_hatch():
    from structstudio.app import scene
    from structstudio.app.display import GROUPS, DisplayOptions
    vis = dict(GROUPS)["Object Visibility"]
    keys = [k for k, _ in vis]
    assert "one_way_span" in keys and "membrane_gaps" in keys
    assert DisplayOptions().one_way_span and DisplayOptions().membrane_gaps
    m = _bay_keep(("B3", "B4"))  # spanning + two red edge bands
    fl = [m.areas["F1"]]
    assert len(scene._one_way_band_actors(m, fl, arrows=False)) == 2  # red fill + hatch
    assert len(scene._one_way_band_actors(m, fl, gaps=False)) == 1  # the arrows (0.15 m past B3 / B4)
    assert scene._one_way_band_actors(m, fl, arrows=False, gaps=False) == []
    m = _one_way_bay()
    assert len(scene._one_way_band_actors(m, [m.areas["F1"]])) == 1
    assert scene._one_way_band_actors(m, [m.areas["F1"]], arrows=False) == []
