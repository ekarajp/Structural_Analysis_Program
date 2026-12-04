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
    assert len(acts) == 2  # the light band and its arrows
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
