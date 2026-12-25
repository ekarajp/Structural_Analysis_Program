"""(2026-12-16, owner's ask) A membrane floor - a deck / precast floor among them - rests on the
walls under it as on beams: the top edge of a wall in the floor's plane takes the floor's
loads (one-way strips that reach it, the tributary part of a two-way floor) as nodal loads
along that edge.  A wall standing on the floor does not carry it.

The bay: 6 m (X) x 5 m (Y), one storey of 3 m; the beam on grid x = 6 taken away and a wall
put there instead (base to the floor)."""
import copy
import json
import os
import sys

import pytest
from _deck_catalogs import only

from structstudio import analyze
from structstudio.app.templates import new_building
from structstudio.design import deck_check as DC
from structstudio.mesh import panel_loads as pl
from structstudio.model import deck as D

sys.path.insert(0, os.path.dirname(__file__))


def _bay(one_way=True, wall=True, wall_above=False):
    m = new_building(x_spacings=(6.0,), y_spacings=(5.0,), story_heights=(3.0,), grid_only=False)
    sec = m.shell_sections[m.areas["F1"].section]
    sec.model_type, sec.one_way_load = "Membrane", one_way
    if wall:
        for f in list(m.frames.values()):
            a, b = m.points[f.point_i], m.points[f.point_j]
            if f.type == "Beam" and abs(a.x - 6) < 1e-9 and abs(b.x - 6) < 1e-9:
                del m.frames[f.name]
        p = [m.add_point(6, 0, 0).name, m.add_point(6, 5, 0).name, m.add_point(6, 5, 3).name,
             m.add_point(6, 0, 3).name]
        m.add_area(p, "W20", type="Wall")
    if wall_above:  # a parapet standing on the floor's edge at x = 0 (the beam there stays)
        p = [m.add_point(0, 0, 3).name, m.add_point(0, 5, 3).name, m.add_point(0, 5, 4).name,
             m.add_point(0, 0, 4).name]
        m.add_area(p, "W20", type="Wall")
    for pt in m.points.values():
        if abs(pt.z) < 1e-9:
            pt.restraints = (True,) * 6
    m.add_area_load("F1", "Live", 2.0)
    return m


def _split(m, r):
    out = {}
    for row in r.joint_reactions("Live"):
        x = round(m.points[row["Point"]].x, 3)
        out[x] = out.get(x, 0.0) + row["FZ"]
    return out


def test_wall_tops():
    m = _bay(wall_above=True)
    tops = pl.wall_tops(m)
    # the wall under the floor (its top at the floor) and the parapet's top (z 4, no floor
    # there) - never the parapet's foot on the floor
    assert sorted(tops) == ["@wall:W1:2", "@wall:W2:2"]
    assert all(min(a[2], b[2]) == pytest.approx(4.0) for n, (a, b) in tops.items() if "W2" in n)
    a, b = tops["@wall:W1:2"]
    assert {tuple(a), tuple(b)} == {(6.0, 0.0, 3.0), (6.0, 5.0, 3.0)}
    assert pl.is_wall_support("@wall:W1:2") and pl.wall_of_support("@wall:W1:2") == "W1"


@pytest.mark.parametrize("one_way", [True, False])
def test_the_wall_takes_its_share(one_way):
    m = _bay(one_way)
    r = analyze(m)
    assert r.base_reactions("Live")[2] == pytest.approx(60.0)
    assert not any("not carried" in w or "no mesh nodes" in w for w in r.am.warnings)
    s = _split(m, r)
    # one way (span along X): each end half; two way: about half too (a 6 x 5 bay, the two
    # long sides carry the trapezoids, the ends the triangles - here a wall on one end, beams
    # on the other three sides)
    assert s[6.0] == pytest.approx(30.0, rel=0.02 if one_way else 0.1)
    assert s[0.0] + s[6.0] == pytest.approx(60.0)


def test_one_way_floor_on_a_wall_is_carried_and_drawn_so():
    m = _bay(True)
    assert pl.membrane_floors_without_beams(m) == []
    lay = pl.one_way_layout(m, "F1")
    assert lay is not None and not lay.gaps and lay.spanning


def test_a_wall_standing_on_the_floor_carries_nothing():
    m = _bay(one_way=True, wall=False, wall_above=True)
    r = analyze(m)
    assert r.base_reactions("Live")[2] == pytest.approx(60.0)
    s = _split(m, r)
    assert s[0.0] == pytest.approx(30.0, rel=0.02) and s[6.0] == pytest.approx(30.0, rel=0.02)
    pl.panel_loads_to_members(m)
    assert pl.WALL_LOADS == []


def test_deck_rests_on_the_wall(tmp_path, monkeypatch):
    from test_deck_precast_20261216 import DECK_CAT
    (tmp_path / "deck.json").write_text(json.dumps(DECK_CAT), encoding="utf-8")
    only(monkeypatch, tmp_path, tmp_path)
    m = _bay(True)
    path, cat = D.catalogs()[0]
    d = D.deck_from_product(cat, cat["products"][0], "1.00 mm", 70.0, m.units, path)
    sec = copy.deepcopy(m.shell_sections[m.areas["F1"].section])
    sec.name, sec.deck = "DK", d
    D.apply_deck(m, sec)
    m.shell_sections["DK"] = sec
    m.areas["F1"].section = "DK"
    lay = DC.deck_layout(m, "F1")
    pc = lay.panels[0].pieces[0]
    assert sorted(DC.support_text(f) for f in pc.supports)[1] == "wall W1"
    beam = next(f for f in pc.supports if not pl.is_wall_support(f))
    tw = m.shell_sections["W20"].thickness
    assert pc.clear == pytest.approx(6.0 - 0.5 * m.frame_sections[m.frames[beam].section].t2 - 0.5 * tw)
    cs = DC.deck_checks(m)
    assert cs and all(c.status in ("OK", "NG", "No capacity") for c in cs)
