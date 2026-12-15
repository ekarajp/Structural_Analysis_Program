"""(2026-12-15) A beam's bars placed by hand: placed at a section (as long as that section's bars)
or with a length of their own (on past a support if so long), each end straight or hooked 90 /
180 degrees down, up or in.  The answers here come from the geometry of the test beams (spans 6 m,
B30x60, cover 30 mm, RB9 stirrups, DB16 / DB20 bars) and ACI 318-19 25.2.1 / 25.3.1, worked by hand."""
import math
import os
import sys

import numpy as np
import pytest
from PySide6 import QtWidgets

sys.path.insert(0, os.path.dirname(__file__))
from test_rebar_qa import _model  # noqa: E402
from test_beam_rebar import _bars, _span  # noqa: E402

from structstudio import Model  # noqa: E402
from structstudio.model.beam_rebar import (BeamBar, auto_tag_spans, bottom_layout, copy_to_spans,  # noqa: E402
                                           hand_bar_problems, hand_extent, line_hand_bars, read_span,
                                           section_at, span_problems, write_span, zone_layout)
from structstudio.model.reinforcement import longitudinal_sizes, missing_data  # noqa: E402


@pytest.fixture(scope="module")
def app():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _two(bars, rev=False, xs=(0, 6, 12)):
    m = _model(xs=xs, cols=xs)
    if rev:
        f = m.frames["B0"]
        f.point_i, f.point_j = f.point_j, f.point_i
    r = _bars()
    r.hand_bars = list(bars)
    write_span(m, _span(m, "B0"), r)
    write_span(m, _span(m, "B6"), _bars())
    return m


def _msgs(m):
    return [msg for _k, _f, msg in hand_bar_problems(m, _span(m, "B0").line)]


# ------------------------------------------------------------------------------- the model
def test_where_a_bar_runs():
    m = _two([BeamBar(0.15, 0.0, "DB20", zone="start"), BeamBar(-0.15, 0.0, "DB20", zone="mid"),
              BeamBar(-0.2, 0.05, "DB16", start=-2.5, end=4.0)])
    sp = _span(m, "B0")
    r = read_span(m, sp)
    # a top bar at section "start": as the start support's top bars (L/4 at an end support: 1.5 m)
    assert dict((k, (a, b)) for k, a, b in zone_layout(m, sp, r))["start"] == (0.0, 1.5)
    assert hand_extent(m, sp, r, r.hand_bars[0]) == (0.0, 1.5)
    # a bottom bar at the midspan: as the midspan's bottom bars (cut L/8 = 0.75 m from each support)
    assert dict((k, (a, b)) for k, a, b in bottom_layout(m, sp, r))["mid"] == (0.75, 5.25)
    assert hand_extent(m, sp, r, r.hand_bars[1]) == (0.75, 5.25)
    # its own length: from the middle of the span (3 m) - on past the support at 6 m into B6
    assert hand_extent(m, sp, r, r.hand_bars[2]) == (0.5, 7.0)
    cut = section_at(m, sp.line, 6.5)  # (in B6: the bar of B0 is there)
    assert [e["i"] for e in cut["hand"]] == [2] and cut["span"].frames == ["B6"]


def test_saved_reversed_and_in_other_units():
    bar = BeamBar(0.2, 0.06, "DB20", start=-2.5, end=1.0, end_hook="90", end_dir="in")
    assert bar.flipped().flipped() == bar
    m = _two([bar])
    # (a frame drawn the other way carries it mirrored - the same bar, the same place in 3D)
    from structstudio.app.rebar_3d import model_bars
    pts = [b[0] for b in model_bars(m).long if b[3] == "DB20"][0]
    m2 = _two([bar], rev=True)
    assert m2.frames["B0"].rebar.hand_bars[0] == bar.flipped()
    assert read_span(m2, _span(m2, "B0")).hand_bars == [bar]
    pts2 = [b[0] for b in model_bars(m2).long if b[3] == "DB20"][0]
    assert np.allclose(pts[[0, -1]], pts2[[0, -1]], atol=1e-9)
    # saved and opened, and in other units: the same (in metres)
    m3 = Model.from_json(m.to_json())
    assert read_span(m3, _span(m3, "B0")).hand_bars == [bar]
    for units in ("N mm", "kip in"):
        mu = m.convert_units(units)
        L = mu.units.factor("length")
        b = read_span(mu, _span(mu, "B0")).hand_bars[0]
        assert (b.y2 * L, b.y3 * L, b.start * L, b.end * L) == pytest.approx((0.2, 0.06, -2.5, 1.0), abs=1e-9)
        e = line_hand_bars(mu, _span(mu, "B0").line)[0]
        assert (e["a"] * L, e["b"] * L) == pytest.approx((0.5, 4.0), abs=1e-9)


def test_its_size_is_counted_and_a_size_is_needed():
    r = _bars()
    r.hand_bars = [BeamBar(0.0, 0.0, "DB25", start=-1, end=1)]
    assert "DB25" in longitudinal_sizes("Beam", r)
    r.hand_bars = [BeamBar(0.0, 0.0, "", start=-1, end=1)]
    assert "size of some bars placed by hand" in missing_data("Beam", r)


def test_what_is_wrong_with_a_bar():
    # the section: b 300, h 600, cover 30, RB9 - a DB16's centre at most 300 - 30 - 9 - 8 = 253 mm
    # up / down and 150 - 47 = 103 mm across; the corner bars' centres at (+-253, +-103) mm
    assert _msgs(_two([BeamBar(0.253, 0.103, "DB16", start=-1, end=1)])) == \
        ["Span B0: bar by hand 1 - on a bar of the section (they overlap)"]
    assert _msgs(_two([BeamBar(0.0, 0.104, "DB16", start=-1, end=1)])) == \
        ["Span B0: bar by hand 1 - outside the stirrups in Span B0 (its centre at most 253 mm up / down and "
         "103 mm across)"]
    assert _msgs(_two([BeamBar(0.0, 0.0, "DB99", start=-1, end=1)])) == \
        ["Span B0: bar by hand 1 - bar size DB99 is not defined (Define > Reinforcing Bar Sizes)"]
    assert _msgs(_two([BeamBar(0.0, 0.0, "DB16", start=1, end=1)])) == \
        ["Span B0: bar by hand 1 - no length (its end is not past its start)"]
    # past the end of the line: the line starts at 0, the column there 0.4 wide - 0.2 m of room
    assert _msgs(_two([BeamBar(0.0, 0.0, "DB16", start=-3.19, end=0)])) == []
    assert _msgs(_two([BeamBar(0.0, 0.0, "DB16", start=-3.21, end=0)])) == \
        ["Span B0: bar by hand 1 - runs past the end of the beam line"]
    # two by hand: the least clear gap max(25 mm, db 16 mm, 4/3 x 20 mm aggregate assumed) = 26.7 mm;
    # DB16 at 40 mm centres - 24 mm clear: too close; at 43 mm - 27 mm: fine
    assert _msgs(_two([BeamBar(0.0, 0.0, "DB16", start=-1, end=1), BeamBar(0.0, 0.040, "DB16", start=0, end=2)])) == \
        ["Span B0: bar by hand 1 - 24 mm clear of bar by hand 2 < 27 mm (ACI 318-19 25.2.1)"]
    assert _msgs(_two([BeamBar(0.0, 0.0, "DB16", start=-1, end=1), BeamBar(0.0, 0.043, "DB16", start=0, end=2)])) == []
    # (they do not meet along the beam: no gap to keep)
    assert _msgs(_two([BeamBar(0.0, 0.0, "DB16", start=-1, end=0), BeamBar(0.0, 0.0, "DB16", start=0.5, end=2)])) == []


def test_a_hook_must_fit_where_it_is_not_in_a_support():
    # DB16 90-degree hook: bend 6 db = 96 mm inside, centre-line radius 56 mm, extension 12 db = 192 mm:
    # it reaches 56 + 192 + 8 = 256 mm from the bar's centre; 180: 2 x 56 + 8 = 120 mm
    # a bar at 200 mm up hooked up: 253 + 8 - 200 = 61 mm of room (to the stirrup inside)
    up = _msgs(_two([BeamBar(0.2, 0.0, "DB16", start=-1, end=0.5, end_hook="180", end_dir="up")]))
    assert up == ["Span B0: bar by hand 1 - its 180° hook at the end does not fit in the beam (120 mm up, 61 mm "
                  "there; ACI 318-19 25.3.1)"]
    # hooked down from there: 200 + 261 = 461 mm - fits
    assert _msgs(_two([BeamBar(0.2, 0.0, "DB16", start=-1, end=0.5, end_hook="90", end_dir="down")])) == []
    # at the end support (station 0, the column 0.4 wide): it goes into the column - not checked
    assert _msgs(_two([BeamBar(0.2, 0.0, "DB16", start=-3.0, end=0.5, start_hook="180", start_dir="up")])) == []


def test_in_the_checks_and_the_tags():
    m = _two([BeamBar(0.0, 0.104, "DB16", start=-1, end=1)])
    codes = [(p[1], p[3]) for p in span_problems(m)]
    assert ("REBAR_HAND_BAR", ["B0"]) in codes
    # two spans with the same bars but a bar by hand in one: not one tag
    m = _two([BeamBar(0.0, 0.0, "DB16", zone="mid")])
    auto_tag_spans(m)
    assert m.frames["B0"].rebar.label != m.frames["B6"].rebar.label


def test_copied_to_a_span_of_another_length():
    # B0 6 m, B6 6 m, B12 4 m: a bar from 0.5 m to 7 m (3 m + ...) copied to the 4 m span keeps each
    # end as far from the support it is nearer to: 0.5 from the start, 1.0 past the end
    m = _model(xs=(0, 6, 12, 16), cols=(0, 6, 12, 16))
    r = _bars()
    r.hand_bars = [BeamBar(-0.2, 0.05, "DB16", start=-2.5, end=4.0), BeamBar(0.15, 0.0, "DB20", zone="start")]
    write_span(m, _span(m, "B0"), r)
    out = copy_to_spans(m, _span(m, "B0"), [_span(m, "B12")])
    assert out["done"]
    got = read_span(m, _span(m, "B12"))
    flip = out["done"][0][1]
    b = got.hand_bars[0] if not flip else got.hand_bars[0].flipped()
    assert (b.start, b.end) == pytest.approx((-1.5, 3.0))  # (from 12 + 0.5 = 12.5 to 16 + 1.0 = 17.0)
    assert got.hand_bars[1].zone in ("start", "end")


def test_drawn_in_3d_with_its_hooks():
    from structstudio.app.rebar_3d import hooks_of, model_bars
    m = _two([BeamBar(0.2, 0.0, "DB16", start=-2.0, end=0.0, end_hook="90", end_dir="down"),
              BeamBar(-0.2, 0.0, "DB20", start=-1.0, end=1.0, start_hook="180", start_dir="up")])
    longs = [b for b in model_bars(m).long if b[2] == "B0"]
    hand = longs[-2:]  # (the bars placed by hand: after the sections' bars)
    assert [b[3] for b in hand] == ["DB16", "DB20"]
    pts = hand[0][0]
    # the beam's mid-depth at z 2.7 (top 3.0, 600 deep): the bar at 2.9, from x 1.0 to 3.0, then down
    assert pts[0][0] == pytest.approx(1.0) and pts[0][2] == pytest.approx(2.9)
    hk = hooks_of(m, "DB16", 0.016)
    R = (hk["bend"] + 0.016) / 2
    assert pts[:, 2].min() == pytest.approx(2.9 - R - hk["ext90"], abs=1e-6)
    assert pts[:, 0].max() == pytest.approx(3.0 - 0.008, abs=1e-3)
    db20 = hand[1][0]
    hk = hooks_of(m, "DB20", 0.020)
    R = (hk["bend"] + 0.020) / 2
    assert db20[:, 2].max() == pytest.approx(2.5 + 2 * R, abs=2e-3)  # (180 up: the return leg 2R above)
    # (its end the outside of the bend: the centre line half a bar in from the start, 2.0 m)
    assert db20[:, 0].min() == pytest.approx(2.0 + 0.010, abs=2e-3)


# ------------------------------------------------------------------------------- the windows
def _doc(bars=()):
    from structstudio.app.document import Document
    return Document(_two(bars))


def test_edit_bars_at_a_section_then_its_own_length(app):
    from structstudio.app.beam_rebar_dialog import BeamRebarDialog
    from structstudio.app.beam_bar_editor import BeamBarEditor
    doc = _doc()
    d = BeamRebarDialog(doc, ["B0"])
    t = d._tab(_span(doc.model, "B0"))
    ed = BeamBarEditor(d, t.span, "start")
    assert ed._cut == pytest.approx(0.2 + (0.75 - 0.2) / 2)  # (face 0.2, the bottom bars' L/8 0.75: between)
    ed.canvas.add_at(0.15, 0.0, "DB20")
    assert ed.bars == [BeamBar(0.15, 0.0, "DB20", zone="start")]
    assert [cb["key"] for cb in ed.canvas.bars] == [0]
    ed._set_hook(0, 0, 1)  # (90 down at its start)
    ed._set_zone(0, "")  # (its own length: from where it ran - 0 to 1.5 m: -3.0 .. -1.5 from the middle)
    assert (ed.bars[0].start, ed.bars[0].end) == pytest.approx((-3.0, -1.5))
    ed.strip.end_pressed.emit()  # (its end dragged on past the support into B6)
    ed._end_dragged(0, 1, 7.0)
    assert (ed.bars[0].start, ed.bars[0].end) == pytest.approx((-3.0, 4.0))
    ed.undo()
    assert (ed.bars[0].start, ed.bars[0].end) == pytest.approx((-3.0, -1.5))
    ed.strip.end_pressed.emit()
    ed._end_dragged(0, 1, 7.0)
    # a cut anywhere: a bar placed there runs the span (support to support) at first
    ed._cut_at(3.0)
    assert ed._zone == ""
    ed.canvas.add_at(-0.15, 0.05, "DB16")
    assert (ed.bars[1].zone, ed.bars[1].start, ed.bars[1].end) == ("", -3.0, 3.0)
    d.hand[t.span.key()] = ed.result_bars()
    d.edited.add(t.span.key())
    d.redraw()
    # the section cards and the elevation show them
    assert t.panels["start"].view.hand and t.panels["start"].hand_btn.text() == "Edit Bars (2)..."
    assert len(d.elev.d["hand"]) == 2
    d.accept()
    got = read_span(doc.model, _span(doc.model, "B0")).hand_bars
    assert got[0] == BeamBar(0.15, 0.0, "DB20", "", -3.0, 4.0, "90", "", "down", "")
    assert doc.undo() and read_span(doc.model, _span(doc.model, "B0")).hand_bars == []


def test_same_as_another_section(app):
    from structstudio.app.beam_rebar_dialog import BeamRebarDialog
    from structstudio.app.beam_bar_editor import BeamBarEditor
    doc = _doc([BeamBar(0.15, 0.0, "DB20", zone="start")])
    d = BeamRebarDialog(doc, ["B0", "B6"])
    k6 = _span(doc.model, "B6").key()
    t6 = d._tab(_span(doc.model, "B6"))
    ed = BeamBarEditor(d, t6.span, "end")
    ed._fill_copy()
    acts = {a.text(): a for a in ed.copy_btn.menu().actions()}
    assert acts["Section 1"].isEnabled() and not acts["Section 2 · none by hand"].isEnabled()
    acts["Section 1"].trigger()
    assert ed.bars == [BeamBar(0.15, 0.0, "DB20", zone="end")]
    d.hand[k6] = ed.result_bars()
    assert d.hand_of(k6)[0].zone == "end"


def test_a_section_the_same_as_a_master_takes_its_bars_by_hand(app):
    from structstudio.app.beam_rebar_dialog import BeamRebarDialog
    doc = _doc([BeamBar(0.15, 0.0, "DB20", zone="start")])
    d = BeamRebarDialog(doc, ["B0", "B6"])
    k0, k6 = (_span(doc.model, f).key() for f in ("B0", "B6"))
    t0, t6 = d._tab(_span(doc.model, "B0")), d._tab(_span(doc.model, "B6"))
    t0.panels["start"].master_box.setChecked(True)
    cb = t6.panels["end"].same_box
    cb.setCurrentIndex(cb.findData(d._ref_of[(k0, "start")]))
    cb.activated.emit(cb.currentIndex())
    assert d.hand_of(k6) == [BeamBar(0.15, 0.0, "DB20", zone="end")]
    d.accept()
    assert read_span(doc.model, _span(doc.model, "B6")).hand_bars == [BeamBar(0.15, 0.0, "DB20", zone="end")]


def test_remove_bars_takes_the_bars_by_hand_too(app):
    from structstudio.app.beam_rebar_dialog import BeamRebarDialog
    doc = _doc([BeamBar(0.15, 0.0, "DB20", zone="start")])
    d = BeamRebarDialog(doc, ["B0"])
    t = d._tab(_span(doc.model, "B0"))
    t.remove_btn.click()
    d.redraw()
    assert d.elev.d["hand"] == [] and t.panels["start"].view.hand == []
    d.accept()
    assert read_span(doc.model, _span(doc.model, "B0")) is None
