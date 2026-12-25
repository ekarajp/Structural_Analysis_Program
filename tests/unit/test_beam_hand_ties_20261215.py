"""(2026-12-15) A beam's stirrups placed by hand: round bars in the section (or a cross tie), each
with its size and spacing, at a section (as far as its stirrups) or its own start and end.  The
test beams: spans 6 m, B30x60, cover 30 mm, RB9 stirrups, 2-DB16 top and bottom (the corners),
columns 400 wide - the answers worked by hand from that geometry."""
import math
import os
import sys

import pytest
from PySide6 import QtWidgets

sys.path.insert(0, os.path.dirname(__file__))
from test_beam_hand_bars import _doc, _two  # noqa: E402
from test_beam_rebar import _span  # noqa: E402

from structstudio.model.beam_rebar import (BeamBar, BeamTie, SpanRebar, hand_tie_problems,  # noqa: E402
                                           line_hand_ties, read_span, section_at, span_problems, tie_extent,
                                           tie_stations, write_span)


@pytest.fixture(scope="module")
def app():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _corners(m, st=3.0):
    """The 4 corner bars of B0 at station ``st`` (m): [(y2, y3)] top right, top left, bottom left,
    bottom right."""
    cut = section_at(m, _span(m, "B0").line, st)
    pts = [(p[0], p[1]) for p in cut["pattern"]]
    tr = max(pts, key=lambda q: (q[0], q[1]))
    tl = max(pts, key=lambda q: (q[0], -q[1]))
    bl = min(pts, key=lambda q: (q[0], q[1]))
    br = min(pts, key=lambda q: (q[0], -q[1]))
    return [tr, tl, bl, br]


def _same_points(got, want):
    """``got`` is ``want``: as many points, in the same order, each coordinate as pytest.approx has it.  (25 Dec 2026: approx itself does
    not go into a list of points - it took them only when every number was the very same, and raised TypeError when the last digit of
    one was not, as on Windows.)"""
    got, want = list(got), list(want)
    assert len(got) == len(want), f"{len(got)} points, not {len(want)}"
    for i, (g, w) in enumerate(zip(got, want)):
        assert len(g) == len(w) == 2
        for j in range(2):
            assert g[j] == pytest.approx(w[j]), f"point {i + 1}, coordinate {j + 1}: {g[j]!r}, not {w[j]!r}"


def _with_ties(ties, bars=()):
    m = _two(list(bars))
    sp = _span(m, "B0")
    r = read_span(m, sp)
    r.hand_ties = list(ties)
    write_span(m, sp, r)
    return m


def _hoop(m, **kw):
    c = _corners(m)
    return BeamTie([q[0] for q in c], [q[1] for q in c], True, kw.pop("size", "RB9"), **kw)


# ------------------------------------------------------------------------------- the model
def test_where_a_stirrup_runs_and_how_many():
    m = _two([])
    sp = _span(m, "B0")
    r = read_span(m, sp)
    at_start = BeamTie([0.2, 0.2, -0.2], [0.1, -0.1, 0.0], True, "RB9", 0.1, zone="start")
    own = BeamTie([0.2, -0.2], [0.0, 0.0], False, "RB9", 0.2, start=-2.8, end=-0.8)
    # (the closer stirrups of section "start" (seismic detailing here): from 50 mm off the column's
    # face (0.2 m from its centre) to 2h = 1.2 m from the face)
    assert tie_extent(m, sp, r, at_start) == pytest.approx((0.25, 1.4))
    assert tie_extent(m, sp, r, own) == pytest.approx((0.2, 2.2))  # (from the span's middle, 3 m)
    # at 0.2 from 0.2 to 2.2: 0.2, 0.4, ... 2.2 - 11 of them
    st = tie_stations(0.2, 2.2, 0.2)
    assert len(st) == 11 and st[-1] == pytest.approx(2.2)
    assert tie_stations(0.0, 1.0, 0.3) == pytest.approx([0.0, 0.3, 0.6, 0.9])
    assert tie_stations(0.0, 1.0, 0.0) == []


def test_flipped_saved_and_counted_as_a_change():
    t = BeamTie([0.2, 0.2, -0.2], [0.1, -0.1, 0.0], True, "RB9", 0.15, start=-2.0, end=1.0)
    f = t.flipped()
    assert f.y3 == [-0.1, 0.1, 0.0] and (f.start, f.end) == (-1.0, 2.0)
    assert BeamTie(zone="start").flipped().zone == "end"
    m = _with_ties([t])
    got = read_span(m, _span(m, "B0"))
    assert got.hand_ties == [t]
    a, b = SpanRebar(), SpanRebar(hand_ties=[t])
    assert a.signature() != b.signature()


def test_a_stirrup_round_the_corner_bars_is_fine_one_off_a_bar_is_not():
    m = _two([])
    m = _with_ties([_hoop(m, spacing=0.15, start=-2.0, end=2.0)])
    line = _span(m, "B0").line
    assert hand_tie_problems(m, line) == []
    # a corner 10 mm off its bar; then no size and no spacing
    m2 = _two([])
    bad = _hoop(m2, spacing=0.15, start=-2.0, end=2.0)
    bad.y3[0] -= 0.010
    m2 = _with_ties([bad, BeamTie([0.2, -0.2], [0.0, 0.0], False, "", 0.0, start=-1.0, end=1.0)])
    msgs = [msg for _k, _f, msg in hand_tie_problems(m2, _span(m2, "B0").line)]
    assert any("tie by hand 1 - no bar in its corner 1 somewhere along it" in s for s in msgs)
    assert any("tie by hand 2 - no size" in s for s in msgs) and any("tie by hand 2 - no spacing" in s for s in msgs)
    assert [p[1] for p in span_problems(m2)].count("REBAR_HAND_TIE") >= 3


def test_a_cross_tie_on_bars_placed_by_hand():
    # two DB16 placed by hand at mid-width, top and bottom, 1 m to 5 m; a cross tie on them
    bars = [BeamBar(0.253, 0.0, "DB16", start=-2.0, end=2.0), BeamBar(-0.253, 0.0, "DB16", start=-2.0, end=2.0)]
    m = _with_ties([BeamTie([0.253, -0.253], [0.0, 0.0], False, "RB9", 0.2, start=-2.0, end=2.0)], bars)
    assert hand_tie_problems(m, _span(m, "B0").line) == []
    # longer than the bars: a corner with no bar somewhere along it
    m = _with_ties([BeamTie([0.253, -0.253], [0.0, 0.0], False, "RB9", 0.2, start=-2.5, end=2.0)], bars)
    assert hand_tie_problems(m, _span(m, "B0").line)


def test_drawn_in_3d_at_each_station():
    from structstudio.app.rebar_3d import model_bars
    m0 = _two([])
    n0 = len([t for t in model_bars(m0).tie if t[2] == "B0"])
    m = _with_ties([_hoop(m0, spacing=0.2, start=-1.0, end=1.0)])
    ties = [t for t in model_bars(m).tie if t[2] == "B0"]
    assert len(ties) == n0 + 11  # (2.0 to 4.0 at 0.2: 11)
    ring = ties[-1][0]
    # (the last at x 4.0, round the corner bars: its outside 253 + 8 + 9 = 270 mm over mid-depth 2.7)
    assert ring[:, 0].mean() == pytest.approx(4.0, abs=0.02)
    assert ring[:, 2].max() == pytest.approx(2.7 + 0.253 + 0.008 + 0.0045, abs=0.004)


def test_drawn_in_the_elevation():
    from structstudio.app.beam_elevation import build_drawing
    m0 = _two([])
    m = _with_ties([_hoop(m0, spacing=0.25, start=-1.0, end=1.0)])
    sp = _span(m, "B0")
    vals = {sp.key(): read_span(m, sp)}
    d = build_drawing(m, sp.line, [sp], vals, lambda f: m.frames[f].section)
    assert len(d["hand_ties"]) == 1 and len(d["hand_ties"][0]["stations"]) == 9
    assert d["hand_ties"][0]["y_hi"] == pytest.approx(_corners(m)[0][0])


# ------------------------------------------------------------------------------- the windows
def _editor(app, zone=None, ties=()):
    from structstudio.app.beam_rebar_dialog import BeamRebarDialog
    from structstudio.app.beam_bar_editor import BeamBarEditor
    doc = _doc()
    if ties:
        sp = _span(doc.model, "B0")
        r = read_span(doc.model, sp)
        r.hand_ties = list(ties)
        write_span(doc.model, sp, r)
    d = BeamRebarDialog(doc, ["B0"])
    t = d._tab(_span(doc.model, "B0"))
    ed = BeamBarEditor(d, t.span, zone)
    ed.resize(1100, 800)
    ed.show()
    app.processEvents()
    return doc, d, t, ed


def test_named_manual_rebar(app):
    _doc_, d, t, ed = _editor(app)
    assert t.length_btn.text() == "Manual Rebar..."
    assert ed.windowTitle().startswith("Manual Rebar - ")
    ed.reject()


def test_the_comparison_of_points_finds_what_is_wrong():
    want = [(0.253, 0.103), (0.253, -0.103), (-0.253, -0.103), (-0.253, 0.103)]
    _same_points(want, want)
    _same_points([tuple(math.nextafter(v, 9.0) for v in q) for q in want], want)  # (the last digit: another machine)
    wrong = [want[:3], want + [want[0]], want[1:] + want[:1], want[::-1], [(b, a) for a, b in want]]
    for i in range(4):  # each of the 8 coordinates, 0.01 mm off and with the other sign
        for j in range(2):
            for v in (want[i][j] + 1e-5, -want[i][j]):
                bad = [list(q) for q in want]
                bad[i][j] = v
                wrong.append(bad)
    assert len(wrong) == 21
    for bad in wrong:
        with pytest.raises(AssertionError):
            _same_points(bad, want)


def test_draw_a_stirrup_round_the_corner_bars_at_a_section(app):
    doc, d, t, ed = _editor(app, "start")
    cv = ed.canvas
    ed.tie_btn.setChecked(True)
    assert cv.mode == "tie"
    ed.tie_sp.setValue(0.1 * ed.k)  # (100 mm)
    corners = _corners(doc.model, ed._cut)
    refs = []
    for q in corners:
        refs.append(next(("p", i) for i, b in enumerate(cv.pattern_bars) if abs(b[0] - q[0]) < 1e-9
                         and abs(b[1] - q[1]) < 1e-9))
    cv.drawing = refs
    cv.finish_tie(closed=True)
    assert len(ed.ties) == 1
    tie = ed.ties[0]
    # (its own start and end: to start with, as far as section "start"'s stirrups - 0.25 to 1.4)
    assert tie.closed and tie.zone == "" and tie.size == ed.tie_size.currentData()
    assert tie_extent(doc.model, t.span, ed._r(), tie) == pytest.approx((0.25, 1.4))
    assert tie.spacing == pytest.approx(0.1)
    assert len(corners) == len(tie.y2) == len(tie.y3) == 4
    _same_points(zip(tie.y2, tie.y3), corners)
    assert ed.tie_table.rowCount() == 1 and ed.tabs.currentWidget() is ed.tie_table
    assert len(cv.ties) == 1 and cv.ties[0]["key"] == 0
    assert ed.problems.text() == ""
    # its end dragged in the strip, then undone
    ed.strip.end_pressed.emit()
    ed._tie_end_dragged(0, 1, 2.0)
    assert tie_extent(doc.model, t.span, ed._r(), ed.ties[0]) == pytest.approx((0.25, 2.0))
    ed.undo()
    assert tie_extent(doc.model, t.span, ed._r(), ed.ties[0]) == pytest.approx((0.25, 1.4))
    # back in the Beam Rebar window on OK: then on the section card, and in the model
    ed.accept()
    d.hand[t.span.key()] = ed.result_bars()
    d.hand_ties[t.span.key()] = ed.result_ties()
    d.edited.add(t.span.key())
    d.redraw()
    assert len(t.panels["start"].view.hand_ties) == 1 and t.panels["mid"].view.hand_ties == []
    d.accept()
    got = read_span(doc.model, t.span)
    assert len(got.hand_ties) == 1 and got.hand_ties[0].zone == ""
    assert len(line_hand_ties(doc.model, t.span.line)) == 1


def test_a_cross_tie_moved_with_its_bar_then_deleted(app):
    _doc_, d, t, ed = _editor(app)
    cv = ed.canvas
    cv.add_at(0.15, 0.0, "DB16")
    cv.add_at(-0.15, 0.0, "DB16")
    k0 = next(i for i, b in enumerate(cv.bars) if b["y2"] > 0)
    k1 = next(i for i, b in enumerate(cv.bars) if b["y2"] < 0)
    cv.set_mode("tie")
    cv.drawing = [("f", k0), ("f", k1)]
    cv.finish_tie(closed=False)
    assert len(ed.ties) == 1 and not ed.ties[0].closed and ed.ties[0].zone == ""
    # anywhere: face to face, 50 mm off each (faces 0.2 m from the column centres)
    assert tie_extent(_doc_.model, t.span, ed._r(), ed.ties[0]) == pytest.approx((0.25, 5.75))
    assert ed.problems.text() == ""
    # the top bar moved 50 mm across: the tie's corner goes with it
    cv.sel = {next(j for j, b in enumerate(cv.bars) if b["y2"] > 0)}
    cv.move_selected(0.0, 0.05)
    assert ed.ties[0].y3[0] == pytest.approx(0.05) and ed.ties[0].y3[1] == pytest.approx(0.0)
    # picked and deleted
    cv.tie_sel = {0}
    cv.sel = set()
    cv.delete_selected()
    assert ed.ties == [] and len(ed.bars) == 2
    ed.reject()


def test_a_stirrup_bound_to_a_section_gets_its_own_run_same_as_leaves_them(app):
    doc0 = _two([])
    hoop = _hoop(doc0, spacing=0.1, zone="start")
    doc, d, t, ed = _editor(app, "end", ties=[hoop])
    assert ed.ties[0].zone == "" and tie_extent(doc.model, t.span, ed._r(), ed.ties[0]) == pytest.approx((0.25, 1.4))
    ed.bars.append(BeamBar(0.1, 0.0, "DB16", zone="start"))
    ed.copy_from(t.span.key(), "start")
    assert sorted(b.zone for b in ed.bars) == ["end", "start"] and len(ed.ties) == 1
    ed.reject()
