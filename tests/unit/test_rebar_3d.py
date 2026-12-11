"""(2026-12-10) Show Rebar in 3D: where the bars of the beams' spans and of the columns lie in
model coordinates - with their bends, hooks and laps (ACI 318-19 Tables 25.3.1 / 25.3.2, class B
laps) - and the window that draws them, each its own diameter, inside the faint building."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_beam_rebar import _bars, _model, _span  # noqa: E402
from PySide6 import QtWidgets  # noqa: E402

from structstudio.app.rebar_3d import model_bars  # noqa: E402
from structstudio.model.beam_rebar import write_span  # noqa: E402
from structstudio.model.column_rebar import ColumnRebar  # noqa: E402


@pytest.fixture(scope="module")
def app():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _frame():
    m = _model(xs=(0, 6, 12), cols=(0, 6, 12))
    write_span(m, _span(m, "B0"), _bars())
    write_span(m, _span(m, "B6"), _bars())
    for c in ("C0", "C6", "C12"):
        m.frames[c].rebar = ColumnRebar(long_material="SD40", tie_material="SR24", cover=0.04, bar_size="DB20",
                                        tie_size="RB9", bars_2=3, bars_3=3, tie_spacing=0.15, tie_legs_2=3,
                                        tie_legs_3=2)
    return m


def test_beam_bars_where_the_windows_draw_them():
    m = _frame()
    b = model_bars(m, ["B0"])
    assert b.frames == ["B0"] and all(x[2] == "B0" for x in b.long + b.tie)
    assert {x[3] for x in b.long} == {"DB16"} and {x[3] for x in b.tie} == {"RB9"}
    top = [p for p, db, _o, _s in b.long if p[-1][2] > 2.9 or p[0][2] > 2.9]
    # the beam's top 3.0 (top-centre insertion): cover 30 + stirrup 9 + half a DB16 = 47 mm down,
    # and the corner bars resting in the stirrup's bend (centre-line radius 22.5 mm, 4 db inside):
    # (22.5 - 4.5 - 8)(1 - 1/sqrt 2) = 2.93 mm further in each way (on purpose, 2026-12-10)
    k = (0.0225 - 0.0045 - 0.008) * (1 - 0.5 ** 0.5)
    z = max(pt[2] for p in top for pt in p)
    assert z == pytest.approx(3.0 - 0.030 - 0.009 - 0.008 - k)
    ys = sorted({round(float(pt[1]), 5) for p, _db, _o, _s in b.long for pt in p})
    assert ys == [round(-0.103 + k, 5), round(0.103 - k, 5)]
    # the end at the line's end: into the column (400 mm) less the cover, a standard 90-degree
    # hook down - bent at 6 db inside (centre line radius 3.5 db), 12 db straight past the bend
    first = min((p for p, _db, _o, _s in b.long), key=lambda p: p[:, 0].min())
    # (2026-12-11, on purpose - audit B1: the hook turns inside the column's far-face bars - its
    # cover 40 + tie 9 + bar 20 from the face, the bar's centre half a DB16 further in - not at
    # the beam's cover from the face, outside the column's ties)
    assert first[:, 0].min() == pytest.approx(-0.2 + 0.040 + 0.009 + 0.020 + 0.008)
    R = 3.5 * 0.016
    assert np.ptp(first[:, 2]) == pytest.approx(12 * 0.016 + R)
    tail = first[0], first[1]
    assert tail[0][0] == pytest.approx(tail[1][0]) and tail[1][2] - tail[0][2] == pytest.approx(12 * 0.016)
    arc = first[1:7]  # (the bend: every point R off its centre)
    centre = np.array([first[1][0] + R, 0, first[1][2]])
    assert np.allclose(np.hypot(arc[:, 0] - centre[0], arc[:, 2] - centre[2]), R, atol=1e-9)
    # the stirrups: closed with two 135-degree hooks at a top corner, 6 db (75 mm least) past the
    # bend into the core; from 50 mm off the support's face
    rings = [p for p, _db, _o, _s in b.tie if len(p) > 20]
    first_ring = min(rings, key=lambda r: r[:, 0].min())
    assert first_ring[:, 0].min() == pytest.approx(0.2 + 0.05)
    assert max(abs(r[:, 1]).max() for r in rings) == pytest.approx(0.15 - 0.03 - 0.0045)
    h = first_ring[:2]  # (the first hook's straight end: down and in at 45 degrees, 75 mm long)
    d = h[1] - h[0]
    assert np.linalg.norm(d) == pytest.approx(0.075) and abs(d[1]) == pytest.approx(abs(d[2]))


def test_column_bars_and_ties():
    m = _frame()
    b = model_bars(m, ["C0"])
    assert len(b.long) == 8  # (3 x 3 around)
    xy = sorted((round(float(p[0][0]), 4), round(float(p[0][1]), 4)) for p, _db, _o, _s in b.long)
    # cover 40 + tie 9 + half a DB20 = 141 mm off the centre; the corners resting in the tie's bend
    k = (0.0225 - 0.0045 - 0.010) * (1 - 0.5 ** 0.5)
    assert (round(-0.141 + k, 4), round(-0.141 + k, 4)) in xy and (0.0, 0.141) in xy
    # the top of the stack: up to 40 + 2 x 20 mm under the floor's top, turned inwards by a
    # standard hook (centre line radius 3.5 db, 12 db past the bend)
    for p, _db, _o, _s in b.long:
        assert p[0][2] == pytest.approx(0.0) and p[:, 2].max() == pytest.approx(3.0 - 0.08)
        assert p[-1][2] == pytest.approx(3.0 - 0.08)
        assert np.hypot(*(p[-1][:2] - p[0][:2])) == pytest.approx(12 * 0.020 + 3.5 * 0.020)
    rings = [p for p, _db, _o, _s in b.tie if len(p) > 20]
    zs = sorted(r[1][2] for r in rings)
    assert zs[0] == pytest.approx(0.05) and zs[1] - zs[0] == pytest.approx(0.10)  # (closer at the ends)
    assert any(abs(b_ - a_ - 0.15) < 1e-9 for a_, b_ in zip(zs, zs[1:]))  # (its own spacing between)
    cross = [p for p, _db, _o, _s in b.tie if len(p) <= 20]
    assert len(cross) == len(rings)  # (3 legs one way: one cross tie per set)
    for p in cross:  # (along local 2 beside the bars at y3 = 0, a 135 and a 90-degree hook)
        mid = p[np.abs(p[:, 0]) < 0.05]  # (the straight leg: at the bend's radius off the bars' row)
        assert len(mid) == 0 or np.allclose(np.abs(mid[:, 1]), 0.0225)
        assert np.ptp(p[:, 0]) > 0.25


def test_column_bars_lapped_into_the_column_above():
    from test_rebar_qa import _stack_model
    from structstudio.model.reinforcement import set_lengths
    m = _stack_model(2)
    for c in ("C0", "U0"):
        m.frames[c].rebar = ColumnRebar(long_material="SD40", tie_material="SR24", cover=0.04, bar_size="DB20",
                                        tie_size="RB9", bars_2=2, bars_3=2, tie_spacing=0.15)
    lap = next(r for r in set_lengths(m, "Column", m.frames["C0"].rebar, [m.frames["C0"].section])
               if r["size"] == "DB20")["bottom"]["lap"]
    assert lap > 0.3
    # (2026-12-11, on purpose - QA D04: in a special frame the lap lies about the middle of the
    # storey above, 18.7.4.4; from the floor only with seismic detailing off / intermediate)
    m.design.concrete_frame.seismic = False
    b = model_bars(m, ["C0", "U0"])
    low = [p for p, _db, o, _s in b.long if o == "C0"]
    high = [p for p, _db, o, _s in b.long if o == "U0"]
    assert all(len(p) == 2 and p[-1][2] == pytest.approx(3.0 + lap) for p in low)  # (straight, lapped)
    assert all(p[:, 2].min() == pytest.approx(3.0) for p in high)
    assert all(p[:, 2].max() == pytest.approx(6.0 - 0.08) for p in high)  # (the top: hooked)
    m.design.concrete_frame.seismic = True
    assert m.design.concrete_frame.seismic_frame == "special"
    b = model_bars(m, ["C0", "U0"])
    low = [p for p, _db, o, _s in b.long if o == "C0"]
    high = [p for p, _db, o, _s in b.long if o == "U0"]
    start = 3.0 / 2 - lap / 2  # (the storey above: 3 m clear, no beam at its top)
    assert all(len(p) == 2 and p[-1][2] == pytest.approx(3.0 + start + lap) for p in low)
    assert all(p[:, 2].min() == pytest.approx(3.0 + start) for p in high)
    assert 3.0 + 0.75 <= 3.0 + start and 3.0 + start + lap <= 3.0 + 2.25  # (within the centre half)


def test_all_members_with_bars_by_default():
    m = _frame()
    b = model_bars(m)
    assert set(b.frames) == {"B0", "B6", "C0", "C6", "C12"}
    m.frames["C6"].rebar = None
    assert "C6" not in model_bars(m).frames


def test_window(app):
    from structstudio.app.document import Document
    from structstudio.app.rebar_3d_view import Rebar3DWindow
    w = Rebar3DWindow(Document(_frame()), None)
    assert "5 members" in w.info.text()
    assert w.concrete is not None  # (the whole building, faint)
    assert w.bar_text("long", 0).startswith("DB16 (16 mm) bar of B0")
    assert set(w.bar_actors) == {"long", "tie"}
    w.show_tie.setChecked(False)
    assert not w.bar_actors["tie"].GetVisibility()
    w.show_cols.setChecked(False)  # (the beams only)
    assert "2 members" in w.info.text()
    w.opacity.setValue(0)
    assert not w.concrete.GetVisibility()
    for v in ("Plan", "X", "Y", "Fit", "3D"):
        w.set_view(v)
    w.close()
    w = Rebar3DWindow(Document(_model()), None)
    assert "No members with bars" in w.info.text()
    w.close()


def test_menu_entry():
    from structstudio.app.menus import ETABS_MENUS
    flat = []

    def walk(items):
        for it in items:
            if isinstance(it, tuple) and len(it) > 1 and isinstance(it[1], list):
                walk(it[1])
            elif isinstance(it, tuple):
                flat.append(it[:2])
    for _t, items in ETABS_MENUS:
        walk(items)
    assert ("Show Rebar in 3D...", "design.concrete.rebar_3d") in flat


def test_hooks_wrap_the_bars_they_hold():
    """(2026-12-10) The ties' bends lie round their corner bars (each corner bar touching its
    bend, none cut by it), their 135-degree hooks round the hooked corner's bar, and the cross
    ties' hooks round the bars they hold."""
    m = _frame()
    b = model_bars(m, ["C0"])
    bars = [p for p, _db, _o, _s in b.long]
    rb, rt = 0.010, 0.0045
    ring = next(p for p, _db, _o, _s in b.tie if len(p) > 20)
    z = ring[1][2]
    for p in bars:  # (no bar inside the tie's steel; the corner bars touching it)
        c = p[0][:2]
        d = np.min(np.hypot(ring[:, 0] - c[0], ring[:, 1] - c[1]))
        assert d >= rb + rt - 2e-3
        if abs(abs(c[0]) - abs(c[1])) < 1e-9:  # (a corner)
            assert d == pytest.approx(rb + rt, abs=2e-3)
    cross = next(p for p, _db, _o, _s in b.tie if len(p) <= 20)
    held = [p[0][:2] for p in bars if abs(p[0][1]) < 1e-9]  # (the two bars at y = 0)
    for c in held:  # (each wrapped, resting against its bend: touching it, not cut by it)
        d = np.hypot(cross[:, 0] - c[0], cross[:, 1] - c[1])
        assert d.min() == pytest.approx(rb + rt, abs=1e-6)
        near = d < 0.04  # (the bend round it: at least 90 degrees of arc within reach)
        assert near.sum() >= 4
    assert abs(ring[0][2] - z) < 0.01 and abs(cross[0][2] - z) < 0.03


def test_window_navigates_as_the_model_windows(app):
    """(2026-12-10) The model windows' mouse and keys: the arrows turn (Ctrl: pan), + / -
    zoom at the centre and keep zooming in as close as wanted, Ctrl+Shift+F1 / F2 / F3 the plan,
    elevation and 3-D views, F3 the full view, Home the 3-D view."""
    from structstudio.app.document import Document
    from structstudio.app.rebar_3d_view import Rebar3DWindow
    w = Rebar3DWindow(Document(_frame()), None)
    w.vtk.GetRenderWindow().SetSize(800, 600)
    cam = w.ren.GetActiveCamera()
    w.set_view("3D")
    assert not cam.GetParallelProjection()
    p0 = np.array(cam.GetPosition())
    assert w.key("Left")
    assert not np.allclose(cam.GetPosition(), p0)
    assert cam.GetViewUp()[2] > 0.5  # (turntable: +Z kept up)
    d0 = cam.GetDistance()
    for _ in range(40):  # (close in on a bar: the distance keeps shrinking)
        w.key("plus")
    assert cam.GetDistance() < d0 * 0.01
    near, _far = cam.GetClippingRange()
    assert near < cam.GetDistance()
    assert w.key("F1", ctrl=True, shift=True) and cam.GetParallelProjection()
    assert w.key("F3", ctrl=True, shift=True) and not cam.GetParallelProjection()
    assert w.key("F3") and w.key("Home") and w.key("Right", ctrl=True)
    assert not w.key("q")  # (the picture's own keys swallowed: q does not close it)
    w.close()
