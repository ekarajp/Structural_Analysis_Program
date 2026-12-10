"""(2026-12-10) Show Rebar in 3D: where the bars of the beams' spans and of the columns lie in
model coordinates, and the window that draws them inside see-through concrete."""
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
    assert b.frames == ["B0"] and all(o == "B0" for *_x, o in b.long + b.tie)
    top = [p for p, db, _o in b.long if p[-1][2] > 2.9 or p[0][2] > 2.9]
    # the beam's top 3.0 (top-centre insertion): cover 30 + stirrup 9 + half a DB16 = 47 mm down
    z = max(pt[2] for p in top for pt in p)
    assert z == pytest.approx(3.0 - 0.030 - 0.009 - 0.008)
    # across the 300 mm width: the two corner bars 103 mm off the centre line
    ys = sorted({round(float(pt[1]), 4) for p, _db, _o in b.long for pt in p})
    assert ys == [-0.103, 0.103]
    # the end at the line's end: into the column (400 mm) less the cover, hooked 12 db down
    first = min((p for p, _db, _o in b.long), key=lambda p: p[:, 0].min())
    assert first[:, 0].min() == pytest.approx(-0.2 + 0.03)
    assert np.ptp(first[:, 2]) == pytest.approx(12 * 0.016)
    # the stirrups: closed rings inside the cover, from 50 mm off the support's face
    rings = [p for p, _db, _o in b.tie if len(p) == 5]
    assert rings and all(np.allclose(r[0], r[-1]) for r in rings)
    xs = sorted(r[0][0] for r in rings)
    assert xs[0] == pytest.approx(0.2 + 0.05)
    assert max(abs(r[:, 1]).max() for r in rings) == pytest.approx(0.15 - 0.03 - 0.0045)


def test_column_bars_and_ties():
    m = _frame()
    b = model_bars(m, ["C0"])
    assert len(b.long) == 8  # (3 x 3 around)
    xy = sorted((round(float(p[0][0]), 3), round(float(p[0][1]), 3)) for p, _db, _o in b.long)
    assert (-0.141, -0.141) in xy and (0.0, 0.141) in xy  # (cover 40 + tie 9 + half a DB20)
    assert all(p[0][2] == pytest.approx(0.0) and p[1][2] == pytest.approx(3.0) for p, _db, _o in b.long)
    rings = [p for p, _db, _o in b.tie if len(p) == 5]
    zs = sorted(r[0][2] for r in rings)
    assert zs[0] == pytest.approx(0.05) and zs[1] - zs[0] == pytest.approx(0.10)  # (closer at the ends)
    assert any(abs(b_ - a_ - 0.15) < 1e-9 for a_, b_ in zip(zs, zs[1:]))  # (its own spacing between)
    cross = [p for p, _db, _o in b.tie if len(p) == 2]
    assert len(cross) == len(rings)  # (3 legs one way: one cross tie per set)
    assert all(np.allclose(p[:, 1], 0.0) for p in cross)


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
