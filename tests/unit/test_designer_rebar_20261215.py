"""(2026-12-15) Section Designer sections with concrete: bars only with "Rebar placed by hand" on,
and then only bars and stirrups / ties placed by hand (no layers or pattern), drawn and checked
against the drawn outline.  The sections here: an L-shaped ledger beam 300 wide x 600 deep with a
200-deep ledge to 500, a 300 x 600 rectangle and a 400 x 400 column - distances worked by hand."""
import os
import sys

import pytest
from PySide6 import QtWidgets

sys.path.insert(0, os.path.dirname(__file__))
from test_rebar_qa import _model  # noqa: E402
from test_beam_rebar import _bars, _span  # noqa: E402

from structstudio.model import FrameSection  # noqa: E402
from structstudio.model.beam_rebar import (BeamBar, BeamTie, hand_bar_problems, pattern_points,  # noqa: E402
                                           read_span, write_span)
from structstudio.model.reinforcement import (BeamZone, BarLayer, designer_outline, hand_only_section,  # noqa: E402
                                              is_concrete_frame, not_concrete_reason, outline_clearance,
                                              section_shape)

L_SHAPE = [[0.0, 0.0], [0.5, 0.0], [0.5, 0.2], [0.3, 0.2], [0.3, 0.6], [0.0, 0.6]]


@pytest.fixture(scope="module")
def app():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _sd(m, name, pts, rebar=True, material="C28", extra=()):
    geom = [{"kind": "polygon", "points": [list(p) for p in pts]}] + list(extra)
    sec = FrameSection.from_designer(name, material, geom)
    if rebar:
        sec.params = dict(sec.params or {}, rebar=True)
    m.add_frame_section(sec)
    return sec


def _rect(b, h):
    return [[0.0, 0.0], [b, 0.0], [b, h], [0.0, h]]


def _beam_model(rebar=True, pts=None):
    m = _model()
    _sd(m, "SDB", pts or _rect(0.3, 0.6), rebar)
    for f in ("B0", "B6"):
        m.frames[f].section = "SDB"
    return m


# ------------------------------------------------------------------------------- the model
def test_no_rebar_unless_asked():
    m = _beam_model(rebar=False)
    assert not is_concrete_frame(m, "B0") and section_shape(m, "SDB") is None
    assert "rebar not allowed" in not_concrete_reason(m, "B0")
    m.frame_sections["SDB"].params["rebar"] = True
    assert is_concrete_frame(m, "B0") and hand_only_section(m, "SDB") and not_concrete_reason(m, "B0") == ""
    # (steel only: no concrete - never)
    s = _sd(m, "SDS", _rect(0.2, 0.4), True, "S275")
    assert not hand_only_section(m, s.name) and section_shape(m, s.name) is None
    m.frames["B0"].section = "SDS"
    assert "no concrete" in not_concrete_reason(m, "B0")


def test_the_outline_about_its_centroid_and_how_far_inside():
    m = _beam_model(pts=L_SHAPE)
    sh = designer_outline(m, "SDB")
    # the L: A = 0.3 x 0.6 + 0.2 x 0.2 = 0.22; x = (0.18 x 0.15 + 0.04 x 0.4) / 0.22 = 0.19545,
    # y = (0.18 x 0.3 + 0.04 x 0.1) / 0.22 = 0.26364
    xc, yc = (0.18 * 0.15 + 0.04 * 0.4) / 0.22, (0.18 * 0.3 + 0.04 * 0.1) / 0.22
    ys = sorted({round(q[0], 9) for q in sh["outline"][0]})
    xs = sorted({round(q[1], 9) for q in sh["outline"][0]})
    assert ys == pytest.approx([-yc, 0.2 - yc, 0.6 - yc], abs=1e-6)
    assert xs == pytest.approx([-xc, 0.3 - xc, 0.5 - xc], abs=1e-6)
    assert (sh["h"], sh["b"]) == pytest.approx((0.6, 0.5))
    assert (sh["c2"], sh["c3"]) == pytest.approx((0.3 - yc, 0.25 - xc))
    # a point on the web's centre line at mid-depth of the web: 150 mm from either side face
    assert outline_clearance(sh, 0.4 - yc, 0.15 - xc) == pytest.approx(0.15)
    # in the ledge, 50 mm in from its end and its top: 50 mm
    assert outline_clearance(sh, 0.15 - yc, 0.45 - xc) == pytest.approx(0.05)
    # in the notch over the ledge: outside, 50 mm from the web
    assert outline_clearance(sh, 0.3 - yc, 0.35 - xc) == pytest.approx(-0.05)


def test_a_hole_and_a_steel_shape_take_no_bars():
    m = _model()
    s = _sd(m, "SDH", _rect(0.4, 0.4), True, extra=[{"kind": "polygon", "points": [[0.15, 0.15], [0.25, 0.15],
                                                                                   [0.25, 0.25], [0.15, 0.25]],
                                                     "hole": True}])
    sh = section_shape(m, s.name)
    assert outline_clearance(sh, 0.0, 0.0) < 0  # (in the hole)
    assert outline_clearance(sh, 0.0, 0.1) == pytest.approx(0.05)  # (50 mm from the hole's edge)
    s2 = _sd(m, "SDE", _rect(0.4, 0.4), True, extra=[{"kind": "polygon", "material": "S275",
                                                     "points": [[0.1, 0.1], [0.3, 0.1], [0.3, 0.3], [0.1, 0.3]]}])
    assert outline_clearance(section_shape(m, s2.name), 0.0, 0.0) < 0  # (in the steel)


def test_beam_bars_by_hand_only_checked_against_the_outline():
    m = _beam_model(pts=L_SHAPE)
    sp = _span(m, "B0")
    r = read_span(m, sp) or _bars()
    z = BeamZone(top=BarLayer(2, "DB16"), bottom=BarLayer(2, "DB16"), stirrup_size="RB9", stirrup_spacing=0.15)
    assert pattern_points(m, r, z, "SDB", True) == []  # (no layers: by hand only)
    xc, yc = (0.18 * 0.15 + 0.04 * 0.4) / 0.22, (0.18 * 0.3 + 0.04 * 0.1) / 0.22
    # a DB16 in the web 60 mm from the side and top faces (needs 30 + 9 + 8 = 47): fine; one in the
    # ledge 40 mm from its end: outside
    r.hand_bars = [BeamBar(0.6 - yc - 0.06, 0.06 - xc, "DB16", start=-2.0, end=2.0),
                   BeamBar(0.1 - yc, 0.46 - xc, "DB16", start=-2.0, end=2.0)]
    r.hand_ties = [BeamTie([0.6 - yc - 0.06, 0.1 - yc], [0.06 - xc, 0.46 - xc], False, "RB9", 0.2, start=-2, end=2)]
    write_span(m, sp, r)
    msgs = [msg for _k, _f, msg in hand_bar_problems(m, sp.line)]
    assert len([s for s in msgs if "outside the stirrups" in s]) == 1
    assert any("bar by hand 2 - outside the stirrups" in s and "40 mm from the nearest face, 47 mm needed" in s
               for s in msgs)


def test_beam_3d_draws_only_what_was_placed_by_hand():
    from structstudio.app.rebar_3d import model_bars
    m = _beam_model()
    sp = _span(m, "B0")
    r = _bars()
    r.zones = {zk: BeamZone() for zk in r.zones}
    r.corners = False
    yc = 0.3
    r.hand_bars = [BeamBar(y2 - yc, x - 0.15, "DB16", start=-2.0, end=2.0) for y2 in (0.06, 0.54) for x in (0.06, 0.24)]
    r.hand_ties = [BeamTie([b.y2 for b in r.hand_bars[:2]] + [b.y2 for b in r.hand_bars[2:][::-1]],
                           [b.y3 for b in r.hand_bars[:2]] + [b.y3 for b in r.hand_bars[2:][::-1]], True, "RB9", 0.5,
                           start=-2.0, end=2.0)]
    write_span(m, sp, r)
    bars = model_bars(m)
    longs = [b for b in bars.long if b[2] == "B0"]
    ties = [t for t in bars.tie if t[2] == "B0"]
    assert len(longs) == 4 and len(ties) == 9  # (1.0 to 5.0 at 0.5)


def test_column_by_hand_only():
    from structstudio.app.rebar_3d import column_bars, model_bars
    from structstudio.model.column_rebar import ColumnRebar, FreeBar, FreeTie
    from structstudio.model.reinforcement import column_layout_problems
    m = _model()
    s = _sd(m, "SDC", _rect(0.4, 0.4))
    m.frames["C0"].section = "SDC"
    e = 0.2 - 0.03 - 0.009 - 0.008  # (a DB16 in a corner: 153 mm from the centre each way)
    r = ColumnRebar(bar_size="DB16", tie_size="RB9", bars_2=3, bars_3=3, tie_spacing=0.15, cover=0.03,
                    free_bars=[FreeBar(y2, y3, "DB16") for y2 in (e, -e) for y3 in (e, -e)],
                    free_ties=[FreeTie([e, e, -e, -e], [e, -e, -e, e], True)])
    assert len(column_bars(m, r, s)) == 4  # (the pattern on, but not here: by hand only)
    assert column_layout_problems(m, r, "SDC") == []
    r.free_bars[0].y3 += 0.01  # (10 mm out: beyond the ties)
    assert any("beyond the ties by 10 mm" in p for p in column_layout_problems(m, r, "SDC"))
    r.free_bars[0].y3 -= 0.01
    m.frames["C0"].rebar = r
    ties = [t for t in model_bars(m).tie if t[2] == "C0"]
    longs = [b for b in model_bars(m).long if b[2] == "C0"]
    assert len(longs) >= 4 and all(len(t[0]) for t in ties)
    # (one tie each station: the one drawn by hand - no perimeter hoop of its own)
    n_st = len({round(float(t[0][:, 2].mean()), 2) for t in ties})
    assert len(ties) == n_st


# ------------------------------------------------------------------------------- the windows
def test_section_designer_option_saved(app):
    from structstudio.app.section_designer import SectionDesignerDialog
    m = _model()
    sec = FrameSection.from_designer("SD9", "C28", [{"kind": "polygon", "points": _rect(0.3, 0.5)}])
    dlg = SectionDesignerDialog(m, sec)
    app.processEvents()
    dlg._recompute()
    assert dlg.rebar_box.isEnabled() and not dlg.rebar_box.isChecked()
    dlg.rebar_box.setChecked(True)
    dlg._ok()
    assert dlg.result_section.params.get("rebar") is True
    dlg2 = SectionDesignerDialog(m, dlg.result_section)
    app.processEvents()
    assert dlg2.rebar_box.isChecked()
    dlg2.material.setCurrentText("S275")  # (steel: no concrete - off)
    dlg2._recompute()
    assert not dlg2.rebar_box.isEnabled()
    dlg2._ok()
    assert "rebar" not in dlg2.result_section.params
    dlg2.close()


def test_beam_rebar_window_by_hand_only(app):
    from structstudio.app.beam_rebar_dialog import BeamRebarDialog
    from structstudio.app.beam_bar_editor import BeamBarEditor
    from structstudio.app.document import Document
    m = _beam_model(pts=L_SHAPE)
    doc = Document(m)
    d = BeamRebarDialog(doc, ["B0"])
    t = d._tab(_span(m, "B0"))
    d.redraw()
    app.processEvents()
    assert t.hand_note.isVisibleTo(t) and not t.panels["mid"].top_stack.isEnabled()
    assert t.panels["mid"].hand_btn.isEnabled()
    r = d.span_value(t.span)
    assert all(not z.top_layers() and not z.stirrup_size for z in r.zones.values()) and not r.corners
    assert "outline" in t.panels["mid"].view.shape
    ed = BeamBarEditor(d, t.span, None)
    assert ed.hand_only and not ed.corners_box.isEnabled() and "outline" in ed.canvas.shape
    assert ed.canvas.pattern_bars == []
    ed.reject()


def test_l_beam_bars_in_3d_from_the_centroid():
    from structstudio.app.rebar_3d import model_bars
    m = _beam_model(pts=L_SHAPE)
    sp = _span(m, "B0")
    r = _bars()
    r.zones = {zk: BeamZone() for zk in r.zones}
    r.corners = False
    yc = (0.18 * 0.3 + 0.04 * 0.1) / 0.22
    r.hand_bars = [BeamBar(0.6 - yc - 0.06, 0.0, "DB16", start=-2.0, end=2.0)]
    write_span(m, sp, r)
    longs = [b for b in model_bars(m).long if b[2] == "B0"]
    assert len(longs) == 1
    # (the beam's top at z 3: the bar 60 mm under it, whatever the centroid's height)
    assert longs[0][0][:, 2] == pytest.approx(3.0 - 0.06, abs=1e-6)
