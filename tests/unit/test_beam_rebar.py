"""A beam's bars as a property of the beam, span by span (2026-12-09): what each end of a span is
(from the structure), the zones, the window, copying, the checks, the tags and the beam rebar
sets of earlier versions turned into them."""
import copy
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_rebar_qa import _model, _zone  # noqa: E402
from PySide6 import QtWidgets  # noqa: E402

from structstudio.model.beam_rebar import (MOMENT, PINNED, FREE, SpanRebar, auto_tag_spans, convert_beam_sets,
                                           copy_to_spans, end_info, read_span, span_problems, span_rows, spans_of,
                                           tag_conflicts, write_span, zone_layout)
from structstudio.model.objects import Frame, Point
from structstudio.model.properties import FrameSection
from structstudio.model.reinforcement import BarLayer, BeamReinforcement, BeamZone


@pytest.fixture(scope="module")
def app():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _bars(top_start=(2, "DB16"), top_end=(2, "DB16"), bottom_mid=(2, "DB16"), bottom_end=(2, "DB16")):
    z = lambda top, bottom: BeamZone(top=BarLayer(*top), bottom=BarLayer(*bottom), stirrup_size="RB9",
                                     stirrup_legs=2, stirrup_spacing=0.15)
    return SpanRebar("SD40", "SR24", 0.03, corner_top="DB16", corner_bottom="DB16",
                     zones={"start": z(top_start, bottom_end), "mid": z((2, "DB16"), bottom_mid),
                            "end": z(top_end, bottom_end)})


def _span(m, frame):
    return spans_of(m, [frame])[0][0]


def test_what_each_end_of_a_span_is_comes_from_the_structure():
    m = _model(xs=(0, 6, 12, 15), cols=(0, 6, 12))
    s0, s6, s12 = _span(m, "B0"), _span(m, "B6"), _span(m, "B12")
    e0 = end_info(m, s0)
    assert [e["kind"] for e in e0] == [MOMENT, MOMENT]
    assert e0[0]["why"] == "built into column C0" and e0[1]["why"] == "continues into B6"
    assert end_info(m, s6)[1]["why"] == "continues into cantilever B12"
    assert [e["kind"] for e in end_info(m, s12)] == [MOMENT, FREE]
    # the zones: L/4 from the end support, L/3 of the longer span over a support the beam goes on
    # over, the greater of L/3 and the cantilever's length at the cantilever's support
    assert zone_layout(m, s0) == [("start", 0.0, 1.5), ("mid", 1.5, 4.0), ("end", 4.0, 6.0)]
    assert zone_layout(m, s6) == [("start", 6.0, 8.0), ("mid", 8.0, 9.0), ("end", 9.0, 12.0)]
    assert zone_layout(m, s12) == [("mid", 12.0, 15.0)]
    # an end released for moment: pinned - and the next span's end there no longer goes on over it
    m.frames["B6"].releases_i = (False, False, False, False, False, True)
    assert end_info(m, s6)[0]["kind"] == PINNED and "released for moment" in end_info(m, s6)[0]["why"]
    assert end_info(m, s0)[1]["kind"] == MOMENT and "built into column C6" in end_info(m, s0)[1]["why"]
    # (2026-12-09, on purpose: the ends come from the model only - a kind kept in the bars of an
    # earlier version is not used; the model's releases and restraints are changed instead)
    r = _bars()
    r.start_kind = PINNED
    e = end_info(m, s0, r)[0]
    assert e["kind"] == MOMENT and e["why"] == "built into column C0"


def test_a_pinned_support_a_fixed_one_and_a_girder():
    m = _model(xs=(0, 6), cols=())
    # B0: on a pinned support at P0, framing into a girder at P6 (G1-G2, deeper, across it)
    m.points["P0"].restraints = (True, True, True, False, False, False)
    m.points["GA"] = Point("GA", 6, -5, 3)
    m.points["GB"] = Point("GB", 6, 5, 3)
    m.points["GA0"] = Point("GA0", 6, -5, 0, restraints=(True,) * 6)
    m.points["GB0"] = Point("GB0", 6, 5, 0, restraints=(True,) * 6)
    for n, a, b in (("G1", "GA", "P6"), ("G2", "P6", "GB")):
        m.frames[n] = Frame(n, a, b, "G40x80", story="S1")
    for n, a, b in (("CA", "GA0", "GA"), ("CB", "GB0", "GB")):
        m.frames[n] = Frame(n, a, b, "C40", type="Column", story="S1")
    e = end_info(m, _span(m, "B0"))
    assert e[0]["kind"] == PINNED and e[0]["why"] == "pinned support P0"
    assert e[1]["kind"] == PINNED and "rests on girder G" in e[1]["why"]
    # the rotation about the axis the beam bends about held: fixed
    m.points["P0"].restraints = (True, True, True, False, True, False)  # (beam along x: bends about y)
    assert end_info(m, _span(m, "B0"))[0]["kind"] == MOMENT


def test_bars_kept_along_each_frame_read_along_the_line():
    m = _model(xs=(0, 6, 12), cols=(0, 6, 12))
    f = m.frames["B6"]
    f.point_i, f.point_j = f.point_j, f.point_i  # (drawn the other way)
    sp = _span(m, "B6")
    r = _bars(top_start=(3, "DB16"), top_end=(4, "DB16"))
    write_span(m, sp, r)
    assert f.rebar.zones["start"].top.total() == 4  # (its own start: the line's end)
    back = read_span(m, sp)
    assert back.zones["start"].top.total() == 3 and back.zones["end"].top.total() == 4
    write_span(m, sp, None)
    assert f.rebar is None


def test_spans_picked_must_be_one_line_one_after_the_other(app):
    from structstudio.app.beam_rebar_dialog import pick_spans
    m = _model(xs=(0, 6, 12, 18), cols=(0, 6, 12, 18))
    spans, left = pick_spans(m, ["B0", "B6", "C0"])
    assert [s.frames for s in spans] == [["B0"], ["B6"]] and left == []
    with pytest.raises(ValueError, match="not one after the other"):
        pick_spans(m, ["B0", "B12"])
    with pytest.raises(ValueError, match="No concrete beam"):
        pick_spans(m, ["C0"])
    m.points["Y0"] = Point("Y0", 0, 8, 3)
    m.frames["Y"] = Frame("Y", "P0", "Y0", "B30x60", story="S1")
    m.points["Y0"].restraints = (True, True, True, False, False, False)
    with pytest.raises(ValueError, match="2 beam lines"):
        pick_spans(m, ["B0", "Y"])
    m.frames["STL"] = Frame("STL", "P0", "Y0", "STEEL", story="S1")
    with pytest.raises(ValueError, match="No concrete beam"):
        pick_spans(m, ["STL"])


def test_the_window_shares_the_bars_over_a_support_and_carries_them_on(app):
    """(2026-12-09) Over a support that takes moment the top bars of the two sides are one set of
    bars: a new span starts from the span beyond; edited on one side, the other follows (a tab
    not opened yet too); a span beyond the ones shown takes them on OK - always, so the two
    sides never differ.  The ends are shown from the model, not set here."""
    from structstudio.app.document import Document
    from structstudio.app.beam_rebar_dialog import BeamRebarDialog
    m = _model(xs=(0, 6, 12, 18), cols=(0, 6, 12, 18))
    doc = Document(m)
    s6 = _span(m, "B6")
    write_span(m, s6, _bars(top_start=(3, "DB16")))
    d = BeamRebarDialog(doc, ["B0"])
    # (2026-12-11, on purpose: the whole beam line shown, the window at the span selected)
    assert [sp.frames for sp in d.spans] == [["B0"], ["B6"], ["B12"]] and d.tabs.count() == 3
    assert d.picked == [d.spans[0].key()] and d.tabs.currentIndex() == 0
    t = d.tab_of[d.picked[0]]
    assert t.panels["end"].top_stack.value()[0].total() == 3  # (new: from the span beyond, over the support)
    d.redraw()
    # (2026-12-09, on purpose: the ends short on the line, their reasons in the tooltip)
    assert t.ends.text() == "Ends: moment · moment" and "start moment (built into column C0)" in t.ends.toolTip()
    assert not hasattr(t, "kind_boxes")
    t.panels["end"].top_stack.set_value([BarLayer.of((2, "DB16"), (2, "DB20"))], "DB16")
    t.panels["end"].changed.emit()
    d.redraw()
    # (2026-12-11, on purpose: B6 is shown now - it follows in the window, not on OK as a span beyond)
    assert d.work[s6.key()].zones["start"].top.text() == "2-DB16 + 2-DB20"
    assert not d.gets_bars(d.spans[2].key())  # (B12: shown, no bars, not edited)
    d.accept()
    assert read_span(doc.model, _span(doc.model, "B0")).zones["end"].top.text() == "2-DB16 + 2-DB20"
    assert read_span(doc.model, s6).zones["start"].top.text() == "2-DB16 + 2-DB20"  # (carried on)
    assert read_span(doc.model, _span(doc.model, "B12")) is None  # (given no bars)
    assert not [p for p in span_problems(doc.model) if p[1] == "REBAR_SUPPORT_MISMATCH"]
    doc.undo()
    assert read_span(doc.model, s6).zones["start"].top.text() == "3-DB16"
    # two spans shown: the support between them one set of bars - the second tab not opened yet
    d = BeamRebarDialog(doc, ["B0", "B6"])
    k0, k6 = d.picked
    assert k6 not in d.tab_of  # (made when first opened)
    t0 = d.tab_of[k0]
    t0.panels["end"].top_stack.set_value([BarLayer.of((2, "DB16"), (1, "DB20"))], "DB16")
    t0.panels["end"].changed.emit()
    assert d.work[k6].zones["start"].top.text() == "2-DB16 + 1-DB20"
    d.tabs.setCurrentIndex(1)
    t6 = d.tab_of[k6]
    assert t6.panels["start"].top_stack.value()[0].text() == "2-DB16 + 1-DB20"
    t6.panels["start"].top_stack.set_value([BarLayer.of((2, "DB16"), (2, "DB12"))], "DB16")
    t6.panels["start"].changed.emit()
    assert t0.panels["end"].top_stack.value()[0].text() == "2-DB16 + 2-DB12"
    # the corner bars: always 2 (the count fixed), of any size
    t6.panels["mid"].top_stack.rows[0].size.set_size("DB20")
    t6.panels["mid"].top_stack.rows[0].count.setValue(4)
    assert not t6.panels["mid"].top_stack.rows[0].count.isEnabled()
    assert t6.panels["mid"].value().top.groups()[0] == (2, "DB20")
    # the lengths of a span's own: a custom reach, the bottom bars' cut-off
    t6.reach_end.setCurrentIndex(t6.reach_end.findData("custom"))
    t6.reach_end_len.set_model_value(1.8)
    t6.bottom_cut.setCurrentIndex(t6.bottom_cut.findData("L/5"))
    d.accept()
    r6 = read_span(doc.model, _span(doc.model, "B6"))
    assert r6.end_reach == "custom" and r6.end_reach_len == pytest.approx(1.8) and r6.bottom_cut == "L/5"
    assert zone_layout(doc.model, _span(doc.model, "B6"), r6)[-1] == ("end", pytest.approx(10.2), 12.0)
    from structstudio.model.beam_rebar import bottom_layout
    assert bottom_layout(doc.model, _span(doc.model, "B6"), r6)[1] == ("mid", pytest.approx(7.2), pytest.approx(10.8))
    assert read_span(doc.model, _span(doc.model, "B0")).zones["end"].top.text() == "2-DB16 + 2-DB12"
    assert not [p for p in span_problems(doc.model) if p[1] == "REBAR_SUPPORT_MISMATCH"]


def test_copy_goes_to_the_same_size_mirrored_by_the_ends():
    m = _model(xs=(0, 6, 12, 18), cols=(0, 6, 12, 18))
    m.frames["B12"].section = "G40x80"
    m.frames["B0"].releases_i = (False, False, False, False, False, True)  # (B0: pinned at its start)
    m.frames["B6"].releases_j = (False, False, False, False, False, True)  # (B6: pinned at its end)
    s0, s6, s12 = (_span(m, n) for n in ("B0", "B6", "B12"))
    write_span(m, s0, _bars(top_start=(2, "DB16"), top_end=(4, "DB16")))
    res = copy_to_spans(m, s0, [s6, s12])
    assert [(t.frames, flip) for t, flip, _d in res["done"]] == [(["B6"], True)]
    assert [t.frames for t, _w in res["skipped"]] == [["B12"]] and "another size" in res["skipped"][0][1]
    r6 = read_span(m, s6)
    assert r6.zones["start"].top.total() == 4 and r6.zones["end"].top.total() == 2  # (mirrored)
    assert read_span(m, s12) is None


def test_the_checks_of_the_beams_bars():
    m = _model(xs=(0, 6, 12), cols=(0, 6, 12))
    s0, s6 = _span(m, "B0"), _span(m, "B6")
    write_span(m, s0, _bars(top_end=(4, "DB16"), bottom_mid=(4, "DB20"), bottom_end=(2, "DB12")))
    write_span(m, s6, _bars())
    codes = {c for _sev, c, _msg, _f in span_problems(m)}
    assert "REBAR_SUPPORT_MISMATCH" in codes  # (4-DB16 one side of the support, 2-DB16 the other)
    assert "REBAR_BOTTOM_INTO_SUPPORT" in codes  # (2-DB12 < 1/4 of 4-DB20, ACI 318-19 9.7.3.8.1)
    r = read_span(m, s0)
    r.zones["mid"].bottom = BarLayer(12, "DB20")
    write_span(m, s0, r)
    assert "REBAR_BARS_DONT_FIT" in {c for _s, c, _m, _f in span_problems(m)}
    # a span of two frames with different bars
    from structstudio.app.document import Document
    from structstudio.app.tools import divide_frames
    doc = Document(m)
    a, b = divide_frames(doc, ["B6"], 2)
    doc.model.frames[b].rebar = None
    assert "REBAR_SPAN_MISMATCH" in {c for _s, c, _m, _f in span_problems(doc.model)}
    # and in Check Model
    from structstudio.model.checks import geometry_issues
    assert "REBAR_SPAN_MISMATCH" in {i.code for i in geometry_issues(doc.model)}


def test_auto_tag_gives_one_tag_to_the_same_details():
    m = _model(xs=(0, 6, 12, 18), cols=(0, 6, 12, 18))
    s0, s6, s12 = (_span(m, n) for n in ("B0", "B6", "B12"))
    write_span(m, s0, _bars(top_end=(3, "DB16")))
    write_span(m, s12, _bars(top_start=(3, "DB16")))  # (the same as B0 seen from its other end)
    write_span(m, s6, _bars(top_start=(3, "DB16"), top_end=(3, "DB16"), bottom_mid=(3, "DB20")))
    assert auto_tag_spans(m) == 3
    tags = {n: read_span(m, s).label for n, s in (("B0", s0), ("B6", s6), ("B12", s12))}
    assert tags["B0"] == tags["B12"] and tags["B6"] != tags["B0"] and set(tags.values()) == {"B1", "B2"}
    r = read_span(m, s6)
    r.label, r.tag_locked = "B9", True
    write_span(m, s6, r)
    auto_tag_spans(m)
    assert read_span(m, s6).label == "B9"
    r = read_span(m, s12)
    r.label = "B9"
    write_span(m, s12, r)
    assert tag_conflicts(m) and tag_conflicts(m)[0][0] == "B9"
    rows = span_rows(m)
    assert [r_["span"] for r_ in rows] == ["Span B0", "Span B6", "Span B12"] and rows[1]["tag"] == "B9"


def test_beam_rebar_sets_of_earlier_versions_become_the_spans_bars(app, tmp_path):
    from structstudio.app.document import Document
    m = _model(xs=(0, 6, 12, 15), cols=(0, 6, 12))
    z = {"end": _zone((3, "DB16")), "mid": _zone((2, "DB16")), "interior": _zone((4, "DB16")),
         "mid_int": _zone((2, "DB16"), 1), "cant_supp": _zone((5, "DB16"))}
    m.design.beam_reinforcement["BS1"] = BeamReinforcement("BS1", "SD40", "SR24", 0.03, copy.deepcopy(z),
                                                           corner_top="DB16", corner_bottom="DB16", label="B1",
                                                           locked=False)
    for n in ("B0", "B6", "B12"):
        m.frames[n].reinforcement = "BS1"
    from structstudio.model.reinforcement import ColumnReinforcement
    m.design.column_reinforcement["CS1"] = ColumnReinforcement("CS1", "SD40", "SR24", 0.04, "DB20", 3, 3, 8, "RB9",
                                                               2, 2, 0.15, label="C2")
    m.frames["C6"].reinforcement = "CS1"
    p = str(tmp_path / "old.json")
    m.to_json(p)
    doc = Document(Model_empty())
    doc.open(p)
    mm = doc.model
    assert not mm.design.beam_reinforcement and all(mm.frames[n].reinforcement is None for n in ("B0", "B6", "B12"))
    r0, r6, r12 = (read_span(mm, _span(mm, n)) for n in ("B0", "B6", "B12"))
    assert (r0.zones["start"].top.total(), r0.zones["mid"].top.total(), r0.zones["end"].top.total()) == (3, 2, 4)
    assert (r6.zones["start"].top.total(), r6.zones["mid"].top.total(), r6.zones["end"].top.total()) == (4, 3, 5)
    assert list(r12.zones) == ["mid"] and r12.zones["mid"].top.total() == 5
    assert r0.label == "B1" and not r0.locked
    assert any("bars are a property of the beam" in text and "B12" not in text for _lv, text in doc.notes)
    # (2026-12-09) the column sets too: each column's own bars
    assert not mm.design.column_reinforcement and mm.frames["C6"].reinforcement is None
    assert mm.frames["C6"].rebar.bar_size == "DB20" and mm.frames["C6"].rebar.label == "C2"
    assert any("bars are a property of the column" in text for _lv, text in doc.notes)


def Model_empty():
    from structstudio.model.model import Model
    return Model("empty", "kN m")


def test_converting_in_memory_and_the_labels(app, request):
    from structstudio.app.document import Document
    from structstudio.app.mainwindow import MainWindow
    from structstudio.app.scene import build_rebar_set_labels
    from structstudio.app import beam_rebar_dialog as brd
    m = _model(xs=(0, 6, 12), cols=(0, 6, 12))
    m.design.beam_reinforcement["BS1"] = BeamReinforcement("BS1", "SD40", "SR24", 0.03, {"mid": _zone()},
                                                           corner_top="DB16", corner_bottom="DB16", label="B7")
    m.frames["B0"].reinforcement = "BS1"
    w = MainWindow(Document(m))

    def _close():
        w.doc.dirty = False
        w.close()
        w.deleteLater()
    request.addfinalizer(_close)
    orig = brd.BeamRebarDialog.exec
    brd.BeamRebarDialog.exec = lambda self: 0
    try:
        w.state.set_selection(["B6"])
        w.add_beam_rebar()  # (the set still in the model: turned into the span's bars first, undoable)
    finally:
        brd.BeamRebarDialog.exec = orig
    mm = w.doc.model
    assert not mm.design.beam_reinforcement and read_span(mm, _span(mm, "B0")).label == "B7"
    acts = build_rebar_set_labels(mm)
    assert "rebar_locked" in acts and "rebar_none" in acts
    hier = acts["rebar_locked"].GetMapper().GetInputAlgorithm()
    arr = hier.GetInputDataObject(0, 0).GetPointData().GetAbstractArray("labels")
    assert arr.GetValue(0) == "B7"
    # Copy Beam Rebar: B0 to the beams picked next
    w.state.set_selection(["B0"])
    w.copy_beam_rebar()
    assert w._pending_assign is not None
    w.state.set_selection(["B6"])
    w.run_pending_assign()
    assert read_span(mm, _span(mm, "B6")) is not None and read_span(mm, _span(mm, "B6")).label == ""
    w.doc.undo()
    assert read_span(w.doc.model, _span(w.doc.model, "B6")) is None


def test_stirrup_zones_are_apart_from_the_top_bars_reach():
    """(2026-12-09) The closer stirrups at a support have a zone of their own: 2h from the face of
    the support (ACI 318-19 18.6.4.1) by default, or a part of the span, or as the top bars."""
    from structstudio.model.beam_rebar import stirrup_layout
    m = _model(xs=(0, 6, 12), cols=(0, 6, 12))
    s0 = _span(m, "B0")
    r = _bars()
    assert r.stirrup_zone == "2h"
    lay = stirrup_layout(m, s0, r, faces=(0.2, 0.2))  # (C40 columns: the faces 0.2 off the centres)
    assert lay == [("start", 0.0, pytest.approx(1.4)), ("mid", pytest.approx(1.4), pytest.approx(4.6)),
                   ("end", pytest.approx(4.6), 6.0)]
    assert zone_layout(m, s0, r)[0] == ("start", 0.0, 1.5)  # (the top bars: L/4 - apart)
    r.stirrup_zone = "L/5"
    assert stirrup_layout(m, s0, r)[0][2] == pytest.approx(1.2)
    r.stirrup_zone = "bars"
    assert stirrup_layout(m, s0, r) == zone_layout(m, s0, r)
    assert stirrup_layout(m, _span(_model(xs=(0, 6, 9), cols=(0, 6)), "B6"), r) == [("mid", 6.0, 9.0)]


def _scene():
    """Spans on columns (a column on to the floor above at x = 6), the span 12-18 drawn in two
    pieces with a column standing on it at x = 15, a cantilever to 21, grid lines A-D."""
    from structstudio.model.objects import GridLine, GridSystem
    m = _model(xs=(0, 6, 12, 18, 21), cols=(0, 6, 12, 18))
    m.points["T6"] = Point("T6", 6, 0, 6)
    m.frames["CU6"] = Frame("CU6", "P6", "T6", "C40", type="Column", story="S2")
    del m.frames["B12"]
    m.points["P15"] = Point("P15", 15, 0, 3)
    m.frames["B12"] = Frame("B12", "P12", "P15", "B30x60", story="S1")
    m.frames["B15"] = Frame("B15", "P15", "P18", "B30x60", story="S1")
    m.points["T15"] = Point("T15", 15, 0, 6)
    m.frames["CP15"] = Frame("CP15", "P15", "T15", "C40", type="Column", story="S2")
    m.grid_systems["G1"] = GridSystem("G1")
    for i, x in enumerate((0, 6, 12, 18)):
        m.grid_lines.append(GridLine("G1", "ABCD"[i], "X", x))
    m.grid_lines.append(GridLine("G1", "1", "Y", 0))
    return m


def test_the_elevation_shows_the_structure_as_it_is(app):
    """(2026-12-09) The elevation: the spans selected and some of the ones beyond, to one scale
    both ways; a column below and / or above as it is, a column standing on a beam (a load, not
    a support - the span goes on under it), the grid lines crossing, the span picked shaded; a
    span drawn in pieces is one span (selected whole, else told); the bars as they run."""
    from structstudio.app.document import Document
    from structstudio.app.beam_rebar_dialog import BeamRebarDialog
    from structstudio.model.beam_rebar import grid_crossings
    m = _scene()
    sp = _span(m, "B12")
    assert sp.frames == ["B12", "B15"] and sp.kind == "span"  # (the column at 15 stands on it: no support)
    assert grid_crossings(m, sp.line) == [(0.0, "A"), (6.0, "B"), (12.0, "C"), (18.0, "D")]
    doc = Document(m)
    with pytest.raises(ValueError, match="one span drawn in 2 pieces"):
        BeamRebarDialog(doc, ["B12"])
    d = BeamRebarDialog(doc, ["B6", "B12", "B15"])
    dd = d.elev.d
    lo, hi = dd["range"]
    # (2026-12-11, on purpose: the whole line - B0 shown too, without bars)
    assert lo == pytest.approx(0.0) and hi == pytest.approx(21.0)
    sups = {round(s_["st"], 6): s_ for s_ in dd["supports"]}
    assert sups[6.0]["below"] and sups[6.0]["above"] and sups[12.0]["below"] and not sups[12.0]["above"]
    assert [round(p_["st"], 6) for p_ in dd["planted"]] == [15.0]
    assert [n for _st, n in dd["grids"]] == ["A", "B", "C", "D"]
    assert [s_["current"] for s_ in dd["spans"] if s_["mine"]] == [False, True, False, False]
    assert sorted(c["num"] for c in dd["cuts"]) == [4, 5, 6, 7, 8, 9]  # (numbered along the line)
    # the bars: the corner bars through each span, the midspan's bottom bars between their cut-offs
    mid_bottom = [b_ for b_ in dd["bars"] if b_["mine"] and not b_["top"] and b_["zone"] == "mid"]
    assert any(abs(b_["a"] - 6.75) < 1e-6 and abs(b_["b"] - 11.25) < 1e-6 for b_ in mid_bottom)  # (L/8 cut-off)
    d.tabs.setCurrentIndex(2)
    d.redraw()
    assert [s_["current"] for s_ in d.elev.d["spans"] if s_["mine"]] == [False, False, True, False]
    d._picked_at(7.0)
    assert d.tabs.currentIndex() == 1
    # the end of the line: hooked into the column's far face, less the cover
    d2 = BeamRebarDialog(doc, ["B0"])
    tops = [b_ for b_ in d2.elev.d["bars"] if b_["mine"] and b_["top"] and not b_["inset"]]
    assert any(b_["hook_a"] and b_["a"] == pytest.approx(-0.17) for b_ in tops)  # (0.4/2 - 0.03)
    d2.reject()
    # long: wider than the window, the overview shows where
    m2 = _model(xs=(0, 6, 12, 18, 24, 27), cols=(0, 6, 12, 18, 24))
    d3 = BeamRebarDialog(Document(m2), ["B0", "B6", "B12", "B18", "B24"])
    d3.resize(1100, 1000)
    d3.show()
    for _ in range(4):
        app.processEvents()
    assert d3.elev_scroll.horizontalScrollBar().maximum() > 0 and d3.overview.isVisible()
    d3._go_to(20.0)
    app.processEvents()
    a, b = d3.overview.window
    assert a < 20.0 < b
    d3.fit_line.setChecked(True)
    app.processEvents()
    assert not d3.overview.isVisible()
    d3.fit_line.setChecked(False)  # (2026-12-09: back - the overview again)
    for _ in range(4):
        app.processEvents()
    assert d3.overview.isVisible()
    d3.reject()
    # (2026-12-09) the overview has the grid lines; the spans picked all in view: no overview
    d = BeamRebarDialog(doc, ["B6", "B12", "B15"])
    assert [n for _st, n in d.overview.grids] == ["A", "B", "C", "D"]
    d.resize(1400, 1000)
    d.show()
    for _ in range(4):
        app.processEvents()
    x0, k = d.elev.current_map()  # (the scale at the view's present size, not the last paint's)
    # (2026-12-11, on purpose: the whole line is longer than the view - the overview shows; the
    # spans selected in view)
    assert (18.0 - 6.0) * k <= d.elev_scroll.viewport().width() - 8 and d.overview.isVisible()
    bar = d.elev_scroll.horizontalScrollBar()
    assert bar.value() <= x0 + 6.0 * k and x0 + 18.0 * k <= bar.value() + d.elev_scroll.viewport().width()
    d.reject()


def test_rebar_cover_follows_the_project_unless_overridden(app):
    """(2026-12-09) The cover is the project's (Design > Concrete Frame Design > Preferences) - a
    beam span or a column follows it unless overridden in its Rebar window; files before 2.9: a
    cover other than the default is the member's own."""
    from structstudio.app.document import Document
    from structstudio.app.beam_rebar_dialog import BeamRebarDialog
    from structstudio.app.concrete_prefs_dialog import ConcretePrefsDialog
    from structstudio.model.column_rebar import ColumnRebar
    from structstudio.model.model import Model
    from structstudio.model.rebar_defaults import default_cover
    m = _model(xs=(0, 6, 12), cols=(0, 6, 12))
    col = next(n for n, f in m.frames.items() if f.type == "Column")
    m.frames[col].rebar = ColumnRebar(long_material="SD40", tie_material="SR24", cover=0.04, bar_size="DB16",
                                      tie_size="RB9")
    write_span(m, _span(m, "B0"), _bars())
    write_span(m, _span(m, "B6"), _bars())
    assert default_cover(m, "Beam") == pytest.approx(0.03) and default_cover(m, "Column") == pytest.approx(0.04)
    doc = Document(m)
    p = ConcretePrefsDialog(doc)
    p.beam.set_model_value(0.04)
    p.column.set_model_value(0.05)
    p.accept()
    assert read_span(doc.model, _span(doc.model, "B0")).cover == pytest.approx(0.04)
    assert doc.model.frames[col].rebar.cover == pytest.approx(0.05)
    # the window: the project's cover, greyed - overridden for B0 only
    d = BeamRebarDialog(doc, ["B0"])
    assert not d.cover.isEnabled() and d.cover.model_value() == pytest.approx(0.04)
    d.cover_own.setChecked(True)
    d.cover.set_model_value(0.035)
    d.accept()
    r0 = read_span(doc.model, _span(doc.model, "B0"))
    assert r0.cover_own and r0.cover == pytest.approx(0.035)
    p = ConcretePrefsDialog(doc)
    p.beam.set_model_value(0.045)
    p.accept()
    assert read_span(doc.model, _span(doc.model, "B0")).cover == pytest.approx(0.035)  # (its own)
    assert read_span(doc.model, _span(doc.model, "B6")).cover == pytest.approx(0.045)
    # unticked again: back to the project's
    d = BeamRebarDialog(doc, ["B0"])
    assert d.cover_own.isChecked()
    d.cover_own.setChecked(False)
    assert d.cover.model_value() == pytest.approx(0.045)
    d.accept()
    r0 = read_span(doc.model, _span(doc.model, "B0"))
    assert not r0.cover_own and r0.cover == pytest.approx(0.045)
    # a file before 2.9: a cover other than the default is the member's own
    m2 = _model(xs=(0, 6, 12), cols=(0, 6, 12))
    write_span(m2, _span(m2, "B0"), _bars())
    b6 = _bars()
    b6.cover = 0.035
    write_span(m2, _span(m2, "B6"), b6)
    data = m2.to_dict()
    data["schema_version"] = "2.8"
    m3 = Model.from_dict(data)
    assert not read_span(m3, _span(m3, "B0")).cover_own and read_span(m3, _span(m3, "B6")).cover_own



def test_a_column_smaller_above_bends_or_dowels_its_bars():
    """(2026-12-09) ACI 318-19 10.7.4: a face set back less than 75 mm - the bars bent over at
    1 in 6 below the floor; 75 mm or more - separate dowels; larger above - dowels."""
    from structstudio.model.column_rebar import offset_notes
    from structstudio.model.properties import FrameSection
    m = _model()
    for n, b in (("C35", 0.35), ("C25", 0.25), ("C50", 0.5)):
        sec = FrameSection(n, material="C28", shape="Rectangular", t3=b, t2=b)
        sec.update_properties()
        m.add_frame_section(sec)
    bent = offset_notes(m, "C0", "U0", "C40", "C35", 1000.0, "mm")
    assert len(bent) == 1 and "set back 25 mm (both sides)" in bent[0] and "1 in 6 (rise 150 mm)" in bent[0]
    dowel = offset_notes(m, "C0", "U0", "C40", "C25", 1000.0, "mm")
    assert "\u2265 75 mm" in dowel[0] and "10.7.4.2" in dowel[0]
    assert "larger" in offset_notes(m, "C0", "U0", "C40", "C50", 1000.0, "mm")[0]
    assert offset_notes(m, "C0", "U0", "C40", "C40", 1000.0, "mm") == []


def test_the_column_window_shows_the_stack_and_takes_the_column_below(app):
    """(2026-12-09) The column window draws the whole stack (the columns shown strong, the
    others with their tag or N.A); Same bars as the column below; a section given here changes
    the model on OK; the labels in the windows show a column's tag."""
    from structstudio.app.document import Document
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    from structstudio.app.scene import build_rebar_set_labels
    from test_rebar_qa import _stack_model
    m = _stack_model(3)
    doc = Document(m)
    d = ColumnRebarDialog(doc, ["C0", "U0"])
    data = d.stack_view.storeys
    assert [s_["frame"] for s_ in data] == ["C0", "U0", "V0"] and [s_["mine"] for s_ in data] == [True, True, False]
    assert data[2]["set"] == ""  # (V0: no bars - N.A)
    d.tab_of["C0"].bars_2.setValue(5)
    d._same_below(d.tab_of["U0"])
    assert d.tab_of["U0"].bars_2.value() == 5
    # (2026-12-11, on purpose: one tag for the column base to top - in the window, not a storey's tab)
    d.tag.setText("C7")
    d._give_section(d.tab_of["U0"], "G40x80")
    d.accept()
    fr = doc.model.frames
    assert fr["U0"].section == "G40x80" and fr["U0"].rebar.bars_2 == 5 and fr["U0"].rebar.label == "C7" == \
        fr["C0"].rebar.label
    acts = build_rebar_set_labels(doc.model)
    arr = acts["rebar_locked"].GetMapper().GetInputAlgorithm().GetInputDataObject(0, 0).GetPointData() \
        .GetAbstractArray("labels")
    assert "C7" in {arr.GetValue(i) for i in range(arr.GetNumberOfValues())}
    doc.undo()
    assert doc.model.frames["U0"].section == "C40" and doc.model.frames["U0"].rebar is None


def test_master_sections_and_sections_the_same_as_one(app):
    """(2026-12-09) A section can be a master; another can be the same as a master (its bars
    follow it, not edited there); over a support the other side still follows (one set of bars),
    a section whose bars that changes is no longer the same (told); kept with the bars, and a
    span not shown follows its master on OK."""
    from structstudio.app.document import Document
    from structstudio.app.beam_rebar_dialog import BeamRebarDialog
    m = _model(xs=(0, 6, 12, 18), cols=(0, 6, 12, 18))
    doc = Document(m)
    d = BeamRebarDialog(doc, ["B0", "B6", "B12"])
    k0, k6, k12 = (sp.key() for sp in d.spans)
    t0 = d.tab_of[k0]
    t0.panels["mid"].master_box.setChecked(True)
    t0.panels["end"].master_box.setChecked(True)
    d.tabs.setCurrentIndex(2)
    t12 = d.tab_of[k12]
    cb = t12.panels["mid"].same_box
    assert [cb.itemText(i) for i in range(cb.count())] == ["Own bars", "Same as 2", "Same as 3"]
    cb.setCurrentIndex(1)
    d._same_chosen(t12, "mid")
    assert not t12.panels["mid"].top_stack.isEnabled() and not t12.panels["mid"].master_box.isEnabled()
    # the master edited: the section the same as it follows
    t0.panels["mid"].bottom_stack.set_value([BarLayer.of((2, "DB16"), (2, "DB20"))], "DB16")
    t0.panels["mid"].changed.emit()
    assert t12.panels["mid"].value().bottom.text() == "2-DB16 + 2-DB20"
    # a support section the same as a support master: both supports follow, with the other sides
    cb = t12.panels["start"].same_box
    cb.setCurrentIndex(cb.findData(d._ref_of[(k0, "end")]))
    d._same_chosen(t12, "start")
    t0.panels["end"].top_stack.set_value([BarLayer.of((2, "DB16"), (2, "DB12"))], "DB16")
    t0.panels["end"].changed.emit()
    assert d.work[k6].zones["start"].top.text() == "2-DB16 + 2-DB12"  # (over the support: one set)
    assert t12.panels["start"].value().top.text() == "2-DB16 + 2-DB12"  # (the same as the master)
    assert d.work[k6].zones["end"].top.text() == "2-DB16 + 2-DB12"  # (and over its support)
    d.accept()
    r12 = read_span(doc.model, _span(doc.model, "B12"))
    r0 = read_span(doc.model, _span(doc.model, "B0"))
    assert sorted(r0.masters) == ["end", "mid"] and set(r12.same_as) == {"mid", "start"}
    # the span with the master alone: the one not shown follows on OK
    d = BeamRebarDialog(doc, ["B0"])
    t0 = d.tab_of[d.picked[0]]
    t0.panels["mid"].bottom_stack.set_value([BarLayer.of((3, "DB20"))], "DB16")
    t0.panels["mid"].changed.emit()
    d.accept()
    assert read_span(doc.model, _span(doc.model, "B12")).zones["mid"].bottom.text() == "3-DB20"
    # B12 selected: (2026-12-11, on purpose) the whole line shown - its master too, by its number;
    # the bars not edited here
    d = BeamRebarDialog(doc, ["B12"])
    t12 = d.tab_of[d.picked[0]]
    assert t12.panels["mid"].same_box.currentText() == "Same as 2"
    assert not t12.panels["mid"].bottom_stack.isEnabled()
    d.reject()
    # the other side of a support changed: no longer the same as the master (told)
    d = BeamRebarDialog(doc, ["B0", "B6", "B12"])
    k0, k6, k12 = (sp.key() for sp in d.spans)
    d.tabs.setCurrentIndex(1)
    t6 = d.tab_of[k6]
    t6.panels["end"].top_stack.set_value([BarLayer.of((4, "DB16"))], "DB16")
    t6.panels["end"].changed.emit()
    d.redraw()
    assert (k12, "start") not in d.links and any("no longer same as master" in x for x in d.checks.texts())
    # a master unticked: the sections the same as it keep their bars, their own again
    d.tab_of[k0].panels["mid"].master_box.setChecked(False)
    assert (k12, "mid") not in d.links
    d.accept()
    assert read_span(doc.model, _span(doc.model, "B12")).same_as == {}


def test_corner_count_locked_keeps_every_bar(app):
    """(2026-12-09) A layer given as one group of 3 with the corner count locked: 2 corners + 1, no
    bar lost."""
    from structstudio.app.reinforcement_dialogs import BarRow
    m = _model()
    row = BarRow(m, 1000.0, "mm")
    row.lock_count()
    row.set_value(BarLayer.of((3, "DB20")), "DB16")
    assert row.value().total() == 3


def test_inner_stirrup_legs_hang_on_middle_bars_top_and_bottom(app):
    """(2026-12-09) An inner leg is a single leg hooked around a middle bar of the 1st top layer
    and one of the 1st bottom layer below it: 3 legs need such a pair, else said (window, Check
    Model); the legs box allows only as many as there are pairs."""
    from structstudio.app.document import Document
    from structstudio.app.beam_rebar_dialog import BeamRebarDialog
    from structstudio.model.beam_rebar import span_problems
    from structstudio.model.reinforcement import leg_bars, legs_problem
    b, c, td = 0.3, 0.03, 0.009
    assert len(leg_bars(b, c, td, [0.016] * 3, [0.016] * 3)) == 1  # (the middle bars, one above the other)
    assert leg_bars(b, c, td, [0.016] * 3, [0.016] * 2) == []  # (no middle bar below)
    assert leg_bars(b, c, td, [0.016] * 4, [0.016] * 3) == []  # (not one above the other)
    assert legs_problem(3, []) and not legs_problem(2, []) and not legs_problem(3, [(0, 0, 0.016, 0.016)])
    m = _model()
    r = _bars()
    r.zones["mid"].stirrup_legs = 3
    write_span(m, _span(m, "B0"), r)
    assert any(p[1] == "REBAR_STIRRUP_LEGS" for p in span_problems(m))
    d = BeamRebarDialog(Document(m), ["B0"])
    t = d.tab_of[d.picked[0]]
    pn = t.panels["mid"]
    d.redraw()
    assert "3 legs need 1 middle bar" in pn.view.problem
    assert any(x.startswith("B0 · 2: ") and "3 legs need 1 middle bar" in x for x in d.checks.texts())
    pn.top_stack.set_value([BarLayer.of((2, "DB16"), (1, "DB16"))], "DB16")
    pn.bottom_stack.set_value([BarLayer.of((2, "DB16"), (1, "DB16"))], "DB16")
    pn.changed.emit()
    d.redraw()
    assert pn.view.problem == "" and pn.legs.maximum() == 3
    pn.view.grab()  # (drawn: the inner leg hooked on the middle bars)
    d.reject()


def test_tie_legs_are_placed_symmetrically(app):
    """(2026-12-09) Inner legs (beam stirrups, column ties) spread evenly between the outer legs
    onto the nearest middle bars - symmetric; an odd number of inner legs with no middle bar is
    said."""
    from structstudio.app.reinforcement_views import ColumnSectionView, _inner
    from structstudio.model.reinforcement import spread_legs
    assert _inner(5, 4) == [1, 3] and _inner(5, 3) == [2] and _inner(6, 4) == [2, 3] and _inner(5, 5) == [1, 2, 3]
    assert not spread_legs([1.0, 2.0], 0.0, 3.0, 1)[1]  # (4 bars, 3 legs: no middle bar)
    v = ColumnSectionView()
    v.set_data({"b": 0.4, "h": 0.4}, 5, 5, 8, 0.02, 0.009, 0.04, 4, 3, 1000.0, "mm")
    assert v.problem == ""
    v.set_data({"b": 0.4, "h": 0.4}, 4, 4, 8, 0.02, 0.009, 0.04, 3, 4, 1000.0, "mm")
    assert "not symmetric" in v.problem
    v.grab()


def _clipped(root):
    """The texts of ``root`` cut by their boxes: labels, lists (a size list by its name when the
    box is narrow), number boxes."""
    out = []
    for w in root.findChildren(QtWidgets.QWidget):
        if not w.isVisibleTo(root) or w.width() <= 0:
            continue
        fm = w.fontMetrics()
        if isinstance(w, QtWidgets.QLabel) and not w.wordWrap() and w.text():
            if fm.horizontalAdvance(w.text()) > w.width() + 2:
                out.append(w.text())
        elif isinstance(w, QtWidgets.QComboBox) and w.currentText():
            opt = QtWidgets.QStyleOptionComboBox()
            w.initStyleOption(opt)
            field = w.style().subControlRect(QtWidgets.QStyle.CC_ComboBox, opt,
                                             QtWidgets.QStyle.SC_ComboBoxEditField, w)
            txt = w.currentText()
            if hasattr(w, "set_size") and w.currentData() and fm.horizontalAdvance(txt) + 4 > field.width():
                txt = w.currentData()  # (a size list: its name in a narrow box)
            if fm.horizontalAdvance(txt) + 4 > field.width():
                out.append(txt)
        elif isinstance(w, QtWidgets.QAbstractSpinBox):
            le = w.findChild(QtWidgets.QLineEdit)
            if le is not None and le.text() and fm.horizontalAdvance(le.text()) + 4 > le.width():
                out.append(le.text())
    return out


def test_no_text_cut_in_the_rebar_windows_on_a_small_screen(app):
    """(2026-12-09) At 1340 x 700 (a 1366 x 768 screen) every label, list and number box of the
    beam and column windows shows its text whole."""
    from structstudio.app.document import Document
    from structstudio.app.beam_rebar_dialog import BeamRebarDialog
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    from test_rebar_qa import _stack_model
    d = BeamRebarDialog(Document(_scene()), ["B6", "B12", "B15"])
    d.resize(1340, 700)
    d.show()
    for i in range(d.tabs.count()):
        d.tabs.setCurrentIndex(i)
        d.tab_of[d.spans[i].key()].lengths_btn.setChecked(True)
        for _ in range(4):
            app.processEvents()
        assert _clipped(d) == []
    d.reject()
    c = ColumnRebarDialog(Document(_stack_model(3)), ["C0", "U0", "V0"])
    c.resize(1340, 700)
    c.show()
    for _ in range(4):
        app.processEvents()
    assert _clipped(c) == []
    c.reject()


def test_seismic_detailing_switch(app):
    """(2026-12-09) One switch (Concrete Frame Design > Preferences): on - beams' closer stirrups
    over 2h, columns' closer ties over lo, at most the spacing ACI 318-19 allows (special: 18.6.4.4,
    18.7.5.3, 18.7.5.5; intermediate: 18.4.2.4, 18.4.3.3), said by Check Model; off - none."""
    from structstudio.app.document import Document
    from structstudio.app.beam_rebar_dialog import BeamRebarDialog
    from structstudio.app.concrete_prefs_dialog import ConcretePrefsDialog
    from structstudio.model.beam_rebar import span_problems, stirrup_layout
    from structstudio.model.column_rebar import ColumnRebar, column_problems, column_rows
    from structstudio.model.seismic import beam_end_limit, column_end_limit, column_end_ties, seismic_on
    m = _model(xs=(0, 6, 12), cols=(0, 6, 12))
    assert seismic_on(m)
    # the limits: special beam d/4, 6 db, 150 mm; special column so between 100 and 150 mm
    assert beam_end_limit(m, 0.55, 0.016, 0.009, 400.0)[0] == pytest.approx(0.096)
    assert beam_end_limit(m, 0.40, 0.025, 0.009, 400.0)[0] == pytest.approx(0.100)
    assert column_end_limit(m, 0.4, 0.020, 0.009, 0.15, 400.0)[0] == pytest.approx(0.100)
    m.design.concrete_frame.seismic_frame = "intermediate"
    assert beam_end_limit(m, 0.55, 0.016, 0.009, 400.0)[0] == pytest.approx(0.128)  # (8 db)
    assert column_end_limit(m, 0.4, 0.020, 0.009, 0.15, 400.0)[0] == pytest.approx(0.160)  # (8 db)
    m.design.concrete_frame.seismic_frame = "special"
    # a beam: the support stirrups at 150 > 96 mm (DB16, special) - said
    write_span(m, _span(m, "B0"), _bars())
    codes = [p for p in span_problems(m) if p[1] == "REBAR_SEISMIC_SPACING"]
    assert codes and "18.6.4.4" in codes[0][2]
    # a column: closer ties at the ends where none given - the limit over lo
    col = next(n for n, f in m.frames.items() if f.type == "Column")
    m.frames[col].rebar = ColumnRebar(long_material="SD40", tie_material="SR24", cover=0.04, bar_size="DB20",
                                      tie_size="RB9", bars_2=3, bars_3=3, tie_spacing=0.10)
    se, lb, lt = column_end_ties(m, col, m.frames[col].rebar)
    assert se == pytest.approx(0.10) and lb == pytest.approx(0.45) and lt == pytest.approx(0.45)  # (lo)
    assert "ends @100 over 450" in next(r for r in column_rows(m) if r["column"] == col)["bars"]
    # the window: a new span's support stirrups at the limit (rounded down to 25 mm)
    doc = Document(m)
    d = BeamRebarDialog(doc, ["B6"])
    t = d.tab_of[d.picked[0]]
    assert t.panels["start"].spacing.model_value() == pytest.approx(0.075)  # (96 mm -> 75)
    assert "Seismic: at most 96 mm" in t.panels["start"].spacing.toolTip()
    d.reject()
    # off: no closer zone (each section's stirrups over its own zone), no closer column ties
    p = ConcretePrefsDialog(doc)
    # (changed on purpose 15 Dec 2026: one choice None / Intermediate / Special - the switch off is None)
    p.frame.setCurrentIndex(p.frame.findData("none"))
    p.accept()
    assert not seismic_on(doc.model)
    sp = _span(doc.model, "B0")
    assert [z for z, *_r in stirrup_layout(doc.model, sp, read_span(doc.model, sp))] == ["start", "mid", "end"]
    assert column_end_ties(doc.model, col, doc.model.frames[col].rebar) == (0.0, 0.0, 0.0)
    assert not [p_ for p_ in span_problems(doc.model) + column_problems(doc.model)
                if p_[1] == "REBAR_SEISMIC_SPACING"]
    d = BeamRebarDialog(doc, ["B6"])
    t = d.tab_of[d.picked[0]]
    assert "stirrups" not in t.lengths_btn.text()
    d.reject()



def test_column_closer_ties_bottom_and_top(app):
    """(2026-12-09) The closer ties' length at each end: lo by default (Standard), or the bottom's
    and the top's own - drawn beside each end, checked against lo; files before 2.12: the one
    length at both ends."""
    from structstudio.app.document import Document
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    from structstudio.model.column_rebar import column_rows, end_length_lo
    from structstudio.model.model import Model
    from structstudio.model.seismic import column_end_ties, column_seismic_problems
    from test_rebar_qa import _stack_model
    m = _stack_model(3)
    doc = Document(m)
    d = ColumnRebarDialog(doc, ["C0", "U0", "V0"])
    t = d.tab_of["U0"]
    lo = end_length_lo(m, "U0")
    assert t.end_std.isChecked() and not t.end_length.isEnabled()
    assert t.end_length.model_value() == pytest.approx(lo) and t.end_length_top.model_value() == pytest.approx(lo)
    t.end_std.setChecked(False)
    t.end_length.set_model_value(0.6)
    t.end_length_top.set_model_value(0.3)
    r = d.column_value("U0")
    assert (r.end_length, r.end_length_top) == (pytest.approx(0.6), pytest.approx(0.3))
    assert any("at the top over 300 < lo" in p for p in column_seismic_problems(m, "U0", r))
    d.accept()
    rr = doc.model.frames["U0"].rebar
    assert column_end_ties(doc.model, "U0", rr)[1:] == (pytest.approx(0.6), pytest.approx(0.3))
    assert "over 600 bottom / 300 top" in next(x for x in column_rows(doc.model) if x["column"] == "U0")["bars"]
    # a file before 2.12: one length at both ends
    data = doc.model.to_dict()
    data["schema_version"] = "2.11"
    data_r = data["frames"]["U0"]["rebar"]
    data_r.pop("end_length_top", None)
    m2 = Model.from_dict(data)
    assert m2.frames["U0"].rebar.end_length_top == pytest.approx(0.6)


def test_checks_panel_of_the_rebar_windows(app):
    """(2026-12-09) The Rebar windows' Checks: each problem with where, what and the clause apart
    (warnings; detailing notes as notes), one line folded, a row clicked shows its member."""
    from structstudio.app.checks_panel import INFO, WARNING, split_clause
    from structstudio.app.document import Document
    from structstudio.app.beam_rebar_dialog import BeamRebarDialog
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    from test_rebar_qa import _stack_model
    assert split_clause("ties @150 > 120 mm beyond lo (ACI 318-19 18.7.5.5)") == \
        ("ties @150 > 120 mm beyond lo", "ACI 318-19 18.7.5.5")
    assert split_clause("DB16 below, DB20 here: lap 889 mm, ld of DB20 governs (ACI 318-19 25.5.2.2)") == \
        ("DB16 below, DB20 here: lap 889 mm, ld of DB20 governs", "ACI 318-19 25.5.2.2")
    # beam: a support's stirrups wider than seismic detailing allows
    m = _model(xs=(0, 6, 12), cols=(0, 6, 12))
    write_span(m, _span(m, "B0"), _bars())
    write_span(m, _span(m, "B6"), _bars())
    d = BeamRebarDialog(Document(m), ["B0", "B6"])
    d.redraw()
    rows = d.checks.items
    hit = next(x for x in rows if x["where"] == "B6 · 4")
    assert hit["severity"] == WARNING and hit["clause"] == "ACI 318-19 18.6.4.4" and "stirrups @150 > 96" in hit["text"]
    assert d.checks.summary_text().startswith(f"{len([x for x in rows if x['severity'] == WARNING])} problems")
    d.checks._clicked(d.checks.table.topLevelItem(rows.index(hit)), 0)
    assert d.tabs.currentIndex() == 1
    d.checks.btn.setChecked(True)
    assert d.checks.table.isVisibleTo(d.checks)
    d.reject()
    # column: the seismic spacing a warning, the lap of two sizes a note
    m2 = _stack_model(3)
    c = ColumnRebarDialog(Document(m2), ["C0", "U0", "V0"])
    t = c.tab_of["U0"]
    t.bar_size.set_size("DB16")
    c.redraw()
    rows = c.checks.items
    # (2026-12-11, on purpose: the checks name the storey - S2 - not the frame U0)
    assert any(x["where"] == "S2" and x["target"] == "U0" and x["clause"] == "ACI 318-19 18.7.5.5" and x["severity"] == WARNING
               for x in rows)
    # (2026-12-11, on purpose - QA D02: the lap of two sizes is the greater of ld of the larger
    # bar and the lap of the smaller, 25.5.2.2; the note says the length and what governs)
    lap = next(x for x in rows if "DB20 below, DB16 here" in x["text"])
    assert lap["severity"] == INFO and lap["clause"] == "ACI 318-19 25.5.2.2"
    assert "lap 0.889 m, ld of DB20 governs" in lap["text"]  # (ld DB20 889 mm > lap DB16 749 mm)
    c.checks._clicked(c.checks.table.topLevelItem(rows.index(lap)), 0)
    assert c.tabs.currentWidget() is c.tab_of[lap["target"]]
    c.reject()


def test_problems_ringed_in_red_in_the_drawings(app):
    """(2026-12-11) A problem in the Checks: a red ring where it is in the side drawing - in the
    beam window round its section's cut in the elevation, in the column window at the storey's
    end / middle (or over it) in the stack; the problems as the tooltip on the ring; not on the
    section drawings; gone once put right."""
    from structstudio.app.document import Document
    from structstudio.app.beam_rebar_dialog import BeamRebarDialog
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    from test_rebar_qa import _stack_model
    m = _model(xs=(0, 6, 12), cols=(0, 6, 12))
    write_span(m, _span(m, "B0"), _bars())
    write_span(m, _span(m, "B6"), _bars())
    d = BeamRebarDialog(Document(m), ["B0", "B6"])
    d.redraw()
    hit = next(x for x in d.checks.items if x["where"] == "B6 · 4")
    key = hit["target"]
    assert key in d.elev.problems and any("stirrups @150 > 96" in t for t in d.elev.problems[key])
    d.elev.resize(900, 320)
    d.elev.grab()  # (painted: the ring placed round the cut)
    assert any(texts == d.elev.problems[key] for _r, texts in d.elev._rings)
    for t in d.tab_of.values():  # (no ring on the section cards)
        assert all(not hasattr(pn.view, "_problem_overlay") for pn in t.panels.values())
    d.elev.set_problems({})
    assert not d.elev.problems
    d.reject()
    m2 = _stack_model(3)
    c = ColumnRebarDialog(Document(m2), ["C0", "U0", "V0"])
    # (2026-12-11, on purpose - audit B3: the bars first offered no longer start with a spacing
    # warning; a spacing wider than 18.7.5.5 allows is typed here to have one)
    c.tab_of["U0"].tie_spacing.set_model_value(0.15)
    c.redraw()
    assert ColumnRebarDialog.problem_spots("ties at the ends @150 > 100 mm") == ["bottom", "top"]
    assert ColumnRebarDialog.problem_spots("closer ties at the top over 300 < lo 450 mm") == ["top"]
    assert ColumnRebarDialog.problem_spots("do not fit - 8-DB32") == ["all"]
    warned = {x["target"] for x in c.checks.items if x["severity"] == "warning"}
    assert warned and set(c.stack_view.problems) == warned
    n = sorted(warned)[0]
    t = c.tab_of[n]
    t.bars_2.setValue(12)  # (12 DB20 on a 400 mm face: they do not fit - the storey ringed over it)
    c.redraw()
    assert "all" in c.stack_view.problems[n] and not hasattr(t.view, "_problem_overlay")
    c.stack_view.resize(400, 600)
    c.stack_view.grab()
    c.reject()


def test_column_window_one_tag_storey_names_and_overview(app):
    """(2026-12-11) The column window: one tag for the column base to top (the window's, given to
    every storey with bars on OK); the storeys named by storey (the frames' names in the tooltips);
    a tall stack - its whole small beside, a box where the view is, a click moves the view; Auto
    Tag gives one tag to a stack and the same to stacks alike.  The beam's end bars hooked."""
    from structstudio.app.document import Document
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    from structstudio.model.column_rebar import auto_tag_columns, own_bars
    from test_rebar_qa import _stack_model
    m = _stack_model(3)
    doc = Document(m)
    d = ColumnRebarDialog(doc, ["C0", "U0", "V0"])
    # (changed on purpose 15 Dec 2026, asked by the owner: the bottom storey's tab on the left)
    assert [d.tabs.tabText(i) for i in range(d.tabs.count())] == ["S1", "S2", "S3"]
    assert d.tabs.tabToolTip(2) == "Frame V0"
    assert all(not hasattr(t, "tag") for t in d.tab_of.values())
    assert [s_["title"] for s_ in d.stack_view.storeys] == ["S1", "S2", "S3"]
    d.tag.setText("K1")
    d.tag_lock.setChecked(True)
    assert all(d.column_value(n).label == "K1" and d.column_value(n).tag_locked for n in ("C0", "U0", "V0"))
    d.accept()
    assert {own_bars(doc.model.frames[n]).label for n in ("C0", "U0", "V0")} == {"K1"}
    # a part of the stack: the others with bars take the tag too
    d2 = ColumnRebarDialog(doc, ["U0"])
    assert d2.tag.text() == "K1" and d2.tag_lock.isChecked()
    d2.tag.setText("K2")
    d2.accept()
    assert {own_bars(doc.model.frames[n]).label for n in ("C0", "U0", "V0")} == {"K2"}
    # the overview: only for a tall stack
    m5 = _stack_model(4)
    d5 = ColumnRebarDialog(Document(m5), ["C0"])
    d5.resize(1300, 300)
    # The right-hand form can enforce a taller window on Windows / high DPI.
    # Constrain the actual viewport used by this scrolling test.
    d5.stack_scroll.setMaximumHeight(300)
    d5.show()
    app.processEvents()
    vb = d5.stack_scroll.verticalScrollBar()
    assert vb.maximum() > 0 and d5.overview.isVisible()
    a, b = d5.overview.window
    assert 0.0 <= a < b < 1.0
    d5.overview.moved.emit(1.0)  # (the base: the view at the bottom)
    app.processEvents()
    assert vb.value() == vb.maximum()
    d5.overview.grab()
    d5.reject()
    # Auto Tag: one tag a stack, base to top
    for f in doc.model.frames.values():
        r = own_bars(f)
        if r is not None:
            r.label, r.tag_locked = "", False
    auto_tag_columns(doc.model)
    assert len({own_bars(doc.model.frames[n]).label for n in ("C0", "U0", "V0")}) == 1


def test_the_windows_show_the_whole_line_and_column_at_the_members_selected(app):
    """(2026-12-11) However many spans (storeys) are selected, the beam window shows the whole
    beam line and the column window the whole column, opened at those selected (the elevation
    scrolled to them).  A span / storey shown without bars gets them only when edited there (its
    tab says "no bars"); what is changed above goes to those selected and edited only."""
    from structstudio.app.document import Document
    from structstudio.app.beam_rebar_dialog import BeamRebarDialog
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    from structstudio.model.column_rebar import own_bars
    from test_rebar_qa import _stack_model
    m = _model(xs=(0, 6, 12, 18, 24, 30), cols=(0, 6, 12, 18, 24, 30))
    write_span(m, _span(m, "B0"), _bars())
    doc = Document(m)
    d = BeamRebarDialog(doc, ["B18"])
    assert len(d.spans) == 5 and d.picked == [_span(m, "B18").key()] and d.tabs.currentIndex() == 3
    assert d.tabs.tabText(1).endswith("no bars") and not d.tabs.tabText(3).endswith("no bars")
    assert not d.tabs.tabText(0).endswith("no bars")  # (B0: its bars)
    d.resize(900, 700)
    d.show()
    for _ in range(4):
        app.processEvents()
    x0, k = d.elev.current_map()
    bar = d.elev_scroll.horizontalScrollBar()
    assert bar.maximum() > 0 and bar.value() <= x0 + 18.0 * k and x0 + 24.0 * k <= bar.value() + \
        d.elev_scroll.viewport().width()
    # a span edited here gets its bars; one only shown does not; the cover changed: B18 and B6
    d.tabs.setCurrentIndex(1)
    t6 = d.tab_of[_span(m, "B6").key()]
    t6.panels["mid"].bottom_stack.set_value([BarLayer.of((3, "DB20"))], "DB16")
    t6.panels["mid"].changed.emit()
    assert _span(m, "B6").key() in d.edited
    d.cover_own.setChecked(True)
    d.cover.set_model_value(0.045)
    d.accept()
    rd = {f: read_span(doc.model, _span(doc.model, f)) for f in ("B0", "B6", "B12", "B18", "B24")}
    assert rd["B12"] is None and rd["B24"] is None
    assert rd["B6"].zones["mid"].bottom.text() == "3-DB20" and rd["B6"].cover == pytest.approx(0.045)
    assert rd["B18"].cover == pytest.approx(0.045) and rd["B0"].cover != pytest.approx(0.045)
    # the column: all of it, at the storey selected; a storey only shown keeps no bars
    m2 = _stack_model(4)
    doc2 = Document(m2)
    c = ColumnRebarDialog(doc2, ["U0"])
    assert c.columns == ["C0", "U0", "V0", "W0"] and c.tabs.currentWidget() is c.tab_of["U0"]
    # (changed on purpose 15 Dec 2026: the bottom storey's tab on the left)
    assert [c.tabs.tabText(i) for i in range(4)] == ["S1 · no bars", "S2", "S3 · no bars", "S4 · no bars"]
    assert [s_["mine"] for s_ in c.stack_view.storeys] == [False, True, False, False]
    c.tab_of["W0"].bars_2.setValue(4)  # (edited: given bars)
    assert c.gets_bars("W0") and c.tabs.tabText(3) == "S4"
    c.accept()
    fr = doc2.model.frames
    assert own_bars(fr["U0"]) is not None and own_bars(fr["W0"]).bars_2 == 4
    assert own_bars(fr["C0"]) is None and own_bars(fr["V0"]) is None
