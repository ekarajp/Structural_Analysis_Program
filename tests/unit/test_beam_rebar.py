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
    assert e0[0]["why"] == "built into column C0" and "goes on over the support into the next span B6" in e0[1]["why"]
    assert "into the cantilever B12" in end_info(m, s6)[1]["why"]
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
    # set by the user: kept, the structure's answer said
    r = _bars()
    r.start_kind = PINNED
    e = end_info(m, s0, r)[0]
    assert e["kind"] == PINNED and e["auto"] == MOMENT and e["why"].startswith("set here")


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
    assert e[0]["kind"] == PINNED and "pinned support at P0" in e[0]["why"]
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
    from structstudio.app.document import Document
    from structstudio.app.beam_rebar_dialog import BeamRebarDialog
    m = _model(xs=(0, 6, 12, 18), cols=(0, 6, 12, 18))
    doc = Document(m)
    s6 = _span(m, "B6")
    write_span(m, s6, _bars(top_start=(3, "DB16")))
    d = BeamRebarDialog(doc, ["B0"])
    t = d.tab_of[d.spans[0].key()]
    assert t.panels["end"].top_stack.value()[0].total() == 3  # (new: from the span beyond, over the support)
    d.reject()
    write_span(m, s6, _bars())
    d = BeamRebarDialog(doc, ["B0"])
    assert [sp.frames for sp in d.spans] == [["B0"]] and d.tabs.count() == 1
    t = d.tab_of[d.spans[0].key()]
    assert "built into column C0" in t.kind_why[0].text()
    t.panels["end"].top_stack.set_value([BarLayer.of((2, "DB16"), (2, "DB20"))], "DB16")
    t.panels["end"].changed.emit()
    assert "has top bars 2-DB16 over its support" in d.notes.text()  # (the span beyond, not shown)
    t.kind_boxes[0].setCurrentIndex(t.kind_boxes[0].findData(PINNED))
    d.accept()
    r0 = read_span(doc.model, _span(doc.model, "B0"))
    assert r0.zones["end"].top.text() == "2-DB16 + 2-DB20" and r0.start_kind == PINNED
    assert read_span(doc.model, s6).zones["start"].top.text() == "2-DB16 + 2-DB20"  # (carried on)
    doc.undo()
    assert read_span(doc.model, s6).zones["start"].top.text() == "2-DB16"
    # two spans shown: the support between them is one set of bars
    d = BeamRebarDialog(doc, ["B0", "B6"])
    t0, t6 = (d.tab_of[sp.key()] for sp in d.spans)
    t6.panels["start"].top_stack.set_value([BarLayer.of((2, "DB16"), (1, "DB20"))], "DB16")
    t6.panels["start"].changed.emit()
    assert t0.panels["end"].top_stack.value()[0].text() == "2-DB16 + 1-DB20"
    d.carry.setChecked(False)
    d.accept()
    assert read_span(doc.model, _span(doc.model, "B12")) is None  # (none there: nothing carried)
    assert not span_problems(doc.model)
    # a span without bars starts from the top bars the span beyond has over the support; the
    # span beyond is changed only where the bars were changed here (a cantilever keeps its own)
    s12 = _span(doc.model, "B12")
    write_span(doc.model, s12, _bars(top_start=(5, "DB16")))
    d = BeamRebarDialog(doc, ["B12"])
    d.accept()
    assert read_span(doc.model, s12).zones["start"].top.total() == 5
    d = BeamRebarDialog(doc, ["B6"])
    t6 = d.tab_of[d.spans[0].key()]
    assert "not changed here: left as they are" in d.notes.text()
    d.accept()
    assert read_span(doc.model, s12).zones["start"].top.total() == 5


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


def test_the_elevation_shows_the_spans_selected_to_scale_with_an_overview(app):
    """(2026-12-09) The window draws the spans selected only, to scale as large as its height
    allows (sideways scroll); an overview of them all with a box round the part shown - only
    when they do not fit; a click there moves the elevation."""
    from structstudio.app.document import Document
    from structstudio.app.beam_rebar_dialog import BeamRebarDialog, sub_line
    m = _model(xs=(0, 6, 12, 18, 24, 27), cols=(0, 6, 12, 18, 24))
    doc = Document(m)
    sub, a0 = sub_line(_span(m, "B6").line, [_span(m, "B6"), _span(m, "B12")])
    assert sub.frames == ["B6", "B12"] and a0 == 6.0 and sub.stations == [0.0, 6.0, 12.0]
    assert [(g.start, g.end) for g in sub.segments] == [(0.0, 6.0), (6.0, 12.0)] and len(sub.supports) == 3
    d = BeamRebarDialog(doc, ["B0", "B6", "B12", "B18", "B24"])
    d.resize(1300, 1000)
    d.show()
    for _ in range(4):
        app.processEvents()
    assert d.elev.line.length == 27.0 and "stirrup_parts" in d.elev.geom
    x0, k = d.elev.x_map
    bar = d.elev_scroll.horizontalScrollBar()
    assert bar.maximum() > 0 and d.overview.isVisible()
    d._go_to(20.0)
    app.processEvents()
    a, b = d.overview.window
    assert a < 20.0 < b
    d.fit_line.setChecked(True)
    app.processEvents()
    assert not d.overview.isVisible()
    d.reject()
    d = BeamRebarDialog(doc, ["B24"])
    d.resize(1300, 1000)
    d.show()
    for _ in range(4):
        app.processEvents()
    assert d.elev.line.frames == ["B24"] and not d.overview.isVisible()
    d.reject()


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
    d.tab_of["U0"].tag.setText("C7")
    d._give_section(d.tab_of["U0"], "G40x80")
    d.accept()
    fr = doc.model.frames
    assert fr["U0"].section == "G40x80" and fr["U0"].rebar.bars_2 == 5 and fr["U0"].rebar.label == "C7"
    acts = build_rebar_set_labels(doc.model)
    arr = acts["rebar_locked"].GetMapper().GetInputAlgorithm().GetInputDataObject(0, 0).GetPointData() \
        .GetAbstractArray("labels")
    assert "C7" in {arr.GetValue(i) for i in range(arr.GetNumberOfValues())}
    doc.undo()
    assert doc.model.frames["U0"].section == "C40" and doc.model.frames["U0"].rebar is None
