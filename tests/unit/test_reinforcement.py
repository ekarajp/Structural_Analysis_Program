"""Beam / column reinforcement (2026-12-07): the marks of the beam and column schedules are
design data assigned to the frames - a frame with a mark is checked with its bars, the others
are designed; beam lines give each continuous beam its supports, spans and the schedule
sections of the typical beam details (2026-12-08: 1 midspan of an end span, 2 interior support,
3 midspan of an interior span, 4 support next to a cantilever with the cantilever, 5 end support)."""
import copy
import os

import pytest

from structstudio.model import Model, ModelError
from structstudio.model.beam_lines import beam_lines, line_of
from structstudio.model.checks import geometry_issues
from structstudio.model.objects import Frame, Point
from structstudio.model.properties import FrameSection, Material, RebarSize
from structstudio.model.reinforcement import BarLayer, BeamReinforcement, BeamZone, ColumnReinforcement


def _frame_model(xs=(0, 6, 12, 18, 20), columns=(0, 6, 12, 18), split_at=(3,)):
    """One beam line at z = 3 over columns at ``columns`` (a cantilever beyond the last)."""
    m = Model("x", "kN m")
    m.add_material("C28", E=25e6, fc=28e3)
    m.materials["SD40"] = Material("SD40", type="Rebar", E=200e6, fy=390e3, fu=560e3)
    m.materials["SR24"] = Material("SR24", type="Rebar", E=200e6, fy=235e3, fu=385e3)
    for n, d in (("DB20", 0.020), ("DB16", 0.016), ("RB9", 0.009), ("DB12", 0.012)):
        m.rebar_sizes[n] = RebarSize(n, d, 3.14159 * d * d / 4)
    m.add_frame_section(FrameSection("B30x60", material="C28", shape="Rectangular", t3=0.6, t2=0.3))
    m.add_frame_section(FrameSection("G40x80", material="C28", shape="Rectangular", t3=0.8, t2=0.4))
    m.add_frame_section(FrameSection("C40", material="C28", shape="Rectangular", t3=0.4, t2=0.4))
    for sec in m.frame_sections.values():
        sec.update_properties()
    pts = sorted(set(xs) | set(split_at))
    for x in pts:
        m.points[f"P{x}"] = Point(f"P{x}", x, 0, 3)
    for x in columns:
        m.points[f"Q{x}"] = Point(f"Q{x}", x, 0, 0, restraints=(True,) * 6)
        m.frames[f"C{x}"] = Frame(f"C{x}", f"Q{x}", f"P{x}", "C40", type="Column", story="S1")
    for a, b in zip(pts, pts[1:]):
        m.frames[f"B{a}"] = Frame(f"B{a}", f"P{a}", f"P{b}", "B30x60", story="S1")
    return m


def test_a_continuous_beam_with_a_cantilever_has_the_five_positions():
    m = _frame_model()
    lines = beam_lines(m)
    assert len(lines) == 1
    ln = lines[0]
    assert ln.frames == ["B0", "B3", "B6", "B12", "B18"]  # (one span drawn in two pieces: one line)
    assert [(s.point, s.position) for s in ln.supports] == [
        ("P0", "end"), ("P6", "interior"), ("P12", "interior"), ("P18", "cant_supp")]
    assert [(g.kind, g.length) for g in ln.segments] == [("span", 6), ("span", 6), ("span", 6), ("cantilever", 2)]
    # the sections of the typical beam details: 1 midspan of the end span, 2 interior support,
    # 3 midspan of an interior span, 4 support next to the cantilever (+ the cantilever), 5 end
    assert ln.positions() == ["mid", "interior", "mid_int", "cant_supp", "end"]
    z = ln.zones(0.25, 1 / 3)
    assert z[0] == ("end", 0.0, 1.5) and z[1] == ("mid", 1.5, 4.0) and z[2] == ("interior", 4.0, 6.0)
    assert z[4] == ("mid_int", 8.0, 10.0)
    assert z[-2] == ("cant_supp", 16.0, 18.0) and z[-1] == ("cant_supp", 18.0, 20.0)
    # every station of the line is in one zone and only one
    covered = sorted((a, b) for _, a, b in z)
    assert covered[0][0] == 0 and covered[-1][1] == 20
    assert all(abs(b1 - a2) < 1e-12 for (_, b1), (a2, _) in zip(covered, covered[1:]))


def test_simple_beam_cantilever_only_and_unsupported_lines():
    m = _frame_model(xs=(0, 6), columns=(0, 6), split_at=())
    ln = beam_lines(m)[0]
    assert ln.positions() == ["mid", "end"]  # a simple beam: midspan (1) and end supports (5)
    m = _frame_model(xs=(0, 2), columns=(0,), split_at=())
    ln = beam_lines(m)[0]
    assert ln.positions() == ["cant_supp"] and ln.segments[0].kind == "cantilever"
    m = _frame_model(xs=(0, 6), columns=(), split_at=())
    ln = beam_lines(m)[0]
    assert ln.supports == [] and ln.positions() == []


def test_girders_framing_beams_and_rigid_links():
    m = _frame_model(xs=(0, 6, 12), columns=(0, 12), split_at=())
    # a secondary beam framing into the line at x = 6: carried by it - no support of the line
    m.points["S"] = Point("S", 6, 4, 3)
    m.frames["SB"] = Frame("SB", "P6", "S", "B30x60", story="S1")
    main = line_of(beam_lines(m), "B0")
    assert [s.point for s in main.supports] == ["P0", "P12"] and main.positions() == ["mid", "end"]
    # ...and for the secondary beam the girder is the support at its end
    sec = line_of(beam_lines(m), "SB")
    assert [s.kind for s in sec.supports] == ["beam"] and sec.positions() == ["cant_supp"]
    # a deeper girder passing through x = 6 carries the line: an interior support
    m.points["S2"] = Point("S2", 6, -4, 3)
    m.frames["SB2"] = Frame("SB2", "S2", "P6", "G40x80", story="S1")
    m.frames["SB"].section = "G40x80"
    main = line_of(beam_lines(m), "B0")
    assert [(s.point, s.kind, s.position) for s in main.supports][1] == ("P6", "beam", "interior")
    # equal depth crossing: no support either way
    m.frames["SB"].section = m.frames["SB2"].section = "B30x60"
    assert [s.point for s in line_of(beam_lines(m), "B0").supports] == ["P0", "P12"]
    # a beam moved to its real axis: the column joint reached through a rigid link
    m = _frame_model(xs=(0, 6), columns=(6,), split_at=())
    m.points["K"] = Point("K", 0, 0.3, 3)
    m.points["Q0"] = Point("Q0", 0, 0.3, 0, restraints=(True,) * 6)
    m.frames["C0"] = Frame("C0", "Q0", "K", "C40", type="Column")
    m.frames["L0"] = Frame("L0", "P0", "K", "C40", type="Rigid")
    ln = beam_lines(m)[0]
    assert [s.kind for s in ln.supports] == ["column", "column"] and ln.positions() == ["mid", "end"]


def test_marks_are_design_data_saved_converted_and_checked():
    m = _frame_model()
    z = BeamZone(top=BarLayer(3, "DB20"), bottom=BarLayer(2, "DB16"), stirrup_size="RB9", stirrup_spacing=0.15)
    m.design.beam_reinforcement["B1"] = BeamReinforcement("B1", "SD40", "SR24", 0.03, {"end": z})
    m.design.column_reinforcement["C1"] = ColumnReinforcement("C1", "SD40", "SR24", 0.04, "DB20", 3, 3,
                                                              tie_size="RB9", tie_spacing=0.15)
    for n in ("B0", "B3", "B6", "B12", "B18"):
        m.frames[n].reinforcement = "B1"
    m.frames["C0"].reinforcement = "C1"
    assert not m.validate()  # (design data: never an analysis error)
    m2 = Model.from_json(m.to_json())
    assert m2.design.beam_reinforcement["B1"] == m.design.beam_reinforcement["B1"]
    assert m2.design.column_reinforcement["C1"].bar_count() == 8 and m2.frames["B0"].reinforcement == "B1"
    mm = m.convert_units("N mm C")
    b = mm.design.beam_reinforcement["B1"]
    assert b.cover == pytest.approx(30.0) and b.zones["end"].stirrup_spacing == pytest.approx(150.0)
    assert mm.design.column_reinforcement["C1"].tie_spacing == pytest.approx(150.0)
    assert not [i for i in geometry_issues(m) if "REBAR" in i.code]
    # Check Model: an undefined size, a beam mark on a column, mixed marks on one line
    m.design.beam_reinforcement["B1"].zones["mid"] = BeamZone(top=BarLayer(2, "DB25"))
    m.frames["C6"].reinforcement = "B1"
    m.frames["B6"].reinforcement = None
    codes = {i.code: i for i in geometry_issues(m)}
    assert "REBAR_MARK_SIZE" in codes and "DB25" in codes["REBAR_MARK_SIZE"].message
    assert codes["UNKNOWN_REBAR_MARK"].frames == ["C6"]
    # a tag may change at a support (B6 is a span of its own) but not inside a span (B0 + B3)
    assert not [c for c in codes if c in ("REBAR_TAG_IN_SPAN", "MIXED_REBAR_MARKS")]
    m.frames["B3"].reinforcement = None
    codes = {i.code: i for i in geometry_issues(m)}
    assert codes["REBAR_TAG_IN_SPAN"].frames == ["B0", "B3"]


# ------------------------------------------------------------------------------------ UI
QtWidgets = pytest.importorskip("PySide6.QtWidgets")


@pytest.fixture(scope="module")
def app():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_bar_fit_and_section_views(app):
    """The section drawings say when a layer of bars does not fit (clear gap < max(db, 25 mm),
    ACI 318 25.2.1) and draw rectangles, T-beams and circular columns."""
    from structstudio.app.reinforcement_views import (BeamElevationView, BeamSectionView, ColumnSectionView,
                                                      bar_fit, typical_line)
    ok, gap, need = bar_fit(0.30, 0.03, 0.009, 4, 0.020)
    # (2026-12-08, on purpose: the least gap is max(25 mm, db, 4/3 dagg) - 20 mm aggregate assumed)
    assert ok and gap == pytest.approx((0.30 - 2 * 0.039 - 0.08) / 3) and need == pytest.approx(0.08 / 3)
    assert not bar_fit(0.25, 0.03, 0.009, 6, 0.025)[0]
    v = BeamSectionView()
    v.resize(220, 240)
    v.set_data({"b": 0.25, "h": 0.5}, [("top", 6, 0.025), ("bottom", 2, 0.016)], 0.03, 0.009, 1000, "mm", "#c00")
    assert "top: 6 bars do not fit" in v.problem
    v.set_data({"b": 0.3, "h": 0.6, "bf": 1.0, "tf": 0.12}, [("top", 3, 0.02)], 0.03, 0.009, 1000, "mm", "#c00")
    assert v.problem == ""
    v.grab()  # (paints)
    c = ColumnSectionView()
    c.resize(300, 300)
    c.set_data({"b": 0.4, "h": 0.4}, 3, 3, 8, 0.02, 0.009, 0.04, 3, 3, 1000, "mm")
    assert c.problem == "" and c.grab() is not None
    c.set_data({"d": 0.3}, 3, 3, 16, 0.025, 0.009, 0.04, 2, 2, 1000, "mm")
    assert "do not fit around" in c.problem
    c.set_data({"b": 0.4, "h": 0.4}, 3, 3, 8, 0.02, 0.009, 0.04, 4, 2, 1000, "mm")
    assert "tie legs" in c.problem
    e = BeamElevationView()
    e.resize(900, 220)
    e.set_data(typical_line(), 0.25, 1 / 3, 1.0, "m")
    e.grab()


def test_beam_schedule_dialog_and_assign_keep_the_results(app, monkeypatch):
    from structstudio.app.document import Document
    from structstudio.app import reinforcement_dialogs as rd
    doc = Document(_frame_model())
    doc.model.frames["B0"].reinforcement = None
    # (2026-12-09, on purpose: Add names the set at once, as members are named - no name asked)
    d = rd.BeamScheduleDialog(doc)
    d.add()
    assert d._current == "BS1" and d.long_mat.currentText() == "SD40" and d.tie_mat.currentText() == "SR24"
    # a new mark starts from 2 bars top and bottom and stirrups at every position (edited, not typed)
    # (2026-12-08, changed on purpose: the five sections of the typical beam details, each its
    # own card with its fixed number - no sections merged or added)
    assert len(d.cards) == 5 and list(d.cards) == ["mid", "interior", "mid_int", "cant_supp", "end"]
    assert [d.keyinfo[k][2] for k in d.cards] == [1, 2, 3, 4, 5]
    assert d.cards["end"].title() == "5  End support" and d.cards["mid"].title().startswith("1  Midspan, end span")
    end, mid = d.panels["end"], d.panels["mid"]
    assert end.top.value() == BarLayer(2, "DB16") and end.stirrup.size() == "RB9"
    # (2026-12-07: the 1st layers are the set's 2 corner bars + bars between)
    d.corner_top.set_size("DB20")
    assert end.top.value() == BarLayer(2, "DB20") and not end.top.count.isEnabled()
    end.top.extra.setValue(2)
    end.top.extra_size.set_size("DB20")
    mid.bottom.extra.setValue(1)
    mid.bottom.extra_size.set_size("DB16")
    mid.spacing.set_model_value(0.2)
    cf = d.panels["interior"].copy_from  # "Same bars as section ...": the other sections' bars copied
    assert [tuple(cf.itemData(i)) for i in range(1, cf.count())] == [
        ("copy", "mid"), ("copy", "mid_int"), ("copy", "cant_supp"), ("copy", "end")]
    want = mid.value()
    d.merge("interior", "mid")
    assert d.panels["interior"] is not mid and len(d.cards) == 5 and d.panels["interior"].value() == want
    assert d.cover.model_value() == pytest.approx(0.03)
    # the line drawn: the beams assigned are none yet - a typical line; the section from the model
    assert d.line_box.currentData() == "" and d.section_box.currentText() == "B30x60"
    assert end.view.problem == ""
    end.top.extra.setValue(10)  # too many bars for 300 mm: said under its section
    assert "do not fit" in end.view.problem
    end.top.extra.setValue(2)
    d.accept()
    b1 = doc.model.design.beam_reinforcement["BS1"]
    assert b1.zones["end"].top.text() == "4-DB20" and b1.zones["mid"].stirrup_spacing == pytest.approx(0.2)
    assert b1.zones["mid"].bottom.text() == "3-DB16" and set(b1.zones) == set(rd.BEAM_POSITIONS)
    assert (b1.corner_top, b1.corner_bottom) == ("DB20", "DB16") and b1.zones["mid"].top.text() == "2-DB20"
    # a 2nd layer without a 1st: refused, said with its position, nothing stored
    d = rd.BeamScheduleDialog(doc)
    d.panels["interior"].top_stack.n.setValue(2)  # (2026-12-07: the rows shown are the layers asked)
    d.panels["interior"].top.count.setValue(0)
    d.panels["interior"].top2.count.setValue(2)
    d.accept()
    assert "Interior support" in d.error.text() and "2nd layer" in d.error.text()
    assert doc.model.design.beam_reinforcement["BS1"].zones["interior"].top.count == 2
    # assign to one beam: the whole line takes it; design data - the results stay
    doc.results = object()
    n = rd.assign_marks(doc, ["B6"], "Beam", "BS1")
    assert n == 5 and all(doc.model.frames[f].reinforcement == "BS1" for f in ("B0", "B3", "B6", "B12", "B18"))
    assert doc.results is not None
    # (2026-12-08, on purpose: a set name that is not a set of that kind is refused - QA W02 - never
    # written to a member; was: 0 frames)
    with pytest.raises(ModelError, match="UNKNOWN_REBAR_SET|not in this project"):
        rd.assign_marks(doc, ["B6"], "Column", "BS1")
    assert rd.assign_marks(doc, ["B6"], "Column", rd.NEW_SET) == 0  # (no column picked)
    d = rd.BeamScheduleDialog(doc)
    assert d.line_box.currentData() == "B0" and all(not p.isHidden() for p in d.panels.values())
    d.reject()
    # a simple beam elsewhere with the mark: positions it does not have are disabled
    doc2 = Document(_frame_model(xs=(0, 6), columns=(0, 6), split_at=()))
    doc2.model.design.beam_reinforcement["BS1"] = copy.deepcopy(doc.model.design.beam_reinforcement["BS1"])
    doc2.model.frames["B0"].reinforcement = "BS1"
    d2 = rd.BeamScheduleDialog(doc2)
    # a simple beam has an end support and a midspan: the other sections are not asked
    # (2026-12-07: the columns are made for the sections the set has - none for the others)
    assert d2.shown == ["mid", "end"] and list(d2.panels) == ["mid", "end"]
    assert "interior support" in d2.absent.text()
    cf = d2.panels["mid"].copy_from
    assert [tuple(cf.itemData(i)) for i in range(1, cf.count())] == [("copy", "end")]
    d2.panels["mid"].top.extra.setValue(1)  # (2 corners + 1)
    d2.accept()
    kept = doc2.model.design.beam_reinforcement["BS1"]
    assert kept.zones["mid"].top.total() == 3  # (and the hidden sections kept as they were)
    assert kept.zones["interior"] == doc.model.design.beam_reinforcement["BS1"].zones["interior"]
    # rename and delete in the schedule follow on the frames
    monkeypatch.setattr(QtWidgets.QInputDialog, "getText", lambda *a, **k: ("B2", True))
    d = rd.BeamScheduleDialog(doc)
    d.rename_mark()
    d.accept()
    assert "B2" in doc.model.design.beam_reinforcement and doc.model.frames["B0"].reinforcement == "B2"
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a, **k: QtWidgets.QMessageBox.Yes)
    d = rd.BeamScheduleDialog(doc)
    d.delete_mark()
    d.accept()
    assert not doc.model.design.beam_reinforcement and doc.model.frames["B0"].reinforcement is None
    # undo brings the mark back
    doc.undo()
    assert doc.model.frames["B0"].reinforcement == "B2"


def test_column_schedule_and_beam_lines_dialog(app, monkeypatch):
    from structstudio.app.document import Document
    from structstudio.app import reinforcement_dialogs as rd
    doc = Document(_frame_model())
    d = rd.ColumnScheduleDialog(doc)
    d.add()  # (named at once: CS1)
    assert d.bar_size.size() == "DB20" and d.tie_size.size() == "RB9" and d.section_box.currentText() == "C40"
    d.bars_2.setValue(4)
    d.bars_3.setValue(3)
    assert d.total.text() == "10" and d.view.problem == ""
    d.closer.setChecked(True)
    d.tie_spacing.set_model_value(0.15)
    d.tie_spacing_end.set_model_value(0.2)
    d.accept()
    assert "not be wider" in d.error.text()
    d.tie_spacing_end.set_model_value(0.1)
    d.end_length.set_model_value(0.6)
    d.accept()
    c1 = doc.model.design.column_reinforcement["CS1"]
    assert c1.bar_count() == 10 and c1.tie_spacing_end == pytest.approx(0.1) and c1.end_length == pytest.approx(0.6)
    assert rd.assign_marks(doc, ["C0", "B0"], "Column", "CS1") == 1 and doc.model.frames["C0"].reinforcement == "CS1"

    class W:
        pass
    w = W()
    w.doc = doc
    picked = {}
    w.state = type("S", (), {"set_selection": lambda self, frames=(): picked.update(f=list(frames))})()
    holder = QtWidgets.QWidget()
    bl = rd.BeamLinesDialog(w, holder)
    assert bl.table.rowCount() == 1 and "Cantilever + its support" in bl.table.item(0, 5).text()
    bl.table.selectRow(0)
    assert picked["f"] == ["B0", "B3", "B6", "B12", "B18"]


def test_a_tag_can_be_unlocked_and_locked_again_its_bars_kept(app, monkeypatch):
    """Unlocked tag: its beams / columns are designed anew, the tag stays assigned and its bars
    are kept (greyed in the schedule); locked again it is checked with them.  Lock / Unlock All
    Tags switches every tag in one undo step and keeps the analysis results."""
    from structstudio.app.document import Document
    from structstudio.app import reinforcement_dialogs as rd
    from structstudio.model.reinforcement import frame_mode, set_all_locked
    m = _frame_model()
    z = BeamZone(top=BarLayer(3, "DB20"), bottom=BarLayer(2, "DB16"), stirrup_size="RB9", stirrup_spacing=0.15)
    m.design.beam_reinforcement["B1"] = BeamReinforcement("B1", "SD40", "SR24", 0.03, {p: z for p in rd.BEAM_POSITIONS})
    m.design.column_reinforcement["C1"] = ColumnReinforcement("C1", "SD40", "SR24", 0.04, "DB20", 3, 3, 8, "RB9",
                                                              tie_spacing=0.15)
    for n in ("B0", "B3", "B6", "B12", "B18"):
        m.frames[n].reinforcement = "B1"
    m.frames["C0"].reinforcement = "C1"
    doc = Document(m)
    assert frame_mode(m, m.frames["B0"]) == "Check" and frame_mode(m, m.frames["C6"]) == "Design"
    d = rd.BeamScheduleDialog(doc)
    # two exclusive choices, one always selected
    assert d.lock.isChecked() and not d.unlock.isChecked() and d.panels["end"].isEnabled()
    assert d.lock.text() == "Locked" and d.unlock.text() == "Unlocked"
    d.unlock.setChecked(True)
    # (2026-12-08, on purpose - QA D01: "designed" said a design had run; it is "to be designed")
    assert not d.lock.isChecked() and "to be designed" in d.lock_note.text()
    assert not d.panels["end"].isEnabled() and d.marks.list.item(0).text().endswith("(unlocked)")
    d.accept()
    b1 = doc.model.design.beam_reinforcement["B1"]
    assert not b1.locked and b1.zones["end"].top.text() == "3-DB20"  # (bars kept)
    assert doc.model.frames["B0"].reinforcement == "B1" and frame_mode(doc.model, doc.model.frames["B0"]) == "Design"
    c = rd.ColumnScheduleDialog(doc)
    c.unlock.setChecked(True)
    assert not c.bar_size.isEnabled() and not c.tie_spacing.isEnabled()
    c.lock.setChecked(True)
    assert c.bar_size.isEnabled()
    c.reject()
    doc.results = object()
    doc.edit_design(lambda mm: set_all_locked(mm.design, True), "design")
    assert doc.model.design.beam_reinforcement["B1"].locked and doc.model.design.column_reinforcement["C1"].locked
    assert doc.results is not None
    doc.undo()
    assert not doc.model.design.beam_reinforcement["B1"].locked
    assert set_all_locked(doc.model.design, False) == 1  # (only C1 was still locked)
    from structstudio.model import Model
    m2 = Model.from_json(doc.model.to_json())
    assert not m2.design.column_reinforcement["C1"].locked


def test_tags_change_at_supports_and_the_bars_are_checked_in_every_size():
    """(2026-12-07) A beam line may take several tags, one for each span: the parts of a line,
    the tag of each span, the positions and spans of a tag; the bars are checked against every
    section size the tag is on; notes for several sizes and very different spans."""
    from structstudio.model.reinforcement import fit_problems, segment_tags, tag_positions, tag_spans
    m = _frame_model(xs=(0, 6, 12, 15, 20), columns=(0, 6, 12, 15, 20), split_at=())
    m.add_frame_section(FrameSection("B20x60", material="C28", shape="Rectangular", t3=0.6, t2=0.2))
    m.frame_sections["B20x60"].update_properties()
    ln = beam_lines(m)[0]
    assert [ln.segment_frames(i) for i in range(len(ln.segments))] == [["B0"], ["B6"], ["B12"], ["B15"]]
    assert ln.segment_index("B12") == 2
    # the reaches of each segment from its own tag
    z = ln.zones_of(lambda i: (0.2, 0.25) if i == 0 else (0.25, 1 / 3))
    assert z[0] == ("end", 0.0, pytest.approx(1.2), 0)
    wide = BeamZone(top=BarLayer(4, "DB20"), bottom=BarLayer(3, "DB16"), stirrup_size="RB9", stirrup_spacing=0.15)
    m.design.beam_reinforcement["B1"] = BeamReinforcement("B1", "SD40", "SR24", 0.03,
                                                          {p: copy.deepcopy(wide) for p in ("end", "mid", "interior")})
    m.design.beam_reinforcement["B2"] = BeamReinforcement("B2", "SD40", "SR24", 0.03, {"mid": copy.deepcopy(wide)})
    for n in ("B0", "B6", "B12"):
        m.frames[n].reinforcement = "B1"
    m.frames["B15"].reinforcement = "B2"
    assert segment_tags(m.frames, ln) == ["B1", "B1", "B1", "B2"]
    # (2026-12-08: in the sections' order; the 3rd span is an interior span: section 3)
    assert tag_positions(m.frames, [ln], "B1") == ["mid", "interior", "mid_int", "end"]
    assert tag_spans(m.frames, [ln], "B1") == [6, 6, 3]
    codes = {i.code: i for i in geometry_issues(m)}
    assert "REBAR_TAG_IN_SPAN" not in codes and "REBAR_BARS_DONT_FIT" not in codes
    assert "REBAR_TAG_SPANS" in codes and codes["REBAR_TAG_SPANS"].severity == "info"  # (6 / 3 = 2 > 1.5)
    # 4-DB20 fit a 300 wide beam, not a 200 wide one: found though most of the tag is 300 wide
    m.frames["B12"].section = "B20x60"
    probs = fit_problems(m, m.design.beam_reinforcement["B1"], ["B30x60", "B20x60"], ["end", "mid", "interior"])
    assert probs and all(p.startswith("B20x60") for p in probs) and "4-DB20" in probs[0]
    codes = {i.code: i for i in geometry_issues(m)}
    assert codes["REBAR_BARS_DONT_FIT"].frames == ["B12"]
    assert codes["REBAR_TAG_SIZES"].severity == "info" and "B20x60" in codes["REBAR_TAG_SIZES"].message


def test_schedule_with_several_tags_sizes_and_a_long_line(app):
    """(2026-12-07) The beam schedule: the line's parts with another tag are drawn faded with
    their tag, each span at its own depth; the line list and summary give the spans and sizes
    of the tag; the bars are checked in every size; column sizes are not offered; a long line
    keeps a readable scale (scrolls) unless Fit whole line; assigning by span."""
    from structstudio.app.document import Document
    from structstudio.app import reinforcement_dialogs as rd
    m = _frame_model(xs=(0, 6, 12, 15, 20), columns=(0, 6, 12, 15, 20), split_at=())
    m.add_frame_section(FrameSection("B20x60", material="C28", shape="Rectangular", t3=0.6, t2=0.2))
    m.frame_sections["B20x60"].update_properties()
    m.frames["B12"].section = "B20x60"
    z = BeamZone(top=BarLayer(4, "DB20"), bottom=BarLayer(2, "DB16"), stirrup_size="RB9", stirrup_spacing=0.15)
    for t in ("B1", "B2"):
        m.design.beam_reinforcement[t] = BeamReinforcement(t, "SD40", "SR24", 0.03,
                                                           {p: copy.deepcopy(z) for p in rd.BEAM_POSITIONS})
    doc = Document(m)
    assert rd.assign_marks(doc, ["B0"], "Beam", "B1") == 4  # (the whole line)
    assert rd.assign_marks(doc, ["B15"], "Beam", "B2", "span") == 1
    assert [doc.model.frames[n].reinforcement for n in ("B0", "B6", "B12", "B15")] == ["B1", "B1", "B1", "B2"]
    d = rd.BeamScheduleDialog(doc)
    names = [d.marks.list.item(i).data(256) for i in range(d.marks.list.count())]
    d.marks.list.setCurrentRow(names.index("B1"))
    assert "3 of 4 spans" in d.line_box.currentText() and "B20x60" in d.line_box.currentText()
    assert "2 section sizes" in d.summary.text() and "times the shortest" in d.summary.text()  # (6 / 3)
    assert d.fit_note.text().startswith("The bars do not fit in B20x60")  # (4-DB20 in 200 wide)
    assert "C40" not in [d.section_box.itemText(i) for i in range(d.section_box.count())]
    g = d.elev.geom
    assert [p[4] for p in g["parts"]][-1] == "B2" and not g["parts"][-1][5] and g["parts"][0][5]
    assert g["span_tags"][-1][2:] == ("B2", False)
    assert (12.0, 15.0, pytest.approx(0.6)) in [(a, b, dd) for a, b, dd in g["depths"]]
    d.marks.list.setCurrentRow(names.index("B2"))
    assert d.line_box.currentText().count("1 of 4 spans") == 1 and not d.panels["mid"].isHidden()
    d.reject()
    # a long line keeps at least MIN_PX_PER_M (wider than the window: scrolls) unless fitted
    v = d.elev
    assert v.content_width(300, 280) > 300
    v.fit = True
    assert v.content_width(300, 280) == 300


def _building():
    from structstudio.app.templates import new_building, region_properties
    m = new_building(x_spacings=(6, 6, 6), y_spacings=(5,), story_heights=(3.5, 3.5), grid_only=False)
    region_properties(m, "thailand")
    return m


def test_a_rebar_set_is_one_place_old_tags_are_split_on_opening():
    """(2026-12-07) A rebar set is the bars of one place - a run of whole spans along a beam
    line, a run of columns in a stack.  A file before schema 2.5 whose tag was given to two
    lines and two stacks opens with a set for each place: the same bars and lock, the old tag
    as the name in the drawings; a set on spans 1 and 3 of a line (not 2) is at two places."""
    from structstudio.model.model import Model
    from structstudio.model.reinforcement import column_stacks, set_places
    m = _building()
    lines = [ln for ln in beam_lines(m) if len(ln.frames) == 3]
    a, b = lines[0], lines[1]
    stacks = column_stacks(m)
    assert all(len(g) == 2 for g in stacks) and len(stacks) == 8
    bars = BeamZone(top=BarLayer(3, "DB16"), bottom=BarLayer(2, "DB16"), stirrup_size="RB9", stirrup_spacing=0.15)
    m.design.beam_reinforcement["B1"] = BeamReinforcement("B1", "SD40", "SR24", 0.03, {"mid": bars}, locked=False)
    m.design.column_reinforcement["C1"] = ColumnReinforcement("C1", "SD40", "SR24", 0.04, "DB20", 3, 3, 8, "RB9")
    for n in a.frames + b.frames:
        m.frames[n].reinforcement = "B1"
    for n in stacks[0] + stacks[1]:
        m.frames[n].reinforcement = "C1"
    assert len(set_places(m, "Beam", "B1")) == 2 and len(set_places(m, "Column", "C1")) == 2
    data = m.to_dict()
    data["schema_version"] = "2.4"
    m2 = Model.from_dict(data)
    bt, ct = m2.design.beam_reinforcement, m2.design.column_reinforcement
    assert sorted(bt) == ["B1", "BS1"] and sorted(ct) == ["C1", "CS1"]
    assert bt["BS1"].label == bt["B1"].label == "B1" and not bt["BS1"].locked
    assert bt["BS1"].zones == bt["B1"].zones
    assert {m2.frames[n].reinforcement for n in a.frames} != {m2.frames[n].reinforcement for n in b.frames}
    assert [k for k, *_ in m2.split_rebar_sets] == ["Beam", "Column"]
    assert all(len(set_places(m2, k, n)) == 1 for k, t in (("Beam", bt), ("Column", ct)) for n in t)
    # (a file of this version is not split again)
    assert Model.from_dict(m2.to_dict()).split_rebar_sets == []
    # spans 1 and 3 of a line, not 2: two places
    m.frames[a.frames[1]].reinforcement = None
    assert [len(p) for p in set_places(m, "Beam", "B1")][:2] == [1, 1]


def test_assign_makes_a_set_for_each_place_and_copies_bars(app):
    """(2026-12-07) Assign Beam / Column Rebar Set: a new set for each place (whole lines,
    whole spans, a column stack or the picked columns); a set given to a second place is
    copied there (its own place kept); cutting a set's run in two copies it to the second
    part; the new sets take the bars of a set when asked."""
    from structstudio.app.document import Document
    from structstudio.app import reinforcement_dialogs as rd
    from structstudio.model.reinforcement import column_stacks, same_bars, set_places
    m = _building()
    lines = [ln for ln in beam_lines(m) if len(ln.frames) == 3]
    a, b = lines[0], lines[1]
    doc = Document(m)
    n, made = rd.assign_sets(doc, [a.frames[0], b.frames[0]], "Beam", rd.NEW_SET, "line")
    assert n == 6 and made == ["BS1", "BS2"]
    bt = doc.model.design.beam_reinforcement
    assert {doc.model.frames[f].reinforcement for f in a.frames} == {"BS1"}
    # bars like BS1, for a new set on a line of story 2
    bt["BS1"].zones["mid"].top = BarLayer(4, "DB20")
    c = next(ln for ln in beam_lines(doc.model) if len(ln.frames) == 3 and ln.story != a.story)
    n, made = rd.assign_sets(doc, [c.frames[0]], "Beam", rd.NEW_SET, "line", bars_from="BS1")
    assert made == ["BS3"] and same_bars(bt["BS3"], bt["BS1"]) and bt["BS3"].zones is not bt["BS1"].zones
    # an existing set to another place: a copy there, the set keeps its own place
    n, made = rd.assign_sets(doc, [c.frames[0]], "Beam", "BS2", "line")
    assert made == ["BS4"] and {doc.model.frames[f].reinforcement for f in b.frames} == {"BS2"}
    assert {doc.model.frames[f].reinforcement for f in c.frames} == {"BS4"}
    # the middle span of BS1 designed: the run is cut in two, the second part gets a copy
    n, made = rd.assign_sets(doc, [a.frames[1]], "Beam", None, "span")
    assert n == 1 and len(made) == 1
    assert [doc.model.frames[f].reinforcement for f in a.frames] == ["BS1", None, made[0]]
    assert all(len(set_places(doc.model, "Beam", s)) <= 1 for s in bt)
    # columns: a whole stack, or the picked columns (two apart: two sets)
    g = column_stacks(doc.model)[0]
    n, made = rd.assign_sets(doc, [g[0]], "Column", rd.NEW_SET, "stack")
    assert n == 2 and made == ["CS1"]
    g2, g3 = column_stacks(doc.model)[1], column_stacks(doc.model)[2]
    n, made = rd.assign_sets(doc, [g2[0], g3[1]], "Column", rd.NEW_SET, "column")
    assert n == 2 and made == ["CS2", "CS3"]
    doc.undo()
    assert sorted(doc.model.design.column_reinforcement) == ["CS1"]


def test_a_drawing_name_is_shared_only_by_the_same_bars():
    """(2026-12-07) Several rebar sets carry one tag (name in the drawings) when their details
    are the same (lock and notes aside); a tag on different bars is found for the drawings and
    reports, not by Check Model."""
    from structstudio.model.reinforcement import label_conflicts, same_bars
    m = _frame_model()
    z = BeamZone(top=BarLayer(3, "DB16"), bottom=BarLayer(2, "DB16"), stirrup_size="RB9", stirrup_spacing=0.15)
    r1 = BeamReinforcement("BS1", "SD40", "SR24", 0.03, {"mid": copy.deepcopy(z)}, label="B1")
    r2 = BeamReinforcement("BS2", "SD40", "SR24", 0.03, {"mid": copy.deepcopy(z), "end": BeamZone()}, label="B1",
                           locked=False, notes="x")
    m.design.beam_reinforcement.update(BS1=r1, BS2=r2)
    assert same_bars(r1, r2) and not label_conflicts(m.design)
    r2.zones["mid"].bottom = BarLayer(3, "DB16")
    assert not same_bars(r1, r2) and label_conflicts(m.design) == [("Beam", "B1", ["BS1", "BS2"])]
    # (told when the drawings and reports are made - the tags are not the analysis' or design's)
    m.frames["B0"].reinforcement = "BS1"
    assert "REBAR_LABEL_MISMATCH" not in {i.code for i in geometry_issues(m)}


def test_a_beam_set_of_several_sizes_has_sections_1_to_5_only(app):
    """(2026-12-08, changed on purpose: was "each size has its own sections") A beam set over
    spans of different widths keeps the sections of the typical beam details only - one per
    section its beams have, whatever the sizes - and its bars are checked in every size; the
    bars kept by size from an earlier version are the starting bars."""
    from structstudio.app.document import Document
    from structstudio.app import reinforcement_dialogs as rd
    from structstudio.model.reinforcement import fit_problems, set_zone_keys, zone_for
    m = _frame_model(xs=(0, 6, 12, 18), columns=(0, 6, 12, 18), split_at=())
    m.add_frame_section(FrameSection("B40x60", material="C28", shape="Rectangular", t3=0.6, t2=0.4))
    m.frame_sections["B40x60"].update_properties()
    m.frames["B6"].section = "B40x60"
    z = BeamZone(top=BarLayer(6, "DB20"), bottom=BarLayer(3, "DB16"), stirrup_size="RB9", stirrup_spacing=0.15)
    m.design.beam_reinforcement["BS1"] = BeamReinforcement("BS1", "SD40", "SR24", 0.03,
                                                           {"mid|B30x60": copy.deepcopy(z), "end": copy.deepcopy(z),
                                                            "interior": copy.deepcopy(z)})
    for n in ("B0", "B6", "B12"):
        m.frames[n].reinforcement = "BS1"
    keys = [k for k, _p, _s in set_zone_keys(m, beam_lines(m), "BS1")]
    assert keys == ["mid", "interior", "mid_int", "end"]  # (no cantilever: no section 4)
    doc = Document(m)
    d = rd.BeamScheduleDialog(doc)
    assert list(d.cards) == keys and not d.keyed and d.section_box.isEnabled()
    assert [d.keyinfo[k][2] for k in keys] == [1, 2, 3, 5]
    assert d.panels["mid"].value().top.total() == 6 and d.panels["mid_int"].value().top.total() == 6
    nums = {(p[0], p[6]) for p in d.elev.geom["parts"]}
    assert nums == {("end", 5), ("mid", 1), ("interior", 2), ("mid_int", 3)}
    d.panels["mid_int"].top.extra.setValue(5)
    d.accept()
    r = doc.model.design.beam_reinforcement["BS1"]
    assert set(r.zones) == set(keys) and zone_for(r, "mid_int").top.total() == 7
    # 6-DB20 fit 400 wide, not 300 wide: found in the 300 size only
    probs = fit_problems(doc.model, r, ["B30x60", "B40x60"], keys)
    assert probs and all(p.startswith("B30x60") for p in probs)


def test_rebar_sets_from_the_selection_by_right_click(app, request):
    """(2026-12-07) Select concrete beams / columns in the model, right-click: Rebar Set - a new
    set for them (beams: their whole spans; one set per place), assign, edit the clicked one's
    set, lock / unlock their sets.  Assign with nothing selected waits for the selection (then
    Enter / right-click)."""
    from PySide6 import QtWidgets
    from structstudio.app.document import Document
    from structstudio.app.mainwindow import MainWindow
    m = _building()
    w = MainWindow(Document(m))

    def _close():  # (without the save question: later tests close every window)
        w.doc.dirty = False
        w.close()
        w.deleteLater()
    request.addfinalizer(_close)
    ln = next(ln for ln in beam_lines(w.doc.model) if len(ln.frames) == 3)
    col = next(n for n, f in w.doc.model.frames.items() if f.type == "Column")
    w.state.set_selection([ln.frames[0], ln.frames[1], col])
    menu = QtWidgets.QMenu()
    acts = w.rebar_set_actions(menu, ln.frames[0])
    texts = [a.text() for a in acts]
    # (2026-12-09, on purpose: a beam's bars are its own, span by span - Add/Edit Beam Rebar opens
    # the window on the spans; Copy Beam Rebar; no beam rebar set any more)
    assert "Add/Edit Beam Rebar of the 2 beams (their whole spans)..." in texts
    assert "Copy Beam Rebar of this span to other beams..." in texts
    assert "Add/Edit Column Rebar of the 1 column..." in texts
    assert not any(t.startswith("Edit") or t.startswith("Assign Beam") for t in texts)
    from structstudio.app import beam_rebar_dialog as brd
    seen = []
    orig = brd.BeamRebarDialog.exec
    brd.BeamRebarDialog.exec = lambda self: (seen.append([sp.frames for sp in self.spans]), self.accept(), 1)[2]
    try:
        next(f for a, f in acts.items() if a.text().startswith("Add/Edit Beam Rebar of the 2 beams"))()
    finally:
        brd.BeamRebarDialog.exec = orig
    fr = w.doc.model.frames
    assert fr[ln.frames[0]].rebar is not None and fr[ln.frames[1]].rebar is not None
    assert fr[ln.frames[0]].reinforcement is None and not w.doc.model.design.beam_reinforcement
    menu2 = QtWidgets.QMenu()  # (kept: the actions belong to it)
    acts = w.rebar_set_actions(menu2, ln.frames[0])
    next(f for a, f in acts.items() if a.text().startswith("Unlock"))()
    assert not fr[ln.frames[0]].rebar.locked
    # Assign (a column set) with nothing selected: it waits for the members (Enter / right-click runs it)
    w.state.set_selection([])
    w.assign_reinforcement("Column")
    assert w._pending_assign is not None and w._pending_assign[0] == "frame"
    w.cancel_pending_assign()


def test_any_number_of_layers_up_to_what_the_depth_holds(app):
    """(2026-12-07) Top and bottom bars in as many layers as set, each layer with its count and
    size; clear gaps between layers of max(db, 25 mm) (ACI 318 25.2.2); the layers of a side
    are limited to those that fit the depth with the other side's; layers beyond the depth are
    found for Check Model; saved and read back."""
    from structstudio.app.document import Document
    from structstudio.app import reinforcement_dialogs as rd
    from structstudio.model.model import Model
    from structstudio.model.reinforcement import fit_problems, layers_room, max_layers, stack_height
    assert stack_height([0.02, 0.02, 0.016]) == pytest.approx(0.02 * 2 + 0.016 + 0.025 * 2)
    # 300 deep, cover 30, RB9: 222 inside; DB20 layers with one DB16 bottom layer
    assert max_layers(0.3, 0.03, 0.009, 0.02, [0.016]) == 4  # (4 x 20 + 3 x 25 + 25 + 16 = 196 <= 222)
    assert not layers_room(0.3, 0.03, 0.009, [0.02] * 5, [0.016])[0]
    m = _frame_model(xs=(0, 6), columns=(0, 6), split_at=())
    z = BeamZone(stirrup_size="RB9", stirrup_spacing=0.15)
    z.set_layers([BarLayer(3, "DB20"), BarLayer(2, "DB20"), BarLayer(2, "DB16")], [BarLayer(2, "DB16")])
    # (layers joined by " / ", the groups of one layer by " + ")
    assert z.top_text() == "3-DB20 / 2-DB20 / 2-DB16" and z.top_more == [BarLayer(2, "DB16")]
    m.design.beam_reinforcement["BS1"] = BeamReinforcement("BS1", "SD40", "SR24", 0.03, {"mid": z, "end": BeamZone(
        top=BarLayer(2, "DB16"), bottom=BarLayer(2, "DB16"), stirrup_size="RB9", stirrup_spacing=0.15)})
    m.frames["B0"].reinforcement = "BS1"
    back = Model.from_dict(m.to_dict()).design.beam_reinforcement["BS1"].zones["mid"]
    assert back == z
    doc = Document(m)
    d = rd.BeamScheduleDialog(doc)
    pn = d.panels["mid"]
    assert pn.top_stack.n.value() == 3 and pn.bottom_stack.n.value() == 1
    # (2026-12-09, on purpose: the layers' rows are made when wanted - a 4th not there, or hidden)
    assert pn.top_stack.rows[2].value() == BarLayer(2, "DB16") and \
        (len(pn.top_stack.rows) < 4 or not pn.top_stack.rows[3].isVisibleTo(pn))
    # 600 deep: many layers fit; the limit is shown and kept by the box
    most = pn.top_stack.n.maximum()
    assert most == min(rd.LayerStack.MAX_ROWS, max_layers(0.6, 0.03, 0.009, 0.02, [0.016])) and \
        "up to" in pn.top_stack.limit_note.text()
    pn.top_stack.n.setValue(4)
    pn.top_stack.rows[3].count.setValue(2)
    d.accept()
    assert doc.model.design.beam_reinforcement["BS1"].zones["mid"].top_layers()[3] == BarLayer(2, "DB16")
    # a shallower section: the layers no longer fit - Check Model finds it
    m2 = doc.model
    m2.frame_sections["B30x60"].t3 = 0.25
    probs = fit_problems(m2, m2.design.beam_reinforcement["BS1"], ["B30x60"], ["mid", "end"])
    assert any("layers do not fit in the depth" in p for p in probs)


def test_renumber_sets_and_auto_tags():
    """(2026-12-07) Renumber Rebar Sets: the program's names run BS1, BS2 ... by place (story by
    story from the bottom, then y, then x), the names the user gave kept and skipped.  Auto Tag:
    one tag for the sets with the same details (sizes and bars), from the smallest section up;
    a run per floor (2B1) when asked; a locked tag kept and given to the same details, and not
    given to others."""
    from structstudio.app.document import Document
    from structstudio.app import reinforcement_dialogs as rd
    from structstudio.model.reinforcement import auto_tags, renumber_sets
    m = _building()
    doc = Document(m)
    lines = sorted((ln for ln in beam_lines(doc.model) if len(ln.frames) == 3),
                   key=lambda ln: -doc.model.points[doc.model.frames[ln.frames[0]].point_i].z)
    for ln in lines:  # (made from the top story down: the names run the other way)
        rd.assign_sets(doc, [ln.frames[0]], "Beam", rd.NEW_SET, "line")
    m = doc.model
    bt = m.design.beam_reinforcement
    assert sorted(bt) == ["BS1", "BS2", "BS3", "BS4"]
    top_first = m.frames[lines[0].frames[0]].reinforcement
    bt[top_first].auto_name = False  # (the user named the top story's first line)
    out = renumber_sets(m)
    assert out and m.frames[lines[0].frames[0]].reinforcement == top_first
    def where(ln):
        p = m.points[m.frames[ln.frames[0]].point_i]
        return (p.z, p.y, p.x)
    by_place = sorted((ln for ln in lines if m.frames[ln.frames[0]].reinforcement != top_first), key=where)
    free = [f"BS{i}" for i in range(1, 6) if f"BS{i}" != top_first][:3]
    assert [m.frames[ln.frames[0]].reinforcement for ln in by_place] == free
    # tags: two details - the 2 lines of story 2 bigger bars
    for ln in lines[:2]:
        bt[m.frames[ln.frames[0]].reinforcement].zones["mid"].top = BarLayer(4, "DB20")
    assert auto_tags(m, ("Beam",)) == 4
    tags = [bt[m.frames[ln.frames[0]].reinforcement].label for ln in lines]
    assert tags[0] == tags[1] and tags[2] == tags[3] and tags[0] != tags[2]
    assert tags[2] == "B1"  # (less steel first: the plain ones)
    # by floor: the levels numbered from 1 at the base - the beams of the 1st story's top are
    # floor 2 (2B1), as the drawings name them
    auto_tags(m, ("Beam",), by_floor=True)
    tags = [bt[m.frames[ln.frames[0]].reinforcement].label for ln in lines]
    assert tags == ["3B1", "3B1", "2B1", "2B1"]
    # a locked tag is kept and given to the same details; not given to others
    s0 = m.frames[lines[2].frames[0]].reinforcement
    bt[s0].label, bt[s0].tag_locked = "B9", True
    auto_tags(m, ("Beam",))
    tags = [bt[m.frames[ln.frames[0]].reinforcement].label for ln in lines]
    assert tags[2] == tags[3] == "B9" and tags[0] == tags[1] == "B1"


def test_mixed_bars_corner_bars_and_one_depth_per_set(app):
    """(2026-12-07) A layer may hold bars of two sizes - the main ones at the sides, extra ones
    between (2-DB16 + 1-DB12); its fit counts each size.  The 2 top and 2 bottom corner bars are
    the set's, the same at every section (the 1st layers: the corners + bars between; older
    sets take the commonest 1st-layer size, the count kept; Check Model tells a section that
    differs).  A set is of one depth: a span of another depth is another place - assigning gives
    it a set of its own."""
    from structstudio.app.document import Document
    from structstudio.app import reinforcement_dialogs as rd
    from structstudio.model.reinforcement import (apply_corners, corner_problems, layer_fit, set_places,
                                                  with_corners)
    b = BarLayer(2, "DB16", 1, "DB12")
    assert b.text() == "2-DB16 + 1-DB12" and b.total() == 3
    assert b.diameters({"DB16": 0.016, "DB12": 0.012}.get) == [0.016, 0.012, 0.016]
    assert BarLayer(2, "DB20", 2, "DB20").text() == "4-DB20"
    assert b.area({"DB16": RebarSize("DB16", 0.016, 2.0e-4), "DB12": RebarSize("DB12", 0.012, 1.1e-4)}) == \
        pytest.approx(5.1e-4)
    ok, gap, need = layer_fit(0.3, 0.03, 0.009, [0.016, 0.012, 0.016])
    assert ok and gap == pytest.approx((0.3 - 0.078 - 0.044) / 2) and need == pytest.approx(0.08 / 3)  # (4/3 dagg)
    assert with_corners(BarLayer(3, "DB16"), "DB20").text() == "2-DB20 + 1-DB16"  # (the count kept)
    # an older set: the corners from the commonest 1st layer
    r = BeamReinforcement("BS1", "SD40", "SR24", 0.03, {
        "end": BeamZone(top=BarLayer(4, "DB20"), bottom=BarLayer(2, "DB16"), stirrup_size="RB9"),
        "mid": BeamZone(top=BarLayer(2, "DB20"), bottom=BarLayer(3, "DB16"), stirrup_size="RB9"),
        "interior": BeamZone(top=BarLayer(3, "DB16"), bottom=BarLayer(2, "DB16"), stirrup_size="RB9")})
    r.corner_top, r.corner_bottom = "DB20", "DB16"
    assert corner_problems(r) and apply_corners(r) and not corner_problems(r)
    assert [r.zones[p].top.text() for p in ("end", "mid", "interior")] == ["4-DB20", "2-DB20", "2-DB20 + 1-DB16"]
    # the schedule: the corners for the whole set; a layer with extra bars drawn and saved
    m = _frame_model(xs=(0, 6, 12, 18), columns=(0, 6, 12, 18), split_at=())
    m.add_frame_section(FrameSection("B30x80", material="C28", shape="Rectangular", t3=0.8, t2=0.3))
    m.frame_sections["B30x80"].update_properties()
    m.design.beam_reinforcement["BS1"] = r
    for n in ("B0", "B6", "B12"):
        m.frames[n].reinforcement = "BS1"
    doc = Document(m)
    d = rd.BeamScheduleDialog(doc)
    assert d.corner_top.size() == "DB20" and not d.panels["end"].top.count.isEnabled()
    d.panels["mid"].bottom.extra.setValue(1)
    d.panels["mid"].bottom.extra_size.set_size("DB12")
    assert len(d.panels["mid"].view.layers[-1][3]) == 3  # (2 corners + 1 between, drawn)
    d.corner_bottom.set_size("DB20")  # (every section's bottom corners)
    assert d.panels["end"].bottom.value().size == "DB20"
    d.accept()
    r = doc.model.design.beam_reinforcement["BS1"]
    assert r.zones["mid"].bottom.text() == "2-DB20 + 1-DB12" and r.corner_bottom == "DB20"
    assert not corner_problems(r)
    # one depth per set: the middle span deeper - another place; assigning splits it off
    doc.model.frames["B6"].section = "B30x80"
    assert [len(p) for p in set_places(doc.model, "Beam", "BS1")] == [1, 1, 1]
    n, made = rd.assign_sets(doc, ["B0"], "Beam", "BS1", "line")
    assert n == 3 and len(made) == 2
    assert doc.model.frames["B0"].reinforcement == "BS1" and doc.model.frames["B6"].reinforcement in made



def test_a_layer_takes_any_mix_of_sizes_and_the_elevation_draws_every_layer(app):
    """(2026-12-08) A layer is groups of bars of any sizes (4-DB20 + 1-DB16: the 2 corners, 2
    DB20 and 1 DB16 between); the schedule adds / removes groups; the elevation draws each layer
    at its depth and the bars beside the corners as a line of their own, at once."""
    from structstudio.app.document import Document
    from structstudio.app import reinforcement_dialogs as rd
    b = BarLayer.of((2, "DB20"), (2, "DB20"), (1, "DB16"))
    assert b.text() == "4-DB20 + 1-DB16" and b.total() == 5
    assert b.diameters({"DB20": 20, "DB16": 16}.get) == [20, 20, 16, 20, 20]
    m = _frame_model(xs=(0, 6), columns=(0, 6), split_at=())
    m.design.beam_reinforcement["BS1"] = rd.default_set(m, "Beam", "BS1")
    m.frames["B0"].reinforcement = "BS1"
    doc = Document(m)
    d = rd.BeamScheduleDialog(doc)
    row = d.panels["end"].top
    row.add_group()
    row.add_group()
    row._spins[1].setValue(2)
    row._sizes[1].set_size("DB20")
    row._spins[2].setValue(1)
    row._sizes[2].set_size("DB16")
    d.corner_top.set_size("DB20")
    assert row.value().text() == "4-DB20 + 1-DB16" and row.value().count == 2
    calls = []
    orig = d.elev.update
    d.elev.update = lambda *a: (calls.append(1), orig())
    d.panels["end"].top_stack.n.setValue(2)  # (a 2nd layer: the elevation is drawn again at once)
    d.panels["end"].top2.count.setValue(2)
    assert calls and len(d.elev.geom["parts"][0][3].top_layers()) == 2
    row.remove_group(1)
    assert row.value().text() == "2-DB20 + 1-DB16"
    d.accept()
    z = doc.model.design.beam_reinforcement["BS1"].zones["end"]
    assert z.top.text() == "2-DB20 + 1-DB16" and len(z.top_layers()) == 2


def test_show_a_rebar_set_in_the_model(app, request):
    """(2026-12-08) Rebar sets > Show in Model: the set's members are selected; a plan window
    goes to their story, an elevation window to the elevation holding them (on its grid line,
    turned to the other direction for a beam along it), a 3-D window keeps its view."""
    from structstudio.app.document import Document
    from structstudio.app.mainwindow import MainWindow
    from structstudio.app import reinforcement_dialogs as rd
    w = MainWindow(Document(_building()))

    def _close():
        w.doc.dirty = False
        w.close()
        w.deleteLater()
    request.addfinalizer(_close)
    m = w.doc.model
    ln = next(ln for ln in beam_lines(m) if len(ln.frames) == 3 and ln.story == "Story2")
    rd.assign_sets(w.doc, [ln.frames[0]], "Beam", rd.NEW_SET, "line")
    vps = w.views.visible_viewports()
    assert vps
    plan, elev = vps[0], (vps[1] if len(vps) > 1 else vps[0])
    plan.set_view("plan", story="Story1")
    p0 = m.points[m.frames[ln.frames[0]].point_i]
    elev.set_view("yz", ordinate=p0.x + 100.0) if elev is not plan else None
    d = rd.BeamScheduleDialog(w.doc, w, "BS1")
    assert d.show_btn.isEnabled()
    d.show_in_model()
    d.reject()
    assert sorted(w.state.frames) == sorted(ln.frames)
    assert plan.config.story == "Story2"
    if elev is not plan:  # (the beam runs along X: an X-Z elevation at its y, on its grid line)
        assert elev.config.kind == "xz" and elev.shows_points([(p0.x, p0.y, p0.z)])


def test_audit_bar_sizes_names_sections_and_details():
    """(2026-12-08 audit) Undefined bar sizes are found in every layer, group and the corner
    bars; a renamed frame section keeps a set's sections of that size; two sets compare by
    their bars however the groups are split, and only in the sections their places have; Auto
    Tag leaves sets without a place out of the numbering; unused sets are noted."""
    from structstudio.model.reinforcement import (BarGroup, auto_tags, check_marks, label_conflicts, same_bars,
                                                  zone_for)
    m = _frame_model(xs=(0, 6, 12), columns=(0, 6, 12), split_at=())
    z = BeamZone(stirrup_size="RB9", stirrup_spacing=0.15)
    z.set_layers([BarLayer.of((2, "DB20"), (2, "DB20"))], [BarLayer.of((2, "DB16"))])
    r = BeamReinforcement("BS1", "SD40", "SR24", 0.03, {"mid": copy.deepcopy(z), "end|B30x60": copy.deepcopy(z)})
    m.design.beam_reinforcement["BS1"] = r
    r.zones["mid"].top_more = [BarLayer.of((2, "DB99"))]
    r.zones["mid"].bottom.more = [BarGroup(1, "DB98")]
    r.zones["mid"].top.extra_size = "DB97"
    r.corner_bottom = "DB96"
    found = " ".join(msg for code, msg in check_marks(m.design, m.rebar_sizes, m.materials, m.frames)
                     if code == "REBAR_MARK_SIZE")
    assert all(s in found for s in ("DB99", "DB98", "DB97", "DB96")) and "rebar set BS1" in found
    # a section renamed: the set's sections of that size follow
    m.rename_frame_section("B30x60", "GB30x60")
    assert "end|GB30x60" in r.zones and "end|B30x60" not in r.zones
    assert zone_for(r, "end", "GB30x60") is r.zones["end|GB30x60"]
    # the same bars however split: 2 + 2 DB20 = 4 DB20; a section the places do not have does not count
    a = BeamReinforcement("A", "SD40", "SR24", 0.03, {"mid": BeamZone(top=BarLayer.of((2, "DB20"), (2, "DB20")))})
    b = BeamReinforcement("B", "SD40", "SR24", 0.03, {"mid": BeamZone(top=BarLayer(4, "DB20")),
                                                      "cantilever": BeamZone(top=BarLayer(9, "DB20"))})
    assert not same_bars(a, b) and same_bars(a, b, ["mid"], ["mid"]) and not same_bars(a, b, ["mid"], ["mid", "end"])
    # Auto Tag: a set without a place takes no number; unused sets are noted by Check Model
    m2 = _frame_model(xs=(0, 6, 12), columns=(0, 6, 12), split_at=())
    for n in ("BS1", "BS2"):
        m2.design.beam_reinforcement[n] = BeamReinforcement(n, "SD40", "SR24", 0.03, {"mid": copy.deepcopy(z)})
    m2.frames["B0"].reinforcement = m2.frames["B6"].reinforcement = "BS2"
    m2.design.beam_reinforcement["BS1"].label = "B5"  # (a tag from before, the set has no place now)
    auto_tags(m2, ("Beam",))
    assert m2.design.beam_reinforcement["BS2"].label == "B1" and m2.design.beam_reinforcement["BS1"].label == ""
    idle = [i for i in geometry_issues(m2) if i.code == "REBAR_SET_UNUSED"]
    assert idle and idle[0].severity == "info" and "BS1" in idle[0].message
    assert label_conflicts(m2.design, m2) == []


def test_audit_sets_stay_one_place_through_edits_and_assigning(app):
    """(2026-12-08 audit) Beams and columns pasted with their sets get copies of them; a span
    deleted from the middle of a set leaves two sets; a set that loses its place to another
    assignment is removed (said, undoable); a beam set and a column set of one name are apart
    in the schedules."""
    from structstudio.app import commands as C
    from structstudio.app.document import Document
    from structstudio.app import reinforcement_dialogs as rd
    from structstudio.model.reinforcement import column_stacks, same_bars, set_places
    doc = Document(_building())
    ln = next(ln for ln in beam_lines(doc.model) if len(ln.frames) == 3)
    stack = column_stacks(doc.model)[0]
    rd.assign_sets(doc, [ln.frames[0]], "Beam", rd.NEW_SET, "line")
    rd.assign_sets(doc, [stack[0]], "Column", rd.NEW_SET, "stack")
    doc.model.design.beam_reinforcement["BS1"].zones["mid"].top = BarLayer.of((2, "DB16"), (2, "DB20"))
    clip = C.copy_objects(doc.model, list(ln.frames) + stack, [], [])
    new = C.paste_objects(doc, clip, 0.0, 30.0, 0.0)
    bt, ct = doc.model.design.beam_reinforcement, doc.model.design.column_reinforcement
    assert sorted(bt) == ["BS1", "BS2"] and sorted(ct) == ["CS1", "CS2"] and same_bars(bt["BS1"], bt["BS2"])
    assert {doc.model.frames[n].reinforcement for n in ln.frames} == {"BS1"}  # (the place it had keeps it)
    assert all(len(set_places(doc.model, "Beam", s)) == 1 for s in bt)
    assert any("more than one place" in t for _lvl, t in doc.notes) and new is not None
    doc.undo()
    assert sorted(doc.model.design.beam_reinforcement) == ["BS1"]
    # the middle span deleted: the far span gets a set of its own
    d2 = Document(_frame_model(xs=(0, 6, 12, 18), columns=(0, 6, 12, 18), split_at=()))
    rd.assign_sets(d2, ["B0"], "Beam", rd.NEW_SET, "line")
    d2.edit(lambda mm: mm.frames.pop("B6"))
    assert (d2.model.frames["B0"].reinforcement, d2.model.frames["B12"].reinforcement) == ("BS1", "BS2")
    # a set that loses its place is removed with a note; Undo brings it back
    d2.notes.clear()
    n, made = rd.assign_sets(d2, ["B0"], "Beam", rd.NEW_SET, "span")
    assert made == ["BS3"] and sorted(d2.model.design.beam_reinforcement) == ["BS2", "BS3"]
    assert any("BS1" in t and "removed" in t for _lvl, t in d2.notes)
    d2.undo()
    assert sorted(d2.model.design.beam_reinforcement) == ["BS1", "BS2"]
    rd.assign_sets(d2, ["B0"], "Beam", None, "span")
    assert sorted(d2.model.design.beam_reinforcement) == ["BS2"]
    # one name for a beam set and a column set: deleting the beam set leaves the column's
    mm = d2.model
    mm.design.column_reinforcement["BS2"] = rd.default_set(mm, "Column", "BS2")
    mm.frames["C0"].reinforcement = "BS2"
    d = rd.BeamScheduleDialog(d2)
    assert "1 beam" in d.usage.text()
    d.table.pop("BS2")
    d.deleted.append("BS2")
    d._current = None
    d.accept()
    assert d2.model.frames["C0"].reinforcement == "BS2" and d2.model.frames["B12"].reinforcement is None


def test_audit_schedule_window_fits_the_screen_and_labels_are_never_left_out(app):
    """(2026-12-08 audit) The rebar sets window is no larger than the screen however many
    sections and layers (they scroll); a new group of a layer starts at the size before it; the
    layer limit said is the one the box keeps; the elevation writes every part's bars - on
    lines of their own, cut with an ellipsis when a part is too narrow, never left out."""
    from PySide6 import QtGui, QtWidgets
    from structstudio.app.document import Document
    from structstudio.app import reinforcement_dialogs as rd
    from structstudio.app.reinforcement_views import BeamElevationView
    m = _frame_model(xs=(0, 6, 12, 18, 20), columns=(0, 6, 12, 18), split_at=())
    m.add_frame_section(FrameSection("B40x60", material="C28", shape="Rectangular", t3=0.6, t2=0.4))
    m.frame_sections["B40x60"].update_properties()
    m.frames["B6"].section = "B40x60"
    z = BeamZone(stirrup_size="RB9", stirrup_spacing=0.1)
    z.set_layers([BarLayer.of((2, "DB20"), (2, "DB20"), (1, "DB16")), BarLayer.of((2, "DB16")), BarLayer.of((2, "DB16"))],
                 [BarLayer.of((2, "DB16")), BarLayer.of((2, "DB16"))])
    m.design.beam_reinforcement["BS1"] = BeamReinforcement("BS1", "SD40", "SR24", 0.03,
                                                           {p: copy.deepcopy(z) for p in rd.BEAM_POSITIONS},
                                                           corner_top="DB20", corner_bottom="DB16")
    for n in ("B0", "B6", "B12", "B18"):
        m.frames[n].reinforcement = "BS1"
    d = rd.BeamScheduleDialog(Document(m))
    d.show()
    QtWidgets.QApplication.processEvents()
    scr = d.screen().availableGeometry()
    assert len(d.panels) == 5 and d.width() <= scr.width()  # (2026-12-08: sections 1-5 only) and d.height() <= scr.height()
    assert d.panel_scroll.widget() is not None and all(p.minimumWidth() >= 300 for p in d.panels.values())
    row = next(iter(d.panels.values())).top_stack.rows[1]
    row.size.set_size("DB20")
    row.count.setValue(2)
    row.add_group()
    assert row._sizes[1].size() == "DB20"  # (not the smallest size of the project)
    st = next(iter(d.panels.values())).top_stack
    assert st.limit_note.text() == f"up to {st.n.maximum()}"
    # the labels: a narrow part gets a line for each layer, cut when still too long
    fm = QtGui.QFontMetrics(d.elev._label_font())
    lines = BeamElevationView._label_lines(fm, z.top_text(), [b.text() for b in z.top_layers()], 60, 3)
    assert len(lines) == 3 and lines[0].endswith("…") and lines[1] == "2-DB16"
    assert BeamElevationView._label_lines(fm, z.top_text(), [b.text() for b in z.top_layers()], 900, 3) == [z.top_text()]
    assert d.elev._rows(400, 280)[0] == 3  # (rows kept for them above the beam)
    d.reject()


def test_column_rebar_sets_show_the_whole_stack_and_edit_each_storey(app):
    """(2026-12-08) The column rebar sets window shows the column stack from its base to its
    top (each storey at its own size, its set, bars and ties); a storey picked can take bars of
    its own (a new set), the set of the storey below / above, or none, and another column size
    (a change of the model on OK); a storey of another set picked shows that set."""
    from structstudio.app.document import Document
    from structstudio.app import reinforcement_dialogs as rd
    from structstudio.model.objects import Frame, Point
    from structstudio.model.reinforcement import ColumnReinforcement
    m = _frame_model()
    for nm, b in (("C60x60", 0.6), ("C50x50", 0.5), ("C40x40", 0.4)):
        m.add_frame_section(FrameSection(nm, material="C28", shape="Rectangular", t3=b, t2=b))
        m.frame_sections[nm].update_properties()
    for i, z in enumerate((0, 4, 7, 10, 13)):
        m.points[f"K{i}"] = Point(f"K{i}", 40, 0, z)
    for i, sec in enumerate(("C60x60", "C60x60", "C50x50", "C40x40")):
        m.frames[f"KC{i}"] = Frame(f"KC{i}", f"K{i}", f"K{i + 1}", sec, story=f"S{i + 1}", type="Column")
    m.design.column_reinforcement["CS1"] = ColumnReinforcement("CS1", "SD40", "SR24", 0.04, "DB20", 4, 4, 12, "RB9",
                                                               2, 2, 0.15, 0.1, 0.6)
    m.design.column_reinforcement["CS2"] = ColumnReinforcement("CS2", "SD40", "SR24", 0.04, "DB16", 3, 3, 8, "RB9",
                                                               2, 2, 0.2)
    for n, r in (("KC0", "CS1"), ("KC1", "CS1"), ("KC2", "CS2")):
        m.frames[n].reinforcement = r
    doc = Document(m)
    d = rd.ColumnScheduleDialog(doc, select="CS1")
    st = d.stack_view.storeys
    assert [s["frame"] for s in st] == ["KC0", "KC1", "KC2", "KC3"]
    assert [s["set"] for s in st] == ["CS1", "CS1", "CS2", ""] and [s["mine"] for s in st] == [True, True, False, False]
    assert st[0]["bars"] == "12-DB20" and st[2]["bars"] == "8-DB16" and st[2]["width"] == pytest.approx(0.5)
    d.bar_size.set_size("DB16")  # (the bars as edited show at once)
    assert d.stack_view.storeys[0]["bars"] == "12-DB16"
    # the top storey (no set): bars of its own, from these bars
    d.stack_view.picked.emit(3)
    assert d.storey_label.text().startswith("Storey S4")
    kinds = [d.storey_set.itemData(j)[0] for j in range(d.storey_set.count())]
    assert kinds == ["keep", "set", "new"] and "below" in d.storey_set.itemText(1)
    d.storey_set.setCurrentIndex(2)
    d._storey_set_chosen()
    new = d._current
    assert new not in m.design.column_reinforcement and d.table[new].bar_size == "DB16"
    assert d.stack_view.storeys[3]["set"] == new and d.stack_view.storeys[3]["mine"]
    # a storey of another set picked: that set shown; another size for it
    d.stack_view.picked.emit(2)
    assert d._current == "CS2" and d.storey_section.currentText() == "C50x50"
    d.storey_section.setCurrentText("C40x40")
    d._storey_section_chosen()
    assert d.section_box.currentText() == "C40x40" and "analysis" in d.stack_note.text()
    d.accept()
    f = doc.model.frames
    assert (f["KC3"].reinforcement, f["KC2"].section) == (new, "C40x40")
    assert doc.model.design.column_reinforcement["CS1"].bar_size == "DB16"
    assert [f[n].reinforcement for n in ("KC0", "KC1", "KC2")] == ["CS1", "CS1", "CS2"]
    # the middle storey of a run given a set of its own: the storey above keeps a set of its own
    doc.model.frames["KC2"].reinforcement = "CS1"
    d = rd.ColumnScheduleDialog(doc, select="CS1")
    d.stack_view.picked.emit(1)
    d.storey_set.setCurrentIndex([d.storey_set.itemData(j)[0] for j in range(d.storey_set.count())].index("new"))
    d._storey_set_chosen()
    d.accept()
    sets = [doc.model.frames[n].reinforcement for n in ("KC0", "KC1", "KC2")]
    assert sets[0] == "CS1" and len(set(sets)) == 3  # (CS1's run cut in two: the upper part a copy)


def test_rebar_sets_table_export_laps_and_labels_in_the_windows(app, tmp_path):
    """(2026-12-08) The rebar sets table (beam sections 1-5, column bars, lap of the largest bar)
    and its export (.xlsx / .csv); development / lap lengths by ACI 318-19 (simplified); the
    sets written on the members in the windows, locked and unlocked apart."""
    from structstudio.app import reinforcement_dialogs as rd
    from structstudio.app.scene import build_rebar_set_labels
    from structstudio.model.reinforcement import (ColumnReinforcement, development_length, lap_length,
                                                  rebar_set_rows)
    # ACI 318-19 25.4.2.3: #7 and larger fy / (1.7 sqrt f'c) db, #6 and smaller / 2.1; top x 1.3
    assert development_length(0.020, 420, 28) == pytest.approx(420 / (1.7 * 28 ** 0.5) * 0.020)
    assert development_length(0.016, 420, 28, top=True) == pytest.approx(1.3 * 420 / (2.1 * 28 ** 0.5) * 0.016)
    assert development_length(0.010, 240, 28) == pytest.approx(0.300)  # (at least 300 mm)
    assert lap_length(0.020, 420, 28) == pytest.approx(1.3 * development_length(0.020, 420, 28))
    assert development_length(0.02, 420, 0) == 0.0
    m = _frame_model()
    z = BeamZone(top=BarLayer(3, "DB20"), bottom=BarLayer(2, "DB16"), stirrup_size="RB9", stirrup_spacing=0.15)
    m.design.beam_reinforcement["BS1"] = BeamReinforcement("BS1", "SD40", "SR24", 0.03,
                                                           {p: copy.deepcopy(z) for p in rd.BEAM_POSITIONS},
                                                           label="B1")
    for n in ("B0", "B3", "B6"):
        m.frames[n].reinforcement = "BS1"
    m.design.column_reinforcement["CS1"] = ColumnReinforcement("CS1", "SD40", "SR24", 0.04, "DB20", 3, 3, 8, "RB9",
                                                               2, 2, 0.15, locked=False)
    rows = rebar_set_rows(m)
    assert [(r["kind"], r["set"], r["tag"]) for r in rows] == [("Beam", "BS1", "B1"), ("Column", "CS1", "")]
    b = rows[0]
    assert b["s1"].startswith("T 3-DB20; B 2-DB16; 2L-RB9@150") and b["s5"] and b["s3"] and b["s4"] == "" and b["members"] == 3
    # (2026-12-08 - QA X07: the layout, legs, end zone, cover and grades with the unit)
    assert rows[1]["bars"].startswith("8-DB20 (8 = 3 on each local-2 face x 3 on each local-3 face); ties RB9 "
                                      "2x2 legs (local 2 x 3) @150") and rows[1]["members"] == 0
    assert b["lap"].startswith("[mm] DB16: ") and "; DB20: ld " in b["lap"]  # (each longitudinal size)
    trows = rd.rebar_table_rows(m)
    # (2026-12-08, on purpose - QA D01: the state of the bars apart from a strength check, never run yet)
    assert trows[1][3] == "unlocked - bars kept aside, to be designed" and trows[1][4] == "not run"
    assert trows[1][6] == "no place"
    import importlib.util
    for ext in (".csv", ".xlsx") if importlib.util.find_spec("openpyxl") else (".csv",):
        p = str(tmp_path / f"t{ext}")
        assert rd.export_rebar_table(m, p) == 2 and os.path.getsize(p) > 0
    with open(str(tmp_path / "t.csv"), encoding="utf-8-sig") as fh:
        # (2026-12-09, on purpose: beam spans are rows of the table too)
        assert fh.readline().startswith("Kind,Rebar set / span,Tag,Status")
    # on the members: the locked set's beams in one label actor, none for the unlocked set (no place);
    # (2026-12-09) the concrete members with no set: "N.A" in a label actor of their own
    acts = build_rebar_set_labels(m)
    assert set(acts) - {"rebar_none"} == {"rebar_locked"}
    m.frames["C0"].reinforcement = "CS1" if "C0" in m.frames else None
    m.design.beam_reinforcement["BS1"].locked = False
    assert "rebar_unlocked" in build_rebar_set_labels(m)
