"""Beam / column reinforcement (2026-12-07): the marks of the beam and column schedules are
design data assigned to the frames - a frame with a mark is checked with its bars, the others
are designed; beam lines give each continuous beam its supports, spans and the schedule
positions (end support, midspan, interior support, support next to a cantilever, cantilever)."""
import os

import pytest

from structstudio.model import Model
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
    assert ln.positions() == ["end", "mid", "interior", "cant_supp", "cantilever"]
    z = ln.zones(0.25, 1 / 3)
    assert z[0] == ("end", 0.0, 1.5) and z[1] == ("mid", 1.5, 4.0) and z[2] == ("interior", 4.0, 6.0)
    assert z[-2] == ("cant_supp", 16.0, 18.0) and z[-1] == ("cantilever", 18.0, 20.0)
    # every station of the line is in one zone and only one
    covered = sorted((a, b) for _, a, b in z)
    assert covered[0][0] == 0 and covered[-1][1] == 20
    assert all(abs(b1 - a2) < 1e-12 for (_, b1), (a2, _) in zip(covered, covered[1:]))


def test_simple_beam_cantilever_only_and_unsupported_lines():
    m = _frame_model(xs=(0, 6), columns=(0, 6), split_at=())
    ln = beam_lines(m)[0]
    assert ln.positions() == ["end", "mid"]  # a simple beam: end supports and midspan
    m = _frame_model(xs=(0, 2), columns=(0,), split_at=())
    ln = beam_lines(m)[0]
    assert ln.positions() == ["cant_supp", "cantilever"] and ln.segments[0].kind == "cantilever"
    m = _frame_model(xs=(0, 6), columns=(), split_at=())
    ln = beam_lines(m)[0]
    assert ln.supports == [] and ln.positions() == []


def test_girders_framing_beams_and_rigid_links():
    m = _frame_model(xs=(0, 6, 12), columns=(0, 12), split_at=())
    # a secondary beam framing into the line at x = 6: carried by it - no support of the line
    m.points["S"] = Point("S", 6, 4, 3)
    m.frames["SB"] = Frame("SB", "P6", "S", "B30x60", story="S1")
    main = line_of(beam_lines(m), "B0")
    assert [s.point for s in main.supports] == ["P0", "P12"] and main.positions() == ["end", "mid"]
    # ...and for the secondary beam the girder is the support at its end
    sec = line_of(beam_lines(m), "SB")
    assert [s.kind for s in sec.supports] == ["beam"] and sec.positions() == ["cant_supp", "cantilever"]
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
    assert [s.kind for s in ln.supports] == ["column", "column"] and ln.positions() == ["end", "mid"]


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
    assert "MIXED_REBAR_MARKS" in codes and "B6" in codes["MIXED_REBAR_MARKS"].frames


# ------------------------------------------------------------------------------------ UI
QtWidgets = pytest.importorskip("PySide6.QtWidgets")


@pytest.fixture(scope="module")
def app():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_bar_texts_are_read_or_refused_in_words():
    from structstudio.app.reinforcement_dialogs import parse_bars, parse_stirrup
    sizes = _frame_model().rebar_sizes
    assert parse_bars("3-DB20", sizes) == BarLayer(3, "DB20") and parse_bars(" 2 x DB16 ", sizes) == BarLayer(2, "DB16")
    assert parse_bars("", sizes) == BarLayer()
    with pytest.raises(ValueError, match="not defined"):
        parse_bars("3-DB25", sizes)
    with pytest.raises(ValueError, match="number-size"):
        parse_bars("DB20", sizes)
    assert parse_stirrup("RB9@150", sizes, 1000.0) == ("RB9", pytest.approx(0.15))
    with pytest.raises(ValueError, match="size@spacing"):
        parse_stirrup("RB9 150", sizes, 1000.0)


def test_beam_schedule_dialog_and_assign_keep_the_results(app, monkeypatch):
    from structstudio.app.document import Document
    from structstudio.app import reinforcement_dialogs as rd
    doc = Document(_frame_model())
    doc.model.frames["B0"].reinforcement = None
    monkeypatch.setattr(QtWidgets.QInputDialog, "getText", lambda *a, **k: ("B1", True))
    d = rd.BeamScheduleDialog(doc)
    d.add()
    assert d._current == "B1" and d.long_mat.currentText() == "SD40"
    g = d.grid
    col = {p: i for i, p in enumerate(rd.BEAM_POSITIONS)}
    g.setItem(0, col["end"], QtWidgets.QTableWidgetItem("4-DB20"))
    g.setItem(2, col["mid"], QtWidgets.QTableWidgetItem("3-DB16"))
    g.setItem(4, col["mid"], QtWidgets.QTableWidgetItem("RB9@0.2"))  # (m: no display units here)
    d.cover.setText("0.03")
    d.accept()
    b1 = doc.model.design.beam_reinforcement["B1"]
    assert b1.zones["end"].top == BarLayer(4, "DB20") and b1.zones["mid"].stirrup_spacing == pytest.approx(0.2)
    assert set(b1.zones) == {"end", "mid"}  # (blank positions are not stored)
    # a wrong cell: refused, said with its position, nothing stored
    d = rd.BeamScheduleDialog(doc)
    d.grid.setItem(0, col["interior"], QtWidgets.QTableWidgetItem("4-DB99"))
    d.accept()
    assert "Interior support" in d.error.text() and "DB99" in d.error.text()
    assert "interior" not in doc.model.design.beam_reinforcement["B1"].zones
    # assign to one beam: the whole line takes it; design data - the results stay
    doc.results = object()
    n = rd.assign_marks(doc, ["B6"], "Beam", "B1")
    assert n == 5 and all(doc.model.frames[f].reinforcement == "B1" for f in ("B0", "B3", "B6", "B12", "B18"))
    assert doc.results is not None
    assert rd.assign_marks(doc, ["B6"], "Column", "B1") == 0  # (no column picked)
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
    monkeypatch.setattr(QtWidgets.QInputDialog, "getText", lambda *a, **k: ("C1", True))
    d = rd.ColumnScheduleDialog(doc)
    d.add()
    d.bar_size.setCurrentText("DB20")
    d.bars_2.setValue(4)
    d.bars_3.setValue(3)
    d.tie_size.setCurrentText("RB9")
    d.tie_spacing.setText("0.15")
    d.tie_spacing_end.setText("0.2")
    d.end_length.setText("0.6")
    d.accept()
    assert "not be wider" in d.error.text()
    d.tie_spacing_end.setText("0.1")
    d.accept()
    c1 = doc.model.design.column_reinforcement["C1"]
    assert c1.bar_count() == 10 and c1.tie_spacing_end == pytest.approx(0.1) and c1.end_length == pytest.approx(0.6)
    assert rd.assign_marks(doc, ["C0", "B0"], "Column", "C1") == 1 and doc.model.frames["C0"].reinforcement == "C1"

    class W:
        pass
    w = W()
    w.doc = doc
    picked = {}
    w.state = type("S", (), {"set_selection": lambda self, frames=(): picked.update(f=list(frames))})()
    holder = QtWidgets.QWidget()
    bl = rd.BeamLinesDialog(w, holder)
    assert bl.table.rowCount() == 1 and "Cantilever" in bl.table.item(0, 5).text()
    bl.table.selectRow(0)
    assert picked["f"] == ["B0", "B3", "B6", "B12", "B18"]
