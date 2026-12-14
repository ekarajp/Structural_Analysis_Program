"""Column bars placed by hand (owner's request, 13 Dec 2026): bars by coordinates or by clicking
in Edit Bars, with or without the bars on the faces; Same as below / Copy to Above carry them.
Before this there was no way to put a bar anywhere but on the faces."""
import math
import os
from pathlib import Path
from unittest.mock import patch

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("vtk")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6 import QtCore, QtGui  # noqa: E402

from structstudio import Model  # noqa: E402

DATA = Path(__file__).parents[1] / "data" / "fix60"


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def two_storey() -> Model:
    """C40 (400 x 400), 8-DB20 (3 x 3 per face), ties RB9, cover 40 - kN m."""
    return Model.from_json(str(DATA / "detail" / "input-two-storey.ssj.json"))


def _bars(m, frame="C0"):
    from structstudio.model.column_rebar import own_bars
    return own_bars(m.frames[frame])


# ------------------------------------------------------------------ the model
def test_free_bars_count_area_text_and_are_kept_in_the_file_and_in_other_units():
    from structstudio.model.column_rebar import FreeBar
    from structstudio.model.reinforcement import (column_bars_text, column_layout_text, column_steel_area,
                                                  longitudinal_sizes)
    m = two_storey()
    r = _bars(m)
    assert r.bar_count() == 8 and column_bars_text(r, False) == "8-DB20"  # (as before: nothing by hand)
    r.free_bars = [FreeBar(0.0, 0.0, "DB16"), FreeBar(0.0, 0.06, "")]
    assert r.bar_count() == 10 and column_bars_text(r, False) == "9-DB20 + 1-DB16"
    a20, a16 = m.rebar_sizes["DB20"].area, m.rebar_sizes["DB16"].area
    assert column_steel_area(r, m.rebar_sizes, False) == pytest.approx(9 * a20 + a16)
    assert "2 placed by hand" in column_layout_text(r, False) and "DB16 at 3 = 0, 2 = 0" in column_layout_text(r, False)
    assert longitudinal_sizes("Column", r) == ["DB20", "DB16"]
    r.pattern = False
    assert r.bar_count() == 2 and column_bars_text(r, False) == "1-DB16 + 1-DB20"
    back = _bars(Model.from_dict(m.to_dict()))
    assert back.pattern is False and [(b.y2, b.y3, b.size) for b in back.free_bars] == [(0.0, 0.0, "DB16"),
                                                                                       (0.0, 0.06, "")]
    mm = _bars(m.convert_units("N-mm"))
    assert [(b.y2, b.y3) for b in mm.free_bars] == [(0.0, 0.0), (0.0, pytest.approx(60.0))]
    old = Model.from_json(str(DATA / "detail" / "input-two-storey.ssj.json"))  # (a file of before: pattern on)
    assert _bars(old).pattern is True and _bars(old).free_bars == []


def test_free_bars_are_checked_beyond_the_ties_too_close_and_too_few():
    """Against hand numbers: C40 400 mm, cover 40, tie 9 mm, DB16 -> a bar's centre at most
    200 - 40 - 9 - 8 = 143 mm from the centre; least clear gap of column bars max(40 mm,
    1.5 x 16, 4/3 x 20) = 40 mm (ACI 318-19 25.2.3)."""
    from structstudio.model.column_rebar import FreeBar
    from structstudio.model.reinforcement import column_layout_problems, fit_problems
    m = two_storey()
    r = _bars(m)
    sec = m.frames["C0"].section
    r.free_bars = [FreeBar(0.0, 0.143, "DB16")]  # (on the limit: not beyond - next to the face bar, so too close)
    probs = column_layout_problems(m, r, sec)
    assert not any("beyond" in p for p in probs) and any("overlap" in p for p in probs)
    r.free_bars = [FreeBar(0.0, 0.0, "DB16"), FreeBar(0.0, 0.150, "DB16")]
    probs = column_layout_problems(m, r, sec)
    assert any("bar 2 (DB16 at 3 = 150, 2 = 0 mm) is beyond the ties by 7 mm" in p for p in probs)
    # two bars 50 mm apart, centre to centre: clear 50 - 16 = 34 mm < 40 mm
    r.free_bars = [FreeBar(0.0, 0.0, "DB16"), FreeBar(0.05, 0.0, "DB16")]
    probs = column_layout_problems(m, r, sec)
    assert any("clear gap 34 mm < 40 mm (ACI 318-19 25.2.3)" in p for p in probs)
    r.free_bars = [FreeBar(0.0, 0.0, "DB16"), FreeBar(0.056, 0.0, "DB16")]  # (clear exactly 40 mm)
    assert not column_layout_problems(m, r, sec)
    assert column_layout_problems(m, r, sec) == [] and fit_problems(m, r, [sec]) == []
    r.pattern, r.free_bars = False, [FreeBar(0.1, 0.1, "DB16"), FreeBar(-0.1, -0.1, "DB16")]
    assert any("2 bars - at least 4 within ties (ACI 318-19 10.7.3.1)" in p for p in fit_problems(m, r, [sec]))
    r.free_bars = []
    assert column_layout_problems(m, r, sec) == [f"{sec}: no longitudinal bars"]


def test_the_layout_and_the_3d_bars_take_the_bars_placed_by_hand():
    from structstudio.app.rebar_3d import column_bar_xy, column_bars, model_bars
    from structstudio.model.column_rebar import FreeBar
    m = two_storey()
    r = _bars(m)
    sec = m.frame_sections[m.frames["C0"].section]
    before = column_bar_xy(m, r, sec)
    assert len(before) == 8
    r.free_bars = [FreeBar(0.0, 0.0, "DB16")]
    got = column_bars(m, r, sec)
    assert len(got) == 9 and got[-1] == (0.0, 0.0, "DB16") and column_bar_xy(m, r, sec)[:8] == before
    r.pattern = False
    assert column_bars(m, r, sec) == [(0.0, 0.0, "DB16")]
    r.pattern = True
    sizes = [b[3] for b in model_bars(m, ["C0"]).long if b[2] == "C0"]
    assert sizes.count("DB16") == 1 and sizes.count("DB20") == 8


def test_columns_with_other_bars_by_hand_do_not_share_a_tag():
    from structstudio.model.column_rebar import FreeBar, _signature
    m = two_storey()
    a, b = _bars(m, "C0"), _bars(m, "C0")
    import copy
    b = copy.deepcopy(a)
    assert _signature(a, False) == _signature(b, False)
    b.free_bars = [FreeBar(0.0, 0.0, "DB16")]
    assert _signature(a, False) != _signature(b, False)
    c = copy.deepcopy(b)
    c.free_bars = list(reversed(c.free_bars))
    assert _signature(b, False) == _signature(c, False)


# ------------------------------------------------------------------ the editor
def _editor(app, m, frame="C0"):
    from structstudio.app.column_bar_editor import ColumnBarEditor
    from structstudio.app.rebar_3d import column_bars
    r = _bars(m, frame)
    sec = m.frames[frame].section
    ed = ColumnBarEditor(m, r, sec, column_bars(m, r, m.frame_sections[sec]), 1000.0, "mm", 0, frame)
    ed.resize(940, 640)
    ed.show()
    app.processEvents()
    return ed


def _click(w, pt, button=QtCore.Qt.LeftButton, mods=QtCore.Qt.NoModifier):
    from PySide6.QtTest import QTest
    QTest.mouseClick(w, button, mods, pt.toPoint())


def test_editor_click_adds_a_bar_on_the_grid_and_with_its_mirrors(app):
    m = two_storey()
    ed = _editor(app, m)
    try:
        cv = ed.canvas
        assert len(cv.pattern_bars) == 8 and cv.bars == []
        ed.add_btn.setChecked(True)
        ed.snap_align.setChecked(False)
        ed.snap_edges.setChecked(False)
        ed.mirror_2.setChecked(True)
        ed.mirror_3.setChecked(True)
        _click(cv, cv.to_px(0.061, 0.052))  # (grid 25 mm: 50, 50)
        got = sorted((round(b["y2"], 6), round(b["y3"], 6)) for b in cv.bars)
        assert got == [(-0.05, -0.05), (-0.05, 0.05), (0.05, -0.05), (0.05, 0.05)]
        assert ed.table.rowCount() == 4 and ed.table.item(0, 1).text() in ("50", "-50")
        assert "12 bars (4 placed by hand)" in ed.status.text()
        _click(cv, cv.to_px(0.0, 0.0), QtCore.Qt.RightButton)  # (right click: done adding)
        assert cv.mode == "select"
        pattern, free = ed.result_bars()
        assert pattern and len(free) == 4 and all(b.size == "" for b in free)  # ("" = the column's size)
    finally:
        ed.reject()


def test_editor_snaps_in_line_with_a_bar_and_to_the_ties(app):
    m = two_storey()
    ed = _editor(app, m)
    try:
        cv = ed.canvas
        ed.snap_grid.setChecked(False)
        s, _cx, _cy = cv._frame()
        face = max(b[1] for b in cv.pattern_bars)  # (y3 of the face bars on the right)
        y2, y3, guides = cv.snap(0.0123, face + 3.0 / s, cv.diam("DB20"))  # (3 px off: put in line)
        assert y3 == pytest.approx(face) and any(g[0] == "3" and g[2] == "align" for g in guides)
        ed.snap_align.setChecked(False)
        e2, e3 = cv.reach(cv.diam("DB16"))
        assert e3 == pytest.approx(0.2 - 0.04 - 0.009 - 0.008)
        ed.size.setCurrentIndex(ed.size.findData("DB16"))
        y2, y3, guides = cv.snap(0.0, e3 - 2.0 / s, cv.diam("DB16"))
        assert y3 == pytest.approx(e3) and any(g[2] == "edge" for g in guides)
        y2, y3, guides = cv.snap(0.0004, 0.07, cv.diam("DB16"))
        assert y2 == 0.0 and y3 == pytest.approx(0.07)  # (the axis; no grid: as given)
    finally:
        ed.reject()


def test_editor_coordinates_table_drag_align_space_delete_undo(app):
    m = two_storey()
    ed = _editor(app, m)
    try:
        cv = ed.canvas
        for y3 in ("-60", "10", "60"):
            ed.at3.setText(y3)
            ed.at2.setText("0")
            ed._add_at()
        assert [round(b["y3"], 6) for b in cv.bars] == [-0.06, 0.01, 0.06]
        ed.table.item(0, 2).setText("25")  # (2 of bar 1 typed: 25 mm)
        assert cv.bars[0]["y2"] == pytest.approx(0.025)
        cv.sel = {0, 1, 2}
        ed._align("2")
        assert {round(b["y2"], 6) for b in cv.bars} == {0.0}  # (mean 8.3 mm -> on the 25 mm grid: 0)
        ed.space_evenly()
        assert [round(b["y3"], 6) for b in cv.bars] == [-0.06, 0.0, 0.06]
        # drag bar 3 up by about 50 mm: all three go, snapped to the grid
        from PySide6.QtTest import QTest
        p0 = cv.to_px(0.0, 0.06).toPoint()
        p1 = cv.to_px(0.049, 0.06).toPoint()
        QTest.mousePress(cv, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, p0)
        cv.sel = {0, 1, 2}
        cv._drag["start"] = [dict(b) for b in cv.bars]
        QTest.mouseMove(cv, QtCore.QPoint(p0.x(), p0.y() - 2))
        QTest.mouseMove(cv, p1)
        QTest.mouseRelease(cv, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, p1)
        assert [round(b["y2"], 6) for b in cv.bars] == [0.05, 0.05, 0.05]
        cv.sel = {1}
        cv.keyPressEvent(QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_Down, QtCore.Qt.NoModifier))
        assert cv.bars[1]["y2"] == pytest.approx(0.025)
        cv.keyPressEvent(QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_Delete, QtCore.Qt.NoModifier))
        assert len(cv.bars) == 2
        ed.undo()
        assert len(cv.bars) == 3 and cv.bars[1]["y2"] == pytest.approx(0.025)
    finally:
        ed.reject()


def test_editor_make_face_bars_free_and_too_close_is_ringed(app):
    m = two_storey()
    ed = _editor(app, m)
    try:
        cv = ed.canvas
        ed.make_face_bars_free()
        assert not cv.pattern_on and not ed.pattern_on.isChecked() and len(cv.bars) == 8
        assert all(b["size"] == "DB20" for b in cv.bars)
        pattern, free = ed.result_bars()
        assert pattern is False and len(free) == 8 and ed.problems.text() == ""
        cv.sel = {0}
        cv.delete_selected()
        ed.at3.setText("0")
        ed.at2.setText("5")
        ed._add_at()
        ed.at3.setText("0")
        ed.at2.setText("-5")
        ed._add_at()
        assert {7, 8} <= cv.bad and "overlap" in ed.problems.text()
        cv.bars.clear()
        ed._refresh()
        with patch.object(QtWidgets.QMessageBox, "warning") as said:
            ed.accept()
        assert said.called and ed.result() != QtWidgets.QDialog.Accepted
    finally:
        ed.reject()


def test_editor_on_a_circular_column(app):
    from structstudio.model.properties import FrameSection
    m = two_storey()
    m.frame_sections["D60"] = FrameSection(name="D60", material=m.frame_sections["C40"].material, shape="Circular",
                                           t3=0.6)
    m.frames["C0"].section = "D60"
    _bars(m).bars_total = 8
    ed = _editor(app, m)
    try:
        cv = ed.canvas
        assert cv.shape == {"d": pytest.approx(0.6)} and len(cv.pattern_bars) == 8
        ed.at3.setText("0")
        ed.at2.setText("0")
        ed._add_at()
        assert "9 bars" in ed.status.text() and ed.problems.text() == ""
        ed.at3.setText("0")
        ed.at2.setText("280")
        ed._add_at()
        assert "beyond the ties" in ed.problems.text()
    finally:
        ed.reject()


# ------------------------------------------------------------------ the Column Rebar window
def _window(app, model):
    from structstudio.app.document import Document
    from structstudio.app.mainwindow import MainWindow
    w = MainWindow(Document(model))
    w.doc.ask_unlock = lambda: True
    app.processEvents()
    return w


def test_column_window_edit_bars_same_as_below_copy_up_and_ok(app):
    from structstudio.app.column_bar_editor import ColumnBarEditor
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    from structstudio.model.column_rebar import FreeBar
    w = _window(app, two_storey())
    try:
        d = ColumnRebarDialog(w.doc, ["C0", "U0"], w)
        lo, up = d.tab_of["C0"], d.tab_of["U0"]
        assert lo.free_text.text() == "none" and lo.edit_bars.text() == "Edit Bars..."

        def run(ed):
            ed.canvas.add_at(0.0, 0.0, "DB16")
            return 1
        with patch.object(ColumnBarEditor, "exec", run):
            lo.edit_bars.click()
        assert lo.free_text.text() == "1-DB16" and "C0" in d.edited
        r = d.column_value("C0")
        assert r.bar_count() == 9 and r.free_bars[0].size == "DB16"
        assert lo.total.text() == "9" and lo.view.free and "9 bars" not in up.free_text.text()
        up.same_below.click()
        assert d.column_value("U0").free_bars == [FreeBar(0.0, 0.0, "DB16")] and up.free_text.text() == "1-DB16"
        up.set_free(True, [])
        lo.copy_up.click()
        assert d.column_value("U0").free_bars == [FreeBar(0.0, 0.0, "DB16")]
        notes = [f"{it['text']} {it.get('clause') or ''}" for it in d._check_items()]
        assert any("bars by hand" in t and "25.7.2.3" in t for t in notes)
        d.accept()
        r0 = _bars(w.doc.model, "C0")
        assert r0.free_bars == [FreeBar(0.0, 0.0, "DB16")] and _bars(w.doc.model, "U0").bar_count() == 9
        assert w.doc.undo_name() == "Column Rebar"
        w.doc.undo()
        assert _bars(w.doc.model, "C0").free_bars == []
    finally:
        w.doc.dirty = False
        w.views.finalize()
        w.close()
        w.deleteLater()
        app.processEvents()


def test_the_labels_and_schedule_say_the_bars_by_hand(app):
    from structstudio.app import scene
    from structstudio.model.column_rebar import FreeBar
    m = two_storey()
    r = _bars(m)
    r.free_bars = [FreeBar(0.0, 0.0, "DB16")]
    assert scene.untagged_text(m, m.frames["C0"], r) == "8-DB20 + 1-DB16"
    from structstudio.model.column_rebar import column_rows
    assert any("8-DB20 + 1-DB16" in str(row) for row in column_rows(m))


# ------------------------------------------------------------------ ties drawn by hand (13 Dec 2026)
def test_hand_ties_are_kept_checked_and_drawn_in_3d():
    from structstudio.app.rebar_3d import model_bars
    from structstudio.model.column_rebar import FreeBar, FreeTie, _signature
    from structstudio.model.reinforcement import column_layout_problems, column_layout_text, column_unheld_bars
    m = two_storey()
    r = _bars(m)
    sec = m.frames["C0"].section
    r.free_bars = [FreeBar(0.06, 0.06, "DB16"), FreeBar(0.06, -0.06, "DB16"), FreeBar(-0.06, -0.06, "DB16"),
                   FreeBar(-0.06, 0.06, "DB16")]
    assert column_unheld_bars(m, r, sec) == [1, 2, 3, 4]
    plain = len(model_bars(m, ["C0"]).tie)
    r.free_ties = [FreeTie([0.06, 0.06, -0.06, -0.06], [0.06, -0.06, -0.06, 0.06], True),
                   FreeTie([0.06, -0.06], [0.06, 0.06], False)]
    assert column_layout_problems(m, r, sec) == [] and column_unheld_bars(m, r, sec) == []
    assert "1 tie round bars by hand, 1 cross tie by hand" in column_layout_text(r, False)
    ties3d = model_bars(m, ["C0"]).tie
    assert len(ties3d) > plain and (len(ties3d) - plain) % 2 == 0  # (two more at every tie station)
    r.free_ties.append(FreeTie([0.0, 0.1], [0.0, 0.0], False))
    assert any("tie 3 by hand - a corner at 3 = 0, 2 = 0 mm holds no bar" in p
               for p in column_layout_problems(m, r, sec))
    r.free_ties[-1] = FreeTie([0.06, 0.06], [0.06, -0.06], True)
    assert any("tie 3 by hand - 2 bars (3 or more needed)" in p for p in column_layout_problems(m, r, sec))
    r.free_ties.pop()
    back = _bars(Model.from_dict(m.to_dict()))
    assert back.free_ties == r.free_ties and _signature(back, False) == _signature(r, False)
    mm = _bars(m.convert_units("N-mm"))
    assert mm.free_ties[0].y2 == [pytest.approx(60.0), pytest.approx(60.0), pytest.approx(-60.0), pytest.approx(-60.0)]


def test_hoop_outline_wraps_the_bars_at_their_radius():
    from structstudio.app.reinforcement_views import hoop_outline
    pts = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    out = hoop_outline(pts, 0.1)
    xs, ys = [p[0] for p in out], [p[1] for p in out]
    assert min(xs) == pytest.approx(-0.1) and max(xs) == pytest.approx(1.1) and max(ys) == pytest.approx(1.1)
    assert all(min(math.hypot(x - a, y - b) for a, b in pts) >= 0.1 - 1e-9 for x, y in out)  # (never into a bar)
    back = hoop_outline(list(reversed(pts)), 0.1)  # (drawn the other way round: the same outline)
    assert min(p[0] for p in back) == pytest.approx(-0.1) and max(p[1] for p in back) == pytest.approx(1.1)


def test_a_tie_round_bars_has_its_two_hooks_at_the_first_bar_into_the_core():
    """135-degree hooks (ACI 318-19 25.3.2): each end goes on round the first bar and ends inside
    the tie, 'ext' long, at 45 degrees to the sides it leaves."""
    from structstudio.app.reinforcement_views import hoop_with_hooks
    pts = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    for order in (pts, [pts[0]] + list(reversed(pts[1:]))):
        out, n_close = hoop_with_hooks(order, 0.1, 0.3, arc=6)
        assert n_close == 8 and out[0] != out[-1]
        for end, nxt in ((out[0], out[1]), (out[-1], out[-2])):
            assert 0.0 < end[0] < 1.0 and 0.0 < end[1] < 1.0  # (inside the tie)
            assert math.hypot(end[0] - nxt[0], end[1] - nxt[1]) == pytest.approx(0.3)
            assert abs(end[0] - nxt[0]) == pytest.approx(abs(end[1] - nxt[1]))  # (45 degrees)
            assert math.hypot(nxt[0], nxt[1]) == pytest.approx(0.1)  # (leaves the first bar's bend)
        assert all(min(math.hypot(x - a, y - b) for a, b in pts) >= 0.1 - 1e-9 for x, y in out[1:-1])
    # the first bar at a corner turning in: closed, no hooks
    dent = [(0.5, 0.5), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0)]
    out, n_close = hoop_with_hooks(dent, 0.05, 0.3)
    assert n_close == 0 and out[0] == out[-1]


def test_3d_hand_tie_round_bars_is_hooked_and_its_closing_end_lifted():
    from structstudio.app.rebar_3d import _sizes, hand_tie_lines, hooks_of
    from structstudio.model.column_rebar import FreeBar, FreeTie
    m = two_storey()
    r = _bars(m)
    r.free_bars = [FreeBar(0.06, 0.06, "DB16"), FreeBar(0.06, -0.06, "DB16"), FreeBar(-0.06, -0.06, "DB16"),
                   FreeBar(-0.06, 0.06, "DB16")]
    r.free_ties = [FreeTie([0.06, 0.06, -0.06, -0.06], [0.06, -0.06, -0.06, 0.06], True),
                   FreeTie([0.06, -0.06], [0.06, 0.06], False)]
    td = _sizes(m)["RB9"]
    hk = hooks_of(m, "RB9", td)
    (ring, n_close), (leg, n0) = hand_tie_lines(m, r, m.frame_sections["C40"], td, hk)
    assert n_close > 0 and n0 == 0
    for end, nxt in ((ring[0], ring[1]), (ring[-1], ring[-2])):
        assert abs(end[0]) < 0.06 and abs(end[1]) < 0.06  # (the hooks end inside the four bars)
        assert math.hypot(*(end - nxt)) == pytest.approx(hk["ext135"])
    rr = 0.016 / 2 + td / 2
    assert max(abs(ring[1:-1]).max(axis=0)) == pytest.approx(0.06 + rr)


def test_a_bar_by_hand_of_a_larger_size_governs_the_lap():
    """One lap length for the joint: DB20 laps 1.156 m here; a DB32 placed by hand (no bar in line
    above, so taken with the DB20 there) needs the greater of ld DB32 = 1.423 m and the lap of
    DB20 (ACI 318-19 25.5.2.2) - before 13 Dec the joint kept the DB20 lap.  Changed on purpose,
    14 Dec 2026 (owner): it was the DB32's own class B lap, 1.850 m."""
    from structstudio.model.column_rebar import FreeBar, column_splice
    from structstudio.model.reinforcement import set_lengths
    m = two_storey()
    base = column_splice(m, "C0", "U0")
    assert base["kind"] == "lap" and base["length"] == pytest.approx(1.1561, abs=1e-4)
    _bars(m).free_bars = [FreeBar(0.0, 0.0, "DB16")]  # (a smaller bar: its lap is shorter - nothing changes)
    assert column_splice(m, "C0", "U0")["length"] == pytest.approx(base["length"])
    _bars(m).free_bars = [FreeBar(0.0, 0.0, "DB32")]
    sp = column_splice(m, "C0", "U0")
    rows = {x["size"]: x["bottom"] for x in set_lengths(m, "Column", _bars(m), ["C40"])}
    assert sp["length"] == pytest.approx(max(rows["DB32"]["ld"], rows["DB20"]["lap"]))
    assert sp["length"] == pytest.approx(400 * 0.032 / (1.7 * math.sqrt(28)), rel=1e-9)  # (f'c 28, fy 400)
    assert sp["length"] < rows["DB32"]["lap"]
    assert sp["rule"] == "ld of DB32 governs (ACI 318-19 25.5.2.2)" and sp["governs"] == "C0"
    _bars(m).free_bars = [FreeBar(0.0, 0.0, "No14")]  # (may not be lapped: 25.5.1.1)
    sp = column_splice(m, "C0", "U0")
    assert sp["kind"] == "mechanical" and "No14: ACI 318-19 25.5.1.1" in sp["rule"]


def test_editor_draw_ties_by_drag_and_by_clicks(app):
    from PySide6.QtTest import QTest
    m = two_storey()
    ed = _editor(app, m)
    try:
        cv = ed.canvas
        for y3, y2 in (("60", "60"), ("-60", "60"), ("-60", "-60"), ("60", "-60")):
            ed.at3.setText(y3)
            ed.at2.setText(y2)
            ed._add_at()
        ed.tie_btn.setChecked(True)
        assert cv.mode == "tie"
        # a cross tie: drag from bar 1 to bar 4
        a, b = cv.to_px(0.06, 0.06).toPoint(), cv.to_px(-0.06, 0.06).toPoint()
        QTest.mousePress(cv, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, a)
        QTest.mouseMove(cv, b)
        QTest.mouseRelease(cv, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, b)
        assert cv.ties == [{"refs": [("f", 0), ("f", 3)], "closed": False}]
        # a tie round the four: click them, then the first again
        for y2, y3 in ((0.06, 0.06), (0.06, -0.06), (-0.06, -0.06), (-0.06, 0.06), (0.06, 0.06)):
            _click(cv, cv.to_px(y2, y3))
        assert cv.ties[1] == {"refs": [("f", 0), ("f", 1), ("f", 2), ("f", 3)], "closed": True}
        assert "2 ties by hand" in ed.status.text() and "not at a tie" not in ed.status.text()
        # a tie of two ended by Enter: a cross tie; one bar and Esc: nothing
        _click(cv, cv.to_px(0.06, -0.06))
        _click(cv, cv.to_px(-0.06, -0.06))
        cv.keyPressEvent(QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_Return, QtCore.Qt.NoModifier))
        assert len(cv.ties) == 3 and cv.ties[2]["closed"] is False
        _click(cv, cv.to_px(0.06, -0.06))
        cv.keyPressEvent(QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_Escape, QtCore.Qt.NoModifier))
        assert len(cv.ties) == 3 and cv.drawing is None and ed.isVisible()  # (Esc did not close the window)
        ties = ed.result_ties()
        assert [t.closed for t in ties] == [False, True, False]
        assert ties[0].y2 == [0.06, -0.06] and ties[0].y3 == [0.06, 0.06]
        # deleting bar 1 takes the ties round it; undo brings them back
        ed.sel_btn.setChecked(True)
        _click(cv, cv.to_px(0.06, 0.06))  # (bar 1 picked: the tie picked before is let go)
        assert cv.sel == {0} and cv.tie_sel == set()
        cv.delete_selected()
        assert len(cv.bars) == 3 and cv.ties == [{"refs": [("f", 0), ("f", 1)], "closed": False}]
        ed.undo()
        assert len(cv.ties) == 3
        # a tie picked by a click on it and deleted
        cv.sel = set()
        mid = cv.to_px(0.0, 0.06 + 0.008 + 0.0045)  # (on the leg beside bars 1 and 4)
        _click(cv, mid)
        assert cv.tie_sel and cv.sel == set()
        cv.delete_selected()
        assert len(cv.ties) == 2
    finally:
        ed.reject()


def test_editor_ties_on_face_bars_follow_them_when_made_free(app):
    m = two_storey()
    ed = _editor(app, m)
    try:
        cv = ed.canvas
        ed.at3.setText("0")
        ed.at2.setText("0")
        ed._add_at()
        cv.ties = [{"refs": [("p", 0), ("f", 0)], "closed": False}]
        p0 = cv.pattern_bars[0]
        ed.make_face_bars_free()
        assert cv.ties == [{"refs": [("f", 0), ("f", 8)], "closed": False}]
        t = ed.result_ties()[0]
        assert (t.y2[0], t.y3[0]) == (pytest.approx(p0[0]), pytest.approx(p0[1]))
    finally:
        ed.reject()


def test_column_window_keeps_hand_ties_through_edit_same_as_below_and_ok(app):
    from structstudio.app.column_bar_editor import ColumnBarEditor
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    w = _window(app, two_storey())
    try:
        d = ColumnRebarDialog(w.doc, ["C0", "U0"], w)
        lo, up = d.tab_of["C0"], d.tab_of["U0"]

        def run(ed):
            cv = ed.canvas
            cv.add_at(0.0, 0.0, "DB16")
            cv.ties = [{"refs": [("p", 0), ("f", 0)], "closed": False}]
            return 1
        with patch.object(ColumnBarEditor, "exec", run):
            lo.edit_bars.click()
        assert lo.free_text.text() == "1-DB16, 1 tie" and len(lo.view.hand_ties) == 1
        up.same_below.click()
        assert len(d.column_value("U0").free_ties) == 1
        d.accept()
        assert len(_bars(w.doc.model, "C0").free_ties) == 1 and len(_bars(w.doc.model, "U0").free_ties) == 1
    finally:
        w.doc.dirty = False
        w.views.finalize()
        w.close()
        w.deleteLater()
        app.processEvents()
