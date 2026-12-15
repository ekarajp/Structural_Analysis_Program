"""(2026-12-15) Bars placed by hand in a beam: a whole bar dragged along the beam (Ctrl: a copy),
bars copied in the section (Ctrl + drag, or Copy / Paste) with their size, length and ends; the
corner bars on or off (off: the sections' 1st layers without them; Make Corner Bars Free: the 4 as
bars by hand)."""
import os
import sys

import pytest
from PySide6 import QtCore, QtTest, QtWidgets

sys.path.insert(0, os.path.dirname(__file__))
from test_beam_hand_bars import _doc, _two  # noqa: E402
from test_beam_rebar import _bars, _span  # noqa: E402

from structstudio.model.beam_rebar import (BeamBar, add_corners, corner_hold_problems, drop_corners,  # noqa: E402
                                           read_span, span_problems)


@pytest.fixture(scope="module")
def app():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _editor(app, bars, zone=None):
    from structstudio.app.beam_rebar_dialog import BeamRebarDialog
    from structstudio.app.beam_bar_editor import BeamBarEditor
    doc = _doc(bars)
    d = BeamRebarDialog(doc, ["B0"])
    t = d._tab(_span(doc.model, "B0"))
    ed = BeamBarEditor(d, t.span, zone)
    ed.resize(1100, 760)
    ed.show()
    app.processEvents()
    return doc, d, t, ed


# ----------------------------------------------------------------------------- the model
def test_corner_bars_out_and_back():
    r = _bars()  # (each section: 2-DB16 top and bottom - the corners)
    from structstudio.model.reinforcement import BarLayer
    r.zones["mid"].bottom = BarLayer.of((2, "DB16"), (1, "DB20"))
    drop_corners(r)
    assert not r.corners and r.zones["mid"].bottom.text() == "1-DB20" and r.zones["start"].top.total() == 0
    add_corners(r, "DB16", "DB16")
    assert r.corners and r.zones["mid"].bottom.text() == "2-DB16 + 1-DB20"
    assert r.zones["start"].top.text() == "2-DB16"


def test_off_the_stirrup_corners_need_bars():
    m = _two([])
    sp = _span(m, "B0")
    r = read_span(m, sp)
    drop_corners(r)
    probs = corner_hold_problems(m, sp, r)
    assert len(probs) == 3 and all("top left, top right, bottom left, bottom right corners" in p for p in probs)
    # the corners by hand: a DB16's centre in a corner is 300 - 30 - 9 - 8 = 253 mm up / down and
    # 150 - 47 = 103 mm across from the centre
    r.hand_bars = [BeamBar(y2, y3, "DB16", start=-3.0, end=3.0) for y2 in (0.253, -0.253) for y3 in (0.103, -0.103)]
    assert corner_hold_problems(m, sp, r) == []
    r.hand_bars[0].y3 = 0.098  # (5 mm in: not in its corner)
    probs = corner_hold_problems(m, sp, r)
    assert probs and all("top right corner (corner bars off)" in p for p in probs)
    from structstudio.model.beam_rebar import write_span
    write_span(m, sp, r)
    assert [p[1] for p in span_problems(m)].count("REBAR_STIRRUP_CORNER") == 3


# ----------------------------------------------------------------------------- the window
def test_a_whole_bar_dragged_along_and_copied(app):
    _doc_, d, t, ed = _editor(app, [BeamBar(0.15, 0.0, "DB20", start=-2.0, end=1.0, end_hook="90")])
    strip = ed.strip
    y = int(strip.Y(0.15))
    xa = int(strip.X(2.0))  # (on the bar: 1.0 to 4.0)
    x0 = int(strip.X(1.0))
    # dragged by 1.0 m along: its ends from 1.0 / 4.0 to 2.0 / 5.0 (the grid 50 mm, the snaps near)
    QtTest.QTest.mousePress(strip, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, QtCore.QPoint(xa, y))
    target = xa + int(round(strip.X(2.0) - x0))
    for x in range(xa, target + 1, 8):
        QtTest.QTest.mouseMove(strip, QtCore.QPoint(x, y))
    QtTest.QTest.mouseMove(strip, QtCore.QPoint(target, y))
    QtTest.QTest.mouseRelease(strip, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, QtCore.QPoint(target, y))
    b = ed.bars[0]
    assert (b.start, b.end) == pytest.approx((-1.0, 2.0), abs=0.051) and b.end_hook == "90"
    assert len(ed.bars) == 1
    # Ctrl: a copy, the first where it was
    start = (b.start, b.end)
    xa = int(strip.X(3.0 + start[0] + 0.5))
    QtTest.QTest.mousePress(strip, QtCore.Qt.LeftButton, QtCore.Qt.ControlModifier, QtCore.QPoint(xa, y))
    QtTest.QTest.mouseMove(strip, QtCore.QPoint(xa - 40, y))
    QtTest.QTest.mouseRelease(strip, QtCore.Qt.LeftButton, QtCore.Qt.ControlModifier, QtCore.QPoint(xa - 40, y))
    assert len(ed.bars) == 2 and (ed.bars[0].start, ed.bars[0].end) == pytest.approx(start)
    assert ed.bars[1].size == "DB20" and ed.bars[1].end_hook == "90" and ed.bars[1].start < start[0]
    ed.undo()
    assert len(ed.bars) == 1
    ed.reject()
    d.reject()


def test_copied_in_the_section(app):
    _doc_, d, t, ed = _editor(app, [BeamBar(0.15, 0.0, "DB20", start=-2.0, end=1.0, start_hook="180",
                                            start_dir="up")])
    ed._pick(0)
    cv = ed.canvas
    assert cv.bars and cv.sel == {0}
    p0 = cv.to_px(0.15, 0.0)
    p1 = cv.to_px(0.15, 0.05)  # (50 mm across)
    QtTest.QTest.mousePress(cv, QtCore.Qt.LeftButton, QtCore.Qt.ControlModifier, p0.toPoint())
    QtTest.QTest.mouseMove(cv, ((p0 + p1) / 2).toPoint())
    QtTest.QTest.mouseMove(cv, p1.toPoint())
    QtTest.QTest.mouseRelease(cv, QtCore.Qt.LeftButton, QtCore.Qt.ControlModifier, p1.toPoint())
    assert len(ed.bars) == 2
    c = ed.bars[1]
    assert (c.y2, c.y3) == pytest.approx((0.15, 0.05), abs=1e-6)  # (on the 25 mm grid)
    assert (c.size, c.start, c.end, c.start_hook, c.start_dir) == ("DB20", -2.0, 1.0, "180", "up")
    # Copy, Paste and a click: the copy there, with its length and ends
    ed._selected = {0}
    ed.copy_bars_btn.click()
    ed.paste_btn.click()
    assert cv.paste is not None
    app.processEvents()  # (the window laid out after the status line changed: the section where it is now)
    p2 = cv.to_px(-0.15, -0.05)

    QtTest.QTest.mouseMove(cv, p2.toPoint())
    QtTest.QTest.mouseClick(cv, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, p2.toPoint())
    assert cv.paste is None and len(ed.bars) == 3
    c = ed.bars[2]
    assert (c.y2, c.y3) == pytest.approx((-0.15, -0.05), abs=1e-6)
    assert (c.start, c.end, c.start_hook) == (-2.0, 1.0, "180")
    # Esc: no paste
    ed.paste_btn.click()
    QtTest.QTest.keyClick(cv, QtCore.Qt.Key_Escape)
    assert cv.paste is None and len(ed.bars) == 3
    ed.reject()
    d.reject()


def test_corner_bars_off_and_made_free(app):
    doc, d, t, ed = _editor(app, [])
    ed.corners_box.setChecked(False)
    assert not ed.corners_on and len(ed.canvas.pattern_bars) == 0  # (the section at midspan: corners only)
    assert "no bar in the stirrup's" in ed.problems.text()
    ed.corners_box.setChecked(True)
    ed.make_corner_bars_free()
    assert not ed.corners_on and len(ed.bars) == 4 and ed.problems.text() == ""
    tops = [b for b in ed.bars if b.y2 > 0]
    assert [(round(b.y2, 6), round(abs(b.y3), 6)) for b in ed.bars] == [(0.253, 0.103)] * 2 + [(-0.253, 0.103)] * 2
    # the start of the line: into the column (0.4 wide) less the cover - 0.17 m past its centre,
    # hooked (top down, bottom up); the end goes on into B6 (no hook)
    assert all((b.start, b.end) == pytest.approx((-3.17, 3.0)) for b in ed.bars)
    assert {(b.start_hook, b.start_dir) for b in tops} == {("90", "down")}
    assert all(b.end_hook == "" for b in ed.bars)
    ed.accept()
    d._edit_hand  # (as the window does with the result)
    d.hand[t.span.key()] = ed.result_bars()
    d._set_corners(t, ed.result_corners(), ed._corner_sizes)
    assert not t.panels["mid"].top_stack.rows[0].count.isEnabled() is False
    d.accept()
    r = read_span(doc.model, _span(doc.model, "B0"))
    assert not r.corners and len(r.hand_bars) == 4 and r.zones["mid"].top.total() == 0
    assert not [p for p in span_problems(doc.model) if p[1] in ("REBAR_STIRRUP_CORNER", "REBAR_HAND_BAR")]
    assert doc.undo() and read_span(doc.model, _span(doc.model, "B0")).corners
