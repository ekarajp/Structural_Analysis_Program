"""Inspect both sides of a column joint without changing which storeys are edited."""
import os
from pathlib import Path

import numpy as np
import pytest

from structstudio.app.rebar_3d import column_bars, column_joint, joint_marks, model_bars
from structstudio.model import FrameSection, Model
from structstudio.model.column_rebar import FreeBar, column_splice


def _columns():
    sample = Path(__file__).parents[1] / "data/fix60/detail/input-two-storey.ssj.json"
    m = Model.from_json(str(sample))
    m.design.concrete_frame.seismic = False
    m.add_frame_section(FrameSection.rectangular("C650", "C28", .65, .65))
    for f in (m.frames["C0"], m.frames["U0"]):
        f.section = "C650"
        r = f.rebar
        r.bar_size, r.bars_2, r.bars_3, r.tie_legs_2, r.tie_legs_3 = "No14", 3, 3, 2, 2
    return m


@pytest.mark.parametrize("unit", ["kN m", "N mm", "kip in"])
@pytest.mark.parametrize("nl,nu,offset,counts", [
    (2, 3, 0., (4, 0, 4)), (3, 2, 0., (4, 4, 0)), (3, 3, .001, (0, 8, 8)),
    (3, 3, 0., (8, 0, 0))])
def test_marks_are_not_extra_sleeves_or_reinforcement(unit, nl, nu, offset, counts):
    m = _columns()
    for frame, n in (("C0", nl), ("U0", nu)):
        r = m.frames[frame].rebar
        r.bars_2 = r.bars_3 = n
    m.frames["U0"].rebar.cover += offset
    m = m.convert_units(unit)
    L = m.units.factor("length")
    bars = model_bars(m, ["C0", "U0"])
    n, below, above = counts
    assert len(bars.splice) == n
    assert len(bars.unmatched) == below + above
    assert bars.count() == len(bars.long) + len(bars.tie)
    assert len(bars.long) == 2 * n + below + above
    for owner, end, amount in (("C0", -1, below), ("U0", 0, above)):
        points = [p for p, _, frame in bars.unmatched if frame == owner]
        assert len(points) == amount
        for p in points:
            assert min(np.linalg.norm(p - run[end]) * L for run, _, f, _ in bars.long if f == owner) < 1e-10
            assert all(np.linalg.norm(p - run.mean(axis=0)) * L > 1e-5 for run, *_ in bars.splice)
        selected = model_bars(m, [owner])
        assert len(selected.unmatched) == amount


def test_never_invent_four_corners_for_an_invalid_face_count():
    m = _columns()
    r = m.frames["C0"].rebar
    r.bars_3 = 1
    r.free_bars = [FreeBar(0., .05, "No14")]
    assert column_bars(m, r, m.frame_sections["C650"]) == [(0., .05, "No14")]
    b = model_bars(m, ["C0", "U0"])
    assert len([x for x in b.long if x[2] == "C0"]) == 1
    assert not b.splice


def test_different_bar_diameters_need_a_specified_transition_and_no_green_mark():
    m = _columns()
    for f, size in (("C0", "No14"), ("U0", "DB20")):
        r = m.frames[f].rebar
        r.pattern = False
        r.free_bars = [FreeBar(.05, -.06, "No14"), FreeBar(-.05, .06, size)]
    j = column_joint(m, "C0", "U0")
    assert j["pairs"] == [(0, 0)]
    assert j["size_conflicts"] == [(1, 1)]
    sp = column_splice(m, "C0", "U0")
    assert sp["matched"] == 1 and sp["problems"]
    bars = model_bars(m, ["C0", "U0"])
    assert len(bars.splice) == 1 and len(bars.unmatched) == 2
    marks = joint_marks(m, "C0", "U0")
    assert len(marks["in_line"]) == len(marks["lower_alone"]) == len(marks["upper_alone"]) == 1


def test_screen_for_an_unresolved_joint_never_draws_green_partners():
    m = _columns()
    for f, size in (("C0", "MISSING"), ("U0", "No14")):
        r = m.frames[f].rebar
        r.pattern = False
        r.free_bars = [FreeBar(0., .1, size), FreeBar(0., -.1, "No14")]
    b = model_bars(m, ["C0", "U0"])
    assert not b.splice
    marks = joint_marks(m, "C0", "U0")
    assert not len(marks["in_line"])
    assert len(marks["lower_alone"]) == len(marks["upper_alone"]) == 2
    assert "unresolved" in marks["text"].lower()


def test_lap_of_different_sizes_shows_shared_nominal_axis():
    m = _columns()
    for f, size in (("C0", "DB20"), ("U0", "DB16")):
        r = m.frames[f].rebar
        r.pattern = False
        r.free_bars = [FreeBar(.05, -.06, size)]
    assert column_splice(m, "C0", "U0")["kind"] == "lap"
    j = column_joint(m, "C0", "U0")
    assert j["pairs"] == [(0, 0)] and not j["size_conflicts"]
    assert not model_bars(m, ["C0", "U0"]).unmatched


@pytest.fixture
def form(monkeypatch):
    if not os.environ.get("DISPLAY") and not os.environ.get("QT_QPA_PLATFORM"):
        monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    W = pytest.importorskip("PySide6.QtWidgets")
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    from structstudio.app.document import Document

    app = W.QApplication.instance() or W.QApplication([])
    m = _columns()
    m.frames["C0"].rebar.bars_2 = m.frames["C0"].rebar.bars_3 = 2
    dialog = ColumnRebarDialog(Document(m), ["C0"])
    dialog.redraw()
    try:
        yield dialog
    finally:
        dialog.reject()
        dialog.deleteLater()
        app.processEvents()


def test_inspecting_an_unselected_storey_does_not_apply_other_storey_edits(form):
    form.cover_own.setChecked(True)
    form.cover.set_model_value(.055)
    before = form.column_value("U0").cover
    t = form.tab_of["U0"]
    t.joint.click()
    assert "U0" not in form.edited and form.column_value("U0").cover == before
    assert t.joint.isChecked() and form._marked == ("C0", "U0")
    t.joint.click()
    assert not form.edited and not form._marked
    assert form.joint_details.isHidden()


def test_row_review_and_button_use_same_joint_and_follow_real_positions(form):
    t = form.tab_of["U0"]
    row = form.checks.table.topLevelItem(form.checks.items.index(form.joint_items()[0]))
    form.checks.table.itemClicked.emit(row, 1)
    assert t.joint.isChecked() and not form.edited
    assert not form.joint_details.isHidden()
    text = form.joint_details.toPlainText()
    assert "SD40" in text and "C28" in text and "4" in text
    assert "C0" in text and "U0" in text
    for n, total in (("C0", 4), ("U0", 8)):
        view = form.tab_of[n].view
        assert len(view.marks) == total
        assert sorted((a, b) for a, b, _ in view.marks) == sorted(view.pattern_xy)
    t.joint.click()
    assert not t.view.marks and not form.tab_of["C0"].view.marks
    assert form.joint_details.isHidden()


def test_review_shows_current_lap_lengths_materials_and_room(form):
    for n in ("C0", "U0"):
        combo = form.tab_of[n].bar_size
        combo.setCurrentIndex(combo.findData("DB20"))
        assert combo.currentData() == "DB20"
    form.redraw()
    t = form.tab_of["U0"]
    t.joint.click()
    text = form.joint_details.toPlainText()
    assert "room" in text.lower() and "before rounding" in text
    assert "C0" in text and "U0" in text and "SD40" in text
    assert "DB20" in text and "No14" not in text


def test_joint_warning_marker_coordinates_and_ownership():
    pytest.importorskip("vtk")
    pytest.importorskip("PySide6")
    from structstudio.app.rebar_3d_view import _end_markers
    m = _columns()
    m.frames["U0"].rebar.cover += .001
    m = m.convert_units("N mm")
    b = model_bars(m, ["C0", "U0"])
    mark = _end_markers(b.unmatched, m.units.factor("length"))
    cloud = mark.GetMapper().GetInput()
    assert _end_markers([], 1.) is None
    assert not mark.GetPickable() and cloud.GetNumberOfPoints() == 16
    for i, (point, _, _) in enumerate(b.unmatched):
        np.testing.assert_allclose(point, cloud.GetPoint(i), rtol=0., atol=1e-9)
    assert cloud.GetPointData().GetScalars().GetRange()[0] > 40.


def test_inspection_does_not_mark_the_committed_cage_after_changing_the_preview(form):
    from types import SimpleNamespace
    from PySide6 import QtWidgets as W
    calls = []
    parent = W.QWidget()
    parent._rebar_3d = SimpleNamespace(mark_joint=lambda *args: calls.append(args))
    form.setParent(parent)
    try:
        tab = form.tab_of["U0"]
        tab.joint.click()
        assert calls[-1] == ("C0", "U0")
        tab.bars_2.setValue(2)
        assert calls[-1] == (None, None) and "Preview only" in form.joint_details.toPlainText()
        tab.bars_2.setValue(3)
        assert calls[-1] == ("C0", "U0") and "Preview only" not in form.joint_details.toPlainText()
    finally:
        form.setParent(None)
        parent.deleteLater()


def test_same_diameter_under_a_different_name_is_not_a_transition():
    import copy
    m = _columns()
    r = copy.deepcopy(m.rebar_sizes["No14"])
    r.name = "Other"
    m.rebar_sizes[r.name] = r
    m.frames["U0"].rebar.bar_size = r.name
    j = column_joint(m, "C0", "U0")
    assert len(j["pairs"]) == 8 and not j["size_conflicts"]
    assert len(model_bars(m, ["C0", "U0"]).splice) == 8
