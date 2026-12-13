"""Nominal bar axes at a joint, independent of a field installation tolerance."""
from pathlib import Path
import warnings

import numpy as np
import pytest

from structstudio.app.rebar_3d import column_joint, model_bars
from structstudio.model import FrameSection, Model
from structstudio.model.checks import geometry_issues
from structstudio.model.column_rebar import FreeBar, column_splice, splice_details, splice_detail_lines

SAMPLE = Path(__file__).parents[1] / "data/fix60/detail/input-two-storey.ssj.json"


def _pair():
    m = Model.from_json(str(SAMPLE))
    m.design.concrete_frame.seismic = False
    m.add_frame_section(FrameSection.rectangular("C650", "C28", .65, .65))
    for n in ("C0", "U0"):
        m.frames[n].section = "C650"
        r = m.frames[n].rebar
        r.bar_size, r.bars_2, r.bars_3, r.tie_legs_2, r.tie_legs_3 = "No14", 3, 3, 2, 2
    return m


def _confirm(m, count):
    j = column_joint(m, "C0", "U0")
    sp = column_splice(m, "C0", "U0")
    view = model_bars(m, ["C0", "U0"])
    assert len(view.splice) == len(j["pairs"]) == sp["matched"] == count
    assert len(j["lower_only"]) == len(j["lower"]) - count
    assert len(j["upper_only"]) == len(j["upper"]) - count
    assert len({i for i, _ in j["pairs"]}) == len({k for _, k in j["pairs"]}) == count
    L = m.units.factor("length")
    for line, _, key, _ in view.splice:
        centre = line.mean(axis=0) * L
        assert key == "C0"
        for side in ("lower", "upper"):
            assert min(np.linalg.norm(centre - p) for p in j[side]) < 1e-9
    if not count:
        assert sp["problems"]
        assert any(x.code == "REBAR_COLUMN_SPLICE" for x in geometry_issues(m))
    return sp


@pytest.mark.parametrize("unit", ["kN m", "N mm", "kip in"])
@pytest.mark.parametrize("mm", [0., .0001, 1., 4.999, 5., 5.001])
def test_rb07_only_real_bar_lines_get_a_symbol(mm, unit):
    m = _pair()
    f = m.frames["U0"]
    f.joint_offset_i = f.joint_offset_j = (mm / 1000., 0., 0.)
    sp = _confirm(m.convert_units(unit), 0 if mm else 8)
    if mm:
        assert any("mm" in problem and "sleeve" in problem for problem in sp["problems"])
    else:
        assert not sp["problems"]


@pytest.mark.parametrize("angle,expected", [(90., 8), (180., 8), (179.9, 0)])
def test_cd02_rotation_and_large_site_coordinates(angle, expected):
    m = _pair()
    for point in m.points.values():
        point.x += 812345.67
        point.y -= 1234567.8
    m.frames["U0"].angle = angle
    _confirm(m, expected)


def test_cd02_a_vertical_gap_is_not_a_joint():
    m = _pair()
    m.frames["U0"].joint_offset_i = (0., 0., .01)
    _confirm(m, 0)


def test_cd02_axes_meeting_at_an_angle_are_not_a_straight_sleeve():
    m = _pair()
    for key in ("C0", "U0"):
        r = m.frames[key].rebar
        r.pattern = False
        r.free_bars = [FreeBar(0., 0., "No14")]
    m.frames["U0"].joint_offset_j = (.05, 0., 0.)
    sp = _confirm(m, 0)
    assert any("direction" in p for p in sp["problems"])


def test_cd02_duplicate_centre_lines_are_ambiguous():
    m = _pair()
    for name, n in (("C0", 2), ("U0", 1)):
        r = m.frames[name].rebar
        r.pattern = False
        r.free_bars = [FreeBar(0., 0., "No14") for _ in range(n)]
    assert any("ambiguous" in p for p in _confirm(m, 0)["problems"])


def test_cd02_empty_or_undefined_bars_cannot_create_sleeves():
    m = _pair()
    for name in ("C0", "U0"):
        m.frames[name].rebar.pattern = False
    _confirm(m, 0)
    m.frames["C0"].rebar.free_bars = [FreeBar(0., 0., "No14")]
    m.frames["U0"].rebar.free_bars = [FreeBar(0., 0., "MISSING")]
    _confirm(m, 0)


def test_cd02_incomplete_geometry_cannot_fall_back_to_every_sleeve(monkeypatch):
    from structstudio.app import rebar_3d
    monkeypatch.setattr(rebar_3d, "column_joint", lambda *a, **kw: None)
    m = _pair()
    assert not model_bars(m, ["C0", "U0"]).splice
    assert column_splice(m, "C0", "U0")["problems"]


def test_obs_lap_retains_lengths_and_identifies_shared_nominal_axes():
    m = Model.from_json(str(SAMPLE))
    sp = splice_details(m, "C0", "U0")
    assert sp["kind"] == "lap"
    assert sp["exact"] * 1000 == pytest.approx(1156.127, abs=1e-3)
    assert len(sp["in_line"]) == 8
    assert any("schematic" in s and "8" in s and "clearance" in s for s in splice_detail_lines(sp))
    b = model_bars(m, ["C0", "U0"])
    assert b.joints[("C0", "U0")]["kind"] == "lap"


def test_vtk_bar_lines_keep_connectivity_radii_and_pick_ids():
    pytest.importorskip("vtk")
    pytest.importorskip("PySide6")
    from structstudio.app.rebar_3d_view import _tubes
    from vtkmodules.util.numpy_support import vtk_to_numpy
    a = np.array([[0., 0., 0.], [0., 0., 1.], [0., 1., 1.]])
    b = np.array([[2., 0., 0.], [2., 0., 1.]])
    polys = [(a, .02), (a[:1], .01), (b, .04)]
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        lines = _tubes(polys, [11, 13, 17], .001, tubes=False)
        tubes = _tubes(polys, [11, 13, 17], .001)
    assert lines.GetNumberOfLines() == 2
    assert [lines.GetCell(i).GetNumberOfPoints() for i in range(2)] == [3, 2]
    assert lines.GetCell(1).GetPointId(0) == 3
    assert list(vtk_to_numpy(lines.GetPointData().GetScalars())) == [10, 10, 10, 20, 20]
    for polydata in (lines, tubes):
        assert set(vtk_to_numpy(polydata.GetCellData().GetArray("bar"))) == {11, 17}


def test_cd02_pattern_off_checks_actual_manual_bar_sizes():
    m = _pair()
    for n in ("C0", "U0"):
        r = m.frames[n].rebar
        r.pattern = False
        r.bar_size = "DB20"  # inactive pattern
        r.free_bars = [FreeBar(.05, -.06, "No14"), FreeBar(-.05, .06, "No14")]
    sp = _confirm(m, 2)
    assert sp["kind"] == "mechanical" and sp["sizes"] == ("No14", "No14")
    d = splice_details(m, "C0", "U0")
    assert [row["size"] for row in d["materials"]] == ["No14", "No14"]
    for n in ("C0", "U0"):
        r = m.frames[n].rebar
        r.bar_size = "No14"
        for b in r.free_bars:
            b.size = "DB20"
    sp = column_splice(m, "C0", "U0")
    assert sp["kind"] == "lap" and sp["sizes"] == ("DB20", "DB20")
    assert sp["length"] * 1000 == pytest.approx(1156.127, abs=1e-3)
    assert not model_bars(m, ["C0", "U0"]).splice


@pytest.mark.parametrize("unit", ["kN m", "N mm", "kip in"])
def test_cd02_parallel_inclined_columns_have_aligned_nominal_ends(unit):
    m = _pair()
    m.frames["C0"].joint_offset_i = (-.05, -.08, 0.)
    m.frames["U0"].joint_offset_j = (.05, .08, 0.)
    sp = _confirm(m.convert_units(unit), 8)
    assert not sp["problems"]
    assert any("Inclined" in n and "orientation" in n for n in sp["notes"])


def test_cd02_hand_placed_cages_match_only_unique_known_bar_axes():
    m = _pair()
    for n in ("C0", "U0"):
        r = m.frames[n].rebar
        r.pattern = False
        r.bar_size = "NO_PATTERN"
        r.free_bars = [FreeBar(.05, -.06, "No14"), FreeBar(-.05, .06, "No14")]
    _confirm(m, 2)
    m.frames["U0"].rebar.free_bars[0] = FreeBar(.051, -.06, "No14")
    sp = _confirm(m, 1)
    from structstudio.app.rebar_3d import joint_marks
    from structstudio.model.column_rebar import splice_text
    marks = joint_marks(m, "C0", "U0")
    assert marks["size"] == m.rebar_sizes["No14"].diameter
    assert "1 bar in line" in marks["text"] and "1 bar in line" in splice_text(sp)
    assert sp["lower_only"] == sp["upper_only"] == 1 and sp["problems"]
    m.frames["U0"].rebar.free_bars[0] = FreeBar(.05, -.06, "MISSING")
    sp = column_splice(m, "C0", "U0")
    assert sp["kind"] == "none" and sp["problems"]
    assert not model_bars(m, ["C0", "U0"]).splice


def test_cd02_same_count_and_cardinal_offset_do_not_match():
    m = _pair()
    m.frames["U0"].display_cardinal = 1
    _confirm(m, 0)


def test_rebar_checks_summary_contrast_tracks_theme():
    pytest.importorskip("PySide6")
    from PySide6 import QtWidgets, QtGui
    from structstudio.app.checks_panel import ChecksPanel, item
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    panel = ChecksPanel()
    panel.set_items([item("joint", "Unmatched ends")])
    try:
        for bg in ("#202020", "#fafafa", "#101010"):
            palette = panel.palette()
            palette.setColor(QtGui.QPalette.Window, QtGui.QColor(bg))
            panel.setPalette(palette)
            panel.summary.ensurePolished()
            app.processEvents()
            ink = panel.summary.palette().color(QtGui.QPalette.WindowText)
            assert abs(ink.lightness() - QtGui.QColor(bg).lightness()) > 120
        panel.set_items([])
        assert panel.summary.palette().color(QtGui.QPalette.WindowText) == panel.palette().color(QtGui.QPalette.WindowText)
    finally:
        panel.close()


@pytest.mark.parametrize("base,highlight", [("#2d2d2d", "#ee2949"), ("#ffffff", "#0078d7")])
def test_column_stack_labels_keep_contrast_on_both_storey_backgrounds(base, highlight):
    pytest.importorskip("PySide6")
    from PySide6.QtGui import QColor
    from structstudio.app.reinforcement_views import STACK_COLORS, _overlay, _readable

    def luminance(colour):
        rgb = np.array(colour.getRgb()[:3]) / 255.
        linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
        return linear @ np.array([.2126, .7152, .0722])

    band = QColor(highlight)
    band.setAlpha(45)
    for bg in (QColor(base), _overlay(band, QColor(base))):
        for name in (*STACK_COLORS, "#7f8c8d"):
            for alpha in (110, 255):
                ink = QColor(name)
                ink.setAlpha(alpha)
                actual = _readable(ink, bg)
                assert actual.alpha() == 255
                lo, hi = sorted((luminance(bg), luminance(actual)))
                assert (hi + .05) / (lo + .05) >= 4.5
                assert ink.alpha() == alpha
