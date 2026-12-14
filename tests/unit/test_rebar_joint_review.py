"""Column joint checks for actual bar sizes, unresolved ends and section data."""
import copy
from pathlib import Path

import pytest

from structstudio.app.rebar_3d import column_joint, model_bars
from structstudio.model import Model
from structstudio.model.checks import geometry_issues
from structstudio.model.column_rebar import (FreeBar, column_rows, column_splice, splice_details,
                                            splice_detail_lines)
from structstudio.model.reinforcement import missing_data

SAMPLE = Path(__file__).parents[1] / "data/fix60/detail/input-two-storey.ssj.json"


def manual():
    m = Model.from_json(str(SAMPLE))
    m.design.concrete_frame.seismic = False
    for frame in ("C0", "U0"):
        r = m.frames[frame].rebar
        r.pattern = False
        r.bar_size = "INACTIVE"
        r.free_bars = [FreeBar(-.09, -.09, "No14"), FreeBar(.09, -.09, "No14"),
                       FreeBar(-.09, .09, "No14"), FreeBar(.09, .09, "No14")]
    return m


def schedule(m):
    return next(row["lap"] for row in column_rows(m) if row["column"] == "C0")


@pytest.mark.parametrize("unit", ["kN m", "N mm", "kip in"])
def test_cd02_same_axis_different_diameters_require_transition_detail(unit):
    m = manual()
    m.frames["U0"].rebar.free_bars[3].size = "DB20"
    m = Model.from_json(m.convert_units(unit).to_json())
    sp = column_splice(m, "C0", "U0")
    assert len(model_bars(m, ["C0", "U0"]).splice) == 3
    assert sp["kind"] == "mechanical" and sp["matched"] == 3
    assert sp["size_conflicts"] == [(3, 3)]
    assert sp["unpaired_lower"] == sp["unpaired_upper"] == [3]
    assert column_joint(m, "C0", "U0")["size_conflicts"] == [(3, 3)]
    assert any("diameters" in p and "No14" in p and "DB20" in p for p in sp["problems"])
    assert any("diameters" in i.message for i in geometry_issues(m) if i.code == "REBAR_COLUMN_SPLICE")
    assert "diameters" in schedule(m) and "3 bars in line" in schedule(m)
    d = splice_details(m, "C0", "U0")
    assert len(d["in_line"]) == 3 and len(d["upper_alone"]) == len(d["lower_alone"]) == 1


def test_cd02_size_alias_and_reordered_manual_bars_keep_the_actual_pairs():
    m = manual()
    m.rebar_sizes["Alias"] = copy.deepcopy(m.rebar_sizes["No14"])
    m.rebar_sizes["Alias"].name = "Alias"
    up = m.frames["U0"].rebar.free_bars
    up[1].size = "Alias"
    up.reverse()
    sp = column_splice(m, "C0", "U0")
    assert sp["paired_upper"] == [3, 2, 1, 0]
    assert sp["size_conflicts"] == [] and sp["problems"] == []
    assert len(model_bars(m, ["C0", "U0"]).splice) == 4


def test_cd02_lap_axes_do_not_assume_mechanical_sleeves():
    m = manual()
    for name, size in (("C0", "DB20"), ("U0", "DB16")):
        for b in m.frames[name].rebar.free_bars:
            b.size = size
    d = splice_details(m, "C0", "U0")
    assert d["kind"] == "lap" and d["exact"] > 0 and len(d["in_line"]) == 4
    assert not model_bars(m, ["C0", "U0"]).splice
    assert not column_joint(m, "C0", "U0")["size_conflicts"]


@pytest.mark.parametrize("reason", ["size", "material", "empty", "blank", "tie", "count"])
def test_cd02_no_partial_match_can_survive_unresolved_data(reason):
    m = manual()
    r = m.frames["U0"].rebar
    if reason == "size":
        r.free_bars[-1].size = "UNDEFINED"
    elif reason == "material":
        r.long_material = "MISSING"
    elif reason == "empty":
        r.free_bars.clear()
    elif reason == "blank":
        r.bar_size = r.free_bars[-1].size = ""
    else:
        r.pattern = True
        r.bar_size = "No14"
        r.free_bars.clear()
        if reason == "count":
            r.bars_2 = r.bars_3 = 0
        else:
            r.tie_size = "MISSING"
    sp = column_splice(m, "C0", "U0")
    assert sp["kind"] == "none" and sp["problems"]
    assert sp["matched"] == 0 and sp["paired_lower"] == sp["paired_upper"] == []
    assert sp["lower_only"] == 4 and sp["upper_only"] == r.bar_count()
    assert sp["unpaired_lower"] == list(range(4)) and sp["unpaired_upper"] == list(range(r.bar_count()))
    assert "Splice unresolved" in schedule(m)
    assert not model_bars(m, ["C0", "U0"]).splice
    d = splice_details(m, "C0", "U0")
    assert d["in_line"] == []
    assert len(d["lower_alone"]) == 4 and len(d["upper_alone"]) == r.bar_count()
    if reason in ("size", "blank"):
        assert d["materials"][1]["steel_area_m2"] is None
        assert d["materials"][1]["min_clear_m"] is None


@pytest.mark.parametrize("placeholder", ["", "INACTIVE"])
def test_rb07_hand_only_sizes_do_not_raise_phantom_warnings(placeholder):
    m = manual()
    for n in ("C0", "U0"):
        r = m.frames[n].rebar
        r.bar_size = placeholder
        assert not missing_data("Column", r, m.materials)
    assert not [i for i in geometry_issues(m) if i.code in ("REBAR_SET_INCOMPLETE", "REBAR_MARK_SIZE")
                and ("C0" in i.frames or "U0" in i.frames)]
    assert "INACTIVE" not in schedule(m)
    m.frames["C0"].rebar.free_bars[0].size = ""
    missing = [i for i in geometry_issues(m) if i.code in ("REBAR_SET_INCOMPLETE", "REBAR_MARK_SIZE")]
    assert any("C0" in i.frames for i in missing)


@pytest.mark.parametrize("unit", ["kN m", "N mm", "kip in"])
def test_pi_area_and_clearance_use_actual_section_bars_and_nominal_areas(unit):
    m = manual()
    m.frames["U0"].rebar.free_bars[-1].size = "DB20"
    no14, db20 = m.rebar_sizes["No14"], m.rebar_sizes["DB20"]
    no14.area = 0.001415  # nominal design area, deliberately different from pi*d^2/4
    expected = [4 * no14.area, 3 * no14.area + db20.area]
    gap = .18 - no14.diameter
    m = Model.from_json(m.convert_units(unit).to_json())
    d = splice_details(m, "C0", "U0")
    lo, up = d["materials"]
    assert lo["size_counts"] == {"No14": 4} and up["size_counts"] == {"No14": 3, "DB20": 1}
    for i, props in enumerate((lo, up)):
        assert props["bar_count"] == 4
        assert props["steel_area_m2"] == pytest.approx(expected[i], abs=1e-13)
        assert props["min_clear_m"] == pytest.approx(gap, abs=1e-12)
    text = "\n".join(splice_detail_lines(d))
    assert "5660 mm" in text and "min clear" in text and "DB20" in text and "INACTIVE" not in text


def test_pi_overlapping_manual_bars_report_negative_gap_not_zero():
    m = manual()
    m.frames["C0"].rebar.free_bars[1].y2 = -.08
    lo = splice_details(m, "C0", "U0")["materials"][0]
    assert lo["min_clear_m"] == pytest.approx(.01 - m.rebar_sizes["No14"].diameter)
    assert lo["min_clear_m"] < 0


def test_rb07_both_halves_name_the_actual_unmatched_ends():
    m = manual()
    m.frames["U0"].rebar.free_bars.reverse()
    m.frames["U0"].rebar.free_bars[0].y2 += .001
    sp = column_splice(m, "C0", "U0")
    assert sp["paired_lower"] == [0, 1, 2] and sp["paired_upper"] == [3, 2, 1]
    assert sp["unpaired_lower"] == [3] and sp["unpaired_upper"] == [0]
    assert "C0 [4]" in schedule(m) and "U0 [1]" in schedule(m)
    assert "1 mm" in schedule(m)


@pytest.mark.parametrize("unit", ["kN m", "N mm", "kip in"])
@pytest.mark.parametrize("reverse", [False, True])
def test_rb07_inactive_pattern_cannot_shorten_a_mixed_hand_cage_lap(unit, reverse):
    m = manual()
    for name in ("C0", "U0"):
        for bar in m.frames[name].rebar.free_bars:
            bar.size = "DB16"
    r = m.frames["C0"].rebar
    r.free_bars[3].size = "DB32"
    if reverse:
        r.free_bars.reverse()
    # Changed on purpose, 14 Dec 2026 (owner): bars placed by hand lap as ACI 318-19
    # 25.5.2.2 asks of the bars that meet - DB32 below meets DB16 above: the greater of
    # ld DB32 = 400 x 32 / (1.7 sqrt 28) = 1422.925 and the lap of DB16 = 1.3 x 400 x 16 /
    # (2.1 sqrt 28) = 748.730 mm.  (It was each hand bar's own lap, 1.3 ld DB32 = 1849.803.)
    expected = max(400 * .032 / (1.7 * 28 ** .5), 1.3 * 400 * .016 / (2.1 * 28 ** .5))
    for dormant in ("DB16", "DB32", "INACTIVE", ""):
        r.bar_size = dormant
        z = Model.from_json(m.convert_units(unit).to_json())
        d = splice_details(z, "C0", "U0")
        assert d["kind"] == "lap" and d["exact"] == pytest.approx(expected, abs=1e-9)
        assert d["sizes"] == ("DB32", "DB16")
        assert "ld of DB32" in d["rule"] and "25.5.2.2" in d["rule"] and "1423 mm" in schedule(z)
        assert not model_bars(z, ["C0", "U0"]).splice


@pytest.mark.parametrize("angle", [180., 270.])
def test_rb07_a_rotated_transition_does_not_add_a_false_offset(angle):
    m = manual()
    m.frames["U0"].angle = angle
    bars = m.frames["U0"].rebar.free_bars
    bars[0].y2 += .001
    bars[1].size = "DB20"
    sp = column_splice(m, "C0", "U0")
    assert sp["matched"] == 2 and len(sp["size_conflicts"]) == 1
    assert len(model_bars(m, ["C0", "U0"]).splice) == 2
    assert "Bar end offset 1 mm." in schedule(m)
    assert all("Bar end offset 1 mm." in p for p in sp["problems"] if "Bar end offset" in p)


@pytest.mark.parametrize("unit", ["kN m", "N mm"])
def test_rb07_hand_laps_follow_the_bars_that_meet(unit):
    """14 Dec 2026 (owner): ACI 318-19 25.5.2.2 for each pair of bars placed by hand that meet.
    f'c 28, fy 400: lap DB16 = 1.3 x 400 x 16 / (2.1 sqrt 28) = 748.730, ld DB32 = 400 x 32 /
    (1.7 sqrt 28) = 1422.925, lap DB32 = 1.3 x 1422.925 = 1849.803 mm."""
    lap16 = 1.3 * 400 * .016 / (2.1 * 28 ** .5)
    ld32 = 400 * .032 / (1.7 * 28 ** .5)
    m = manual()
    for name in ("C0", "U0"):
        for bar in m.frames[name].rebar.free_bars:
            bar.size = "DB16"
    for name in ("C0", "U0"):  # (DB32 in line with DB32: the DB32 lap)
        m.frames[name].rebar.free_bars[3].size = "DB32"
    z = Model.from_json(m.convert_units(unit).to_json())
    assert splice_details(z, "C0", "U0")["exact"] == pytest.approx(1.3 * ld32, abs=1e-9)
    m.frames["U0"].rebar.free_bars[3].size = "DB16"  # (DB32 meets DB16: 25.5.2.2)
    z = Model.from_json(m.convert_units(unit).to_json())
    assert splice_details(z, "C0", "U0")["exact"] == pytest.approx(ld32, abs=1e-9)
    m.frames["C0"].rebar.free_bars[3].size = "DB16"  # (all DB16)
    z = Model.from_json(m.convert_units(unit).to_json())
    assert splice_details(z, "C0", "U0")["exact"] == pytest.approx(lap16, abs=1e-9)
    for bar in m.frames["U0"].rebar.free_bars:  # (bars above not in line: still the lap, never ld)
        bar.y2 += 0.02
    z = Model.from_json(m.convert_units(unit).to_json())
    assert splice_details(z, "C0", "U0")["exact"] == pytest.approx(lap16, abs=1e-9)
    m.frames["C0"].rebar.free_bars[0].size = "DB32"  # (a DB32 with no bar in line: with DB16 above)
    z = Model.from_json(m.convert_units(unit).to_json())
    assert splice_details(z, "C0", "U0")["exact"] == pytest.approx(ld32, abs=1e-9)
