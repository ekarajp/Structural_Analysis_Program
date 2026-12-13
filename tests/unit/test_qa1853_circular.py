"""DS03. Compare circular column centre lines at a size change with the splice notes."""
import numpy as np
import pytest

from structstudio import Model
from structstudio.app.rebar_3d import model_bars
from structstudio.model import FrameSection
from structstudio.model.column_rebar import column_splice, offset_notes
from test_qa1853_design import stack


def circular_stack(lower, upper, units, flip, count_above=7):
    m = stack(width=lower, above=(upper, upper), flip=flip)
    for section, frame, diameter, n in (("base", "C0", lower, 7), ("above", "U0", upper, count_above)):
        m.frame_sections[section] = FrameSection.circular(section, "C28", diameter)
        m.frames[frame].rebar.bars_total = n  # odd count: the local 2 and 3 extrema differ
        m.frames[frame].angle = 17.0
    return Model.from_json(m.convert_units(units).to_json())


def geometry(m):
    length = m.units.factor("length")
    bars = model_bars(m).long
    low = [p * length for p, _, who, _ in bars if who == "C0"]
    high = [p * length for p, _, who, _ in bars if who == "U0"]
    notes = offset_notes(m, "C0", "U0", "base", "above", 1000 * length, "mm")
    assert column_splice(m, "C0", "U0")["kind"] == "lap"
    assert len(low) == 7
    return low, high, " ".join(notes)


@pytest.mark.parametrize("units", ["kN m", "N mm", "kip in"])
@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("lower", [0.500, 0.549999])
def test_ds03_circular_bars_follow_the_radius_at_every_angle(lower, units, flip):
    low, high, note = geometry(circular_stack(lower, 0.4, units, flip))
    assert "1 in 6" in note and len(high) == 7
    run = (lower - 0.4) / 2
    for bar, above in zip(low, high):
        assert len(bar) == 4
        base, start, end, tip = bar
        # Upper radius 200 mm less 40 mm cover, 10 mm hoop and half of DB20.
        assert np.linalg.norm(end[:2]) == pytest.approx(0.140, abs=1e-9)
        assert end[:2] == pytest.approx(above[0, :2], abs=1e-9)
        assert start[:2] == pytest.approx(base[:2], abs=1e-9)
        assert tip[:2] == pytest.approx(end[:2], abs=1e-9)
        assert np.linalg.norm(end[:2] - start[:2]) == pytest.approx(run, abs=1e-9)
        assert end[2] == pytest.approx(3.0)
        assert end[2] - start[2] == pytest.approx(6 * run, abs=1e-9)


@pytest.mark.parametrize("units", ["kN m", "N mm", "kip in"])
@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("lower,upper", [(0.55, 0.4), (0.6, 0.4), (0.4, 0.5)])
def test_ds03_circular_bars_stop_and_dowels_use_the_upper_cage(lower, upper, units, flip):
    m = circular_stack(lower, upper, units, flip, count_above=9)
    low, high, note = geometry(m)
    assert "dowels" in note
    for bar in low:
        assert 2.9 < bar[:, 2].max() < 3.0
        # The terminal hook points towards the centre of the round section.
        radial = bar[0, :2]
        delta = bar[-1, :2] - radial
        assert np.dot(delta, radial) == pytest.approx(-np.linalg.norm(delta) * np.linalg.norm(radial), abs=1e-9)
    dowels = [p for p in high if p[0, 2] < 3.0]
    own = [p for p in high if p[0, 2] >= 3.0]
    assert len(dowels) == len(own) == 9
    splice = column_splice(m, "C0", "U0")
    for d, bar in zip(dowels, own):
        assert d[0, :2] == pytest.approx(bar[0, :2], abs=1e-9)
        assert d[-1, :2] == pytest.approx(bar[0, :2], abs=1e-9)
        assert d[0, 2] == pytest.approx(3.0 - splice["length"])
        assert d[-1, 2] == pytest.approx(3.0 + splice["start"] + splice["length"])


def test_ds03_equal_circular_sections_keep_straight_laps():
    low, high, note = geometry(circular_stack(0.4, 0.4, "kN m", False))
    assert note == "" and len(high) == 7
    for bar in low:
        assert len(bar) == 2 and bar[-1, 2] > 3.0
        assert bar[-1, :2] == pytest.approx(bar[0, :2], abs=1e-9)
