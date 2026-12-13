"""Codex QA report Recheck-1853 (12 Dec 2026), earthquake tools: QK01, QK02, IM-CAV, AT2 units.

QK01  bilinear_asce41 with the target between two points of the curve stopped the area at the
      point before it: Vy 1.667 for 10, changed by a point put in on the same line.
QK02  scale_to_target of a record of zeros gave a factor of infinity.
CAV   the sum of every point times dt: one step more than the record lasts (1.9809 for 1.96133).
AT2   a header "IN UNITS OF M/S2" was read as g (9.80665 g for 1 g)."""
import math

import numpy as np
import pytest

from structstudio.seismic import GroundMotionRecord, RecordError, read_peer_at2
from structstudio.seismic.pushover import bilinear_asce41
from structstudio.seismic.spectra import scale_to_target

G = 9.80665


def curve(extra=()):
    d = sorted({0.0, 1.0, 2.0, 3.0, *extra})
    return d, [min(x * 10, 9 + x) for x in d]  # (elastic 10 x to (1, 10), then 9 + x)


@pytest.mark.parametrize("target", [3.0, 2.5, 2.0, 1.75, 1.2])
@pytest.mark.parametrize("extra", [(), (2.5,), (0.5, 1.5), (0.3, 1.2, 1.75, 2.9), (0.6,)], ids=str)
def test_qk01_a_point_on_the_same_line_does_not_change_the_fit(target, extra):
    z = bilinear_asce41(*curve(extra), d_target=target)
    assert [z[k] for k in ("Ke", "Vy", "dy", "alpha1", "V_target")] == pytest.approx([10, 10, 1, 0.1, 9 + target], rel=1e-9)


def test_qk01_the_areas_under_the_curve_and_the_fit_are_equal():
    d = np.linspace(0, 0.4, 41)
    v = 800 * np.tanh(d / 0.05)  # (a rounded curve; the target between two of its points)
    for target in (0.4, 0.333, 0.2075):
        z = bilinear_asce41(d, v, d_target=target)
        fine = np.linspace(0, target, 20001)
        area = np.trapezoid(np.interp(fine, d, v), fine) if hasattr(np, "trapezoid") else np.trapz(np.interp(fine, d, v), fine)
        fit = 0.5 * z["Vy"] * z["dy"] + 0.5 * (z["Vy"] + z["V_target"]) * (target - z["dy"])
        assert fit == pytest.approx(area, rel=1e-6)
        assert z["V_target"] == pytest.approx(float(np.interp(target, d, v)), rel=1e-12)
        # the first line passes through the curve at 0.6 Vy
        assert float(np.interp(0.6 * z["Vy"] / z["Ke"], d, v)) == pytest.approx(0.6 * z["Vy"], rel=1e-6)
        # a point of the curve's own line put in at the target: the same fit
        k = int(np.searchsorted(d, target))
        d2, v2 = np.insert(d, k, target), np.insert(v, k, float(np.interp(target, d, v)))
        z2 = bilinear_asce41(d2, v2, d_target=target)
        assert [z2[q] for q in ("Ke", "Vy", "dy", "alpha1")] == pytest.approx([z[q] for q in ("Ke", "Vy", "dy", "alpha1")], rel=1e-9)


def test_qk01_an_elastic_curve_and_a_target_past_the_end():
    z = bilinear_asce41([0, 1, 2], [0, 10, 20], d_target=1.5)
    assert (z["Ke"], z["Vy"], z["dy"], z["alpha1"]) == pytest.approx((10, 15, 1.5, 0.0))
    z = bilinear_asce41(*curve(), d_target=9.0)  # (never past the last point of the curve)
    assert z["d_target"] == 3.0 and z["V_target"] == 12.0


def test_qk02_a_record_that_cannot_be_scaled_is_refused():
    wave = GroundMotionRecord(0.01, np.ones(101) * 0.2, "wave")
    zero = GroundMotionRecord(0.01, np.zeros(101), "zero")
    assert scale_to_target(wave, [1.0], [0.8], damping=0) == pytest.approx(2.0, rel=1e-3)
    with pytest.raises(ValueError) as e:
        scale_to_target(zero, [1.0], [0.8], damping=0)
    assert "zero" in str(e.value) and "cannot be scaled" in str(e.value)
    for bad in (0.0, -0.5, math.nan, math.inf):
        with pytest.raises(ValueError):
            scale_to_target(wave, [1.0], [bad], damping=0)
    with pytest.raises(ValueError):
        scale_to_target(wave, [1.0], [0.8], T_range=(2.0, 3.0), damping=0)  # (nothing to match)
    import warnings
    with warnings.catch_warnings(record=True) as seen:  # (and no "divide by zero" on the way)
        warnings.simplefilter("always")
        with pytest.raises(ValueError):
            scale_to_target(zero, [0.5, 1.0], [0.8, 0.6])
    assert not [w for w in seen if "divide" in str(w.message)]


def test_cav_is_the_integral_over_the_records_duration():
    m = GroundMotionRecord(0.01, np.ones(101) * 0.2, "wave").intensity_measures()
    assert m["CAV"] == pytest.approx(0.2 * G, rel=1e-12)  # (0.2 g for 1.00 s: it was 1.01 s of it)
    t = np.arange(0, 2.0 + 1e-9, 0.001)
    m = GroundMotionRecord(0.001, 0.3 * np.sin(2 * np.pi * t), "sine").intensity_measures()
    assert m["CAV"] == pytest.approx(0.3 * G * 4 / np.pi, rel=1e-5)  # (2 s of |sin|: 4 / pi)
    # one more point of zero at the end adds no velocity
    a = GroundMotionRecord(0.01, np.array([0.0, 0.2, 0.2, 0.0]), "a").intensity_measures()["CAV"]
    b = GroundMotionRecord(0.01, np.array([0.0, 0.2, 0.2, 0.0, 0.0]), "b").intensity_measures()["CAV"]
    assert a == pytest.approx(b, rel=1e-12) == pytest.approx(0.2 * G * 0.02, rel=1e-12)


def at2(tmp_path, unit_line, data="0 9.80665 -9.80665", n=3):
    p = tmp_path / "r.AT2"
    p.write_text(f"Test record\nExample\n{unit_line}\nNPTS= {n}, DT= .02 SEC\n{data}\n", encoding="ascii")
    return str(p)


@pytest.mark.parametrize("unit,factor", [("G", 1.0), ("g", 1.0), ("M/S2", 1 / G), ("m/sec2", 1 / G), ("M/S/S", 1 / G),
                                         ("CM/S2", 0.01 / G), ("cm/sec/sec", 0.01 / G), ("GAL", 0.01 / G)])
def test_at2_the_unit_the_header_states_is_used(tmp_path, unit, factor):
    r = read_peer_at2(at2(tmp_path, f"ACCELERATION TIME HISTORY IN UNITS OF {unit}"))
    assert r.dt == 0.02 and list(r.acc_g) == pytest.approx([0.0, 9.80665 * factor, -9.80665 * factor], rel=1e-12)


def test_at2_a_unit_that_is_not_known_is_refused_and_no_unit_is_g(tmp_path):
    with pytest.raises(RecordError) as e:
        read_peer_at2(at2(tmp_path, "ACCELERATION TIME HISTORY IN UNITS OF FT/S2"))
    assert "FT/S2" in str(e.value) and "units" in str(e.value)
    r = read_peer_at2(at2(tmp_path, "ACCELERATION TIME HISTORY", data="0 .25 -.25"))
    assert list(r.acc_g) == [0.0, 0.25, -0.25]
