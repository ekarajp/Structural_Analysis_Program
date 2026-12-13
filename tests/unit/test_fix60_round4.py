"""The 60-item list of 12 Dec 2026, fourth round: dynamics and the seismic functions (group 4).

The files under tests/data/fix60/dynamics are the reviewer's, unchanged.
"""
import math
from pathlib import Path

import numpy as np
import pytest

from structstudio import Model, analyze
from structstudio.model import ModelError

DYN = Path(__file__).parents[1] / "data" / "fix60" / "dynamics"


def _th_model(name, units=None):
    m = Model.from_json(str(DYN / name))
    return m.convert_units(units) if units else m


def _peak_ux_mm(m):
    r = analyze(m)
    return float(np.abs(r.time_history("TH", "B", "UX")[1]).max()) * m.units.length_factor * 1000, r


# ------------------------------------------------------------------ CS03
@pytest.mark.parametrize("units", [None, "N mm C", "kip in F", "kgf cm C", "tonf m C", "lb ft F"])
def test_cs03_two_equal_periods_do_not_stop_the_time_history(units):
    """A 3 m column with the same mass and stiffness in X and Y: its first two modes have one
    period (0.314159 s), and automatic Rayleigh damping took exactly those two - two equal
    equations, "Singular matrix", as if the structure could not stand.  Two periods of one
    value are one period: damping is set at T and T / 5, the rule of a model with one mode,
    and that is said.  The answer is the one of the file that gives T and T / 5 itself:
    11.617148 mm, in every unit system."""
    ux, r = _peak_ux_mm(_th_model("damp-symmetric-kN-m-C.ssj.json", units))
    assert ux == pytest.approx(11.617148, abs=5e-7)
    notes = [w for w in r.am.warnings if "Rayleigh" in w]
    assert len(notes) == 1 and "one period (0.314159 s)" in notes[0] and "T / 5 = 0.0628319 s" in notes[0]
    explicit, r2 = _peak_ux_mm(_th_model("damp-explicit-kN-m-C.ssj.json", units))
    assert explicit == pytest.approx(11.617148, abs=5e-7) and not [w for w in r2.am.warnings if "Rayleigh" in w]


def test_cs03_periods_that_are_nearly_equal_and_periods_that_differ():
    from structstudio.engine.nonlinear.analysis import Damping, periods_differ, rayleigh_period_pair
    ux, r = _peak_ux_mm(_th_model("damp-skew-kN-m-C.ssj.json"))  # I22 1 % more: periods 0.5 % apart
    assert ux == pytest.approx(11.617148, abs=5e-7) and any("Rayleigh" in w for w in r.am.warnings)
    T = 0.3
    assert rayleigh_period_pair([T, T, 0.1, 0.05], 1) == (T, 0.1, rayleigh_period_pair([T, T, 0.1, 0.05], 1)[2])
    assert "next other period" in rayleigh_period_pair([T, T, 0.1], 1)[2]
    assert rayleigh_period_pair([T, 0.1, 0.05], 2) == (T, 0.05, "")  # (two periods of their own: as before, unsaid)
    assert rayleigh_period_pair([T, 0.1, 0.05], 1) == (T, 0.1, "")
    t1, t2, why = rayleigh_period_pair([T], 1)
    assert (t1, t2) == (T, T / 5) and "one mode" in why
    t1, t2, why = rayleigh_period_pair([T, T * 0.995], 1)
    assert (t1, t2) == (T, T / 5) and "one period" in why
    assert periods_differ(0.3, 0.29) and not periods_differ(0.3, 0.2995)
    # the coefficients at two different periods: 5 % at both (the closed form)
    d = Damping.rayleigh_from_periods(0.05, 0.3, 0.05, 0.06)
    for Tk in (0.3, 0.06):
        w = 2 * math.pi / Tk
        assert d.alpha_m / (2 * w) + d.beta_k * w / 2 == pytest.approx(0.05, rel=1e-12)


@pytest.mark.parametrize("pair, word", [((0.3, 0.3), "two different periods"), ((0.3, 0.3000001), "two different periods"),
                                        ((0.3, 0.0), "not a number > 0"), ((float("nan"), 0.1), "not a number > 0"),
                                        ((-0.3, 0.1), "not a number > 0")])
def test_cs03_periods_given_by_hand_that_cannot_be_used_are_said(pair, word):
    """Two equal periods typed for the case: the reason and what to give - not a singular
    matrix, not "unstable"."""
    from structstudio.engine.nonlinear.analysis import Damping
    with pytest.raises(ModelError) as exc:
        Damping.rayleigh_from_periods(0.05, pair[0], 0.05, pair[1])
    assert exc.value.code == "DAMPING_PERIODS" and word in exc.value.message
    if pair == (0.3, 0.3):
        m = _th_model("damp-symmetric-kN-m-C.ssj.json")
        m.load_cases["TH"].damping_periods = (0.3, 0.3)
        with pytest.raises(Exception) as run:
            analyze(m)
        assert "two different periods" in str(run.value) and "Singular" not in str(run.value)


# ------------------------------------------------------------------ CQ01 / CQ02
def _ida():
    from structstudio.seismic import GroundMotionRecord
    fn = Model.from_json(str(DYN / "damp-explicit-kN-m-C.ssj.json")).functions["F"]
    rec = GroundMotionRecord(0.01, np.asarray(fn.values, float), name="motion")
    assert len(rec.acc_g) == 161
    m = Model.from_json(str(DYN / "ida.ssj.json"))
    tmpl = dict(damping="Rayleigh", damping_periods=(0.6, 0.1), monitor_points=["A", "B"])
    return m, rec, tmpl


def _at_b(res, case):
    """The reviewer's control: peak |UX of B| over the 3 m of the story."""
    return float(np.abs(res.time_history(case, "B", "UX")[1]).max()) / 3.0


def test_cq01_the_default_demand_of_an_ida_without_a_diaphragm():
    """A 3 m story, B above A, no diaphragm: the default EDP of the IDA was 0 at every
    intensity (it looked at diaphragms only).  It is the story drift between the joints -
    0.002219763 at 0.05 g and 0.004439526 at 0.10 g, as peak |UX of B| / 3 m and as the story
    drifts of the same results."""
    from structstudio.seismic import incremental_dynamic_analysis
    from structstudio.seismic.ida import peak_story_drift
    m, rec, tmpl = _ida()
    seen = []

    def both(res, case):
        seen.append((_at_b(res, case), max(abs(float(r["Drift"])) for r in res.story_drifts(case) if r["Drift"] is not None)))
        return peak_story_drift(res, case)
    rows = incremental_dynamic_analysis(m, [rec], [0.05, 0.10], case_template=tmpl, edp=both)
    assert [r["EDP"] for r in rows] == pytest.approx([0.002219763, 0.004439526], abs=5e-10)
    for (at_b, drift), r in zip(seen, rows):
        assert at_b == pytest.approx(r["EDP"], rel=1e-12) and drift == pytest.approx(r["EDP"], rel=1e-12)
    default = incremental_dynamic_analysis(m, [rec], [0.05, 0.10], case_template=tmpl)
    assert [r["EDP"] for r in default] == pytest.approx([0.002219763, 0.004439526], abs=5e-10)  # (were 0, 0)
    assert [(r["status"], r["collapse"]) for r in default] == [("ok", False), ("ok", False)]
    assert default[1]["EDP"] == pytest.approx(2 * default[0]["EDP"], rel=1e-9)  # (a linear model)


def test_cq01_no_shaking_is_zero_and_nothing_to_measure_is_said():
    """Control: an intensity of 0 (no shaking) is a drift of exactly 0 - a measured zero.
    Results in which no drift can be measured are not a zero: the run has no result."""
    from structstudio.seismic import GroundMotionRecord, incremental_dynamic_analysis
    from structstudio.seismic.ida import EdpNotAvailable, peak_story_drift
    m, rec, tmpl = _ida()
    rows = incremental_dynamic_analysis(m, [rec], [0.0], case_template=tmpl)
    assert rows[0]["EDP"] == 0.0 and rows[0]["status"] == "ok" and rows[0]["collapse"] is False
    with pytest.raises(ValueError) as exc:  # (a record of zeros has no intensity to scale by)
        incremental_dynamic_analysis(m, [GroundMotionRecord(0.01, np.zeros(161), name="zero")], [0.05], case_template=tmpl)
    assert "cannot be scaled" in str(exc.value)

    class _Nothing:  # (results with a story and no pair of joints to measure between)
        def story_drift_history(self, case):
            return []

        def story_drifts(self, case):
            return [{"Story": "S", "Direction": "X", "Drift": None}]
    with pytest.raises(EdpNotAvailable):
        peak_story_drift(_Nothing(), "x")
    rows = incremental_dynamic_analysis(m, [rec], [0.05], case_template=tmpl, edp=lambda res, c: peak_story_drift(_Nothing(), c))
    assert rows[0]["status"] == "error" and rows[0]["collapse"] is None and math.isnan(rows[0]["EDP"])
    assert "no story drift can be measured" in rows[0]["error"]


def test_cq02_mistakes_in_what_is_asked_are_not_collapses():
    """A joint name misspelt in the EDP function, an EDP of NaN, a gravity case that is not
    there: each was a "collapse" at the lowest intensity (or, for NaN, "no collapse").  They
    are no results: status "error" with the reason and the name, collapse None, the next
    intensity is still run - and they are not among the collapse intensities.

    Changed on purpose, 13 Dec 2026 (QA Recheck-1853 CQ02): an EDP function that fails the
    first time it is called is the function's own mistake, which every run would repeat - its
    exception is raised at once, after one analysis (it made an "error" row of every run).  A
    failure after an EDP has been measured is still an "error" row."""
    from structstudio.model.base import ModelError
    from structstudio.seismic import incremental_dynamic_analysis
    from structstudio.seismic.ida import collapse_intensities, fit_fragility_ida, unusable_runs
    m, rec, tmpl = _ida()
    seen = []

    def misspelt(res, c):
        seen.append(c)
        return res.time_history(c, "NO_SUCH_POINT", "UX")
    with pytest.raises(ModelError) as exc:
        incremental_dynamic_analysis(m, [rec], [0.05, 0.10], case_template=tmpl, edp=misspelt)
    assert "NO_SUCH_POINT" in str(exc.value) and len(seen) == 1  # (said once, the second not run)

    def later(res, c):  # (the same mistake at one run only, after a value was measured: a row)
        seen.append(c)
        return _at_b(res, c) if len(seen) != 3 else res.time_history(c, "NO_SUCH_POINT", "UX")
    del seen[:]
    rows = incremental_dynamic_analysis(m, [rec], [0.02, 0.05, 0.06], case_template=tmpl, edp=later)
    assert [(r["status"], r["collapse"]) for r in rows] == [("ok", False), ("ok", False), ("error", None)]
    assert "NO_SUCH_POINT" in rows[2]["error"] and math.isnan(rows[2]["EDP"]) and rows[2]["scale"] is not None
    assert collapse_intensities(rows) == {} and len(unusable_runs(rows)) == 1
    rows = incremental_dynamic_analysis(m, [rec], [0.05, 0.10], case_template=tmpl, edp=lambda res, c: float("nan"))
    assert [(r["status"], r["collapse"]) for r in rows] == [("error", None), ("error", None)]
    assert "NaN" in rows[0]["error"] and collapse_intensities(rows) == {}
    with pytest.raises(ValueError) as exc:
        incremental_dynamic_analysis(m, [rec], [0.05], case_template=tmpl, gravity_case="NO_SUCH_CASE")
    assert "NO_SUCH_CASE" in str(exc.value) and "not a load case" in str(exc.value)
    # control: an EDP that does reach the limit is a collapse, and stops the record there
    rows = incremental_dynamic_analysis(m, [rec], [0.05, 0.10, 0.20], case_template=tmpl, edp=_at_b, collapse_edp=0.004)
    assert [(r["status"], r["collapse"]) for r in rows] == [("ok", False), ("collapse", True), ("after collapse", True)]
    assert collapse_intensities(rows) == {"motion": 0.10} and unusable_runs(rows) == []
    assert fit_fragility_ida(list(collapse_intensities(rows).values()))["n"] == 1
    # a mistake at a lower intensity does not hide a collapse above it, and is not one itself
    calls = []

    def flaky(res, c):
        calls.append(c)
        if len(calls) == 2:
            raise KeyError("typo")
        return _at_b(res, c)
    rows = incremental_dynamic_analysis(m, [rec], [0.02, 0.05, 0.10], case_template=tmpl, edp=flaky, collapse_edp=0.004)
    assert [r["status"] for r in rows] == ["ok", "error", "collapse"] and collapse_intensities(rows) == {"motion": 0.10}
    with pytest.raises(KeyError):  # (the first call: the function's own exception, as it is)
        incremental_dynamic_analysis(m, [rec], [0.05, 0.10], case_template=tmpl,
                                     edp=lambda res, c: {}["QA synthetic readout error"])


# ------------------------------------------------------------------ CQ03
def test_cq03_a_record_cut_short_is_refused_with_both_numbers():
    """truncated.AT2 states NPTS = 50 and holds 5 values: refused - 50 stated, 5 found, 45
    missing (it was read as a record of 5).  complete.AT2 (NPTS = 5): 5 points at 0.01 s."""
    from structstudio.seismic import RecordError, read_peer_at2, read_record
    with pytest.raises(RecordError) as exc:
        read_peer_at2(str(DYN / "truncated.AT2"))
    text = str(exc.value)
    assert "truncated.AT2" in text and "NPTS = 50" in text and "holds 5 value(s)" in text and "45 missing" in text
    rec = read_record(str(DYN / "complete.AT2"))
    assert len(rec.acc_g) == 5 and rec.dt == 0.01 and list(rec.acc_g) == [0.0, 0.02, -0.02, 0.0, 0.0]


def _at2(tmp_path, header, body, name="x.AT2"):
    p = tmp_path / name
    p.write_text("synthetic\nunit test\nACCELERATION TIME SERIES IN UNITS OF G\n" + header + "\n" + body + "\n", encoding="utf-8")
    return str(p)


@pytest.mark.parametrize("header, body, word", [
    ("NPTS= 3, DT= 0.01 SEC", " 0 .02 -.02 0 0", "2 more than stated"),
    ("NPTS= 5, DT= 0 SEC", " 0 .02 -.02 0 0", "time step must be a number > 0"),
    ("NPTS= 5, DT= -0.1 SEC", " 0 .02 -.02 0 0", "time step must be a number > 0"),
    ("NPTS= 5, DT= 0.01 SEC", " 0 .02 nan 0 0", "line 5: 'nan' is not a finite number"),
    ("NPTS= 5, DT= 0.01 SEC", " 0 .02 inf 0 0", "is not a finite number"),
    ("NPTS= 5, DT= 0.01 SEC", " 0 .02 abc 0 0", "line 5: 'abc' is not a number"),
    ("NPTS= 0, DT= 0.01 SEC", "", "NPTS must be > 0"),
    ("NO HEADER NUMBERS", " 0 .02 -.02 0 0", "NPTS and DT are not in the header"),
])
def test_cq03_what_a_record_must_be(tmp_path, header, body, word):
    from structstudio.seismic import RecordError, read_peer_at2
    with pytest.raises(RecordError) as exc:
        read_peer_at2(_at2(tmp_path, header, body))
    assert word in str(exc.value)


def test_cq03_text_records_one_and_two_columns(tmp_path):
    from structstudio.seismic import RecordError, read_record
    one = tmp_path / "one.txt"
    one.write_text("0\n0.02\n-0.02\n0\n0\n", encoding="utf-8")
    rec = read_record(str(one), dt=0.01)
    assert len(rec.acc_g) == 5 and rec.dt == 0.01 and float(np.abs(rec.acc_g).max()) == 0.02
    for dt in (0, -0.1, float("nan")):
        with pytest.raises(RecordError) as exc:
            read_record(str(one), dt=dt)
        assert "time step must be a number > 0" in str(exc.value)
    with pytest.raises(RecordError) as exc:
        read_record(str(one))
    assert "needs dt" in str(exc.value)
    bad = tmp_path / "nonfinite.txt"
    bad.write_text("0 0\n0.01 nan\n0.02 0\n", encoding="utf-8")
    with pytest.raises(RecordError) as exc:
        read_record(str(bad))
    assert "nonfinite.txt, line 2" in str(exc.value)
    back = tmp_path / "back.txt"
    back.write_text("0 0\n0.02 0.1\n0.01 0.2\n0.03 0\n", encoding="utf-8")
    with pytest.raises(RecordError) as exc:
        read_record(str(back))
    assert "back.txt, line 3: the time does not go on (0.01 s after 0.02 s)" in str(exc.value)
    cm = tmp_path / "gal.txt"
    cm.write_text("0\n98.0665\n", encoding="utf-8")
    assert read_record(str(cm), dt=0.02, units="gal").acc_g[1] == pytest.approx(0.1)


# ------------------------------------------------------------------ P-G
def test_pg_times_are_not_read_as_accelerations():
    """two-with-step.txt is (time, acceleration) at 0.01 s.  With dt = 0.01 given as well it
    was read as 10 accelerations - the times among them, PGA 0.04 g.  It is 5 values, PGA
    0.02 g; with a dt that is not the file's own the caller is asked which it is."""
    from structstudio.seismic import RecordError, inspect_record, read_record
    path = str(DYN / "two-with-step.txt")
    for kw in ({}, {"dt": 0.01}, {"columns": "time-acceleration"}):
        rec = read_record(path, **kw)
        assert len(rec.acc_g) == 5 and rec.dt == pytest.approx(0.01) and float(np.abs(rec.acc_g).max()) == 0.02
        assert rec.meta["format"] == "time-acceleration"
    with pytest.raises(RecordError) as exc:
        read_record(path, dt=0.02)
    assert "columns='time-acceleration'" in str(exc.value) and "columns='acceleration'" in str(exc.value)
    rec = read_record(path, dt=0.02, columns="acceleration")  # (said so: every number an acceleration)
    assert len(rec.acc_g) == 10 and rec.dt == 0.02
    info = inspect_record(path)
    assert info["format"] == "time-acceleration" and info["regular"] and info["before"]["npts"] == 5
    assert info["before"]["pga"] == 0.02 and info["before"]["duration"] == pytest.approx(0.04)


def test_pg_a_record_is_looked_at_before_and_after_it_is_resampled():
    """irregular.txt: 8 points, steps of 0.001 to 0.01 s, a peak of 0.8 g on one sample.  Put
    on the median step (0.01 s) the peak is 0.01 g - it was done without a word.  The numbers
    before and after each way are given (and the series, to draw them); read_record wants
    the way chosen when the peak would change by more than 5 %."""
    from structstudio.seismic import RecordError, inspect_record, read_record
    path = str(DYN / "irregular.txt")
    info = inspect_record(path)
    b, med, fin = info["before"], info["after"]["median"], info["after"]["finest"]
    assert not info["regular"] and (b["npts"], b["pga"]) == (8, 0.8) and b["duration"] == pytest.approx(0.05)
    assert b["dt_min"] == pytest.approx(0.001) and b["dt_max"] == pytest.approx(0.01)
    assert med["npts"] == 6 and med["dt"] == pytest.approx(0.01) and med["pga"] == pytest.approx(0.01)
    assert fin["npts"] == 51 and fin["dt"] == pytest.approx(0.001) and fin["pga"] == pytest.approx(0.8)
    assert len(info["times"]) == 8 and len(info["resampled"]["finest"][0]) == 51 and len(info["resampled"]["median"][1]) == 6
    with pytest.raises(RecordError) as exc:
        read_record(path)
    text = str(exc.value)
    assert "peak 0.8 g" in text and "becomes 0.01 g" in text and "resample='finest'" in text and "8 points" in text
    rec = read_record(path, resample="finest")
    assert len(rec.acc_g) == 51 and float(np.abs(rec.acc_g).max()) == pytest.approx(0.8)
    assert rec.meta["resampled"]["before"]["pga"] == 0.8 and rec.meta["resampled"]["after"]["pga"] == pytest.approx(0.8)
    with pytest.raises(ValueError, match="accept_peak_change"):
        read_record(path, resample="median")
    rec = read_record(path, resample="median", accept_peak_change=True)  # (chosen knowingly)
    assert len(rec.acc_g) == 6 and rec.meta["resampled"]["after"]["pga"] == pytest.approx(0.01)


def test_pg_control_a_slightly_irregular_record_is_resampled_as_before(tmp_path):
    from structstudio.seismic import read_record
    p = tmp_path / "soft.txt"
    t = np.r_[0.0, 0.01, 0.0201, 0.03, 0.04, 0.05]
    a = np.sin(2 * np.pi * t / 0.4) * 0.1
    p.write_text("\n".join(f"{x:.6f} {y:.8f}" for x, y in zip(t, a)), encoding="utf-8")
    rec = read_record(str(p))  # (the peak hardly changes: no question)
    assert rec.dt == pytest.approx(0.01) and len(rec.acc_g) == 6 and rec.meta["resampled"]["way"] == "median"
