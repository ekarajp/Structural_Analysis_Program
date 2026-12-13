"""Data integrity and false classification regressions for the seismic tools."""
from itertools import permutations
from types import SimpleNamespace

import numpy as np
import pytest

from structstudio import Model
from structstudio.model import ModelError
from structstudio.seismic import ida
from structstudio.seismic.records import GroundMotionRecord, read_peer_at2, read_record


def record():
    return GroundMotionRecord(.01, np.array([0., 1., 0.]), name="Pair")


def run(monkeypatch, levels=(.05,), **kw):
    def solve(m, cases):
        return SimpleNamespace(_case=lambda _: SimpleNamespace(history={}))
    monkeypatch.setattr(ida, "analyze", solve)
    kw.setdefault("edp", lambda r, case: float(case.split("_")[-1]))
    kw.setdefault("collapse_edp", .1)
    return ida.incremental_dynamic_analysis(Model(), [record()], levels, **kw)


@pytest.mark.parametrize("stop", [True, False])
def test_dy01_lowest_collapse_does_not_depend_on_order(monkeypatch, stop):
    for order in permutations([.05, .1, .15]):
        rows = run(monkeypatch, order, stop_after_collapse=stop)
        assert ida.collapse_intensities(rows) == {"Pair": .1}
        assert {r["IM"]: r["collapse"] for r in rows} == {.05: False, .1: True, .15: True}


def test_dy02_duplicate_names_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        ida.incremental_dynamic_analysis(Model(), [record(), record()], [.1])


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_dy03_bad_edp_not_classified(monkeypatch, value):
    rows = run(monkeypatch, edp=lambda *a: value)
    assert rows[0]["status"] == "error" and rows[0]["collapse"] is None
    assert not ida.collapse_intensities(rows)


@pytest.mark.parametrize("code,expected", [("UNKNOWN_FUNCTION", None), ("NONCONVERGENCE", True)])
def test_dy03_uses_solver_code_not_sensor_name(monkeypatch, code, expected):
    def fail(*a):
        raise ModelError(code, "UNSTABLE_SENSOR")
    monkeypatch.setattr(ida, "analyze", fail)
    row, = ida.incremental_dynamic_analysis(Model(), [record()], [.1])
    assert row["collapse"] is expected


@pytest.mark.parametrize("opts", [dict(levels=[-1]), dict(levels=[np.inf]), dict(collapse_edp=np.nan),
                                  dict(im="xyz", im_function=lambda r: 1.)])
def test_dy03_invalid_inputs(monkeypatch, opts):
    with pytest.raises(ValueError):
        run(monkeypatch, **opts)


@pytest.mark.parametrize("z,n", [([-1, 1], [2, 2]), ([1, 3], [2, 2]), ([0, 1], [2, 0]),
                                 ([0, 1], [2]), ([.5, 1], [2, 2]), ([np.nan, 1], [2, 2])])
def test_dy04_bad_counts(z, n):
    with pytest.raises(ValueError):
        ida.fit_fragility_mle([.1, .2], z, n)


@pytest.mark.parametrize("line", [".01", "0 .12", "-1 .25", ".01,,.20"])
def test_dy05_dt_does_not_mask_broken_time_axis(tmp_path, line):
    path = tmp_path / "record.txt"
    path.write_text(f"0 0\n{line}\n.02 0\n")
    with pytest.raises(ValueError):
        read_record(str(path), dt=.01)


def test_dy06_require_consent_to_peak_loss(tmp_path):
    path = tmp_path / "spike.txt"
    path.write_text("0 0\n.01 0\n.025 1\n.04 0\n.05 0\n")
    with pytest.raises(ValueError, match="peak"):
        read_record(str(path), resample="finest")
    info = read_record(str(path), resample="finest", accept_peak_change=True).meta["resampled"]
    assert info["before"]["pga"] == 1
    assert info["after"]["pga"] == pytest.approx(2/3)


@pytest.mark.parametrize("line", ["NPTS=3.9, DT=0.02", "3.9 0.02", "NPTS=3, DT=0.02x SEC",
                                  "NPTS=3, DT=0.02, DT=0.01", "3 0.02junk"])
def test_dy07_invalid_header(tmp_path, line):
    path = tmp_path / "file.at2"
    path.write_text(f"record\nexample\nunits of g\n{line}\n0 1 -1\n")
    with pytest.raises(ValueError):
        read_peer_at2(str(path))


@pytest.mark.parametrize("z", [[0, 10], [2, 2], [8, 2], [10, 0], [0, 5]])
def test_dy04_nonidentifiable_or_nonincreasing(z):
    with pytest.raises(ValueError):
        ida.fit_fragility_mle([.5, 1.], z, [10, 10])


def test_dy04_two_mixed_levels():
    result = ida.fit_fragility_mle([.5, 1.], [2, 8], [10, 10])
    assert result["theta"] == pytest.approx(np.sqrt(.5), rel=1e-6)


@pytest.mark.parametrize("values", [[], [.1, np.nan], [.1, 0.], [.1, np.inf], [.1, -.1]])
def test_dy04_individual_records_cannot_be_silently_discarded(values):
    with pytest.raises(ValueError):
        ida.fit_fragility_ida(values)


@pytest.mark.parametrize("text", ["0 0\n.01 .2\n.02 .3 777\n.03 .1\n", "0 0\n.01 1e-500\n"])
def test_dy05_extra_column_and_underflow(tmp_path, text):
    path = tmp_path / "series.txt"
    path.write_text(text)
    with pytest.raises(ValueError):
        read_record(str(path), dt=.01)


def test_dy07_a_single_value_is_not_a_history(tmp_path):
    path = tmp_path / "single.at2"
    path.write_text("a\nb\nunits of G\nNPTS=1, DT=.01 SEC\n.01\n")
    with pytest.raises(ValueError):
        read_peer_at2(str(path))
