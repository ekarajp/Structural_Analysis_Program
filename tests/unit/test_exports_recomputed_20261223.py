"""23 Dec 2026 (Codex's retest, P3-03, P0-06): what is exported of a nonlinear case is enough to work the answer out again without the
program, in any units, says which peak is which, and FNA says when its vectors do not carry the forces."""
import csv
import json
import re

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6 import QtWidgets  # noqa: E402

import test_time_history_independent_20261223 as T  # noqa: E402
from structstudio import analyze  # noqa: E402
from structstudio.app.document import Document  # noqa: E402
from structstudio.app.nl_summary_dialog import NonlinearSummaryDialog  # noqa: E402
from structstudio.engine.nonlinear import elements as EL  # noqa: E402
from structstudio.engine.nonlinear import runner as R  # noqa: E402
from structstudio.model.nonlinear import TimeHistoryLoad  # noqa: E402
from structstudio.results.nonlinear_summary import series, summary  # noqa: E402
from structstudio.units import UnitSystem  # noqa: E402

SI = {"kN": 1e3, "N": 1.0, "tonf": 9806.65, "m": 1.0, "mm": 1e-3, "cm": 1e-2}


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _model(units=None, every=1, dt=0.0025, method="DirectIntegration", zeta=0.05):
    m, top = T._cantilever(T.MY)
    T._motion(m, 8.0)
    m.options.hinge_damping = "tangent"
    m.add_time_history_case("TH", [TimeHistoryLoad("Acceleration", "UX", "GM")], method=method, n_steps=round(3.0 / dt), dt=dt,
                            damping="Rayleigh" if zeta else "None", mass_coefficient=0.0, stiffness_coefficient=2 * zeta / T.W,
                            geometric_nonlinearity="None", monitor_points=[top.name], save_every=every)
    return m.convert_units(UnitSystem(*units)) if units else m


def _doc(r):
    doc = Document(r.model)
    doc.results = r
    return doc


def _si(unit):
    """What one ``unit`` is in N, m, s."""
    k = 1.0
    for w in unit.split(" "):
        w, _, per = w.partition("/")
        k *= SI.get(w, 1.0)
    return k


def _work(f, u):
    return float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(u)))


@pytest.mark.parametrize("units", [("kN", "m"), ("kN", "mm"), ("N", "mm"), ("tonf", "cm")])
def test_the_series_exported_is_worked_out_again(app, tmp_path, monkeypatch, units):
    r = analyze(_model(units), ["TH"])
    d = NonlinearSummaryDialog(_doc(r))
    path = tmp_path / "s.csv"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), ""))
    assert d.export_series() == str(path)
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    col = {}
    for head in rows[0]:
        name, unit = re.fullmatch(r"(.*) \((.*)\)", head).groups()  # (every column names its unit)
        col[re.sub(r"^Joint \S+ ", "Joint ", name)] = np.array([float(x[head]) for x in rows]) * _si(unit)
    assert units[0] in " ".join(rows[0]) and f"{units[1]}/s2" in " ".join(rows[0])
    M, ag = T.MASS * 1e3, col["Ground acceleration X"]
    u, v, a = (col[f"Joint X, {q}"] for q in ("displacement", "velocity", "acceleration"))
    s, c, tot = (col[f"Base FX, {q}"] for q in ("structure", "damping", "with the damping"))
    big = np.abs(tot).max()
    assert np.abs(s + c - tot).max() < 1e-6 * big
    assert np.abs(tot - M * (a + ag)).max() < 1e-4 * big  # (the inertia force, all of it)
    E = {k: col[f"Energy, {k}"] for k in ("input", "strain and hysteretic", "damping", "kinetic")}
    top = E["input"].max()
    assert E["kinetic"][-1] == pytest.approx(0.5 * M * v[-1] ** 2, abs=2e-3 * top)
    assert E["input"][-1] == pytest.approx(_work(-M * ag, u), rel=2e-3)
    assert E["strain and hysteretic"][-1] + E["damping"][-1] == pytest.approx(_work(-tot, u), rel=2e-3)
    assert np.abs(E["input"] - E["strain and hysteretic"] - E["damping"] - E["kinetic"]).max() < 1e-3 * top
    info = json.loads((tmp_path / "s.csv.meta.json").read_text(encoding="utf-8"))
    assert units[0] in json.dumps(info) and units[1] in json.dumps(info) and len(info["build"]) == 12
    d.reject()


def test_the_peak_and_the_largest_of_the_steps_kept():
    """0.01 s steps, one of ten kept: the peak lies between two of them - both are told, and when."""
    r = analyze(_model(every=10, dt=0.01), ["TH"])
    whole = analyze(_model(every=1, dt=0.01), ["TH"])
    got = {n: x for _g, n, x, _u in summary(r, "TH")}
    a = "Largest base FX, structure"
    assert got[a] > got[a + ": of the steps kept"] * 1.0001
    t, s = whole.base_reaction_history("TH")
    k = int(np.argmax(np.abs(s[:, 0])))
    assert got[a] >= abs(s[k, 0]) * (1 - 1e-9) and abs(got[a + ": time"] - t[k]) <= 0.01 + 1e-9
    kept = {n: x for n, _u, x in series(r, "TH")}["Base FX, structure"]
    assert np.abs(kept).max() == pytest.approx(got[a + ": of the steps kept"], rel=1e-12)
    b = "Largest base FX, with the damping"
    assert got[b] >= got[b + ": of the steps kept"] and 0 < got[b + ": time"] <= 3.0


def test_a_case_that_stopped_is_not_read_as_complete(app):
    """The first thing in the summary and its export."""
    import test_hinge_results_told_20261223 as H
    r = H.S._push(H.S.G._brittle(True, 1.0), 0.0, 500.0, target=0.6)
    d = NonlinearSummaryDialog(_doc(r), case="PU")
    rows = d.export_list()
    assert rows[0]["Item"] == "Result" and rows[0]["Value"] == "Stopped early"
    by = {x["Item"]: x["Value"] for x in rows}
    asked = next(v for k, v in by.items() if k.startswith("Asked"))
    assert abs(by["Reached"]) < abs(asked) and by["Because"] and by["Kind"]
    assert not any("time" == x["Unit"] for x in rows) and series(r, "PU") == []
    assert not d.series_btn.isVisibleTo(d)
    d.reject()


# ------------------------------------------------------------------ P0-06: the vectors of FNA
def test_vectors_that_miss_a_hinge_are_told(monkeypatch):
    """The same modes, all the mass moved, but the hinges' own vectors left out: the mass says nothing, the balance does."""
    good = T._run_frame(2, 1, 0.0, 12.0, 0.01, ["FNA"])[0]
    f = good.cases["FNA"].history["fna"]
    assert f["out_of_balance"] < 1e-3 and not any("out of balance" in w for w in good.am.warnings)
    monkeypatch.setattr(EL.ElasticHingeFrame, "hinge_loads", lambda self: ())
    bad = T._run_frame(2, 1, 0.0, 12.0, 0.01, ["FNA"])[0]
    g = bad.cases["FNA"].history["fna"]
    assert g["mass_share"]["UX"] == pytest.approx(1.0, abs=0.02) == f["mass_share"]["UX"]
    assert g["out_of_balance"] > R.OUT_OF_BALANCE_WARN
    assert any("FNA's vectors leave" in w and "Direct integration" in w for w in bad.am.warnings)


def test_more_modes_and_smaller_steps_come_to_one_answer():
    """The basis complete by itself: more modes than it takes change nothing; smaller steps close in on direct integration."""
    def top(dt, n=None, method="FNA"):
        m, name = T._frame(2, 1)
        T._motion(m, 12.0, T=0.7)
        if n:
            m.add_modal_case("MOD", max_modes=n)
        m.add_time_history_case("TH", [TimeHistoryLoad("Acceleration", "UX", "GM", 1.0)], method=method, damping="None", monitor_points=[name],
                                n_steps=round(4.0 / dt), dt=dt, geometric_nonlinearity="None", save_every=round(0.02 / dt),
                                **({"modal_case": "MOD"} if n else {}))
        r = analyze(m, (["MOD"] if n else []) + ["TH"])
        return np.asarray(r.time_history("TH", name, "UX")[1])
    ref = top(0.00125, method="DirectIntegration")
    big = np.abs(ref).max()
    e = [np.abs(top(dt) - ref).max() / big for dt in (0.02, 0.01, 0.005)]

    assert e[2] < e[0] and e[2] < 0.02
    a, b = top(0.005, 2), top(0.005, 12)
    assert np.abs(a - b).max() < 0.01 * big
