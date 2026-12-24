"""24 Dec 2026 (Codex's second retest on Windows, build e58c1ecdbdf9): B3 stresses of the fibers exported 1000 times too small once
the program's display units were on; C an option opened as a file; B4 the work exported; B6 a push without strength left under a
green "Finished"."""
import csv
import re

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6 import QtWidgets  # noqa: E402

import test_exports_recomputed_20261223 as EX  # noqa: E402
import test_fiber_law_told_20261223 as FL  # noqa: E402
import test_hinge_solver_retest_20261223 as X  # noqa: E402
from structstudio import analyze  # noqa: E402
from structstudio.app import forms, hinge_dialogs as HG  # noqa: E402
from structstudio.app.analysis_ui import AnalysisProgressDialog  # noqa: E402
from structstudio.app.document import Document  # noqa: E402
from structstudio.app.main import file_asked  # noqa: E402
from structstudio.app.nl_summary_dialog import NonlinearSummaryDialog  # noqa: E402
from structstudio.display_units import DisplayUnits, unit_si  # noqa: E402
from structstudio.engine.nonlinear import analysis as NA  # noqa: E402
from structstudio.model.nonlinear import HingeProperty  # noqa: E402
from structstudio.results.nonlinear_summary import series  # noqa: E402
from structstudio.units import UnitSystem  # noqa: E402
from test_fiber_hinge_independent_20261223 import _model  # noqa: E402

SHOWN = {"as the model": {}, "MPa, mm": {"section_dim": "mm", "section_area": "mm^2", "stress": "MPa", "force": "N", "moment": "kN-mm",
                                         "coordinates": "mm", "displacement": "mm"},
         "ksc, cm": {"section_dim": "cm", "section_area": "cm^2", "stress": "ksc", "force": "tonf", "moment": "tonf-m",
                     "coordinates": "m", "displacement": "mm"}}
ES = 200e9  # Pa


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def shown(monkeypatch):
    """The display units on, as the program itself has them (its main window sets them)."""
    def on(model, chosen):
        model.display_units = dict(chosen)
        monkeypatch.setitem(forms.DISPLAY, "units", DisplayUnits.of(model))
    return on


def _doc(r):
    doc = Document(r.model)
    doc.results = r
    return doc


def _read(path) -> dict:
    """The columns of an exported file in N, m, by the units their own headings name; text as it is."""
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    out = {}
    for head in rows[0]:
        m = re.fullmatch(r"(.*?) \(([^,()]*)(?:, tension \+)?\)", head)
        if m and m[2] != "tension +":
            out[m[1]] = np.array([float(x[head]) for x in rows]) * unit_si(m[2])
        elif head.startswith("Strain"):
            out["Strain"] = np.array([float(x[head]) for x in rows])
        else:
            out[head] = np.array([x[head] for x in rows])
    return out


def _exported(r, tmp_path, monkeypatch, case="PU"):
    d = HG.HingeResultsDialog(_doc(r))
    d.case.setCurrentText(case)
    path = tmp_path / "f.csv"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), ""))
    d.fibers_btn.click()
    d.reject()
    return _read(path)


@pytest.mark.parametrize("choice", list(SHOWN))
@pytest.mark.parametrize("units", [("kN", "m"), ("kN", "mm"), ("N", "mm")])
@pytest.mark.parametrize("P,ang", [(400.0, 30.0), (-150.0, 120.0), (0.0, 0.0)])
def test_the_fibers_exported_carry_the_hinges_forces(app, tmp_path, monkeypatch, shown, units, choice, P, ang):
    """By the file alone: the steel that has not yielded is at Es times its strain, the fibers together give the axial force
    and both moments of the hinge with their signs, and those hold the column's base force over its height."""
    m = _model(P=P, target=0.03)
    m.frames["F"].angle = ang
    m = m.convert_units(UnitSystem(*units))
    shown(m, SHOWN[choice])
    r = analyze(m, ["G", "PU"])
    f = _exported(r, tmp_path, monkeypatch)
    h, U = r.hinge_results("PU")[0], m.units
    N, M2, M3 = h["P"] * U.factor("force"), h["M2"] * U.factor("moment"), h["M3"] * U.factor("moment")
    F, big = f["Stress"] * f["Area"], np.hypot(M2, M3)
    assert F.sum() == pytest.approx(N, abs=1.0) and N == pytest.approx(-P * 1e3, abs=1.0)
    assert -(F @ f["Coord 2"]) == pytest.approx(M3, abs=1e-6 * big) and -(F @ f["Coord 3"]) == pytest.approx(M2, abs=1e-6 * big)
    V = abs(r.pushover_curve("PU")[-1]["BaseForce"]) * U.factor("force")
    c, s = abs(np.cos(np.radians(ang))), abs(np.sin(np.radians(ang)))
    assert abs(M3) * c + abs(M2) * s == pytest.approx(6.0 * V, rel=1e-3) or abs(M3) * s + abs(M2) * c == pytest.approx(6.0 * V, rel=1e-3)
    assert f["Area"].sum() == pytest.approx(0.16, rel=1e-9)
    # (the steel's curve is Menegotto and Pinto's, that bends towards its yield: within 1e-6 of Es up to half of it)
    el = (f["Material"] == "SD40") & (np.abs(f["Strain"]) < 0.5 * 400e6 / ES)
    assert el.any() and f["Stress"][el] == pytest.approx(ES * f["Strain"][el], rel=1e-6)
    assert len(set(f["Fiber"])) == len(f["Fiber"])  # (one number, one fiber)


@pytest.mark.parametrize("ratio,M3", [(0.0, 76.284828), (0.05, 77.263811), (0.1, 86.963221)])
def test_the_three_models_of_the_report(app, tmp_path, monkeypatch, shown, ratio, M3):
    m = FL._tension(ratio)
    shown(m, {})
    r = analyze(m, ["G", "PU"])
    f = _exported(r, tmp_path, monkeypatch)
    assert abs(f["Stress"] * f["Area"] @ f["Coord 2"]) == pytest.approx(M3 * 1e3, rel=1e-7)


def test_the_series_exported_in_other_display_units(app, tmp_path, monkeypatch, shown):
    """The other export of that day, by the same check: the display units not the model's."""
    m = EX._model()
    shown(m, {"force": "N", "coordinates": "mm", "displacement": "mm", "moment": "kN-mm"})
    r = analyze(m, ["TH"])
    d = NonlinearSummaryDialog(_doc(r))
    path = tmp_path / "s.csv"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), ""))
    d.export_series()
    d.reject()
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    col = {re.sub(r"^Joint \S+ ", "", h.rsplit(" (", 1)[0]): (h, np.array([float(x[h]) for x in rows])) for h in rows[0]}
    assert col["Base FX, structure"][0].endswith("(N)") and col["X, displacement"][0].endswith("(mm)")
    a, ag = col["X, acceleration"][1] / 1e3, col["Ground acceleration X"][1] / 1e3
    tot = col["Base FX, with the damping"][1]
    assert np.abs(tot - EX.T.MASS * 1e3 * (a + ag)).max() < 1e-4 * np.abs(tot).max()


def test_the_work_between_saved_steps_and_over_every_sub_step(monkeypatch):
    """B4: 6.8 J of 18.7 kJ between the energies exported and the base force times the displacement of the saved steps.  The
    same product over every sub-step the solver took is the energy exported - the difference is the sampling, not the solver."""
    rec, was = [], NA.TransientAnalysis._energy_step

    def note(self, u, v, F1, R1, K):
        was(self, u, v, F1, R1, K)
        rec.append((u.copy(), R1 + self.energy["_fd"]))
    monkeypatch.setattr(NA.TransientAnalysis, "_energy_step", note)
    r = analyze(EX._model(dt=0.0025), ["TH"])
    c = {n: np.array(x) for n, _u, x in series(r, "TH")}
    top = next(x for n, x in c.items() if n.endswith("X, displacement"))
    U, P = (np.vstack([np.zeros(len(rec[0][k])), *(x[k] for x in rec)]) for k in (0, 1))
    i = int(np.argmin(np.abs(U[-1] - top[-1])))
    both = (c["Energy, strain and hysteretic"][-1] + c["Energy, damping"][-1]) * 1e3
    assert len(rec) > len(top) - 1  # (steps halved where a hinge yields or the damping jumps)
    assert EX._work(P[:, i], U[:, i]) == pytest.approx(both, rel=1e-8)
    saved = EX._work(-c["Base FX, with the damping"], top) * 1e3
    assert 1e-5 < abs(saved / both - 1.0) < 1e-3


# ------------------------------------------------------------------ C: the command line
@pytest.mark.parametrize("words,path", [
    (["--no-wizard"], ""), ([], ""), (["a.ssj.json"], "a.ssj.json"), (["--no-wizard", "a.ssj.json"], "a.ssj.json"),
    (["a.ssj.json", "--no-wizard"], "a.ssj.json"), (["-platform", "offscreen"], ""), (["-platform", "offscreen", "my model.json"], "my model.json"),
    (["-style=fusion", "b.e2k"], "b.e2k"), (["--", "-odd name.json"], "-odd name.json"), (["--unknown"], "")])
def test_an_option_is_no_file(words, path):
    assert file_asked(["studio", *words]) == path


# ------------------------------------------------------------------ B6: the run window
def test_the_run_window_tells_a_push_without_strength(app):
    d = AnalysisProgressDialog(None)
    d.finish(True, "Analysis complete", 4, collapsed=[("PU", "0.07539 m")])
    assert d.percent.text() == "Collapsed on the way" and d.lost.text() == "PU: no strength from 0.07539 m"
    assert d.windowTitle().endswith("Collapsed on the way") and "Finished" not in d.log.toPlainText()
    assert "#2fb344" not in d.bar.styleSheet()
    d.close()
    d = AnalysisProgressDialog(None)
    d.finish(True, "Analysis complete", 0)
    assert d.percent.text().startswith("Finished") and d.lost.text() == "" and "#2fb344" in d.bar.styleSheet()
    d.close()


def _pushed(cap, P=1000.0):
    m = X.S.G._model(prop=X.S._typed("double", (2000.0, 300.0, 400.0)), dof="M3", axial=P, geometric="None", target=1.0)
    m.frames["F"].angle = 0.0
    for sh in ("V2", "V3"):
        m.hinge_properties[sh] = HingeProperty(sh, sh, [(0.0, 1.0)], force_sf=1.0, max_force=cap, behavior="brittle", lose_at_max=True,
                                               acceptance=(0.5, 0.8, 1.0))
        m.assign_hinge("F", sh, 0.0)
    m.load_cases["PU"].n_steps = 40
    return analyze(m, ["G", "PU"])


@pytest.mark.parametrize("cap,lost", [(30.0, True), (200.0, False)])
def test_what_the_program_makes_of_a_result(app, cap, lost):
    """The program's own way from the results to the window: told where, in the display units, and only when it is so."""
    from types import SimpleNamespace

    from structstudio.app.mainwindow import MainWindow
    r = _pushed(cap)
    r.model.display_units = {"displacement": "mm"}
    said = {}
    dlg = SimpleNamespace(add_log=lambda *_: None, finish=lambda *a, **k: said.update(k))
    me = SimpleNamespace(doc=SimpleNamespace(busy=True, set_results=lambda _r: None, model=r.model), logger=SimpleNamespace(log=lambda *_: None),
                         _set_issues=lambda *_: None, _progress_dlg=dlg, statusBar=lambda: SimpleNamespace(showMessage=lambda *a: said.update(bar=a[0])),
                         show_analysis_issues=lambda: None, case_box=SimpleNamespace(count=lambda: 0))
    me._lost_at = lambda h: MainWindow._lost_at(me, h)
    MainWindow._analysis_done(me, r)
    assert said["stopped"] == []
    if lost:
        (case, at), = said["collapsed"]
        x, unit = at.split()
        steps = r.cases["PU"].history["steps"]
        first = next(s["control"] for s in steps[1:] if abs(s["lambda"]) < 1e-6 and s["control"] > 0.01)
        assert case == "PU" and unit == "mm" and float(x) == pytest.approx(first * 1e3, rel=1e-3)
        assert said["bar"].startswith("Collapsed on the way: PU")
    else:
        assert said["collapsed"] == [] and said["bar"].startswith("Analysis complete")
