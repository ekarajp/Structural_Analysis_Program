"""(25 Dec 2026, Codex P1-02 / B5) How far an incomplete case came and why, all the time in the status bar and in every export: the
status bar said only "PU not complete".

By hand: a bar whose tension is limited to 100 kN takes 100 kN of any larger load: 100 / 150 = 66.7 %, 100 / 200 = 50 %,
100 / 111.11 = 90 %; one of 50 kN in compression under -100 kN: 50 %."""
import csv
import json
import os
import shutil
import subprocess
import sys

import pytest

pytest.importorskip("PySide6")
from PySide6 import QtCore, QtWidgets  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from structstudio import analyze  # noqa: E402
from structstudio.app.document import Document  # noqa: E402
from structstudio.app.partial_note import long_words, partial_cases, short_words  # noqa: E402
from structstudio.model import LoadCombination  # noqa: E402
from structstudio.results import share_words  # noqa: E402
from test_axial_limits_20261224 import bar  # noqa: E402

CHILD = os.environ.get("STRUCTSTUDIO_GUI_CHILD") == "1"
gui = pytest.mark.skipif(not CHILD, reason="runs in the child interpreter (test_gui_in_subprocess)")
core = pytest.mark.skipif(CHILD, reason="parent only")


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@core
def test_gui_in_subprocess():
    env = dict(os.environ, STRUCTSTUDIO_GUI_CHILD="1")
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__]
    if not env.get("DISPLAY") and shutil.which("xvfb-run"):
        cmd = ["xvfb-run", "-a", "-s", "-screen 0 1600x1000x24"] + cmd
        env.pop("QT_QPA_PLATFORM", None)
    else:
        env.setdefault("QT_QPA_PLATFORM", "offscreen")
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    lines = [ln for ln in (proc.stdout + proc.stderr).splitlines() if "WARN|" not in ln]
    assert "passed" in proc.stdout and "failed" not in proc.stdout and "error" not in proc.stdout.lower(), "\n".join(lines[-60:])


def _run(load=150.0, units="kN m", **k):
    m = bar(units, control="Load", load=load, n=8, **k)
    return m, analyze(m, ["PU"])


@core
@pytest.mark.parametrize("units", ("kN m", "kN mm", "N mm"))
@pytest.mark.parametrize("load,share", ((150.0, 2 / 3), (200.0, 0.5), (1000 / 9, 0.9), (100.05, 100 / 100.05), (-100.0, 0.5)))
def test_the_share_of_a_load_by_hand(load, share, units):
    m, r = _run(load, units)
    c = r.completion("PU")
    lim = 100.0 if load > 0 else 50.0
    assert (c["state"], c["cause"], c["quantity"]) == ("stopped", "limit", "force")
    assert c["share"] == pytest.approx(share, abs=2e-4)
    assert c["asked"] == pytest.approx(abs(load) * 1e3, rel=1e-9)
    assert c["reached"] == pytest.approx(lim * 1e3, rel=2e-3)
    assert short_words(c) == f"PU {share_words(c['share'])} (axial limit)"
    assert "100 %" not in short_words(c)
    assert r.partial("PU")["PU"].startswith(f"stopped early at {share_words(c['share'])} of what was asked - at a member's axial limit")


@core
def test_words_in_the_units_shown():
    m, r = _run()
    assert long_words(r.completion("PU"), m) == \
        "PU: stopped early at 66.7 % of what was asked, 100 / 150 kN - at a member's axial limit (physical)"


@core
def test_a_whole_case_says_nothing():
    for load in (100.0, 90.0):
        m, r = _run(load)
        assert r.completion("PU")["state"] == "complete" and r.partial("PU") == {} and partial_cases(r) == []


@core
@pytest.mark.parametrize("x,t", ((0.99971, "over 99.9 %"), (0.9994, "99.9 %"), (0.0, "0 %"), (0.123456, "12.3 %"), (0.5, "50 %")))
def test_never_a_hundred_for_less(x, t):
    assert share_words(x) == t


def _cut(r, case, k, cause):
    """``case`` as if it had ended after its k-th step for ``cause``."""
    h = r.cases[case].history
    h["steps"], h["failed"], h["failure"] = h["steps"][:k], "the end", {"cause": cause}
    return r.completion(case)


@core
def test_displacement_rotation_and_a_case_that_goes_on():
    """5 of 10 equal steps: half way - to 5 mm from 0, and to -5 mm from where the case before ended (+5 mm): at 0."""
    m = bar(target=0.005, back=-0.005)
    r = analyze(m, ["PU", "PB"])
    a = _cut(r, "PB", 5, "iterations")
    assert a["share"] == pytest.approx(0.5) and a["cause"] == "numerical" and a["quantity"] == "length"
    assert a["asked"] == pytest.approx(-0.005) and a["reached"] == pytest.approx(0.0, abs=1e-12)
    assert short_words(a) == "PB 50 % (no convergence)" and long_words(a, m).split(" - ")[0].endswith("/ -0.005 m")
    from test_pushover_curve_signed_20261224 import _cantilever
    m, n = _cantilever((0, 1.0, 0), to=0.02, n=8), "PU"
    r = analyze(m, [n])
    c = _cut(r, n, len(r.cases[n].history["steps"]) // 2, "mechanism")
    assert c["quantity"] == "angle" and "0.01 / 0.02 rad" in long_words(c, m) and "mechanism" in short_words(c) and c["share"] == pytest.approx(0.5)


@core
def test_loads_that_go_on_from_a_case_count_their_own_share():
    """40 kN on, then 120 kN more: the bar takes 60 of the 120: 50 %, 60 / 120 kN."""
    m = bar(control="Load", load=1.0, n=8)
    m.load_cases["PU"].loads = {"P": 40.0}
    m.add_nonlinear_static_case("PB", {"P": 120.0}, initial_case="PU", n_steps=8, control="Load")
    r = analyze(m, ["PU", "PB"])
    c = r.completion("PB")
    assert c["share"] == pytest.approx(0.5, abs=2e-4) and c["reached"] == pytest.approx(60e3, rel=2e-3) and c["asked"] == pytest.approx(120e3)
    assert r.completion("PU")["state"] == "complete"


@core
def test_a_share_that_cannot_be_told_is_not_made_up():
    m, r = _run()
    r.cases["PU"].history["steps"][-1]["lambda"] = None
    c = r.completion("PU")
    assert c["share"] is None and "how far is not known" in c["text"] and "%" not in short_words(c) and "%" not in long_words(c, m)


@core
def test_the_kinds_are_told_apart():
    from structstudio.engine.nonlinear.monitor import CAUSES, KINDS
    assert set(CAUSES) == set(KINDS)
    m, r = _run()
    got = {k: short_words(_cut(r, "PU", 3, k)).split("(")[1] for k in ("axial limit", "iterations", "mechanism", "hinge failed", "undecided")}
    assert len(set(got.values())) == 5


@core
def test_the_exports_tell_it_in_the_rows(app, tmp_path):
    from structstudio.app.panels import INCOMPLETE, ResultsPanel, export_rows
    m, r = _run()
    m.load_combinations["C1"] = LoadCombination("C1").add("PU", 1.0)
    m.add_linear_static_case("L", {"P": 1.0})
    d = Document(m)
    d.results = analyze(m, ["PU", "L"])
    p = ResultsPanel(d)
    p.show()
    p._on_change("results")
    import openpyxl
    for case, told in (("PU", True), ("C1", True), ("L", False)):
        p.case_box.setCurrentText(case)
        p.refresh()
        f, x = str(tmp_path / f"{case}.csv"), str(tmp_path / f"{case}.xlsx")
        rows = list(p._rows.iter_rows()) if hasattr(p._rows, "iter_rows") else list(p._rows)
        export_rows(rows, f, info=p.export_info())
        export_rows(rows, x, info=p.export_info())
        got = list(csv.DictReader(open(f, encoding="utf-8")))
        assert got and (INCOMPLETE in got[0]) is told, case
        ws = openpyxl.load_workbook(x).worksheets[0]
        assert (INCOMPLETE in [c.value for c in ws[1]]) is told
        if told:
            assert all("66.7 %" in g[INCOMPLETE] and "axial limit" in g[INCOMPLETE] for g in got)
            assert "66.7 %" in ws.cell(2, ws.max_column).value
        meta = json.load(open(f + ".meta.json", encoding="utf-8"))
        assert ("partial" in meta["results"]) is told
    p.close()


@core
def test_the_status_of_the_case_shown():
    m, r = _run()
    m.add_linear_static_case("L", {"P": 1.0})
    m.load_combinations["C1"] = LoadCombination("C1").add("PU", 1.0)
    d = Document(m)
    d.results = analyze(m, ["PU", "L"])
    assert d.results_status() == d.results_status("PU") == d.results_status("C1") == ("stopped", "Incomplete: PU 66.7 % (axial limit)")
    code, text = d.results_status("L")
    assert code == "stopped_other" and text.startswith("Results: current") and "PU 66.7 %" in text


# ------------------------------------------------------------------ the real window
@gui
def test_the_status_bar_after_the_message_is_gone(app, tmp_path):
    from structstudio.app.mainwindow import MainWindow
    m = bar(control="Load", load=150.0, n=8)
    m.add_linear_static_case("L", {"P": 1.0})
    m.add_nonlinear_static_case("OK", {"P": 0.5}, control="Load", n_steps=4)
    for q in m.points.values():
        q.restraints = q.restraints or [False] * 6
    w = MainWindow(Document(m), QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.IniFormat))
    w.show()
    app.processEvents()
    r = analyze(w.doc.model, ["PU", "L", "OK"])
    w._analysis_done(r)
    app.processEvents()
    assert "PU 66.7 % (axial limit)" in w.statusBar().currentMessage()
    w.statusBar().clearMessage()  # (as after its 10 seconds)
    lab = w.results_label
    for case, red in (("PU", True), ("L", False), ("OK", False), ("PU", True)):
        w.case_box.setCurrentText(case)
        app.processEvents()
        assert lab.isVisible() and "PU 66.7 % (axial limit)" in lab.text()
        assert lab.text().startswith("Incomplete" if red else "Results: current") and ("c0392b" in lab.styleSheet()) is red
        assert "100 / 150 kN" in lab.toolTip() and "axial limit" in lab.toolTip()
    # saved, opened again: results are not kept in the file - none, and no word of the earlier case
    p = tmp_path / "x.ssj.json"
    w.doc.save(str(p))
    w.doc.open(str(p))
    app.processEvents()
    assert w.doc.results is None and "66.7" not in lab.text()
    w._analysis_cancelled()  # (a run cancelled leaves none either, and says so)
    assert "cancelled" in w.statusBar().currentMessage() and "%" not in lab.text()
    w.doc.dirty = False
    w.views.finalize()
    w.close()
    w.deleteLater()
    app.processEvents()
