"""23 Dec 2026 (Codex P1-02, P2-01, P2-02, P3-03): results told for what they are - over its strength and still carrying, or lost;
stopped by the structure or by the solution - the same in every window; numbers typed and pasted; windows on their screen."""
import csv
import dataclasses
import json
import math

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6 import QtCore, QtGui, QtTest, QtWidgets  # noqa: E402

import test_hinge_surfaces_independent_20261223 as S  # noqa: E402
import test_time_history_independent_20261223 as T  # noqa: E402
from structstudio import analyze  # noqa: E402
from structstudio.app import dialogs as D  # noqa: E402
from structstudio.app import fit  # noqa: E402
from structstudio.app import hinge_colours as HC  # noqa: E402
from structstudio.app import hinge_dialogs as HG  # noqa: E402
from structstudio.app import scene  # noqa: E402
from structstudio.app.document import Document  # noqa: E402
from structstudio.app.nl_summary_dialog import NonlinearSummaryDialog  # noqa: E402
from structstudio.model import Model  # noqa: E402
from structstudio.model.base import ModelError  # noqa: E402
from structstudio.model.nonlinear import HingeProperty  # noqa: E402
from structstudio.results.nonlinear_summary import summary  # noqa: E402
from structstudio.units import UnitSystem  # noqa: E402
from test_auto_hinge_options_20261222 import _mixed  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _doc(r):
    d = Document(r.model)
    d.results = r
    return d


def _said(r, case):
    out = {}
    for g, n, x, _u in summary(r, case):
        out[n] = x
    return out


@pytest.fixture(scope="module")
def kept():
    return S._push(S.G._brittle(False, 1.0), 0.0, 500.0, target=0.2, n=20)


@pytest.fixture(scope="module")
def lost():
    return S._push(S.G._brittle(True, 1.0), 0.0, 500.0, target=0.6)


# ------------------------------------------------------------------ P1-02
def test_over_its_strength_and_still_carrying_is_not_elastic(app, kept):
    """State A to B (no curve: it never yields), status >CP, D/C 1.45 - grey and counted as elastic before, in the table, the
    graph and the model window."""
    h = kept.hinge_results("PU")[0]
    assert (h["State"], h["Performance"], h["Strength"]) == ("A to B", ">CP", "Exceeded, carries") and abs(h["Force"]) > 400
    assert HC.category("performance", h["State"], h["Performance"]) == ">CP" and HC.counts("performance", [h]) == {">CP": 1}
    assert HC.category("state", h["State"], h["Performance"]) is None and HC.counts("state", [h]) == {"A to B": 1}
    marks, shown = scene.hinge_marks(kept.model, kept, "PU", 1.0, scheme="performance")
    assert [m[0] for m in marks] == [">CP"] and len(shown) == 1
    d = HG.HingeResultsDialog(_doc(kept))
    d.case.setCurrentText("PU")
    cols = [d.table.horizontalHeaderItem(i).text() for i in range(d.table.columnCount())]
    row = dict(zip(cols, (d.table.item(0, i).text() for i in range(len(cols)))))
    assert (row["State"], row["Status"], row["Strength"]) == ("A to B", ">CP", "Exceeded, carries") and float(row["D/C"]) > 1.4
    red = HG.PERF_COLOURS[">CP"]
    assert d.table.item(0, cols.index("Status")).foreground().color() == red == d.table.item(0, cols.index("Strength")).foreground().color()
    assert "elastic (A to B) 0" in d.summary.text() and "strength exceeded, still carrying 1: FH1" in d.summary.text()
    assert all(d.table.horizontalHeaderItem(cols.index(c)).toolTip() for c in ("State", "Status", "D/C", "Strength"))
    got = d.export_list()[0]
    assert (got["State"], got["Status"], got["Strength"]) == ("A to B", ">CP", "Exceeded, carries")
    d.only.setChecked(True)
    assert d.table.rowCount() == 1
    d.reject()


def test_under_io_it_is_elastic(kept):
    h = kept.hinge_results("PU", 0)[0]
    assert h["Strength"] == "Holds" and HC.category("performance", h["State"], h["Performance"]) in (None, "IO to LS")


def test_a_hinge_of_a_curve_is_told_as_before():
    r = S._push(S._epp("ASCE 41-17 Eq 9-7", yield_from_member=True), target=1.0)
    h = r.hinge_results("PU")[0]
    assert "Strength" not in h and h["State"] == "B to C" and HC.elastic("A to B", "<IO") and not HC.elastic("B to C", "<IO")


def test_stopped_by_a_collapse_and_said_so(app, lost):
    got = _said(lost, "PU")
    assert got["Result"] == "Stopped early" and got["Kind"] == "Collapse (physical)" and "force controlled" in got["Because"]
    assert got["Asked, UX of Z"] == 0.6 and 0.1 < got["Reached"] < 0.2 and got["Steps completed"] < got["Steps asked"] == 30
    assert got["Strength: lost"] == 1 and got["Largest load factor"] == pytest.approx(50.0, rel=1e-6)
    d = NonlinearSummaryDialog(_doc(lost), case="PU")
    texts = [d.tree.topLevelItem(i).text(0) for i in range(d.tree.topLevelItemCount())]
    assert texts == ["Completion", "Solution", "Hinges"] and d.tree.topLevelItem(0).child(0).text(1) == "Stopped early"
    d.reject()


def test_stopped_for_no_convergence_is_not_called_a_collapse(monkeypatch):
    from structstudio.engine.nonlinear import analysis as NA

    def step(self, dt, t_end=None):
        if self.t > 0.5:
            raise ModelError("NONCONVERGENCE", "Time step did not converge")
        return was(self, dt, t_end)
    was = NA.TransientAnalysis.step
    monkeypatch.setattr(NA.TransientAnalysis, "step", step)
    got = _said(T.studio(zeta=0.05)[0], "TH")
    assert got["Kind"] == "No convergence (numerical)" and 0.5 < got["Reached"] < 0.53 and got["Asked"] == 6.0


def _columns(second):
    """A column on a hinge that breaks for good; ``second``: one without a hinge beside it, tied to it at the top."""
    from structstudio.model.nonlinear import TimeHistoryLoad
    m, top = T._cantilever(T.MY)
    m.hinge_properties["H"] = T._brittle()
    if second:
        c = m.frames["COL"]
        base = m.points[c.point_i]
        a, b = m.add_point(base.x + 4.0, base.y, base.z), m.add_point(top.x + 4.0, top.y, top.z)
        a.restraints = base.restraints
        m.add_frame(a.name, b.name, c.section, "K2")
        m.add_frame(top.name, b.name, c.section, "TIE")
    T._motion(m, 40.0)
    m.add_time_history_case("TH", [TimeHistoryLoad("Acceleration", "UX", "GM", 1.0)], n_steps=300, dt=0.01, damping="None",
                            geometric_nonlinearity="None", monitor_points=[top.name])
    return m


@pytest.mark.parametrize("second,kind,words", [
    (False, "Collapse (physical)", "nothing holds the structure"),
    (True, "No convergence after a strength loss (not decided)", "of the stiffness left without them")])
def test_a_collapse_only_when_nothing_holds_the_structure(monkeypatch, second, kind, words):
    """The hinge breaks and the solution stops there (by hand).  The column alone: a collapse.  With the one beside it standing:
    no more is said than that it did not converge."""
    from structstudio.engine.nonlinear import analysis as NA
    from structstudio.engine.nonlinear import monitor as MON
    if second:  # (left alone, the case runs to its end)
        assert _said(analyze(_columns(True), ["TH"]), "TH")["Result"] == "Complete"
    was, seen = NA.TransientAnalysis.step, []

    def step(self, dt, t_end=None):
        if any(h["state"] == ">E" for h in MON.stressed_hinges(self.dom, 0)):
            seen.append(MON.least_stiffness(self.dom, lost_only=True))
            raise ModelError("NONCONVERGENCE", "Time step did not converge")
        return was(self, dt, t_end)
    monkeypatch.setattr(NA.TransientAnalysis, "step", step)
    got = _said(analyze(_columns(second), ["TH"]), "TH")
    assert got["Result"] == "Stopped early" and got["Kind"] == kind and words in got["Because"]
    assert "lost the strength before it" in got["Because"]
    assert seen[0] > 0.1 if second else abs(seen[0]) < MON.NOTHING_LEFT / 5


def test_the_least_stiffness_by_both_solvers(monkeypatch):
    """Small and large structures are solved in two ways: the same answer, 1 while nothing has yielded."""
    import scipy.linalg

    from structstudio.engine.nonlinear import analysis as NA
    from structstudio.engine.nonlinear import monitor as MON
    was, seen = NA.TransientAnalysis.step, []

    def step(self, dt, t_end=None):
        d, n = self.dom, len(seen)
        if n < 40:
            got = MON.least_stiffness(d)
            K0 = d.initial_stiffness().toarray()
            Kt = d.resisting(d.u)[1].toarray()
            d.revert()
            one = scipy.linalg.eigvals(Kt, K0).real.min()
            seen.append((got, one))
        return was(self, dt, t_end)
    monkeypatch.setattr(NA.TransientAnalysis, "step", step)
    analyze(_columns(True), ["TH"])
    a = np.array(seen)
    assert a[0] == pytest.approx([1.0, 1.0], abs=1e-6) and a[:, 0] == pytest.approx(a[:, 1], abs=1e-6)


def test_the_run_window_does_not_say_finished(app):
    from structstudio.app.analysis_ui import AnalysisProgressDialog
    for stopped, words in (([], "Finished"), (["PU"], "Stopped early: PU")):
        d = AnalysisProgressDialog(None)
        d.finish(True, "Analysis ended", 0, stopped=stopped)
        assert d.percent.text().startswith(words) and words.split(":")[0] in d.windowTitle()
        d.close()


def test_the_pushover_window_says_how_far(app, lost):
    d = HG.PushoverCurveDialog(_doc(lost))
    d.case.setCurrentText("PU")
    assert "Stopped early" in d.steps_info.text() and "of 0.6" in d.steps_info.text()
    d.reject()


# ------------------------------------------------------------------ P3-03
def test_the_summary_of_a_time_history(app, tmp_path, monkeypatch):
    r, _u, F = T.studio("tangent", 0.05)
    got = _said(r, "TH")
    assert got["Result"] == "Complete" and got["Asked"] == got["Reached"] == 6.0 and got["Steps halved for a hinge's change"] > 0
    assert got["Input"] == pytest.approx(got["Strain and hysteretic"] + got["Damping"] + got["Kinetic at the end"], rel=1e-6)
    assert got["Largest base FX, with the damping"] >= np.abs(F).max() * (1 - 1e-9) > got["Largest base FX, structure"]
    assert got["Stiffness"] == "KT (tangent stiffness)" and got["Error, of the largest"] < 1e-4
    fna = _said(T.studio(method="FNA")[0], "TH")
    assert fna["Vectors"] >= 2 and fna["Hinges"] == 1 and fna["Mass moved, UX"] == pytest.approx(100.0)
    d = NonlinearSummaryDialog(_doc(r))
    path = tmp_path / "case.csv"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), ""))
    assert d.export() == str(path)
    rows = {x["Item"]: x for x in csv.DictReader(open(path, encoding="utf-8-sig"))}
    assert float(rows["Input"]["Value"]) == pytest.approx(got["Input"], rel=1e-9) and rows["Input"]["Unit"]
    info = json.loads((tmp_path / "case.csv.meta.json").read_text(encoding="utf-8"))
    assert len(info["build"]) == 12 and info["case_settings"]["dt"] == 0.01 and info["hinge_settings"]["damping_stiffness"] == "tangent"
    d.reject()


def test_the_hinges_exported_are_traced_back(app, kept, tmp_path, monkeypatch):
    d = HG.HingeResultsDialog(_doc(kept))
    d.case.setCurrentText("PU")
    d.scope.setCurrentIndex(1)
    path = tmp_path / "h.csv"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), ""))
    d.export()
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    assert len(rows) == 20 and float(rows[-1]["Demand / capacity"]) > 1.4
    info = json.loads((tmp_path / "h.csv.meta.json").read_text(encoding="utf-8"))
    assert info["case"] == "PU" and info["case_settings"]["target_displacement"] == 0.2 and info["units"]["force"] == "kN"
    d.reject()


@pytest.mark.parametrize("wrong,words", [
    (dict(points=[(0.0, 100.0), (0.02, 110.0), (0.01, 120.0)]), "less than that of the one before"),
    (dict(points=[(0.0, 0.0), (0.02, 110.0)]), "must be over 0"),
    (dict(points=[(0.0, 100.0), (0.02, 110.0)], points_neg=[(0.0, 100.0), (0.02, 110.0), (0.0, 1.0)]), "negative side")])
def test_a_curve_that_is_none_is_refused(wrong, words):
    """(Before: a rotation going back was moved forward unsaid, no yield force stopped the case for "no convergence".)"""
    with pytest.raises(Exception, match=words):
        S._push(HingeProperty("H", "M3", force_sf=1.0, deformation_sf=1.0, **wrong), target=0.1, n=2)
    with pytest.raises(Exception, match="over 0"):
        S._push(S._typed("double", (2000.0, -400.0, 400.0)), target=0.1, n=2)


def test_fibers_twice_in_one_place_are_said():
    from test_fiber_hinge_independent_20261223 import _model as fiber, _push as go
    m = fiber(typed=True, n=2, target=0.001)
    m.hinge_properties["H"].fibers += [list(f) for f in m.hinge_properties["H"].fibers[:3]]
    assert any("3 of its fibers are at the place of another" in w for w in go(m)[0].am.warnings)


# ------------------------------------------------------------------ P2-02: numbers, files, units
def _fibers(app, monkeypatch):
    said = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a, **k: said.append(a[2]))
    return HG.FibersDialog(Document(_mixed()), None, [], "F"), said


@pytest.mark.parametrize("text", ["0.001\t0.1\t-0.25\tST", "0,001\t0,1\t-0,25\tST", "0,001;0,1;-0,25;ST", "0.001, 0.1, -0.25, ST",
                                  "0.001 0.1 -0.25 ST", "0,001 0,1 -0,25 ST", "1e-3\t1E-1\t-0.25\tST"])
def test_a_row_pasted_from_any_sheet(app, monkeypatch, text):
    """(Before: 0,001 with the comma as decimal sign was read as 1 - an area a thousand times too large, unsaid.)"""
    d, said = _fibers(app, monkeypatch)
    d.take(text)
    assert d.fibers() == [[-0.25, 0.1, 0.001, "ST"]] and not said
    d.reject()


def test_a_sheet_with_the_comma_as_decimal_sign_all_through(app, monkeypatch):
    d, _said_ = _fibers(app, monkeypatch)
    d.take("1,234\t0,25\t2,5\tST\n1,5\t1,125\t0\tST")
    assert d.fibers() == [[2.5, 0.25, 1.234, "ST"], [0.0, 1.125, 1.5, "ST"]]
    d.set_fibers([])
    d.take("1,234.5\t2,000\t10\tST")  # (thousands)
    assert d.fibers() == [[10.0, 2000.0, 1234.5, "ST"]]
    d.reject()


def test_rows_that_are_none_are_said_and_left_out(app, monkeypatch):
    d, said = _fibers(app, monkeypatch)
    d.take("area\tz\ty\nnan\t0\t0\tST\n0.001\tinf\t0\tST\n0.001\t0.1\n\n1 2\t0\t0\tST\n0.002\t0.1\t0.2\tST")
    assert d.fibers() == [[0.2, 0.1, 0.002, "ST"]] and said and said[0].startswith("5 row(s) not read")
    for area in ("0", "-0.001", ""):
        said.clear()
        d.tab.item(0, 0).setText(area)
        d.accept()
        assert said and d.result() != QtWidgets.QDialog.Accepted
    d.reject()


def test_five_thousand_rows(app, monkeypatch):
    import time
    d, said = _fibers(app, monkeypatch)
    rows = [f"{1e-5 * (1 + i % 7)}\t{(i % 100) / 500 - 0.1}\t{(i // 100) / 250 - 0.1}\tST" for i in range(5000)]
    t = time.perf_counter()
    d.take("\n".join(rows))
    assert time.perf_counter() - t < 20.0 and d.tab.rowCount() == 5000 and not said
    assert sum(f[2] for f in d.fibers(strict=True)) == pytest.approx(sum(1e-5 * (1 + i % 7) for i in range(5000)), rel=1e-6)
    d.reject()


@pytest.mark.parametrize("text,value", [("12,5", 12.5), ("1,234", 1234.0), ("1.234", 1.234), ("0,020", 0.02), ("-1e-3", -0.001)])
def test_a_number_typed(text, value):
    assert HG.typed_number(text) == pytest.approx(value, rel=1e-12)


@pytest.mark.parametrize("text", ["", "nan", "inf", "1..2", "1,23,4", "abc", "1 5"])
def test_what_is_no_number(text):
    with pytest.raises(ValueError):
        HG.typed_number(text)


def _hinged(app):
    m = _mixed()
    m.hinge_properties["I"] = dataclasses.replace(S._typed("double", (2000.0, 300.0, 400.0)), name="I")
    m.hinge_properties["FC"] = dataclasses.replace(S.G._brittle(True, 0.75), name="FC")
    m.options.hinge_damping, m.options.hinge_damping_f0 = "mixed", 0.25
    m.assign_hinge("C0", "I", 0.0)
    return Document(m)


def test_saved_opened_undone_and_done_again(app, tmp_path):
    d = _hinged(app)
    path = str(tmp_path / "h.ssj.json")
    d.save(path)
    e = Document(Model("x", "kN m"))
    e.open(path)
    for m in (e.model, Model.from_json(path)):
        for n in ("I", "FC"):  # (as written: a list or a tuple of the same numbers)
            assert json.dumps(dataclasses.asdict(m.hinge_properties[n]), sort_keys=True) == \
                json.dumps(dataclasses.asdict(d.model.hinge_properties[n]), sort_keys=True)
        assert (m.options.hinge_damping, m.options.hinge_damping_f0) == ("mixed", 0.25)
    w = HG.HingeAnalysisDialog(e)
    w.damp["initial"].click()
    w.accept()
    assert e.model.options.hinge_damping == "initial"
    e.undo()
    assert (e.model.options.hinge_damping, e.model.options.hinge_damping_f0) == ("mixed", 0.25)
    e.redo()
    assert e.model.options.hinge_damping == "initial"
    for leave in ("reject", "escape", "close"):
        w = HG.HingeAnalysisDialog(e)
        w.show()
        w.damp["tangent"].click()
        QtTest.QTest.keyClick(w, QtCore.Qt.Key_Escape) if leave == "escape" else getattr(w, leave)()
        assert e.model.options.hinge_damping == "initial" and not w.isVisible()


@pytest.mark.parametrize("units", ["kip ft", "N mm", "kgf cm"])
def test_other_units_the_same_hinge(units):
    """A push in other units: the same forces and displacements."""
    for prop in (S.G._brittle(True, 0.75), S._typed("circular", (2000.0, 300.0, 400.0)), S._after_e("M3", S.CURVE)):
        m = S.G._model(prop=prop, dof="M3", axial=0.0, geometric="None", target=0.3)
        m.frames["F"].hinge_no_drop = False
        m.load_cases["PU"].n_steps = 12
        a = analyze(m, ["PU"])
        f, u = units.split()
        k = m.copy() if hasattr(m, "copy") else Model.from_dict(m.to_dict())
        k.convert_units(UnitSystem(f, u))
        b = analyze(k, ["PU"])
        kf, ku = k.units.factor("force") / m.units.factor("force"), k.units.factor("length") / m.units.factor("length")
        x, y = (np.array([(q["Displacement"], q["BaseForce"]) for q in r.pushover_curve("PU")]) for r in (a, b))
        assert y * (ku, kf) == pytest.approx(x, rel=1e-6, abs=1e-6 * np.abs(x).max())


def test_the_results_go_when_the_hinges_change(app):
    """Locked: refused while the lock is kept (results and model as they were); unlocked: changed, and the results gone."""
    r = S._push(S._epp("ASCE 41-17 Eq 9-7", yield_from_member=True), target=0.1, n=2)
    d = Document(r.model)
    d.set_results(r)

    def change(m):
        m.hinge_properties["H"].rigid_factor *= 2.0
    was = r.model.hinge_properties["H"].rigid_factor
    d.ask_unlock = lambda: False
    with pytest.raises(ModelError, match="locked"):
        d.edit(change)
    assert d.results is r and d.model.hinge_properties["H"].rigid_factor == was
    d.ask_unlock = lambda: True
    d.edit(change)
    assert d.results is None and d.model.hinge_properties["H"].rigid_factor == 2.0 * was
    assert d.results_status()[0] != "current"


def test_an_older_file_names_what_to_run_again():
    """Schema 2.18: the cases whose results change though nothing in the file does."""
    m = _hinged(None).model
    m.assign_hinge("C6", "FC", 0.0)
    ell = dataclasses.replace(S._typed("circular", (2000.0, 300.0, 400.0)), name="ELL")
    m.hinge_properties["ELL"] = ell
    m.assign_hinge("B0", "ELL", 0.0)
    d = json.loads(m.to_json())
    assert d["schema_version"] == "2.23" and not Model.from_dict(json.loads(json.dumps(d))).older_hinges
    d["schema_version"] = "2.17"
    said = " ".join(Model.from_dict(d).older_hinges)
    assert "ellipses now" in said and "ELL" in said
    r, _u, _F = T.studio(prop=T._brittle())
    e = json.loads(r.model.to_json())
    e["schema_version"] = "2.17"
    said = Model.from_dict(e).older_hinges
    assert len([x for x in said if x.startswith("Time histories now follow") and x.endswith("TH")]) == 1
    p = json.loads(S.G._model(prop=S.G._brittle(True, 1.0), dof="M3", axial=0.0, geometric="None", target=0.3).to_json())
    p["schema_version"] = "2.17"
    assert any("end at their target" in x and "PU" in x for x in Model.from_dict(p).older_hinges)
    p["frames"]["F"]["hinges"] = []  # (no hinge: nothing to tell)
    assert Model.from_dict(p).older_hinges == []


def test_a_property_copied_and_deleted(app, monkeypatch):
    d = _hinged(app)
    said = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", lambda *a, **k: said.append(a[2]))
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a, **k: QtWidgets.QMessageBox.Yes)
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a, **k: said.append(a[2]))
    w = HG.HingeListDialog(d)
    w._fill("I")
    monkeypatch.setattr(HG.HingeListDialog, "_edit", lambda self, name: True)
    n = set(w.props)
    w.copy()
    new = (set(w.props) - n).pop()
    assert dataclasses.replace(w.props[new], name="I") == w.props["I"] and w.props[new] is not w.props["I"]
    w._fill("I")
    w.delete()  # (assigned to C0)
    assert "I" in w.props and said
    w._fill(new)
    w.delete()
    assert new not in w.props
    w.reject()


def test_circular_and_back_keeps_the_curves(app):
    """Codex P3-02: typed at 0 and 90 degrees, made circular (one curve) and back."""
    m = _mixed()
    d = HG.InteractingHingeDialog(Document(m), None, "I", {"I": HG.default_hinge("I", "user", "IPMM", m.units)})
    d.a_edit.setText("0, 90")
    d.a_edit.editingFinished.emit()
    before = [dict(c) for c in d.curves]
    assert len(before) == 2
    d.circ.click()
    assert d.symmetry() == "circular" and len({c["angle"] for c in d.curves}) == 1
    d.circ.click()
    assert d.symmetry() == "" and [c["angle"] for c in d.curves] == [c["angle"] for c in before]
    assert [c["points"] for c in d.curves] == [c["points"] for c in before]
    d.reject()


# ------------------------------------------------------------------ P2-01
ROOMS = [(w, h - 48, s) for w, h in ((1366, 768), (1600, 900), (1920, 1080), (2560, 1440), (3840, 2160)) for s in (1.0, 1.25, 1.5, 1.75, 2.0)]


@pytest.mark.parametrize("w,h,scale", ROOMS)
def test_load_cases_fit_every_screen(app, monkeypatch, w, h, scale):
    """820 x 520 at 1366 x 768, 150 % before: 35 below the screen."""
    room = QtCore.QRect(0, 0, int(w / scale), int(h / scale)).adjusted(16, 16, -16, -16)
    monkeypatch.setattr(fit, "available_rect", lambda _w: room)
    m = _mixed()
    m.add_time_history_function("GM", [0, 0.01, 0.02, 0.03], [0, 0.1, -0.1, 0])
    d = D.DefineDialog(Document(m), "load_cases", "Load Cases", D.static_case_factory)
    d.show()
    for i, kind in enumerate(("direct integration", "FNA")):
        d.add_named(f"TH{i}", f"Time History ({kind})")
        app.processEvents()
        assert d.width() <= room.width() and d.height() <= room.height(), (d.size(), room)
        bb = d.findChildren(QtWidgets.QDialogButtonBox)[-1]
        assert d.rect().contains(QtCore.QRect(bb.mapTo(d, QtCore.QPoint(0, 0)), bb.size()))
    d.reject()


def test_the_guard_keeps_any_window_on_its_screen(app, monkeypatch):
    """The program's own (installed in main): a window that sees to nothing itself, larger than the screen and placed off it."""
    room = QtCore.QRect(0, 0, 600, 400)
    monkeypatch.setattr(fit, "available_rect", lambda _w: room)
    guard = fit.ScreenGuard()
    app.installEventFilter(guard)
    try:
        d = QtWidgets.QDialog()
        v = QtWidgets.QVBoxLayout(d)
        for i in range(30):
            v.addWidget(QtWidgets.QLineEdit(str(i)))
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok)
        v.addWidget(bb)
        d.setMinimumSize(700, 700)
        d.move(5000, 5000)
        d.show()
        for _ in range(3):
            app.processEvents()
        assert d.width() <= 600 and d.height() <= 400 and d._scroll_area is not None
        assert d.rect().contains(QtCore.QRect(bb.mapTo(d, QtCore.QPoint(0, 0)), bb.size()))
        assert room.contains(d.frameGeometry())
        d.reject()
        m = QtWidgets.QMessageBox()  # (left to Qt)
        m.show()
        app.processEvents()
        assert getattr(m, "_scroll_area", None) is None
        m.reject()
    finally:
        app.removeEventFilter(guard)


def test_main_installs_the_guard():
    import inspect

    from structstudio.app import main
    text = inspect.getsource(main.main)
    assert "fit.install_guard(app)" in text and "shut_down(app, windows, background)" in text
    assert math.isfinite(1.0) and QtGui is not None
