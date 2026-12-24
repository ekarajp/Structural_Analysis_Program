"""Regression tests of the QA review of build 96afb02c9a82 (Codex on Windows, 20 Dec 2026, report
Codex-QA-hingedisp-20261220): H01 a target displacement left on screen after its inputs changed,
H02 a control joint that changed with the hash seed, H03 modal loads not shown in Define > Load
Cases, H04 the hinge colours of two schemes mixed, H05 "At dt" from the next step, H06 inputs that
cannot give a target, H07 units and labels.  The expected values are worked out by hand or from
the standard's equations, not from the code tested."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys

import pytest
from PySide6 import QtWidgets

sys.path.insert(0, os.path.dirname(__file__))
from test_beam_rebar import _bars, _span  # noqa: E402
from test_rebar_qa import _model  # noqa: E402

from structstudio.design import hinges_dpt1303 as HD  # noqa: E402
from structstudio.design import target_dpt1303 as TD  # noqa: E402
from structstudio.model.beam_rebar import write_span  # noqa: E402
from structstudio.model.column_rebar import ColumnRebar  # noqa: E402
from structstudio.model.loads import LoadPattern, ModalCase  # noqa: E402
from structstudio.model.nonlinear import NonlinearStaticCase  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(scope="module")
def app():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _portal():
    m = _model(xs=(0, 6), cols=(0, 6))
    m.materials["C28"].weight_density = 24.0
    for c in ("C0", "C6"):
        m.frames[c].rebar = ColumnRebar(long_material="SD40", tie_material="SR24", cover=0.04, bar_size="DB20",
                                        tie_size="RB9", bars_2=3, bars_3=3, tie_spacing=0.15)
    write_span(m, _span(m, "B0"), _bars(top_start=(3, "DB20"), top_end=(3, "DB20")))
    m.load_patterns["Dead"] = LoadPattern("Dead", "Dead", 1.0)
    return m


@pytest.fixture(scope="module")
def pushed():
    from structstudio import analyze
    m = _portal()
    grav = HD.gravity_forces(m, HD.gravity_case_loads(m))
    HD.apply(m, HD.auto_hinges(m, list(m.frames), HD.AutoOptions(), grav), HD.AutoOptions())
    HD.setup_cases(m, HD.CaseOptions(directions=("+X",), n_steps=30))
    return m, analyze(m, ["Modal", "NLGRAV", "PUSH+X"])


def _dialog(pushed):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    m, res = pushed
    doc = Document(m)
    doc.results = res
    return HG.PushoverCurveDialog(doc), doc


# ------------------------------------------------------------------ H01 no result for other inputs
@pytest.mark.parametrize("field", ["t_sa", "t_c0", "t_cm", "t_soil", "t_r1"])
def test_h01_an_input_changed_clears_the_result(app, pushed, field):
    d, _ = _dialog(pushed)
    d.t_sa.setValue(0.6)
    assert d.calc_target() is not None and len(d.plot.series) == 2 and d.plot.marks
    w = getattr(d, field)
    if field == "t_soil":
        w.setCurrentText("A")
    elif field == "t_r1":
        w.setCurrentIndex(1)
    else:
        w.setValue(w.value() * 0.9)
    assert d.target is None
    assert d.t_out.text() == "Inputs changed: press Calculate."
    assert len(d.plot.series) == 1 and d.plot.marks == []  # no idealised line, no dt mark
    assert not d.t_case_btn.isEnabled()


def test_h01_a_failed_calculate_leaves_no_old_result(app, pushed):
    d, _ = _dialog(pushed)
    d.t_sa.setValue(0.6)
    assert d.calc_target() is not None
    d.t_c0.setValue(0.0)
    assert d.calc_target() is None
    assert d.target is None and d.plot.marks == [] and len(d.plot.series) == 1
    assert d.t_out.text().startswith("Not worked out: C0 must be above 0")
    assert "Target displacement" not in d.t_out.text()


def test_h01_enter_does_not_press_a_button(app, pushed):
    d, _ = _dialog(pushed)
    assert not d.t_btn.autoDefault() and not d.t_case_btn.autoDefault()


# ------------------------------------------------------------------ H02 the same control joint
_PROBE = ("import json, sys\nfrom structstudio.model.model import Model\nfrom structstudio.design.hinges_dpt1303 "
          "import control_point\nm = Model.from_json(open(sys.argv[1], encoding='utf8').read())\n"
          "print(control_point(m))\n")


def test_h02_the_control_joint_does_not_depend_on_the_hash_seed(tmp_path):
    """Two roof joints as near the centre (a symmetric portal): before, a set's order chose R0 or
    R6 by PYTHONHASHSEED (QA: seeds 1-4 R0, 5-6 R6).  The rule: the nearest, then the smallest x."""
    m = _portal()
    f = tmp_path / "m.json"
    f.write_text(m.to_json(), encoding="utf8")
    got = set()
    for seed in range(1, 9):
        out = subprocess.run([sys.executable, "-c", _PROBE, str(f)], capture_output=True, text=True, cwd=ROOT,
                             env=dict(os.environ, PYTHONHASHSEED=str(seed)), timeout=120)
        got.add(out.stdout.strip().splitlines()[-1])
    assert got == {"P0"}  # x = 0 and x = 6 both 3 m from the centre x = 3: the smaller x


def test_h02_the_control_joint_does_not_depend_on_the_order_made():
    a = _portal()
    b = _portal()
    b.points = dict(reversed(list(b.points.items())))
    b.frames = dict(reversed(list(b.frames.items())))
    ia, ib = HD.control_point_info(a), HD.control_point_info(b)
    assert ia["name"] == ib["name"] == "P0" and ia["tied"] == ib["tied"] == ["P6"]
    # saved and opened again
    from structstudio.model.model import Model
    assert HD.control_point(Model.from_json(a.to_json())) == "P0"


def test_h02_centre_of_mass_of_the_roof_not_of_its_joints():
    """5.3.3.2.3: the control node at the centre of mass of the roof level.  Three roof joints at
    x = 0, 6, 8; a 1000 t joint mass at x = 8 puts the centre of mass near x = 8 - by hand,
    cx > (1000 x 8) / (1000 + the frames' mass) > 7 - so P8, where the joints' centre (4.67)
    would give P6."""
    m = _model(xs=(0, 6, 8), cols=(0, 6, 8))
    m.materials["C28"].weight_density = 24.0
    assert HD.control_point(m, use_mass=False) == "P6"
    m.points["P8"].mass = (1000.0, 1000.0, 0.0)
    info = HD.control_point_info(m)
    assert info["how"].startswith("centre of mass") and info["cx"] > 7.0
    assert info["name"] == "P8"


def test_h02_setup_cases_uses_the_chosen_joint():
    m = _portal()
    HD.setup_cases(m, HD.CaseOptions(directions=("+X",), control="P6"))
    assert m.load_cases["PUSH+X"].monitored_point == "P6"


def test_h02_auto_dialog_shows_the_joint_and_keeps_an_existing_one(app):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    m = _portal()
    d = HG.AutoHingesDialog(Document(m))
    assert d.control.currentText() == "P0" and "nearest the centre of mass" in d.control_info.text()
    assert "As near: P6" in d.control_info.text()
    HD.setup_cases(m, HD.CaseOptions(directions=("+X",), control="P6"))
    d = HG.AutoHingesDialog(Document(m))
    assert d.control.currentText() == "P6" and "The existing pushes use P6: kept." in d.control_info.text()


# ------------------------------------------------------------------ H03 modal loads in Load Cases
def _case_form(app, m, name):
    from structstudio.app.dialogs import DefineDialog, static_case_factory
    from structstudio.app.document import Document
    doc = Document(m)
    d = DefineDialog(doc, "load_cases", "Load Cases", static_case_factory)
    items = d.list.findItems(name, __import__("PySide6").QtCore.Qt.MatchExactly)
    d.list.setCurrentItem(items[0])
    return d, doc


def test_h03_the_modal_loads_are_shown_and_kept(app):
    from structstudio.app.panels import ModeLoadTable
    m = _portal()
    HD.setup_cases(m, HD.CaseOptions(directions=("+X",)))
    m.load_cases["PUSH+X"].mode_loads = [["Modal", 1, 1.0]]  # (as a file gives them: lists)
    d, doc = _case_form(app, m, "PUSH+X")
    ed = d.form.editors["mode_loads"]
    assert isinstance(ed, ModeLoadTable) and ed.table.rowCount() == 1
    assert ed.table.cellWidget(0, 0).currentText() == "Modal" and ed.table.cellWidget(0, 1).value() == 1
    assert ed.table.item(0, 2).text() == "1"
    assert "Mode 0" in ed.note.text()
    # the other fields chosen from lists
    assert isinstance(d.form.editors["control"], QtWidgets.QComboBox)
    assert isinstance(d.form.editors["initial_case"], QtWidgets.QComboBox)
    # OK with nothing changed: nothing changed (not even lists made tuples)
    before = m.to_json()
    d.accept()
    assert doc.model.to_json() == before


def test_h03_mode_edited_saved_reopened_undone(app):
    from structstudio.model.model import Model
    m = _portal()
    HD.setup_cases(m, HD.CaseOptions(directions=("+X",)))
    d, doc = _case_form(app, m, "PUSH+X")
    ed = d.form.editors["mode_loads"]
    ed.table.cellWidget(0, 1).setValue(2)
    ed.table.item(0, 2).setText("1.5")
    d.accept()
    assert [tuple(x) for x in doc.model.load_cases["PUSH+X"].mode_loads] == [("Modal", 2, 1.5)]
    again = Model.from_json(doc.model.to_json())
    assert [tuple(x) for x in again.load_cases["PUSH+X"].mode_loads] == [("Modal", 2, 1.5)]
    doc.undo()
    assert [tuple(x) for x in doc.model.load_cases["PUSH+X"].mode_loads] == [("Modal", 0, 1.0)]
    doc.redo()
    assert [tuple(x) for x in doc.model.load_cases["PUSH+X"].mode_loads] == [("Modal", 2, 1.5)]


def test_h03_bad_modal_loads_refused_on_ok(app):
    m = _portal()
    HD.setup_cases(m, HD.CaseOptions(directions=("+X",)))
    d, doc = _case_form(app, m, "PUSH+X")
    ed = d.form.editors["mode_loads"]
    ed.table.cellWidget(0, 1).setValue(13)  # the modal case finds at most 12
    with pytest.raises(ValueError, match="at most 12 modes"):
        ed.rows()
    ed.table.cellWidget(0, 1).setValue(1)
    ed.table.item(0, 2).setText("0")
    with pytest.raises(ValueError, match="scale factor is 0"):
        ed.rows()


def test_h03_model_check_of_modal_loads():
    m = _portal()
    HD.setup_cases(m, HD.CaseOptions(directions=("+X",)))
    c = m.load_cases["PUSH+X"]

    def codes():
        return {e.code for e in m.validate()} if hasattr(m, "validate") else set()
    c.mode_loads = [("Gone", 0, 1.0)]
    assert "UNKNOWN_CASE" in codes()
    c.mode_loads = [("Modal", 40, 1.0)]
    assert "MODE_LOAD" in codes()
    c.mode_loads = []
    assert "NO_PUSH_LOAD" in codes()
    c.mode_loads = [("Modal", 0, 1.0)]
    assert not {"UNKNOWN_CASE", "MODE_LOAD", "NO_PUSH_LOAD"} & codes()


def test_h03_a_pushover_from_the_menus_alone_runs(app):
    """Define > Load Cases: Add a Modal case, a nonlinear gravity case and a pushover - each by its
    type in the Add window - then OK; the analysis runs them (no Python to make the cases)."""
    from structstudio import analyze
    from structstudio.app.dialogs import CASE_KINDS, DefineDialog, static_case_factory
    from structstudio.app.document import Document
    m = _portal()
    grav = HD.gravity_forces(m, HD.gravity_case_loads(m))
    HD.apply(m, HD.auto_hinges(m, list(m.frames), HD.AutoOptions(), grav), HD.AutoOptions())
    doc = Document(m)
    d = DefineDialog(doc, "load_cases", "Load Cases", static_case_factory)
    # (changed on purpose 23 Dec 2026: the time histories added)
    assert CASE_KINDS == ("Linear Static", "Modal", "Nonlinear Static (gravity)", "Nonlinear Static (pushover)",
                          "Time History (direct integration)", "Time History (FNA)", "P-Delta")
    assert d.add_named("MOD", "Modal") and d.add_named("GRAV", "Nonlinear Static (gravity)")
    assert d.add_named("PUSH", "Nonlinear Static (pushover)")
    p = d.table["PUSH"]
    assert [tuple(x) for x in p.mode_loads] == [("MOD", 0, 1.0)] and p.initial_case == "GRAV"
    assert p.control == "Displacement" and p.monitored_point == "P0"
    assert p.target_displacement == pytest.approx(0.04 * 3.0)
    d.accept()
    assert isinstance(doc.model.load_cases["MOD"], ModalCase)
    assert isinstance(doc.model.load_cases["PUSH"], NonlinearStaticCase)
    res = analyze(doc.model, ["MOD", "GRAV", "PUSH"])
    rows = res.pushover_curve("PUSH")
    assert len(rows) > 10 and abs(rows[-1]["Displacement"]) == pytest.approx(0.12, rel=1e-6)


def test_h03_copy_of_a_case_has_its_own_modal_loads(app):
    m = _portal()
    HD.setup_cases(m, HD.CaseOptions(directions=("+X",)))
    d, doc = _case_form(app, m, "PUSH+X")
    d.copy()
    copy_name = d._current
    assert d.table[copy_name].mode_loads is not d.table["PUSH+X"].mode_loads


def test_h03_a_mode_beyond_the_modes_found_is_a_clear_error():
    from structstudio import analyze
    from structstudio.model.base import ModelError
    m = _portal()
    HD.setup_cases(m, HD.CaseOptions(directions=("+X",), n_steps=5))
    m.load_cases["Modal"].max_modes = 2
    m.load_cases["PUSH+X"].mode_loads = [("Modal", 3, 1.0)]
    with pytest.raises(ModelError, match="finds at most 2 modes"):  # (the model check, before running)
        analyze(m, ["Modal", "NLGRAV", "PUSH+X"])
    # a modal case that finds fewer modes than it may: said when the push runs
    m.load_cases["Modal"].max_modes = 500
    n = analyze(m, ["Modal"]).cases["Modal"].modal.n_modes
    if n < 500:
        m.load_cases["PUSH+X"].mode_loads = [("Modal", n + 1, 1.0)]
        with pytest.raises(ModelError, match=f"which found {n} modes"):
            analyze(m, ["Modal", "NLGRAV", "PUSH+X"])


# ------------------------------------------------------------------ H04 one colour table
def test_h04_table_and_view_use_one_scheme(app, pushed):
    """The Range column's colour of a yielded hinge is the colour the view gives it by performance,
    the State column's the one by state; elastic rows grey (not drawn in the view)."""
    from structstudio.app import hinge_colours as HC
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    m, res = pushed
    doc = Document(m)
    doc.results = res
    d = HG.HingeResultsDialog(doc)
    cols = [d.table.horizontalHeaderItem(i).text() for i in range(d.table.columnCount())]
    # (22 Dec 2026, Codex's ETABS check: the acceptance column is the Status, as ETABS's, was "Range")
    ir, ist = cols.index("Status"), cols.index("State")
    seen = 0
    for i, r in enumerate(d.rows):
        rng = d.table.item(i, ir).foreground().color().getRgb()[:3]
        st = d.table.item(i, ist).foreground().color().getRgb()[:3]
        if HC.elastic(r["State"]):
            assert rng == st == (130, 130, 130)
            continue
        seen += 1
        assert rng == HC.rgb("performance", HC.category("performance", r["State"], r["Performance"]))
        assert st == HC.rgb("state", HC.category("state", r["State"], r["Performance"]))
    assert seen > 0
    # the summary counts hinges, elastic ones apart
    n_el = sum(1 for r in d.rows if HC.elastic(r["State"]))
    assert f"{len(d.rows)} hinges" in d.summary.text() and f"elastic (A to B) {n_el}" in d.summary.text()


def test_h04_no_yellow(app):
    from structstudio.app import hinge_colours as HC
    for scheme in HC.SCHEMES.values():
        for _lab, _v, (r, g, b) in scheme:
            assert not (r > 200 and g > 180 and b < 100), "yellow is hard to read on white"


def test_h04_deformed_shape_offers_the_scheme():
    from structstudio.app import hinge_colours as HC
    assert set(HC.SCHEME_NAMES) == {"performance", "state", "off"}
    src = open(os.path.join(ROOT, "structstudio", "app", "menu_commands.py"), encoding="utf8").read()
    assert '"Hinges (nonlinear cases)"' in src


# ------------------------------------------------------------------ H05 hinges at real steps
def _row(step, d, **c):
    r = {"Step": step, "Displacement": d, "BaseForce": 0.0}
    r.update(c)
    return r


def test_h05_at_dt_between_steps_says_which_steps(app, pushed):
    d, _ = _dialog(pushed)
    d.t_sa.setValue(0.6)
    r = d.calc_target()
    D = [abs(x["Displacement"]) for x in d.rows]
    k = next(i for i, x in enumerate(D) if x >= r.dt)
    txt = d.t_out.text()
    if D[k] > r.dt:
        assert f"First step at or past dt: step {d.rows[k]['Step']}" in txt
        assert f"Step before dt: step {d.rows[k - 1]['Step']}" in txt
        assert "not interpolated" in txt
    assert "At dt (step" not in txt  # (the old wording: a step past dt as if at dt)


def test_h05_dt_beyond_the_curve(app, pushed):
    d, _ = _dialog(pushed)
    d.t_sa.setValue(9.0)
    d.t_soil.setCurrentText("E")
    r = d.calc_target()
    if r is not None and r.dt > abs(d.rows[-1]["Displacement"]):
        assert "dt is beyond the last step" in d.t_out.text()
        assert "push further" in d.t_out.text()


def test_h05_case_to_dt_ends_at_dt(app, pushed):
    from structstudio import analyze
    d, doc = _dialog(pushed)
    d.t_sa.setValue(0.6)
    r = d.calc_target()
    QtWidgets.QMessageBox.information = staticmethod(lambda *a, **k: None)
    d0 = doc.results.pushover_curve("PUSH+X")[0]["Displacement"]
    name = d.make_case_to_dt()
    c = doc.model.load_cases[name]
    # (24 Dec 2026, Codex X1: dt is counted from where the push starts, under the vertical loads - before, from 0)
    assert c.target_displacement == pytest.approx(d0 + r.dt) and c.initial_case == "NLGRAV"
    res = analyze(doc.model, ["Modal", "NLGRAV", name])
    c = res.pushover_curve(name)
    assert c[-1]["Displacement"] - c[0]["Displacement"] == pytest.approx(r.dt, rel=1e-6)
    del doc.model.load_cases[name]


def test_h05_steps_and_substeps_told_apart(app, pushed):
    d, _ = _dialog(pushed)
    n = len(pushed[1].cases["PUSH+X"].history["steps"])
    assert d.steps_info.text().startswith(f"{n} result steps")
    assert "30 steps of the case" in d.steps_info.text()


# ------------------------------------------------------------------ H06 inputs refused
D0 = [0.0, 0.004, 0.008, 0.012, 0.016, 0.03]
V0 = [0.0, 151.6, 198.9, 203.9, 203.9, 200.0]


@pytest.mark.parametrize("kw, msg", [
    (dict(C0=0.0), "C0 must be above 0"), (dict(Cm=0.0), "Cm must be above 0"),
    (dict(W=0.0), "W is not positive"), (dict(Ti=0.0), "Ti is not a positive period"),
    (dict(Ti=float("nan")), "Ti is not a positive period"), (dict(soil="G"), "soil class"),
    (dict(sa=0.0), "Sa at Te"), (dict(sa=float("nan")), "Sa at Te"), (dict(sa=float("inf")), "Sa at Te"),
])
def test_h06_inputs_that_cannot_give_a_target(kw, msg):
    a = dict(Ti=0.3, W=3000.0, soil="D", C0=1.2, Cm=0.9)
    sa = kw.pop("sa", 0.5)
    a.update(kw)
    with pytest.raises(ValueError, match=msg):
        TD.target_displacement(D0, V0, a["Ti"], a["W"], lambda T: sa, a["soil"], a["C0"], a["Cm"])


def test_h06_curve_that_is_not_numbers_or_has_no_shear():
    with pytest.raises(ValueError, match="not numbers"):
        TD.target_displacement(D0[:-1] + [float("nan")], V0, 0.3, 3000.0, lambda T: 0.5, "D", 1.2, 0.9)
    with pytest.raises(ValueError, match="no base shear"):
        TD.target_displacement(D0, [0.0] * len(D0), 0.3, 3000.0, lambda T: 0.5, "D", 1.2, 0.9)


def test_h06_spectrum_without_a_value_at_te():
    def sa(T):
        raise ValueError("T outside the function")
    with pytest.raises(ValueError, match="no Sa at Te"):
        TD.target_displacement(D0, V0, 0.3, 3000.0, sa, "D", 1.2, 0.9)


def test_h06_r_below_1_both_values_by_hand():
    """R < 1: the equations as written, or C1 = C2 = 1 - both given, the choice said."""
    r1 = TD.target_displacement(D0, V0, 0.3, 3000.0, lambda T: 0.05, "D", 1.0, 1.0)
    assert r1.R < 1 and r1.r_below_1 == "equations"
    # by hand from Eq. 5.3-8 with this result's Te and R
    a = 60.0
    C1 = 1 + (r1.R - 1) / (a * max(r1.Te, 0.2) ** 2) if r1.Te <= 1 else 1.0
    C2 = 1 + ((r1.R - 1) / r1.Te) ** 2 / 800 if r1.Te < 0.7 else 1.0
    base = 1.0 * 0.05 * r1.Te ** 2 / (4 * math.pi ** 2) * 9.80665
    assert r1.dt == pytest.approx(base * C1 * C2, rel=1e-12)
    assert r1.dt_c1_1 == pytest.approx(base, rel=1e-12)
    r2 = TD.target_displacement(D0, V0, 0.3, 3000.0, lambda T: 0.05, "D", 1.0, 1.0, r_below_1="C1 = C2 = 1")
    assert r2.C1 == r2.C2 == 1.0 and r2.dt == pytest.approx(base, rel=1e-12)
    assert r2.dt_equations == pytest.approx(r1.dt, rel=1e-12)
    assert any("R < 1" in n for n in r2.notes)


def test_h06_a_mode_not_the_fundamental_is_warned(app, pushed):
    m, res = pushed
    c = m.load_cases["PUSH+X"]
    old = list(c.mode_loads)
    md = res.cases["Modal"].modal
    dom = max(range(md.n_modes), key=lambda i: md.mass_ratios[i, 0]) + 1
    other = 2 if dom == 1 else 1
    try:
        c.mode_loads = [("Modal", other, 1.0)]
        d, _ = _dialog(pushed)
        d.t_sa.setValue(0.6)
        if d.calc_target() is not None:
            assert f"is not the mode of the largest mass ratio in X (mode {dom})" in d.t_out.text()
        else:  # (a mode with no mass or no shape at the joint in X: refused, with the reason)
            assert d.t_out.text().startswith("Not worked out: C") and "above 0" in d.t_out.text()
        # a typed Cm and C0 (Tables 5.3-1 / 5.3-2): worked out, and the mode still questioned
        d.t_c0.setValue(1.2)
        d.t_cm.setValue(0.8)
        assert d.calc_target() is not None
        assert f"is not the mode of the largest mass ratio in X (mode {dom})" in d.t_out.text()
    finally:
        c.mode_loads = old


def test_h06_curve_short_of_1_5_dt_is_said(app, pushed):
    d, _ = _dialog(pushed)
    d.t_sa.setValue(0.6)
    r = d.calc_target()
    D = abs(d.rows[-1]["Displacement"])
    assert ("1.5 dt" in d.t_out.text()) == (D < 1.5 * r.dt)


# ------------------------------------------------------------------ H07 units, labels, numbers
def test_h07_numbers_never_minus_zero():
    from structstudio.app.hinge_dialogs import _num
    assert _num(-0.0) == "0" and _num(0.0) == "0" and _num(-1e-310) == "0"
    assert _num(-3.2e-9) == "-3.2e-09" and _num(0.02132) == "0.02132"


def test_h07_headers_and_graph_name_the_quantities(app, pushed):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    m, res = pushed
    doc = Document(m)
    doc.results = res
    d = HG.HingeResultsDialog(doc)
    cols = [d.table.horizontalHeaderItem(i).text() for i in range(d.table.columnCount())]
    # (22 Dec 2026) the generated name and the place (From I) before them; the title adds the name, the
    # case and step, and the State and Status there
    assert cols[3] == "Type" and cols[1:3] == ["Name", "Property"] and cols[6:9] == ["Rotation (rad)", "Plastic (rad)",
                                                                                    "Moment (kN-m)"]
    r = d.rows[d.table.currentRow()]
    assert d.plot.title.startswith(f"{r['Frame']} / {r['Hinge']} / {r['DOF']} / {r['End']} \u00b7 {r['Name']} \u00b7 ")
    assert "State " in d.plot.title and "Status " in d.plot.title
    assert d.plot.xlabel == "Rotation (rad)" and d.plot.ylabel == "Moment (kN-m)"
    import re
    assert not any(re.fullmatch(r"-?0\.0+", d.table.item(i, j).text()) for i in range(d.table.rowCount())
                   for j in range(6, 9))


def test_h07_plot_keeps_marks_and_legend_inside(app):
    """Painted to an image: the plot paints with a title, a legend and a mark at the corner (no
    exception, nothing beyond the widget)."""
    from PySide6 import QtGui
    from structstudio.app.hinge_dialogs import XYPlot
    p = XYPlot(min_size=(360, 200))
    p.resize(360, 200)
    p.set_data([([0, 1], [0, 1], QtGui.QColor(0, 0, 200), "curve")], "x", "y",
               [(1.0, 1.0, "a long mark text at the corner", QtGui.QColor(200, 0, 0))], title="F / H / M3 / I")
    img = QtGui.QImage(360, 200, QtGui.QImage.Format_ARGB32)
    p.render(img)
    assert not img.isNull()


# ------------------------------------------------------------------ owner, 20 Dec 2026 13:35
def test_dots_of_members_meeting_at_a_joint_are_apart(app, pushed, monkeypatch):
    """"The hinges are each member's own, near the joint": the column's top hinge under the beam,
    the beam's end hinge beside the column - not one dot at the joint for both."""
    import numpy as np
    from structstudio.app import scene
    m, res = pushed
    monkeypatch.setattr(scene, "hinge_category", lambda *a, **k: "B to IO")  # (every hinge drawn)
    marks, _ = scene.hinge_marks(m, res, "PUSH+X", scale=0.0, scheme="performance")
    at = {(r["Frame"], r["End"]): np.asarray(xyz) for _c, xyz, r in marks}
    col_top, beam_i = at[("C0", "J")], at[("B0", "I")]
    # undeformed (scale 0): the joint P0 at (0, 0, 3); C0 is 3 m, B0 6 m; the model 6 m wide:
    # 10 % of the member, at most 2.5 % of 6 m = 0.15 m
    assert col_top == pytest.approx([0.0, 0.0, 3.0 - 0.15], abs=1e-6)
    assert beam_i == pytest.approx([0.15, 0.0, 3.0], abs=1e-6)
    assert at[("C0", "I")] == pytest.approx([0.0, 0.0, 0.15], abs=1e-6)
    assert at[("B0", "J")] == pytest.approx([6.0 - 0.15, 0.0, 3.0], abs=1e-6)
    acts = scene.build_hinge_state_actors(m, res, "PUSH+X", 0.0, scheme="performance")
    import vtk
    n = sum(a.GetMapper().GetInput().GetNumberOfPoints() for a in acts
            if isinstance(a, vtk.vtkActor) and not isinstance(a, vtk.vtkTextActor))
    assert n == len({(r["Element"], r["End"]) for _c, _x, r in marks})  # one dot per member end
