"""Auto Hinges > Advanced (22 Dec 2026, owner: adjustable in no less detail than ETABS's Auto Hinge Assignment Data): each
input of the tables from the program, a case or typed; development and embedment rows; the column's degrees of freedom; place,
C / B, after E, hysteresis; force-controlled steel columns; the window keeps and shows them again.  Answers by hand from the
printed tables."""
from __future__ import annotations

import dataclasses
import math
import os
import sys

import pytest
from PySide6 import QtWidgets

sys.path.insert(0, os.path.dirname(__file__))
from test_codex_hinge_e1_e5_20261222 import _generated  # noqa: E402
from test_codex_retest_20261222 import W1, _z  # noqa: E402
from test_hinge_rotations_20261222 import _steel  # noqa: E402
from test_hinges_dpt1303_20261220 import _portal  # noqa: E402

from structstudio import Model, analyze  # noqa: E402
from structstudio.design import hinges_asce41 as A41  # noqa: E402
from structstudio.design import hinges_dpt1303 as HD  # noqa: E402
from structstudio.design.interaction import column_section  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _auto(m=None, frames=None, **k):
    m = m or _portal()
    o = HD.AutoOptions(**{"standard": "ASCE 41-17", **k})
    loads = HD.gravity_case_loads(m, o.standard)
    r = HD.auto_hinges(m, frames or list(m.frames), o, HD.gravity_forces(m, loads) if loads else None)
    return m, o, r


def _hinge(r, name):
    return next(h for h in r.hinges if h.name == name)


# ------------------------------------------------------------------ the rows not used before
def test_development_rows_of_asce_41_17():
    """Table 10-8, inadequate development: a = rho_t fyt / (8 rho_l fyl) <= 0.025; b = 0.012 - 0.085 n + 12 rho_t (rho_t <=
    0.0075) between a and 0.06; c = 0.15 + 36 rho_t <= 0.4; IO 0, LS 0.5 b, CP 0.7 b; not over the other rows."""
    free = (1.0,) * 6
    v, _row = A41.column_development_17(0.2, 0.003, 0.02, 300e6, 400e6, free)
    b = 0.012 - 0.085 * 0.2 + 12 * 0.003
    assert v == pytest.approx((0.003 * 300 / (8 * 0.02 * 400), b, 0.15 + 0.108, 0.0, 0.5 * b, 0.7 * b))
    v, _row = A41.column_development_17(0.0, 0.0175, 0.01, 500e6, 400e6, free)
    assert v == pytest.approx((0.025, 0.06, 0.4, 0.0, 0.03, 0.042))
    v, _row = A41.column_development_17(0.6, 0.001, 0.01, 400e6, 400e6, free)  # (b below a: a)
    assert v[:2] == pytest.approx((0.0125, 0.0125))
    assert A41.column_development_17(0.0, 0.0175, 0.01, 500e6, 400e6, (0.02, 0.04, 0.2, 0.003, 0.02, 0.028))[0] == (
        0.02, 0.04, 0.2, 0.0, 0.02, 0.028)
    with pytest.raises(ValueError):
        A41.column_development_17(0.0, 0.0004, 0.01, 4e8, 4e8, free)


def test_conditions_iii_and_iv_of_the_beam_and_column_tables():
    assert A41.beam_condition("ASCE 41-13", "iii", 0.4)[0] == (0.0030, 0.02, 0.0, 0.0015, 0.01, 0.02)
    assert A41.beam_condition("ASCE 41-17", "iii", 0.6)[0] == (0.0030, 0.01, 0.0, 0.0015, 0.005, 0.01)
    assert A41.beam_condition("ASCE 41-17", "iv", 0.6)[0] == (0.015, 0.03, 0.2, 0.01, 0.02, 0.03)
    with pytest.raises(ValueError):
        A41.beam_condition("ASCE 41-06", "iii", 0.4)
    assert A41.column_params_13(0.1, 0.006, 3.0, "iv")[0] == pytest.approx((0.0, 0.060, 0.4, 0.0, 0.045, 0.060))
    assert A41.column_params_13(0.6, 0.0005, 3.0, "iv")[0] == (0.0,) * 6
    # (half way in P, rho >= 0.006: the mean of the two rows)
    assert A41.column_params_13(0.35, 0.006, 3.0, "iv")[0] == pytest.approx((0.0, 0.034, 0.4, 0.0, 0.026, 0.034))
    assert A41.column_params_13(0.1, 0.006, 3.0, "iii")[0] == pytest.approx((0.0, 0.060, 0.0, 0.0, 0.045, 0.060))


# ------------------------------------------------------------------ the inputs
def test_nothing_changed_is_the_program():
    assert HD.AutoOptions().changed() == {}
    _m, _o, r = _auto()
    assert len(r.hinges) == 10 and {h.dof for h in r.hinges} == {"M2", "M3"}


def test_typed_inputs_of_a_column():
    """P 500 kN, NUD 1200 kN, VyE / VCol0E 0.8 (V2) and 0.5 (V3), rho_t 0.004: a, b, c of Table 10-8 by hand; My at P."""
    m, _o, r = _auto(col_p="user", col_p_value=500.0, col_nud="user", col_nud_value=1200.0, col_v="ratio", col_v2=0.8,
                     col_v3=0.5, col_rho=0.004)
    cs = column_section(m, "C0")
    n, rt = 1200e3 / (cs.Ag * cs.fc), 0.004
    fyt = m.materials["SR24"].fy * 1e3
    for dof, v, th in (("M3", 0.8, 0.0), ("M2", 0.5, math.pi / 2)):
        h = _hinge(r, f"C0-{dof}-I")
        a = 0.042 - 0.043 * n + 0.63 * rt - 0.023 * v
        b = 0.5 / (5 + n / 0.8 / rt * cs.fc / fyt) - 0.01
        assert h.params == pytest.approx((a, b, 0.24 - 0.4 * n, min(0.15 * a, 0.005), 0.5 * b, 0.7 * b))
        assert h.my_pos == pytest.approx(HD.mn_at(cs, 500e3, th)) and h.p_cut == 500e3
    assert "as given" in " ".join(h.notes)


def test_typed_inputs_of_a_beam():
    """V 90 kN, (rho - rho') / rho bal 0.25, not conforming: between the rows of Table 10-7 i by hand."""
    m, _o, r = _auto(frames=["B0"], beam_v="user", beam_v_value=90.0, beam_rho=0.25, beam_conforming="no")
    h = _hinge(r, "B0-M3-I")
    lo, hi = (0.0, False), (0.5, False)
    T = A41.T10_7_FLEX_17
    note = next(x for x in h.notes if x.startswith("V 90.0"))
    assert "as given" in note and any("not conforming, as chosen" in x for x in h.notes) or "conforming" not in " ".join(h.notes)
    # (V / (bw d sqrt f'c) of 90 kN is under 3 psi here: the first of each pair)
    want = [0.5 * (x + y) for x, y in zip(T[lo + (3,)], T[hi + (3,)])]
    assert h.params == pytest.approx(want) and h.params_neg == pytest.approx(want)
    _m, _o, r = _auto(frames=["B0"], beam_condition="iv")
    assert _hinge(r, "B0-M3-J").params == (0.015, 0.03, 0.2, 0.01, 0.02, 0.03)


def test_forces_from_a_case_of_the_last_run():
    m = _portal()
    m.add_point_load("P0", "Dead", force=(0, 0, -400.0))
    from structstudio.model.loads import LinearStaticCase
    m.load_cases["DL"] = LinearStaticCase("DL", {"Dead": 1.0})
    with pytest.raises(ValueError, match="run the analysis first"):
        HD.case_forces(None, "C0", "DL")
    res = analyze(m, ["DL"])
    P, v2, _v3 = HD.case_forces(res, "C0", "DL")
    ends = res.frame_end_forces("C0", "DL")
    assert P == pytest.approx(max(-ends[0][0], -ends[1][0])) and P > 400.0
    assert v2 == pytest.approx(max(abs(ends[0][1]), abs(ends[1][1])))
    _m, _o, r = _auto(m, col_p="case", col_p_case="DL", col_v="case", col_v_case="DL", results=res)
    h = _hinge(r, "C0-M3-I")
    assert h.p_cut == pytest.approx(P * 1e3) and "from DL" in " ".join(h.notes)
    _m, _o, r = _auto(m, col_p="case", col_p_case="NONE", results=res)
    assert {f for f, _w in r.skipped} == {"C0", "C6"} and len(r.hinges) == 2  # (said, not guessed)


# ------------------------------------------------------------------ the hinges
@pytest.mark.parametrize("dofs, names", [("M3", ["M3"]), ("M2", ["M2"]), ("P-M3", ["M3"]), ("P-M2-M3", ["IPMM"]),
                                         ("M2-M3", ["M2-M3"]), (HD.PARAMETRIC, ["PARC"])])
def test_degrees_of_freedom_of_a_column(dofs, names):
    m, o, r = _auto(col_dofs=dofs, pm_columns=False)
    HD.apply(m, r, o)
    hs = [m.hinge_properties[h.property] for h in m.frames["C0"].hinges]
    assert sorted({p.dof for p in hs}) == names and len(hs) == 2
    assert not any(x["error"] for x in _generated(m))
    if names == ["M3"]:
        assert all(p.pm_interaction == (dofs == "P-M3") for p in hs)
    m2 = Model.from_dict(m.to_dict())
    assert m2.to_dict()["hinge_properties"] == m.to_dict()["hinge_properties"]


def _push(m, target, axis="X", steps=60):
    m.add_load_pattern("LAT")
    for p in ("P0", "P6"):
        m.add_point_load(p, "LAT", force=(1.0, 0, 0) if axis == "X" else (0, 1.0, 0))
    m.add_nonlinear_static_case("PU", {"LAT": 1.0}, control="Displacement", monitored_point="P0",
                                monitored_dof="U" + axis, target_displacement=target, n_steps=steps)
    r = analyze(m, ["PU"])
    n = len(r.cases["PU"].history["steps"])
    return [{(h["Frame"], h["End"]): h for h in r.hinge_results("PU", i)} for i in range(n)]


def test_one_hinge_for_both_axes_follows_the_table_in_each():
    """P-M2-M3 of the table: pushed along X the column's M3 holds to a = the M3 row's, then c x of it."""
    m, o, r = _auto(col_dofs="P-M2-M3")
    HD.apply(m, r, o)
    h = _hinge(r, "C0-P-M2-M3-I")
    a, b, c = h.params[:3]
    rows = [s[("C0", "I")] for s in _push(m, 0.12, steps=60)]
    top = max(abs(x["M3"]) for x in rows)
    held = [abs(x["PlasticDeformation"]) for x in rows if abs(x["M3"]) > 0.97 * top]
    left = [x for x in rows if a * 1.02 < abs(x["PlasticDeformation"]) < b]
    assert max(held) <= a + 1e-9 and max(held) > 0.85 * a and left
    assert abs(left[0]["M3"]) / top == pytest.approx(c, rel=0.05)


def test_two_axes_apart_from_p_hold_the_strength_at_the_chosen_p():
    """M2-M3 at P 600 kN: the strengths are Mn(600 kN), whatever the axial force in the push."""
    m, o, r = _auto(col_dofs="M2-M3", col_p="user", col_p_value=600.0)
    HD.apply(m, r, o)
    cs = column_section(m, "C0")
    rows = [s[("C0", "I")] for s in _push(m, 0.05, axis="Y")]
    assert max(abs(x["M2"]) for x in rows) == pytest.approx(HD.mn_at(cs, 600e3, math.pi / 2) / 1e3, rel=0.01)
    # (a steel one: typed at P)
    m2 = _steel("typed")
    m2.load_patterns["G"].type = "Dead"
    _m, o2, r2 = _auto(m2, col_dofs="M2-M3", col_p="user", col_p_value=300.0)
    HD.apply(m2, r2, o2)
    p = m2.hinge_properties["C-M2-M3-I"]
    A, z3, z2, _a, _b = _z(W1)
    fy = m2.materials[m2.frame_sections["W"].material].fy * 1.1 if "W" in m2.frame_sections else None
    k = _hinge(r2, "C-M2-M3-I")
    assert p.pm_strengths[2:] == pytest.approx((k.other.my_pos / 1e3, k.my_pos / 1e3)) and not p.yield_from_member
    if fy:
        assert k.my_pos / 1e3 == pytest.approx(z3 * fy * (1 - 300.0 / (A * fy) / 2), rel=1e-3)


def test_place_rise_after_e_and_hysteresis():
    m, o, r = _auto(ends="I", offset=0.1, ultimate=1.1, after_e="keep", hyst_concrete="Pivot",
                    hyst_params={"concrete": {"a1": 5.0}})
    HD.apply(m, r, o)
    assert [h.relative_distance for h in m.frames["B0"].hinges] == [0.1]
    g = [x for x in _generated(m) if x["frame"] == "B0"]
    assert len(g) == 1 and not g[0]["error"]
    p = m.hinge_properties["B0-M3-I"]
    assert p.points[1][1] == pytest.approx(1.1) and p.drop_after_e is False
    assert p.hysteresis == "Pivot" and p.hyst_params == {"a1": 5.0}
    # C / B acts: at C the moment is 1.1 My
    m, o, r = _auto(col_dofs="M3", ultimate=1.1, pm_columns=False)
    HD.apply(m, r, o)
    h = _hinge(r, "C0-M3-I")
    top = max(abs(s[("C0", "I")]["Force"]) for s in _push(m, 0.12, steps=150))
    assert top == pytest.approx(1.1 * h.my_pos / 1e3, rel=0.01)


def _heavy(**k):
    m = _steel("typed")
    m.load_patterns["G"].type = "Dead"
    A, z3, _z2, _i3, _i2 = _z(W1)
    fy = m.materials[m.frame_sections[m.frames["C"].section].material].fy
    P = 0.7 * A * fy * 1.1
    m, o, r = _auto(m, col_p="user", col_p_value=P, **k)
    return m, o, r, z3 * fy * 1.1 * 9 / 8 * 0.3


def test_steel_column_with_too_large_an_axial_force():
    """PG / Pye 0.7 > 0.6: no rotation in 41-17 Table 9-7.1 - left out and said, or, if chosen, force controlled up to Mpce =
    9/8 Mpe (1 - 0.7) (Eq. 9-7)."""
    _m, _o, r, _M = _heavy()
    assert r.hinges == [] and "0.6" in r.skipped[0][1]
    for how in ("drop", "elastic"):
        m, o, r, M = _heavy(steel_force=how)
        h = _hinge(r, "C-M3-I")
        assert h.my_pos / 1e3 == pytest.approx(M, rel=2e-3)
        HD.apply(m, r, o)
        p = m.hinge_properties["C-M3-I"]
        assert p.behavior == "brittle" and p.lose_at_max == (how == "drop") and p.force_sf == pytest.approx(M, rel=2e-3)
        assert not any(x["error"] for x in _generated(m))


def test_both_ends_at_once_is_the_answer_of_one_after_the_other(monkeypatch):
    """A member's two interacting hinges solved together (elements._solve_together) against the sweeps they replace, where
    those settle: the same forces and rotations; and a push that the sweeps did not get through in minutes ends."""
    from structstudio.engine.nonlinear import elements as E
    cls = next(c for c in vars(E).values() if isinstance(c, type) and "_solve_together" in vars(c))

    def run(target, steps):
        m, o, r = _auto(col_dofs="P-M2-M3", ultimate=1.05)
        HD.apply(m, r, o)
        return _push(m, target, steps=steps)
    new = run(0.024, 8)
    with monkeypatch.context() as mp:
        mp.setattr(cls, "_solve_together", lambda self, v: None)
        old = run(0.024, 8)
    assert len(new) == len(old) and any(abs(x["PlasticDeformation"]) > 1e-3 for x in new[-1].values())
    for a, b in zip(new, old):
        for k in (x for x in a if x[0] in ("C0", "C6")):
            assert a[k]["M3"] == pytest.approx(b[k]["M3"], rel=1e-4, abs=1e-3)
            assert a[k]["R3"] == pytest.approx(b[k]["R3"], rel=1e-3, abs=1e-6)
    assert len(run(0.12, 30)) >= 30


@pytest.mark.parametrize("dofs, n", [("M2+M3", 4), ("P-M2-M3", 4), ("M2-M3", 4), ("P-M3", 2), (HD.PARAMETRIC, 4)])
def test_the_shear_of_every_kind_of_column_hinge_is_checked(dofs, n):
    """Performance Check: V against Eq. 10-3 at both ends, along each axis of the hinge."""
    from structstudio.design import performance as PF
    m, o, r = _auto(col_dofs=dofs)
    HD.apply(m, r, o)
    m.add_load_pattern("LAT")
    m.add_point_load("P0", "LAT", force=(1.0, 0, 0))
    m.add_nonlinear_static_case("PU", {"LAT": 1.0}, control="Displacement", monitored_point="P0", monitored_dof="UX",
                                target_displacement=0.03, n_steps=6)
    res = analyze(m, ["PU"])
    last = len(res.cases["PU"].history["steps"]) - 1
    row = next(x for x in PF.check(m, res, "PU", last, 1)[0] if x.frame == "C0")
    assert len(row.shear) == n and all("10-3" in c.how for _k, c in row.shear)
    V = abs(res.frame_end_forces_at("C0", "PU", last)[0][1])
    assert dict(row.shear)["I M3"].V == pytest.approx(V * 1e3)


# ------------------------------------------------------------------ the windows
def test_the_window_gives_and_shows_the_options_again(app, monkeypatch):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    monkeypatch.setattr(HG.AutoReportDialog, "exec", lambda self: 0)
    doc = Document(_portal())
    d = HG.AutoHingesDialog(doc, cases=False)
    t = d.tabs
    assert d.g2.isHidden() and not t.isTabVisible(t.indexOf(t.f_cases.parentWidget()))
    assert not t.col_p.what.model().item(t.col_p.what.findData("case")).isEnabled()  # (nothing run)
    d.standard.setCurrentIndex(d.standard.findData("ASCE 41-17"))
    d.advanced.setChecked(True)

    def pick(c, x):
        assert c.findData(x) >= 0
        c.setCurrentIndex(c.findData(x))
    pick(t.dofs, "P-M2-M3")
    assert not d.pm_cols.isEnabled()
    pick(t.col_p.what, "user")
    t.col_p.spins[0].setValue(500.0)
    pick(t.col_v.what, "ratio")
    t.v2.setValue(0.8)
    t.v3.setValue(0.5)
    t.col_rho.set(0.004)
    pick(t.col_cond, "iv")
    pick(t.beam_conf, "no")
    pick(t.beam_v.what, "user")  # (a value typed, then the program again: not kept)
    t.beam_v.spins[0].setValue(7.0)
    pick(t.beam_v.what, "auto")
    t.ultimate.set(1.05)
    t.h_conc.kind.setCurrentText("Pivot")
    t.h_conc.params = {"a1": 4.0}
    k = t.k
    d.accept()
    o = d._last_opt
    assert (o.col_dofs, o.col_condition, o.col_rho, o.ultimate) == ("P-M2-M3", "iv", 0.004, 1.05)
    assert o.col_p_value * k == pytest.approx(500.0) and (o.col_v2, o.col_v3) == (0.8, 0.5)
    assert o.beam_v_value == 0.0 and "PUSH+X" not in doc.model.load_cases
    # saved, read and opened again
    doc2 = Document(Model.from_dict(doc.model.to_dict()))
    e = HG.AutoHingesDialog(doc2, selected=["C0"], cases=False)
    try:
        assert e.standard.currentData() == "ASCE 41-17" and e.advanced.isChecked()
        assert e.tabs.used() == t.used()
    finally:
        e.deleteLater()


def test_the_tabs_follow_the_standards(app):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    d = HG.AutoHingesDialog(Document(_portal()))

    def tabs():
        return [d.tabs.tabText(i) for i in range(d.tabs.count()) if d.tabs.isTabVisible(i)]
    try:
        d.advanced.setChecked(True)
        assert tabs() == ["General", "Concrete beams", "Columns", "Strength, hysteresis", "Cases"]
        d.standard.setCurrentIndex(d.standard.findData("EN 1998-3"))
        assert "EN 1998-3" in tabs() and "Concrete beams" not in tabs()
        assert d.st_k.isHidden() and d.st_stiff.isHidden()
        d.steel_std.setCurrentIndex(d.steel_std.findData("ASCE 41-13"))
        assert not d.st_k.isHidden()
    finally:
        d.deleteLater()


def _mixed():
    """The concrete portal with a steel beam and column beside it."""
    from structstudio.model import FrameSection
    m = _portal()
    m.add_material("ST", E=200e6, nu=0.3)
    m.materials["ST"].type, m.materials["ST"].fy, m.materials["ST"].fu = "Steel", 345e3, 450e3
    s = FrameSection("WS", material="ST", shape="I", **W1)
    s.update_properties()
    m.add_frame_section(s)
    m.add_point(12, 0, 0, restraints=[True] * 6, name="S0")
    m.add_point(12, 0, 3, name="S1")
    m.add_frame(m.add_point(6, 0, 3), "S1", "WS", name="SB")
    m.add_frame("S0", "S1", "WS", name="SC")
    m.frames["SB"].type, m.frames["SC"].type = "Beam", "Column"
    return m


def test_a_standard_for_concrete_and_one_for_steel():
    """Each material by its own; nothing changed: the properties that follow the model; one option changed: each member's
    own hinges with the same values; the options come back from the hinges."""
    from structstudio.app.auto_hinge_options import shared_options
    # (22 Dec 2026, changed on purpose - owner: columns P-M2-M3 first, steel's parametric)
    base = dict(standard="ASCE 41-17", steel_standard=HD.AISC_342, col_dofs="P-M2-M3", steel_dofs=HD.PARAMETRIC)
    m, o, r = _auto(_mixed(), **base)
    assert o.is_plain() and set(r.given) == set(m.frames) and r.hinges == []
    HD.apply(m, r, o)
    assert shared_options(m, list(m.frames)) == base
    plain = {h.name: h for h in r.shown}
    base = dict(standard="ASCE 41-17", steel_standard=HD.AISC_342)  # (each axis its own hinge)
    m, o, r = _auto(_mixed(), ultimate=1.1, **base)
    assert not o.is_plain() and r.given == {} and {h.source for h in r.hinges} == {"ASCE 41-17", HD.AISC_342}
    for h in r.hinges:
        assert h.params == pytest.approx(plain[h.name].params) and h.my_pos == pytest.approx(plain[h.name].my_pos)
    HD.apply(m, r, o)
    assert shared_options(m, list(m.frames)) == dict(base, ultimate=1.1)
    assert not any(x["error"] for x in _generated(m))
    _m, _o, r = _auto(_mixed(), standard="DPT 1303-57", steel_standard="ASCE 41-13")
    src = {h.frame: h.source for h in r.hinges}
    assert src["C0"] == "DPT 1303-57" and src["SC"] == src["SB"] == "ASCE 41-13"


@pytest.mark.parametrize("dofs", ["M2+M3", "P-M2-M3", "M2-M3", "P-M3", HD.PARAMETRIC])
def test_aisc_342_columns_with_each_degree_of_freedom(dofs):
    m, o, r = _auto(_mixed(), standard="ASCE 41-17", steel_standard=HD.AISC_342, col_dofs=dofs, hyst_steel="Isotropic")
    assert r.skipped == []
    HD.apply(m, r, o)
    assert len(m.frames["SC"].hinges) == (4 if dofs == "M2+M3" else 2) and not any(x["error"] for x in _generated(m))
    from structstudio.design import performance as PF
    m.add_load_pattern("LAT")
    m.add_point_load("S1", "LAT", force=(1.0, 0, 0))
    m.add_nonlinear_static_case("PU", {"LAT": 1.0}, control="Displacement", monitored_point="S1", monitored_dof="UX",
                                target_displacement=0.02, n_steps=4)
    res = analyze(m, ["PU"])
    row = next(x for x in PF.check(m, res, "PU", len(res.cases["PU"].history["steps"]) - 1, 1)[0] if x.frame == "SC")
    assert row.shear and not any("shear:" in n for n in row.notes)


def test_auto_from_the_assign_window(app, monkeypatch):
    """Assign > Frame > Hinges: Auto is in the list; Add opens Auto Hinges for these frames, at the place picked."""
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    monkeypatch.setattr(HG.AutoReportDialog, "exec", lambda self: 0)
    monkeypatch.setattr(HG.AutoHingesDialog, "exec", lambda self: self.accept())
    doc = Document(_portal())
    a = HG.AssignHingesDialog(doc, ["B0"])
    assert a.prop.currentData() == "auto"
    a.where.button(3).setChecked(True)
    a.at.setValue(0.9)
    a.add_btn.click()
    m = doc.model
    assert a.result() == QtWidgets.QDialog.Accepted
    assert [(h.property, h.relative_distance) for h in m.frames["B0"].hinges] == [("Concrete Beam", 0.9)]
    assert m.frames["C0"].hinges == [] and "NLGRAV" not in m.load_cases


def test_options_are_plain_data():
    """What is kept with a hinge can be written to a file."""
    import json
    o = HD.AutoOptions(col_rho=0.004, hyst_params={"steel": {"f": 0.5}}, results=object())
    assert json.loads(json.dumps(o.changed())) == {"col_rho": 0.004, "hyst_params": {"steel": {"f": 0.5}}}
    assert dataclasses.replace(o, results=None) == o


# ------------------------------------------------------------------ Define: ready in a click, changed in detail
def test_add_new_property_is_ready_with_ok(app, monkeypatch):
    """Define makes properties only.  Add New Property, OK: one property of the model's material is in the list, ready;
    nothing is assigned; Assign finds it.  Again: another, numbered.  A column: P-M2-M3."""
    # (22 Dec 2026, changed on purpose - owner: the material, standard, member and type in one window; columns P-M2-M3)
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    use = ["Beam"]
    monkeypatch.setattr(HG.HingeDefaultsDialog, "exec", lambda self: self.member.setCurrentText(use[0]) or
                        QtWidgets.QDialog.Accepted)
    doc = Document(_portal())
    d = HG.HingeListDialog(doc)
    assert not any("ecommended" in b.text() or "enerated" in b.text() for b in d.buttons.values())  # (one button)
    d.buttons["add"].click()
    d.buttons["add"].click()
    use[0] = "Column"
    d.buttons["add"].click()
    assert set(d.props) == {"Concrete Beam", "Concrete Beam 2", "Concrete Column"}
    assert d.props["Concrete Beam"].dof == "M3" and d.props["Concrete Column"].dof == "IPMM"
    d.accept()
    m = doc.model
    assert not any(f.hinges for f in m.frames.values())
    for f, n in (("B0", "Concrete Beam"), ("C0", "Concrete Column")):
        a = HG.AssignHingesDialog(doc, [f])
        a.prop.setCurrentText(n)
        a.add_btn.click()
        a.accept()
        assert len(doc.model.frames[f].hinges) == 2
    rows = _generated(doc.model)
    assert len(rows) == 4 and not any(x["error"] for x in rows)


def test_every_standard_of_the_new_property_window_is_ready(app):
    """Concrete: ASCE 41-17, DPT 1303-57, EN 1998-3, ATC-40; steel: AISC 342-22, FEMA 273 - OK is enough: the hinge
    builds on the member, nothing left as a starting value.  Each material shows its own standard only; beams M3, columns
    P-M2-M3 (EN 1998-3, whose values are for one axis: M3)."""
    # (22 Dec 2026, changed on purpose - owner: the material, standard, member and type in one window; columns P-M2-M3)
    from structstudio.app import hinge_dialogs as HG
    from structstudio.engine.nonlinear.hinge_place import start_value_issues
    from structstudio.model.nonlinear import FrameHingeAssignment
    seen = 0
    for material, names in (("concrete", ["ASCE 41-17", "DPT 1303-57", "EN 1998-3", "ATC-40"]),
                            ("steel", ["AISC 342-22", "FEMA 273"])):
        dd = HG.HingeDefaultsDialog(None, _mixed())
        getattr(dd, material).setChecked(True)
        assert [dd.standard.itemText(i) for i in range(dd.standard.count())] == names
        for std in names:
            dd.standard.setCurrentText(std)
            uses = [dd.member.itemText(i) for i in range(dd.member.count())]
            assert uses == (["Beam"] if std in ("ATC-40", "FEMA 273") else ["Beam", "Column"])
            for use in uses:
                dd.member.setCurrentText(use)
                want = "M3" if use == "Beam" or std == "EN 1998-3" else "PARS" if material == "steel" else "IPMM"
                assert dd.kind.currentData() == want and dd.name.text() == f"{material.capitalize()} {use}"
                m, p = _mixed(), dd.make()
                m.hinge_properties[p.name] = p
                f = {"concrete": "B0", "steel": "SB"}[material] if use == "Beam" else \
                    {"concrete": "C0", "steel": "SC"}[material]
                m.frames[f].hinges.append(FrameHingeAssignment(p.name, 0.0))
                rows = _generated(m)
                assert p.dof == want and rows and [x["error"] for x in rows if x["error"]] == [], (std, use)
                assert start_value_issues(m) == [], (std, use)
                seen += 1
        dd.deleteLater()
    assert seen == 10


def test_new_property_one_kind_adjusted_or_another_type(app, monkeypatch):
    """Adjust the values opens the property's data; another type keeps the standard; User Defined opens its data, and
    Cancel there adds nothing; a name in use is refused."""
    # (22 Dec 2026, changed on purpose - owner: the material, standard, member and type in one window; columns P-M2-M3)
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    pick, result = {}, [QtWidgets.QDialog.Accepted]

    def picked(self):
        if pick.get("user"):
            self.user.setChecked(True)
        else:
            self.member.setCurrentText(pick["member"])
            self.adjust.setChecked(pick.get("adjust", False))
        if "type" in pick:
            self.kind.setCurrentIndex(self.kind.findData(pick["type"]))
        return QtWidgets.QDialog.Accepted
    monkeypatch.setattr(HG.HingeDefaultsDialog, "exec", picked)
    opened = []
    for c in (HG.HingePropertiesDialog, HG.InteractingHingeDialog, HG.ParametricHingeDialog):
        monkeypatch.setattr(c, "exec", lambda self: opened.append(type(self).__name__) or result[0])
    d = HG.HingeListDialog(Document(_portal()))
    pick.update(member="Beam")
    assert d.add() == "Concrete Beam" and d.add() == "Concrete Beam 2" and opened == []
    pick.update(member="Column", adjust=True)
    assert d.add() == "Concrete Column" and opened == ["InteractingHingeDialog"]
    pick.update(type="M2")
    assert d.add() == "Concrete Column M2" and opened[1:] == ["HingePropertiesDialog"]
    p = d.props["Concrete Column M2"]
    assert p.table["standard"] == HD.MEMBER_TABLE and p.pm_interaction
    pick.clear()
    pick.update(user=True)
    assert d.add() == "Hinge" and len(opened) == 3 and d.props["Hinge"].table == {}
    result[0] = QtWidgets.QDialog.Rejected
    n = len(d.props)
    assert d.add() is None and len(d.props) == n and len(opened) == 4
    said = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a: said.append(a[2]))
    dd = HG.HingeDefaultsDialog(None, None, d.props)
    assert dd.name.text() == "Concrete Beam 3"
    dd.name.setText("Hinge")
    dd.accept()
    assert dd.result() != QtWidgets.QDialog.Accepted and "already" in said[0]


def test_a_recommended_one_changed_by_the_user_is_kept(app):
    from structstudio.design import hinge_limits as HL
    m = _portal()
    props, given, _n = HL.recommended(m, ["B0"])
    HL.assign_recommended(m, props, given)
    m.hinge_properties["Concrete Beam"].table["lv_ratio"] = 0.4
    HL.assign_recommended(m, props, given)
    assert m.hinge_properties["Concrete Beam"].table["lv_ratio"] == 0.4
    assert {h.property for h in m.frames["B0"].hinges} == {"Concrete Beam 2"}
    assert m.hinge_properties["Concrete Beam 2"].name == "Concrete Beam 2"
    HL.assign_recommended(m, props, given)
    assert set(m.hinge_properties) == {"Concrete Beam", "Concrete Beam 2"}


def test_from_each_member_to_typed_starts_a_curve(app):
    """Values from: each member -> User: a curve to edit, named by Check Model as not from a standard until changed."""
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    from structstudio.engine.nonlinear.hinge_place import USER_START, start_values
    m = _portal()
    m.hinge_properties["R"] = HG.default_hinge("R", "recommended", "M3", m.units)
    d = HG.HingePropertiesDialog(Document(m), None, edit="R", props=m.hinge_properties)
    d.source.setCurrentIndex(d.source.findData("user"))
    d.accept()
    p = m.hinge_properties["R"]
    assert not p.table and [tuple(x) for x in p.points] == USER_START["points"] and p.acceptance == USER_START["acceptance"]
    assert start_values(p, m.units)
