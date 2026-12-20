"""21 Dec 2026: FEMA 440 (equivalent linearization, strength limit), the Performance Check (EN 1998-3
A.12 / A.16 and DPT 1303-57 shear), EN 1998-3 range labels and a pushover's step in the deformed shape.

Expected values are worked by hand from the equations as printed (FEMA 440 6-4 to 6-17, 4-1 to 4-3;
EN 1998-3 A.12, A.13, A.16) - not from the program."""
import math

import numpy as np
import pytest

from structstudio.design import fema440 as F
from structstudio.design import performance as PF


# ---- FEMA 440 equations, by hand -------------------------------------------------------------
@pytest.mark.parametrize("mu,beta", [(1.0, 5.0), (2.0, 4.9 - 1.1 + 5.0), (3.0, 4.9 * 4 - 1.1 * 8 + 5.0),
                                     (4.0, 14.0 + 0.32 * 3 + 5.0), (6.5, 14.0 + 0.32 * 5.5 + 5.0)])
def test_beta_eff_6_4_and_6_5(mu, beta):
    assert F.beta_eff(mu, 5.0) == pytest.approx(beta, rel=1e-12)


def test_beta_eff_6_6_and_teff_6_12():
    mu = 8.0
    r = 0.89 * (math.sqrt(7.0 / (1 + 0.05 * 6.0)) - 1) + 1
    assert F.t_eff_ratio(mu) == pytest.approx(r, rel=1e-12)
    b = 19.0 * ((0.64 * 7 - 1) / (0.64 * 7) ** 2) * r ** 2 + 5.0
    assert F.beta_eff(mu, 5.0) == pytest.approx(b, rel=1e-12)


@pytest.mark.parametrize("mu,r", [(1.0, 1.0), (2.5, 0.2 * 1.5 ** 2 - 0.038 * 1.5 ** 3 + 1),
                                  (5.0, 0.28 + 0.13 * 4 + 1)])
def test_teff_6_10_6_11(mu, r):
    assert F.t_eff_ratio(mu) == pytest.approx(r, rel=1e-12)


def test_b_6_17_and_rmax_4_2():
    assert F.damping_coefficient(5.0) == pytest.approx(4 / (5.6 - math.log(5.0)), rel=1e-12)
    assert F.damping_coefficient(5.0) == pytest.approx(1.0, abs=0.01)  # (B is about 1 at 5 %)
    T, ae = 0.8, -0.1
    t = 1 + 0.15 * math.log(T)
    assert F.r_max(0.05, 0.01, ae, T) == pytest.approx(5.0 + 0.1 ** (-t) / 4, rel=1e-12)
    assert F.r_max(0.05, 0.01, 0.02, T) == math.inf


def test_alpha_2_and_alpha_e_4_1():
    # peak 100 at 2, falls to 0.6 Vy = 48 (Vy 80) at 6: slope (48 - 100)/(6 - 2) over Ke 50
    D = [0, 1, 2, 4, 6, 8]
    V = [0, 50, 100, 74, 48, 30]

    class BL:
        Vy, Dy, Ke, Dd = 80.0, 1.6, 50.0, 2.0
    a2, _how = F.alpha_2(D, V, 80.0, 50.0)
    assert a2 == pytest.approx((48 - 100) / 4 / 50, rel=1e-12)
    sc = F.strength_check(D, V, BL, R=3.0, T=1.0, lam=0.2, alpha_pd=-0.01)
    ae = -0.01 + 0.2 * (a2 + 0.01)
    assert sc.alpha_e == pytest.approx(ae, rel=1e-12)
    assert sc.Rmax == pytest.approx(2.0 / 1.6 + abs(ae) ** (-1.0) / 4, rel=1e-12)


def test_equivalent_linearization_settles_on_its_own_equation():
    """Elastic-perfectly-plastic curve, flat spectrum: the performance point found must satisfy
    d = Sa/B(beta(mu)) g Teff^2 / 4 pi^2 with mu = d / dy, solved here by bisection (by hand)."""
    g = 9.80665
    W, C0, Cm = 1000.0, 1.3, 0.8
    dy_roof, Vy = 0.04, 300.0
    D = list(np.linspace(0, 0.6, 601))
    V = [Vy * min(d / dy_roof, 1.0) for d in D]
    sa = 0.9

    def sa_of(T):
        return sa
    r = F.equivalent_linearization(D, V, W, C0, Cm, sa_of, 5.0, g, tol=1e-6, max_iter=400)
    dy = dy_roof / C0
    ay = Vy / (Cm * W)
    T0 = 2 * math.pi * math.sqrt(dy / (ay * g))

    def f(d):
        mu = d / dy
        x = mu - 1
        if mu < 4:
            beta, rr = 4.9 * x * x - 1.1 * x ** 3 + 5, 0.2 * x * x - 0.038 * x ** 3 + 1
        else:
            beta, rr = 14 + 0.32 * x + 5, 0.28 + 0.13 * x + 1
        B = 4 / (5.6 - math.log(beta))
        return sa / B * g * (rr * T0) ** 2 / (4 * math.pi ** 2) - d
    lo, hi = dy * 1.0001, 0.6 / C0
    assert f(lo) > 0 > f(hi)
    for _ in range(200):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if f(m) > 0 else (lo, m)
    assert r.converged
    assert r.sd == pytest.approx(0.5 * (lo + hi), rel=2e-3)
    assert r.d_roof == pytest.approx(r.sd * C0, rel=1e-12)
    assert r.T0 == pytest.approx(T0, rel=2e-3)
    assert r.V == pytest.approx(Vy, rel=1e-9)


def test_equivalent_linearization_refuses_bad_inputs():
    with pytest.raises(ValueError):
        F.equivalent_linearization([0, 1, 2], [0, 1, 1], 0.0, 1.0, 1.0, lambda T: 1.0)


# ---- EN 1998-3 A.12, A.16 by hand --------------------------------------------------------------
def test_vr_a12_by_hand():
    h, x, Lv, N, Ac, fc, mu, rho, Vw, gam = 0.5, 0.12, 1.5, 0.8, 0.4 * 0.46, 30.0, 2.0, 0.015, 0.1, 1.15
    exp = 1 / gam * ((h - x) / (2 * Lv) * min(N, 0.55 * Ac * fc) + (1 - 0.05 * min(5, mu)) * (
        0.16 * max(0.5, 100 * rho) * (1 - 0.16 * min(5, Lv / h)) * math.sqrt(fc) * Ac + Vw))
    assert PF.vr_a12(h, x, Lv, N, Ac, fc, mu, rho, Vw, gam) == pytest.approx(exp, rel=1e-12)
    # tension: N counts 0
    assert PF.vr_a12(h, x, Lv, -0.3, Ac, fc, mu, rho, Vw, gam) == pytest.approx(
        PF.vr_a12(h, x, Lv, 0.0, Ac, fc, mu, rho, Vw, gam), rel=1e-12)


def test_vr_max_a16_by_hand():
    h, Lv, N, Ac, fc, mu, rho, bw, z, gam = 0.5, 0.8, 1.2, 0.2, 45.0, 3.0, 0.02, 0.4, 0.38, 1.0
    d = math.atan(h / (2 * Lv))
    exp = 4 / 7 * (1 - 0.02 * 3) / gam * (1 + 1.35 * N / (Ac * fc)) * (1 + 0.45 * 2.0) * math.sqrt(40) * bw * z \
        * math.sin(2 * d)
    assert PF.vr_max_a16(h, Lv, N, Ac, fc, mu, rho, bw, z, gam) == pytest.approx(exp, rel=1e-12)


# ---- the Performance Check on a synthetic portal -------------------------------------------------
def _pushed(standard):
    import sys
    import os
    sys.path.insert(0, os.path.dirname(__file__))
    from test_qa_hingedisp_20261221 import _portal
    from structstudio.design import hinges_dpt1303 as HD
    from structstudio import analyze
    m = _portal()
    grav = HD.gravity_forces(m, HD.gravity_case_loads(m))
    opt = HD.AutoOptions(standard=standard)
    HD.apply(m, HD.auto_hinges(m, list(m.frames), opt, grav), opt)
    HD.setup_cases(m, HD.CaseOptions(directions=("+X",), n_steps=30))
    return m, analyze(m, ["Modal", "NLGRAV", "PUSH+X"])


@pytest.fixture(scope="module")
def en_pushed():
    return _pushed("EN 1998-3")


@pytest.fixture(scope="module")
def dpt_pushed():
    return _pushed("DPT 1303-57")


def test_source_info_records_the_standard(en_pushed, dpt_pushed):
    for (m, _r), std in ((en_pushed, "EN 1998-3"), (dpt_pushed, "DPT 1303-57")):
        infos = [hp.source_info for hp in m.hinge_properties.values() if hp.source_info]
        assert infos and all(i["standard"] == std for i in infos)
        assert {i["member"] for i in infos} == {"beam", "column"}


def test_end_forces_per_step_match_the_last_state(en_pushed):
    m, r = en_pushed
    ef = r.frame_end_forces_at("C0", "PUSH+X", -1)
    assert ef is not None and ef.shape == (2, 6)
    full = r.frame_end_forces("C0", "PUSH+X")
    assert np.allclose(ef, np.asarray(full), rtol=1e-5, atol=1e-6)
    # every step: the column shears add up to the base shear of the pushover curve (equilibrium)
    curve = {row["Step"]: row for row in r.pushover_curve("PUSH+X")}
    for k in (0, 1, 5, len(curve) // 2):
        v = sum(r.frame_end_forces_at(c, "PUSH+X", k)[0][1] for c in ("C0", "C6"))
        assert abs(v) == pytest.approx(abs(curve[k + 1]["FX"]), rel=1e-3, abs=1e-3)  # (steps 1-based)


@pytest.mark.parametrize("which", ["en", "dpt"])
def test_performance_check_rows(which, en_pushed, dpt_pushed):
    m, r = en_pushed if which == "en" else dpt_pushed
    n = len(r.cases["PUSH+X"].history["steps"])
    ok_by_level = []
    for lev in range(3):
        rows, notes = PF.check(m, r, "PUSH+X", n - 1, lev)
        assert not notes
        assert {x.frame for x in rows} == set(m.frames)
        for x in rows:
            assert x.shear, x.frame
            for _k, sc in x.shear:
                assert sc.VR > 0 and math.isfinite(sc.VR)
                assert sc.V >= 0
            assert x.ok == (x.flexure_ok and all(sc.ratio <= 1 for _k, sc in x.shear))
        ok_by_level.append({x.frame for x in rows if x.flexure_ok})
    # a looser level never fails a member a stricter level passes
    assert ok_by_level[0] <= ok_by_level[1] <= ok_by_level[2]
    # flexure: within the level when every hinge of the member is in a range up to it
    order = ["<IO", "IO to LS", "LS to CP", ">CP"]
    for k in (0, n // 2, n - 1):
        hr = r.hinge_results("PUSH+X", k)
        for lev in range(3):
            rows, _ = PF.check(m, r, "PUSH+X", k, lev)
            for x in rows:
                worst = max(order.index(h["Performance"]) for h in hr if h["Frame"] == x.frame)
                assert x.flexure_ok == (worst <= lev), (k, lev, x.frame)


def test_performance_check_demand_is_the_end_shear(en_pushed):
    m, r = en_pushed
    rows, _ = PF.check(m, r, "PUSH+X", -1, 1)
    ef = r.frame_end_forces_at("B0", "PUSH+X", -1)
    row = next(x for x in rows if x.frame == "B0")
    vI = dict(row.shear)["I M3"].V / m.units.factor("force")
    assert vI == pytest.approx(abs(ef[0][1]), rel=1e-6)


def test_en_shear_capacity_by_hand_for_a_column(en_pushed):
    """A.12 for C0 at its base, recomputed from the section and the hinge's own data."""
    from structstudio.design import hinges_en1998_3 as EN
    m, r = en_pushed
    rows, _ = PF.check(m, r, "PUSH+X", -1, 1)
    sc = dict(next(x for x in rows if x.frame == "C0").shear)["I M3"]
    hr = next(h for h in r.hinge_results("PUSH+X", -1) if h["Frame"] == "C0" and h["End"] == "I"
              and h["DOF"] == "M3")
    hp = m.hinge_properties[hr["Hinge"]]
    info = hp.source_info
    fF = m.units.factor("force")
    ef = r.frame_end_forces_at("C0", "PUSH+X", -1)
    N = -float(ef[0][0]) * fF
    cs, a_leg, legs, sh, fyw = PF._column_parts(m, "C0", "M3", tuple(info["factors"]))
    h, b, d, dc, As = PF._section_dims(cs, 0.0)
    from structstudio.design.slenderness import auto_lu
    sp, _ = EN.column_values(m, "C0", max(N, 0), max(auto_lu(m, "C0"), 0.1), EN.options_of(info),
                             tuple(info["factors"]), "M3")
    x = PF.compression_depth(cs, max(N, 0.0), 0.0)
    z = d - dc
    Vw = legs * a_leg / (b * sh) * b * z * fyw / 1e6
    mu = abs(hr["PlasticDeformation"]) / sp.theta_y
    exp = PF.vr_a12(h, x, sp.Lv, N / 1e6, b * d, cs.fc / 1e6, mu, As / (b * h), Vw, 1.15) * 1e6
    if sp.Lv / h <= 2:
        exp = min(exp, PF.vr_max_a16(h, sp.Lv, N / 1e6, b * d, cs.fc / 1e6, mu, As / (b * h), b, z, 1.15) * 1e6)
    assert sc.VR == pytest.approx(exp, rel=1e-9)
    assert sc.notes and "5.2.4" in sc.notes[0]


def test_compression_depth_balances_the_axial_load(en_pushed):
    from structstudio.design.interaction import column_section, section_point
    m, _r = en_pushed
    cs = column_section(m, "C0")
    for P in (0.0, 2e5, 8e5):
        c = PF.compression_depth(cs, P, 0.0)
        assert section_point(cs, 0.0, c)[0] == pytest.approx(P, abs=max(1.0, 1e-6 * P))


# ---- labels, step, dialogs ------------------------------------------------------------------------
def test_en_range_labels(en_pushed, dpt_pushed):
    from structstudio.app.hinge_dialogs import range_label, is_en_hinge
    m, _r = en_pushed
    name = next(iter(m.hinge_properties))
    assert is_en_hinge(m, name)
    assert [range_label(m, name, p) for p in ("<IO", "IO to LS", "LS to CP", ">CP", "")] == \
        ["<DL", "DL to SD", "SD to NC", ">NC", ""]
    m2, _ = dpt_pushed
    n2 = next(iter(m2.hinge_properties))
    assert not is_en_hinge(m2, n2)
    assert range_label(m2, n2, "LS to CP") == "LS to CP"


def test_deformed_shape_step_of_a_pushover(en_pushed):
    from structstudio.app import scene as S
    m, r = en_pushed
    h = r.cases["PUSH+X"].history
    try:
        S.DISPLAY.setdefault("nl_step", {})["PUSH+X"] = 3
        D = S._shown_displacements(r, "PUSH+X")
        assert np.allclose(D, h["displacements"][3])
        from structstudio.app.scene import hinge_category
        marks3, rows3 = S.hinge_marks(m, r, "PUSH+X", 1.0)
        at3 = r.hinge_results("PUSH+X", 3)
        assert [x["Deformation"] for x in rows3] == [x["Deformation"] for x in at3]
        assert len(marks3) == sum(hinge_category(x["State"], x["Performance"], "performance") is not None
                                  for x in at3)
        S.DISPLAY["nl_step"].pop("PUSH+X")
        _m, rows_end = S.hinge_marks(m, r, "PUSH+X", 1.0)
        assert [x["Deformation"] for x in rows_end] == [x["Deformation"] for x in r.hinge_results("PUSH+X", -1)]
        assert [x["Deformation"] for x in rows_end] != [x["Deformation"] for x in at3]
    finally:
        S.DISPLAY["nl_step"].pop("PUSH+X", None)
    assert np.allclose(S._shown_displacements(r, "PUSH+X"), r.shown_displacements("PUSH+X")[0])


def test_performance_check_dialog(en_pushed):
    from PySide6 import QtWidgets
    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from types import SimpleNamespace
    from structstudio.app.hinge_dialogs import PerformanceCheckDialog
    m, r = en_pushed
    d = PerformanceCheckDialog(SimpleNamespace(model=m, results=r), "PUSH+X", -1)
    assert d.table.rowCount() == len(m.frames)
    heads = [d.table.horizontalHeaderItem(i).text() for i in range(d.table.columnCount())]
    assert "V/VR" in heads and "Result" in heads
    assert "within" in d.summary.text()
    d.level.setCurrentIndex(2)
    d.step.setValue(1)
    assert all(x.flexure_ok for x in d.rows)
    d.close()


def _app():
    from PySide6 import QtWidgets
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _pushover_dialog(pushed):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    m, res = pushed
    doc = Document(m)
    doc.results = res
    return HG.PushoverCurveDialog(doc)


def test_pushover_window_check_at_dt_opens_the_step_past_dt(dpt_pushed):
    _a = _app()
    d = _pushover_dialog(dpt_pushed)
    d.t_sa.setValue(0.6)
    r = d.calc_target()
    assert r is not None and d.t_check_btn.isEnabled()
    pc = d.check_at_dt()
    k = d._dt_row
    assert pc.step.value() == d.rows[k]["Step"]
    assert d.rows[k]["Displacement"] is not None and abs(d.rows[k]["Displacement"]) >= r.dt * (1 - 1e-9)
    assert "past dt" in pc.summary.text()
    pc.close()
    d.t_sa.setValue(0.7)  # an input changed: no check at the old dt
    assert not d.t_check_btn.isEnabled()
    d.close()


def test_pushover_window_fema440_method(dpt_pushed):
    """EL in the window: the result is the module's on the same curve; a typed Sa is refused (the
    procedure needs a spectrum); the 1.5 dt line of DPT is not given."""
    _a = _app()
    m, res = dpt_pushed
    d = _pushover_dialog(dpt_pushed)
    d.t_method.setCurrentIndex(d.t_method.findData("el"))
    assert d.t_beta0.isVisibleTo(d) and not d.t_r1.isVisibleTo(d)
    d.t_sa_src.setCurrentIndex(0)
    if d.t_sa_src.currentData():
        pytest.skip("the model has a spectrum function first")
    assert d.calc_target() is None and "spectrum" in d.t_out.text().lower()
    d.close()


def test_pushover_window_fema440_with_a_spectrum():
    """With a spectrum: the window's performance point is the module's on the window's own curve."""
    from structstudio.model.loads import ResponseSpectrumFunction
    _a = _app()
    m, res = _pushed("DPT 1303-57")
    m.functions["RS"] = ResponseSpectrumFunction("RS", [0.0, 0.3, 1.0, 3.0], [0.4, 1.0, 1.0, 0.33])
    d = _pushover_dialog((m, res))
    d.t_method.setCurrentIndex(d.t_method.findData("el"))
    d.t_sa_src.setCurrentIndex(d.t_sa_src.findData("RS"))
    r = d.calc_target()
    assert r is not None, d.t_out.text()
    D = [abs(x["Displacement"]) for x in d.rows]
    V = [abs(x["BaseForce"]) for x in d.rows]
    W = d._modal_of("PUSH+X")[4]
    e = F.equivalent_linearization(D, V, W, d.t_c0.value(), d.t_cm.value(), m.functions["RS"].value,
                                   d.t_beta0.value(), units_g=9.80665 / res.U.factor("length"))
    assert r.dt == pytest.approx(e.d_roof, rel=1e-12)
    text = d.t_out.text()
    assert "Procedure A" in text and "FEMA 440 4.4" in text and "1.5 dt" not in text
    d.close()


@pytest.mark.parametrize("std,expect,refuse", [("EN 1998-3", {"<DL", "DL to SD", "SD to NC", ">NC"}, {"<IO", ">CP"}),
                                               ("DPT 1303-57", {"<IO", "IO to LS", "LS to CP", ">CP"}, {"<DL"})])
def test_hinge_results_names_ranges_by_standard_and_opens_the_check(std, expect, refuse):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    _a = _app()
    m, res = _pushed(std)
    doc = Document(m)
    doc.results = res
    d = HG.HingeResultsDialog(doc)
    cols = [d.table.horizontalHeaderItem(i).text() for i in range(d.table.columnCount())]
    kr = next(i for i, c in enumerate(cols) if c.startswith("Range") or c == "Performance")
    seen = {d.table.item(i, kr).text() for i in range(d.table.rowCount())} - {""}
    assert seen and seen <= expect and not seen & refuse
    pc = d.performance_check()
    assert pc is not None and pc.table.rowCount() == len(m.frames)
    pc.close()
    d.close()


def test_3d_legend_uses_en_words_for_en_hinges(en_pushed, dpt_pushed):
    from structstudio.app import scene as S
    for (m, r), words, other in ((en_pushed, ("DL to SD", "SD to NC", ">NC", "B to DL"), ("IO to LS", ">CP")),
                                 (dpt_pushed, ("IO to LS", "LS to CP", ">CP", "B to IO"), ("DL to SD", ">NC"))):
        acts = S.build_hinge_state_actors(m, r, "PUSH+X", 1.0, scheme="performance")
        texts = " | ".join(a.GetInput() for a in acts if hasattr(a, "GetInput"))
        assert any(w in texts for w in words), texts
        assert not any(w in texts for w in other), texts
