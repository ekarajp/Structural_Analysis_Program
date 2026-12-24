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
    # (22 Dec 2026, changed on purpose: EN 1998-1 5.2.4 read) primary member: fc / gamma_c, fyw / gamma_s with
    # the recommended persistent values 1.5 / 1.15 (EN 1992-1-1 Table 2.1N), A.3.3.1(1) and (6)
    gc, gs = 1.5, 1.15
    Vw = legs * a_leg / (b * sh) * b * z * fyw / gs / 1e6
    mu = abs(hr["PlasticDeformation"]) / sp.theta_y
    fcv = cs.fc / 1e6 / gc
    exp = PF.vr_a12(h, x, sp.Lv, N / 1e6, b * d, fcv, mu, As / (b * h), Vw, 1.15) * 1e6
    if sp.Lv / h <= 2:
        exp = min(exp, PF.vr_max_a16(h, sp.Lv, N / 1e6, b * d, fcv, mu, As / (b * h), b, z, 1.15) * 1e6)
    # A.3.3.1(4): not above EN 1992-1-1's resistance
    ec2 = _vrd_ec2_by_hand(b, d, cs.fc / 1e6, fyw / 1e6, legs * a_leg, sh, max(N, 0.0), b * h, gc, gs)
    assert sc.VR == pytest.approx(min(exp, ec2), rel=1e-6)
    assert sc.notes and "5.2.4" in sc.notes[0]
    # without the partial factors (typed 1, 1) and without EC2: the A.12 of 21 Dec
    sc1 = dict(next(x for x in PF.check(m, r, "PUSH+X", -1, 1, PF.CheckOptions(partial="typed", gamma_c=1.0,
                                                                                  gamma_s=1.0, ec2_min=False))[0]
                    if x.frame == "C0").shear)["I M3"]
    exp1 = PF.vr_a12(h, x, sp.Lv, N / 1e6, b * d, cs.fc / 1e6, mu, As / (b * h), Vw * gs, 1.15) * 1e6
    if sp.Lv / h <= 2:
        exp1 = min(exp1, PF.vr_max_a16(h, sp.Lv, N / 1e6, b * d, cs.fc / 1e6, mu, As / (b * h), b, z, 1.15) * 1e6)
    assert sc1.VR == pytest.approx(exp1, rel=1e-9)


def _vrd_ec2_by_hand(bw, d, fck, fyk, asw, s, N, Ac, gc, gs):
    """EN 1992-1-1 6.2.3(3) (6.8), (6.9) with z = 0.9 d, nu1 = 0.6 (1 - fck/250), alpha_cw (6.11aN), the best
    cot(theta) in 1..2.5: where VRd,s = VRd,max if inside, else an end (MPa, m, N -> N)."""
    fcd, fywd = fck / gc, fyk / gs
    z = 0.9 * d
    nu1 = 0.6 * (1 - fck / 250)
    scp = N / Ac / 1e6
    acw = 1 + scp / fcd if scp <= 0.25 * fcd else (1.25 if scp <= 0.5 * fcd else 2.5 * (1 - scp / fcd))
    if scp == 0:
        acw = 1.0
    vs = lambda c: asw / s * z * fywd * c * 1e6  # noqa: E731
    vm = lambda c: acw * bw * z * nu1 * fcd / (c + 1 / c) * 1e6  # noqa: E731
    # VRd,s grows with cot, VRd,max falls (cot >= 1): the best is where they meet, held within 1..2.5
    lo, hi = 1.0, 2.5
    if vs(hi) <= vm(hi):
        return vs(hi)
    if vs(lo) >= vm(lo):
        return vm(lo)
    for _ in range(100):
        c = 0.5 * (lo + hi)
        lo, hi = (c, hi) if vs(c) < vm(c) else (lo, c)
    return vs(0.5 * (lo + hi))


def test_vrd_ec2_and_vr_c_by_hand():
    # VRd,c (6.2a) / (6.2b), 300 x 500 (d 450 mm), 3 bars 20, fck 30, N 200 kN on 300 x 500, gamma_c 1.5
    As_l = 3 * math.pi * 0.01 ** 2
    k = min(1 + math.sqrt(200 / 450), 2.0)
    rho = As_l / (0.3 * 0.45)
    scp = min(0.2e6 / (0.3 * 0.5) / 1e6, 0.2 * 30 / 1.5)
    v = (0.18 / 1.5 * k * (100 * rho * 30) ** (1 / 3) + 0.15 * scp) * 300 * 450
    vmin = (0.035 * k ** 1.5 * 30 ** 0.5 + 0.15 * scp) * 300 * 450
    got, how = PF.vrd_ec2(0.3, 0.45, 30e6, 400e6, 0.0, 0.0, 0.2e6, 0.3 * 0.5, 1.5, 1.15, As_l)
    assert got == pytest.approx(max(v, vmin), rel=1e-12) and "6.2a" in how
    # VRd,s / VRd,max: stirrups 2 legs 10 at 150 mm, fywk 400
    asw = 2 * math.pi * 0.005 ** 2
    got, how = PF.vrd_ec2(0.3, 0.45, 30e6, 400e6, asw, 0.15, 0.2e6, 0.3 * 0.5, 1.5, 1.15)
    assert got == pytest.approx(_vrd_ec2_by_hand(0.3, 0.45, 30, 400, asw, 0.15, 0.2e6, 0.15, 1.5, 1.15), rel=2e-3)
    # VR,c of EN 1998-3 A.3.2.4: C = 0.18 (gamma_c 1), the strength given, the same expressions
    from structstudio.design.hinges_en1998_3 import vr_c_ec2
    v1 = (0.18 * k * (100 * rho * 30) ** (1 / 3) + 0.15 * min(0.2e6 / 0.15 / 1e6, 0.2 * 30)) * 300 * 450
    assert vr_c_ec2(0.3, 0.45, As_l, 30e6, 0.2e6, 0.15) == pytest.approx(v1, rel=1e-12)


def test_partial_factor_choices():
    assert PF.CheckOptions().gammas() == (1.5, 1.15)
    assert PF.CheckOptions(partial="accidental").gammas() == (1.2, 1.0)
    assert PF.CheckOptions(partial="typed", gamma_c=1.3, gamma_s=1.1).gammas() == (1.3, 1.1)


def test_joint_check_by_hand(en_pushed):
    """EN 1998-1 5.5.2.3 (5.23) and 5.5.3.3 (5.33) x 0.8 at the portal's roof joints (exterior: one beam)."""
    m, r = en_pushed
    joints = PF.joint_checks(m, r, "PUSH+X", -1)
    assert {j.point for j in joints} == {"P0", "P6"}
    from structstudio.design import hinges_en1998_3 as EN
    from structstudio.design.interaction import column_section
    from structstudio.model.beam_lines import beam_lines
    for j in joints:
        assert j.kind == "exterior" and j.direction == "X"
        info = next(hp.source_info for hp in m.hinge_properties.values() if hp.source_info.get("member") == "column")
        fac = tuple(info["factors"])
        g = EN.beam_geometry(m, "B0", beam_lines(m, ["B0"]), fac)
        end = "I" if m.frames["B0"].point_i == j.point else "J"
        bars = g["ends"][end][0]
        As1 = max(sum(x[2] for x in bars if x[0] > 0), sum(x[2] for x in bars if x[0] <= 0))
        Vjhd = 1.2 * As1 * g["fy"] - 0.0  # roof: no column above
        col = "C0" if j.point == "P0" else "C6"
        cs = column_section(m, col)
        fc = cs.fc * fac[0] / 1e6
        fcd, eta = fc / 1.5, 0.6 * (1 - fc / 250)
        bb = np.asarray(cs.bars).reshape(-1, 3)
        hjc = float(np.ptp(bb[:, 0]))
        poly = np.asarray(cs.outline)
        hc, bc = float(np.ptp(poly[:, 0])), float(np.ptp(poly[:, 1]))
        bw = float(np.ptp(np.asarray(g["outline"])[:, 1]))
        bj = min(bc, bw + 0.5 * hc) if bc > bw else min(bw, bc + 0.5 * hc)
        cap = 0.8 * eta * fcd * 1e6 * math.sqrt(1 - 0 / eta) * bj * hjc
        assert j.Vjhd == pytest.approx(Vjhd, rel=1e-9)
        assert j.VR == pytest.approx(cap, rel=1e-9)
    # no EN hinges: no joints checked
    m2, r2 = _pushed("DPT 1303-57")
    assert PF.joint_checks(m2, r2, "PUSH+X", -1) == []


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
    # (24 Dec 2026, Codex X1: from the state the push starts from, under the vertical loads - before, from 0)
    D = [x["Displacement"] - d.rows[0]["Displacement"] for x in d.rows]
    V = [x["BaseForce"] - d.rows[0]["BaseForce"] for x in d.rows]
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
    kr = next(i for i, c in enumerate(cols) if c in ("Status", "Performance") or c.startswith("Range"))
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


# ---- a two-storey, two-bay frame: an interior joint with a column above; N2 with two levels ------------
def _frame2():
    import sys
    import os
    sys.path.insert(0, os.path.dirname(__file__))
    from test_rebar_qa import _model
    from test_beam_rebar import _bars, _span
    from structstudio.model.beam_rebar import write_span
    from structstudio.model.column_rebar import ColumnRebar
    from structstudio.model.loads import LoadPattern
    from structstudio.model.model import Frame, Point
    m = _model(xs=(0, 6, 12), cols=(0, 6, 12))
    m.materials["C28"].weight_density = 24.0
    for x in (0, 6, 12):
        m.points[f"R{x}"] = Point(f"R{x}", x, 0, 6)
        m.frames[f"D{x}"] = Frame(f"D{x}", f"P{x}", f"R{x}", "C40", type="Column", story="S2")
    for a, b in ((0, 6), (6, 12)):
        m.frames[f"E{a}"] = Frame(f"E{a}", f"R{a}", f"R{b}", "B30x60", story="S2")
    for c in [f"C{x}" for x in (0, 6, 12)] + [f"D{x}" for x in (0, 6, 12)]:
        m.frames[c].rebar = ColumnRebar(long_material="SD40", tie_material="SR24", cover=0.04, bar_size="DB20",
                                        tie_size="RB9", bars_2=3, bars_3=3, tie_spacing=0.15)
    for bname in ("B0", "B6", "E0", "E6"):
        write_span(m, _span(m, bname), _bars(top_start=(3, "DB20"), top_end=(3, "DB20")))
    m.load_patterns["Dead"] = LoadPattern("Dead", "Dead", 1.0)
    return m


@pytest.fixture(scope="module")
def frame2_en():
    from structstudio.design import hinges_dpt1303 as HD
    from structstudio import analyze
    m = _frame2()
    grav = HD.gravity_forces(m, HD.gravity_case_loads(m))
    opt = HD.AutoOptions(standard="EN 1998-3")
    HD.apply(m, HD.auto_hinges(m, list(m.frames), opt, grav), opt)
    HD.setup_cases(m, HD.CaseOptions(directions=("+X",), n_steps=30))
    return m, analyze(m, ["Modal", "NLGRAV", "PUSH+X"])


def test_interior_joint_with_a_column_above(frame2_en):
    m, r = frame2_en
    rows = {j.point: j for j in PF.joint_checks(m, r, "PUSH+X", -1)}
    j = rows["P6"]
    assert j.kind == "interior"
    from structstudio.design import hinges_en1998_3 as EN
    from structstudio.design.interaction import column_section
    from structstudio.model.beam_lines import beam_lines
    info = next(hp.source_info for hp in m.hinge_properties.values() if hp.source_info.get("member") == "column")
    fac = tuple(info["factors"])
    lines = beam_lines(m, ["B0", "B6", "E0", "E6"])
    gl, gr = EN.beam_geometry(m, "B0", lines, fac), EN.beam_geometry(m, "B6", lines, fac)
    bl, br = gl["ends"]["J"][0], gr["ends"]["I"][0]
    top = lambda bars: sum(x[2] for x in bars if x[0] > 0)  # noqa: E731
    bot = lambda bars: sum(x[2] for x in bars if x[0] <= 0)  # noqa: E731
    As = max(top(bl) + bot(br), top(br) + bot(bl))
    ef = r.frame_end_forces_at("D6", "PUSH+X", -1)
    fF = m.units.factor("force")
    Vc = abs(float(ef[0][1])) * fF  # D6 vertical: local 2 = +X
    N = -float(ef[0][0]) * fF
    assert j.Vjhd == pytest.approx(1.2 * As * max(gl["fy"], gr["fy"]) - Vc, rel=1e-9)
    cs = column_section(m, "D6")
    fc = cs.fc * fac[0] / 1e6
    fcd, eta = fc / 1.5, 0.6 * (1 - fc / 250)
    nud = N / (0.4 * 0.4 * fcd * 1e6)
    bb = np.asarray(cs.bars).reshape(-1, 3)
    hjc = float(np.ptp(bb[:, 0]))
    bj = min(0.4, 0.3 + 0.5 * 0.4)  # bc 0.4 > bw 0.3: (5.34a)
    assert j.VR == pytest.approx(eta * fcd * 1e6 * math.sqrt(1 - nud / eta) * bj * hjc, rel=1e-9)
    assert rows["P0"].kind == rows["P12"].kind == "exterior"


def test_n2_transformation_and_target_by_hand(frame2_en):
    """Annex B by hand on the push's own levels: Gamma, m*, then (B.6)-(B.13)."""
    from structstudio.design import n2_ec8 as N2
    m, r = frame2_en
    pp = r.cases["PUSH+X"].history["push_pattern"]
    z, F, M = pp["z"], pp["force"], pp["mass"]
    assert len([x for x in M if x > 0]) == 3  # base, 3 m, 6 m
    n = z.index(max(z))
    phi = [(F[i] / M[i]) / (F[n] / M[n]) if M[i] > 0 else 0 for i in range(len(z))]
    ms = sum(M[i] * phi[i] for i in range(len(z)))
    gam = ms / sum(M[i] * phi[i] ** 2 for i in range(len(z)))
    tr = N2.transformation(z, F, M, max(z))
    assert tr.m_star == pytest.approx(ms, rel=1e-12) and tr.gamma == pytest.approx(gam, rel=1e-12)
    rows = r.pushover_curve("PUSH+X")
    fL, fF = m.units.factor("length"), m.units.factor("force")
    D = [abs(x["Displacement"]) * fL for x in rows]
    V = [abs(x["BaseForce"]) * fF for x in rows]
    Se = lambda T: 0.8 if T < 0.5 else 0.8 * 0.5 / T  # noqa: E731
    for Tc in (0.05, 0.5):
        res = N2.target(D, V, tr, Se, Tc, "peak", cap_3=True)
        ds = [d / gam for d in D]
        Fs = [v / gam for v in V]
        k = max(range(len(Fs)), key=lambda i: Fs[i])
        dm, Fy = ds[k], Fs[k]
        Em = sum(0.5 * (Fs[i] + Fs[i - 1]) * (ds[i] - ds[i - 1]) for i in range(1, k + 1))
        dy = 2 * (dm - Em / Fy)
        T = 2 * math.pi * math.sqrt(ms * dy / Fy)
        det = Se(T) * 9.80665 * (T / (2 * math.pi)) ** 2
        if T >= Tc or Fy / ms >= Se(T) * 9.80665:
            dts = det
        else:
            qu = Se(T) * 9.80665 * ms / Fy
            dts = min(max(det / qu * (1 + (qu - 1) * Tc / T), det), 3 * det)
        assert res.T_star == pytest.approx(T, rel=1e-9)
        assert res.dy_star == pytest.approx(dy, rel=1e-9)
        assert res.dt == pytest.approx(gam * dts, rel=1e-9)


def test_n2_refuses_what_it_cannot_do():
    from structstudio.design import n2_ec8 as N2
    with pytest.raises(ValueError):
        N2.transformation([0, 3], [10.0, 5.0], [0.0, 5.0], 3)  # a load where there is no mass
    with pytest.raises(ValueError):
        N2.transformation([0, 3], [0.0, 5.0], [1.0, 5.0], 2.0)  # control not at a level
    tr = N2.transformation([3, 6], [1.0, 2.0], [1.0, 1.0], 6)
    assert tr.phi == [0.5, 1.0] and tr.m_star == 1.5 and tr.gamma == pytest.approx(1.5 / 1.25)
    with pytest.raises(ValueError):
        N2.target([0, 1, 2], [0, 1, 1], tr, lambda T: 1.0, 0.0)  # Tc not typed


def test_n2_qu_branch_and_cap():
    """Short period, strength below the elastic demand: (B.10), (B.11), and the AC1 limit 3 d_et*."""
    from structstudio.design import n2_ec8 as N2
    tr = N2.Transform(1000.0, 1.0, [1.0], [0.0], 0)
    D = [0.0, 0.001, 0.05]
    V = [0.0, 1000.0, 1000.0]  # elastic-perfectly plastic: d_m* at the peak = 0.001 -> dy* = 0.001
    T = 2 * math.pi * math.sqrt(1000 * 0.001 / 1000)
    r = N2.target(D, V, tr, lambda t: 3.0, 0.8, "peak", cap_3=False)
    det = 3.0 * 9.80665 * (T / (2 * math.pi)) ** 2
    qu = 3.0 * 9.80665 * 1000 / 1000
    assert r.case == "(B.10)" and r.qu == pytest.approx(qu)
    assert r.dt == pytest.approx(max(det / qu * (1 + (qu - 1) * 0.8 / T), det), rel=1e-9)
    rc = N2.target(D, V, tr, lambda t: 3.0, 0.8, "peak", cap_3=True)
    assert rc.capped and rc.dt == pytest.approx(3 * det, rel=1e-9)


def test_coefficient_method_c0_table():
    from structstudio.design.target_dpt1303 import c0_table
    assert c0_table(1, 2) == 1.0 and c0_table(10, 2) == 1.5 and c0_table(30, 0) == 1.3
    assert c0_table(4, 2) == pytest.approx(1.35) and c0_table(2, 1) == 1.15
    assert c0_table(7.5, 2) == pytest.approx(1.45)


def test_asce_cm_uses_the_elastic_period():
    """41-06 / 41-13: Cm = 1 when the fundamental period T > 1 s (Ti here); DPT keeps its Te rule."""
    from structstudio.design import target_dpt1303 as TD
    D = [0.0, 0.01, 0.05, 0.2]
    V = [0.0, 100.0, 300.0, 320.0]
    a = TD.target_displacement(D, V, 1.2, 2000.0, lambda T: 0.3, "D", 1.3, 0.8, standard="ASCE 41-13")
    assert a.Cm == 1.0
    b = TD.target_displacement(D, V, 0.5, 2000.0, lambda T: 0.3, "D", 1.3, 0.8, standard="ASCE 41-13")
    assert b.Cm == 0.8 or b.Te > 1.0
    assert any("7.4.3.3.2" in n for n in b.notes)


def test_atc40_bilinear_equal_areas():
    """ATC-40 8.2.2.1: line at the initial stiffness, line back from (api, dpi); areas equal."""
    from structstudio.design.fema440 import atc40_bilinear
    from structstudio.design.target_dpt1303 import _area, _interp_v
    sd = [0.0, 0.01, 0.02, 0.04, 0.08]
    sa = [0.0, 0.2, 0.3, 0.36, 0.40]
    K = 20.0
    ay, dy, api = atc40_bilinear(sd, sa, 0.06, K)
    assert dy == pytest.approx(ay / K)
    assert api == pytest.approx(_interp_v(sd, sa, 0.06))
    bil = 0.5 * ay * dy + 0.5 * (ay + api) * (0.06 - dy)
    assert bil == pytest.approx(_area(sd, sa, 0.06), rel=1e-12)
    with pytest.raises(ValueError):
        atc40_bilinear(sd, sa, 0.005, K)  # on the elastic line


def test_en_av_auto_by_my_against_lv_vrc():
    """EN 1998-3 A.3.2.4: av = 1 when My > Lv VR,c (EN 1992-1-1 6.2.2(1)), else 0 - worked out per end."""
    from structstudio.design import hinges_dpt1303 as HD
    m = _frame2()
    grav = HD.gravity_forces(m, HD.gravity_case_loads(m))
    rep = HD.auto_hinges(m, list(m.frames), HD.AutoOptions(standard="EN 1998-3", en_av=-1.0), grav)
    seen = set()
    for h in rep.hinges:
        txt = " ".join(h.notes) + h.row
        assert "av " in txt
        if "VR,c" in txt:
            seen.add(h.frame)
    assert seen  # the comparison is shown
    from structstudio.design import hinges_en1998_3 as EN
    s = EN.ENSide(1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1.0, 0.5, 0.45, 0.05, 0.02, av=1.0, vr_c=0.5)
    assert "My" in EN.describe(s)


def test_n2_in_the_window_needs_tc(dpt_pushed):
    from structstudio.model.loads import ResponseSpectrumFunction
    _a = _app()
    m, res = _pushed("DPT 1303-57")
    m.functions["RS"] = ResponseSpectrumFunction("RS", [0.0, 0.15, 0.5, 2.0], [0.5, 1.25, 1.25, 0.31])
    d = _pushover_dialog((m, res))
    d.t_method.setCurrentIndex(d.t_method.findData("n2"))
    assert d.t_tc.isVisibleTo(d) and not d.t_soil.isVisibleTo(d) and not d.t_c0.isVisibleTo(d)
    d.t_sa_src.setCurrentIndex(d.t_sa_src.findData("RS"))
    assert d.calc_target() is None and "Tc" in d.t_out.text()
    d.t_tc.setValue(0.5)
    r = d.calc_target()
    assert r is not None and "Annex B" in d.t_out.text() and "(B.13)" in d.t_out.text()
    d.t_tc.setValue(0.6)
    assert d.target is None  # an input changed
    for meth in ("asce06", "asce13"):
        d.t_method.setCurrentIndex(d.t_method.findData(meth))
        assert d.t_c0_row.isVisibleTo(d)
        d.t_stories.setValue(3)
        d.t_c0_kind.setCurrentIndex(2)
        d.t_c0_btn.click()
        assert d.t_c0.value() == pytest.approx(1.3)
        assert d.calc_target() is not None and ("3.3.3.3.2" if meth == "asce06" else "7.4.3.3.2") in d.t_out.text()
    d.close()


def test_check_window_partial_factors_and_joints(frame2_en):
    _a = _app()
    from types import SimpleNamespace
    from structstudio.app.hinge_dialogs import PerformanceCheckDialog
    m, r = frame2_en
    d = PerformanceCheckDialog(SimpleNamespace(model=m, results=r), "PUSH+X", -1)
    assert d.jtable.rowCount() == len(PF.joint_checks(m, r, "PUSH+X", -1)) > 0
    vr1 = [x for x in d.rows if x.shear][0].shear[0][1].VR
    d.partial.setCurrentIndex(d.partial.findData("accidental"))
    vr2 = [x for x in d.rows if x.shear][0].shear[0][1].VR
    assert vr2 > vr1  # smaller partial factors: higher capacity
    d.joints.setChecked(False)
    assert d.jtable.rowCount() == 0
    d.close()
