"""22 Dec 2026 (afternoon), owner: the tables' values as the default, and the concrete rotations worked out from the
section must not come out higher than they should.  The shear strength that falls with ductility (Priestley, Calvi and
Kowalsky 2007, 4.7.3 and Example 4.3), the strain limits of ASCE 41-17 10.3.3.1, the hold to the table, what comes after
C, lateral-torsional buckling and C3-9 to C3-11 of AISC 342-22, single M2 / M3 hinges and Auto Hinges with each
member's own values.  Answers by hand from those pages."""
from __future__ import annotations

import itertools
import math
import os
import sys

import numpy as np
import pytest
from PySide6 import QtWidgets

sys.path.insert(0, os.path.dirname(__file__))
from test_codex_hinge_e1_e5_20261222 import _generated, _rc_column  # noqa: E402
from test_codex_retest_20261222 import FYE, H, W1, _z  # noqa: E402
from test_hinge_rotations_20261222 import _compare, _is, _pc, _steel  # noqa: E402
from test_hinges_dpt1303_20261220 import _portal  # noqa: E402

from structstudio import Model, analyze  # noqa: E402
from structstudio.design import hinge_limits as HL  # noqa: E402
from structstudio.design import hinges_aisc342 as A342  # noqa: E402
from structstudio.design import hinges_dpt1303 as HD  # noqa: E402
from structstudio.design import performance as PF  # noqa: E402
from structstudio.design import section_capacity as SC  # noqa: E402
from structstudio.design.hinges_steel41 import NoPlastic  # noqa: E402
from structstudio.model import FrameSection  # noqa: E402
from structstudio.model.nonlinear import FrameHingeAssignment, HingeProperty  # noqa: E402

F = 379.21168e6


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


# ------------------------------------------------------------------ shear, Example 4.3 of the book
def test_shear_strength_of_the_books_example():
    """Circular column D 1.8 m, LC 5 m, f'ce 39, rho_l 0.025, hoops D20 at 120, fyh 420, P 3.82 MN, c 0.46 m, c0 40 mm,
    yielding both ways: p. 191 VC 3.68, VP 0.512, VS 3.887, total 8.083 MN; from a curvature ductility of 13 VC 0.635.
    (The total printed there, 4.034, is not the sum of its parts, 5.034; Fig. 4.29 shows 5.)"""
    sh = SC.Shear(39e6, math.pi * 0.81, 1.8, 5.0, 0.025, math.pi / 2 * 314e-6, 420e6, 0.12, 0.04, 3.82e6)
    vc, vs, vp = sh.parts(1.0, 0.46)
    assert (vc / 1e6, vs / 1e6, vp / 1e6) == pytest.approx((3.68, 3.887, 0.512), rel=3e-3)
    assert sh.strength(1.0, 0.46) / 1e6 == pytest.approx(8.083, rel=1e-3)
    assert sh.parts(13.0, 0.46)[0] / 1e6 == pytest.approx(0.635, rel=2e-3)
    assert sh.strength(20.0, 0.46) / 1e6 == pytest.approx(5.034, rel=1e-3)


def test_gamma_of_figure_422b():
    g = SC.gamma_ucsd
    assert (g(1, True), g(13, True), g(3, False), g(15, False)) == pytest.approx((0.29, 0.05, 0.29, 0.05))
    assert g(7, True) == pytest.approx(0.17) and g(9, False) == pytest.approx(0.17) and g(0.5, True) == 0.29


def _book_column(over=1.0, **k):
    """Examples 4.1 - 4.3: 52 D40, fy 546 (1.3 x 420); 1.35 fu / fy (not given)."""
    n, R = 52, 0.9 - 0.04 - 0.01 - 0.02
    bars = [(R * math.cos(2 * math.pi * i / n), R * math.sin(2 * math.pi * i / n), 65300e-6 / n) for i in range(n)]
    out = [(0.9 * math.cos(2 * math.pi * i / 96), 0.9 * math.sin(2 * math.pi * i / 96)) for i in range(96)]
    return SC.concrete(out, bars, 39e6, 546e6, 1.35 * 546e6, 200e9, 5000e6 * math.sqrt(39), 3.82e6, 0.0, 5.0, 0.04,
                       (314e-6, 1, 1, 0.12, 0.02), 420e6, circular=True, eps_su=0.10, eps_su_ties=0.12, over=over, **k)


def test_moment_curvature_of_the_books_example():
    """Table 4.1: first yield 18.87 MN m at 0.00242 1/m; the nominal strength 26.21 (row 9); Lp 0.961 m.  Shear is not
    met before the flexural limit when shear deformation is left out (the dashed line of Fig. 4.29)."""
    c = _book_column()
    assert c.M1 / 1e6 == pytest.approx(18.87, rel=0.02) and c.phi1 == pytest.approx(0.00242, rel=0.03)
    assert c.MN / 1e6 == pytest.approx(26.21, rel=0.01) and c.Lp == pytest.approx(0.961, rel=1e-3)
    assert c.phi_v == math.inf


def _square(b=0.4, s=0.15, dt=0.009, db=0.025, n=4, LC=0.8, P=600e3, fc=25e6, **k):
    c = b / 2 - 0.04 - dt - db / 2
    g = np.linspace(-c, c, n)
    bars = [(y, z, math.pi * db ** 2 / 4) for y in g for z in g if max(abs(y), abs(z)) > c - 1e-9]
    out = [(-b / 2, -b / 2), (b / 2, -b / 2), (b / 2, b / 2), (-b / 2, b / 2)]
    return bars, SC.concrete(out, bars, fc, 400e6, 560e6, 200e9, 4700e6 * math.sqrt(fc / 1e6), P, 0.0, LC, db,
                             (math.pi * dt ** 2 / 4, 2, 2, s, dt), 240e6, **k)


def test_shear_governs_a_short_column():
    """A column with bars and span so that M / LC (bars at 1.3 fy) meets the falling shear strength after yield: the
    rotation stops there, and the strength at that point is the sum written out by hand."""
    found = 0
    for LC in (1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0):
        try:
            bars, c = _square(LC=LC, s=0.10)
        except NoPlastic:
            continue
        if c.phi_v == math.inf:
            continue
        found += 1
        flex = _square(LC=LC, s=0.10, shear=False)[1]
        assert flex.theta_u > c.theta_u == pytest.approx((c.phi_v - c.phi_y) * c.Lp)
        v = float(c.shear.split("V ")[1].split(" kN")[0]) * 1e3
        parts = [float(x.split()[1]) * 1e3 for x in c.shear.split("= ")[1].split(", Eq")[0].split(" + ")]
        assert v == pytest.approx(sum(parts), abs=2e3)
        mu = c.phi_v / c.phi_y
        rho = sum(b[2] for b in bars) / 0.16
        gam = 0.29 - 0.24 * min(max((mu - 1) / 12, 0), 1)
        vc = min(max(3 - LC / 0.4, 1), 1.5) * min(0.5 + 20 * rho, 1) * gam * math.sqrt(25) * 0.8 * 0.16 * 1e6
        assert parts[0] == pytest.approx(vc, abs=1e3)
    assert found >= 1


def test_shear_before_yield_is_no_plastic_rotation():
    with pytest.raises(NoPlastic, match="shear"):
        _square(LC=0.45, s=0.30, dt=0.006, P=0.0)


def test_ties_that_do_not_hold_the_bars():
    """fu / fy 1.4: ties to (3 + 6 x 0.4) 25 = 135 mm; over it the extreme fibre stops at 0.005 (ASCE 41-17 10.3.3.1)."""
    a, b = _square(s=0.13, LC=2.0)[1], _square(s=0.14, LC=2.0)[1]
    assert "0.005" not in a.why_u and b.why_u == "concrete 0.005, not confined"
    assert b.theta_u < a.theta_u and "135 mm" in b.notes[0]


def test_never_over_the_table():
    """96 columns (ties, axial force, height): the section's own values are over the table's for some; those a hinge
    uses never are; without the hold they are the section's."""
    over = 0
    for s, legs, pr, h in itertools.product((0.075, 0.10, 0.15, 0.20), (2, 3), (0.05, 0.2, 0.4), (1.6, 2.4, 3.0, 4.0)):
        m = _rc_column()
        r = m.frames["C0"].rebar
        r.tie_spacing, r.tie_legs_2, r.tie_legs_3 = s, legs, legs
        m.points["P0"].z = h
        P = pr * 30e6 * 0.16
        t = HL.by_table(m, "C0", "M3", P, h)[0]
        x = HL.by_section(m, "C0", "M3", P, h / 2)[0]
        u = HL.by_section_held(m, "C0", "M3", P, h, 0.5)[0]
        free = HL.by_section_held(m, "C0", "M3", P, h, 0.5, cap=False)[0]
        over += x.cp > t.cp
        for k in ("C", "io", "ls", "cp"):
            assert getattr(u, k) == min(getattr(x, k), getattr(t, k)) and getattr(free, k) == getattr(x, k)
        assert u.E == max(t.E, u.C) and u.c == t.c and free.E >= free.C
    assert 0 < over < 96


# ------------------------------------------------------------------ AISC 342-22: buckling, member checks, axial
def test_lateral_torsional_buckling():
    """F2-3 / F2-4 give what pi / Lb sqrt(E Iy G J + (pi E / Lb)^2 Iy Cw) does (the Specification's own note); at Lp
    Mp, at Lr 0.7 Fy Sx; the flange of W1 is compact."""
    s = _is(W1)
    Sx, ho = s.I33 / 0.15, 0.3 - 0.016
    J = (2 * 0.2 * 0.016 ** 3 + ho * 0.010 ** 3) / 3
    Cw = s.I22 * ho ** 2 / 4
    for Lb in (12.0, 20.0):
        mcr = math.pi / Lb * math.sqrt(s.E * s.I22 * s.E / 2.6 * J + (math.pi * s.E / Lb) ** 2 * s.I22 * Cw)
        assert A342._ltb(s, F, Lb, 1.0) == pytest.approx(mcr, rel=0.01)
    Lp = 1.76 * s.ry * math.sqrt(s.E / F)
    assert A342._ltb(s, F, Lp, 1.0) == pytest.approx(s.Z33 * F, rel=1e-12)
    M, psi, how = A342.flexure(s, F, "33", 4.0, 1.0)
    Mp = s.Z33 * F
    assert 0 < psi < 1 and M < Mp and psi == pytest.approx(1 - (Mp - M) / (Mp - 0.7 * F * Sx)) and "lateral" in how
    r0, r = A342.beam(s, F, 8.0), A342.beam(s, F, 8.0, "33", 4.0, 1.0)
    assert r.a == pytest.approx(psi * r0.a) and r.cp == pytest.approx(psi * r0.cp) and r.c == r0.c
    assert A342.beam(s, F, 8.0, "33", 0.5, 1.0) == r0  # (Lb under Lp)
    with pytest.raises(NoPlastic, match="psi"):
        A342.beam(s, F, 30.0, "33", 30.0, 1.0)


def test_noncompact_flange():
    """bf / 2tf = 250 / 20 = 12.5 between 0.38 and 1.0 sqrt(E / Fye): F3-1 and F6-2."""
    s = _is(dict(t3=0.3, t2=0.25, tf=0.010, tw=0.010))
    k = math.sqrt(200e9 / F)
    t = (12.5 - 0.38 * k) / (0.62 * k)
    for ax, Z, S in (("33", s.Z33, s.I33 / 0.15), ("22", s.Z22, s.I22 / 0.125)):
        Mp = min(Z, 1.6 * S if ax == "22" else Z) * F
        assert A342.flexure(s, F, ax)[0] == pytest.approx(Mp - (Mp - 0.7 * F * S) * t, rel=1e-12)


def test_member_checks_by_hand():
    s = _is(W1)
    A, z3, z2, _i3, _i2 = _z(W1)
    P, Mx, My = 0.25 * A * F, 100e3, 30e3
    c = A342.member_checks(s, F, P, Mx, My, 3.0)
    from structstudio.design.hinges_steel41 import pcl_360_10
    pcl = pcl_360_10(s, 3.0, 3.0)[0]
    q = P / pcl
    mcx = 9 / 8 * (1 - q) * A342._ltb(s, F, 3.0, 1.0)
    mcy = z2 * F * (1 - 0.25 / 4)
    assert q > 0.2 and c.c9 == pytest.approx(Mx / mcx + My / mcy, rel=1e-9)
    assert c.c10 == pytest.approx(0.25 / 0.75) and c.c11 == pytest.approx(q)
    assert A342.member_checks(s, F, P, Mx, 0.10 * mcy, 3.0).c9 == pytest.approx(Mx / mcx)  # (under 0.15: left out)
    assert A342.member_checks(s, F, 0.8 * A * F, 0.0, 0.0, 1.0).worst > 1.0
    assert z3 > 0


def test_cb_of_a_straight_diagram():
    assert HL.cb_linear(0.5, 1.0) == pytest.approx(12.5 / 5.5)   # (M to -M)
    assert HL.cb_linear(1.0, 1.0) == pytest.approx(12.5 / 7.5)   # (M to 0: 2.5 + 3 x 0.75 + 4 x 0.5 + 3 x 0.25)
    assert HL.cb_linear(0.5, 0.5) == 1.0


def test_axial_deformation_at_E():
    """Steel 7 dT (C3.3) and n dc (C3.4, n = 5.6 (lam / lam_hd)^-1.7 (L/r / sqrt(E / Fy))^0.40); concrete 0.03 and 0.01
    of the length less the yield (Table 10-17)."""
    m = _steel("table")
    A, _z3, _z2, _i3, i2 = _z(W1)
    eT, eC, _t = HL.axial_E(m, "C", 0.0, H, FYE * 1e3, 1.0)
    assert eT == pytest.approx(7 * FYE / 200e6 * H, rel=1e-9)
    k = math.sqrt(200e6 / FYE)
    n = 5.6 * max(6.25 / (0.30 * k), 26.8 / (2.5 * k)) ** -1.7 * (H / math.sqrt(i2 / A) / math.sqrt(200e6 / 344737.89)) ** 0.4
    fe = math.pi ** 2 * 200e6 / (H / math.sqrt(i2 / A)) ** 2
    assert eC == pytest.approx((n - 1) * 0.658 ** (FYE / fe) * FYE / 200e6 * H, rel=1e-6)
    eT, eC, _t = HL.axial_E(_rc_column(), "C0", 0.0, 3.0, 0.0, 1.0)
    assert eT == pytest.approx((0.03 - 0.002) * 3.0)


# ------------------------------------------------------------------ the hinges
def test_new_parametric_hinges_start_from_the_table():
    from structstudio.app.hinge_dialogs import default_hinge
    from structstudio.engine.nonlinear.hinge_place import start_values
    m = _rc_column()
    for kind, dof in (("steel", "PARS"), ("concrete", "PARC")):
        p = default_hinge("N", kind, dof, m.units)
        assert p.par["limits"] == "table" and start_values(p, m.units) == []


def test_unbraced_length_lowers_the_yield_moment():
    m = _steel("table", par={"lb": 1.0})
    top = m.points[m.frames["C"].point_j]
    top.z = 12.0
    d = {n: x for n, _q, x, _s in _generated(m)[0]["param"]}
    s = _is(W1)
    M = A342.flexure(s, FYE * 1e3, "33", 12.0, 12.5 / 5.5)[0]
    assert d["Bending 3, M3 SF"] == pytest.approx(min(M, s.Z33 * FYE * 1e3), rel=1e-6)
    m.hinge_properties["H"].lc_ratio = 1.0
    d = {n: x for n, _q, x, _s in _generated(m)[0]["param"]}
    assert d["Bending 3, M3 SF"] == pytest.approx(A342.flexure(s, FYE * 1e3, "33", 12.0, 12.5 / 7.5)[0], rel=1e-6)


def _own(std, **tb):
    return HingeProperty("Q", "M3", points=[(0, 1), (0, 1), (0, 0), (0, 0)], yield_from_member=True,
                         hysteresis="Takeda", table=dict({"standard": std}, **tb))


@pytest.mark.parametrize("std,how", [(HD.MEMBER_TABLE, "table"), (HD.MEMBER_SECTION, "section")])
def test_single_hinges_take_each_members_own_values(std, how):
    m = _portal()
    m.hinge_properties["Q"] = _own(std)
    for f in ("C0", "B0"):
        m.frames[f].hinges = [FrameHingeAssignment("Q", 0.0), FrameHingeAssignment("Q", 1.0)]
    m = Model.from_dict(m.to_dict())
    rows = {(r["frame"], r["end"]): r for r in _generated(m)}
    assert not any(r["error"] for r in rows.values())
    cmp = [r for r in _compare(m) if r["end"] == "I"]
    for r in cmp:
        u = rows[(r["frame"], "I")]["used"]
        neg = r["side"] == "-"
        pts = u["points_neg"] if neg and u["points_neg"] else u["points"]
        acc = u["acceptance_neg"] if neg and u["acceptance_neg"] else u["acceptance"]
        want = r["table"] if how == "table" else tuple(min(a, b) for a, b in zip(r["table"], r["section"]))
        assert (pts[1][0],) + tuple(acc) == pytest.approx(want, rel=1e-9)
    beam = rows[("B0", "I")]["used"]
    mp, mn = HD.member_yield(m, "B0", "M3", "I", {"member": "beam"})
    assert beam["force_sf"] == pytest.approx(mp) and beam["force_sf_neg"] == pytest.approx(mn)
    assert HD.generated_hinges(m)[0].get("error") is None


def test_single_steel_hinge_yields_at_the_reduced_moment():
    """An M3 hinge on W1 with 300 kN dead: MCE = Z Fye (1 - p / 2) (C3-5)."""
    m = _steel("typed")
    m.hinge_properties["H"] = HingeProperty("H", "M3", points=[(0, 1), (0, 1), (0, 0), (0, 0)], yield_from_member=True,
                                            hysteresis="Kinematic", table={"standard": HD.MEMBER_TABLE})
    m.load_patterns["G"].type = "Dead"
    m.load_patterns["X"].type = "Other"
    m.add_point_load(m.points[m.frames["C"].point_j], "G", force=(0, 0, -301.0))
    u = _generated(m)[0]["used"]
    A, z3, _z2, _i3, _i2 = _z(W1)
    assert u["gravity_P"] == pytest.approx(300e3)
    assert u["points"][0][1] == pytest.approx(z3 * FYE * 1e3 * (1 - 0.5 * 300 / (A * FYE)), rel=1e-6)
    assert u["points_neg"] is None and u["points"][3][0] == pytest.approx(0.07)


def test_auto_hinges_with_the_sections():
    m = _portal()
    grav = HD.gravity_forces(m, HD.gravity_case_loads(m, "ASCE 41-17"))
    for std in ("ASCE 41-17", "ASCE 41-13", HD.SOURCE):
        a = HD.auto_hinges(m, list(m.frames), HD.AutoOptions(standard=std), grav)
        b = HD.auto_hinges(m, list(m.frames), HD.AutoOptions(standard=std, rotations="section"), grav)
        assert [h.name for h in a.hinges] == [h.name for h in b.hinges] and a.hinges
        for x, y in zip(a.hinges, b.hinges):
            assert "section analysis" in y.row
            for p, q in ((x.params, y.params), (x.params_neg or x.params, y.params_neg)):
                assert all(q[i] <= p[i] for i in (0, 3, 4, 5)) and q[1] == max(p[1], q[0]) and q[2] == p[2]
    HD.apply(m, b, HD.AutoOptions())
    assert m.hinge_properties[b.hinges[0].name].points[1][0] == pytest.approx(b.hinges[0].params[0])


def test_performance_check_of_a_steel_column():
    r = analyze(_steel("table"), ["GR", "PUSH"])
    row = PF.check(r.model, r, "PUSH", 60, 1)[0][0]
    ef = r.frame_end_forces_at("C", "PUSH", 60)
    mx = abs(ef[0][5]) * 1e3
    s = _is(W1)
    from structstudio.design.hinges_steel41 import pcl_360_10
    q = 300e3 / pcl_360_10(s, 3.0, 3.0)[0]
    want = mx / ((1 - q / 2) * A342._ltb(s, FYE * 1e3, 3.0, 12.5 / 7.5))
    assert row.strength.c9 == pytest.approx(want, rel=1e-3) and row.strength.c11 == pytest.approx(q, rel=1e-6)
    assert any(k.endswith("M3") for k, _c in row.shear)


def test_a_table_that_is_missing_is_said():
    """A steel section the table has no row for: the section's analysis stands alone, all strength lost at C."""
    a = HL.Limits(0.02, None, None, 0.005, 0.015, 0.02, 0.1, "x")
    v = HL.held(a, None, True, "a Pipe section")
    assert (v.C, v.E, v.c) == (0.02, 0.02, 0.0) and "a Pipe section" in v.warn
    t = HL.Limits(0.01, 0.03, 0.3, 0.004, 0.02, 0.03, 0.0, "t")
    w = HL.held(a, t)
    assert w[:6] == (0.01, 0.03, 0.3, 0.004, 0.015, 0.02) and w.hard == pytest.approx(0.05) and "held" in w.text


# ------------------------------------------------------------------ the windows
def test_the_single_hinge_window(app):
    from structstudio.app.document import Document
    from structstudio.app.hinge_dialogs import HingePropertiesDialog
    m = _portal()
    m.add_hinge_property(HingeProperty("Q", "M3", points=[(0, 1.0), (0.02, 1.0)], acceptance=(0.005, 0.01, 0.02)))
    d = HingePropertiesDialog(Document(m), None, edit="Q", props=m.hinge_properties)
    try:
        d.source.setCurrentIndex(d.source.findData(HD.MEMBER_SECTION))
        # (22 Dec 2026, changed on purpose - owner: Lb / L is of steel members; the curve in place of a sentence)
        d.material = ""
        d._shown()
        assert not d.t_cap.isHidden() and not d.t_lb.isHidden() and d.t_member.isHidden() and d.t_expr.isHidden()
        d.t_lb.setValue(0.5)
        p = d.props["Q"]
        assert p.table["standard"] == HD.MEMBER_SECTION and p.table["lb_ratio"] == 0.5 and p.table["cap_table"]
        assert p.yield_from_member and not d.shape.isHidden() and d.shape.plot.series and d.t_row.text() == ""
        d.source.setCurrentIndex(d.source.findData(HD.MEMBER_TABLE))
        assert d.t_cap.isHidden() and d._kind_text(p).endswith(HD.MEMBER_TABLE)
        d.source.setCurrentIndex(d.source.findData("user"))
        assert p.table == {}
    finally:
        d.deleteLater()


def test_the_performance_window(app):
    from types import SimpleNamespace
    from structstudio.app.hinge_dialogs import PerformanceCheckDialog
    r = analyze(_steel("table"), ["GR", "PUSH"])
    d = PerformanceCheckDialog(SimpleNamespace(model=r.model, results=r), "PUSH", 40)
    try:
        heads = [d.table.horizontalHeaderItem(c).text() for c in range(d.table.columnCount())]
        assert float(d.table.item(0, heads.index("Member")).text()) > 0 and "C3-9" in d.table.item(
            0, heads.index("Notes")).text()
    finally:
        d.deleteLater()


def test_the_auto_window(app):
    from structstudio.app.document import Document
    from structstudio.app.hinge_dialogs import AutoHingesDialog
    d = AutoHingesDialog(Document(_portal()))
    try:
        d.standard.setCurrentIndex(d.standard.findData(HD.SOURCE))
        assert d.rot.currentData() == "table" and d.rot.isEnabled()
        d.standard.setCurrentIndex(d.standard.findData("EN 1998-3"))
        assert not d.rot.isEnabled()
    finally:
        d.deleteLater()


def test_concrete_parametric_hinge_drops_at_the_held_rotation():
    m = _rc_column(P_hinge=_pc("section"))
    r = next(x for x in _compare(m) if x["dof"] == "M3")
    assert r["used"] == pytest.approx(tuple(min(a, b) for a, b in zip(r["section"], r["table"])))
    m.hinge_properties["PC"].par["cap_table"] = False
    r = next(x for x in _compare(m) if x["dof"] == "M3")
    assert r["used"] == pytest.approx(r["section"])


# ------------------------------------------------------------------ owner, 16:11: usable without knowing hinges
def _steel_column(dead=0.0):
    m = _steel("typed")
    m.frames["C"].hinges = []
    m.load_patterns["G"].type, m.load_patterns["X"].type = "Dead", "Other"
    m.add_point_load(m.points[m.frames["C"].point_j], "G", force=(0, 0, -1.0 - dead))  # (the model's unit load is up)
    return m


def test_recommended_hinges_by_material_and_use():
    m = _portal()
    props, given, none = HL.recommended(m, list(m.frames))
    assert none == {} and given["B0"] == ["Concrete Beam"]
    # (22 Dec 2026, changed on purpose - owner: columns P-M2-M3; were M3 and M2 following P)
    assert given["C0"] == ["Concrete Column"]
    p = props["Concrete Column"]
    assert p.dof == "IPMM" and p.pm_surface == "ACI 318 phi 1" and p.table["standard"] == HD.MEMBER_TABLE
    m2 = _steel_column(300.0)
    props, given, none = HL.recommended(m2, ["C"])
    # (a free end: one curvature; nothing said of bracing: held at the ends only, Cb 1)
    assert given["C"] == ["Steel Column Cantilever"]
    p = props["Steel Column Cantilever"]
    assert p.dof == "PARS" and p.par == {"limits": "table", "lb": 0.99, "ends": "auto"} and p.lc_ratio == 1.0
    assert HL.cb_linear(1.0, 0.99) == 1.0 and p.pm_surface == "AISC 342-22"
    m.frames["C0"].rebar = None  # (no bars: none given, and why)
    _p, given, none = HL.recommended(m, list(m.frames))
    assert "C0" not in given and "bars" in none["C0"] and "B0" in given


def test_interacting_hinge_with_the_members_rotations_pushed():
    """On the C3-4 surface: M3 = Mp (1 - p / 2) at p = P / Pye < 0.2; the drop at a of Table C3.6 to c; levels at 0.5 a,
    0.75 b."""
    m = _steel_column(300.0)
    from structstudio.app.hinge_dialogs import default_hinge
    m.hinge_properties["I"] = default_hinge("I", "recommended", "IPMM", m.units)
    m.frames["C"].hinges = [FrameHingeAssignment("I", 0.0)]
    m.load_cases["PUSH"].target_displacement = 0.24
    m.load_cases["PUSH"].n_steps = 120
    A, z3, _z2, _i3, i2 = _z(W1)
    p = 300.0 / (A * FYE)
    a = 5.5 / 26.8 ** 0.95 / math.sqrt(H / math.sqrt(i2 / A)) * (1 - p) ** 2.4
    # (GR of the model holds no load of its own: the dead load is put on it)
    m.load_cases["GR"].loads = {"G": 1.0}
    r = analyze(m, ["GR", "PUSH"])
    rows = [r.hinge_results("PUSH", i)[0] for i in range(len(r.cases["PUSH"].history["steps"]))]
    peak = max(abs(x["M3"]) for x in rows)
    assert peak == pytest.approx(z3 * FYE * (1 - p / 2), rel=1e-3)
    before = [abs(x["PlasticDeformation"]) for x in rows if abs(x["M3"]) > 0.99 * peak]
    # (steps of 0.0006: the last before the drop is just under a, and the last before the end just under b = 0.07)
    assert 0.97 * a < max(before) <= a
    after = [x for x in rows if abs(x["M3"]) < 0.9 * peak and abs(x["M3"]) > 0.1 * peak]
    assert abs(after[-1]["M3"]) / peak == pytest.approx(0.4 * (1 - p), rel=0.02)
    assert 0.97 * 0.07 < abs(after[-1]["PlasticDeformation"]) <= 0.07 and rows[-1]["State"] == ">E"


def test_tension_under_gravity_is_not_given_more():
    m = _steel_column()
    t = HL.by_table(m, "C", "M2", -1e3, 3.0, FYE * 1e3)[0]
    z = A342.column(_is(W1), FYE * 1e3, 3.0, 0.0, "22")
    raw = A342.column(_is(W1), FYE * 1e3, 3.0, -1e3, "22")
    assert raw.a > z.a and t.C == pytest.approx(z.a) and t.cp <= z.cp


def test_assign_auto_two_buttons(app, monkeypatch):
    """Frames picked, Assign > Frame > Hinges: Auto is picked; Add, Create: done; what it has none for is said."""
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    m = _portal()
    m.frames["C6"].rebar = None
    doc, said = Document(m), []
    monkeypatch.setattr(HG.AutoReportDialog, "exec", lambda self: said.extend(self.rep.skipped) or 0)
    monkeypatch.setattr(HG.AutoHingesDialog, "exec", lambda self: self.accept())
    d = HG.AssignHingesDialog(doc, list(m.frames))
    d.add_btn.click()
    assert d.result() == QtWidgets.QDialog.Accepted
    m = doc.model
    assert [h.property for h in m.frames["B0"].hinges] == ["Concrete Beam"] * 2
    assert len(m.frames["C0"].hinges) == 2 and m.frames["C6"].hinges == [] and said[0][0] == "C6"
    assert not any(r["error"] for r in _generated(m))
    from structstudio.engine.nonlinear.hinge_place import member_value_issues, start_value_issues
    assert member_value_issues(m) == [] and start_value_issues(m) == []


def test_new_property_opens_on_a_ready_one(app):
    from structstudio.app.hinge_dialogs import HingeDefaultsDialog, default_hinge
    d = HingeDefaultsDialog()
    try:
        # (22 Dec 2026, changed on purpose - owner: one property, of the member and type picked)
        assert d.concrete.isChecked() and d.choice() == "asce4117" and d.make().dof == "M3"
        d.steel.setChecked(True)
        assert d.choice() == "aisc342" and d.make().dof == "M3"
        d.member.setCurrentText("Column")
        assert d.make().dof == "PARS"
        for kind, surface in (("aisc342", "AISC 342-22"), ("asce4117", "ACI 318 phi 1")):
            for dof in ("M3", "IPMM"):
                p = default_hinge("N", kind, dof)
                assert p.table["standard"] == HD.MEMBER_TABLE
            assert p.pm_surface == surface and p.yield_from_member == (kind == "aisc342")
    finally:
        d.deleteLater()


def test_forms_open_simple(app):
    from structstudio.app.document import Document
    from structstudio.app.hinge_dialogs import AutoHingesDialog, ParametricHingeDialog, default_hinge
    m = _rc_column()
    m.hinge_properties["P"] = default_hinge("P", "concrete", "PARC", m.units)
    w = ParametricHingeDialog(Document(m), None, "P", m.hinge_properties)
    a = AutoHingesDialog(Document(_portal()))
    try:
        assert w.tabs.isHidden() and w.about.isHidden() and w.w["limits"].currentData() == "table"
        w.accept()
        assert m.hinge_properties["P"].par["limits"] == "table"
        w.w["limits"].setCurrentIndex(w.w["limits"].findData("typed"))
        assert not w.tabs.isHidden()
        assert a.tabs.isHidden() and not a.standard.isHidden()
        a.advanced.setChecked(True)
        assert not a.tabs.isHidden() and a.tabs.isTabVisible(a.tabs.indexOf(a.tabs.f_cols.parentWidget()))
    finally:
        w.deleteLater()
        a.deleteLater()


def test_check_model_says_what_a_member_lacks():
    from structstudio.engine.nonlinear.hinge_place import member_value_issues
    m = _portal()
    props, given, _n = HL.recommended(m, list(m.frames))
    m.hinge_properties.update(props)
    for f, names in given.items():
        m.frames[f].hinges = [FrameHingeAssignment(n, 0.0) for n in names]
    m.frames["C0"].rebar = None
    msgs = member_value_issues(m)
    assert msgs and {f for f, _t in msgs} == {"C0"} and "bars" in msgs[0][1]


def test_interacting_window_keeps_the_members_rotations(app):
    from structstudio.app.document import Document
    from structstudio.app.hinge_dialogs import InteractingHingeDialog, default_hinge
    m = _steel_column(300.0)
    m.hinge_properties["I"] = default_hinge("I", "recommended", "IPMM", m.units)
    d = InteractingHingeDialog(Document(m), None, "I", m.hinge_properties)
    try:
        assert d.rot.currentData() == HD.MEMBER_TABLE and not d.tab.isEnabled()
        d.rot.setCurrentIndex(d.rot.findData(HD.MEMBER_SECTION))
        d.accept()
        assert m.hinge_properties["I"].table["standard"] == HD.MEMBER_SECTION
        d.rot.setCurrentIndex(d.rot.findData(""))
        assert d.tab.isEnabled()
        d.accept()
        assert m.hinge_properties["I"].table == {}
    finally:
        d.deleteLater()


def test_auto_hinges_first_choice_does_concrete_steel_and_cases(app, monkeypatch):
    """Assign > Frame > Auto Hinges, Create: concrete and steel members in one go, the gravity case and the pushes; no
    error left for Check Model."""
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    from structstudio.engine.nonlinear.hinge_place import member_value_issues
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
    doc, seen = Document(m), []
    monkeypatch.setattr(HG.AutoReportDialog, "exec", lambda self: seen.append(self) or 0)
    d = HG.AutoHingesDialog(doc)
    assert (d.standard.currentData(), d.steel_std.currentData()) == ("ASCE 41-17", "AISC 342-22") and d.advanced.isChecked() is False
    d.accept()
    m = doc.model
    got = {f: {h.property for h in fr.hinges} for f, fr in m.frames.items()}
    assert got["SB"] == {"Steel Beam"} and got["SC"] == {"Steel Column"}
    assert got["B0"] == {"Concrete Beam"} and got["C0"] == {"Concrete Column"}
    assert m.load_cases["NLGRAV"].loads == HD.gravity_case_loads(m, "ASCE 41-17") and "PUSH+X" in m.load_cases
    assert member_value_issues(m) == []
    assert seen[0].table.rowCount() == 2 * 1 + 2 * 1 + 4 + 2 * 4  # (SB, B0: M3; SC, C0, C6: M3 and M2; two ends)
    # (made again: the same, not twice)
    HG.AutoHingesDialog(doc).accept()
    assert [len(doc.model.frames[f].hinges) for f in ("SB", "SC", "B0", "C0")] == [2, 2, 2, 2]


def test_recommended_steel_beam_unbraced_is_not_taken_as_braced():
    """A long beam: held at its ends only, My falls below Mp (F2-2, Cb of M to -M) as the hand value."""
    m = _steel("typed")
    fr = m.frames["C"]
    fr.type = "Beam"
    m.points[fr.point_j].z, m.points[fr.point_j].x = m.points[fr.point_i].z, m.points[fr.point_i].x + 14.0  # (My falls so far that C2-4 allows no plastic rotation: said, no hinge)
    m.points[fr.point_j].restraints = [True] * 6
    rows = []
    _p, _g, none = HL.recommended(m, ["C"], rows=rows)
    assert "no plastic rotation" in none["C"] and rows == []
    m.points[fr.point_j].x = m.points[fr.point_i].x + 9.0
    _p, _g, none = HL.recommended(m, ["C"], rows=rows)
    assert none == {}
    s, Fy = _is(W1), FYE * 1e3
    full = A342.strength(s, Fy, 0.0, "33", 0.0, 1.0)
    assert rows[0][3][0] == pytest.approx(min(full, A342._ltb(s, Fy, 9.0, 12.5 / 5.5)))
    assert rows[0][3][0] < full


def test_members_left_without_a_hinge_are_said(app, monkeypatch):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    from structstudio.engine.nonlinear.hinge_place import left_elastic
    m = _portal()
    assert left_elastic(m) == []  # (no push, no hinges: nothing to say)
    m.frames["C6"].rebar = None
    doc, seen = Document(m), []
    monkeypatch.setattr(HG.AutoReportDialog, "exec", lambda self: seen.append(self.rep.skipped) or 0)
    HG.AutoHingesDialog(doc).accept()
    assert left_elastic(doc.model) == ["C6"] and seen[0][0][0] == "C6" and "bars" in seen[0][0][1]


def test_eq_10_3_of_asce_41_17():
    """Vn = k_nl [alpha_Col Av fyt d / s + 0.5 sqrt(f'c) / (M/Vd) sqrt(1 + N / (0.5 sqrt(f'c) Ag)) 0.8 Ag] by hand; d =
    0.8 h; alpha_Col 1 to s = 0.75 d, 0 from s = d (it was DPT 1303-57's Eq. 7.3-1 under this name)."""
    from structstudio.design.slenderness import auto_lu
    m = _portal()
    sec = m.frame_sections[m.frames["C0"].section]
    h, b, fc = sec.t3, sec.t2, m.materials[sec.material].fc * m.units.factor("stress") / 1e6
    d, Ag, N = 0.8 * h, b * h * 1e6, 200e3
    Av, fy = 2 * math.pi * 9.0 ** 2 / 4, m.materials["SR24"].fy * m.units.factor("stress") / 1e6
    mvd = min(max(auto_lu(m, "C0") / (2 * d), 2.0), 4.0)
    Vc = 0.5 * math.sqrt(fc) / mvd * math.sqrt(1 + N / (0.5 * math.sqrt(fc) * Ag)) * 0.8 * Ag
    for sp, al in ((0.5 * d, 1.0), (0.9 * d, 0.4), (1.1 * d, 0.0)):
        m.frames["C0"].rebar.tie_spacing = sp
        Vs = al * Av * fy * d / sp
        for plastic, k in ((False, 1.0), (True, 0.7)):
            got = PF.shear_dpt(m, "C0", "I", "M3", {"member": "column", "standard": "ASCE 41-17"}, N, 1.0, plastic)
            legs = 2 if Vs == 0 else round((got.VR / k - Vc) / (Vs / 2), 6)
            assert legs in (2, 3) and got.VR == pytest.approx(k * (Vc + Vs * legs / 2), rel=1e-6)
            assert f"k_nl {k:g}" in got.how
