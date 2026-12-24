"""22 Dec 2026, owner: besides the values of a table, really worked out ones too.  The plastic rotations of bending
hinges by a standard's table (steel AISC 342-22 Tables C2.2, C3.6; concrete ASCE 41-17) and by the moment - curvature
analysis of the member's own section (Priestley, Calvi and Kowalsky 2007).  The answers here are worked by hand from
those pages or from equilibrium written out again - not taken from the program's results."""
from __future__ import annotations

import csv
import math
import os
import sys

import numpy as np
import pytest
from PySide6 import QtWidgets

sys.path.insert(0, os.path.dirname(__file__))
from test_codex_hinge_e1_e5_20261222 import _generated, _rc_column  # noqa: E402
from test_codex_retest_20261222 import FYE, H, W1, W3, _column, _rows, _z  # noqa: E402

from structstudio import Model, analyze  # noqa: E402
from structstudio.design import hinges_aisc342 as A342  # noqa: E402
from structstudio.design import section_capacity as SC  # noqa: E402
from structstudio.design.hinges_steel41 import ISection, SteelRefused  # noqa: E402
from structstudio.engine.nonlinear import hinge_place as HP  # noqa: E402
from structstudio.engine.solvers import Engine  # noqa: E402
from structstudio.mesh.mesher import build_analysis_model  # noqa: E402
from structstudio.model.base import ModelError  # noqa: E402
from structstudio.model.nonlinear import HingeProperty  # noqa: E402

FU = 450e3  # kPa


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _is(s, kind="I", r=0.0):
    A, _z3, _z2, i3, i2 = _z(s)
    return ISection(s["t3"], s["t2"], s["tf"], s["tw"], r, A, i3, i2, 0.0, 200e9, 77e9, 344.73789e6, kind)


def _compare(m):
    am = build_analysis_model(m)
    return HP.compare(m, am, Engine(m, am).asm)


# ------------------------------------------------------------------ AISC 342-22
def test_table_c36_highly_ductile_by_hand():
    """W1 (bf/2tf 6.25, h/tw 26.8), 3 m, PG = 0.1 Pye: line 1 written out."""
    A, _z3, _z2, _i3, i2 = _z(W1)
    lr = 3.0 / math.sqrt(i2 / A)
    a = 5.5 / 26.8 ** 0.95 / math.sqrt(lr) * 0.9 ** 2.4
    b = 20.0 / 26.8 ** 0.9 / math.sqrt(lr) * 0.9 ** 3.4
    r = A342.column(_is(W1), 379.21168e6, 3.0, 0.1 * A * 379.21168e6)
    assert r.a == pytest.approx(a, rel=1e-12) and 0.02 < a < 0.03
    assert b > 0.07 and r.b == 0.07  # (its upper bound)
    assert r.c == pytest.approx(0.36) and "line 1" in r.text
    assert (r.io, r.ls, r.cp) == pytest.approx((0.5 * a, 0.75 * 0.07, 0.07))


def test_table_c36_between_the_lines_takes_the_lower():
    """W3: bf/2tf = 8 between 0.30 and 0.38 sqrt(E / Fye), the web highly ductile - only the flange interpolates."""
    A, _z3, _z2, _i3, i2 = _z(W3)
    k = math.sqrt(200e9 / 379.21168e6)
    t = (8.0 - 0.30 * k) / (0.08 * k)
    assert 0 < t < 1
    lr, hw = 3.0 / math.sqrt(i2 / A), 0.26 / 0.012
    a1, a2 = min(5.5 * hw ** -0.95 * lr ** -0.5, 0.07), 1.2 / (1.4 * lr + 0.1 * hw + 0.9 * 8) - 0.0023
    b1, b2 = min(20 * hw ** -0.9 * lr ** -0.5, 0.07), 2.5 / (0.1 * lr + 0.2 * hw + 2.7 * 8) - 0.0097
    r = A342.column(_is(W3), 379.21168e6, 3.0, 0.0)
    # (each value the lower of the flange's and the web's interpolation, the web's being line 1: b2 has no upper
    # bound in line 2, 0.083 here over line 1's 0.07, and c rises from 0.4 to 0.5 - line 1's of both)
    assert b2 > b1 == 0.07
    assert r.a == pytest.approx(a1 + t * (a2 - a1), rel=1e-12)
    assert r.b == pytest.approx(b1) and r.c == pytest.approx(0.4)


def test_table_c36_tension_box_and_refusals():
    A, z3, _z2, i3, _i2 = _z(W1)
    fye = 379.21168e6
    p = 0.3
    thy = z3 * fye * 9 / 8 * (1 - p) * 3.0 / (6 * 200e9 * i3)
    r = A342.column(_is(W1), fye, 3.0, -p * A * fye)
    assert (r.a, r.b, r.c, r.io) == pytest.approx((13.5 * 0.5 * thy, 16.5 * 0.5 * thy, 0.5, 0.25 * thy), rel=1e-12)
    # a box 300 x 300 x 12: lam = 276 / 12 = 23 sharp (built-up, x 0.75), HSS with inside corners of 12 mm: 21
    box = dict(t3=0.3, t2=0.3, tf=0.012, tw=0.012)
    Ab = 0.3 ** 2 - 0.276 ** 2
    ib = (0.3 ** 4 - 0.276 ** 4) / 12
    for rin, lam, f in ((0.0, 23.0, 0.75), (0.012, 21.0, 1.0)):
        s = ISection(box["t3"], box["t2"], 0.012, 0.012, rin, Ab, ib, ib, 0.0, 200e9, 77e9, 345e6, "Box")
        r = A342.column(s, 380e6, 4.0, 0.2 * Ab * 380e6)
        assert r.a == pytest.approx(f * 1.1 * lam ** -1.2 * 0.8 ** 1.8, rel=1e-12)
        assert r.b == pytest.approx(f * (0.5 * lam ** -0.6 * 0.8 ** 1.2 - 0.01), rel=1e-12) and r.c == 0.25
    with pytest.raises(SteelRefused, match="0.6"):
        A342.column(_is(W1), fye, 3.0, 0.61 * A * fye)
    with pytest.raises(SteelRefused, match="shear"):  # (Lv <= 1.6 MCE / VCE)
        A342.column(_is(W3), fye, 1.6 * _z(W3)[1] / (0.6 * 0.3 * 0.012) * 0.99, 0.0)


def test_table_c22_beam_and_the_short_member():
    fye = 379.21168e6
    _A, z3, _z2, i3, _i2 = _z(W1)
    thy = z3 * fye * 5.0 / (6 * 200e9 * i3)
    r = A342.beam(_is(W1), fye, 5.0)
    assert (r.a, r.b, r.c, r.io, r.ls, r.cp) == pytest.approx((9 * thy, 11 * thy, 0.6, 2.25 * thy, 9 * thy, 11 * thy))
    L = 2.1 * z3 / (0.6 * 0.3 * 0.010)  # (half way from 1.6 to 2.6 MCE / VCE)
    r2 = A342.beam(_is(W1), fye, L)
    assert r2.a == pytest.approx(0.5 * 9 * thy * L / 5.0, rel=1e-9) and r2.c == 0.6


def test_seismic_compactness_limits():
    s = _is(W1)
    k = math.sqrt(200e9 / 380e6)
    assert A342.limits_341(s, 380e6, 0.25) == pytest.approx(
        (0.30 * k, 0.38 * k, 2.5 * 0.75 ** 2.3 * k, 5.4 * 0.75 ** 2.3 * k))
    b = _is(W1, "Box")
    assert A342.limits_341(b, 380e6, 0.1) == pytest.approx((0.55 * k, k, 2.45 * 0.896 * k, 3.76 * 0.695 * k))
    assert A342.limits_341(b, 380e6, 0.9)[2:] == pytest.approx((1.56 * k, 1.56 * k))


# ------------------------------------------------------------------ the section's own analysis
def test_steel_rectangle_closed_form():
    """A 100 x 200 mm bar, elastic - plastic: first yield, then 0.02 at the far fibre, with and without P."""
    b, h, fy, E = 0.1, 0.2, 300e6, 200e9
    loop = [np.array([(-b / 2, -h / 2), (b / 2, -h / 2), (b / 2, h / 2), (-b / 2, h / 2)])]
    for P in (0.0, 1.2e6):  # (0 and 0.2 A fy)
        c = SC.steel(loop, fy, 1.3 * fy, fy, E, P, 1, 1.0, 1.5)
        phi1 = (fy - P / (b * h)) / E / (h / 2)
        assert c.phi1 == pytest.approx(phi1, rel=1e-6)
        assert c.M1 == pytest.approx(E * phi1 * b * h ** 3 / 12, rel=1e-4)
        x = h / 2 + P / (2 * b * fy)          # (the compression depth: both faces yielded)
        phiu, ce = 0.02 / x, fy / E / (0.02 / x)
        Mu = fy * b * (h ** 2 / 4 - (h / 2 - x) ** 2 - ce ** 2 / 3)
        assert c.phi_u == pytest.approx(phiu, rel=1e-6) and c.Mu == pytest.approx(Mu, rel=1e-4)
        assert c.Lp == pytest.approx(0.06 * 1.5)  # (k = 0.2 (1.3 - 1))
        assert c.theta_u == pytest.approx((phiu - Mu / c.M1 * phi1) * 0.09, rel=1e-3)
        cp = c.theta_u
        assert c.limits() == pytest.approx((0.67 * 0.75 * cp, 0.75 * cp, cp))


def test_confined_concrete_of_the_book():
    """Paulay and Priestley 1992, Example 3.1: 400 x 500, f'c 30, fyh 300, eps_sm 0.15, rho_x 0.0241, rho_y 0.0230 ->
    K 1.82 from the chart, eps_cu 0.055.  With the smaller pressure (0.152 f'c as printed) Eq. 3.10 is just under."""
    fcc, ecc, ecu = SC.mander(30e6, 0.152 * 30e6, 0.0444, 300e6, 0.15)
    assert 1.75 < fcc / 30e6 < 1.82
    assert ecu == pytest.approx(0.055, rel=0.03) and ecc == pytest.approx(0.0102, rel=0.04)


def _pck_column(P=2e6):
    """Priestley et al. 2007 Fig. 4.6: 800 x 800, steel 1.88 %, ties 0.436 % each way, f'c 30, fy 425, P 2 MN.  Not
    given: 16 bars, 60 mm to their centres, ties 12 mm at 100, fu / fy 1.35, Ec 5000 sqrt(f'c), eps_su 0.10."""
    Ab = 0.0188 * 0.64 / 16
    g = np.linspace(-0.34, 0.34, 5)
    bars = [(y, z, Ab) for y in g for z in g if max(abs(y), abs(z)) > 0.339]
    db = math.sqrt(4 * Ab / math.pi)
    core = 0.68 + db + 0.012
    leg = math.pi * 0.012 ** 2 / 4
    legs = 0.00436 * 0.1 * core / leg
    out = [(-0.4, -0.4), (0.4, -0.4), (0.4, 0.4), (-0.4, 0.4)]
    Ec = 5000e6 * math.sqrt(30)
    return bars, core, Ec, SC.concrete(out, bars, 30e6, 425e6, 1.35 * 425e6, 200e9, Ec, P, 0.0, 4.0, db,
                                       (leg, legs, legs, 0.1, 0.012), 425e6, eps_su=0.10, eps_su_ties=0.10)


def test_concrete_against_the_books_figure():
    """Read off Fig. 4.6: phi'y 0.0047, phi_y 0.0060, MN 2450 kN m, phi_u 0.091 1/m; the elastic stiffness "about 40 %"
    of the gross section's.  Within 10 %, as its bars and cover are not given."""
    _b, _c, Ec, c = _pck_column()
    assert c.phi1 == pytest.approx(0.0047, rel=0.10) and c.phi_y == pytest.approx(0.0060, rel=0.10)
    assert c.MN == pytest.approx(2450e3, rel=0.10) and c.phi_u == pytest.approx(0.091, rel=0.10)
    assert c.M1 / c.phi1 / (Ec * 0.8 ** 4 / 12) == pytest.approx(0.40, abs=0.05)


def test_concrete_equilibrium_written_out():
    """The damage-control state (22 Dec 2026, later: the bars' 0.05 of ASCE 41-17 10.3.3.1 comes before the core's
    limit here): the neutral axis from the extreme bar's strain and phi_u, then the forces added up
    strip by strip with the stress - strain curves written here again."""
    P = 2e6
    bars, core, Ec, c = _pck_column(P)
    fl = 0.75 * 0.00436 * 425.0
    fcc = 30 * (-1.254 + 2.254 * math.sqrt(1 + 7.94 * fl / 30) - 2 * fl / 30)
    ecc = 0.002 * (1 + 5 * (fcc / 30 - 1))
    ecu = 0.004 + 1.4 * 0.00872 * 425 * 0.10 / fcc
    xc = core / 2
    assert c.why_u == "bar 0.05 in tension"
    tna = -0.34 + 0.05 / c.phi_u
    assert c.phi_u * (xc - tna) < ecu

    def popov(e, f, e0):
        if e <= 0:
            return 0.0
        r = Ec / 1e6 / (Ec / 1e6 - f / e0)
        return f * (e / e0) * r / (r - 1 + (e / e0) ** r)

    def cover(e):
        return popov(e, 30, 0.002) if e <= 0.004 else max(popov(0.004, 30, 0.002) * (0.006 - e) / 0.002, 0.0)

    def bar(e):
        a = abs(e)
        s = 200e3 * a if a <= 425 / 200e3 else 425.0 if a <= 0.008 else \
            425 * 1.35 - 425 * 0.35 * ((0.10 - a) / 0.092) ** 2
        return math.copysign(s, e)
    N = M = 0.0
    n = 4000
    for i in range(n):
        t = -0.4 + 0.8 * (i + 0.5) / n
        e = c.phi_u * (t - tna)
        wc = core if abs(t) < xc else 0.0
        F = (wc * popov(e, fcc, ecc) + (0.8 - wc) * cover(e)) * 0.8 / n * 1e6
        N, M = N + F, M + F * t
    for y, _z_, a in bars:
        e = c.phi_u * (y - tna)
        F = a * (bar(e) - popov(e, fcc, ecc)) * 1e6
        N, M = N + F, M + F * y
    assert N == pytest.approx(P, rel=0.01) and M == pytest.approx(c.Mu, rel=2e-3)


def test_overloaded_section_says_so():
    with pytest.raises(ValueError, match="axial force"):
        _pck_column(60e6)


# ------------------------------------------------------------------ the parametric hinge
def _steel(how, sec=W1, P=300.0, par=None, **k):
    m = _column(sec, P=P, par=dict({"limits": how, "pg": "typed", "stiff_P": P}, **(par or {})), **k)
    m.materials["S"].fu = FU
    return m


def test_the_hinge_takes_the_tables_rotations():
    """Pushed over: the moment drops at a (Table C3.6 by hand) to c x the yield moment; IO, LS, CP at 0.5 a, 0.75 b, b."""
    P = 300.0
    A, _z3, _z2, _i3, i2 = _z(W1)
    q = 1 - P / (A * FYE)
    a = 5.5 / 26.8 ** 0.95 / math.sqrt(H / math.sqrt(i2 / A)) * q ** 2.4
    res = analyze(_steel("table", n=160, target=0.24), ["GR", "PUSH"])
    # (24 Dec 2026, Codex P2-03: it falls past E under its axial load, before the target - a collapse, not a solution that failed)
    assert res.cases["PUSH"].history["failure"]["cause"] == "hinge failed"
    rows = _rows(res)
    rot, st = [abs(r["PlasticDeformation"]) for r in rows], [r["State"] for r in rows]
    before = [x for x, s in zip(rot, st) if s == "B to C"]
    after = [x for x, s in zip(rot, st) if s in ("C to D", "D to E")]
    assert before and after and max(before) <= a * 1.0001 <= min(after) * 1.10
    c = 0.4 * q  # (the residual moment, of the moment at the same P; the axial load carried on)
    peak = max(abs(r["M3"]) for r in rows)
    end = [abs(r["M3"]) for r, s in zip(rows, st) if s == "D to E"][-1]
    assert end / peak == pytest.approx(c, rel=2e-3)
    lv = {s: [x for x, r in zip(rot, rows) if r["Performance"] == s] for s in ("<IO", "IO to LS", "LS to CP")}
    assert max(lv["<IO"]) <= 0.5 * a * 1.0001 <= min(lv["IO to LS"])
    assert max(lv["IO to LS"]) <= 0.75 * 0.07 * 1.0001 <= min(lv["LS to CP"])


def test_generated_values_and_their_sources():
    for how, src in (("table", "AISC 342-22"), ("section", "section analysis")):
        row = _generated(_steel(how))[0]
        d = {n: (x, s) for n, _q, x, s in row["param"]}
        assert d["CP / SF"][1] == src and d["Gravity P (compression +)"][0] == pytest.approx(300e3)
        r = next(x for x in _compare(_steel(how)) if x["dof"] == "M3")
        assert r["used"][1:] == pytest.approx(r[how][1:], rel=1e-9)
        assert r["used"][3] == pytest.approx(d["CP, bending 3"][0], rel=1e-12)
    # (the section says nothing beyond C: E and the residual are the table's; E in tension 7 dT, Table C3.3)
    assert d["E bending 3 / SF"][0] * d["Bending 3, M3 deformation SF"][0] == pytest.approx(0.07)
    assert d["D / B bending"][0] == pytest.approx(0.4 * (1 - 300.0 / (_z(W1)[0] * FYE)))
    assert d["E tension / SF"][0] == pytest.approx(7.0) and not any(s_ == "starting value" for _x, s_ in d.values())


def test_axis_2_is_not_given_more_than_its_own():
    for r in _compare(_steel("section")):
        assert all(u <= s * (1 + 1e-9) for u, s in zip(r["used"][1:], r["section"][1:]))


def test_typed_values_as_before():
    """A hinge from before: no key, nothing worked out, the same result."""
    m = _column(W1, P=300.0, par={"loss": "independent"})
    row = _generated(m)[0]
    p = row["hinge"]["par"]
    assert p["limits"] == "typed" and (p["c3"], p["e3"], p["io"], p["ls"], p["cp"]) == (10.0, 20.0, 1.0, 6.0, 8.0)
    assert not any(n.startswith("Rotations") for n, _q, _x, _s in row["param"])


def test_gravity_force_from_the_model():
    """400 dead, 200 live on top of the column (kN): QG = 400 + 0.25 x 200 (ASCE 41-17 Eq. 7-3)."""
    m = _steel("table", par={"pg": "auto"})
    m.load_patterns["G"].type = "Dead"
    m.load_patterns["X"].type = "Other"
    top = m.frames["C"].point_j
    m.add_load_pattern("LL")
    m.load_patterns["LL"].type = "Live"
    m.add_point_load(m.points[top], "G", force=(0, 0, -401.0))  # (with the unit load up of the model)
    m.add_point_load(m.points[top], "LL", force=(0, 0, -200.0))
    d = {n: x for n, _q, x, _s in _generated(m)[0]["param"]}
    assert d["Gravity P (compression +)"] == pytest.approx(450e3, rel=1e-9)


def test_what_the_table_has_no_row_for_stops_with_the_reason():
    A = _z(W1)[0]
    row = _generated(_steel("table", P=0.7 * A * FYE))[0]
    assert "0.6" in row["error"] and "elastic" in row["error"]
    m = _steel("section")
    m.materials["S"].fu = None
    assert "fu" in _generated(m)[0]["error"]
    with pytest.raises(ModelError):
        analyze(m, ["GR", "PUSH"])


def _pc(how, **par):
    return HingeProperty("PC", "PARC", points=[(0, 1), (1, 1)], yield_from_member=True, use_yield_deformation=True,
                         hysteresis="Isotropic", par=dict({"limits": how, "pg": "typed", "stiff_P": 300.0}, **par))


def test_concrete_column_both_ways():
    """The section's: 3 m x 0.5, DB20 (fy 400, fu 560), ties 150 mm over (3 + 6 x 0.4) x 20 = 108 mm - warned of."""
    m = _rc_column(P_hinge=_pc("section"))
    r = next(x for x in _compare(m) if x["dof"] == "M3")
    assert r["side"] == "+-"
    assert r["used"] == pytest.approx(tuple(min(a, b) for a, b in zip(r["section"], r["table"])))
    assert "Lp = 0.352 m" in r["section_why"] and "108 mm" in r["section_why"]
    assert "Table 10-8" in r["table_why"] and r["table"][3] > 0
    fy = 0.022 * 400 * 0.020
    assert fy * 2 == pytest.approx(0.352)  # (2 Lsp > 0.08 x 1.5 + Lsp)
    from structstudio.design.hinges_dpt1303 import AutoOptions, auto_hinges
    from structstudio.design.hinge_limits import _At
    h = next(x for x in auto_hinges(m, ["C0"], AutoOptions(standard="ASCE 41-17", pm_columns=False), _At(300.0)).hinges
             if x.dof == "M3")
    assert (r["table"][0],) + r["table"][1:] == pytest.approx((h.params[0],) + tuple(h.params[3:6]))


def test_a_beams_two_directions():
    """The portal's beam 300 x 600: 2 DB16 at the bottom, 3 DB20 at the top.  Sagging and hogging worked out apart, no
    axial force; the nominal moments by a hand section (0.9 d As f, f between fy and the strain-hardened stress)."""
    from test_hinges_dpt1303_20261220 import _portal
    from structstudio.design.section_capacity import of_beam
    from structstudio.model.nonlinear import FrameHingeAssignment
    m = _portal()
    m.add_hinge_property(HingeProperty("B", "M3", points=[(0, 100.0), (0.02, 100.0)], acceptance=(0.005, 0.01, 0.02)))
    m.frames["B0"].hinges = [FrameHingeAssignment("B", 0.0)]
    rows = _compare(m)
    assert [r["side"] for r in rows] == ["+", "-"] and all(r["section"] and r["table"] for r in rows)
    assert all(r["used"] == pytest.approx((0.02, 0.005, 0.01, 0.02)) for r in rows)
    pos, neg = of_beam(m, "B0", "M3", 3.0)
    for cap, As in ((pos, 2 * math.pi * 0.016 ** 2 / 4), (neg, 3 * math.pi * 0.020 ** 2 / 4)):
        assert 0.85 * 0.54 * As * 400e6 < cap.MN < 1.05 * 0.55 * As * 480e6
    assert rows[0]["section"][3] == pytest.approx(pos.theta_u) and rows[1]["section"][3] == pytest.approx(neg.theta_u)


def test_kept_in_the_file_and_in_other_units():
    m = _rc_column(P_hinge=_pc("section"))
    m.hinge_properties["PC"].lc_ratio = 0.8
    a = [r["used"] for r in _compare(m)]
    m2 = Model.from_dict(m.to_dict())
    p = m2.hinge_properties["PC"]
    assert (p.par["limits"], p.par["pg"], p.lc_ratio) == ("section", "typed", 0.8)
    m3 = m2.convert_units("kgf cm")
    assert m3.hinge_properties["PC"].par["stiff_P"] == pytest.approx(300e3 / 9.80665)
    for other in (m2, m3):
        assert [r["used"] for r in _compare(other)] == [pytest.approx(x, rel=1e-6) for x in a]


def test_ties_too_far_apart_are_warned_of():
    m = _rc_column(P_hinge=_pc("section"))
    am = build_analysis_model(m)
    from structstudio.engine.nonlinear.builder import NonlinearBuilder
    b = NonlinearBuilder(m, am, Engine(m, am).asm)
    b.frames()
    assert any("ties at 150 mm" in w for w in b.warnings)


@pytest.mark.parametrize("kind,extra", [("steel", {}), ("concrete", {"pb": 0.35}), ("steel", {"gamma": 2.0, "beta": 2.0})])
def test_the_quick_search_finds_the_bracketed_ones_point(kind, extra, monkeypatch):
    """The closest point by Newton on both conditions at once against the nested, bracketed search."""
    from structstudio.engine.nonlinear.pmm_hinge import PARAM_DEFAULTS, ParametricHinge
    sf = dict(Pt=3500.0 if kind == "steel" else 1000.0, Pc=3500.0, M2=130.0, M3=410.0)
    h = ParametricHinge("I", dict(PARAM_DEFAULTS, **extra), sf, dict(Pt=0.005, Pc=0.005, M2=0.02, M3=0.015),
                        [1e6, 2e4, 5e4], kind=kind, name="h")
    ref, kd = np.array([3500.0, 130.0, 410.0]), np.array([1e6, 2e4, 5e4])
    rng = np.random.default_rng(7)
    pts = [(rng.normal(size=3) * ref * rng.uniform(0.2, 2.0), (rng.uniform(0.2, 1.0), rng.uniform(0.1, 1.0)))
           for _ in range(400)]
    quick, used = [], 0
    for t, S in pts:
        quick.append(h.project(t, kd, S)[0])
        used += h._near is not None
    monkeypatch.setattr(ParametricHinge, "_joint", lambda *a: None)
    slow = [h.project(t, kd, S)[0] for t, S in pts]
    assert used > 200 and np.max(np.abs(np.array(quick) - np.array(slow)) / ref) < 1e-10


# ------------------------------------------------------------------ the windows
def test_the_form(app):
    from structstudio.app.document import Document
    from structstudio.app.hinge_dialogs import ParametricHingeDialog
    m = _steel("typed")
    w = ParametricHingeDialog(Document(m), None, "H", m.hinge_properties)
    try:
        assert not w.w["c3"].isEnabled() and not w.w["pg"].isEnabled() and not w.lc.isEnabled()
        w.w["limits"].setCurrentIndex(w.w["limits"].findData("table"))
        assert w.w["cp"].text() == "from table" and w.w["e3"].text() == "from table"
        # (22 Dec 2026, changed on purpose - owner: Define sets the starting values) P is one of the table's inputs
        assert not w.w["pg"].isEnabled() and not w.shape.boxes["steel"].isHidden() and "P" in w.shape.rows
        assert w.w["loss"].currentData() == "independent" and not w.w["loss"].isEnabled() and not w.cap.isEnabled()
        w.w["limits"].setCurrentIndex(w.w["limits"].findData("section"))
        assert w.w["cp"].text() == "from section" and w.lc.isEnabled()
        assert not w.w["e3"].isEnabled() and w.start.text() == "" and w.cap.isEnabled() and w.cap.isChecked()
        w.lc.setValue(1.0)
        w.w["limits"].setCurrentIndex(w.w["limits"].findData("typed"))
        assert w.w["cp"].isEnabled() and w.w["cp"].value() == 8.0  # (the typed ones kept)
        w.w["limits"].setCurrentIndex(w.w["limits"].findData("section"))
        w.accept()
        p = m.hinge_properties["H"]
        assert p.par["limits"] == "section" and p.lc_ratio == 1.0 and p.par["cp"] == 8.0
    finally:
        w.deleteLater()


def test_the_compare_window(app, tmp_path):
    from structstudio.app.document import Document
    from structstudio.app.hinge_dialogs import GeneratedHingesDialog, HingeCompareDialog
    m = _steel("table")
    g = GeneratedHingesDialog(m, None, Document(m))
    rows = HP.compare(m, *g._meshed())
    d = HingeCompareDialog(m, rows, g)
    try:
        assert g.compare_btn.isEnabled() and d.table.rowCount() == 2
        assert "Table C3.6" in d.note.text() and "Priestley" in d.note.text()
        out = d.export_list()
        assert out[0]["Table CP"] == pytest.approx(0.07) and "Section / Table, CP" in out[0]
        from structstudio.app.panels import export_rows
        export_rows(out, str(tmp_path / "x.csv"))
        with open(tmp_path / "x.csv", encoding="utf-8-sig") as fh:
            assert len(list(csv.reader(fh))) == 3
    finally:
        d.deleteLater()
        g.deleteLater()
