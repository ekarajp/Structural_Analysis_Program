"""22 Dec 2026 - Codex's retest of the parametric P-M2-M3 hinge on Windows (build 953362a6c8d0).  The answers here
are the hinge's own published equations worked by hand (CSI Technical Note "Parametric P-M2-M3 Hinge Model": the
steel surface (|P| / Pc)^2 + (M / M SF)^1.1 = 1; ASCE 41-13 for the interpolation between two axial forces) - not
the program's, nor another program's results.

* P0-1  PU = PL (and VU = VL): 300 kN held by the load comes back as 299.9999999991 kN and took the PL column;
* P0-2  steps that ran for more than 30 minutes, and P over the hinge's axial strength;
* P1-3  M3 going to and fro between two values after yield (259.6225 / 259.1089 kN m), 0.2 % under the surface;
* P1-4  the head of Hinge Results at an earlier step in All steps;
* P1-5, P1-6, P2-8, P2-9  the generated values, the forms, starting values, the parametric options."""
from __future__ import annotations

import csv
import math
import os
import sys
import time

import numpy as np
import pytest
from PySide6 import QtWidgets

sys.path.insert(0, os.path.dirname(__file__))
from test_codex_hinge_e1_e5_20261222 import _rc_column  # noqa: E402

from structstudio import Model, analyze  # noqa: E402
from structstudio.engine.nonlinear import pmm_hinge as PH  # noqa: E402
from structstudio.model.base import ModelError  # noqa: E402
from structstudio.model.properties import FrameSection  # noqa: E402
from structstudio.model.nonlinear import FrameHingeAssignment, HingeProperty  # noqa: E402

FIXED = [True] * 6
E, FY, FYE, H = 200e6, 344737.89, 379211.68, 3.0  # kN, m
W1 = dict(t3=0.3, t2=0.2, tf=0.016, tw=0.010)
W3 = dict(t3=0.3, t2=0.32, tf=0.020, tw=0.012)


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _z(s):
    """(A, Z33, Z22, I33, I22) of an I section without fillets."""
    h, b, tf, tw = s["t3"], s["t2"], s["tf"], s["tw"]
    hw = h - 2 * tf
    return (2 * b * tf + tw * hw, b * tf * (h - tf) + tw * hw ** 2 / 4, tf * b ** 2 / 2 + hw * tw ** 2 / 4,
            (b * h ** 3 - (b - tw) * hw ** 3) / 12, (2 * tf * b ** 3 + hw * tw ** 3) / 12)


def _pcr(s, K):
    """AISC 360 E3 with Fye, phi 1, KL / r about the weak axis (Fe = pi^2 E / (KL/r)^2)."""
    A, _z3, _z2, _i3, i2 = _z(s)
    fe = math.pi ** 2 * E / (K * H / math.sqrt(i2 / A)) ** 2
    return A * (0.658 ** (FYE / fe) * FYE if FYE / fe <= 2.25 else 0.877 * fe)


def _column(sec=W1, P=0.0, K=None, n=100, target=0.16, x=1.0, y=0.0, units="kN m", par=None, tension=False):
    """A cantilever 3 m high with a parametric steel hinge at its base: the axial force first (compression +), then
    pushed at the top."""
    m = Model("col", units)
    m.add_material("S", E=E, nu=0.3)
    mat = m.materials["S"]
    mat.type, mat.fy, mat.fye = "Steel", FY, FYE
    s = FrameSection("B", material="S", shape="I", **sec)
    s.update_properties()
    m.add_frame_section(s)
    a, b = m.add_point(0, 0, 0, restraints=FIXED), m.add_point(0, 0, H)
    m.add_frame(a, b, "B", name="C")
    p = HingeProperty("H", "PARS", points=[(0.0, 1.0), (1.0, 1.0)], yield_from_member=True, use_yield_deformation=True,
                      hysteresis="Isotropic", par=dict(par or {}))
    if K:
        p.compression_yield, p.buckling_k = "buckling", K
    m.add_hinge_property(p)
    m.frames["C"].hinges = [FrameHingeAssignment("H", 0.0)]
    m.add_load_pattern("G")
    m.add_load_pattern("X")
    m.add_point_load(b, "G", force=(0, 0, 1.0))
    m.add_point_load(b, "X", force=(x, y, 0))
    m.add_nonlinear_static_case("GR", {"G": -P}, geometric_nonlinearity="None")
    m.add_nonlinear_static_case("PUSH", {"X": 1.0}, initial_case="GR", geometric_nonlinearity="None",
                                control="Displacement", monitored_point=b.name, target_displacement=target, n_steps=n)
    return m


def _rows(r, case="PUSH"):
    n = len(r.cases[case].history["steps"])
    return [r.hinge_results(case, i)[0] for i in range(n)]


def _m3(sec, P, Pc=None):
    """The surface's M3 at the axial force P (no M2)."""
    A, z3, _z2, _i3, _i2 = _z(sec)
    return z3 * FYE * (1.0 - (P / (Pc or A * FYE)) ** 2) ** (1 / 1.1)


# ------------------------------------------------------------------ P0-1 two columns at one force
def test_table_share_at_and_about_the_step():
    f = PH.table_share
    assert f(299.9999999991, 300.0, 300.0) == (1.0, "above") and f(300.0000000009, 300.0, 300.0) == (1.0, "above")
    assert f(299.0, 300.0, 300.0) == (0.0, "below") and f(301.0, 300.0, 300.0) == (1.0, "above")
    assert f(299.99, 300.0, 300.0) == (0.0, "below")  # (no blanket rounding: 3e-5 off is another side)
    # the size of the force does not matter: N, kN, tension (negative), 0
    for k in (1e-3, 1.0, 1e3, 1e6):
        assert f(299.9999999991 * k, 300.0 * k, 300.0 * k)[0] == 1.0 and f(299.0 * k, 300.0 * k, 300.0 * k)[0] == 0.0
        assert f(-300.0000000009 * k, -300.0 * k, -300.0 * k)[0] == 1.0
        assert f(-301.0 * k, -300.0 * k, -300.0 * k)[0] == 0.0
    assert f(-1e-9, 0.0, 0.0, tiny=1e-6)[0] == 1.0 and f(-1.0, 0.0, 0.0, tiny=1e-6)[0] == 0.0
    # two different forces, however near: linear and continuous, nothing moved
    lo, hi = 299.0, 300.0
    assert f(299.25, lo, hi) == (pytest.approx(0.25), "between")
    assert f(299.9999999991, lo, hi)[0] == pytest.approx(1.0 - 9e-10, rel=1e-6)
    assert f(300.0 - 1e-6, 300.0 - 1e-2, 300.0)[0] == pytest.approx(1 - 1e-4, rel=1e-6)


COLS_S = [[0.4, 1.5, 3.0], [1.0, 2.0, 3.5]]  # at PU; at PL (of the deformation SF)


@pytest.mark.parametrize("units", ["kN m", "N mm", "kip in"])
@pytest.mark.parametrize("P,col", [(299.0, 1), (300.0, 0), (301.0, 0)])
def test_equal_axial_forces_take_the_upper_column_from_there_on(units, P, col, tmp_path):
    """PU = PL = 300 kN: 300 and more the PU column, under it the PL column, at every step, in any units, and the
    same after saving and opening."""
    m = _column(W3, P=P, n=30, target=0.12, par=dict(cap="dependent", capPU=300.0, capPL=300.0, cap_dep=COLS_S))
    if units != "kN m":
        m = m.convert_units(units)
    path = str(tmp_path / "m.ssj.json")
    m.to_json(path)
    want, seen = COLS_S[col], set()
    _A, z3, _z2, i3, _i2 = _z(W3)
    sf = z3 * FYE * H / (6 * E * i3)  # (My L / (6 E I))
    rows = _rows(analyze(Model.from_json(path), ["PUSH"]))
    for x in rows:
        k = sum(abs(x["PlasticDeformation"]) / sf > w for w in want)
        assert x["Performance"] == ("<IO", "IO to LS", "LS to CP", ">CP")[k]
        seen.add(k)
    for x in rows:
        assert (x["IO"], x["LS"], x["CP"]) == pytest.approx(want, abs=1e-12)
        assert x["PlasticNorm"] == pytest.approx(abs(x["PlasticDeformation"]) / sf, rel=1e-5)
    assert seen == {0, 1, 2, 3}


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("P,V0,cols", [(300.0, 40.0, (0, 0)), (299.0, 40.0, (2, 2)), (300.0, 1e4, (1, 1)),
                                       (301.0, 40.0, (0, 0))])
def test_concrete_equal_forces_and_shears(P, V0, cols, sign):
    """The concrete table at PU = PL = 300 kN and VU = VL: |V| (either direction of push) at VU and over the VU
    columns; the shear over 40 kN once yielded (Mn / 3 m), never 10 MN."""
    dep = [[0.001, 0.003, 0.006], [0.002, 0.005, 0.009], [0.003, 0.007, 0.012], [0.004, 0.010, 0.016]]
    p = HingeProperty("PC", "PARC", points=[(0.0, 1.0), (1.0, 1.0)], yield_from_member=True, hysteresis="Isotropic",
                      par=dict(dsf_Pt=1e-3, dsf_Pc=1e-3, dsf_M2=1.0, dsf_M3=1.0, cap="dependent", capPU=300.0,
                               capPL=300.0, capVU=V0, capVL=V0, cap_dep=dep))
    m = _rc_column(P_hinge=p)
    top = m.frames["C0"].point_j
    for a in list(m.areas):
        del m.areas[a]
    m.add_load_pattern("GG")
    m.add_load_pattern("XX")
    m.add_point_load(m.points[top], "GG", force=(0, 0, 1.0))
    m.add_point_load(m.points[top], "XX", force=(1.0, 0, 0))
    m.add_nonlinear_static_case("GR", {"GG": -P}, geometric_nonlinearity="None")
    m.add_nonlinear_static_case("PUSH", {"XX": sign}, initial_case="GR", geometric_nonlinearity="None",
                                control="Displacement", monitored_point=top, target_displacement=sign * 0.06, n_steps=20)
    rows = [x for x in _rows(analyze(m, ["PUSH"])) if abs(x["PlasticDeformation"]) > 1e-6]
    assert len(rows) >= 12
    # the columns in order PU VU, PU VL, PL VU, PL VL; cols: (V >= VU) the first, else the second
    for x in rows:
        V = abs(x["M3"]) / 3.0
        assert 40.0 < V < 1e4
        want = dep[cols[0]] if V >= V0 else dep[cols[1]]
        k = sum(abs(x["PlasticDeformation"]) > w for w in want)  # (SF 1 rad)
        assert x["Performance"] == ("<IO", "IO to LS", "LS to CP", ">CP")[k]
    for x in rows:
        assert (x["IO"], x["LS"], x["CP"]) == pytest.approx(want, abs=1e-12)
        assert x["V"] == pytest.approx(abs(x["M3"]) / 3.0, rel=1e-6)


# ------------------------------------------------------------------ P0-2, P1-3 on the surface, quickly
def _w1_c3():
    return _pcr(W1, 2.0)


def test_buckling_strength_by_hand():
    """(Codex's independent values: 1026.927933 and 3959.640398 kN)"""
    assert _pcr(W1, 2.0) == pytest.approx(1026.927933, rel=1e-8)
    assert _pcr(W3, 2.0) == pytest.approx(3959.640398, rel=1e-8)


@pytest.mark.parametrize("sec,K,part", [(W1, None, 0.0), (W1, None, 0.3), (W1, None, 0.6), (W3, 2.0, 0.6),
                                        (W3, None, 0.9), (W3, None, 0.999)])
def test_every_step_after_yield_is_on_the_surface(sec, K, part):
    """The moment stays at the surface's value for the axial force, step by step (it went to and fro 0.2 % under
    it: a polygon in place of the curve), in few iterations (W3 at 0.6, K = 2: 15 s, now 0.4 s)."""
    A = _z(sec)[0]
    P = part * A * FYE
    t = time.time()
    r = analyze(_column(sec, P=P, K=K), ["PUSH"])
    dt = time.time() - t
    rows = _rows(r)
    want = _m3(sec, P, _pcr(sec, K) if K else None)
    after = [abs(x["M3"]) for x in rows if abs(x["PlasticDeformation"]) > 1e-9]
    assert len(rows) == 100 and len(after) > 40
    assert max(after) == pytest.approx(want, rel=1e-6) and min(after) == pytest.approx(want, rel=1e-6)
    assert all(abs(x["M3"]) <= want * (1 + 1e-6) for x in rows)
    its = r.cases["PUSH"].history["iterations"]
    assert sum(its) <= 600 and dt < 60.0


def test_small_axial_force_at_pu_pl():
    """W3 at P = PU = PL = 100 kN (did not end in 30 minutes)."""
    par = dict(cap="dependent", capPU=100.0, capPL=100.0, cap_dep=COLS_S)
    t = time.time()
    r = analyze(_column(W3, P=100.0, n=28, target=0.14, par=par), ["PUSH"])
    assert time.time() - t < 60.0
    rows = _rows(r)
    assert len(rows) == 28 and rows[-1]["M3"] ** 2 == pytest.approx(_m3(W3, 100.0) ** 2, rel=2e-6)
    assert (rows[-1]["IO"], rows[-1]["LS"], rows[-1]["CP"]) == tuple(COLS_S[0])


def test_near_the_axial_strength_ends_where_the_hinge_fails():
    """W1, K = 2 at 0.3 A Fy (939 kN, 91 % of Pcr = 1027 kN): on the surface up to its end; the
    axial plastic deformation grows with the moment's (associated flow) and passes point E (20 SF): the case stops
    there, says so, and is not a result to the end."""
    P = 0.3 * _z(W1)[0] * FY
    t = time.time()
    r = analyze(_column(W1, P=P, K=2.0), ["PUSH"])
    assert time.time() - t < 60.0  # (over 30 minutes before)
    h = r.cases["PUSH"].history
    rows = _rows(r)
    after = [abs(x["M3"]) for x in rows if abs(x["PlasticDeformation"]) > 1e-9 and x["State"] != ">E"]
    assert after == pytest.approx([_m3(W1, P, _pcr(W1, 2.0))] * len(after), rel=1e-5)
    assert len(rows) < 100 and h["failed"]
    f = h["failure"]
    assert f["cause"] == "hinge failed" and f["hinges"][0]["frame"] == "C" and f["advice"]
    assert f["step"] == len(rows) + 1 and f["residual"] is not None and f["dof"]


def test_axial_force_over_the_strength_stops_with_the_reason():
    """W1, K = 2 at 0.6 A Fy (1878 kN): over Pcr.  The gravity case stops at Pcr / P, names the hinge; the push does not start
    from it (it ran for 30 minutes)."""
    P = 0.6 * _z(W1)[0] * FY
    m = _column(W1, P=P, K=2.0)
    t = time.time()
    r = analyze(m, ["GR", "PUSH"])
    assert time.time() - t < 60.0
    h = r.cases["GR"].history
    f = h["failure"]
    assert h["failed"] and f["cause"] == "axial capacity" and f["load_factor"] == pytest.approx(_pcr(W1, 2.0) / P, rel=2e-2)
    assert "C" in f["text"] and f["hinges"][0]["frame"] == "C"
    assert "PUSH" not in r.cases
    assert any("PUSH" in i.message and "GR" in i.message for i in r.issues if i.severity == "error")
    with pytest.raises(ModelError) as e:  # (asked alone: nothing to show)
        analyze(_column(W1, P=P, K=2.0), ["PUSH"])
    assert "GR" in str(e.value)


def test_unloading_reloading_and_cycles():
    """Pushed to +0.08, back to -0.08, to +0.08 with P = 0.3 Py held: on the two yielding branches |M3| is the
    surface's; between them the change of the shear per displacement is the elastic cantilever's (3 E I / H^3 with
    shear deformation: the first step's slope); and the work of the closed loop (V dU + P dUz) is the plastic work
    M dRp + P dUp."""
    A = _z(W3)[0]
    P = 0.3 * A * FYE
    m = _column(W3, P=P, n=40, target=0.08)
    for name, prev, t in (("BACK", "PUSH", -0.08), ("AGAIN", "BACK", 0.08)):
        c = m.load_cases["PUSH"]
        m.add_nonlinear_static_case(name, {"X": 1.0 if t > 0 else -1.0}, initial_case=prev, geometric_nonlinearity="None",
                                    control="Displacement", monitored_point=c.monitored_point,
                                    target_displacement=2 * t, n_steps=80)
    r = analyze(m, ["PUSH", "BACK", "AGAIN"])
    want = _m3(W3, P)
    first = _rows(r)
    k0 = None
    loop = []
    for case in ("PUSH", "BACK", "AGAIN"):
        rows, pts = _rows(r, case), r.pushover_curve(case)
        pts = pts[-len(rows):]
        V = [x["V2"] for x in rows]
        U = [p["Displacement"] for p in pts]
        if k0 is None:
            k0 = (V[1] - V[0]) / (U[1] - U[0])
            Vy = max(map(abs, V))
        M = [x["M3"] for x in rows]
        assert max(map(abs, M)) <= want * (1 + 1e-6)
        assert abs(M[-1]) == pytest.approx(want, rel=1e-6)
        el = [i for i in range(1, len(rows)) if abs(M[i]) < want * (1 - 1e-4) and abs(M[i - 1]) < want * (1 - 1e-4)]
        assert el and all((V[i] - V[i - 1]) / (U[i] - U[i - 1]) == pytest.approx(k0, rel=1e-5) for i in el)
        if case != "PUSH":
            loop.append((U, V, rows))
    assert Vy == pytest.approx(want / H, rel=1e-6) and len(first) == 40
    # energy over BACK + AGAIN (a closed loop in U): the plastic flow normal to the surface
    for (U, V, rows), prev in zip(loop, (first[-1], loop[0][2][-1])):
        dR = abs(rows[-1]["R3"] - prev["R3"])
        dU = rows[-1]["U1Plastic"] - prev["U1Plastic"]
        # flow rule: dUp / dRp = (df/dP) / (df/dM), f = (P / Pc)^2 + (M / Mo)^1.1
        Pc, Mo = A * FYE, _m3(W3, 0.0)
        ratio = (2 * P / Pc ** 2) / (1.1 * (want / Mo) ** 0.1 / Mo)
        assert -dU == pytest.approx(ratio * dR, rel=2e-3)


def test_energy_of_the_hinge_alone():
    """A hinge led round a path in (u, r2, r3): the work done on it is its elastic energy + the plastic work, the
    plastic work of a step q . dep >= 0 (Drucker), and half the step gives the same end forces within the step's
    size (backward Euler: first order)."""
    sf = dict(Pt=1000.0, Pc=1000.0, M2=50.0, M3=100.0)
    dsf = dict(Pt=1e-3, Pc=1e-3, M2=0.01, M3=0.01)

    def go(n):
        h = PH.ParametricHinge("I", {}, sf, dsf, kh=(1e7, 1e5, 1e5))
        path = [(0, 0, 0), (-3e-5, 0, 4e-3), (-3e-5, 3e-3, 0), (2e-5, -1e-3, -5e-3), (-5e-5, 2e-3, 3e-3), (0, 0, 0)]
        W = D = 0.0
        q0, ep0 = np.zeros(3), np.zeros(3)
        u0 = np.zeros(3)
        for a, b in zip(path, path[1:]):
            for k in range(1, n + 1):
                u = np.array(a) + (np.array(b) - np.array(a)) * k / n
                q, _K = h.set_trial(u)
                h.commit()
                q, ep = np.array(q, float), np.array(h.C["ep"], float)
                assert h.f(q) <= 1e-7
                dd = float(q @ (ep - ep0))
                assert dd >= -1e-10
                W += 0.5 * float((q + q0) @ (u - u0))
                D += 0.5 * float((q + q0) @ (ep - ep0))
                q0, ep0, u0 = q, ep, u
        Ue = 0.5 * float(q0 @ (q0 / np.array([1e7, 1e5, 1e5])))
        return q0, W, D, Ue
    q1, W, D, Ue = go(200)
    assert W == pytest.approx(D + Ue, rel=1e-9) and D > 0
    q2 = go(400)[0]
    q4 = go(800)[0]
    scale = np.array([1000.0, 50.0, 100.0])
    e1, e2 = np.abs((q1 - q4) / scale).max(), np.abs((q2 - q4) / scale).max()
    assert e1 < 0.02 and e2 < 0.6 * e1 + 1e-9


def test_variable_axial_force_and_step_size():
    """The axial force rising with the push (P = 200 + 6 V): the yield point's M3 is the root of the surface along
    that line, whatever the steps; every step on or inside the surface."""
    A = _z(W3)[0]
    ends = []
    for n in (25, 100):
        m = _column(W3, P=200.0, n=n, target=0.12)
        m.add_point_load(m.points[m.load_cases["PUSH"].monitored_point], "X", force=(0, 0, -6.0))
        r = analyze(m, ["PUSH"])
        rows = _rows(r)
        for x in rows:
            assert abs(x["P"]) == pytest.approx(200.0 + 6.0 * abs(x["V2"]), rel=1e-6)
            assert abs(x["M3"]) <= _m3(W3, x["P"]) * (1 + 1e-6)
        ends.append(rows[-1]["M3"])
        assert len(rows) == n
    # H V = M(200 + 6 V)
    lo, hi = 0.0, _m3(W3, 0.0) / H
    for _ in range(80):
        v = 0.5 * (lo + hi)
        lo, hi = (v, hi) if H * v < _m3(W3, 200.0 + 6.0 * v) else (lo, v)
    assert [abs(e) for e in ends] == pytest.approx([H * lo] * 2, rel=1e-5)
    assert A * FYE > 200.0 + 6.0 * lo


def test_biaxial_push():
    """X and 0.3 Y together: |M2|, |M3| on the gamma = 1.4 curve for P at every step after yield."""
    A, z3, z2, _i3, _i2 = _z(W3)
    P = 0.3 * A * FYE
    r = analyze(_column(W3, P=P, y=0.3, n=50, target=0.10), ["PUSH"])
    rows = [x for x in _rows(r) if abs(x["PlasticDeformation"]) > 1e-9]
    assert len(rows) > 15
    for x in rows:
        mm = ((abs(x["M2"]) / (z2 * FYE)) ** 1.4 + (abs(x["M3"]) / (z3 * FYE)) ** 1.4) ** (1 / 1.4)
        assert (P / (A * FYE)) ** 2 + mm ** 1.1 == pytest.approx(1.0, abs=2e-6)


@pytest.mark.parametrize("kind", ["steel", "concrete"])
def test_projection_is_the_nearest_point(kind):
    """Trial forces from just outside to 1e6 times the surface: the point returned is on the surface, and no point
    of a fine sample of the surface is nearer in the metric of the stiffness."""
    rng = np.random.default_rng(1)
    sf = dict(Pt=300.0, Pc=1000.0, M2=50.0, M3=100.0)
    dsf = dict(Pt=1e-3, Pc=1e-3, M2=0.01, M3=0.01)
    kh = np.array([1e7, 4e4, 9e4])
    h = PH.ParametricHinge("I", {"pb": 0.35, "gamma": 1.7}, sf, dsf, kh=tuple(kh), kind=kind)
    pts = []
    for P in np.linspace(-1000.0, 300.0, 400):
        for t in np.linspace(0, 2 * math.pi, 181):
            d = np.array([0.0, 50.0 * math.cos(t), 100.0 * math.sin(t)])
            lo, hi = 0.0, 2.0
            for _ in range(28):
                c = 0.5 * (lo + hi)
                lo, hi = (c, hi) if h.f(np.array([P, 0, 0]) + c * d) < 0 else (lo, c)
            pts.append(np.array([P, 0, 0]) + lo * d)
    S = np.array(pts)
    for k in range(60):
        v = rng.normal(size=3) * np.array([1000.0, 50.0, 100.0])
        q = v * 10 ** rng.uniform(0.3, 6.0)
        h2 = PH.ParametricHinge("I", {"pb": 0.35, "gamma": 1.7}, sf, dsf, kh=tuple(kh), kind=kind)
        got, _K = h2.set_trial(q / kh)
        if h2.f(q) <= 0:
            continue
        assert abs(h2.f(np.array(got))) < 1e-9
        d = float(((np.array(got) - q) ** 2 / kh).sum())
        assert d <= float(((S - q) ** 2 / kh).sum(axis=1).min()) * (1 + 1e-12)


# ------------------------------------------------------------------ progress and Cancel inside a step
def test_progress_within_a_step_and_cancel(monkeypatch):
    """The step, the iteration and the unbalance are told while a step runs, and a Cancel there (the callback
    raising) ends the analysis at once."""
    from structstudio.engine.nonlinear import monitor as MON
    from structstudio.engine.solvers import Engine
    from structstudio.mesh.mesher import build_analysis_model
    init = MON.Monitor.__init__
    monkeypatch.setattr(MON.Monitor, "__init__", lambda self, *a, **k: init(self, *a, **{**k, "every": 0.0}))
    m = _column(W3, P=300.0)
    said = []

    class Stop(Exception):
        pass

    def live(done, total, text):
        assert 0.0 <= done <= total and text.startswith(MON.LIVE)
        said.append(text)
        if "PUSH: step 7/100" in text:
            raise Stop
    with pytest.raises(Stop):
        Engine(m, build_analysis_model(m)).run(["PUSH"], live=live)
    assert "PUSH: step 7/100, iteration" in said[-1] and any("unbalance" in s for s in said)
    assert not any("step 8/100" in s for s in said)


# ------------------------------------------------------------------ P1-4, P1-5 the results window
@pytest.fixture(scope="module")
def pushed():
    par = dict(cap="dependent", capPU=500.0, capPL=100.0, cap_dep=COLS_S)
    m = _column(W3, P=300.0, n=30, target=0.12, par=par)
    c = m.load_cases["PUSH"]
    m.add_nonlinear_static_case("PUSH2", {"X": 1.0}, initial_case="GR", geometric_nonlinearity="None",
                                control="Displacement", monitored_point=c.monitored_point, target_displacement=0.03, n_steps=12)
    return m, analyze(m, ["PUSH", "PUSH2"])


def _window(pushed, on_view=None):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    m, r = pushed
    doc = Document(m)
    doc.results = r
    d = HG.HingeResultsDialog(doc, on_view=on_view)
    d.case.setCurrentText("PUSH")
    return d


def _agree(d, r, case, step):
    """The head, the row, the graph's mark, the values beside it and the step box: all of one case and step."""
    from structstudio.app import hinge_dialogs as HG
    x = r.hinge_results(case, step - 1)[0]
    el = x["State"] in ("", None, "A to B")
    assert d.step.value() == step and d.case.currentText() == case
    t = d.summary.text()
    assert f"{case}, step {step} of" in t and f"elastic (A to B) {1 if el else 0}" in t
    assert el or f"yielded by status: {x['Performance'].replace('<IO', 'B to IO')} 1" in t
    assert d.plot.marks[0][2] == f"step {step}" and f"{case} step {step}:" in d.plot.title
    assert d.plot.marks[0][0] == pytest.approx(x["Deformation"])
    assert d.plot.marks[0][3] == (HG.ELASTIC_COLOUR if el else HG.PERF_COLOURS[x["Performance"]])
    det = {d.detail.item(i, 0).text(): d.detail.item(i, 1).text() for i in range(d.detail.rowCount())}
    assert float(det["Plastic / SF"]) == pytest.approx(x["PlasticNorm"], rel=1e-5) and det["Status"] == x["Performance"]


def test_all_steps_head_row_graph_and_view_follow_the_step(app, pushed):
    from structstudio.app import scene
    m, r = pushed
    seen = []
    d = _window(pushed, on_view=seen.append)
    d.scope.setCurrentIndex(1)
    assert d.table.rowCount() == 30
    for k in (3, 20, 7, 30, 1):
        d.step.setValue(k)
        _agree(d, r, "PUSH", k)
        assert d.rows[d.table.currentRow()]["Step"] == k
        assert scene.DISPLAY["nl_step"]["PUSH"] == k - 1 and seen[-1] == "PUSH"
    # a row picked: its step everywhere
    d.table.selectRow(16)
    _agree(d, r, "PUSH", 17)
    assert scene.DISPLAY["nl_step"]["PUSH"] == 16
    # Yielded only: an elastic step has no row; the head and the graph still are of the step
    d.only.setChecked(True)
    assert d.table.rowCount() < 30
    d.step.setValue(1)
    _agree(d, r, "PUSH", 1)
    assert not d.table.selectedItems()
    d.step.setValue(25)
    _agree(d, r, "PUSH", 25)
    assert d.rows[d.table.currentRow()]["Step"] == 25
    # filters, this step, another case
    d.hinge_f.setCurrentIndex(1)
    d.frame_f.setCurrentIndex(1)
    _agree(d, r, "PUSH", 25)
    d.scope.setCurrentIndex(0)
    assert d.table.rowCount() == 1
    d.step.setValue(12)
    _agree(d, r, "PUSH", 12)
    d.only.setChecked(False)
    d.scope.setCurrentIndex(1)
    d.case.setCurrentText("PUSH2")
    assert d.table.rowCount() == 12
    _agree(d, r, "PUSH2", d.step.value())
    d.close()
    scene.DISPLAY["nl_step"] = {}


def test_step_values_and_export(app, pushed, tmp_path):
    """At P = 300 between PL = 100 and PU = 500: the limits the mean of the two columns; the exported rows carry
    the same numbers, one per step, in the display units."""
    from structstudio.app import hinge_dialogs as HG
    _m, r = pushed
    d = _window(pushed)
    d.scope.setCurrentIndex(1)
    rows = d.export_list()
    assert len(rows) == 30 and [x["Step"] for x in rows] == list(range(1, 31))
    mean = [(a + b) / 2 for a, b in zip(*COLS_S)]
    last, x = rows[-1], r.hinge_results("PUSH", 29)[0]
    assert [last[f"{k} used / SF"] for k in ("IO", "LS", "CP")] == pytest.approx(mean, rel=1e-5)
    assert last["Limits by P"] == "between PL and PU: 50.0 % PU"
    unit = next(k for k in last if k.startswith("P (tension +)"))
    assert last[unit] == pytest.approx(-300.0, rel=1e-6) and x["V"] == pytest.approx(abs(x["V2"]))
    assert x["V2"] * H == pytest.approx(x["M3"], rel=1e-9) or x["V2"] * H == pytest.approx(-x["M3"], rel=1e-9)
    p = str(tmp_path / "h.csv")
    assert HG._export(d, p, rows, "x") == p
    with open(p, encoding="utf-8-sig", newline="") as fh:
        back = list(csv.DictReader(fh))
    assert len(back) == 30 and float(back[-1]["Plastic / SF"]) == pytest.approx(x["PlasticNorm"], rel=1e-9)
    assert [b["Status"] for b in back] == [r.hinge_results("PUSH", i)[0]["Performance"] for i in range(30)]


def test_generated_parametric_values(app):
    """What a parametric hinge is built with, each with where it comes from: A Fye, Pcr with K, Z Fye, My L / (6 E
    I); the starting values marked."""
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    m = _column(W1, P=0.0, K=2.0)
    d = HG.GeneratedHingesDialog(m, None, Document(m))
    r = d.rows[0]
    v = {n: (x, src) for n, _q, x, src in r["param"]}
    A, z3, z2, i3, _i2 = _z(W1)
    assert v["Tension, Pt SF"] == (pytest.approx(A * FYE * 1e3, rel=1e-6), "A Fye")
    assert v["Compression, Pc SF"][0] == pytest.approx(_pcr(W1, 2.0) * 1e3, rel=1e-6)
    assert "Pcr" in v["Compression, Pc SF"][1] and "K = 2" in v["Compression, Pc SF"][1]
    assert v["Bending 3, M3 SF"] == (pytest.approx(z3 * FYE * 1e3, rel=1e-6), "Z33 Fye")
    assert v["Bending 2, M2 SF"] == (pytest.approx(z2 * FYE * 1e3, rel=1e-6), "Z22 Fye")
    assert v["Bending 3, M3 deformation SF"][0] == pytest.approx(z3 * FYE * H / (6 * E * i3), rel=1e-5)
    assert v["IO / SF"][1] == "starting value" and v["E bending 3 / SF"][1] == "starting value"
    text = [[d.detail.item(i, c).text() for c in range(3)] for i in range(d.detail.rowCount())]
    assert len(text) == len(r["param"]) and any(t[0].startswith("Compression, Pc SF (") for t in text)
    for k in range(d.graph.count()):  # every surface and curve drawn
        d.graph.setCurrentIndex(k)
        assert d.plot.series and not d.plot.message
    out = d.export_list()
    assert {"Name", "Item", "Value", "Unit", "Source"} <= set(out[0]) and len(out) == len(r["param"])


# ------------------------------------------------------------------ P1-6 the forms
def test_p_hinge_form_names_k_and_reads_from_member(app):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    m = _column(W1)
    m.hinge_properties["P1"] = HG.default_hinge("P1", "steel", "P", m.units)
    d = HG.HingePropertiesDialog(Document(m))
    d.show()
    d.list.setCurrentRow([d.list.item(i).data(0x100) for i in range(d.list.count())].index("P1"))
    assert d.p_k_label.text() == "K" and d.p_k_label.isVisible() and "Effective length" in d.p_k_label.toolTip()
    assert d.p_k_label.buddy() is d.p_k and d.p_k.isEnabled()
    for w in (d.force_sf, d.force_sf_neg, d.def_sf, d.def_sf_neg):  # (worked out: the field says so, not 0)
        assert not w.isEnabled() and w.text() == "from member"
    d.p_buck.setChecked(False)
    assert not d.p_k.isEnabled() and not d.p_k_label.isEnabled()
    # typed instead: the numbers are back
    d.yield_member.setChecked(False)
    d.force_sf.setValue(123.0)
    assert d.force_sf.isEnabled() and d.force_sf.text().startswith("123") and d.props["P1"].force_sf == 123.0
    d.yield_member.setChecked(True)
    assert d.force_sf.text() == "from member" and d.props["P1"].force_sf == 123.0
    d.yield_member.setChecked(False)
    assert d.force_sf.value() == 123.0
    d.close()


def test_parametric_form_fields_and_axes(app):
    """Worked out by the program: "from member"; per axis degradation; Moment - Curvature with its hinge length;
    what the picked curve does not use is off."""
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    m = _column(W1)
    props = {"P1": HG.default_hinge("P1", "steel", "PARS", m.units)}
    # (22 Dec 2026, changed on purpose - owner: new hinges start from the standard's table; the typed form is under test)
    props["P1"].par = {"limits": "typed"}
    d = HG.ParametricHingeDialog(Document(m), None, "P1", props)
    assert d.w["sf_Pt"].text() == "from member" and d.w["dsf_M3"].text() == "from member"
    assert not d.w["u"].isEnabled() and not d.w["c3"].isEnabled() and "IO, LS, CP" in d.start.text()
    d.w["curve"].setCurrentIndex(d.w["curve"].findData("trilinear"))
    assert d.w["u"].isEnabled()
    d.spec.setCurrentIndex(1)
    assert not d.use_d.isChecked() and d.lp.isEnabled() and d.w["dsf_M3"].isEnabled()
    assert "1/m" in d._sf_form.labelForField(d.w["dsf_M3"]).text()
    d.lp_rel.setChecked(False)
    d.lp.setValue(0.3)
    d.w["dsf_M3"].setValue(0.02)
    d.w["cyclic"].setCurrentIndex(d.w["cyclic"].findData("user"))
    for k, (a, b, e) in enumerate(zip((0, 1, 2, 4, 8), (0, 2, 4, 8, 16), (1, .9, .8, .6, .4))):
        d.cyc[k][0].setValue(a)
        d.cyc[k][1].setValue(b)
        d.cyc[k][2].setValue(e)
    d.checked.setChecked(True)
    assert d.start.isHidden()
    d.accept()
    p = props["P1"]
    assert p.curve_kind == "curvature" and p.curve_length_abs == 0.3 and not p.curve_length_relative
    assert p.par["cyc_defs2"] == [0, 1, 2, 4, 8] and p.par["cyc_defs3"] == [0, 2, 4, 8, 16] and p.par["checked"]
    q = p.convert_units(m.units, Model("x", "N mm").units)  # (1/m -> 1/mm, m -> mm)
    assert q.par["dsf_M3"] == pytest.approx(0.02e-3) and q.curve_length_abs == pytest.approx(300.0)


# ------------------------------------------------------------------ P2-9 the options against the analysis
def test_curvature_scale_factor_times_the_hinge_length():
    par = dict(dsf_Pt=5e-3, dsf_Pc=5e-3, dsf_M2=0.03, dsf_M3=0.02)
    a = _column(W1, P=300.0, n=20, par=par)
    p = a.hinge_properties["H"]
    p.use_yield_deformation, p.curve_kind, p.curve_length_relative, p.curve_length_rel = False, "curvature", True, 0.1
    b = _column(W1, P=300.0, n=20, par=dict(par, dsf_M2=0.03 * 0.3, dsf_M3=0.02 * 0.3))
    b.hinge_properties["H"].use_yield_deformation = False
    x, y = (_rows(analyze(m, ["PUSH"])) for m in (a, b))
    assert [r["PlasticNorm"] for r in x] == pytest.approx([r["PlasticNorm"] for r in y], rel=1e-9)
    assert [r["Performance"] for r in x] == [r["Performance"] for r in y] and x[-1]["PlasticNorm"] > 1.0


def test_degradation_points_of_each_axis():
    """User points twice as far for axis 3 as for axis 2: the same factor at twice the rotation; a file with one
    list (before 22 Dec 2026) reads it for both axes."""
    sf, dsf = dict(Pt=1000.0, Pc=1000.0, M2=100.0, M3=100.0), dict(Pt=1e-3, Pc=1e-3, M2=0.01, M3=0.01)
    base = dict(cyclic="user", cyc_f=[1.0, 0.8, 0.6, 0.4, 0.2])
    new = PH.ParametricHinge("I", dict(base, cyc_defs2=[0, 1, 2, 4, 10], cyc_defs3=[0, 2, 4, 8, 20]), sf, dsf,
                             kh=(1e7, 1e5, 1e5))
    assert list(new._cyc_defs("2")) == [0, 1, 2, 4, 10] and list(new._cyc_defs("3")) == [0, 2, 4, 8, 20]
    old = PH.ParametricHinge("I", dict(base, cyc_defs=[0, 2, 4, 8, 20]), sf, dsf, kh=(1e7, 1e5, 1e5))
    assert list(old._cyc_defs("2")) == list(old._cyc_defs("3")) == [0, 2, 4, 8, 20]

    def loop(h, ax, amp):
        out, W, q0, r0 = [], 0.0, 0.0, 0.0
        path = np.concatenate([np.linspace(0, amp, 60), np.linspace(amp, -amp, 120), np.linspace(-amp, amp, 120)])
        for r in path:
            u = np.zeros(3)
            u[ax] = r
            q, _K = h.set_trial(u)
            h.commit()
            W += 0.5 * (q[ax] + q0) * (r - r0)
            q0, r0 = q[ax], r
            out.append(W)
        return out[-1] - out[59]

    def mk():
        return PH.ParametricHinge("I", dict(base, cyc_defs2=[0, 1, 2, 4, 10], cyc_defs3=[0, 2, 4, 8, 20]), sf, dsf,
                                  kh=(1e7, 1e5, 1e5))
    e2, e3 = loop(mk(), 1, 0.04), loop(mk(), 2, 0.08)
    full = 100.0 * 2 * 0.04 * 2  # (the e-p-p loop, elastic part 1 mrad left out below)
    assert e2 / full == pytest.approx(e3 / (2 * full), rel=0.03) and e2 < 0.75 * full


@pytest.mark.parametrize("kind", ["steel", "concrete"])
def test_graphs_are_the_analysis_surface_and_curve(kind):
    sf = dict(Pt=300.0, Pc=1000.0, M2=50.0, M3=100.0)
    dsf = dict(Pt=1e-3, Pc=1e-3, M2=0.01, M3=0.01)
    par = {"pb": 0.35, "curve": "trilinear", "u": 1.4, "u3": 5.0, "loss": "independent", "c3": 8.0, "dc": 1.5,
           "dB_bend": 0.3, "e3": 16.0}
    h = PH.ParametricHinge("I", par, sf, dsf, kh=(1e7, 1e6, 1e6), kind=kind)
    for plane, ax in (("P-M2", 1), ("P-M3", 2)):
        for x, y in PH.param_surface(par, kind, plane, sf["Pt"] / sf["Pc"]):
            q = np.zeros(3)
            q[0] = y * (sf["Pt"] if y > 0 and kind == "steel" else sf["Pc"])
            q[ax] = x * sf["M2" if ax == 1 else "M3"]
            assert h.f(q * (1 - 1e-6)) < 0 < h.f(q * (1 + 1e-6))  # (just inside, just outside)
    if kind == "steel":  # (the curve at P = 0: straight pushes in r3)
        b = PH.param_backbone(par, "M3")["+"]
        xs, ys = [x for _l, x, _y in b], [y for _l, _x, y in b]
        assert [t for t, _x, _y in b if t] == ["A", "B", "U", "C", "D", "E"]
        for k in range(1, 780):
            q, _K = h.set_trial([0.0, 0.0, k * 2e-4])
            h.commit()
            th = abs(h.C["ep"][2]) / dsf["M3"]
            if th > 1e-9 and abs(th - 8.0) > 0.1 and abs(th - 12.0) > 0.1:
                assert abs(q[2]) / 100.0 == pytest.approx(float(np.interp(th, xs, ys)), abs=0.012), th


# ------------------------------------------------------------------ P2-8 starting values
def test_check_model_names_starting_values():
    from types import SimpleNamespace
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.mainwindow import MainWindow
    from structstudio.engine.nonlinear.hinge_place import start_values

    def said(m):
        return [i.message for i in MainWindow.model_check_issues(SimpleNamespace(doc=SimpleNamespace(model=m)))
                if "HINGE_START_VALUES" in i.message]
    m = _column(W1)
    t = said(m)
    assert len(t) == 1 and "Hinge H" in t[0] and "IO, LS, CP" in t[0]
    m.hinge_properties["H"].par["checked"] = True
    assert said(m) == []
    for units in ("kN m", "N mm"):
        U = Model("u", units).units
        for kind in ("steel", "concrete", "user"):
            # (changed on purpose 22 Dec 2026, owner: a new concrete parametric hinge takes its yield deformations from
            # each member - 1 mm and 1 rad only once they are typed)
            c = HG.default_hinge("a", "concrete", "PARC", U)
            assert not any("1 rad" in s for s in start_values(c, U))
            c.use_yield_deformation = False
            assert any("1 rad" in s for s in start_values(c, U))
            assert start_values(HG.default_hinge("a", "steel", "M3", U), U) == []  # (FEMA 273)
            assert start_values(HG.default_hinge("a", "concrete", "M3", U), U) == []  # (ATC-40)
            p = start_values(HG.default_hinge("a", "concrete", "P", U), U)
            assert "deformation SF (1 mm)" in p and "the curve and IO, LS, CP" in p
            assert "the curve and IO, LS, CP" in start_values(HG.default_hinge("a", "user", "M3", U), U)


# ------------------------------------------------------------------ item 10 windows and results let go
def test_windows_and_results_are_released(app):
    """Opened, used and closed 12 times over 12 analyses: no window, no results and no analysis model kept."""
    import gc
    import weakref
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    m = _column(W3, P=300.0, n=12)
    doc = Document(m)
    refs, count = [], []
    for k in range(12):
        doc.results = analyze(m, ["PUSH"])
        refs.append(weakref.ref(doc.results))
        for make in (lambda: HG.HingeResultsDialog(doc), lambda: HG.GeneratedHingesDialog(m, None, doc),
                     lambda: HG.ParametricHingeDialog(doc, None, "H", dict(m.hinge_properties)),
                     lambda: HG.HingePropertiesDialog(doc)):
            d = make()
            d.show()
            app.processEvents()
            refs.append(weakref.ref(d))
            d.close()
            d.deleteLater()
            del d
        app.sendPostedEvents(None, 52)  # (DeferredDelete)
        app.processEvents()
        gc.collect()
        count.append(len(app.allWidgets()))
    alive = [r for r in refs if r() is not None]
    assert len(alive) <= 1  # (the last results, the document's; 12 Hinge Property windows stayed: a hidden tick
    #                          box with no parent)
    assert count[-1] <= count[1]


def test_change_listeners_do_not_keep_closed_windows():
    """A window listening to the document weakly goes when it is let go, and its listener with it."""
    import gc
    import weakref
    from structstudio.app.document import Document
    doc = Document(_column(W1))

    class Win:
        got = 0

        def changed(self, what):
            Win.got += 1
    n = len(doc._listeners)
    w = Win()
    doc.on_change(w.changed, weak=True)
    doc._emit("labels")
    assert Win.got == 1 and len(doc._listeners) == n + 1
    r = weakref.ref(w)
    del w
    gc.collect()
    assert r() is None
    doc._emit("labels")
    assert Win.got == 1 and len(doc._listeners) == n
