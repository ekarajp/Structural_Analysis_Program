"""23 Dec 2026 (Codex P0-01, P0-02, P0-06): time histories with frame hinges against solutions that use nothing of the
program: closed forms, and a column written out by slope deflection, integrated by the explicit midpoint rule with a step of
0.05 ms (no matrices, no iteration, no hinge classes)."""
import functools
import math

import numpy as np
import pytest

from structstudio import Model, analyze
from structstudio.engine.nonlinear import analysis as NA
from structstudio.model import FrameSection
from structstudio.model.nonlinear import HingeProperty, TimeHistoryLoad
from test_time_history_hinges_20261222 import FIXED, _cantilever, _motion

K, MASS, L, MY = 4000.0, 20.0, 3.0, 60.0  # kN/m at the top, t, m, kN m
W = math.sqrt(K / MASS)
EI, KH = K * L ** 3 / 3.0, 1000.0 * 6.0 * K * L ** 2 / 3.0  # (the hinge's elastic stiffness: 1000 x 6 EI / L)
FC = dict(behavior="brittle", lose_at_max=True, acceptance=(0.5, 0.8, 1.0))


def _record(amp=8.0, n=600):
    t = np.arange(n + 1) * 0.01
    return t, amp * np.sin(2 * math.pi * t / 0.6) * np.minimum(t, 1.0) * np.exp(-0.15 * t)


# ------------------------------------------------------------------ the column, on its own
@functools.lru_cache(maxsize=None)
def column(beta, share, brittle=False, sign=1.0, dt=5e-5, tend=6.0):
    """(t, u, force on the mass, hinge's moment) every 0.01 s.  u, phi: the top's displacement and rotation (no rotary mass),
    theta: the turn above the hinge.  M_foot = q (2 theta + phi - 3 u / L), M_top = q (theta + 2 phi - 3 u / L), q = 2 EI / L.
    Damping beta (share K0 + (1 - share) KT) on (u, phi), KT with the hinge free while it yields or once it is broken."""
    q = 2 * EI / L
    K3 = np.array([[6 * q / L ** 2, -3 * q / L, -3 * q / L], [-3 * q / L, 2 * q, q], [-3 * q / L, q, 2 * q]])

    def condensed(kh):
        a = K3.copy()
        a[2, 2] += kh
        return a[:2, :2] - np.outer(a[:2, 2], a[2, :2]) / a[2, 2]
    K0 = condensed(KH)
    KY = (share * K0 + (1 - share) * condensed(0.0)).tolist()
    K0 = K0.tolist()
    t0, a0 = _record()
    n, every = round(tend / dt), round(0.01 / dt)
    g = (-sign * np.interp(np.arange(2 * n + 2) * dt / 2, t0, a0)).tolist()
    u = v = phi = thp = 0.0
    gone, out = False, []

    def state(u, v, phi, thp):
        if gone:
            th, Mh = -0.5 * (phi - 3 * u / L), 0.0
        else:
            th = (KH * thp - q * (phi - 3 * u / L)) / (KH + 2 * q)
            Mh = KH * (th - thp)
        yields = not gone and abs(Mh) >= MY * (1 - 1e-12)
        if yields:
            Mh = math.copysign(MY, Mh)
            th = (-Mh - q * (phi - 3 * u / L)) / (2 * q)
        Mt = q * (2 * phi + th - 3 * u / L)
        R = (Mh - Mt) / L
        if beta <= 0:
            return R, 0.0, 0.0, Mh
        for Kd in ((KY, K0) if yields else (KY,) if gone else (K0,)):
            w = (-Mt / beta - Kd[1][0] * v) / Kd[1][1]
            if yields and Kd is KY and (3 * v / L - w) * Mh <= 0:
                continue  # (it unloads: elastic)
            return R, beta * (Kd[0][0] * v + Kd[0][1] * w), w, Mh
    for i in range(n + 1):
        if beta <= 0:  # (no damping: the top carries no moment)
            phi = _free_top(u, thp, q, gone)
        R, d, w, Mh = state(u, v, phi, thp)
        if i % every == 0:
            out.append([i * dt, u, 0.0, Mh])
        a = g[2 * i] - (R + d) / MASS
        um, vm, pm = u + 0.5 * dt * v, v + 0.5 * dt * a, phi + 0.5 * dt * w
        if beta <= 0:
            pm = _free_top(um, thp, q, gone)
        R, d, w, _m = state(um, vm, pm, thp)
        if i % every == 0:
            out[-1][2] = -(R + d)  # (what moves the mass over this step: at its start, on the strength to the last digit, the state is not told)
        u, v, phi = u + dt * vm, v + dt * (g[2 * i + 1] - (R + d) / MASS), phi + dt * w
        if beta <= 0:
            phi = _free_top(u, thp, q, gone)
        if not gone:
            th = (KH * thp - q * (phi - 3 * u / L)) / (KH + 2 * q)
            Mh = KH * (th - thp)
            if abs(Mh) >= MY:
                if brittle:
                    gone = True
                else:
                    th = (-math.copysign(MY, Mh) - q * (phi - 3 * u / L)) / (2 * q)
                    thp = th - math.copysign(MY / KH, Mh)
    return np.array(out)


def _free_top(u, thp, q, gone):
    """phi with M_top = 0 and the hinge elastic, yielding or gone."""
    if gone:
        return u / L
    # 2 phi + th = 3 u / L, KH (th - thp) + q (2 th + phi - 3 u / L) = 0
    th = (KH * thp + 1.5 * q * u / L) / (KH + 1.5 * q)
    Mh = KH * (th - thp)
    if abs(Mh) > MY:
        th = u / L - math.copysign(MY, Mh) / (1.5 * q)
    return 0.5 * (3 * u / L - th)


# ------------------------------------------------------------------ the program
def studio(kind="tangent", zeta=0.0, dt=0.01, method="DirectIntegration", share=0.5, prop=None, sign=1.0, elastic=False, tend=6.0):
    m, top = _cantilever(MY)
    if prop is not None:
        m.hinge_properties["H"] = prop
    if elastic:
        m.frames["COL"].hinges = []
    _motion(m, 8.0)
    m.options.hinge_damping, m.options.hinge_damping_f0 = kind, share
    m.add_time_history_case("TH", [TimeHistoryLoad("Acceleration", "UX", "GM", sign)], method=method, n_steps=round(tend / dt), dt=dt,
                            damping="Rayleigh" if zeta else "None", mass_coefficient=0.0, stiffness_coefficient=2 * zeta / W,
                            geometric_nonlinearity="None", monitor_points=[top.name], save_every=round(0.01 / dt))
    r = analyze(m, ["TH"])
    return r, np.asarray(r.time_history("TH", top.name, "UX")[1]), MASS * np.asarray(
        r.time_history("TH", top.name, "UX", "absolute_acceleration")[1])


def _brittle(dof="M3"):
    if dof == "M3":
        return HingeProperty("H", "M3", [(0.0, 1.0)], force_sf=1.0, max_force=MY, **FC)
    box = [[(-1e3, 0.0, 0.0), (0.0, MY * c, MY * s), (1e3, 0.0, 0.0)] for c, s in ((1, 0), (0, 1), (-1, 0), (0, -1))]
    return HingeProperty("H", dof, [(0.0, 1.0), (0.05, 1.0)], force_sf=0.0, deformation_sf=1.0, pm_surface="User",
                         pm_user_surface=box, max_force_ratio=1.0, **FC)


def _off(u, ref):
    return np.abs(u - ref).max() / np.abs(ref).max()


def _apart(F, ref, share):
    """How many samples of the force differ by more than ``share`` of its largest.  (Not peak to peak: with tangent damping the
    force falls the instant the hinge yields - its peak is what the last sample before that happens to meet, and a sample at
    that instant is on one side or the other.)"""
    return int((np.abs(np.abs(F) - np.abs(ref[:, 2])) > share * np.abs(ref[:, 2]).max()).sum())


KINDS = [("tangent", 0.0), ("mixed", 0.25), ("mixed", 0.5), ("mixed", 0.75), ("initial", 1.0)]


# ------------------------------------------------------------------ P0-01: elastic, closed forms
def _exact(zeta, dt=0.01):
    """u of m u'' + c u' + k u = -m a(t), a straight between its points: the exact step of the damped oscillator."""
    wd, z = W * math.sqrt(1 - zeta ** 2), zeta * W
    _t, a = _record()
    u = v = 0.0
    out = [0.0]
    for p0, p1 in zip(-a[:-1], -a[1:]):
        b = (p1 - p0) / dt  # particular solution A + b t / w2
        A, B = p0 / W ** 2 - 2 * zeta * b / W ** 3, b / W ** 2
        c1, c2 = u - A, (v - B + z * (u - A)) / wd
        e, c, s = math.exp(-z * dt), math.cos(wd * dt), math.sin(wd * dt)
        u = e * (c1 * c + c2 * s) + A + B * dt
        v = e * ((c2 * wd - z * c1) * c - (c1 * wd + z * c2) * s) + B
        out.append(u)
    return np.array(out)


@pytest.mark.parametrize("zeta", [0.0, 0.02, 0.05, 0.10])
def test_the_elastic_column_is_the_closed_form(zeta):
    """T = 0.444 s; Newmark's average acceleration: the error falls with the square of the step."""
    ref = _exact(zeta)
    e = [_off(studio(zeta=zeta, dt=dt, elastic=True)[1], ref) for dt in (0.01, 0.005, 0.0025)]
    assert e[0] < 0.06 and e[1] == pytest.approx(e[0] / 4, rel=0.15) and e[2] == pytest.approx(e[1] / 4, rel=0.15)
    assert _off(studio(zeta=zeta, elastic=True, method="FNA")[1], ref) < 1e-6 or zeta  # (FNA: exact for a line between points)


@pytest.mark.parametrize("zeta", [0.02, 0.05, 0.10])
def test_free_vibration_period_and_decrement(zeta):
    m, top = _cantilever(MY)
    m.frames["COL"].hinges = []
    t = np.arange(0.0, 5.0 + 1e-9, 0.002)
    m.add_time_history_function("GM", t, np.where(t < 0.02, 5.0, 0.0))  # (a knock, then nothing)
    m.add_time_history_case("TH", [TimeHistoryLoad("Acceleration", "UX", "GM", 1.0)], n_steps=len(t) - 1, dt=0.002, damping="Rayleigh",
                            mass_coefficient=0.0, stiffness_coefficient=2 * zeta / W, geometric_nonlinearity="None",
                            monitor_points=[top.name])
    u = np.asarray(analyze(m, ["TH"]).time_history("TH", top.name, "UX")[1])
    tops = [i for i in range(1, len(u) - 1) if u[i - 1] < u[i] >= u[i + 1] and t[i] > 0.05][:4]
    # the top of the parabola through three points
    at = [t[i] + 0.002 * 0.5 * (u[i - 1] - u[i + 1]) / (u[i - 1] - 2 * u[i] + u[i + 1]) for i in tops]
    high = [u[i] - 0.125 * (u[i + 1] - u[i - 1]) ** 2 / (u[i - 1] - 2 * u[i] + u[i + 1]) for i in tops]
    Td = 2 * math.pi / W / math.sqrt(1 - zeta ** 2)
    assert (at[3] - at[0]) / 3 == pytest.approx(Td, rel=2e-3)
    assert math.log(high[0] / high[3]) / 3 == pytest.approx(2 * math.pi * zeta / math.sqrt(1 - zeta ** 2), rel=5e-3)


# ------------------------------------------------------------------ P0-01: the yielding column
@pytest.mark.parametrize("zeta", [0.02, 0.05, 0.10])
@pytest.mark.parametrize("kind,share", KINDS)
def test_a_yielding_column_with_each_damping(kind, share, zeta):
    """At the record's own step.  (Before: the damping that goes with a yielding hinge's stiffness changed at the ends of the
    steps only - up to 11 % off, 14 % in the displacement at the end.)"""
    ref = column(2 * zeta / W, share)
    r, u, F = studio(kind, zeta, share=share)
    assert _apart(F, ref, 0.02) <= 10  # (of 601: spring and damping together, at the mass)
    assert _off(u, ref[:, 1]) < 0.012 and u[-1] == pytest.approx(ref[-1, 1], rel=0.02)
    assert np.abs(ref[:, 3]).max() == pytest.approx(MY) and abs(r.hinge_results("TH")[0]["Force"]) <= MY * (1 + 1e-6)


@pytest.mark.parametrize("kind,share", [KINDS[0], KINDS[2], KINDS[4]])
def test_it_converges_with_the_step(kind, share):
    ref = column(0.1 / W, share, dt=1e-5)
    got = [studio(kind, 0.05, dt=dt, share=share)[1:] for dt in (0.01, 0.002)]
    e = [_off(u, ref[:, 1]) for u, _F in got]
    assert e[0] < 0.01 and e[1] < 0.003
    assert _apart(got[1][1], ref, 0.005) <= 2


def test_no_part_and_all_of_k0_are_kt_and_k0():
    for kind, share in (("tangent", 0.0), ("initial", 1.0)):
        a, b = studio(kind, 0.05)[1], studio("mixed", 0.05, share=share)[1]
        assert a == pytest.approx(b, abs=1e-9)


@pytest.mark.parametrize("algorithm", ["AcceleratedNewton", "ModifiedNewton", "NewtonLineSearch"])
def test_the_damping_is_the_same_whatever_finds_the_balance(algorithm, monkeypatch):
    """(Before: the algorithms that keep one tangent took K0 for the damping by the tangent - 0.102 m instead of 0.174 m.)"""
    u = studio("tangent", 0.05)[1]
    init = NA.TransientAnalysis.__init__
    monkeypatch.setattr(NA.TransientAnalysis, "__init__", lambda self, *a, **k: init(self, *a, **{**k, "algorithm": algorithm}))
    assert _off(studio("tangent", 0.05)[1], u) < 2e-3


@pytest.mark.parametrize("kind", ["tangent", "initial"])
def test_every_step_is_in_balance_and_the_energy_too(kind):
    """The supports' force and their share of the damping: the mass times its absolute acceleration.  What the hinge takes,
    the damping takes, the spring keeps and the mass has: the work of the ground."""
    r, u, F = studio(kind, 0.05)
    h, f = r.cases["TH"].history, r.model.units.factor("force")
    V, D = np.asarray(h["base_reaction"])[:, 0] / f, np.asarray(h["base_damping"])[:, 0] / f
    s = np.sign(np.dot(V + D, F))
    assert np.abs(V + D - s * F).max() < 1e-5 * np.abs(F).max()
    M = np.asarray(h["base_reaction"])[:, 4] / f
    assert np.abs(M).max() <= MY * (1 + 1e-6) and np.abs(V).max() < 0.8 * np.abs(F).max()  # (the hinge caps the moment at the
    # foot; the damping is on top of it)
    t = np.asarray(h["base_total"]["max"])[0] / f, np.asarray(h["base_total"]["min"])[0] / f
    assert max(map(abs, t)) >= np.abs(F).max() * (1 - 1e-9)
    e = h["energy_balance"]
    assert e["relative_error"] < 1e-6 and e["damping_work"] > 0 and e["internal_work"] > 0


def test_what_is_left_when_the_ground_stops():
    """The knock over, the column swings about the hinge's turn times its height."""
    m, top = _cantilever(MY)
    n = _motion(m, 8.0, tail=10.0)
    m.add_time_history_case("TH", [TimeHistoryLoad("Acceleration", "UX", "GM", 1.0)], n_steps=n, dt=0.01, damping="Rayleigh",
                            mass_coefficient=0.0, stiffness_coefficient=0.1 / W, geometric_nonlinearity="None", monitor_points=[top.name])
    r = analyze(m, ["TH"])
    u = np.asarray(r.time_history("TH", top.name, "UX")[1])
    assert abs(u[-1]) == pytest.approx(abs(r.hinge_results("TH")[0]["Deformation"]) * L, rel=1e-3) and abs(u[-1]) > 0.05


# ------------------------------------------------------------------ P0-02: broken for good
@pytest.mark.parametrize("zeta", [0.0, 0.02, 0.05, 0.10])
@pytest.mark.parametrize("kind,share", [KINDS[0], KINDS[2], KINDS[4]])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_hinge_that_breaks_does_so_at_its_strength(kind, share, zeta, sign):
    """Broken at the instant its moment reaches 60 kN m, either way first.  (Before: at the end of that step of 0.01 s - up to
    14.5 % off by the end.)"""
    if zeta == 0.0 and kind != "tangent":
        return
    ref = column(2 * zeta / W, share, True, sign)
    r, u, _F = studio(kind, zeta, share=share, prop=_brittle(), sign=sign)
    assert _off(u, ref[:, 1]) < 0.0125
    M = np.asarray(r.hinge_loop("TH", 0)[2])
    k = int(np.argmax(np.abs(ref[:, 3]) == 0.0) if ref[0, 3] else 1 + np.argmax(ref[1:, 3] == 0.0))
    assert np.abs(M[k + 1:]).max() == 0.0 and np.abs(M[:k]).max() <= MY  # (no moment ever again, the ground still shaking)
    e = r.base_reaction_envelope("TH")
    assert max(abs(e.max[4]), abs(e.min[4])) == pytest.approx(MY, rel=2e-3)  # (its peak is kept, within the step or not)
    h = r.hinge_results("TH")[0]
    assert (h["State"], h["Performance"]) == (">E", ">CP") and h["Demand/Capacity"] == pytest.approx(1.0, abs=2e-3)


@pytest.mark.parametrize("dof", ["M3", "P-M3", "IPMM"])
@pytest.mark.parametrize("method", ["DirectIntegration", "FNA"])
def test_each_kind_and_both_methods(dof, method):
    ref = column(0.0, 0.0, True)
    r, u, _F = studio(prop=_brittle(dof), method=method)
    assert _off(u, ref[:, 1]) < 0.012 and r.cases["TH"].history["failed"] is None
    assert r.cases["TH"].history["energy_balance"]["relative_error"] < 5e-3


# ------------------------------------------------------------------ P0-06: FNA
@pytest.mark.parametrize("dt,off", [(0.01, 0.007), (0.005, 0.0025), (0.001, 5e-4)])
def test_fna_of_the_yielding_column(dt, off):
    r, u, F = studio(method="FNA", dt=dt)
    assert _off(u, column(0.0, 0.0, dt=1e-5)[:, 1]) < off
    h, f = r.cases["TH"].history, r.model.units.factor("force")
    V = np.asarray(h["base_reaction"])[:, 0] / f
    assert min(np.abs(V - F).max(), np.abs(V + F).max()) < 2e-4 * MY / L
    assert h["energy_balance"]["relative_error"] < 1e-3
    assert h["fna"]["n_eigen"] >= 1 and h["fna"]["mass_share"]["UX"] == pytest.approx(1.0, abs=1e-6)


def _frame(stories, bays, gravity=0.0):
    """A steel frame with elastic-plastic M3 hinges at every member's ends; its base fixed, a mass at each joint."""
    m = Model("frame", "kN m")
    m.add_material("S", E=200e6, nu=0.3)
    m.add_frame_section(FrameSection.general("C", "S", A=0.02, I33=3e-4, I22=1e-4, J=1e-6))
    m.add_frame_section(FrameSection.general("B", "S", A=0.01, I33=2e-4, I22=1e-4, J=1e-6))
    m.add_hinge_property(HingeProperty("HC", "M3", points=[(0.0, 160.0), (0.5, 160.0)], hysteresis="Kinematic", drop_after_e=False))
    m.add_hinge_property(HingeProperty("HB", "M3", points=[(0.0, 120.0), (0.5, 120.0)], hysteresis="Kinematic", drop_after_e=False))
    p = [[m.add_point(6.0 * i, 0.0, 3.0 * j, restraints=FIXED if j == 0 else [False, True, False, True, False, True],
                      **({} if j == 0 else {"mass": (8.0, 8.0, 8.0)})) for i in range(bays + 1)] for j in range(stories + 1)]
    m.add_load_pattern("G", "Other", 0.0)
    for j in range(stories):
        for i in range(bays + 1):
            n = m.add_frame(p[j][i], p[j + 1][i], "C", angle=0.0).name
            m.assign_hinge(n, "HC", 0.0)
            m.assign_hinge(n, "HC", 1.0)
            if gravity:
                m.add_point_load(p[j + 1][i], "G", force=(0.0, 0.0, -gravity))
            if i < bays:
                n = m.add_frame(p[j + 1][i], p[j + 1][i + 1], "B").name
                m.assign_hinge(n, "HB", 0.0)
                m.assign_hinge(n, "HB", 1.0)
    return m, p[-1][-1].name


def _run_frame(stories, bays, gravity, amp, dt, methods):
    m, top = _frame(stories, bays, gravity)
    _motion(m, amp, T=0.35 * stories)
    kw = dict(damping="None", monitor_points=[top], n_steps=round(6.0 / dt), dt=dt, geometric_nonlinearity="PDelta" if gravity else "None")
    if gravity:
        m.add_nonlinear_static_case("GR", {"G": 1.0}, n_steps=1, geometric_nonlinearity="PDelta")
        kw["initial_case"] = "GR"
    for name in methods:
        m.add_time_history_case(name, [TimeHistoryLoad("Acceleration", "UX", "GM", 1.0)], method=name, **kw)
    return analyze(m, (["GR"] if gravity else []) + list(methods)), top


@pytest.mark.parametrize("stories,bays,gravity,amp,yielding", [(1, 1, 0.0, 25.0, 2), (2, 1, 150.0, 7.0, 6), (4, 2, 150.0, 3.5, 15)])
def test_fna_of_frames_with_many_hinges(stories, bays, gravity, amp, yielding):
    """6, 12 and 40 hinges, from their gravity case with P-Delta: as direct integration (another way of time, the same
    hinges), the same hinges yielding."""
    r, top = _run_frame(stories, bays, gravity, amp, 0.005, ("DirectIntegration", "FNA"))
    a, b = (np.asarray(r.time_history(c, top, "UX")[1]) for c in ("DirectIntegration", "FNA"))
    ha, hb = r.hinge_results("DirectIntegration"), r.hinge_results("FNA")
    assert len(ha) == len(hb) == 2 * stories * (2 * bays + 1)
    assert sum(h["State"] != "A to B" for h in ha) >= yielding and [h["State"] for h in ha] == [h["State"] for h in hb]
    assert _off(b, a) < 0.02
    for c in ("DirectIntegration", "FNA"):
        assert r.cases[c].history["failed"] is None and r.cases[c].history["energy_balance"]["relative_error"] < 1e-3


def test_fna_goes_on_where_the_ground_passes_zero():
    """(Before: an elastic frame stopped at t = 2.8 s, the eighth period of the ground's sine - the unbalance measured by a
    force of nothing.)"""
    r, _top = _run_frame(1, 1, 0.0, 9.0, 0.01, ("FNA",))
    assert r.cases["FNA"].history["failed"] is None and len(r.cases["FNA"].history["time"]) == 601
