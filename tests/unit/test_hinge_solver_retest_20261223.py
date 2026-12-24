"""23 Dec 2026 (Codex's retest of build 6fa4911c46bb, items 2 - 7, 10, 11, 14, 15): the solver against answers of its own once
more, where the first set had one mass, one hinge or one way - several masses and hinges, another path for the load, the way
back, members turned round, steps that had to be taken again."""
import dataclasses
import math

import numpy as np
import pytest

import test_hinge_surfaces_independent_20261223 as S
import test_time_history_independent_20261223 as T
from structstudio import Model, analyze
from structstudio.engine.nonlinear import analysis as NA
from structstudio.model import FrameSection
from structstudio.model.nonlinear import FrameHingeAssignment, HingeProperty, TimeHistoryLoad
from structstudio.results.nonlinear_summary import summary

EI, L, KH = T.EI, T.L, T.KH


# ------------------------------------------------------------------ item 2: two masses, by matrices of its own
def _beam(q=EI):
    k = q / L ** 3 * np.array([[12, 6 * L, -12, 6 * L], [6 * L, 4 * L * L, -6 * L, 2 * L * L],
                               [-12, -6 * L, 12, -6 * L], [6 * L, 2 * L * L, -6 * L, 4 * L * L]])
    K = np.zeros((6, 6))  # u0 t0 u1 t1 u2 t2
    for i in (0, 2):
        K[i:i + 4, i:i + 4] += k
    return K[1:, 1:]  # t0 u1 t1 u2 t2


def two_masses(beta, share, My, masses=(20.0, 10.0), dt=5e-5, tend=3.0):
    """(t, u1, u2, foot moment) every 0.01 s: an upright of two pieces, an elastic-plastic hinge at its foot; explicit
    midpoint.  The two rotations carry no mass: with damping they follow at the rate that leaves no moment on their joints,
    without they are where the moment is none."""
    K = _beam()
    m, z = [0, 2], [1, 3]  # (of u1 t1 u2 t2)
    Kr, k0 = K[1:, 1:], K[1:, 0]
    k00 = K[0, 0]
    Kel, Kfr = Kr - np.outer(k0, k0) / (k00 + KH), Kr - np.outer(k0, k0) / k00
    KY = share * Kel + (1 - share) * Kfr
    Mi = 1.0 / np.array(masses)
    t0, a0 = T._record()
    g = -np.interp(np.arange(2 * round(tend / dt) + 2) * dt / 2, t0, a0)
    fac = {id(A): np.linalg.inv(A[np.ix_(z, z)]) for A in (Kel, Kfr, KY)}

    def forces(d, thp, ym):
        """(forces at u1 t1 u2 t2, foot moment) for the foot elastic (ym 0) or at the moment ym."""
        t = (KH * thp - k0 @ d) / (k00 + KH) if ym == 0 else -(ym + k0 @ d) / k00
        return Kr @ d + k0 * t, KH * (t - thp) if ym == 0 else ym, t

    def state(d, v, thp):
        R, Mh, _t = forces(d, thp, 0.0)
        ym = math.copysign(My, Mh) if abs(Mh) >= My * (1 - 1e-12) else 0.0
        if beta <= 0:
            return forces(d, thp, ym)[0], np.zeros(2), np.zeros(2)
        for Kd, y in (((KY, ym), (Kel, 0.0)) if ym else ((Kel, 0.0),)):
            R = forces(d, thp, ym)[0]
            w = fac[id(Kd)] @ (-R[z] / beta - Kd[np.ix_(z, m)] @ v)
            full = np.zeros(4)
            full[m], full[z] = v, w
            if y and -(k0 @ full) / k00 * Mh <= 0:
                continue  # (the foot turns back: elastic)
            return R, beta * (Kd @ full)[m], w

    def settle(d, thp):
        """The massless rotations without damping."""
        for ym in (0.0, 1.0, -1.0):
            Ks, r = (Kel, k0 * KH * thp / (k00 + KH)) if ym == 0 else (Kfr, -k0 * ym * My / k00)
            e = d.copy()
            e[z] = fac[id(Ks)] @ (-r[z] - Ks[np.ix_(z, m)] @ d[m])
            Mh = forces(e, thp, 0.0)[1]
            if (abs(Mh) <= My * (1 + 1e-9)) if ym == 0 else Mh * ym >= My * (1 - 1e-9):
                return e
        raise AssertionError("no state")
    d, v, thp, out = np.zeros(4), np.zeros(2), 0.0, []
    every = round(0.01 / dt)
    for i in range(round(tend / dt) + 1):
        if beta <= 0:
            d = settle(d, thp)
        if i % every == 0:
            Mh = forces(d, thp, 0.0)[1]
            out.append((i * dt, d[0], d[2], max(-My, min(My, Mh))))
        R, fd, w = state(d, v, thp)
        dm = d.copy()
        dm[m] += 0.5 * dt * v
        dm[z] += 0.5 * dt * w
        vm = v + 0.5 * dt * (g[2 * i] - (R[m] + fd) * Mi)
        if beta <= 0:
            dm = settle(dm, thp)
        R, fd, w = state(dm, vm, thp)
        d = d.copy()
        d[m] += dt * vm
        d[z] += dt * w
        v = v + dt * (g[2 * i + 1] - (R[m] + fd) * Mi)
        if beta <= 0:
            d = settle(d, thp)
        Mh = forces(d, thp, 0.0)[1]
        if abs(Mh) > My:
            thp = forces(d, thp, math.copysign(My, Mh))[2] - math.copysign(My / KH, Mh)
    return np.array(out)


def _upright(My, masses=(20.0, 10.0)):
    m, a = T._cantilever(My)
    a.mass = (masses[0], masses[0], 0.0, 0.0, 0.0, 0.0)[:len(a.mass)] if len(a.mass) > 3 else (masses[0], masses[0], 0.0)
    b = m.add_point(0, 0, 2 * L, mass=(masses[1], masses[1], 0))
    m.add_frame(a, b, "B", name="COL2")
    T._motion(m, 8.0)
    return m, a, b


@pytest.mark.parametrize("kind,share,beta,method", [("tangent", 0.0, 0.005, "DirectIntegration"), ("mixed", 0.5, 0.005, "DirectIntegration"),
                                                    ("initial", 1.0, 0.005, "DirectIntegration"), ("tangent", 0.0, 0.0, "DirectIntegration"),
                                                    ("tangent", 0.0, 0.0, "FNA")])
def test_two_masses_on_a_yielding_foot(kind, share, beta, method):
    """The whole of both lines, and nearer with a smaller step."""
    My = 110.0
    ref = two_masses(beta, share, My)
    assert (np.abs(ref[:, 3]) >= My * (1 - 1e-9)).sum() > 20  # (it yields, both ways)
    assert ref[:, 3].max() >= My * (1 - 1e-9) and ref[:, 3].min() <= -My * (1 - 1e-9)
    off = []
    for dt in (0.01, 0.0025):
        m, a, b = _upright(My)
        m.options.hinge_damping, m.options.hinge_damping_f0 = kind, share
        m.add_time_history_case("TH", [TimeHistoryLoad("Acceleration", "UX", "GM", 1.0)], method=method, n_steps=round(3.0 / dt), dt=dt,
                                damping="Rayleigh" if beta else "None", mass_coefficient=0.0, stiffness_coefficient=beta,
                                geometric_nonlinearity="None", monitor_points=[a.name, b.name], save_every=round(0.01 / dt))
        r = analyze(m, ["TH"])
        off.append(max(T._off(np.asarray(r.time_history("TH", p.name, "UX")[1]), ref[:, i]) for i, p in ((1, a), (2, b))))
        e = r.cases["TH"].history["energy_balance"]
        assert e["relative_error"] < (1e-3 if method == "FNA" else 1e-6)
    assert off[0] < 0.03 and off[1] < 0.006 and off[1] < off[0]


def test_a_step_that_fails_leaves_nothing_behind(monkeypatch):
    """Every seventh trial thrown away after its elements were moved, and taken again: the same record to the last digit."""
    for prop in (None, T._brittle(), T._brittle("P-M3")):
        for kind in ("tangent", "initial"):
            a = T.studio(kind, 0.05, prop=prop, tend=2.0)[1]
            was, n = NA.TransientAnalysis._step, [0]

            def trial(self, dt, alg, target=None, frac=None):
                """Moves the elements far off, then fails: only the domain's revert puts them back."""
                n[0] += 1
                if n[0] % 7 == 0:
                    self.dom.resisting(self.u + 0.05 * (1 + np.abs(self.u)), self.v, tangent=True)
                    raise NA.StepFailed("thrown away")
                return was(self, dt, "Newton", target, frac)
            with monkeypatch.context() as mp:
                mp.setattr(NA.TransientAnalysis, "_step", trial)
                b = T.studio(kind, 0.05, prop=prop, tend=2.0)[1]
            assert n[0] > 200 and np.array_equal(a, b)


# ------------------------------------------------------------------ item 7: several hinges, at one time and at others
@pytest.mark.parametrize("method", ["DirectIntegration", "FNA"])
def test_hinges_that_break_at_once_and_one_after_another(monkeypatch, method):
    """Four uprights side by side in one model, joined by nothing: 60, 60, 48 and 75 kN m.  Each breaks when it would alone,
    and stays so through every turn of the motion."""
    strengths = (60.0, 60.0, 48.0, 75.0)
    m = Model("four", "kN m")
    m.add_material("S", E=200e6, nu=0.3)
    I = EI / 200e6
    m.add_frame_section(FrameSection.general("B", "S", A=1.0, I33=I, I22=I, J=I))
    tops = []
    for i, My in enumerate(strengths):
        a = m.add_point(5.0 * i, 0, 0, restraints=T.FIXED)
        b = m.add_point(5.0 * i, 0, L, mass=(20.0, 20.0, 0))
        m.add_frame(a, b, "B", name=f"C{i}")
        m.add_hinge_property(HingeProperty(f"H{i}", "M3", [(0.0, 1.0)], force_sf=1.0, max_force=My, **T.FC))
        m.assign_hinge(f"C{i}", f"H{i}", 0.0)
        tops.append(b)
    T._motion(m, 8.0)
    m.add_time_history_case("TH", [TimeHistoryLoad("Acceleration", "UX", "GM", 1.0)], method=method, n_steps=600, dt=0.01,
                            damping="None", geometric_nonlinearity="None", monitor_points=[t.name for t in tops])
    r = analyze(m, ["TH"])
    broken = []
    for i, (My, top) in enumerate(zip(strengths, tops)):
        T.column.cache_clear()
        monkeypatch.setattr(T, "MY", My)
        ref = T.column(0.0, 0.0, True)
        u = np.asarray(r.time_history("TH", top.name, "UX")[1])
        assert T._off(u, ref[:, 1]) < 0.012, My
        F = 20.0 * np.asarray(r.time_history("TH", top.name, "UX", "absolute_acceleration")[1])
        gone = int(np.nonzero(np.abs(ref[:, 3]))[0][-1])
        assert np.abs(F[gone + 2:]).max() < 0.02 and np.abs(F).max() <= My / L * (1 + 1e-6)  # (nothing holds it: no force ever)
        broken.append(gone)
    monkeypatch.setattr(T, "MY", 60.0)
    T.column.cache_clear()
    assert broken[0] == broken[1] and broken[2] < broken[0] < broken[3]
    assert [x["Strength"] for x in r.hinge_results("TH")] == ["Lost"] * 4


# ------------------------------------------------------------------ items 3 and 10: another path for the load
def _pair(lose=True, dof="M3", My=60.0, target=0.02, n=20, back=None):
    """Two uprights, their heads joined by a tie pinned at both ends; a hinge at the first one's foot."""
    m = Model("pair", "kN m")
    m.add_material("S", E=200e6, nu=0.3)
    I = EI / 200e6
    m.add_frame_section(FrameSection.general("B", "S", A=1.0, I33=I, I22=I, J=I))
    p = [m.add_point(4.0 * i, 0, z, restraints=T.FIXED if z == 0 else [False, True, False, True, False, True]) for i in (0, 1) for z in (0.0, L)]
    m.add_frame(p[0], p[1], "B", name="C1")
    m.add_frame(p[2], p[3], "B", name="C2")
    m.add_frame(p[1], p[3], "B", name="TIE")
    m.frames["TIE"].releases_i = (False,) * 4 + (True, True)
    m.frames["TIE"].releases_j = (False,) * 4 + (True, True)
    m.add_hinge_property(HingeProperty("H", dof, [(0.0, 1.0)], force_sf=1.0, max_force=My, behavior="brittle", lose_at_max=lose,
                                       acceptance=(0.5, 0.8, 1.0)))
    m.assign_hinge("C1", "H", 0.0)
    m.add_load_pattern("P", "Other", 0.0)
    m.add_point_load(p[3], "P", force=(1.0, 0.0, 0.0))
    kw = dict(control="Displacement", monitored_point=p[3].name, monitored_dof="UX", geometric_nonlinearity="None")
    m.add_nonlinear_static_case("PU", {"P": 1.0}, target_displacement=target, n_steps=n, **kw)
    if back is not None:
        m.add_nonlinear_static_case("PB", {"P": 1.0}, target_displacement=back, n_steps=n, initial_case="PU", **kw)
    return m


UY = 60.0 / (T.K * L)  # (5 mm: K u L = 60)


def _curve(r, case="PU"):
    c = r.pushover_curve(case)
    return np.array([q["Displacement"] for q in c]), np.array([q["BaseForce"] for q in c])


@pytest.mark.parametrize("lose", [True, False])
def test_what_one_loses_the_other_carries(lose):
    """2 K u to 5 mm; from there K u (the first stands on a pin: its head is one too), or 2 K u where it keeps its force; back
    through zero to the other side the lost one takes nothing up; the same again when run again."""
    m = _pair(lose, back=-0.02)
    for _ in range(2):
        r = analyze(m, ["PU", "PB"])
        for case in ("PU", "PB"):
            u, V = _curve(r, case)
            assert r.cases[case].history["failed"] is None
            whole = (np.abs(u) < UY * (1 - 1e-6)) if lose and case == "PU" else np.full(len(u), not lose)
            on = np.abs(np.abs(u) - UY) > 0.001 / 60  # (at the drop itself, found to 1/64 of a step of 1 mm: both)
            assert np.abs(V).max() <= T.K * max(2 * UY + 0.001 / 60, 0.02 * (1 if lose else 2)) * (1 + 1e-6)
            assert np.abs(V)[on] == pytest.approx((T.K * np.abs(u) * np.where(whole, 2.0, 1.0))[on], rel=2e-3, abs=0.02)
            assert u[-1] == pytest.approx(0.02 if case == "PU" else -0.02, rel=1e-9)
        h = r.hinge_results("PB")[0]
        assert h["Strength"] == ("Lost" if lose else "Exceeded, carries")
        F = {q["Frame"]: q for q in r.hinge_results("PU")}
        assert abs(F["C1"]["Force"]) == pytest.approx(0.0 if lose else T.K * 0.02 * L, abs=0.2, rel=2e-3)


@pytest.mark.parametrize("target,n", [(t, n) for t in (0.02, -0.02, 0.0137, UY, -UY, 0.004) for n in (1, 2, 7, 10, 100)] + [(0.02, 1000)])
def test_any_number_of_steps_ends_at_the_target(target, n):
    """Not reached by whole steps of the loss; the loss at the target itself; none before it."""
    r = analyze(_pair(True, target=target, n=n), ["PU"])
    u, V = _curve(r)
    h = r.cases["PU"].history
    assert h["failed"] is None and h["asked"]["target"] == target and u[-1] == pytest.approx(target, rel=1e-9)
    if abs(abs(target) - UY) > 1e-9:
        assert abs(V[-1]) == pytest.approx(T.K * abs(target) * (1 if abs(target) > UY else 2), rel=2e-3)
    else:  # (at its strength: before the drop or after it, never above)
        assert T.K * UY * (1 - 1e-6) <= abs(V[-1]) <= 2 * T.K * UY * (1 + 1e-6)
    # what they carry together at the drop, found to 1/64 of a step - and what the one left carries at the end
    assert np.abs(V).max() <= T.K * max(2 * min(abs(target), UY) + abs(target) / n / 60, abs(target)) * (1 + 1e-6) or abs(target) < UY


def test_a_collapse_before_the_target_is_never_complete():
    where = []
    for n in (1, 10, 40):
        r = S._push(S.G._brittle(True, 0.75), 0.0, 500.0, target=0.6, n=n)
        got = {b: c for _a, b, c, _d in summary(r, "PU")}
        assert got["Result"] == "Stopped early" and got["Asked, UX of Z"] == 0.6 and got["Kind"] == "Collapse (physical)"
        where.append(got["Reached"])
    # (one step of 0.6 m said it had come to 0.6 m: it falls where 40 steps say, to 1/64 of its step)
    assert where == pytest.approx([where[2]] * 3, abs=0.6 / 60) and where[2] < 0.12


# ------------------------------------------------------------------ item 11: members turned round
def _arm(end, angle, reverse, props, load):
    m = Model("arm", "kN m")
    m.add_material("S", E=200e6, nu=0.3)
    m.add_frame_section(FrameSection.general("B", "S", A=0.02, I33=3e-4, I22=1e-4, J=1e-5))
    a = m.add_point(0, 0, 0, restraints=T.FIXED)
    b = m.add_point(*end)
    m.add_frame(*((b, a) if reverse else (a, b)), "B", name="F", angle=angle)
    m.frames["F"].auto_end_offsets = False
    for i, p in enumerate(props):
        m.add_hinge_property(p)
        m.frames["F"].hinges.append(FrameHingeAssignment(p.name, 1.0 if reverse else 0.0))
    m.add_load_pattern("P", "Other", 0.0)
    m.add_point_load(b, "P", force=tuple(load))
    return m, b


@pytest.mark.parametrize("dof", ["V2", "V3"])
@pytest.mark.parametrize("end", [(0, 0, 3.0), (3.0, 0, 0), (0, 3.0, 0), (1.8, 0, 2.4), (1.2, 1.6, math.sqrt(5.0))])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_shear_hinge_in_any_member(dof, end, reverse, sign):
    """Upright, level, sloping and skew, drawn either way, turned about its axis: loaded across it along its own 2 or 3 axis it
    is lost at 40 kN, and the supports take 40 kN in the direction of the load."""
    from structstudio.mesh.geometry import frame_axes
    e = np.array(end, float)
    ax = frame_axes(np.zeros(3), -e if reverse else e, 30.0) if not reverse else frame_axes(e, np.zeros(3), 30.0)
    d = sign * np.asarray(ax[1 if dof == "V2" else 2], float)
    p = HingeProperty("H", dof, [(0.0, 1.0)], force_sf=1.0, max_force=40.0, behavior="brittle", lose_at_max=True, acceptance=(0.5, 0.8, 1.0))
    m, b = _arm(end, 30.0, reverse, [p], d)
    m.add_nonlinear_static_case("PU", {"P": 39.99}, n_steps=4, geometric_nonlinearity="None")
    m.add_nonlinear_static_case("PV", {"P": 41.0}, n_steps=4, geometric_nonlinearity="None")
    r = analyze(m, ["PU", "PV"])
    h = r.hinge_results("PU")[0]
    assert r.cases["PU"].history["failed"] is None and h["State"] == "A to B" and h["Demand/Capacity"] == pytest.approx(39.99 / 40, rel=1e-6)
    got = np.sum([v[:3] for v in r.cases["PU"].reactions.values()], axis=0) / r.U.factor("force")
    assert got == pytest.approx(-39.99 * d, abs=1e-3)
    why = r.cases["PV"].history["failure"]
    assert "force controlled" in why["text"] and why["load_factor"] * 41.0 == pytest.approx(40.0, rel=2e-3)


@pytest.mark.parametrize("My,first", [(100.0, "bends"), (140.0, "shears")])
@pytest.mark.parametrize("reverse", [False, True])
def test_shear_and_bending_in_one_place(My, first, reverse):
    """3 m: 40 kN is 120 kN m.  The bending hinge yields first at 100, the shear is lost first at 140."""
    from structstudio.mesh.geometry import frame_axes
    ax = frame_axes(*((np.array([0, 0, 3.0]), np.zeros(3)) if reverse else (np.zeros(3), np.array([0, 0, 3.0]))), 0.0)
    v = HingeProperty("V", "V2", [(0.0, 1.0)], force_sf=1.0, max_force=40.0, behavior="brittle", lose_at_max=True, acceptance=(0.5, 0.8, 1.0))
    b = HingeProperty("M", "M3", [(0.0, My), (0.5, My)], drop_after_e=False)
    m, top = _arm((0, 0, 3.0), 0.0, reverse, [b, v], ax[1])
    dof = "UX" if abs(ax[1][0]) > 0.5 else "UY"
    m.add_nonlinear_static_case("PU", {"P": 1.0}, control="Displacement", monitored_point=top.name, monitored_dof=dof,
                                target_displacement=0.05 * float(np.sum(ax[1])), n_steps=50, geometric_nonlinearity="None")
    r = analyze(m, ["PU"])
    Vm = max(abs(q["BaseForce"]) for q in r.pushover_curve("PU"))
    rows = {x["DOF"] if "DOF" in x else x["Name"]: x for x in r.hinge_results("PU")}
    states = sorted(x["State"] for x in rows.values())
    if first == "bends":
        assert Vm == pytest.approx(100.0 / 3.0, rel=1e-6) and ">E" not in states and "B to C" in states
    else:
        assert Vm == pytest.approx(40.0, rel=1e-6) and ">E" in states and "B to C" not in states


# ------------------------------------------------------------------ item 14: the way back from beyond E
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_back_from_beyond_e(sign):
    """The moment gone back on the hinge's elastic stiffness (1000 x 6 EI / L), its rotation where it was left; the other way the
    same strength (isotropic).  Two rotations are told: the whole, and the plastic one - from point B on, as the curve is typed:
    the whole less B's own, M_B over that stiffness."""
    p = S._after_e("M3", S.CURVE)
    m = S.G._model(prop=p, dof="M3", geometric="None", target=0.5 * sign)
    m.load_cases["PU"].n_steps = 30
    base = m.load_cases["PU"]
    m.load_cases["PB"] = dataclasses.replace(base, name="PB", target_displacement=0.35 * sign, initial_case="PU", n_steps=60)
    r = analyze(m, ["PU", "PB"])
    h = r.hinge_results("PU")[0]
    I = m.frame_sections["WS"].I33
    kh = 1000.0 * 6.0 * 200e6 * I / 6.0
    assert h["State"] == ">E" and h["Deformation"] - h["PlasticDeformation"] == pytest.approx(np.sign(h["Force"]) * 100.0 / kh, rel=1e-6)
    M0 = abs(h["Force"])
    seen = []
    for j in range(len(r.pushover_curve("PB")) - 1):
        q = r.hinge_results("PB", j)[0]
        seen.append((q["Force"], q["PlasticDeformation"]))
    F, pl = np.array(seen).T
    s = np.sign(h["Force"])
    elastic = np.abs(F) < M0 * (1 - 1e-6)
    assert elastic.sum() > 5 and np.allclose(pl[elastic][:-1], h["PlasticDeformation"] + (F[elastic][:-1] - h["Force"]) / kh, rtol=1e-6)
    assert (F * s).min() == pytest.approx(-M0, rel=0.03)  # (yields the other way at what it had come to)


# ------------------------------------------------------------------ item 15: surfaces, tension, turned round
@pytest.mark.parametrize("symmetry", ["circular", "double"])
@pytest.mark.parametrize("reverse", [False, True])
def test_a_surface_in_tension_and_in_a_member_drawn_the_other_way(symmetry, reverse):
    """|P| / 2000 and the two moments, whatever the sign of P and the way the member is drawn; between its corners the circle
    is under by 0.38 % at most."""
    for ang, P in ((0.0, 500.0), (22.5, -500.0), (45.0, 1000.0), (47.5, -1000.0), (90.0, -500.0), (200.0, 500.0), (317.5, -500.0)):
        m = S.G._model(prop=S._typed(symmetry, (2000.0, 300.0, 400.0)), dof="M3", axial=P, geometric="None", target=3.0, reverse=reverse)
        f = m.frames["F"]
        f.angle = ang
        f.hinges = [FrameHingeAssignment("H", 1.0 if reverse else 0.0)]
        m.load_cases["PU"].n_steps = 30
        r = analyze(m, ["G", "PU"])
        h = r.hinge_results("PU")[0]
        a, b = abs(h["M2"]) / 300.0, abs(h["M3"]) / 400.0
        x = abs(h["P"]) / 2000.0 + (a + b if symmetry == "double" else math.hypot(a, b))
        assert abs(h["P"]) == pytest.approx(abs(P), rel=1e-6)
        assert (x == pytest.approx(1.0, rel=1e-6)) if symmetry == "double" else math.cos(math.radians(5.0)) - 2e-6 <= x <= 1 + 1e-6


def test_an_older_pushover_is_told_of_the_drops():
    """Schema 2.19: only the cases whose hinges drop."""
    import json
    for lose, told in ((True, True), (False, False)):
        d = json.loads(S.G._model(prop=S.G._brittle(lose, 1.0), dof="M3", axial=0.0, geometric="None", target=0.3).to_json())
        assert d["schema_version"] == "2.20" and Model.from_dict(json.loads(json.dumps(d))).older_hinges == []
        d["schema_version"] = "2.18"
        said = [x for x in Model.from_dict(d).older_hinges if "where it drops" in x]
        assert bool(said) == told and (not told or "PU" in said[0])
    m = S.G._model(prop=S._typed("double", (2000.0, 300.0, 400.0)), dof="M3", axial=100.0, geometric="None", target=0.3)
    m.hinge_properties["V2"] = HingeProperty("V2", "V2", [(0.0, 1.0)], force_sf=100.0)
    for beside in (False, True):
        if beside:
            m.assign_hinge("F", "V2", 0.0)
        d = json.loads(m.to_json())
        d["schema_version"] = "2.18"
        said = [x for x in Model.from_dict(d).older_hinges if "compression for tension" in x]
        assert bool(said) == beside and (not beside or said[0].endswith(": F"))


# ------------------------------------------------------------------ items 11, 15: with an interacting hinge; the surface drawn
@pytest.mark.parametrize("P", [-1000.0, 500.0])
@pytest.mark.parametrize("cap", [30.0, 200.0])
@pytest.mark.parametrize("reverse", [False, True])
def test_shear_beside_an_interacting_hinge(P, cap, reverse):
    """A column of 6 m under P: M3 gives way at 400 (1 - |P| / 2000), the shear at ``cap`` - whichever comes first, V is it."""
    m = S.G._model(prop=S._typed("double", (2000.0, 300.0, 400.0)), dof="M3", axial=P, geometric="None", target=1.0, reverse=reverse)
    f = m.frames["F"]
    f.angle = 0.0
    for sh in ("V2", "V3"):  # (the one the member's own axes have in the push's direction works)
        m.hinge_properties[sh] = HingeProperty(sh, sh, [(0.0, 1.0)], force_sf=1.0, max_force=cap, behavior="brittle", lose_at_max=True,
                                               acceptance=(0.5, 0.8, 1.0))
    at = 1.0 if reverse else 0.0
    f.hinges = [FrameHingeAssignment(n, at) for n in ("H", "V2", "V3")]
    m.load_cases["PU"].n_steps = 40
    r = analyze(m, ["G", "PU"])
    h = {x["DOF"]: x for x in r.hinge_results("PU")}
    i = next(k for k in h if k not in ("V2", "V3"))
    M = max(400.0 * (1 - abs(P) / 2000.0) / 6.0, 0.0)
    V = max(abs(q["BaseForce"]) for q in r.pushover_curve("PU"))
    assert V == pytest.approx(min(M, cap), rel=1e-6)
    lost = [k for k in ("V2", "V3") if h[k]["State"] == ">E"]
    if cap < M:
        assert len(lost) == 1 and h[i]["State"] == "A to B"
        got = {b: c for _a, b, c, _d in summary(r, "PU")}  # (held at its displacement it goes on, with no load: said so)
        assert got["Result"] == "Collapsed on the way" and got["No strength from"] < got["Reached"] == pytest.approx(got["Asked, UX of Z"])
        assert any("nothing carries the load" in w for w in r.cases["PU"].warnings)
    else:
        assert not lost and h[i]["State"] != "A to B" and not r.cases["PU"].history["failed"]


@pytest.mark.parametrize("symmetry", ["circular", "double"])
def test_the_surface_drawn_is_the_solvers(symmetry):
    """The corners of the solid in the 3D view lie on |P| / 2000 + the moments' share = 1, and what the solver reaches in a
    direction lies on one of the faces drawn, whatever the direction, also between the corners and over 0 / 360 degrees."""
    from structstudio.engine.nonlinear.hinge_place import member_surface, surface_sections
    p = S._typed(symmetry, (2000.0, 300.0, 400.0))
    m = S.G._model(prop=p, dof="M3", axial=500.0, geometric="None", target=3.0)
    s = member_surface(m, p, "F")
    faces = s.polygons()
    for v in np.concatenate(faces) / 1e3:
        a, b = abs(v[1]) / 300.0, abs(v[2]) / 400.0
        assert abs(v[0]) / 2000.0 + (a + b if symmetry == "double" else math.hypot(a, b)) == pytest.approx(1.0, abs=1e-9)
    planes = []
    for f in faces:
        n = np.cross(f[1] - f[0], f[2] - f[0])
        planes.append((n / (n @ f[0])))
    planes = np.array(planes)
    for ang in (0.0, 2.5, 47.0, 90.0, 133.0, 180.0, 269.9, 357.5, 360.0):
        m.frames["F"].angle = ang
        m.load_cases["PU"].n_steps = 30
        h = analyze(m, ["G", "PU"]).hinge_results("PU")[0]
        q = np.array([h["P"], h["M2"], h["M3"]]) * 1e3
        assert (planes @ q).max() == pytest.approx(1.0, abs=2e-6), ang  # (on a face, over none)
    for what, pts in surface_sections(m, p, "F", s).items():
        for x, y in pts:
            z = {"P-M3": (y, 0, x), "P-M2": (y, x, 0), "M2-M3": (0, x, y)}[what]
            assert (planes @ np.array(z, float)).max() == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("extra", [(), ("V2",), ("V2", "V3"), ("V2", "V3", "T"), ("T",)])
@pytest.mark.parametrize("P", [-1000.0, 250.0])
@pytest.mark.parametrize("ang", [0.0, 30.0, 120.0])
@pytest.mark.parametrize("reverse", [False, True])
def test_an_interacting_hinge_keeps_its_signs_beside_others(extra, P, ang, reverse):
    """2000 in compression, 500 in tension, M2 300 and M3 400: half of the moment is left at each P, with a shear or a torsion
    hinge at the same place or without.  (The signs of the interacting hinge's rows were read off by as many places as there
    were other hinges: with one the analysis broke off, with two compression was taken for tension without a word.)"""
    v = [[(-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.25, 0.0, 0.0)], [(-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.25, 0.0, 0.0)]]  # (tension +)
    p = S._typed("double", (2000.0, 300.0, 400.0))
    p.pm_user_surface = v
    m = S.G._model(prop=p, dof="M3", axial=-P, geometric="None", target=3.0, reverse=reverse)
    f = m.frames["F"]
    f.angle = ang
    for x in extra:
        m.hinge_properties[x] = HingeProperty(x, x, [(0.0, 1.0), (0.5, 1.0)], force_sf=5000.0, deformation_sf=1.0)
    f.hinges = [FrameHingeAssignment(n, 1.0 if reverse else 0.0) for n in ("H", *extra)]
    m.load_cases["PU"].n_steps = 30
    r = analyze(m, ["G", "PU"])
    h = next(x for x in r.hinge_results("PU") if x["Hinge"] == "H")
    c, s = abs(math.cos(math.radians(ang))), abs(math.sin(math.radians(ang)))
    V = max(abs(q["BaseForce"]) for q in r.pushover_curve("PU"))
    ref = [0.5 / (c / a + s / b) for a, b in ((400.0, 300.0), (300.0, 400.0))]  # (the push along the member's 2 or 3 axis at 0)
    assert 6.0 * V in (pytest.approx(ref[0], rel=1e-6), pytest.approx(ref[1], rel=1e-6))
    assert h["P"] == pytest.approx(P, rel=1e-6) and h["State"] != "A to B"
    assert abs(h["M2"]) / 300.0 + abs(h["M3"]) / 400.0 == pytest.approx(0.5, rel=1e-6)


@pytest.mark.parametrize("dof,P,neg", [("P-M3", 0.0, False), ("P-M3", 300.0, False), ("P-M3", -300.0, False), ("M3", 300.0, True)])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_back_from_beyond_e_with_an_axial_force(dof, P, neg, sign):
    """The way back is the member's own elastic line (3 EI / L^3 with its shear and the hinge before it yields - the slope the push
    began with), and the other side gives way at what its own curve has come to."""
    pts_n = [(0.0, 60.0), (0.006, 61.0), (0.012, 62.0), (0.020, 64.0)] if neg else None
    m = S.G._model(prop=S._after_e(dof, S.CURVE, pts_n), dof="M3", axial=P, geometric="None", target=0.5 * sign)
    m.frames["F"].hinge_no_drop = False
    m.load_cases["PU"].n_steps = 25
    m.load_cases["PB"] = dataclasses.replace(m.load_cases["PU"], name="PB", target_displacement=0.33 * sign, initial_case="PU", n_steps=85)
    g = ["G"] if P else []
    r = analyze(m, g + ["PU", "PB"])
    (u, V), (ub, Vb) = _curve(r), _curve(r, "PB")
    ub, Vb = ub[1:], Vb[1:]  # (the curve's own first point is the origin)
    m2 = S.G._model(prop=S._after_e(dof, S.CURVE, pts_n), dof="M3", axial=P, geometric="None", target=1e-3)
    m2.load_cases["PU"].n_steps = 1
    a, b = _curve(analyze(m2, g + ["PU"]))
    k0 = b[-1] / a[-1]
    h = r.hinge_results("PU")[0]
    assert h["State"] == ">E"
    top = abs(V[-1])
    back = np.abs(Vb) < top * (1 - 1e-6)
    turned = np.sign(Vb) != np.sign(V[-1])
    low = back & (np.abs(Vb) < 0.5 * top)
    assert low.sum() >= 5
    assert np.diff(Vb[low]) / np.diff(ub[low]) == pytest.approx(k0, rel=1e-6)  # (one line through zero)
    end = abs(Vb[-1])
    assert turned[-1]
    if neg:  # (a hinge of one component: the largest rotation reached, on either side, on the curve of the side it goes to)
        q = 0.020 + (abs(h["Force"]) - (110.0 if h["Force"] > 0 else 64.0)) / (500.0 if h["Force"] > 0 else 250.0)
        want = 64.0 + 250.0 * (q - 0.020) if h["Force"] > 0 else 110.0 + 500.0 * (q - 0.020)
    else:  # (an interacting one: by its plastic work - what the way back turns the hinge after its elastic part)
        turned_by = ((abs(u[-1] - ub[-1]) - (top + end) / k0) / 6.0)
        want = 6.0 * top + 500.0 * turned_by * 100.0 / (100.0 - abs(P) / 1e3)
    assert 6.0 * end == pytest.approx(want, rel=2e-5)
