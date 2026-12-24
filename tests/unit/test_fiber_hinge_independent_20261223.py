"""23 Dec 2026 (Codex P0-04, P1-01): a fiber hinge anywhere on its member has its whole length and the member its shear deformation -
against a section analysis of its own (strain compatibility, the material curves written out here) and statics; a push ends at
its target."""
import dataclasses
import functools
import math

import numpy as np
import pytest
from scipy.optimize import brentq

from structstudio import analyze
from structstudio.engine.nonlinear import analysis as NA
from structstudio.engine.nonlinear import fiber_fill as FF
from structstudio.engine.nonlinear import sections as S
from structstudio.model.nonlinear import FrameHingeAssignment, HingeProperty, NonlinearMaterial, NonlinearStaticCase
from test_fiber_hinge_length_20261222 import EC, ES, FC, FY, _column

BAR = math.pi * 0.02 ** 2 / 4
E0, EU = 2 * FC / EC, 0.005


# ------------------------------------------------------------------ the section, on its own (compression +)
def _concrete(e):
    return np.where(e <= 0, 0.0, np.where(e <= E0, FC * (2 * e / E0 - (e / E0) ** 2),
                                         np.maximum(FC * (1 - 0.8 * (e - E0) / (EU - E0)), 0.2 * FC)))


def _steel(e, R=18.0, b=0.01):
    x = e * ES / FY  # (Menegotto-Pinto, first loading)
    return FY * (b * x + (1 - b) * x / (1 + np.abs(x) ** R) ** (1 / R))


class Section:
    """b x h of concrete in n x n fibers less the bars' area, 3 + 2 + 3 bars as the member has them."""

    def __init__(self, P, n=24, b=0.4, h=0.4):
        self.P, y = P, (np.arange(n) + 0.5) / n * h - h / 2
        self.y, self.a = np.repeat(y, n), (b * h - 8 * BAR) / n ** 2
        c = h / 2 - 0.04 - 0.009 - 0.010
        corner = c - (1 - math.sqrt(0.5)) * 0.008  # (a corner bar sits in the tie's bend, 18 mm inside against 10 of the bar)
        self.bars = np.array([-corner, -corner, -c, 0.0, 0.0, c, corner, corner])

        # the axial force first: a fiber that then shortens less gives way elastically from there, not down the curve
        self.ep = max(brentq(lambda e: _concrete(np.full(n * n, e)).sum() * self.a + 8 * BAR * _steel(np.array(e)) - P, -0.05, E0), 0.0)

    def forces(self, e0, k):
        e = e0 + k * self.y
        c = np.where(e < self.ep, np.maximum(_concrete(np.array(self.ep)) - 2 * FC / E0 * (self.ep - e), 0.0), _concrete(e)) * self.a
        s = _steel(e0 + k * self.bars) * BAR
        return c.sum() + s.sum(), c @ self.y + s @ self.bars

    def moment(self, k):
        g = np.linspace(-0.05, 0.05, 401)  # (the least shortened state that carries P)
        f = np.array([self.forces(e, k)[0] - self.P for e in g])
        i = int(np.argmax(f > 0))
        if i == 0:
            return math.nan
        e = brentq(lambda e: self.forces(e, k)[0] - self.P, g[i - 1], g[i], xtol=1e-15)
        return self.forces(e, k)[1]


@functools.lru_cache(maxsize=None)
def _moments(P, kmax, n):
    """(curvatures, moments) of the section under P: the same for every length and place of the hinge."""
    k = np.linspace(0.0, 1.0, n + 1)[1:] ** 2 * kmax
    s = Section(P)
    return k, np.array([s.moment(x) for x in k])


def _curve(section, lp, place=0.0, length=6.0, b=0.4, h=0.4, kmax=0.3, n=1500):
    """(u, V) of the cantilever: elastic but for the length lp at the hinge, whose curvature is the fibers', and with shear."""
    arm, EI, GA = length * (1 - place), EC * b * h ** 3 / 12, EC / 2.4 * b * h / 1.2
    k, M = _moments(section.P, kmax, n)
    V = M / arm
    u = V * (length ** 3 / 3 / EI + length / GA - lp * arm ** 2 / EI) + k * lp * arm
    up = np.concatenate([[True], np.diff(u) > 0])
    return np.concatenate([[0.0], u[up]]), np.concatenate([[0.0], V[up]])


def _model(P=400.0, lp=0.1, place=0.0, length=6.0, target=0.06, n=60, typed=False, cells=24, **k):
    m = _column(P=P, target=target, rel=lp, **k)
    m.points["Z"].z = length
    m.frames["F"].hinges = [FrameHingeAssignment("H", place)]
    m.load_cases["PU"].n_steps = n
    if typed:
        h = m.hinge_properties["H"]
        h.fiber_from_member, h.fibers = False, FF.fibers_of_member(m, "F", cells)
    return m


def _push(m):
    r = analyze(m, ["G", "PU"])
    c = r.pushover_curve("PU")
    return r, np.array([q["Displacement"] for q in c]), np.array([q["BaseForce"] for q in c])


# ------------------------------------------------------------------ P0-04
@pytest.mark.parametrize("typed", [False, True])
@pytest.mark.parametrize("place", [0.0, 0.02, 0.05, 0.3])
@pytest.mark.parametrize("lp,length,target", [(0.1, 6.0, 0.06), (0.3, 6.0, 0.06), (0.1, 2.5, 0.012), (0.24, 2.5, 0.012), (0.6, 2.5, 0.012)])
def test_a_fiber_hinge_has_its_length_wherever_it_is(place, lp, length, target, typed):
    """The hinge off the end by 0.02 L was put on the piece of 0.12 m that made and cut to 4 % of its length: 21.7 kN at 30 mm
    where 16.5 is right, and a sudden fall at 55 mm.  Long ones on short members were shortened too."""
    m = _model(lp=lp, place=place, length=length, target=target, typed=typed)
    r, u, V = _push(m)
    ru, rv = _curve(Section(400.0), lp * length, place, length)
    for x in np.array([0.1, 0.25, 0.5, 0.75, 1.0]) * target:
        assert np.interp(x, u, V) == pytest.approx(np.interp(x, ru, rv), rel=6e-3), x
    assert not any("fiber hinge" in w and "long" in w for w in r.am.warnings)
    assert r.hinge_results("PU")[0]["Hinge"] == "H"


def test_a_piece_shorter_than_the_hinge_is_said_with_the_lengths():
    # (24 Dec 2026, Codex P0-02: the run stops; before, the hinge was cut to the piece with "do not use the result")
    from structstudio.model import ModelError
    with pytest.raises(ModelError, match="its fiber hinges are 3 m long and the piece they are on 2.5 m"):
        _push(_model(lp=1.2, length=2.5, target=0.012))


@pytest.mark.parametrize("depth", [0.3, 0.5, 0.8])
def test_the_elastic_member_is_the_linear_ones(depth):
    """Both ends held against turning, 3 m high: the shear deformation counts (10 % at 0.5 m).  Its hinge at a place without
    moment (the middle) adds nothing: the linear analysis's stiffness."""
    m = _model(P=0.0, place=0.5, lp=0.05, length=3.0, target=1e-5, n=2, b=depth, h=depth)
    m.points["Z"].restraints = [False, False, False, True, True, True]
    m.add_linear_static_case("LIN", {"LAT": 100.0})
    r = analyze(m)
    c = r.pushover_curve("PU")[-1]
    assert c["BaseForce"] / c["Displacement"] == pytest.approx(100.0 / r.joint_displacement("Z", "LIN")[0], rel=2e-3)
    phi = 12 * EC * depth ** 4 / 12 / (EC / 2.4 * depth ** 2 / 1.2 * 9.0)
    assert c["BaseForce"] / c["Displacement"] == pytest.approx(12 * EC * depth ** 4 / 12 / 27.0 / (1 + phi), rel=5e-3)


@pytest.mark.parametrize("lpi,lpj", [(0.6, 0.0), (0.5, 0.5), (0.0, 0.4)])
def test_the_two_rules_for_the_hinges_length_are_one(lpi, lpj):
    """Where the plastic hinge integration of Scott and Fenves has room (4 lp in all), the rule for longer ones is the same."""
    EI, EIh = 1000.0, 300.0

    def flex(bi):
        x, w = np.asarray(bi.xi), np.asarray(bi.w) * 6.0
        e = np.full(len(x), EI)
        e[0] = e[-1] = EIh
        b = np.array([x - 1, x])
        return (b * w / e) @ b.T
    assert flex(S.hinge_ends(lpi, lpj, 6.0)) == pytest.approx(flex(S.hinge_radau(lpi, lpj, 6.0)), rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("n", [12, 24, 48, 96])
def test_the_fibers_make_the_section(n):
    """Area, centroid and moments of inertia of the fibers against the section's; the moment against 96 x 96."""
    m = _model()
    f = FF.fibers_of_member(m, "F", n)
    y, z, a = (np.array([r[k] for r in f], float) for k in range(3))
    steel = np.array([r[3] == "SD40" for r in f])
    assert a.sum() == pytest.approx(0.16, rel=1e-12) and a[steel].sum() == pytest.approx(8 * BAR, rel=1e-3)
    assert abs(a @ y) < 1e-12 and abs(a @ z) < 1e-12
    I = (0.16 - 8 * BAR) * 0.4 ** 2 / 12 * (1 - 1 / n ** 2) + BAR * (4 * 0.13865685 ** 2 + 2 * 0.141 ** 2)
    assert a @ y ** 2 == pytest.approx(I, rel=1e-4) and a @ z ** 2 == pytest.approx(I, rel=1e-4)
    k = 0.02
    assert Section(400.0, n).moment(k) == pytest.approx(Section(400.0, 96).moment(k), rel=0.012 if n == 12 else 0.004)


def _section(m, n=24):
    from structstudio.engine.nonlinear.builder import NonlinearBuilder
    from structstudio.engine.solvers import Engine
    from structstudio.mesh.mesher import build_analysis_model
    am = build_analysis_model(m)
    b = NonlinearBuilder(m, am, Engine(m, am).asm)
    return b.member_fiber_section(m.frames["F"], b.asm.frames[0], n)


def test_axial_force_alone_and_the_elastic_stiffnesses():
    """Uniform strain e: 0.85-free f'c by the parabola on the net concrete plus the bars; at rest EA, EI of both materials."""
    s = _section(_model())
    K = s.initial_stiffness()
    Ac, As = 0.16 - 8 * BAR, 8 * BAR
    Ib = BAR * (4 * 0.13865685 ** 2 + 2 * 0.141 ** 2)
    Ic = Ac * 0.4 ** 2 / 12 * (1 - 1 / 24 ** 2)
    assert K[0, 0] == pytest.approx((EC * Ac + ES * As) * 1e3, rel=1e-3)
    assert K[1, 1] == pytest.approx((EC * Ic + ES * Ib) * 1e3, rel=1e-3) and K[2, 2] == pytest.approx(K[1, 1], rel=1e-9)
    for e in (0.0005, 0.001, 0.0015, E0, 0.004):
        q, _k = s.set_trial(np.array([-e, 0.0, 0.0, 0.0]))
        assert -q[0] / 1e3 == pytest.approx(float(_concrete(np.array(e))) * Ac + float(_steel(np.array(e))) * As, rel=1e-3)
        assert abs(q[1]) + abs(q[2]) < 1e-6 * abs(q[0])


@pytest.mark.parametrize("P", [0.0, 400.0, 1200.0, 2400.0, -300.0])
def test_moment_and_curvature_at_each_axial_force(P):
    s, ref = _section(_model()), Section(P)
    e = 0.0
    for k in np.linspace(0.0, 0.05 if P < 1000 else 0.012, 26):  # (the axial force first)
        for _ in range(200):
            q, K = s.set_trial(np.array([e, k, 0.0, 0.0]))
            d = (q[0] + P * 1e3) / K[0, 0]
            e -= d
            if abs(d) < 1e-14:
                break
        s.commit()
        assert k == 0 or abs(q[1]) / 1e3 == pytest.approx(ref.moment(k), rel=6e-3), k


def test_there_and_back_with_steel_fibers():
    """A bar 40 x 200 mm in 40 strips, its steel elastic and then 2 % of E, both ways (kinematic): pushed to +60, -60 and +90 mm;
    each strip's stress followed here strip by strip."""
    m = _column(P=0.0, target=0.06, b=0.04, h=0.2)
    m.add_material("ST", E=ES, nu=0.3)
    m.frame_sections["C"].material = "ST"
    m.add_nonlinear_material(NonlinearMaterial("BIL", "Steel01", {"Fy": 300e3, "E0": ES, "b": 0.02}))
    h, y = m.hinge_properties["H"], (np.arange(40) + 0.5) / 40 * 0.2 - 0.1
    h.fiber_from_member, h.fibers = False, [[v, w, 0.04 * 0.005 / 2, "BIL"] for v in y for w in (-0.01, 0.01)]
    m.load_cases["PU"].initial_case = ""
    for name, first, u in (("P2", "PU", -0.06), ("P3", "P2", 0.09)):
        m.load_cases[name] = dataclasses.replace(m.load_cases["PU"], name=name, initial_case=first, target_displacement=u)
    r = analyze(m, ["PU", "P2", "P3"])
    EI, GA, lp, L = ES * 0.04 * 0.2 ** 3 / 12, ES / 2.6 * m.frame_sections["C"].As2, 0.6, 6.0
    sig, eps, H, a = np.zeros(40), np.zeros(40), 0.02 * ES, 0.04 * 0.005

    def take(e):  # (elastic trial, held between the two lines a full yield apart)
        t = sig + ES * (e - eps)
        return np.clip(t, H * e - (1 - 0.02) * 300e3, H * e + (1 - 0.02) * 300e3)
    k, way = 0.0, 1.0
    V0 = u = 0.0
    for case, stop in (("PU", 0.06), ("P2", -0.06), ("P3", 0.09)):
        us, vs = [u], [V0]
        while True:
            k += way * 2e-4
            sig = take(k * y)
            eps = k * y
            V = float(sig @ y) * a / L
            u = V * (L ** 3 / 3 / EI + L / GA - lp * L ** 2 / EI) + k * lp * L
            us.append(u)
            vs.append(V)
            if way * (u - stop) >= 0:
                break
        way = -way
        c = r.pushover_curve(case)[1:]
        got_u = np.array([q["Displacement"] for q in c])
        got_v = np.array([q["BaseForce"] for q in c]) + (V0 if abs(c[0]["BaseForce"] - vs[0]) > 0.5 * abs(vs[0]) else 0.0)
        o = np.argsort(us)
        want = np.interp(got_u, np.array(us)[o], np.array(vs)[o])
        assert got_v == pytest.approx(want, abs=0.01 * np.abs(want).max()), case
        V0 = vs[-1]


# ------------------------------------------------------------------ P1-01
@pytest.mark.parametrize("way", [1.0, -1.0])
@pytest.mark.parametrize("target", [0.001, 0.01, 0.06, 0.1, 0.2])
@pytest.mark.parametrize("n", [10, 60, 120])
def test_a_push_ends_at_its_target(target, n, way):
    """Yielding, then crushing: every step where it was asked, the last at the target."""
    r, u, _V = _push(_model(target=way * target, n=n))
    h = r.cases["PU"].history
    assert h["failed"] is None and u[-1] == pytest.approx(way * target, rel=1e-9)
    assert len(u) == n + 1 and u == pytest.approx(np.linspace(0.0, way * target, n + 1), abs=1e-9 * target)


@pytest.mark.parametrize("target", [0.3, -0.3])
def test_followed_by_arc_length_it_still_ends_there(target, monkeypatch):
    """Where displacement control finds no balance (a snap-back) the path is followed by arc length: each such step ended up to
    its own length past where it was asked, every later one too (Codex: 60.57 for 60 mm; before: 56.62 for 56.1).  All steps
    that way here, on a yielding column whose balance is known: the same states as by displacement control."""
    from test_hinge_place_exact_20261222 import _model as steel
    p = HingeProperty("H", "M3", [(0.0, 100.0), (0.006, 103.0), (0.012, 106.0), (0.020, 110.0)], drop_after_e=False, hysteresis="Isotropic")

    def push():
        m = steel(prop=p, dof="M3", geometric="None", target=target)
        m.load_cases["PU"].n_steps = 25
        c = analyze(m, ["PU"]).pushover_curve("PU")
        return np.array([q["Displacement"] for q in c]), np.array([q["BaseForce"] for q in c])
    u, V = push()
    calls = []

    def by_arc(self, c, du):
        calls.append(1)
        return self._arc_until(c, float(c @ self.dom.u) + du, self.dom.u.copy())
    monkeypatch.setattr(NA.StaticAnalysis, "disp_step", by_arc)
    ua, Va = push()
    assert len(calls) == 25 and ua[-1] == pytest.approx(target, rel=1e-8) and np.abs(ua).max() <= abs(target) * (1 + 1e-8)
    at = [int(np.argmin(np.abs(ua - x))) for x in u]
    assert ua[at] == pytest.approx(u, abs=1e-8) and Va[at] == pytest.approx(V, abs=1e-4 * np.abs(V).max())
