"""24 Dec 2026 (Codex's Windows retest, E4): a concrete cantilever, 20 t on 6 m, shaken by 1.2 sin(2 pi t) m/s2 for 4 s, no damping.

The program's loops against the same column written out here: one mass, the member's 3 E I / L3 in series with its hinge, by
central differences at 0.4 ms - with elastic-plastic loops, with Clough's (unloading at K0, reloading to the largest rotation
the other way) and with Takeda's for columns (unloading at K0 / sqrt mu)."""
import math

import numpy as np
import pytest

from structstudio import analyze
from structstudio.model.loads import TimeHistoryFunction
from structstudio.model.nonlinear import FrameHingeAssignment as At, HingeProperty, TimeHistoryLoad
from test_fiber_with_hinges_20261224 import column
from test_hinge_defaults_fit_20261224 import MY, _hinge, _path

L, M = 6.0, 20.0
K = 3 * 25e6 * 0.4 ** 4 / 12 / L ** 3
C, HARD, STRONG = 0.031836, 1.1, 182.35  # (rad; M at C / My; My, kN m)


def envelope(d):
    Fy = STRONG / L
    if d <= Fy / K:
        return K * d
    kp = (HARD - 1.0) * Fy / (C * L)
    return min(Fy + K * kp / (K + kp) * (d - Fy / K), HARD * Fy)


class Peaks:
    """Reloading to the largest movement the other way; unloading at K mu^-alpha."""

    def __init__(self, alpha):
        self.alpha, self.dy = alpha, STRONG / L / K
        self.top, self.ku = {1: self.dy, -1: self.dy}, {1: K, -1: K}
        self.d = self.F = 0.0
        self.last = 0

    def go(self, d):
        if d == self.d:
            return self.F
        g = 1 if d > self.d else -1
        x, F, X = g * self.d, g * self.F, g * d
        if F < 0.0:  # (unloading from the other side)
            k = self.ku[-g]
            x0 = x - F / k
            if X <= x0:
                F, x = F + k * (X - x), X
            else:
                x, F = x0, 0.0
        if X > x:
            m = self.top[g]
            if X < m:
                F += (envelope(m) - F) / (m - x) * (X - x)
            else:
                F, self.top[g] = envelope(X), X
        self.d, self.F = d, g * F
        self.ku[g] = K * max(self.top[g] / self.dy, 1.0) ** -self.alpha
        return self.F


class Plastic:
    def __init__(self):
        self.p = self.w = 0.0

    def go(self, d):
        t, Fy = K * (d - self.p), STRONG / L
        cap = Fy * (1.0 + (HARD - 1.0) * min(self.w / (C * L), 1.0))
        if abs(t) > cap:
            kp = (HARD - 1.0) * Fy / (C * L) if self.w < C * L else 0.0
            dp = (abs(t) - cap) / (K + kp)
            self.w, self.p = self.w + dp, self.p + math.copysign(dp, t)
            t = K * (d - self.p)
        return t


def shaken(law, dt=4e-4, T=4.0):
    """(largest movement m, work of the hinge kJ)."""
    um = u = F = Wh = top = rp0 = 0.0
    for i in range(round(T / dt) + 1):
        F0, F = F, law.go(u)
        rp = u - F / K
        Wh += 0.5 * (F + F0) * (rp - rp0)
        rp0, top = rp, max(top, abs(u))
        um, u = u, 2 * u - um + dt * dt * (-1.2 * math.sin(2 * math.pi * i * dt) - F / M)
    return top, Wh


def studio(prop, dt=0.005, **inputs):
    m = column(None, P=0.0)
    m.hinge_properties[prop.name] = prop
    m.frames["F"].hinges = [At(prop.name, 0.0, inputs=inputs)]
    m.points["Z"].mass = (M, M, 0.0)
    n = round(4.0 / dt)
    t = np.arange(n + 1) * dt
    m.functions["GM"] = TimeHistoryFunction("GM", t.tolist(), (1.2 * np.sin(2 * np.pi * t)).tolist())
    m.add_time_history_case("TH", [TimeHistoryLoad("Acceleration", "UX", "GM", 1.0)], method="DirectIntegration", n_steps=n, dt=dt,
                            damping="None", geometric_nonlinearity="None", monitor_points=["Z"])
    r = analyze(m, ["TH"])
    assert r.cases["TH"].history.get("failed") is None
    u = np.asarray(r.time_history("TH", "Z", "UX")[1])
    F = -M * np.asarray(r.time_history("TH", "Z", "UX", "absolute_acceleration")[1])
    assert len(u) >= n and np.isfinite(u).all()
    assert r.cases["TH"].history["energy_balance"]["relative_error"] < 1e-3
    return float(np.abs(u).max()), float(np.trapezoid(F, u - F / K)), r


def alone(rule):
    return HingeProperty("A", "M3", [(0.0, 1.0), (C, HARD), (0.06, HARD)], force_sf=STRONG, hysteresis=rule, acceptance=(0.005, 0.01, 0.02))


def recommended(loops):
    from structstudio.design.hinge_limits import recommended_kinds
    p = recommended_kinds()[("Column", False, False)][0]
    p.par = {"loops": "takeda"} if loops else {}
    return p


GIVEN = dict(P=0.0, NUD=0.0, rho_t=0.002120575, ratio=0.5)


def test_takeda_hinge_against_its_own_loops():
    """Unloading at K0: Clough's.  Three time steps, nearer each time or already there."""
    top, W = shaken(Peaks(0.0))
    off = []
    for dt in (0.01, 0.005, 0.0025):
        a, b, _r = studio(alone("Takeda"), dt)
        off.append(abs(a / top - 1.0))
        assert a == pytest.approx(top, rel=1e-2) and b == pytest.approx(W, rel=2e-2)
    assert off[-1] < 3e-3


def test_isotropic_interacting_hinge_against_elastic_plastic_loops():
    top, W = shaken(Plastic())
    a, b, _r = studio(recommended(False), **GIVEN)
    assert b == pytest.approx(W, rel=0.03)  # (the hinge hardens with its largest rotation, the law here with the sum of them)


def test_the_recommended_column_is_on_the_safe_side_of_takedas():
    """Its loops take Takeda's energy at a steady amplitude; in the smaller cycles after a large one, below its strength, none -
    less than Takeda's in all: it moves further, by under a tenth.  Loops of a metal take more than twice as much."""
    top, W = shaken(Peaks(0.5))
    a, b, _r = studio(recommended(True), **GIVEN)
    c, d, _r = studio(recommended(False), **GIVEN)
    assert top < a < 1.10 * top and 0.5 * W < b < W
    assert c < top and d > 2.0 * W


def test_strengths_are_taken_once():
    """Expected strengths of ASCE 41-17 Table 10-1, 1.5 f'c and 1.25 fy, in the section's own: Po = 0.85 f'c (Ag - As) + fy As, and
    the moment at no axial force by the bars' strains and ACI 318's stress block, written out here."""
    from structstudio.engine.nonlinear.hinge_place import generated
    from structstudio.engine.solvers import Engine
    from structstudio.mesh.mesher import build_analysis_model
    As = 8 * math.pi * 0.02 ** 2 / 4
    x = np.array([-0.141, -0.141, -0.141, 0.0, 0.0, 0.141, 0.141, 0.141])  # (cover 40, tie 9, half a bar 10)
    got = {}
    for name, kc, ks in (("expected", 1.5, 1.25), ("specified", 1.0, 1.0)):
        p = recommended(True)
        p.table = dict(p.table, inputs={"strength": name})
        m = column(None, P=0.0)
        m.hinge_properties[p.name] = p
        m.frames["F"].hinges = [At(p.name, 0.0, inputs=GIVEN)]
        am = build_analysis_model(m)
        e = Engine(m, am)
        from structstudio.engine.nonlinear.builder import NonlinearBuilder
        ch = next(c for q in NonlinearBuilder(m, am, e.asm).frames().values() for c in getattr(q, "chinges", ()))
        fc, fy = kc * 28e3, ks * 400e3
        b1 = min(max(0.85 - 0.05 * (fc / 1e3 - 28.0) / 7.0, 0.65), 0.85)

        def at(c):
            """(P, M) with the edge at 0.003 and the neutral axis c from it."""
            a = min(b1 * c, 0.4)
            s = np.clip(200e6 * 0.003 * (c - (0.2 - x)) / c, -fy, fy)
            s = np.where(0.2 - x < a, s - 0.85 * fc, s)
            Fc = 0.85 * fc * a * 0.4
            return Fc + (s * As / 8).sum(), Fc * (0.2 - a / 2) + (s * x * As / 8).sum()
        lo, hi = 0.01, 0.4
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if at(mid)[0] < 0 else (lo, mid)
        want = at(lo)[1]
        q = 1e3 / ch.share(np.array([0.0 if d != "M3" else 1e3 for d in ch.dims]))  # (N m at the surface)
        assert q / 1e3 == pytest.approx(want, rel=0.01), name
        got[name] = q
        top = max(1.0 / ch.share(np.array([s if d == "P" else 0.0 for d in ch.dims])) for s in (1.0, -1.0))
        assert top / 1e3 == pytest.approx(0.85 * fc * (0.16 - As) + fy * As, rel=1e-3), name
    assert 1.2 < got["expected"] / got["specified"] < 1.3  # (little axial force: the bars' 1.25)


def test_cycles_that_grow_and_shrink_and_stay_off_centre():
    """A hinge turned by hand: below its strength no work is lost; every loop gives back no more than it took; small loops within
    large ones, off centre, unloaded in part."""
    dy = MY / 1e11
    cycles = [0.5 * dy, 0.004, 0.008, 0.016, 0.032, 0.016, 0.008, 0.004]
    path = [np.zeros(1)]
    for a in cycles:
        path += [np.linspace(0, a, 60), np.linspace(a, -a, 120), np.linspace(-a, 0, 60)]
    path += [np.linspace(0, 0.030, 60), np.linspace(0.030, 0.024, 40), np.linspace(0.024, 0.031, 40), np.linspace(0.031, 0.010, 80)]
    x = np.concatenate(path)
    for on in (True, False):
        for axis in (1, 2):
            q = _path(_hinge(on), x, axis)
            W = np.concatenate([[0.0], np.cumsum(0.5 * (q[1:] + q[:-1]) * np.diff(x))])
            assert np.abs(q).max() <= MY * (1 + 1e-9) and W.min() >= -1e-6 * W.max()
            assert abs(W[240]) < 1e-9 * MY  # (half its yield: nothing)
            ends = [1 + 240 * k for k in range(1, len(cycles) + 1)]
            up = [W[ends[k]] for k in range(5)]
            assert all(b > a for a, b in zip(up, up[1:]))


@pytest.mark.parametrize("on", (True, False))
def test_no_work_from_nothing_whatever_the_path(on):
    """P, M2 and M3 deformations at random, forth and back: the work done on the hinge less what its elastic part holds is never
    under nothing, and its forces are on or within its surface."""
    rng = np.random.default_rng(24)
    h = _hinge(on)
    x, q, W = np.zeros(3), np.zeros(3), 0.0
    for _ in range(40):
        to = rng.uniform(-1, 1, 3) * np.array([2e-6, 0.03, 0.03])
        for s in np.linspace(0, 1, 41)[1:]:
            xn = x + (to - x) * (1.0 / round((1 - s) * 40 + 1))
            qn, _K = h.set_trial(xn)
            h.commit()
            W += 0.5 * float((q + qn) @ (xn - x))
            x, q = xn, np.array(qn)
            assert W >= -1e-6 * MY and h.share(q) <= 1.0 + 1e-9
            held = 0.5 * float(q @ (q / h.C["kd"]))
            assert W - held >= -1e-3 * MY
    assert W > 0.0


def test_a_trial_thrown_away_leaves_nothing():
    x = np.concatenate([np.linspace(0, 0.02, 30), np.linspace(0.02, -0.02, 60), np.linspace(-0.02, 0.01, 40)])
    a, b = _hinge(True), _hinge(True)
    want, got = _path(a, x), []
    for v in x:
        for wild in (0.045, -0.03):
            b.set_trial(np.array([1e-6, wild, -wild]))
            b.revert()
        q, _K = b.set_trial(np.array([0.0, 0.0, v]))
        b.commit()
        got.append(q[2])
    assert np.abs(want - np.array(got)).max() <= 1e-12 * MY  # (round-off: the surface's planes are tried in another order)
