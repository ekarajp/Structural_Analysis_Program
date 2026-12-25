"""(25 Dec 2026, Codex P3-01 / A3) The peak of a frame whose hinges lose strength does not hang on the number of steps by more than
the share of the drop (analysis.DROP_NEAR) a hinge may be past it when it is told.

The answer of its own is worked out here without the solver: beams of E I and E A with rotational springs at their ends, from
one event to the next.  Each stretch being linear, an event is found by a division."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "unit"))
from structstudio import analyze  # noqa: E402
from structstudio.engine.nonlinear import analysis as A  # noqa: E402
from test_hinge_events_20261224 import _frame  # noqa: E402


def own(m, stiffer=1.0):
    """(u, V at the instant the first hinge reaches C; the order of yields): event to event."""
    names = list(m.points)
    E = next(iter(m.materials.values())).E
    el = []
    for f in m.frames.values():
        s, h = m.frame_sections[f.section], m.hinge_properties[f.hinges[0].property]
        el.append((f, s, h))
    nd = {n: 3 * i for i, n in enumerate(names)}
    free = [nd[n] + k for n in names for k in range(3) if not m.points[n].restraints[0]]
    F = np.zeros(3 * len(names))
    for n, (fx, fz) in LOADS(m).items():
        F[nd[n]] += fx
        F[nd[n] + 1] += fz
    My = np.array([[h.force_sf] * 2 for _f, _s, h in el])
    kh = np.array([[(h.points[1][1] - h.points[0][1]) * h.force_sf / h.points[1][0]] * 2 for _f, _s, h in el])
    C = np.array([[h.points[1][0]] * 2 for _f, _s, h in el])
    # (a hinge before it yields: rigid_factor x 6 E I / L of its member, as the program's documentation has it)
    k0 = np.array([[stiffer * h.rigid_factor * 6.0 * E * s.I33 / _length(m, f)] * 2 for f, s, h in el])
    on = np.zeros(My.shape, bool)
    M, tp, u = np.zeros(My.shape), np.zeros(My.shape), np.zeros(3 * len(names))
    lam, order = 0.0, []

    def rates():
        K, keep = np.zeros((len(u), len(u))), []
        for i, (f, s, _h) in enumerate(el):
            a, b = m.points[f.point_i], m.points[f.point_j]
            dx, dz = b.x - a.x, b.z - a.z
            L = np.hypot(dx, dz)
            c, sn = dx / L, dz / L
            # basic: axial, end rotations against the chord (flexibility of the beam and of the springs added)
            fl = np.array([[L / 3, -L / 6], [-L / 6, L / 3]]) / (E * s.I33)
            ks = np.where(on[i], 1.0 / (1.0 / k0[i] + 1.0 / kh[i]), k0[i])
            kb = np.linalg.inv(fl + np.diag(1.0 / ks))
            T = np.array([[-c, -sn, 0, c, sn, 0], [-sn / L, c / L, 1, sn / L, -c / L, 0], [-sn / L, c / L, 0, sn / L, -c / L, 1]])
            kk = np.zeros((3, 3))
            kk[0, 0] = E * s.A / L
            kk[1:, 1:] = kb
            d = [nd[f.point_i] + k for k in range(3)] + [nd[f.point_j] + k for k in range(3)]
            K[np.ix_(d, d)] += T.T @ kk @ T
            keep.append((d, kb @ T[1:]))
        du = np.zeros(len(u))
        du[free] = np.linalg.solve(K[np.ix_(free, free)], F[free])
        return du, np.array([B @ du[d] for d, B in keep])
    for _ in range(300):
        du, dM = rates()
        with np.errstate(divide="ignore", invalid="ignore"):
            dtp = np.where(on, dM / kh, 0.0)
            to_y = np.where(~on & (dM != 0), (np.sign(dM) * My - M) / dM, np.inf)
            to_c = np.where(on & (dtp != 0), (np.sign(dtp) * C - tp) / dtp, np.inf)
        assert not np.any(on & (dM * M < 0)), "a hinge unloads: not in this answer"
        to_y[to_y < 0], to_c[to_c < 0] = np.inf, np.inf
        x = min(to_y.min(), to_c.min())
        lam, u, M, tp = lam + x, u + x * du, M + x * dM, tp + x * dtp
        if to_c.min() <= to_y.min():
            i = np.argwhere(to_c <= x * (1 + 1e-12))
            return u, lam, [(el[a][0].name, "IJ"[b]) for a, b in i], order, float(du[nd["P5"]]), F.sum()
        for a, b in np.argwhere(to_y <= x * (1 + 1e-9)):
            on[a, b] = True
            order.append((el[a][0].name, "IJ"[b]))


def _length(m, f):
    a, b = m.points[f.point_i], m.points[f.point_j]
    return float(np.hypot(b.x - a.x, b.z - a.z))


def LOADS(m):
    out = {}
    for p in m.points.values():
        for pl in p.loads or ():
            q = out.get(p.name, (0.0, 0.0))
            out[p.name] = (q[0] + pl.force[0], q[1] + pl.force[2])
    return out


def _peak(n):
    c = analyze(_frame(4, 3, n, 0.4), ["PU"]).pushover_curve("PU")
    V = np.array([x["BaseForce"] for x in c])
    i = int(np.argmax(V))
    return V[i], c[i]["Displacement"]


def test_the_peak_at_any_number_of_steps():
    """The program may tell a drop up to 2 x DROP_NEAR past it: no peak is under the answer, none over it by more than what the
    frame still gains over that share of C - by the last stretch of the answer itself."""
    m = _frame(4, 3, 20, 0.4)
    u, lam, who, order, _du, F = own(m)
    assert who == [("B11", "I"), ("B31", "J")] and len(order) == 22
    V, x = lam * F, u[3 * list(m.points).index("P5")]
    # what the peak gains over a share of C: from a second answer, C a thousandth farther along its own line
    far = _frame(4, 3, 20, 0.4)
    for p in far.hinge_properties.values():
        d, f = p.points[1]
        p.points = [p.points[0], (d * 1.001, f + 0.001 * (f - p.points[0][1])), (d * 1.001, p.points[2][1]), p.points[3]]
    gain = (own(far)[1] * F - V) / 0.001  # (kN a share)
    assert gain > 0.0
    most = 2.0 * A.DROP_NEAR * gain * 1.05
    got = {n: _peak(n) for n in (1, 5, 7, 20, 100)}
    for n, (v, d) in got.items():
        assert 0.0 <= v - V <= most, (n, v - V, most)
        assert d == pytest.approx(x, rel=1e-5)
    vs = [v for v, _d in got.values()]
    assert (max(vs) - min(vs)) / V < 3e-6


def test_the_error_is_that_of_telling_the_drop(monkeypatch):
    """Ten times nearer: a tenth of the error - nothing else is in it."""
    m = _frame(4, 3, 20, 0.4)
    _u, lam, _who, _o, _du, F = own(m)
    err = []
    for near, tol in ((1e-5, 1e-6), (1e-6, 1e-7), (1e-7, 1e-8)):
        monkeypatch.setattr(A, "DROP_NEAR", near)
        m = _frame(4, 3, 20, 0.4)
        m.load_cases["PU"].tolerance = tol
        err.append(max(x["BaseForce"] for x in analyze(m, ["PU"]).pushover_curve("PU")) - lam * F)
    assert err[0] / err[1] == pytest.approx(10.0, rel=0.02) and err[1] / err[2] == pytest.approx(10.0, rel=0.02)
