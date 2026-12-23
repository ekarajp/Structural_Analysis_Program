"""23 Dec 2026 (Codex's retest, P0-04): what a fiber hinge's concrete does in tension is seen before and after the analysis - the
curves the solver takes, whether there is any tension, and every fiber's strain and stress - and only that branch changes the
answer when only it is changed.  The answers: strain compatibility and equilibrium written here."""

import numpy as np
import pytest
from scipy.optimize import brentq

from structstudio.engine.nonlinear import hinge_place as HP
from structstudio.engine.solvers import Engine
from structstudio.mesh.mesher import build_analysis_model
from structstudio.model.nonlinear import NonlinearMaterial
from structstudio.units import UnitSystem
from test_fiber_hinge_independent_20261223 import BAR, E0, FC, Section, _model, _push, _steel
from test_fiber_hinge_length_20261222 import EC

LP, LEN = 0.6, 6.0


def _tension(ratio, ets=0.1):
    m = _model(P=0.0, target=0.03, n=60)
    nm = NonlinearMaterial.unconfined_concrete("C28 curve", FC, E0, 0.005, ratio)
    nm.params["Ets"] = ets * EC
    m.nonlinear_materials[nm.name] = nm
    m.materials["C28"].nonlinear = nm.name
    return m


def _c(e, ft, ets):
    """Concrete, compression + : the parabola and the line; in tension E up to ft, then down by ``ets`` to none."""
    up = np.where(e <= E0, FC * (2 * e / E0 - (e / E0) ** 2), np.maximum(FC * (1 - 0.8 * (e - E0) / (0.005 - E0)), 0.2 * FC))
    t = -e
    pull = np.where(t <= ft / EC, EC * t, np.maximum(ft - ets * (t - ft / EC), 0.0))
    return np.where(e >= 0, up, -pull)


def _answer(ft, ets, kmax=0.03, n=600):
    """(u, V) of the cantilever without axial force: the neutral axis followed from the start."""
    s = Section(0.0)
    k, M, e = np.linspace(0, kmax, n + 1)[1:], [], 0.0

    def of(e0, q):
        c, b = _c(e0 + q * s.y, ft, ets) * s.a, _steel(e0 + q * s.bars) * BAR
        return c.sum() + b.sum(), c @ s.y + b @ s.bars
    for q in k:
        w = 1e-6
        while of(e - w, q)[0] * of(e + w, q)[0] > 0:
            w *= 1.5
        e = brentq(lambda x: of(x, q)[0], e - w, e + w, xtol=1e-15)
        M.append(of(e, q)[1])
    M = np.array(M)
    EI, GA = EC * 0.4 ** 4 / 12, EC / 2.4 * 0.16 / 1.2
    u = M / LEN * (LEN ** 3 / 3 / EI + LEN / GA - LP * LEN ** 2 / EI) + k * LP * LEN
    return u, M / LEN


@pytest.mark.parametrize("ratio,ets", [(0.0, 0.1), (0.05, 0.1), (0.1, 0.1), (0.1, 0.02), (0.1, 0.5)])
def test_only_the_tensile_branch(ratio, ets):
    r, u, V = _push(_tension(ratio, ets))
    ru, rv = _answer(ratio * FC, ets * EC)
    for x in (0.002, 0.005, 0.01, 0.02, 0.03):
        i = int(np.argmax(ru > x))
        want = rv[i - 1] + (rv[i] - rv[i - 1]) * (x - ru[i - 1]) / (ru[i] - ru[i - 1])
        assert np.interp(x, u, V) == pytest.approx(want, rel=0.015), x
    con = [f["Stress"] for f in r.hinge_fibers("PU") if f["Material"] == "C28"]
    if ratio:
        assert 0 < max(con) <= ratio * FC * (1 + 1e-9)
    else:
        assert max(con) <= 1e-6  # (none, however small)


def test_the_tension_makes_a_difference_that_is_not_small():
    """What the comparison of two programs hangs on: at 5 mm a tenth of f'c in tension adds a good part of the force."""
    a, b = (np.interp(0.005, *_push(_tension(q))[1:]) for q in (0.0, 0.1))
    assert b > 1.15 * a


@pytest.mark.parametrize("P", [0.0, 400.0])
def test_the_fibers_kept_give_the_hinges_forces(P):
    r, _u, _V = _push(_model(P=P, target=0.03))
    h, f = r.hinge_results("PU")[0], r.hinge_fibers("PU")
    N = sum(x["Stress"] * x["Area"] for x in f)
    M = sum(x["Stress"] * x["Area"] * x["Coord2"] for x in f)
    assert N == pytest.approx(h["P"], abs=1e-3 * max(P, 100.0)) and N == pytest.approx(-P, abs=0.5)
    assert abs(M) == pytest.approx(abs(h["M3"]), rel=1e-6)
    # the strains are one plane
    A = np.array([[1.0, x["Coord2"], x["Coord3"]] for x in f])
    e = np.array([x["Strain"] for x in f])
    assert np.abs(A @ np.linalg.lstsq(A, e, rcond=None)[0] - e).max() < 1e-12
    assert sum(x["Area"] for x in f) == pytest.approx(0.16, rel=1e-9)


def _generated(m):
    am = build_analysis_model(m)
    return HP.generated(m, am, Engine(m, am).asm)


@pytest.mark.parametrize("ratio", [0.0, 0.1])
@pytest.mark.parametrize("units", [("kN", "m"), ("N", "mm")])
def test_the_curves_the_solver_takes_are_told(ratio, units):
    m = _tension(ratio)
    if units != ("kN", "m"):
        m = m.convert_units(UnitSystem(*units))
    row = _generated(m)[0]
    told = {n: (v, src) for n, _q, v, src in row["param"]}
    assert told["Hinge length"][0] == pytest.approx(LP) and told["Area of the fibers"][0] == pytest.approx(0.16)
    if ratio:
        assert "C28: tension" not in told
        assert told["C28: largest tension"][0] == pytest.approx(ratio * FC * 1e3, rel=0.01)
    else:
        assert told["C28: tension"][0] == "none"
    assert told["C28: curve"][1] == "C28 curve"
    name, e, s = next(x for x in row["laws"] if x[0] == "C28")
    pts = np.array([-0.004, -E0, -0.0005, 0.0002])
    want = -_c(-pts, ratio * FC, 0.1 * EC) * 1e3
    assert np.interp(pts, e, s) == pytest.approx(want, rel=2e-3, abs=20.0)
    assert len(row["fibers"]) == told["Fibers"][0]


def test_without_a_curve_the_concrete_has_no_tension_and_says_so():
    row = _generated(_model())[0]
    told = {n: v for n, _q, v, _s in row["param"]}
    assert told["C28: tension"] == "none"


def test_where_an_interacting_hinge_is_and_how_stiff():
    import test_hinge_surfaces_independent_20261223 as S
    m = S.G._model(prop=S._typed("double", (2000.0, 300.0, 400.0)), dof="M3", axial=100.0, geometric="None", target=0.3)
    m.frames["F"].hinges[0].relative_distance = 0.25
    told = {n: v for n, _q, v, _s in _generated(m)[0]["param"]}
    assert told["Place, from Start"] == pytest.approx(0.25 * 6.0)
    I = m.frame_sections["WS"].I33
    # (1000 x 6 EI / L of the piece it is at the end of: the member is cut there, 1.5 m)
    assert told["Elastic stiffness, M3, per rad"] == pytest.approx(1000.0 * 6.0 * 200e6 * I / 1.5 * 1e3, rel=1e-6)
