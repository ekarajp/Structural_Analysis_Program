"""A diverging trial must not poison the fallback or pass via an infinite scale."""
import warnings

import numpy as np
import pytest

from structstudio.engine.nonlinear.analysis import ConvergenceTest, StepFailed
from structstudio.model import ModelError
from test_calc_review import _CubicDomain, _equilibrium, _ta


def test_overflow_rolls_back_trial_and_tries_the_next_algorithm():
    dom = _CubicDomain()
    ta = _ta(dom, "ModifiedNewton", fallback=("AcceleratedNewton",), max_subdivisions=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        ta.step(1.)
    assert ta.t == 1.
    assert _equilibrium(ta) <= 1e-8
    assert ta.stats["anderson_corrections"] > 0
    assert any("ModifiedNewton" in s and "overflow" in s.lower() for s in ta.log)


def test_overflow_without_fallback_is_reported_and_keeps_last_commit():
    dom = _CubicDomain()
    ta = _ta(dom, "ModifiedNewton", max_subdivisions=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(ModelError) as ex:
            ta.step(1.)
    assert ex.value.code == "NONCONVERGENCE"
    assert "overflow" in str(ex.value).lower()
    assert ta.t == 0 and dom.u_c[0] == 0 and dom.u[0] == 0


@pytest.mark.parametrize("field", ["r", "du", "ref_force", "ref_disp"])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_bad_convergence_inputs_cannot_pass_on_another_small_component(field, value):
    state = dict(du=np.zeros(1), r=np.zeros(1), ref_force=1., ref_disp=1.)
    state[field] = np.array([value]) if field in ("r", "du") else value
    with pytest.raises(StepFailed):
        ConvergenceTest().check(**state)


def test_scaled_norm_keeps_finite_extremes_both_ways():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for s in (1.e-200, 1.e200):
            ok, ratio = ConvergenceTest().check(np.zeros(1), np.array([3*s, 4*s]), 5*s, 1.)
            assert not ok and ratio == pytest.approx(1.0)


@pytest.mark.parametrize("scale", [1.e308, float("nan"), float("inf")])
def test_arc_length_does_not_accept_a_residual_against_a_nonfinite_scale(scale):
    from scipy import sparse
    from structstudio.engine.nonlinear.analysis import StaticAnalysis

    class Trial:
        def __init__(self):
            self.u = np.zeros(1)

        def set_factors(self, f):
            self.F = np.array([1.e308 * f["P"]])
            self.load_norm = scale

        def resisting(self, u, tangent=True):
            x = float(u[0])
            return np.array([1.e308*x - 1.e307*x*x]), sparse.csr_matrix([[1.e308 - 2.e307*x]]), None

    dom = Trial()
    solver = StaticAnalysis(dom, {}, {"P": 1.})
    # At x = 1, (F - R)/(F + R) = 1/19, not zero. F and R are finite.
    with np.errstate(over="raise", invalid="raise"):
        with pytest.raises(StepFailed, match="scale"):
            solver._arc_increment(1., None, "Newton")
    assert dom.u[0] == 0. and solver.lam == 0.


@pytest.mark.parametrize("scale", [1.e-180, 1.e180])
def test_domain_total_load_uses_the_same_stable_norm_as_the_solver(scale):
    from structstudio.engine.nonlinear.domain import NonlinearDomain

    dom = NonlinearDomain.__new__(NonlinearDomain)
    dom.n_full = dom.n = 2
    dom.AfreeT = np.eye(2)
    dom.nl_frames = {}
    dom._pd_avail = False
    dom._total_cache = {"P": np.array([3.*scale, 4.*scale])}
    dom._pattern_cache = dom._total_cache
    dom._elem_loads_cache = {"P": {}}
    dom.set_factors({"P": 1.})
    assert dom.load_norm / scale == pytest.approx(5.)
