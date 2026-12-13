"""CIV01: a free membrane normal must not silently become a load path."""
import warnings

import numpy as np
import pytest

from structstudio import analyze
from structstudio.diagnostics import AnalysisError
from structstudio.engine.kernel import SciPyKernel
from structstudio.engine.solvers import Engine
from structstudio.mesh.analysis_model import Tie
from structstudio.mesh.mesher import build_analysis_model
from structstudio.model import ModelError
from test_closure_membrane import _interior, _ramp


def _point_model(**attributes):
    m, _ = _ramp(slope=0.)
    point = m.add_point(2., 2., 0., name="Centre", **attributes)
    m.add_point_load(point, "P", force=(0., 0., 1.))
    return m


@pytest.mark.parametrize("attributes", [
    {"rotational_springs": (0., 0., 1.)},
    {"springs": (1., 0., 0.)},
    {"restraints": (True, False, False, False, False, False)},
    {"restraints": (False, False, False, True, False, False)},
    {"local_axes": (27., 0., 0.)},
    {},
])
def test_other_joint_conditions_do_not_support_normal_load(attributes):
    m = _point_model(**attributes)
    if not attributes:
        m.add_modal_case("Modes")  # The linear case alone is requested.
    with pytest.raises(AnalysisError, match="Centre") as exc:
        analyze(m, cases=["P"], kernel=SciPyKernel())
    assert exc.value.code == "MEMBRANE_NORMAL_LOAD"


@pytest.mark.parametrize("attributes", [
    {"springs": (0., 0., 1.)},
    {"restraints": (False, False, True, False, False, False)},
])
def test_real_normal_support_keeps_point_and_panel_loads(attributes):
    result = analyze(_point_model(**attributes), kernel=SciPyKernel())
    # 4 x 4 m at mean 20 kN/m² plus 1 kN on the central joint.
    np.testing.assert_allclose(result.base_reactions("P")[:3], [0., 0., -321.], atol=1e-6, rtol=0.)


def _engine(slope, force):
    m, _ = _ramp(slope=slope)
    am = build_analysis_model(m)
    i = _interior(am)[0]
    am.nodal_loads.setdefault("P", {})[i] = np.r_[force, np.zeros(3)]
    return m, am, i


@pytest.mark.parametrize("detail", ["global_spring", "local_axes", "tangent_tie", "tangent_master"])
def test_other_conditions_on_anonymous_joint_do_not_hide_out_of_plane_load(detail):
    m, am, i = _engine(0., [0., 0., 1000.])
    j = _interior(am)[1]
    if detail == "global_spring":
        am.nodes[i].add_global_spring(np.diag([1., 0., 0.]))
    elif detail == "local_axes":
        am.nodes[i].local_axes = np.eye(3)
    elif detail == "tangent_tie":
        am.ties.append(Tie(i, [(j, 1.)], dofs=(0,)))
    else:
        am.ties.append(Tie(j, [(i, 1.)], dofs=(0,)))
    with pytest.raises(ModelError, match="normal") as exc:
        Engine(m, am, SciPyKernel()).linear_static(m.load_cases["P"])
    assert exc.value.code == "MEMBRANE_NORMAL_LOAD"


@pytest.mark.parametrize("support", ["local", "global", "constraint", "inclined"])
def test_support_or_constraint_with_normal_component_remains_valid(support):
    inclined = support == "inclined"
    m, am, i = _engine(float(inclined), [0., 0., 1000.])
    node = am.nodes[i]
    if support == "local":
        node.local_axes = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
        node.restraints[0] = True
    elif support == "global":
        node.add_global_spring(np.diag([0., 0., 1000.]))
    elif support == "constraint":
        am.ties.append(Tie(i, [(am.frames[0].node_i, 1.)], dofs=(2,)))
    else:
        node.restraints[1] = True  # y has a component along the sloped floor normal
    answer = Engine(m, am, SciPyKernel()).linear_static(m.load_cases["P"])
    expected = np.array([0., 320000. if inclined else 0., -321000.])
    np.testing.assert_allclose(sum(answer.reactions.values())[:3], expected, rtol=0., atol=1e-5)


@pytest.mark.parametrize("force", [
    [0., -1.5e308, 1.5e308], [0., 1.5e308, 1.4e308],
    [1.5e308, 0., 1.e-200], [0., 0., np.nan], [0., np.inf, 0.],
])
def test_extreme_or_nonfinite_normal_force_refused_before_projection(force):
    m, am, _ = _engine(1., force)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(ModelError, match="normal") as exc:
            Engine(m, am, SciPyKernel()).linear_static(m.load_cases["P"])
        assert exc.value.code == "MEMBRANE_NORMAL_LOAD"


def test_large_finite_tangential_force_is_not_a_spurious_normal_force():
    m, am, _ = _engine(1., [0., 1.5e308, 1.5e308])
    asm = Engine(m, am, SciPyKernel()).asm
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        asm.check_membrane_load(asm.load_vector_full("P"))
