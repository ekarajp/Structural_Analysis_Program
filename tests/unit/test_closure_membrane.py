"""CIV01 - a plane membrane has no independent normal translation inside its mesh."""
import math

import numpy as np
import pytest

from structstudio import Model, analyze
from structstudio.engine.kernel import SciPyKernel
from structstudio.engine.solvers import Engine
from structstudio.mesh.analysis_model import Tie
from structstudio.mesh.mesher import build_analysis_model
from structstudio.model import FIXED, FrameSection, ModelError, ShellSection
from structstudio.model.objects import PanelLoadCase


def _ramp(angle=0., slope=1., divisions=4, sign=1.):
    model = Model("inclined mesh", "kN m C")
    model.add_material("S", E=200e6, nu=.3, weight_density=0., type="Steel")
    model.add_frame_section(FrameSection.general("B", "S", A=.018, I33=.0002, I22=.0002, J=.0003))
    model.add_shell_section(ShellSection("M", "S", thickness=.2, model_type="Membrane"))
    a = math.radians(angle)
    dx = np.array([math.cos(a), math.sin(a), 0.])
    dy = np.array([-math.sin(a), math.cos(a), slope])
    origin = np.array([-2., 5., 1.5]) if angle else np.zeros(3)
    corners = [model.add_point(*(origin + x*dx + y*dy), restraints=FIXED)
               for x, y in ((0, 0), (4, 0), (4, 4), (0, 4))]
    for i in range(4):
        model.add_frame(corners[i], corners[(i+1) % 4], "B", auto_end_offsets=False)
    area = model.add_area(corners, "M", type="Ramp", name="A")
    area.mesh_divisions = (divisions, divisions)
    model.add_load_pattern("P", "Other")
    model.add_linear_static_case("P")
    model.add_area_panel("A", [PanelLoadCase("P", sign*20., "Normal", True, sign*40., 0.)])
    return model, np.cross(dx, dy)


def _interior(am):
    on_beams = {n for f in am.frames for n in f.nodes}
    return sorted({n for el in am.shells for n in el.nodes} - on_beams)


@pytest.mark.parametrize("unit", ["kN m C", "kip in F", "N mm C"])
@pytest.mark.parametrize("angle,slope,n,sign", [(0., 1., 4, 1.), (37., .75, 4, -1.), (-68., -.5, 3, 1.)])
def test_civ01_inclined_membrane_preserves_all_force_components(unit, angle, slope, n, sign):
    m, vector = _ramp(angle, slope, n, sign)
    result = analyze(Model.from_json(m.convert_units(unit).to_json()), kernel=SciPyKernel())
    # Integral of 40 -> 0 over 4 x 4 times the area vector.
    expected = -sign * 320. * vector
    scale = result.U.factor("force") / 1000.
    np.testing.assert_allclose(result.base_reactions("P")[:3] * scale, expected, rtol=0., atol=1e-6)
    # Applied / Carried report the signed pressure integral, including uplift.
    signed = (sign*40. + 0.) / 2 * 16. * math.sqrt(1 + slope**2)
    np.testing.assert_allclose(np.asarray(result.am.panel_report["PL1"]["P"]) * scale,
                               [signed, signed], rtol=0., atol=1e-6)
    assert not result.am.warnings
    assert len(_interior(result.am)) == (n-1)**2


def test_civ01_reduced_displacements_satisfy_the_original_full_equations():
    m, normal = _ramp(37.)
    am = build_analysis_model(m)
    interior = _interior(am)
    # Using the opposite local normal for one cell cannot create another physical direction.
    el = am.shells[0]
    el.nodes = tuple(reversed(el.nodes))
    engine = Engine(m, am, SciPyKernel())
    asm = engine.asm
    case = engine.linear_static(m.load_cases["P"])
    free = np.flatnonzero(~np.concatenate([node.restraints for node in am.nodes]))
    K = asm.stiffness_full()
    Kfree = K[free][:, free].toarray()
    assert len(free) - np.linalg.matrix_rank(Kfree) == len(interior) == 9
    assert asm.dofs.n_free == np.linalg.matrix_rank(Kfree)
    assert not set(case.reactions).intersection(interior)
    assert not any(np.any(am.nodes[i].restraints) for i in interior)
    np.testing.assert_allclose(case.displacements[interior, :3] @ normal, 0., rtol=0., atol=1e-12)
    # No reaction is allowed in a discarded direction. Check even equations outside T.
    residual = K @ case.displacements.ravel() - asm.load_vector_full("P")
    np.testing.assert_allclose(residual[free], 0., rtol=0., atol=1e-6)


@pytest.mark.parametrize("slope", [0., 1.])
@pytest.mark.parametrize("named", [False, True])
def test_civ01_unsupported_normal_force_is_never_lost(slope, named):
    m, normal = _ramp(slope=slope)
    am = build_analysis_model(m)
    i = _interior(am)[0]
    if named:
        am.nodes[i].point = "Manual"
    am.nodal_loads.setdefault("P", {})[i] = np.r_[normal * .002, np.zeros(3)]
    with pytest.raises(ModelError, match="normal") as exc:
        Engine(m, am, SciPyKernel()).linear_static(m.load_cases["P"])
    assert exc.value.code == "MEMBRANE_NORMAL_LOAD"


@pytest.mark.parametrize("other", [
    "spring", "mass", "element_mass", "point", "tied", "shell", "fold", "modal", "pdelta", "acceleration",
    "local_axes", "boundary", "restraint",
])
def test_civ01_physical_or_constrained_directions_are_not_removed(other):
    m, _ = _ramp()
    am = build_analysis_model(m)
    i = _interior(am)[0]
    attached = next(el for el in am.shells if i in el.nodes)
    if other == "spring":
        am.nodes[i].add_global_spring(np.diag([0., 1.e-7, 0.]))
    elif other == "mass":
        am.nodes[i].mass[2] = .001
    elif other == "point":
        am.nodes[i].point = "Manual"
    elif other == "tied":  # master of a tie
        am.ties.append(Tie(_interior(am)[-1], [(i, 1.)]))
    elif other == "shell":
        attached.model_type = "ShellThick"
    elif other == "fold":  # a small, physical change in an adjoining element's plane
        am.nodes[next(j for j in attached.nodes if j != i)].xyz[2] += 1.e-8
    elif other == "modal":
        m.add_modal_case("Modes")
    elif other == "acceleration":
        m.load_cases["P"].acceleration_loads["UZ"] = 1.
    elif other == "pdelta":
        m.add_pdelta_case("G", {"P": 1.})
    elif other == "element_mass":
        attached.mass_per_area = 10.
    elif other == "local_axes":
        am.nodes[i].local_axes = np.eye(3)
    elif other == "boundary":
        am.shells.remove(attached)
    elif other == "restraint":
        am.nodes[i].restraints[3] = True
    eng = Engine(m, am, SciPyKernel())
    D = eng.asm.dofs
    # All three translations are independent at this particular joint.
    block = D.T[6*i:6*i+3][:, D.free].toarray()
    assert np.linalg.matrix_rank(block) == 3


def test_civ01_renumbered_nodes_keep_tangent_load_and_reject_normal_in_later_case():
    m, normal = _ramp()
    am = build_analysis_model(m)
    new = np.random.default_rng(53).permutation(len(am.nodes))
    for node in am.nodes:
        node.id = int(new[node.id])
    am.nodes.sort(key=lambda node: node.id)
    for el in am.shells:
        el.nodes = tuple(int(new[i]) for i in el.nodes)
    for beam in am.frames:
        beam.node_i, beam.node_j = int(new[beam.node_i]), int(new[beam.node_j])
    am.point_to_node = {pt: int(new[i]) for pt, i in am.point_to_node.items()}
    i = _interior(am)[-1]
    load = np.array([0., 12000., 12000.])
    am.nodal_loads.setdefault("P", {})[i] = np.r_[load, np.zeros(3)]
    engine = Engine(m, am, SciPyKernel())
    answer = engine.linear_static(m.load_cases["P"])
    reaction = sum(answer.reactions.values())[:3]
    np.testing.assert_allclose(reaction, -320000. * normal - load, rtol=0, atol=1.e-5)
    # A cached factorization may be reused. The right-hand side must still be checked.
    am.nodal_loads["P"][i][2] += 1.e-6
    with pytest.raises(ModelError, match="normal"):
        engine.linear_static(m.load_cases["P"])


def test_civ01_mesh_reduction_cannot_stabilize_a_free_building():
    from structstudio.diagnostics import AnalysisError
    m, _ = _ramp()
    for pt in m.points.values():
        pt.restraints = (False,) * 6
    with pytest.raises(AnalysisError) as exc:
        analyze(m, kernel=SciPyKernel())
    assert exc.value.code == "UNSTABLE_STRUCTURE"
