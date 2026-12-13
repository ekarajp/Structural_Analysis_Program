"""CIV01 - only a verified, free, planar opening can omit its null translations."""
import math

import numpy as np
import pytest

from structstudio import Model, analyze
from structstudio.diagnostics import AnalysisError
from structstudio.engine.kernel import SciPyKernel
from structstudio.engine.solvers import Engine
from structstudio.mesh.analysis_model import Tie
from structstudio.mesh.mesher import build_analysis_model
from structstudio.model import FIXED, FrameSection, ModelError, ShellSection
from structstudio.model.objects import PanelLoadCase


def _floor(angle=0., n=1, pressure="vary", slope=.75, reverse=False):
    m = Model("sloped opening", "kN m C")
    m.add_material("S", E=200e6, nu=.3, weight_density=0., type="Steel")
    m.add_frame_section(FrameSection.general("B", "S", A=.018, I33=.0002, I22=.0002, J=.0003))
    m.add_shell_section(ShellSection("M", "S", thickness=.2, model_type="Membrane"))
    a = math.radians(angle)
    dx = np.array([math.cos(a), math.sin(a), 0.])
    dy = np.array([-math.sin(a), math.cos(a), slope])
    origin = np.array([-2., 5., 1.5]) if angle else np.zeros(3)
    corners = [m.add_point(*(origin + x*dx + y*dy), restraints=FIXED)
               for x, y in ((0, 0), (4, 0), (4, 4), (0, 4))]
    for i in range(4):
        m.add_frame(corners[i], corners[(i+1) % 4], "B", auto_end_offsets=False)
    area = m.add_area(corners, "M", type="Ramp", name="A")
    area.mesh_divisions = (n, n)
    points = [m.add_point(*(origin + x*dx + y*dy)) for x, y in ((1, .5), (3, .5), (3, 1.5), (1, 1.5))]
    m.add_area(points[::-1] if reverse else points, "M", type="Opening", name="Void")
    m.add_load_pattern("P", "Other")
    m.add_linear_static_case("P")
    item = {"vary": PanelLoadCase("P", 20., "Normal", True, 40., 0.),
            "couple": PanelLoadCase("P", 0., "Normal", True, 20., -20.),
            "flat": PanelLoadCase("P", 10., "Gravity")}[pressure]
    m.add_area_panel("A", [item])
    return m, np.cross(dx, dy) / math.hypot(1., slope)


@pytest.mark.parametrize("pressure,applied", [("vary", 325.), ("couple", -25.), ("flat", 175.)])
@pytest.mark.parametrize("angle,n,unit,reverse", [(0., 1, "kN m C", False), (37., 4, "kip in F", True)])
def test_opening_reactions_and_full_equilibrium(pressure, applied, angle, n, unit, reverse):
    m, normal = _floor(angle, n, pressure, reverse=reverse)
    m = Model.from_json(m.convert_units(unit).to_json())
    result = analyze(m, kernel=SciPyKernel())
    f = result.U.factor("force") / 1000.
    # Area in the inclined plane is 4*5. The 2*1.25 hole has mean pressure
    # 30 (vary), 10 (couple), or 10 (flat gravity) at its own centroid.
    direction = normal if pressure != "flat" else np.array([0., 0., -1.])
    np.testing.assert_allclose(result.base_reactions("P") * f, -applied * direction, rtol=0., atol=1e-6)
    np.testing.assert_allclose(np.array(result.am.panel_report["PL1"]["P"]) * f,
                               [applied, applied], rtol=0., atol=1e-6)
    assert not result.am.warnings
    assert any("opening" in s.lower() and "undefined" in s.lower() for s in result.am.info)
    case = result.cases["P"]
    for p in m.areas["Void"].points:
        i = result.am.point_to_node[p]
        assert i not in case.reactions
        assert abs(case.displacements[i, :3] @ normal) < 1.e-12
    asm = Engine(m, result.am, SciPyKernel()).asm
    free = np.flatnonzero(~np.concatenate([v.restraints for v in result.am.nodes]))
    K = asm.stiffness_full()
    residual = K @ case.displacements.ravel() - asm.load_vector_full("P")
    np.testing.assert_allclose(residual[free], 0., rtol=0., atol=1e-6)
    reduced = asm.stiffness_reduced()[asm.dofs.free][:, asm.dofs.free].toarray()
    assert np.linalg.matrix_rank(K[free][:, free].toarray()) == len(reduced) == np.linalg.matrix_rank(reduced)


def test_opening_normal_load_is_blocked_even_on_cached_solve():
    m, normal = _floor()
    am = build_analysis_model(m)
    engine = Engine(m, am, SciPyKernel())
    case = m.load_cases["P"]
    engine.linear_static(case)
    i = am.point_to_node[m.areas["Void"].points[0]]
    am.nodal_loads.setdefault("P", {})[i] = np.r_[.001 * normal, np.zeros(3)]
    with pytest.raises(ModelError) as exc:
        engine.linear_static(case)
    assert exc.value.code == "MEMBRANE_NORMAL_LOAD"


@pytest.mark.parametrize("obstacle", [
    "missing_cell", "missing_opening", "crossed", "alias", "other_host", "fold", "mass", "spring", "tie",
    "attached_frame", "modal", "pdelta", "outside", "merged_label", "local_axes",
])
def test_only_confirmed_opening_null_coordinates_are_removed(obstacle):
    m, _ = _floor()
    am = build_analysis_model(m)
    opening = m.areas["Void"]
    i = am.point_to_node[opening.points[0]]
    attached = next(el for el in am.shells if i in el.nodes)
    if obstacle == "missing_cell":
        am.shells.remove(attached)
    elif obstacle == "missing_opening":
        del m.areas["Void"]
    elif obstacle == "crossed":
        opening.points = [opening.points[j] for j in (0, 2, 1, 3)]
    elif obstacle == "alias":
        am.point_to_node["Alias"] = i
    elif obstacle == "other_host":
        attached.object = "Other"
    elif obstacle == "fold":
        am.nodes[next(j for j in attached.nodes if j != i)].xyz[2] += 1.e-8
    elif obstacle == "mass":
        am.nodes[i].mass[0] = 1.e-4
    elif obstacle == "spring":
        am.nodes[i].add_global_spring(np.diag([0., 1.e-7, 0.]))
    elif obstacle == "tie":
        am.ties.append(Tie(am.point_to_node[opening.points[1]], [(i, 1.)]))
    elif obstacle == "attached_frame":
        am.frames[0].node_j = i
    elif obstacle == "modal":
        m.add_modal_case("Modes")
    elif obstacle == "pdelta":
        m.add_pdelta_case("G", {"P": 1.})
    elif obstacle == "outside":
        # A complete exterior loop must not be mistaken for an opening.
        opening.points = list(m.areas["A"].points)
        i = am.point_to_node[opening.points[0]]
        am.frames.clear()
        for node in am.nodes:
            node.restraints[:] = False
    elif obstacle == "merged_label":
        am.nodes[i].point = "Manual"
    elif obstacle == "local_axes":
        am.nodes[i].local_axes = np.eye(3)
    D = Engine(m, am, SciPyKernel()).asm.dofs
    assert np.linalg.matrix_rank(D.T[6*i:6*i+3][:, D.free].toarray()) == 3


def test_free_structure_with_opening_remains_unstable():
    m, _ = _floor()
    for p in m.points.values():
        p.restraints = (False,) * 6
    with pytest.raises(AnalysisError) as exc:
        analyze(m, kernel=SciPyKernel())
    assert exc.value.code == "UNSTABLE_STRUCTURE"
