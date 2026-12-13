"""Equivalent tendon loads must preserve both force and moment at mesh cuts."""
from pathlib import Path

import numpy as np
import pytest

from structstudio import Model, analyze
from structstudio.io import import_model
from structstudio.model import FIXED, FrameSection
from structstudio.model.objects import Tendon, TendonLoad, TendonPoint


def _check_resultants(r, pattern):
    # Raw assembled loads and restraints are SI even for imported kip-in files.
    loads = r.engine.asm.load_vector_full(pattern).reshape(-1, 6)
    supports = np.zeros_like(loads)
    for node, vector in r.cases[pattern].reactions.items():
        supports[node] = vector
    for values in (loads, supports):
        for point in (np.zeros(3), np.array([1.25, -4.5, 2.75])):
            arms = r.am.coords() - point
            moment = (values[:, 3:] + np.cross(arms, values[:, :3])).sum(axis=0)
            resultant = np.r_[values[:, :3].sum(axis=0), moment]
            np.testing.assert_allclose(resultant, 0., rtol=0., atol=1.e-6)  # N, N m


@pytest.mark.parametrize("x,segments,rotate,reverse", [
    (6., 2, False, False), (4., 3, False, True),
    (6., 2, True, True), (4., 3, True, False),
])
def test_deviator_at_mesh_cut_preserves_its_force_and_moment(x, segments, rotate, reverse):
    # One change in direction on a tensioned polygon. The net distributed
    # action must equal the force at the corner, including its *original* arm.
    m = Model("deviator", "kN m C")
    m.add_material("S", E=200.e6, nu=.3, weight_density=0., type="Steel")
    m.add_frame_section(FrameSection.general("B", "S", A=.01, I33=1.e-3, I22=1.e-3, J=1.e-3))
    origin = np.array([2., -1., 3.])
    axis = np.array([1., 2., 2.]) / 3 if rotate else np.array([1., 0., 0.])
    offset = np.array([2., -2., 1.]) / 3 if rotate else np.array([0., 0., 1.])
    end = origin + 12. * axis
    corner = origin + x * axis - offset
    a = m.add_point(*origin, restraints=FIXED)
    b = m.add_point(*end)
    f = m.add_frame(b if reverse else a, a if reverse else b, "B", auto_end_offsets=False)
    f.mesh_segments = segments
    m.add_load_pattern("P", "Other")
    m.add_linear_static_case("P")
    m.tendons["T"] = Tendon("T", [TendonPoint("Start", tuple(origin)),
                                  TendonPoint("Line", tuple(corner)), TendonPoint("Line", tuple(end))],
                            area=.001, material="S", loads=[TendonLoad("P", force=500.)])
    r = analyze(m)
    assert not r.am.warnings
    assert len(r.am.frames) == segments
    force = np.zeros(3)
    moment = np.zeros(3)
    for el in r.am.frames:
        for ld in el.loads:
            if ld.pattern != "P" or ld.kind != "distributed":
                continue
            val = (el.axes.T @ ld.value_a) * (ld.x_b - ld.x_a) / 1000.
            if ld.load_type == "Force":
                center = r.am.nodes[el.node_i].xyz + el.offset_i + el.axes[0] * (ld.x_a + ld.x_b) / 2
                force += val
                moment += np.cross(center, val)
            else:
                moment += val
    left, right = corner - origin, end - corner
    exact = 500. * (right / np.linalg.norm(right) - left / np.linalg.norm(left))
    np.testing.assert_allclose(force, exact, rtol=0., atol=1.e-8)
    np.testing.assert_allclose(moment, np.cross(corner, exact), rtol=0., atol=1.e-8)
    _check_resultants(r, "P")
    np.testing.assert_allclose(r.base_reaction_envelope("P").max, 0., rtol=0., atol=1.e-7)


@pytest.mark.parametrize("unit", ["kip in F", "kN m C"])
def test_equivalent_prestress_has_no_external_couple_on_simple_span(unit):
    path = Path(__file__).resolve().parents[1] / "verification/data/sap2000/Example 1-009a.SAP2000.tables.txt"
    m = import_model(str(path)).model.convert_units(unit)
    r = analyze(m)
    assert len(r.am.frames) == 2
    assert not r.am.warnings
    assert r.joint_displacement("2", "PRE")[0] < 0.
    # Friction and eccentricity redistribute internal forces but each chord
    # still applies a collinear force pair. No vertical couple at the rollers.
    _check_resultants(r, "PRE")
    for reaction in r.cases["PRE"].reactions.values():
        np.testing.assert_allclose(reaction, 0., rtol=0., atol=1.e-6)  # N, N m
    np.testing.assert_allclose(r.base_reaction_envelope("PRE").max, 0., rtol=0., atol=1.e-7)
