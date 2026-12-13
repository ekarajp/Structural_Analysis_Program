"""SAP frame analysis subdivisions and output stations are independent."""
import json
from pathlib import Path

import numpy as np
import pytest

from structstudio import Model, analyze
from structstudio.io import import_model
from structstudio.io.csi_import import CsiImporter
from structstudio.io.csi_tables import ImportRefused, read_tables
from structstudio.mesh.mesher import build_analysis_model
from structstudio.model import FIXED, FrameSection, ModelError


DATA = Path(__file__).resolve().parents[1] / "verification" / "data" / "sap2000"


def _file(number):
    return DATA / f"Example 1-{number}.SAP2000.tables.txt"


def _assignment(**changes):
    tables = read_tables(str(_file("014b")))
    tables.get("Frame Auto Mesh Assignments").rows[0].update(changes)
    return CsiImporter.from_tables(tables)


@pytest.mark.parametrize("number,n,modes", [
    ("014a", 1, 2), ("014b", 2, 4), ("014c", 4, 5), ("014d", 6, 5),
    ("014e", 8, 5), ("014f", 10, 5), ("014g", 96, 5), ("015", 120, 5),
])
def test_sap_subdivision_controls_mass_and_mode_count(number, n, modes):
    m = import_model(str(_file(number))).model
    r = analyze(m)
    assert len(r.am.frames) == n * len(m.frames)
    assert len(r.modal_periods("MODAL1")) == modes
    assert all(f.mesh_segments == n for f in m.frames.values())
    assert all(len(r.am.object_to_frames[name]) == n for name in m.frames)


def test_two_element_modal_periods_from_independent_cantilever_flexibility():
    m = _assignment().model
    r = analyze(m)
    # SAP 1-014b: two equal Euler-Bernoulli segments. Exact compliance
    # Cij = min(xi,xj)^2(3*max(xi,xj)-min(xi,xj)) / (6*E*I).
    x = np.array([48., 96.])
    lo, hi = np.minimum.outer(x, x), np.maximum.outer(x, x)
    masses = np.array([48., 24.]) * 216. * 2.3e-7
    periods = []
    for inertia in (2592., 5832.):
        C = lo**2 * (3 * hi - lo) / (6. * 3600. * inertia)
        vals = np.linalg.eigvalsh(C * np.sqrt(np.outer(masses, masses)))
        periods.extend(2 * np.pi * np.sqrt(vals))
    got = [v["Period"] for v in r.modal_periods("MODAL1")]
    np.testing.assert_allclose(got, sorted(periods, reverse=True), rtol=1.e-9, atol=0.)


def test_auto_mesh_switch_units_and_saved_files(tmp_path):
    f = _assignment(automesh="No", numsegments="7").model.frames["1"]
    assert not f.auto_mesh
    m = _assignment(numsegments="7").model
    path = tmp_path / "mesh.ssj.json"
    m.convert_units("N mm C").to_json(str(path))
    restored = Model.from_json(str(path))
    assert restored.frames["1"].mesh_segments == 7
    assert len(build_analysis_model(restored).frames) == 7
    restored.frames["1"].auto_mesh = False
    assert len(build_analysis_model(restored).frames) == 1
    raw = json.loads(m.to_json(compact=False))
    raw["frames"]["1"].pop("mesh_segments")
    previous = Model.from_dict(raw)
    assert previous.frames["1"].mesh_segments == 1
    assert len(build_analysis_model(previous).frames) == 1


@pytest.mark.parametrize("bad", ["3.5", "-1", "10001", "1e100", "nan"])
def test_sap_segment_count_never_rounds_or_truncates(bad):
    with pytest.raises(ImportRefused, match="NumSegments"):
        _assignment(numsegments=bad)


@pytest.mark.parametrize("field", ["maxlength", "maxdegrees"])
def test_unsupported_sap_cut_rules_are_reported_as_losses(field):
    result = _assignment(**{field: "1"})
    assert any(field in issue.lower() for issue in result.losses)


def _beam():
    m = Model("mesh", "kN m C")
    m.add_material("S", E=200.e6, nu=.3, weight_density=0., type="Steel")
    m.add_frame_section(FrameSection.general("B", "S", A=.01, I33=1.e-3, I22=1.e-3, J=1.e-3))
    a = m.add_point(0., 0., 0., restraints=FIXED)
    b = m.add_point(12., 0., 0., restraints=FIXED)
    f = m.add_frame(a, b, "B", auto_end_offsets=False, min_stations=9)
    m.add_load_pattern("P", "Other")
    m.add_linear_static_case("P")
    return m, f


def test_cuts_merge_with_joints_keep_end_releases_and_preserve_equilibrium():
    m, f = _beam()
    f.mesh_segments = 4
    f.releases_i = f.releases_j = (False, False, False, False, False, True)
    mid = m.add_point(6., 0., 0.)
    other = m.add_point(7., 0., 0.)
    m.add_frame_distributed_load(f.name, "P", 2., 8.)
    m.add_frame_point_load(f.name, "P", 11., rel=.5)
    r = analyze(m)
    elems = r.am.frames
    assert len(elems) == 5
    np.testing.assert_allclose([e.rel_end for e in elems], [.25, .5, 7/12, .75, 1.])
    assert elems[1].node_j == r.am.point_to_node[mid.name]
    assert elems[2].node_j == r.am.point_to_node[other.name]
    assert all(e.stations == 9 for e in elems)
    assert elems[0].releases_i[5] and elems[-1].releases_j[5]
    assert not any(e.releases_i[5] for e in elems[1:])
    assert not any(e.releases_j[5] for e in elems[:-1])
    # 12*5+11 kN, trapezoid centroid x=7.2 m, point load x=6 m.
    np.testing.assert_allclose(r.base_reaction_envelope("P").max, [0., 0., 71., 0., -498., 0.],
                               rtol=0., atol=1.e-7)


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, 10001, 10**30])
def test_api_rejects_bad_segment_counts_before_allocating(bad):
    m, f = _beam()
    f.mesh_segments = bad
    with pytest.raises(ModelError, match="mesh_segments"):
        build_analysis_model(m)
