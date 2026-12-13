"""Codex QA report Recheck-1853 (12 Dec 2026), API01 - API04: Check Mesh (Find Fine Mesh).

API02  a check that compared nothing (no linear static case, no supports, a coarser mesh that
       could not be made) ended "converged, error 0.00 %" and the fine mesh could be used.
API03  the element size found was the mesher's (metres) under the model's unit name: 0.5 "mm".
API04  the fingerprint that tells "the model has changed since the check" missed a mesh size of
       an area's own and the slab-column rigid zones (324 -> 196 shells, 4 -> 0 bodies).
API01  analyze(model, iter([...])) with the mesh check on ran every case."""
from unittest.mock import patch

import pytest

from structstudio import api
from structstudio.app.templates import new_building
from structstudio.diagnostics import AnalysisError


def building():
    return new_building(x_spacings=(6,), y_spacings=(6,), story_heights=(3.0,), grid_only=False)


@pytest.fixture(scope="module")
def ref():
    return api.check_mesh(building())


def test_api02_a_check_that_compares_three_meshes_is_the_only_one_that_passes(ref):
    assert ref["status"] == "converged" and ref["converged"] is True
    assert [n for _f, n in ref["levels"]] == [196, 256, 324]
    assert 0.0 < ref["error"] < 0.02 and ref["factor"] == 1.0


def none_found(info, status):
    assert info["status"] == status and info["converged"] is False
    assert info["factor"] is None and info["error"] is None and info["levels"] == []
    assert info["size_min"] is None and info["reason"] and "%" not in info["text"]


def test_api02_no_linear_static_case_is_not_applicable():
    m = building()
    m.load_combinations.clear()
    m.load_cases = {k: v for k, v in m.load_cases.items() if k == "Modal"}
    info = api.check_mesh(m)
    none_found(info, "not_applicable")
    assert "linear static" in info["reason"]


def test_api02_a_structure_on_nothing_fails_with_the_reason():
    m = building()
    for p in m.points.values():
        p.restraints = (False,) * 6
    info = api.check_mesh(m)
    none_found(info, "failed")
    assert "unstable" in info["reason"]
    with pytest.raises(AnalysisError):
        api.analyze(m)


@pytest.mark.parametrize("bad", [2.0, 1.0])
def test_api02_a_mesh_of_the_check_that_cannot_be_made_fails(bad):
    original = api.build_analysis_model

    def broken(model, options=None, *a, **kw):
        if options is not None and options.size_factor == bad and not kw.get("progress"):
            raise RuntimeError("no mesh at this size")
        return original(model, options, *a, **kw)
    with patch.object(api, "build_analysis_model", broken):
        info = api.check_mesh(building())
    if bad == 2.0:
        none_found(info, "failed")
        assert "2h" in info["reason"] and "no mesh at this size" in info["reason"]
    else:  # (the automatic mesh itself is made before the check: only the coarser ones are remade)
        assert info["status"] == "converged"


def test_api02_no_deflection_to_compare_is_not_applicable():
    m = building()
    for a in m.areas.values():
        a.loads = []
    for name in list(m.load_patterns):
        m.load_patterns[name].self_weight_multiplier = 0.0
    for f in m.frames.values():
        f.loads = []
    info = api.check_mesh(m)
    none_found(info, "not_applicable")
    assert "nothing to compare" in info["reason"]


def test_api02_the_analysis_with_the_check_on_says_when_it_was_not_made():
    m = building()
    m.options.mesh_refine_check = True
    m.load_combinations.clear()
    m.load_cases = {k: v for k, v in m.load_cases.items() if k == "Modal"}
    r = api.analyze(m)
    mc = r.engine.am.mesh_check
    assert mc["status"] == "not_applicable" and mc["converged"] is False and mc["estimated_error"] is None
    assert any("Mesh check not made" in t for t in r.engine.am.info)


@pytest.mark.parametrize("units", ["kN m", "N mm", "kip in", "kgf cm", "lb ft"])
def test_api03_the_size_found_is_in_the_models_units(units, ref):
    m = building().convert_units(units)
    info = api.check_mesh(m)
    k = m.units.factor("length")
    assert info["size_min"] * k == pytest.approx(0.5, rel=1e-9) == ref["size_min"]
    assert [n for _f, n in info["levels"]] == [196, 256, 324]
    shown = {"kN m": "0.5 m", "N mm": "500 mm", "kip in": "19.69 in", "kgf cm": "50 cm", "lb ft": "1.64 ft"}[units]
    assert f"element size {shown}," in info["text"]
    # as the mesh form shows it, and after another change of units
    from structstudio.app.mesh_dialog import fine_mesh_size_text
    o = m.options
    o.fine_mesh_factor, o.fine_mesh_size_min, o.fine_mesh_size_max = info["factor"], info["size_min"], info["size_max"]
    assert fine_mesh_size_text(m) == shown.replace("19.69", "19.7")
    back = m.convert_units("kN m")
    assert fine_mesh_size_text(back) == "0.5 m"


def changes():
    def area_size(m):
        next(iter(m.areas.values())).max_mesh_size = 1.5

    def rigid_zone(m):
        m.options.slab_column_rigid_zone = False

    def support(m):
        p = next(p for p in m.points.values() if any(p.restraints))
        p.restraints = (True, True, True, False, False, False)

    def stiffness(m):
        next(iter(m.materials.values())).E *= 2

    def thickness(m):
        s = next(iter(m.shell_sections.values()))
        s.thickness *= 1.5

    def load(m):
        a = next(a for a in m.areas.values())
        m.add_area_load(a.name, next(iter(m.load_patterns)), 3.0)

    def case(m):
        c = next(c for c in m.load_cases.values() if type(c).__name__ == "LinearStaticCase")
        c.loads = {k: 2.0 * v for k, v in c.loads.items()}

    def release(m):
        f = next(f for f in m.frames.values() if f.type == "Beam")
        f.releases_i = (False, False, False, False, True, True)

    def floor_size(m):
        m.options.floor_mesh_max_size = 0.75

    def divisions(m):
        a = next(iter(m.areas.values()))
        a.auto_mesh, a.mesh_divisions = False, (3, 3)
    return [area_size, rigid_zone, support, stiffness, thickness, load, case, release, floor_size, divisions]


@pytest.mark.parametrize("change", changes(), ids=lambda f: f.__name__)
def test_api04_what_the_check_depends_on_changes_the_fingerprint(change):
    m = building()
    before = api.mesh_signature(m)
    change(m)
    assert api.mesh_signature(m) != before


def test_api04_the_two_reported_changes_do_change_the_mesh():
    m = building()
    n0, b0 = len(api.build_analysis_model(m).shells), len(api.build_analysis_model(m).bodies)
    next(iter(m.areas.values())).max_mesh_size = 1.5
    assert (n0, len(api.build_analysis_model(m).shells)) == (324, 196)
    m = building()
    m.options.slab_column_rigid_zone = False
    assert (b0, len(api.build_analysis_model(m).bodies)) == (4, 0)


def test_api04_units_and_what_the_check_does_not_use_leave_the_fingerprint():
    m = building()
    before = api.mesh_signature(m)
    for units in ("N mm", "kip in", "kgf cm", "lb ft", "kN m", "tonf m", "kN m"):
        m = m.convert_units(units)
        assert api.mesh_signature(m) == before, units
    o = m.options
    o.use_fine_mesh, o.fine_mesh_factor, o.fine_mesh_report, o.grid_mode = True, 0.5, "x", "xyz"
    next(iter(m.areas.values())).label = "S-1"
    assert api.mesh_signature(m) == before


@pytest.mark.parametrize("refine", [False, True])
@pytest.mark.parametrize("kind", ["list", "tuple", "iterator", "generator", "name"])
def test_api01_only_the_cases_asked_for_are_run(refine, kind):
    m = building()
    m.options.mesh_refine_check = refine
    asked = {"list": ["Dead"], "tuple": ("Dead",), "iterator": iter(["Dead"]),
             "generator": (c for c in ["Dead"]), "name": "Dead"}[kind]
    assert list(api.analyze(m, asked).case_names) == ["Dead"]


@pytest.mark.parametrize("refine", [False, True])
def test_api01_a_case_that_is_not_there_is_said_and_none_means_all(refine):
    m = building()
    m.options.mesh_refine_check = refine
    with pytest.raises(AnalysisError) as e:
        api.analyze(m, iter(["Dead", "Daed"]))
    assert e.value.code == "UNKNOWN_CASE" and "Daed" in str(e.value)
    assert set(api.analyze(m).case_names) == set(m.load_cases)


def test_api02_mesh_error_text_does_not_round_failure_to_zero_or_limit():
    assert 0 < float(api._mesh_percent(0.00012345, 1e-8)) < 0.001
    assert float(api._mesh_percent(1.00004, 1.0)) > 1.0
    assert api._mesh_percent(1.234, 2.0) == "1.23"
    assert api._mesh_percent(0.0, 1.0) == "0.00"
