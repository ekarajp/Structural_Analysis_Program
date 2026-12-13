"""Deep EQ01-05: independent physical loads, case verdicts and mass source identity."""
import math

import numpy as np
import pytest

from structstudio import Model, analyze
from structstudio.model import FrameSection
from structstudio.model.loads import MassSource
from structstudio.model.objects import GroundDisplacement, PanelLoad, PanelLoadCase
from structstudio.results import equilibrium as eq


def _beam(released=False, soil=0.0):
    m = Model("balance", "kN m")
    m.add_material("S", E=200e6, nu=.3, weight_density=0, type="Steel")
    m.add_frame_section(FrameSection.general("R", "S", A=.018, I33=.0002, I22=.0002, J=.0003))
    m.add_point(0, 0, 0, name="A", restraints=(True, True, True, True, released, True))
    m.add_point(6, 0, 0, name="B", restraints=(False, True, True, True, released, True))
    e = m.add_frame("A", "B", "R", name="F", type="Beam", auto_end_offsets=False)
    if released:
        e.releases_i = e.releases_j = (False, False, False, False, False, True)
    e.foundation = (0., soil, 0.)
    m.add_load_pattern("W", "Live", self_weight_multiplier=0.)
    m.add_linear_static_case("W", {"W": 1.})
    m.add_linear_static_case("Inertia", {}, acceleration_loads={"UX": 1. / 9.80665})
    m.mass_sources["MsSrc1"] = MassSource("MsSrc1", include_element_mass=False,
                                         include_added_mass=False, load_patterns={"W": 1.})
    return m


@pytest.mark.parametrize("unit", ["kN m", "N mm", "kip ft"])
@pytest.mark.parametrize("soil,point", [(4500, False), (18000, True)])
def test_eq01_physical_weight_before_foundation_and_releases(unit, soil, point):
    m = _beam(True, soil)
    if point:
        m.add_frame_point_load("F", "W", 60., rel=.25)
    else:
        m.add_frame_distributed_load("F", "W", 10.)
    r = analyze(m.convert_units(unit))
    force = r.U.factor("force") / 1000
    mass = 60 / 9.80665
    assert r.base_reactions("W")[2] * force == pytest.approx(60.)
    assert r.base_reactions("Inertia")[0] * force == pytest.approx(mass)
    assert r.engine.asm.mass_full()[::6].sum() / 1000 == pytest.approx(mass)
    # Keep the first moment about A too, irrespective of mesh subdivision.
    xyz = np.array([nd.xyz for nd in r.am.nodes])
    mx = r.engine.asm.mass_full()[::6][:len(xyz)]
    assert mx @ xyz[:, 0] / mx.sum() == pytest.approx(1.5 if point else 3.)
    ms = eq.mass_sources(r)
    assert ms["sum"][0] * r.U.factor("mass") / 1000 == pytest.approx(mass)
    assert ms["ok"]


def _settled(dz, second=False):
    m = _beam()
    p = m.points["B"]
    p.restraints = (False, True, False, True, False, True)
    p.springs = (0., 0., 10000.)
    p.ground_displacements.append(GroundDisplacement("W", (0., 0., dz)))
    m.add_point_load("B", "W", force=(0., 0., -60.))
    if second:
        p.mass = (1., 1., 1.)
        m.mass_sources["S2"] = MassSource("S2", include_element_mass=False, is_default=False)
    m.add_modal_case("M", max_modes=1, **({"mass_source": "S2"} if second else {}))
    return analyze(m)


@pytest.mark.parametrize("dz", [-.01, -.001, 0., .001, .01])
def test_eq02_spring_movement_does_not_change_mass_or_period(dz):
    r = _settled(dz)
    mass = 60 / 9.80665
    assert r.engine.asm.mass_full()[::6].sum() / 1000 == pytest.approx(mass)
    assert r.base_reactions("Inertia")[0] == pytest.approx(mass)
    assert r.modal_periods("M")[0]["Period"] == pytest.approx(2 * math.pi * math.sqrt(mass / 600000))
    assert eq.mass_sources(r)["ok"]
    assert eq.equilibrium(r, "W")["ok"]
    # The movement must still change the static solution: the spring contributes k*dz.
    assert r.engine.asm.load_vector_full("W")[2::6].sum() == pytest.approx(1000 * (-60 + dz * 10000))


def _missing():
    m = _beam()
    m.add_frame_distributed_load("F", "W", 10.)
    m.add_load_pattern("Q", "Other")
    m.add_linear_static_case("OnlyQ", {"Q": 1.})
    m.add_combination("Scale", {"W": -2.})
    m.add_combination("Together", {"Scale": .5, "OnlyQ": 1.})
    m.add_combination("Off", {"Scale": 0., "OnlyQ": 1.})
    m.panel_loads["PL2"] = PanelLoad("PL2", [(0, 2, 0), (4, 2, 0), (4, 6, 0), (0, 6, 0)],
                                     "shells", None, [PanelLoadCase("W", 10.)])
    return analyze(m)


def test_eq03_incomplete_transfer_affects_only_active_cases():
    r = _missing()
    for case in ["W", "Scale", "Together"]:
        e = eq.equilibrium(r, case)
        assert e["checked"] and e["force_ok"] and e["moment_ok"]
        assert not e["ok"] and not e["panels_ok"]
        assert e["missing_panels"][0]["Panel"] == "PL2"
        assert "PL2" in " ".join(e["notes"])
    for case in ["OnlyQ", "Off"]:
        assert eq.equilibrium(r, case)["ok"]


def _empty():
    m = _beam()
    m.add_frame_distributed_load("F", "W", 10.)
    m.add_combination("Empty", {})
    m.add_combination("Nested", {"Empty": 1., "W": 2.})
    return analyze(m)


def test_eq04_empty_combination_is_not_a_static_state():
    r = _empty()
    for case in ["Empty", "Nested"]:
        e = eq.equilibrium(r, case)
        assert not e["checked"] and "empty" in e["reason"].lower()
        assert eq.equilibrium_rows(r, case)[0]["Item"] == "Not checked"


def test_eq05_distinct_mass_sources_are_traceable_and_independent():
    r = _settled(0., True)
    first = eq.mass_sources(r)
    assert first["name"] == "MsSrc1" and first["sum"][0] == pytest.approx(60 / 9.80665)
    second = eq.mass_sources(r, "S2")
    assert second["name"] == "S2" and second["modal_cases"] == ["M"] and second["ok"]
    assert second["sum"] == pytest.approx([1., 1., 0.])
    assert r.modal_periods("M")[0]["Period"] == pytest.approx(2 * math.pi * math.sqrt(1 / 600000))
    assert eq.mass_sources(r) == first


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_eq03_missing_panel_button_selects_affected_row(app):
    from structstudio.app.equilibrium_ui import EquilibriumDialog
    win = EquilibriumDialog(_missing())
    win.case.setCurrentText("Together")
    assert "incomplete" in win.verdict.text().lower()
    win.go_panels.click()
    assert win.tabs.currentIndex() == 2
    assert win.panel_table.item(win.panel_table.currentRow(), 0).text() == "PL2"
    win.close()


def test_eq04_stale_success_cleared_on_empty_selection(app):
    from structstudio.app.equilibrium_ui import EquilibriumDialog
    win = EquilibriumDialog(_empty())
    for case in ["W", "Empty", "Nested", "W"]:
        win.case.setCurrentText(case)
        app.processEvents()
        assert win.last["case"] == case
        assert win.verdict.text().startswith("In equilibrium" if case == "W" else "Not checked")
        assert win.table is not None
    win.close()


def test_eq05_dialog_shows_selected_modal_source(app):
    from structstudio.app.equilibrium_ui import EquilibriumDialog
    win = EquilibriumDialog(_settled(0., True))
    win.source.setCurrentText("S2")
    assert win.mass["assembled"][0] == pytest.approx(1.)
    assert "M" in win.mass_head.text() and "S2" in win.mass_head.text()
    win.source.setCurrentText("MsSrc1")
    assert win.mass["assembled"][0] == pytest.approx(60 / 9.80665)
    win.close()


def test_eq01_affine_force_first_moment_without_fictitious_mass_from_couples():
    m = _beam(True, 4500.)
    m.add_frame_distributed_load("F", "W", 0., 20.)
    m.add_frame_point_load("F", "W", 12., rel=.3, direction="Y", load_type="Moment")
    r = analyze(m)
    xyz = np.array([nd.xyz for nd in r.am.nodes])
    masses = r.engine.asm.mass_full()[::6][:len(xyz)]
    assert masses.sum() / 1000 == pytest.approx(60 / 9.80665)
    assert masses @ xyz[:, 0] / masses.sum() == pytest.approx(4.)
    assert eq.mass_sources(r)["ok"]


def test_eq01_negative_physical_source_is_reported_not_clamped():
    m = _beam()
    m.add_point_load("A", "W", force=(0., 0., -100.))
    m.add_point_load("B", "W", force=(0., 0., 10.))
    r = analyze(m)
    ms = eq.mass_sources(r)
    assert ms["assembled"][0] == pytest.approx(90 / 9.80665)
    assert not ms["ok"] and len(ms["negative"]) == 2
    assert ms["negative"][0]["node"] == "B"
