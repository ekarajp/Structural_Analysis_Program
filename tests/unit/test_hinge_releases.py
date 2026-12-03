"""End releases on members with hinges, and on every member in a large-displacement analysis.

The hinged member of the nonlinear domain (a basic system of 6 forces) was built clamped: its
end releases and partial fixity springs were ignored.  A 4 m fixed-fixed beam with M3 released
at J under 10 kN/m gave -13.3 / 6.7 / -13.3 kN m (I / mid / J) instead of -20 / 10 / 0 in a
nonlinear case as soon as it had a hinge - and in a large-displacement case without one.
Found while fixing the audit of 2026-12-03 (ST-01)."""
import numpy as np
import pytest

from structstudio import Model, analyze
from structstudio.engine.kernel import SciPyKernel
from structstudio.model import FIXED, FrameSection
from structstudio.model.base import ModelError
from structstudio.model.nonlinear import HingeProperty

GEOMS = ["None", "PDelta", "Corotational"]


def beam(release_j=(0, 0, 0, 0, 0, 1), hinge=None, at=0.0, fix_j_rot=(0, 0, 0), q=10.0):
    m = Model("H", "kN m")
    m.add_material("S", E=200e6, nu=.3, weight_density=0, type="Steel")
    m.add_frame_section(FrameSection("Eq", "S", A=.01, I22=1e-4, I33=1e-4, J=1e-4, As2=0, As3=0))
    a, b = m.add_point(0, 0, 0, restraints=FIXED), m.add_point(4, 0, 0, restraints=FIXED)
    f = m.add_frame(a, b, "Eq", name="B")
    f.releases_j = release_j
    f.fixity_j_rot = fix_j_rot
    if hinge is not None:
        m.add_hinge_property(HingeProperty("H", "M3", points=hinge))
        m.assign_hinge("B", "H", at)
    m.add_load_pattern("P", "Other")
    m.add_frame_distributed_load("B", "P", q)
    m.add_linear_static_case("L", {"P": 1})
    return m


def moments(r, case):
    return r.frame_forces_at("B", case, [0.0, 2.0, 4.0]).forces[:, 5]


STRONG = [(0, 1e6), (1, 1e6)]  # a hinge that never yields: the member stays elastic


@pytest.mark.parametrize("geom", GEOMS)
@pytest.mark.parametrize("hinge", [None, STRONG])
def test_a_released_end_stays_released_in_nonlinear_cases(geom, hinge):
    m = beam(hinge=hinge)
    m.add_nonlinear_static_case("N", {"P": 1}, geometric_nonlinearity=geom, n_steps=2)
    r = analyze(m, kernel=SciPyKernel())
    assert moments(r, "L") == pytest.approx([-20.0, 10.0, 0.0], abs=1e-9)
    # (the rigid-plastic hinge has a finite initial stiffness: 1e-3)
    assert moments(r, "N") == pytest.approx([-20.0, 10.0, 0.0], abs=2e-2)  # (was -13.3 / 6.7 / -13.3)
    assert abs(moments(r, "N")[2]) < 1e-9


@pytest.mark.parametrize("geom", ["None", "PDelta"])
def test_a_yielding_hinge_with_the_other_end_pinned(geom):
    """Propped cantilever, plastic hinge at I (My 12 < qL^2/8 = 20): M_I = -12, the rest by
    statics with M_J = 0: mid-span -6 + 20 = 14 kN m."""
    m = beam(hinge=[(0, 12.0), (1, 12.0)])
    m.add_nonlinear_static_case("N", {"P": 1}, geometric_nonlinearity=geom, n_steps=10)
    r = analyze(m, kernel=SciPyKernel())
    tol = 1e-6 if geom == "None" else 2e-2  # (P-Delta: the beam has no axial force - only round-off)
    assert moments(r, "N") == pytest.approx([-12.0, 14.0, 0.0], abs=max(tol, 2e-3))
    h = r.hinge_results("N")[0]
    assert abs(h["Force"]) == pytest.approx(12.0, rel=1e-6)
    # the hinge turns as much as the simple span needs: qL^3/24EI - M L/3EI = 1.3333e-3 - 0.8e-3
    assert abs(h["Deformation"]) == pytest.approx(10 * 4 ** 3 / (24 * 2e4) - 12 * 4 / (3 * 2e4), rel=2e-3)


def test_a_partial_fixity_spring_in_series():
    """k = 3EI/L at J: the linear and the hinged nonlinear member agree."""
    EI, L = 200e6 * 1e-4, 4.0
    m = beam(fix_j_rot=(0, 0, 3 * EI / L), hinge=STRONG)
    m.add_nonlinear_static_case("N", {"P": 1}, geometric_nonlinearity="None", n_steps=2)
    r = analyze(m, kernel=SciPyKernel())
    lin = moments(r, "L")
    assert -20.0 < lin[0] < -13.4 and -13.3 < lin[2] < 0.0  # between pinned and fixed
    assert moments(r, "N") == pytest.approx(lin, abs=2e-2)


def test_a_pinned_brace_with_an_axial_hinge_carries_no_moment():
    """Pushover-type brace: moments released at both ends, a P hinge in it."""
    m = Model("Brace", "kN m")
    m.add_material("S", E=200e6, nu=.3, weight_density=0, type="Steel")
    m.add_frame_section(FrameSection("Eq", "S", A=.01, I22=1e-4, I33=1e-4, J=1e-4, As2=0, As3=0))
    b0, b1 = m.add_point(0, 0, 0, restraints=FIXED), m.add_point(4, 0, 0, restraints=FIXED)
    t0, t1 = m.add_point(0, 0, 3), m.add_point(4, 0, 3)
    for i, j, n in ((b0, t0, "C1"), (b1, t1, "C2"), (t0, t1, "G")):
        m.add_frame(i, j, "Eq", name=n)
    br = m.add_frame(b0, t1, "Eq", name="Br")
    br.releases_i = br.releases_j = (0, 0, 0, 0, 1, 1)
    m.add_hinge_property(HingeProperty("HP", "P", points=[(0, 1e6), (1, 1e6)]))
    m.assign_hinge("Br", "HP", 0.5)
    m.add_load_pattern("W", "Other")
    m.add_point_load(t0, "W", force=(50, 0, 0))
    m.add_linear_static_case("L", {"W": 1})
    m.add_nonlinear_static_case("N", {"W": 1}, geometric_nonlinearity="None", n_steps=2)
    r = analyze(m, kernel=SciPyKernel())
    for c in ("L", "N"):
        f = r.frame_forces_at("Br", c, [0.0, 2.5, 5.0]).forces
        assert np.abs(f[:, 4:6]).max() < 1e-6  # (N: was the moment of a clamped brace)
    nl, li = (r.frame_forces_at("Br", c, [2.5]).forces[0, 0] for c in ("N", "L"))
    assert nl == pytest.approx(li, rel=2e-3)


def test_a_shear_release_on_a_hinged_member_is_refused():
    m = beam(release_j=(0, 1, 0, 0, 0, 0), hinge=STRONG)
    m.add_nonlinear_static_case("N", {"P": 1}, geometric_nonlinearity="None", n_steps=2)
    with pytest.raises(ModelError, match="shear release"):
        analyze(m, kernel=SciPyKernel())
