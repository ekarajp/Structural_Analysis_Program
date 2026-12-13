"""Codex QA report Recheck-1853 (12 Dec 2026): CA04 - a response spectrum on a structure whose
joint slides on a track turned in plan gave the wrong response when the joint's masses along X
and Y differ (reproduced on 13 Dec, then fixed).

One degree of freedom, so the answer is closed form: the top of a column (rotation held, the
same stiffness k = 12 EI / L^3 every way) slides along v = (cos a, sin a) with masses (mx, my)
along the global axes.  Generalized mass v.M.v; a spectrum Sa along X loads the mode by
v.M.ex = mx cos a - not by (v.M.v) cos a, as the program did.  The displacement is
v (mx cos a) Sa / k for X and v (my sin a) Sa / k for Y: at 45 degrees with 4 t along X and
none along Y, 2.970 mm (both components) for X and nothing for Y - it gave 1.485 mm for both."""
import math

import numpy as np
import pytest

from structstudio import Model, analyze
from structstudio.model import FIXED, FrameSection

E, I, L, SA = 200e6, 0.0002, 6.0, 3.3
K = 12 * E * I / L ** 3


def rail(theta: float, mx: float, my: float, local: bool = True) -> Model:
    m = Model("rail", "kN m")
    m.add_material("S", E=E, nu=0.3, weight_density=0)
    m.add_frame_section(FrameSection.general("F", "S", A=0.02, I33=I, I22=I, J=0.0003))
    m.add_point(0, 0, 0, name="B", restraints=FIXED)
    if local:
        pt = m.add_point(0, 0, L, name="T", mass=(mx, my, 0.0), restraints=(False, True, True, True, True, True))
        pt.local_axes = (float(theta), 0.0, 0.0)
    else:  # (the same track along a global axis, without local axes)
        free = (False, True) if theta == 0 else (True, False)
        m.add_point(0, 0, L, name="T", mass=(mx, my, 0.0), restraints=free + (True, True, True, True))
    m.add_frame("B", "T", "F", name="C", type="Column", auto_end_offsets=False)
    m.add_modal_case("Modal", max_modes=1)
    m.add_spectrum_function("Sa", [0.0, 3], [1.0, 1.0])
    for i in (1, 2):
        m.add_response_spectrum_case(f"R{i}", "Modal", [(f"U{i}", "Sa", SA)], modal_combination="SRSS")
        m.add_linear_static_case(f"F{i}", {}, acceleration_loads={("UX", "UY")[i - 1]: SA / 9.80665})
    return m


@pytest.mark.parametrize("theta", [0.0, 30.0, 45.0, 60.0, 90.0])
@pytest.mark.parametrize("mx,my", [(4.0, 4.0), (4.0, 8.0), (4.0, 0.0), (0.0, 4.0), (1.0, 9.0)])
def test_ca04_spectrum_on_a_turned_track_with_unequal_masses(theta, mx, my):
    a = math.radians(theta)
    v = np.array([math.cos(a), math.sin(a)])
    M = np.array([mx, my])
    gen = float(v * M @ v)
    if gen < 1e-9:
        pytest.skip("no mass along the track: no mode")
    r = analyze(rail(theta, mx, my))
    assert r.modal("Modal").periods[0] == pytest.approx(2 * math.pi * math.sqrt(gen / K), rel=1e-9)
    for i in (1, 2):
        want = np.abs(v * v[i - 1]) * M[i - 1] * SA / K  # (m)
        for case in (f"R{i}", f"F{i}"):  # (one mode: the spectrum is the static acceleration load's)
            got = np.abs(r.joint_displacement("T", case)[:2])
            assert got == pytest.approx(want, rel=1e-8, abs=1e-12), (case, got * 1000, want * 1000)
        # the base reaction is the column's shear k u.  (With unequal masses the inertia M u w^2
        # is not along the track; its part across it goes into the track.  As for mass at any
        # restrained direction, that part is not in the reactions reported - a convention kept.)
        base = np.abs(np.asarray(r.base_reaction_envelope(f"R{i}").max, float)[:2])
        assert base == pytest.approx(K * want, rel=1e-7, abs=1e-9)


def test_ca04_the_reported_case_and_the_mass_the_mode_carries():
    r = analyze(rail(45.0, 4.0, 0.0))
    assert np.abs(r.joint_displacement("T", "R1")[:2]) * 1000 == pytest.approx([2.970, 2.970], abs=5e-4)
    assert np.abs(r.joint_displacement("T", "R2")[:2]) * 1000 == pytest.approx([0.0, 0.0], abs=1e-9)
    # all the mass that can move along X is in the one mode (with the load right and the old
    # measure of that mass it would read 400 %); nothing moves for Y
    cr = r.engine.results["R1"]
    assert cr.mass_coverage["U1"] == pytest.approx(1.0, rel=1e-9)
    assert not any("below" in w for w in cr.warnings)
    assert r.engine.results["R2"].mass_coverage["U2"] is None


@pytest.mark.parametrize("theta", [0.0, 90.0])
def test_ca04_a_track_along_a_global_axis_is_the_same_with_and_without_local_axes(theta):
    a, b = analyze(rail(theta, 4.0, 8.0)), analyze(rail(theta, 4.0, 8.0, local=False))
    assert a.modal("Modal").periods[0] == pytest.approx(b.modal("Modal").periods[0], rel=1e-10)
    for case in ("R1", "R2"):
        assert np.abs(a.joint_displacement("T", case)[:2]) == pytest.approx(
            np.abs(b.joint_displacement("T", case)[:2]), rel=1e-9, abs=1e-12)


def test_ca04_modal_time_history_takes_the_same_load_as_the_spectrum():
    """The modal time history's ground load of the mode is v.M.e too (the same line of code as the
    spectrum's): under a constant ground acceleration along X the top swings about its static
    place v (mx cos a) a / k - at most twice that (undamped), never the old half of it."""
    from structstudio.engine import assembly  # noqa: F401  (the fix is in without_restrained)
    m = rail(45.0, 4.0, 0.0)
    asm_r = analyze(m)
    eng = asm_r.engine
    Mf = eng.asm.mass_full()
    r = eng.asm.without_restrained(eng.asm.influence_vector_full("UX"), Mf)
    b = 6 * [n.id for n in eng.am.nodes if n.local_axes is not None][0]
    assert r[b:b + 2] == pytest.approx([1.0, 1.0])  # (v (v.M.ex) / (v.M.v) = (1, 1) for 45 deg, (4, 0))
    plain = eng.asm.without_restrained(eng.asm.influence_vector_full("UX"))
    assert plain[b:b + 2] == pytest.approx([0.5, 0.5])  # (the projection alone: what it used)
    same = rail(45.0, 4.0, 4.0)
    e2 = analyze(same).engine
    M2 = e2.asm.mass_full()
    assert e2.asm.without_restrained(e2.asm.influence_vector_full("UX"), M2) == pytest.approx(
        e2.asm.without_restrained(e2.asm.influence_vector_full("UX")))  # (equal masses: nothing changes)
