"""Codex QA report Recheck-1853 (12 Dec 2026): ENG01 and CA03, reproduced on 13 Dec, then fixed.

ENG01  The member forces of a P-Delta case were those of the elastic stiffness alone: a
       cantilever column under 2200 kN and 8 kN sideways had a moment of 16.6 kN-m at its free
       end, 226.4 at the base (the reaction: 202.9) and a storey shear of 35 kN.
CA03   A member pinned at an end by a release, with a load on its span, answered 0.7 - 2 % off
       the same member on a joint free to turn: its fixed-end forces went through the elastic
       stiffness alone.

Independent answers: statics (the base moment is H L + P delta + the span load's; the shear in
a storey is what is applied above it; a free end has no moment) and the exact stability
functions of a beam-column, which the divided member converges to."""
import math

import numpy as np
import pytest

from structstudio import Model, analyze
from structstudio.model import FIXED, FrameSection

E, I, L = 200e6, 0.0002, 6.0


def column(P=2200.0, H=8.0, n=1, release=False, w=0.0, plane="X", rigid_j=0.0):
    """A cantilever column of ``n`` pieces: P down and H sideways at the top, ``w`` along the
    height; the top held against turning (``release``: then the member is pinned to it)."""
    m = Model("column", "kN m")
    m.add_material("S", E=E, nu=0.3, weight_density=0)
    m.add_frame_section(FrameSection.general("Q", "S", A=0.02, I33=I, I22=I, J=0.0003))
    m.add_load_pattern("W", "Other", self_weight_multiplier=0)
    m.add_pdelta_case("PD", {"W": 1.0})
    m.add_story("Base", 0)
    m.add_story("Top", L, L)
    names = []
    for i in range(n + 1):
        top = i == n
        rest = FIXED if i == 0 else ((False, False, False, True, release and top, True) if plane == "X" else
                                     (False, False, False, release and top, True, True))
        if 0 < i:
            rest = tuple(r or (k == (1 if plane == "X" else 0)) for k, r in enumerate(rest))
        names.append(m.add_point(0, 0, L * i / n, name=f"N{i}", restraints=rest).name)
    for i in range(n):
        f = m.add_frame(names[i], names[i + 1], "Q", name=f"C{i + 1}", type="Column", auto_end_offsets=False)
        if release and i == n - 1:
            f.releases_j = (False, False, False, False, True, True)
        if rigid_j and i == n - 1:
            f.end_offset_j, f.rigid_factor = rigid_j, 1.0
    force = (H, 0, -P) if plane == "X" else (0, H, -P)
    m.add_point_load(names[-1], "W", force=force)
    if w:
        for i in range(n):
            m.add_frame_distributed_load(f"C{i + 1}", "W", w, direction=plane)
    return m


def exact_tip(P, H):
    """Tip deflection of a cantilever beam-column (compression P, tip load H), exact:
    delta = H (tan kL - kL) / (k P), k = sqrt(P / EI)."""
    k = math.sqrt(P / (E * I))
    return H * (math.tan(k * L) - k * L) / (k * P)


# ------------------------------------------------------------------ ENG01
@pytest.mark.parametrize("plane", ["X", "Y"])
@pytest.mark.parametrize("n", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("kernel", ["default", "scipy"])
def test_eng01_member_forces_of_a_pdelta_case_balance_the_joints(n, plane, kernel):
    from structstudio.engine.kernel import SciPyKernel
    P, H = 2200.0, 8.0
    m = column(P, H, n, plane=plane)
    r = analyze(m) if kernel == "default" else analyze(m, kernel=SciPyKernel())
    k = 0 if plane == "X" else 1
    delta = float(r.joint_displacement(f"N{n}", "PD")[k])
    base = r.frame_end_forces("C1", "PD")[0]
    top = r.frame_end_forces(f"C{n}", "PD")[1]
    want = H * L + P * delta  # (statics of the deflected column)
    moment = 5 if plane == "X" else 4  # (M3 for bending in X with the default column axes, M2 in Y)
    # the base moment is the reaction's, the free top has none (it was 226.4 and 16.6 for n = 1)
    assert abs(base[moment]) == pytest.approx(want, rel=1e-9)
    assert abs(top[moment]) < 1e-7 * want
    # the shear is the load applied, in every piece and at the base (it was 34.97 kN)
    for i in range(1, n + 1):
        ef = r.frame_end_forces(f"C{i}", "PD")
        assert max(abs(abs(ef[:, 1 if plane == "X" else 2]) - H).max(), 0.0) < 1e-7 * H
        assert ef[:, 0] == pytest.approx([-P, -P], rel=1e-9)
    shears = r.story_shears("PD")
    assert shears and abs(shears[0]["VX" if plane == "X" else "VY"]) == pytest.approx(H, rel=1e-9)
    # and the deflection is the beam-column's as the member is divided: 2.3 % short with one
    # piece (at P / Pcr = 0.8 - the cubic element's own error), 2e-3 with two, 1e-5 with eight
    assert delta == pytest.approx(exact_tip(P, H), rel={1: 2.5e-2, 2: 2e-3, 4: 2e-4, 8: 1e-5, 16: 1e-6}[n])


def test_eng01_the_moment_along_the_member_carries_p_delta_and_meets_both_ends():
    """M(x) = H (L - x) + P (delta - v(x)): with the member in eight pieces the stations of
    every piece follow it and its two ends are the joints' moments."""
    P, H, n = 2200.0, 8.0, 8
    m = column(P, H, n)
    r = analyze(m)
    v = [float(r.joint_displacement(f"N{i}", "PD")[0]) for i in range(n + 1)]
    for i in range(1, n + 1):
        t = r.frame_forces_at(f"C{i}", "PD", np.array([0.0, 0.5, 1.0]) * L / n)
        M = np.abs(np.asarray(t.forces)[:, 5])
        x0, x1 = L * (i - 1) / n, L * i / n
        assert M[0] == pytest.approx(H * (L - x0) + P * (v[n] - v[i - 1]), rel=1e-8, abs=1e-6)
        assert M[2] == pytest.approx(H * (L - x1) + P * (v[n] - v[i]), rel=1e-8, abs=1e-6)
        ends = np.abs(r.frame_end_forces(f"C{i}", "PD")[:, 5])
        assert M[[0, 2]] == pytest.approx(ends, rel=1e-8, abs=1e-6)  # (the stations meet the end forces)
        assert min(M[0], M[2]) - 1e-6 <= M[1] <= max(M[0], M[2]) + 1e-6
    one = analyze(column(P, H, 1))
    t = np.abs(np.asarray(one.frame_forces_at("C1", "PD", np.array([0.0, L])).forces)[:, 5])
    assert t == pytest.approx(np.abs(one.frame_end_forces("C1", "PD")[:, 5]), rel=1e-9, abs=1e-7)
    assert np.abs(np.asarray(one.frame_forces_at("C1", "PD", np.array([0.0, 0.5, 1.0]) * L).forces)[:, 1]) \
        == pytest.approx([H, H, H], rel=1e-9)


def test_eng01_without_axial_force_and_in_linear_cases_nothing_changes():
    m = column(0.0, 8.0, 2)
    m.add_linear_static_case("LS", {"W": 1.0})
    r = analyze(m)
    for case in ("PD", "LS"):
        assert abs(r.frame_end_forces("C1", case)[0, 5]) == pytest.approx(48.0, rel=1e-9)
        assert abs(r.frame_end_forces("C2", case)[1, 5]) < 1e-9
    assert getattr(r.case_results["LS"], "geo_axial", None) is None if hasattr(r, "case_results") else True


def test_eng01_a_case_on_the_pdelta_stiffness_balances_too():
    """A linear case with 'stiffness from' the P-Delta case: its member forces are those of that
    stiffness (the lateral load's own shear, a free end without moment)."""
    m = column(2200.0, 0.0, 4)
    m.add_load_pattern("H", "Other", self_weight_multiplier=0)
    m.add_point_load("N4", "H", force=(5.0, 0, 0))
    m.add_linear_static_case("LAT", {"H": 1.0}).stiffness_from = "PD"
    r = analyze(m)
    delta = float(r.joint_displacement("N4", "LAT")[0])
    assert delta == pytest.approx(exact_tip(2200.0, 5.0), rel=2e-3)
    assert abs(r.frame_end_forces("C1", "LAT")[0, 5]) == pytest.approx(5.0 * L + 2200.0 * delta, rel=1e-8)
    assert abs(r.frame_end_forces("C4", "LAT")[1, 5]) < 1e-6
    assert np.abs(r.frame_end_forces("C2", "LAT")[:, 1]) == pytest.approx([5.0, 5.0], rel=1e-8)


# ------------------------------------------------------------------ CA03
@pytest.mark.parametrize("P", [0.0, 600.0, 1300.0, 2200.0])
@pytest.mark.parametrize("w,H", [(0.0, 8.0), (4.0, 0.0), (4.0, 8.0), (-3.0, 5.0)])
def test_ca03_a_released_end_answers_as_a_joint_free_to_turn(P, w, H):
    """The column's top held against turning with the member released there (a pin in the
    member) is the same structure as the top joint free to turn: the same deflection, base
    moment and reaction - with loads on the span too (they were 0.7 - 2 % apart)."""
    a = analyze(column(P, H, 1, release=False, w=w))  # (the joint turns: no restraint, no release)
    m = column(P, H, 1, release=True, w=w)
    b = analyze(m)
    ua, ub = (float(x.joint_displacement("N1", "PD")[0]) for x in (a, b))
    assert ub == pytest.approx(ua, rel=1e-9, abs=1e-12)
    fa, fb = a.frame_end_forces("C1", "PD"), b.frame_end_forces("C1", "PD")
    assert fb[0, 5] == pytest.approx(fa[0, 5], rel=1e-9, abs=1e-9)
    assert abs(fb[1, 5]) < 1e-7 and abs(fa[1, 5]) < 1e-7
    # statics: the base moment is the loads' about the base and P times the tip deflection (the
    # distributed load's own P-delta along the height is in the element's stiffness: within 2 %)
    assert abs(fb[0, 5]) == pytest.approx(abs(H * L + w * L * L / 2 + P * ub), rel=2e-2)
    ra, rb = a.joint_reaction("N0", "PD"), b.joint_reaction("N0", "PD")
    assert np.asarray(rb, float) == pytest.approx(np.asarray(ra, float), rel=1e-9, abs=1e-8)
    assert rb[0] == pytest.approx(-(H + w * L), rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("n", [1, 2, 4, 8, 16])
def test_ca03_divided_members_with_span_load_converge_to_statics(n):
    """Uniform load and axial force on the divided column: the base shear is the load, the base
    moment its statics with P delta - whatever the number of pieces."""
    P, w = 1300.0, 4.0
    r = analyze(column(P, 0.0, n, release=True, w=w))
    v = [float(r.joint_displacement(f"N{i}", "PD")[0]) for i in range(n + 1)]
    base = r.frame_end_forces("C1", "PD")[0]
    assert abs(base[1]) == pytest.approx(w * L, rel=1e-9)
    # moment at the base: the load's about the base + P (tip deflection); the load's own part is
    # exact with the pieces' consistent loads, the P delta part from the joints
    assert abs(base[5]) == pytest.approx(w * L * L / 2 + P * v[n], rel=3e-3 if n == 1 else 1e-3)
    assert abs(r.frame_end_forces(f"C{n}", "PD")[1, 5]) < 1e-6
