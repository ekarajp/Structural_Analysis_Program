"""24 Dec 2026 (the owner's ask: "find a way to calculate" from the soil profile): springs of a mat from NIST GCR 12-917-21.
The answers here are worked by hand from the tables, read off the document's own figures, or come from the program's shell
model of a rigid mat on those springs - none from the function being tested."""
import math

import pytest

from structstudio import analyze
from structstudio.model import Model, ShellSection
from structstudio.engine import soil_springs as SS
from structstudio.model.springs import AreaSpringProperty, SoilLayer, SoilProfile


def uniform(G=50000.0, nu=0.25, gamma=9.80665 * 2.0, red=1.0, beta=0.0):
    """kN m: 2 t/m3, G in kPa -> Vs = sqrt(G / 2) m/s."""
    return SoilProfile("U", [SoilLayer("A", 0.0, gamma, shear_modulus=G, poisson=nu)], g_reduction=red, damping_ratio=beta)


def kn():
    return Model("u", "kN m").units


# ------------------------------------------------------------------ the tables, by hand
def test_static_stiffness_by_hand():
    # a square, B = L = 1, G = 1, nu = 0:  3.1 + 1.6;  6.8 + 2.4;  3.73 + 0.27;  3.2 + 0.8
    K = SS.static_stiffness(1.0, 0.0, 1.0, 1.0)
    assert [K[k] for k in ("z", "x", "y", "xx", "yy", "zz")] == pytest.approx([4.7, 4.6, 4.6, 4.0, 4.0, 8.31])
    # L = 16 B (16^0.75 = 8), nu = 1/2 -> 1 / (1 - nu) = 2, B = 3, G = 5:  5 x 3 x 2 x (24.8 + 1.6)
    assert SS.static_stiffness(5.0, 0.5, 3.0, 48.0)["z"] == pytest.approx(792.0)
    # 5 x 27 x 2 x (3.2 x 16 + 0.8)
    assert SS.static_stiffness(5.0, 0.5, 3.0, 48.0)["xx"] == pytest.approx(14040.0)


@pytest.mark.parametrize("r", [1.0, 1.5, 2.0, 3.0, 5.0])
@pytest.mark.parametrize("nu", [0.0, 0.3, 0.45])
def test_against_the_other_solution_of_the_document(r, nu):
    """Gazetas (1991), the other column of Table 2-2a: another author's fit of the same problem.  They agree within 15 %."""
    B, L, G = 1.0, r, 1.0
    Ix, Iy = 4 * B ** 3 * L / 3, 4 * B * L ** 3 / 3
    Ky = 2 * G * L / (2 - nu) * (2 + 2.5 * (B / L) ** 0.85)
    other = {"z": 2 * G * L / (1 - nu) * (0.73 + 1.54 * (B / L) ** 0.75), "y": Ky,
             "x": Ky - 0.2 / (0.75 - nu) * G * L * (1 - B / L),
             "yy": G / (1 - nu) * Iy ** 0.75 * 3 * (L / B) ** 0.15,
             "xx": G / (1 - nu) * Ix ** 0.75 * (L / B) ** 0.25 * (2.4 + 0.5 * B / L)}
    K = SS.static_stiffness(G, nu, B, L)
    for k, v in other.items():
        assert K[k] == pytest.approx(v, rel=0.15), k


def test_the_rigid_circle_of_the_same_area():
    """A square of half side B and the exact rigid punch, 4 G r / (1 - nu), of the same area: 3 to 6 % stiffer (known: the
    corners reach out)."""
    r = 2 / math.sqrt(math.pi)
    ratio = SS.static_stiffness(1.0, 0.3, 1.0, 1.0)["z"] / (4 * r / 0.7)
    assert 1.0 < ratio < 1.06


def test_radiation_damping_as_the_figure_of_the_document_shows():
    """Figure 2-4 (nu = 0.33), read at a0 = 3 and 2 to the width of a line (0.06)."""
    for r, a0, want in ((1.0, 3.0, {"x": 1.09, "yy": 1.0, "xx": 1.0}), (2.0, 3.0, {"x": 1.53, "yy": 2.0}), (2.0, 1.0, {"x": 0.51})):
        _al, be = SS.dynamic(a0, 0.33, 1.0, r)
        for k, v in want.items():
            assert be[k] == pytest.approx(v, abs=0.06), (r, a0, k)
    al, _be = SS.dynamic(3.0, 0.33, 1.0, 1.0)
    assert al["x"] == 1.0 and al["yy"] == pytest.approx(0.55, abs=0.03)
    al, be = SS.dynamic(0.0, 0.33, 1.0, 2.0)
    assert set(al.values()) == {1.0} and set(be.values()) == {0.0}  # (static: nothing of it)


# ------------------------------------------------------------------ the layered ground
def test_the_mean_velocity_is_by_travel_time():
    """2 m at 100 m/s and 1 m at 200 m/s under the base: 3 / (0.02 + 0.005) = 120 m/s; densities and Poisson's ratios by
    thickness."""
    g = 9.80665
    p = SoilProfile("P", [SoilLayer("fill", 1.0, 15 * g / 10, shear_wave_velocity=60.0, poisson=0.2),
                          SoilLayer("soft", -1.0, 1.6 * g, shear_wave_velocity=100.0, poisson=0.45),
                          SoilLayer("sand", -3.0, 1.9 * g, shear_wave_velocity=200.0, poisson=0.3)])
    q = SS.ground(p, kn(), -1.0, 3.0)
    assert q.vs == pytest.approx(120.0) and q.rho == pytest.approx(1700.0) and q.nu == pytest.approx(0.40)
    assert [(a, round(h, 9)) for a, h, _v in q.used] == [("soft", 2.0), ("sand", 1.0)]
    assert q.g0 == pytest.approx(1700 * 120 ** 2)


def test_the_depth_counted_is_that_of_each_movement():
    """12 x 3 m: B = 1.5, L = 6: z_p = 3.0 m for translation; the fast layer 3 m down does not count for it - it does for
    rocking about the short axis, z_p = (1.5 x 216)^1/4 = 4.243 m."""
    g = 9.80665
    p = SoilProfile("P", [SoilLayer("a", 0.0, 2 * g, shear_wave_velocity=100.0, poisson=0.3),
                          SoilLayer("b", -3.0, 2 * g, shear_wave_velocity=400.0, poisson=0.3)], damping_ratio=0.0)
    r = SS.foundation(p, kn(), 12.0, 3.0, 0.0)
    G1 = 2000 * 100.0 ** 2
    assert r.ground.depth == pytest.approx(3.0) and r.g == pytest.approx(G1)
    assert r.total["z"] == pytest.approx(G1 * 1.5 / 0.7 * (3.1 * 4 ** 0.75 + 1.6))
    zp = 324 ** 0.25
    G2 = 2000 * (zp / (3 / 100 + (zp - 3) / 400)) ** 2
    assert r.total["yy"] == pytest.approx(G2 * 1.5 ** 3 / 0.7 * (3.73 * 4 ** 2.4 + 0.27))
    assert any("2 times faster" in t for t in r.notes)


def test_reduction_embedment_period_and_the_side_that_is_long():
    a = SS.foundation(uniform(), kn(), 8.0, 8.0, 0.0)
    b = SS.foundation(uniform(red=0.4), kn(), 8.0, 8.0, 0.0)
    assert [y / x for x, y in zip(a.k, b.k)] == pytest.approx([0.4] * 3)
    c = SS.foundation(uniform(), kn(), 8.0, 8.0, 0.0, embed=4.0)  # D / B = 1: 1 + 0.25 + 0.25
    assert c.k[2] / a.k[2] == pytest.approx(1.5) and c.k[:2] == a.k[:2]  # (the walls' share is not put under the mat)
    e, f = SS.foundation(uniform(), kn(), 12.0, 6.0, 0.0), SS.foundation(uniform(), kn(), 6.0, 12.0, 0.0)
    assert e.k[0] == f.k[1] and e.k[1] == f.k[0] and e.k[2] == f.k[2] and e.k[1] > e.k[0]


def test_the_dashpot_is_the_wave_going_down():
    """At a high frequency a mat is a wall of waves: c per area -> rho V (V = Vs sideways, psi Vs down), whatever its shape."""
    p = uniform(G=50000.0, nu=0.25)
    rho_vs = 2.0 * math.sqrt(50000.0 / 2.0)  # kN s / m3
    r = SS.foundation(p, kn(), 10.0, 10.0, 0.0, period=0.5)
    assert r.c[0] / 1000 == pytest.approx(rho_vs) and r.c[1] == r.c[0]
    psi = math.sqrt(2 * 0.75 / 0.5)
    cz = r.c[2] / 1000 / (psi * rho_vs)
    assert 0 < cz < 1 and any(f"x {cz:.2f}" in t for t in r.notes)  # (lowered for rocking, and said)
    s = SS.foundation(uniform(beta=0.05), kn(), 10.0, 10.0, 0.0, period=0.5)
    assert (s.c[0] - r.c[0]) * 2 * math.pi / 0.5 == pytest.approx(2 * 0.05 * s.k[0])  # (the soil's own damping beside it)


@pytest.mark.parametrize("ryy, rxx, Re", [(2.5, 2.5, 0.3), (1.8, 2.6, 0.4), (3.0, 1.4, 0.2)])
def test_strips_give_both_rocking_stiffnesses(ryy, rxx, Re):
    """Integrated piece by piece, x and y from 0 to 1; and in one direction alone it is Eq. 2-21."""
    a, b = SS.strips(ryy, rxx, Re)
    n = 400
    Iy = Ix = 0.0
    for i in range(n):
        x = (i + 0.5) / n
        for j in range(n):
            y = (j + 0.5) / n
            f = 1 + (a - 1) * (x > 1 - Re) + (b - 1) * (y > 1 - Re)
            Iy += f * x * x / n / n
            Ix += f * y * y / n / n
    assert 3 * Iy == pytest.approx(ryy, rel=1e-4) and 3 * Ix == pytest.approx(rxx, rel=1e-4)
    t = (1 - Re) ** 3
    one = (ryy - t) / (1 - t)
    assert 1 + (one - 1) * (1 - t) == pytest.approx(ryy)


# ------------------------------------------------------------------ in the program: a rigid mat on them
def _mat(r, k, L1, L2, Re=None):
    """A mat as good as rigid on area springs ``k`` [N/m3 -> kN/m3], with the strips cut as the window says."""
    m = Model("mat", "kN m")
    m.add_material("C", E=1e12, nu=0.2, weight_density=0.0)
    m.add_shell_section(ShellSection("S", "C", thickness=1.0))
    m.add_load_pattern("Z", "Other"), m.add_load_pattern("MY", "Other"), m.add_load_pattern("MX", "Other")
    for c in ("Z", "MY", "MX"):
        m.add_linear_static_case(c)

    def cuts(length):
        h = length / 2
        return [-h, h] if Re is None else [-h, -h * (1 - Re), h * (1 - Re), h]
    X, Y = cuts(L1), cuts(L2)
    for i, x in enumerate(X):
        for j, y in enumerate(Y):
            m.add_point(x, y, 0.0, name=f"P{i}{j}")
    long1 = L1 >= L2
    for i in range(len(X) - 1):
        for j in range(len(Y) - 1):
            ox, oy = Re is not None and i != 1, Re is not None and j != 1
            f = 1.0 if not (ox or oy) else r.corners if ox and oy else (r.ends if ox == long1 else r.sides)
            n = f"AS{i}{j}"
            m.area_spring_properties[n] = AreaSpringProperty(n, (k[0] / 1000, k[1] / 1000, k[2] * f / 1000))
            a = m.add_area([f"P{i}{j}", f"P{i + 1}{j}", f"P{i + 1}{j + 1}", f"P{i}{j + 1}"], "S", name=f"M{i}{j}", type="Floor")
            a.mesh_divisions = (max(4, round(48 * (X[i + 1] - X[i]) / L1)), max(4, round(48 * (Y[j + 1] - Y[j]) / L2)))
            a.spring_property = n
    ends = (f"P0{0}", f"P{len(X) - 1}{0}", f"P0{len(Y) - 1}", f"P{len(X) - 1}{len(Y) - 1}")
    for n, (sx, sy) in zip(ends, ((-1, -1), (1, -1), (-1, 1), (1, 1))):
        m.add_point_load(n, "Z", force=(0, 0, -250.0))
        m.add_point_load(n, "MY", force=(0, 0, -sx * 250.0 / (L1 / 2)))  # (a moment of 1000 kNm about Y)
        m.add_point_load(n, "MX", force=(0, 0, sy * 250.0 / (L2 / 2)))
    res = analyze(m)
    d = {c: [res.joint_displacement(n, c)[2] for n in ends] for c in ("Z", "MY", "MX")}
    return (1000 / -(sum(d["Z"]) / 4), 1000 * L1 / (d["MY"][0] - d["MY"][1]), 1000 * L2 / (d["MX"][2] - d["MX"][0]))


@pytest.mark.parametrize("L1, L2", [(12.0, 8.0), (8.0, 12.0)])
def test_a_rigid_mat_in_the_program_gives_the_stiffness_back(L1, L2):
    prof = uniform()
    even, st = SS.foundation(prof, kn(), L1, L2, 0.0), SS.foundation(prof, kn(), L1, L2, 0.0, Re=0.4)
    G, B, L = 50000.0, 4.0, 6.0  # (by hand, kN and m)
    Kz = G * B / 0.75 * (3.1 * 1.5 ** 0.75 + 1.6)
    Kyy = G * B ** 3 / 0.75 * (3.73 * 1.5 ** 2.4 + 0.27)  # the long way
    Kxx = G * B ** 3 / 0.75 * (3.2 * 1.5 + 0.8)
    z, r1, r2 = _mat(even, even.k, L1, L2)
    assert z == pytest.approx(Kz, rel=2e-3)
    long_, short = (r1, r2) if L1 > L2 else (r2, r1)
    assert long_ / Kyy == pytest.approx(even.even[0], rel=0.01) and short / Kxx == pytest.approx(even.even[1], rel=0.01)
    assert any("rocking stiffness" in t for t in even.notes) and long_ < 0.7 * Kyy  # (even springs: too soft, and said)
    z, r1, r2 = _mat(st, st.k, L1, L2, 0.4)
    long_, short = (r1, r2) if L1 > L2 else (r2, r1)
    assert long_ == pytest.approx(Kyy, rel=0.01) and short == pytest.approx(Kxx, rel=0.01)
    assert z == pytest.approx(Kz * st.vertical, rel=2e-3) and st.vertical > 1.3  # (stiffer down than it is: said)


def test_the_same_ground_in_other_units():
    a = SS.foundation(uniform(), kn(), 12.0, 8.0, -0.0, period=0.8, Re=0.3)
    u = Model("u", "kip ft").units
    ft, kip = 0.3048, 4.4482216152605
    p = SoilProfile("U", [SoilLayer("A", 0.0, 9.80665 * 2.0 * ft ** 3 / kip, shear_modulus=50000 * ft ** 2 / kip, poisson=0.25)],
                    damping_ratio=0.0)
    b = SS.foundation(p, u, 12 / ft, 8 / ft, 0.0, period=0.8, Re=0.3)
    assert b.k == pytest.approx(a.k, rel=1e-9) and b.c == pytest.approx(a.c, rel=1e-9) and b.corners == pytest.approx(a.corners)


# ------------------------------------------------------------------ what is not there is asked for
@pytest.mark.parametrize("change, args, words", [
    ({}, (0.0, 8.0, 0.0), "side along local 1"), ({}, (8.0, 8.0, 5.0), "above the top of the soil"),
    ({"unit_weight": None}, (8.0, 8.0, 0.0), "unit weight"), ({"shear_modulus": None}, (8.0, 8.0, 0.0), "G or Vs"),
    ({"poisson": None}, (8.0, 8.0, 0.0), "Poisson")])
def test_what_is_missing_is_said(change, args, words):
    p = uniform()
    for k, v in change.items():
        setattr(p.layers[0], k, v)
    with pytest.raises(ValueError, match=words):
        SS.foundation(p, kn(), *args)
    with pytest.raises(ValueError, match="no layer"):
        SS.foundation(SoilProfile("E"), kn(), 8.0, 8.0, 0.0)
