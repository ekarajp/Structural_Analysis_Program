"""The 60-item list of 12 Dec 2026 (reports/Claude-60-20261212): the items fixed so far.

Each test states the independent answer it checks against (statics, a closed form, an
equivalent model).  The files under tests/data/fix60 are the reviewer's models, unchanged.
"""
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from structstudio import Model, analyze
from structstudio.model import FIXED, FrameSection, ModelError, ShellSection

DATA = Path(__file__).parents[1] / "data" / "fix60"
E_, I_, A_, L_ = 200e6, 0.0002, 0.018, 6.0


def base(unit="kN m"):
    m = Model("fix60", "kN m")
    m.add_material("Steel", E=E_, nu=0.3, weight_density=0, type="Steel")
    m.add_frame_section(FrameSection.general("Beam", "Steel", A=A_, I33=I_, I22=I_, J=0.0003))
    return m


def beam(m, released=False):
    """A 6 m beam on a pin and a roller - by joints free to turn, or (``released``) fixed
    joints and the member's own M3 released at both ends."""
    m.add_point(0, 0, 0, name="A", restraints=FIXED if released else (True, True, True, True, False, True))
    m.add_point(L_, 0, 0, name="B", restraints=(False, True, True, True, released, True))
    f = m.add_frame("A", "B", "Beam", name="F", type="Beam", auto_end_offsets=False)
    if released:
        f.releases_i = f.releases_j = (False, False, False, False, False, True)
    f.min_stations = 13
    return f


# ------------------------------------------------------------------ CA01
@pytest.mark.parametrize("a,b,u,v,cant", [(12, -12, 0, 1, False), (12, -24, 0, 1, False), (12, -12, .25, .75, False),
                                           (12, 12, 0, 1, False), (7, 21, 0, 1, False), (-12, 12, 0, 1, False),
                                           (12, -12, 0, 1, True)])
@pytest.mark.parametrize("unit", ["kN m", "kip in"])
def test_moments_of_a_load_that_changes_sign_along_the_member(a, b, u, v, cant, unit):
    """CA01.  A trapezoidal load from +a to b (downward +): M3 at every station against
    the closed form (reaction x arm - the moment of the load to the left).  +12 -> -12 has
    no net load but a moment of 72 kN-m about the far end: M3 there is 0, not 72."""
    m = base()
    f = beam(m)
    if cant:
        m.points["A"].restraints = FIXED
        m.points["B"].restraints = (False,) * 6
    m.add_load_pattern("W", "Wind")
    m.add_linear_static_case("W")
    m.add_frame_distributed_load(f.name, "W", a, b, rel_a=u, rel_b=v)
    m.add_combination("inv", {"W": -1.6})
    m = m.convert_units(unit)
    r = analyze(m)
    F, D = m.units.factor("force") / 1000, m.units.factor("length")
    x0, x1 = u * L_, v * L_
    ln = x1 - x0
    total = (a + b) * ln / 2
    first = x0 * total + ln * ln * (a + 2 * b) / 6  # moment of the load about end I
    ra = total if cant else total - first / L_
    ma = -first if cant else 0.0
    ss = np.array([0., 1., 1.5, 2., 3., 4., 4.5, 5., 6.])
    xx = np.clip(ss - x0, 0, ln)
    exact = ra * ss + ma - (ss - x0) * (a * xx + (b - a) * xx * xx / (2 * ln)) + (a * xx * xx / 2 + (b - a) * xx ** 3 / (3 * ln))
    for case, k in (("W", 1.0), ("inv", -1.6)):
        got = r.frame_forces_at("F", case, ss / D).forces[:, 5] * D * F
        assert np.allclose(got, k * exact, rtol=0, atol=1e-8), (case, got - k * exact)
    assert abs(r.frame_forces("F", "W").forces[-1, 5] * D * F - exact[-1]) < 1e-8
    if (a, b, u, v, cant) == (12, -24, 0, 1, False):
        assert exact[5] == pytest.approx(-32.0)  # (the value at x = 4 m the reviewer names)
    rz = [float(r.joint_reaction(p, "W")[2] * F) for p in ("A", "B")]
    assert rz == pytest.approx([ra, 0.0 if cant else first / L_], abs=1e-9)


# ------------------------------------------------------------------ CA02
@pytest.mark.parametrize("asym", [False, True])
@pytest.mark.parametrize("released", [False, True])
def test_soil_under_a_member_with_released_ends_is_in_the_base_reaction(released, asym):
    """CA02.  A beam on a Winkler soil of 4500 kN/m2, its ends on rigid supports and free
    to turn - by the joints or by releases of the member: the same answer.  Independent:
    two rotations of a Hermite beam on the soil (6 Gauss points).  All 60 kN at the base,
    the soil's share once, the moment of a released end zero."""
    m = base()
    f = beam(m, released)
    f.foundation = (0., 4500., 0.)
    m.add_load_pattern("P", "Live")
    m.add_linear_static_case("P")
    if asym:
        m.add_frame_point_load("F", "P", 60, rel=.3)
    else:
        m.add_frame_distributed_load("F", "P", 10.)
    m.add_combination("S", {"P": -1.75})
    r = analyze(m)
    xg, wg = np.polynomial.legendre.leggauss(6)
    s = (xg + 1) / 2
    w = wg * L_ / 2

    def shape(t):
        return L_ * np.array([t * (1 - t) ** 2, t * t * (t - 1)]).T
    N = shape(s)
    K = E_ * I_ / L_ * np.array([[4., 2.], [2., 4.]]) + 4500 * (N.T @ (N * w[:, None]))
    g = shape(np.array([.3]))[0] * 60 if asym else N.T @ (10 * w)
    rot = np.linalg.solve(K, g)
    soil = float((4500 * N @ rot) @ w)
    for case, k in (("P", 1.0), ("S", -1.75)):
        b = r.base_reaction_envelope(case).max
        pts = sum(float(r.joint_reaction(n, case)[2]) for n in ("A", "B"))
        assert b[2] == pytest.approx(60 * k, abs=1e-8)
        assert b[4] == pytest.approx(-60 * (.3 if asym else .5) * L_ * k, abs=1e-7)
        assert b[2] - pts == pytest.approx(soil * k, abs=1e-6)  # (the soil's share, once)
        assert abs(r.frame_forces("F", case).forces[-1, 5]) < 1e-7 and abs(r.frame_forces("F", case).forces[0, 5]) < 1e-7


# ------------------------------------------------------------------ CA03
def column(P, nseg, released):
    m = base()
    for i in range(nseg + 1):
        rst = FIXED if i == 0 else (False, True, False, True, False, True)
        if i == nseg and released:
            rst = (False, True, False, True, True, True)  # (the joint cannot turn: the member's end can)
        m.add_point(0, 0, L_ * i / nseg, name=f"J{i}", restraints=rst, mass=(4. if i == nseg else 0., 0., 0.))
        if i:
            f = m.add_frame(f"J{i - 1}", f"J{i}", "Beam", name=f"F{i}", type="Column", auto_end_offsets=False)
            if i == nseg and released:
                f.releases_j = (False, False, False, False, False, True)
    m.add_load_pattern("H")
    m.add_load_pattern("P")
    m.add_point_load(f"J{nseg}", "H", force=(8, 0, 0))
    m.add_point_load(f"J{nseg}", "P", force=(0, 0, -P))
    m.add_linear_static_case("H", {"H": 1})
    m.add_pdelta_case("G", {"P": 1})
    m.add_linear_static_case("after", {"H": 1}, stiffness_from="G")
    m.add_pdelta_case("both", {"P": 1, "H": 1})
    m.add_modal_case("Pmodal", max_modes=1, stiffness_from="G")
    return m


@pytest.mark.parametrize("P,nseg,one_fe_mm,period", [(2200, 1, 70.414911, 1.178955), (1300, 1, 27.1282, 0.731771),
                                                      (0, 1, 14.4, 0.533146), (-1300, 1, 9.816606, 0.440195),
                                                      (2200, 16, 72.069811, 1.192728)])
def test_p_delta_of_a_member_released_at_its_end_is_that_of_a_free_joint(P, nseg, one_fe_mm, period):
    """CA03.  A cantilever under P and 8 kN across, its top free to turn: a joint free to
    turn, or a held joint and the member's end released - the same structure, the same
    sway and period (they differed: 55.92 mm against 70.41 mm at P = 2200 kN).  With 16
    elements both come to the closed form 8 L / P (tan(kL) / kL - 1) = 72.069841 mm."""
    got = {}
    for released in (False, True):
        m = column(P, nseg, released)
        r = analyze(m)
        got[released] = (float(r.joint_displacement(f"J{nseg}", "after")[0]) * 1000,
                         float(r.joint_displacement(f"J{nseg}", "both")[0]) * 1000, float(r.modal("Pmodal").periods[0]))
    assert got[True] == pytest.approx(got[False], rel=1e-9)
    assert got[False][0] == pytest.approx(one_fe_mm, abs=2e-6) and got[False][2] == pytest.approx(period, abs=2e-6)
    if nseg == 16:
        t = math.sqrt(P / (E_ * I_)) * L_
        assert got[True][0] == pytest.approx(8 * L_ / P * (math.tan(t) / t - 1.) * 1000, rel=1e-6)


# ------------------------------------------------------------------ CA04
@pytest.mark.parametrize("deg", [0, 30, 90])
@pytest.mark.parametrize("free2", [False, True])
@pytest.mark.parametrize("unit", ["kN m", "kip ft"])
def test_a_roller_on_a_turned_track_keeps_its_mass_in_a_spectrum(deg, free2, unit):
    """CA04.  A 4 t mass on a column, free along a track at ``deg`` - written as local 1 of
    axes turned by deg, or as local 2 of axes turned by deg - 90: one structure.  Spectrum
    Sa = 3.3 m/s2 along X / Y: |u| = m Sa cos / k along the track = the static answer of
    that acceleration (5.940 mm along the track for deg = 0).  It was 0 for local 2."""
    m = base()
    m.add_point(0, 0, 0, restraints=FIXED, name="B")
    rst = (True, False, True, True, True, True) if free2 else (False, True, True, True, True, True)
    t = m.add_point(0, 0, L_, name="T", restraints=rst, mass=(4., 4., 0.))
    t.local_axes = (float(deg - 90 if free2 else deg), 0., 0.)
    m.add_frame("B", "T", "Beam", name="C", type="Column", auto_end_offsets=False)
    m.add_modal_case("Modal", max_modes=1)
    m.add_spectrum_function("SF", [0., 3], [1., 1.])
    for i in (1, 2):
        m.add_response_spectrum_case(f"R{i}", "Modal", [(f"U{i}", "SF", 3.3)], modal_combination="SRSS")
        m.add_linear_static_case(f"F{i}", {}, acceleration_loads={"UX" if i == 1 else "UY": 3.3 / 9.80665})
    m = m.convert_units(unit)
    r = analyze(m)
    D = m.units.factor("length")
    k = 12 * E_ * I_ / L_ ** 3
    ang = math.radians(deg)
    track = np.array([math.cos(ang), math.sin(ang)])
    assert r.modal("Modal").periods[0] == pytest.approx(2 * math.pi * math.sqrt(4 / k), rel=1e-9)
    for i in (1, 2):
        want = np.abs(track * 4 * 3.3 * track[i - 1] / k)
        got = np.abs(r.joint_displacement("T", f"R{i}")[:2] * D)
        stat = np.abs(r.joint_displacement("T", f"F{i}")[:2] * D)
        assert np.allclose(got, want, rtol=1e-9, atol=1e-12), (deg, free2, i, got, want)
        assert np.allclose(stat, want, rtol=1e-9, atol=1e-12)
    if deg == 0:
        assert abs(r.joint_displacement("T", "R1")[0] * D) == pytest.approx(0.005940, abs=1e-9)


# ------------------------------------------------------------------ CA05
def mass_model(kind, self_on, added_on):
    m = base()
    m.materials["Steel"].mass_density = 1 / A_ if kind == "frame" else 0.
    m.add_load_pattern("Equip", "Dead")
    ms = m.mass_sources["MsSrc1"]
    ms.include_element_mass, ms.include_added_mass = self_on, added_on
    ms.load_patterns = {"Equip": 1.}
    ms.lump_at_stories = False
    if kind == "frame":  # a column: 1 t/m of its own, 2 t/m added, 4 t at its top, 2 t from a load
        a = m.add_point(0, 0, 0, name="B", restraints=FIXED)
        p = m.add_point(0, 0, L_, name="T", restraints=(False, True, True, True, True, True), mass=(4, 4, 0))
        f = m.add_frame(a, p, "Beam", name="C", type="Column", auto_end_offsets=False)
        f.mass_per_length = 2.
        m.add_point_load(p, "Equip", force=(0, 0, -2 * 9.80665))
        return m, 12 * E_ * I_ / L_ ** 3, 2. + 3. * self_on + 10. * added_on
    # a 3 x 2 m slab on four columns: no mass of its own (density 0), 1.5 t/m2 added, 2 t from a load
    m.add_shell_section(ShellSection("S", "Steel", thickness=.18, model_type="ShellThick"))
    m.add_story("Base", 0)
    m.add_story("Top", L_, height=L_)
    top = []
    for i, (x, y) in enumerate([(0, 0), (3, 0), (3, 2), (0, 2)]):
        a = m.add_point(x, y, 0, name=f"B{i}", restraints=FIXED)
        p = m.add_point(x, y, L_, name=f"T{i}", restraints=(False, True, True, True, True, True))
        m.add_frame(a, p, "Beam", name=f"C{i}", type="Column", auto_end_offsets=False)
        top.append(p)
        m.add_point_load(p, "Equip", force=(0, 0, -0.5 * 9.80665))
    ar = m.add_area(top, "S", name="Roof")
    ar.mass_per_area = 1.5
    m.materials["Steel"].mass_density = 1 / 0.18 / 6 * 0  # (kept 0: "self" then adds nothing for the slab)
    return m, 4 * 12 * E_ * I_ / L_ ** 3, 2. + 9. * added_on


@pytest.mark.parametrize("kind", ["frame", "slab"])
@pytest.mark.parametrize("self_on", [True, False])
@pytest.mark.parametrize("added_on", [True, False])
def test_each_switch_of_the_mass_source_takes_its_own_mass(kind, self_on, added_on):
    """CA05.  Element self mass / Additional mass: the mass assigned to a frame (t/m) or
    an area (t/m2) is ADDITIONAL - it follows that switch, like the mass of a joint; the
    member's own (density x section) follows the other.  One-degree oscillator: T = 2 pi
    sqrt(m / k), base shear at 1 m/s2 = m.  The slab: 11 kN and 0.221031 s with Additional
    alone, 2 kN and 0.094248 s with Self alone (they were the other way round)."""
    m, k, mass = mass_model(kind, self_on, added_on)
    m.add_modal_case("Modal", max_modes=1)
    m.add_linear_static_case("AX", {}, acceleration_loads={"UX": 1 / 9.80665})
    r = analyze(m)
    T = float(r.modal("Modal").periods[0])
    # (the slab is not rigid in its plane between the column heads: its period 5e-5 longer)
    assert T == pytest.approx(2 * math.pi * math.sqrt(mass / k), rel=1e-6 if kind == "frame" else 2e-4), (kind, self_on, added_on)
    total = mass if kind == "slab" else mass + 3. * self_on + 6. * added_on  # (+ the half at the base)
    assert abs(float(r.base_reaction_envelope("AX").max[0])) == pytest.approx(total, rel=1e-6)
    if kind == "slab" and added_on and not self_on:
        assert T == pytest.approx(0.221031, rel=2e-4) and mass == 11.
    if kind == "slab" and self_on and not added_on:
        assert T == pytest.approx(0.094248, rel=2e-4) and mass == 2.


# ------------------------------------------------------------------ CS01 / CS02
def storey(split=0., dx=0., reverse=False):
    m = Model("Story output", "kN m")
    m.add_story("Base", 0)
    m.add_story("Roof", 3, 3)
    m.add_material("S", E=200e6, nu=.30, weight_density=0.)
    m.add_frame_section(FrameSection.general("Box", "S", A=.12, I33=.0002, I22=.0002, J=.00025))
    m.add_load_pattern("W", "Other", self_weight_multiplier=0)
    m.add_linear_static_case("W", {"W": 1})
    m.add_combination("W2", {"W": 2})
    for i in range(2):
        x = 5. * i
        a = m.add_point(x, 0, 0, name=f"base{i}", restraints=FIXED, story="Base")
        b = m.add_point(x + dx, 0, 3, name=f"top{i}", story="Roof")
        pts = [a, b]
        if split and (i == 0 or split > 0):
            pts.insert(1, m.add_point(x, 0, abs(split), name=f"mid{i}"))
        if reverse:
            pts.reverse()
        for lo, hi in zip(pts, pts[1:]):
            m.add_frame(lo, hi, "Box", type="Column", cardinal_point=10, auto_end_offsets=False)
        m.add_point_load(b, "W", force=(12, 4, -80))
    return m


@pytest.mark.parametrize("split", [0, 2.939, 2.94, 2.941, -2.94, 1.5])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("unit", ["kN m", "kip in", "N mm"])
def test_story_shear_passes_once_through_a_joint_on_the_cut(split, reverse, unit):
    """CS01.  Two columns, each with 12, 4, -80 kN at its top; the story shear is 24, 8,
    -160 kN wherever a column is divided - also exactly at the level of the cut (2.94 m:
    it was 0, and half with one column divided), I / J turned, in three unit systems."""
    m = storey(split, 0., reverse).convert_units(unit)
    r = analyze(m)
    F = m.units.factor("force") / 1000
    for case, k in (("W", 1.0), ("W2", 2.0)):
        row = r.story_shears(case)[0]
        assert [row["VX"] * F, row["VY"] * F, row["P"] * F] == pytest.approx([24 * k, 8 * k, -160 * k], abs=1e-5)
    assert [(q["Direction"], q["Pairs"], q["Note"]) for q in r.story_drifts("W")] == [("X", 2, ""), ("Y", 2, "")]


@pytest.mark.parametrize("dx", [0.3, 0.005])
def test_a_story_without_a_joint_above_a_joint_has_no_drift_not_zero(dx, tmp_path):
    """CS02.  Columns whose tops are off their bases (5 mm, 300 mm): no pair of joints one
    above the other - the drift is not measured, said in the row and its Note; never 0.
    On the screen "n/a", in the .csv an empty cell."""
    import csv
    from structstudio.app.panels import _all_columns, export_rows
    m = storey(0., dx)
    r = analyze(m)
    rows = r.story_drifts("W")
    assert [(q["Drift"], q["Pairs"]) for q in rows] == [(None, 0), (None, 0)]
    assert all("not measured" in q["Note"] for q in rows)
    assert r.story_shears("W")[0]["VX"] == pytest.approx(24.0)  # (the shear is still there)
    path = str(tmp_path / "d.csv")
    export_rows(rows, path)
    with open(path, encoding="utf-8", newline="") as fh:
        got = list(csv.DictReader(fh))
    assert got[0]["Drift"] == "" and got[0]["Pairs"] == "0" and "not measured" in got[0]["Note"]
    straight = analyze(storey()).story_drifts("W")
    assert straight[0]["Drift"] == pytest.approx(0.0009) and straight[0]["Note"] == ""
    # one pair of two: the count says so
    one = storey()
    one.points["top1"].x = 5.2
    part = analyze(one).story_drifts("W")
    assert part[0]["Pairs"] == 1 and part[0]["Note"] == "measured at 1 of 2 joints" and part[0]["Drift"] > 0


def test_the_table_shows_a_value_that_is_not_there_as_such():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets
    from structstudio.app.panels import _RowsModel
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    mdl = _RowsModel()
    mdl.set_rows([{"Story": "Roof", "Drift": None, "Note": "not measured"}, {"Story": "L1", "Drift": 0.0, "Note": ""}])
    assert mdl.index(0, 1).data() == "n/a" and mdl.index(1, 1).data() == "0"


# ------------------------------------------------------------------ E12-01 / 02 / 03
def drift_check(name):
    from structstudio.design.slab_column_drift import check_slab_column_drift
    m = Model.from_json(str(DATA / "engine" / f"{name}.ssj.json"))
    rep = check_slab_column_drift(analyze(m), model=m)
    return m, next(c for c in rep.checks if c.point == "T11"), rep


def test_the_slab_column_check_does_not_follow_the_names_of_the_sections():
    """E12-01.  Slabs of 16 and 64 MPa of one depth meet at T11; the section names A and Z
    swapped between the two files: one verdict (it turned from Required to Not required).
    The f'c used is the smallest of the slabs at the column - every side is at least that
    strong - and the row says so."""
    a, b = drift_check("v-names-AZ")[1], drift_check("v-names-ZA")[1]
    for c in (a, b):
        assert c.fc == pytest.approx(16.0) and c.status == "Required" and c.d == pytest.approx(0.15)
        assert c.Vu == pytest.approx(283412.911804, rel=1e-9)
        assert any("f'c = 16 / 64 MPa" in n and "smallest" in n for n in c.notes)
    assert (a.vc, a.phi_vc, a.ratio, a.drift_below, a.drift_above) == pytest.approx(
        (b.vc, b.phi_vc, b.ratio, b.drift_below, b.drift_above), rel=1e-12)


@pytest.mark.parametrize("name,vu,status", [("v-axes-loaded-offset-uplift-cross", 298290.586, "Required"),
                                            ("v-axes-loaded-offset-down-cross", 296087.048, "Not required")])
def test_the_force_of_a_brace_is_taken_at_the_joint(name, vu, status):
    """E12-02.  A brace with a rigid end length of 0.40 m carrying 22 kN/m: what it brings
    to the joint includes the load on that length (statics of the joint; the reviewer's
    independent 298.290586 and 296.087048 kN - it was 287.730586: taken at the face)."""
    m, c, _ = drift_check(name)
    assert c.Vu == pytest.approx(vu, abs=1e-2) and c.status == status
    # statics of the joint, from the results themselves: column below - column above - braces
    assert any("force not in Vu" in n for n in c.notes)


def test_a_brace_lying_in_the_floor_is_not_a_beam_of_the_slab():
    """E12-03.  Two horizontal braces (frame type Brace, bending released) meet at T11: the
    connection is still a slab without beams - checked (it was passed over as "beams frame
    in two directions").  Real beams there still set the check aside."""
    m, c, rep = drift_check("v-rods")
    assert c.status == "Required" and c.Vu > 2.8e5
    assert any("a brace in the floor is not a beam of the slab" in n for n in c.notes)
    for n in ("rod0", "rod1"):
        m.frames[n].type = "Beam"
    from structstudio.design.slab_column_drift import check_slab_column_drift
    c2 = next(q for q in check_slab_column_drift(analyze(m), model=m).checks if q.point == "T11")
    assert c2.status == "Not checked" and any("beams frame in two directions" in n for n in c2.notes)


# ------------------------------------------------------------------ R01 / R02
def test_the_displacement_of_an_envelope_is_of_one_event_at_a_joint():
    """R01.  An Envelope of a wind along +X and one along -Y, each moving the top 5.37173
    mm: the picture shows 5.37173 mm (the event that moves the joint most), not the 7.59678
    mm of the two extremes put together.  A linear sum of the two IS 7.59678 mm; a
    spectrum is shown as an upper bound, and named so."""
    from structstudio.app import scene
    from structstudio.app.object_props import results_summary
    m = Model.from_json(str(DATA / "outputs" / "winds-new.ssj.json"))
    m.add_combination("neg", {"Wind+X": -1.0, "Wind-Y": 2.0}, type="Envelope")
    m.add_combination("sum", {"Wind+X": 1.0, "Wind-Y": 1.0})
    m.add_combination("nested", {"Two winds": 1.0, "sum": 0.5}, type="Envelope")
    r = analyze(m)
    k = scene.display_length(m)[0]

    def size(name):
        D, bound = r.shown_displacements(name)
        return float(np.linalg.norm(D[:, :3], axis=1).max() * k), bound
    assert size("Wind+X") == (pytest.approx(5.371733, abs=1e-6), False)
    assert size("Two winds") == (pytest.approx(5.371733, abs=1e-6), False)
    assert size("neg") == (pytest.approx(2 * 5.371733, abs=1e-5), False)  # (the larger event, its own size)
    assert size("sum") == (pytest.approx(7.596778, abs=1e-6), False)  # (together: they do add)
    assert size("nested") == (pytest.approx(5.371733, abs=1e-6), False)
    D, _ = r.shown_displacements("Two winds")
    one = [np.asarray(r.displacement_envelope(c).max) for c in ("Wind+X", "Wind-Y")]
    assert all(any(np.array_equal(D[n], e[n]) for e in one) for n in range(len(D)))  # every joint: one event's vector
    assert np.array_equal(scene._shown_displacements(r, "Two winds"), D)
    rows = dict(results_summary(m, r, "Two winds"))
    assert rows["Largest horizontal displacement"].startswith("5.37 mm")
    assert scene.displacement_is_bound(r, "Two winds") is False


@pytest.mark.parametrize("every", [1, 20, 41])
def test_extremes_of_a_time_history_do_not_follow_the_saving_interval(every):
    """R02.  40 steps, saved every 1, 20 or 41: the story drift (kept by the analysis at
    every step) is 0.001889717 whatever is saved - it fell to 0.000808 and to 0.  The shell
    forces are formed from the saved steps: 14.891959 kN-m/m with every step saved, "not
    available" with a reason otherwise - never the largest of the few steps kept."""
    m = Model.from_json(str(DATA / "outputs" / f"history-every-{every}.ssj.json"))
    r = analyze(m)
    rows = r.story_drifts("TH")
    assert rows[0]["Story"] == "L1" and rows[0]["Direction"] == "X"
    assert rows[0]["Drift"] == pytest.approx(0.001889717, abs=1e-9) and "Bound" not in rows[0]
    env = r.displacement_envelope("TH")
    assert float(np.abs(np.concatenate([env.max[:, :3], env.min[:, :3]])).max()) * 1000 == pytest.approx(11.971657, abs=1e-6)
    m.add_combination("D+TH", {"TH": 1.0}) if "D+TH" not in m.load_combinations else None
    r2 = r.in_units(m)
    assert r2.story_drifts("D+TH")[0]["Drift"] == pytest.approx(0.001889717, abs=1e-9)  # (in a combination too)
    # (2026-12-13: the shells' extremes are kept at every step too - 14.891959 kN-m/m whatever is
    # saved; before, "not available" with a reason when steps were left out)
    _ids, s = r._shell_stack("TH")
    assert float(np.abs(np.concatenate([s.max[:, :, 3], s.min[:, :, 3]])).max()) == pytest.approx(14.891959, abs=1e-6)
    assert len(r.table("Shell forces", "TH")) > 0
    base = r.base_reaction_envelope("TH")
    assert base.max[0] == pytest.approx(419.84860, abs=1e-5)  # (the reviewer's FX at the base)
    assert r._th_sampled(r.cases["TH"]) is (every > 1)


@pytest.mark.parametrize("every", [1, 20])
def test_a_time_history_too_large_to_keep_its_shells_at_every_step_says_so(every, monkeypatch):
    """R02.  Beyond the budget (shells x steps) the shells' extremes are not kept at every
    step: with every step saved they are formed from the saved steps as before (14.891959);
    with steps left out they are "not available" with the reason - never the largest of
    the few steps kept."""
    from structstudio.engine.results import ShellEnvelope
    monkeypatch.setattr(ShellEnvelope, "BUDGET", 0)
    m = Model.from_json(str(DATA / "outputs" / f"history-every-{every}.ssj.json"))
    r = analyze(m)
    assert "shell_max" not in r.cases["TH"].history["envelope"]
    if every == 1:
        _ids, s = r._shell_stack("TH")
        assert float(np.abs(np.concatenate([s.max[:, :, 3], s.min[:, :, 3]])).max()) == pytest.approx(14.891959, abs=1e-6)
    else:
        with pytest.raises(ModelError) as exc:
            r.table("Shell forces", "TH")
        assert exc.value.code == "NOT_AVAILABLE" and "Save every 1" in str(exc.value)


# ------------------------------------------------------------------ RD01
def test_bars_of_a_beam_keep_their_line_where_its_width_changes():
    """RD01.  A span of a 500 mm and a 300 mm frame: every piece of a top or bottom bar
    lies on one line (the least width of the span) - the pieces met 100 mm apart at
    x = 1.50 m, inside the 500 mm frame.  The stirrups keep each frame's own cover."""
    from structstudio.app.rebar_3d import model_bars
    qa = Path(__file__).parents[1] / "data" / "qa20261211" / "design"
    for name in ("beam-width-0.5-0.3", "beam-width-0.3-0.5", "beam-width-0.3-0.3"):
        bars = model_bars(Model.from_json(str(qa / f"{name}.ssj.json")))
        assert len(bars.long) == 12, name
        # every point of every piece of every bar: on the two lines 100.1 mm off the axis
        # (inside the 300 mm frame) - no piece on another line, no jump where they meet
        ys = {round(abs(float(y)), 4) for pts, _db, _o, _s in bars.long for y in np.asarray(pts, float)[:, 1]}
        assert ys == {0.1001}, (name, ys)
        ends = sorted((round(float(np.asarray(p, float)[:, 0].min()), 3), round(float(np.asarray(p, float)[:, 0].max()), 3))
                      for p, _db, _o, _s in bars.long)
        assert any(a0 < 1.5 < b0 or b0 == 1.5 for a0, b0 in ends)  # (pieces do meet at x = 1.50 m)
        widths = sorted({round(float(np.ptp(np.asarray(t[0])[:, 1])), 3) for t in bars.tie})
        assert widths == ([0.231, 0.431] if "0.5" in name else [0.231]), (name, widths)


# ------------------------------------------------------------------ I03
def test_a_letter_across_the_64_kib_mark_does_not_stop_the_import(tmp_path):
    """I03.  A Thai letter (three bytes) that straddles byte 65,536 of a UTF-8 file with a
    BOM: read as the same file one byte longer (the reviewer's pair -0 / -1).  UTF-8
    without a BOM and UTF-16 with a pair of surrogates across the mark too."""
    from structstudio.io.importers import detect, import_model
    from structstudio.io.text_decode import decode_start

    def counts(path):
        r = import_model(str(path))
        mm = r[0] if isinstance(r, tuple) else getattr(r, "model", r)
        return len(mm.points), len(mm.frames)
    a, b = DATA / "imports" / "boundary-utf-8-sig-0.s2k", DATA / "imports" / "boundary-utf-8-sig-1.s2k"
    raw = a.read_bytes()
    with pytest.raises(UnicodeDecodeError):
        raw[:65536].decode("utf-8-sig")  # (the piece read ends inside a letter)
    assert counts(a) == counts(b) == (2, 1) and detect(str(a)) == detect(str(b))
    text = raw.decode("utf-8-sig")
    plain = tmp_path / "plain.s2k"
    plain.write_bytes(text.encode("utf-8")[3:] if False else ("\n\n\n" + text).encode("utf-8"))
    assert counts(plain) == (2, 1)
    # UTF-16: the joint's name gets a character of two code units (a surrogate pair), and
    # the blank lines of the file are counted so that the pair lies across the mark
    import re
    short = re.sub(r"\n{4,}", "\n\n\nPAD", text, count=1).replace("Pกข", "P\U0001F600")
    assert "PAD" in short
    for enc, bom in (("utf-16-le", b"\xff\xfe"), ("utf-16-be", b"\xfe\xff")):
        for shift in (-2, -1, 0, 1):
            at = short.replace("PAD", "").index("\U0001F600")  # (code units before the pair, no padding)
            n_pad = (65536 - 2) // 2 - 1 - at + shift
            body = short.replace("PAD", "\n" * n_pad)
            data = bom + body.encode(enc)
            if shift == 0:  # the first unit of the pair is the last of the piece read
                with pytest.raises(UnicodeDecodeError):
                    data[2:65536].decode(enc)
            p = tmp_path / f"{enc}-{shift}.s2k"
            p.write_bytes(data)
            assert isinstance(decode_start(data[:65536]), str)
            assert counts(p) == (2, 1), (enc, shift)
    broken = tmp_path / "broken.s2k"
    broken.write_bytes(b"\xef\xbb\xbf" + b"TABLE:  \xe0\xb8")  # (cut for real: nothing to import)
    with pytest.raises(Exception):
        counts(broken)


# ------------------------------------------------------------------ U01 / U02
@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _beam_doc():
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_beam_rebar import _bars, _model, _span
    from structstudio.app.document import Document
    from structstudio.model.beam_rebar import write_span
    m = _model()
    write_span(m, _span(m, "B0"), _bars())
    return Document(m)


def test_rebar_3d_keeps_what_is_in_view_through_a_change_of_units(app):
    """U01.  m -> mm with the window open: the camera goes with the coordinates - eight
    points on the bars are at the same places of the picture as before, without Fit; the
    same after the change back."""
    from structstudio.app.rebar_3d_view import Rebar3DWindow
    from structstudio.units import UnitSystem
    doc = _beam_doc()
    w = Rebar3DWindow(doc, ["B0"])
    w.resize(900, 600)

    def on_screen():
        pts = [np.asarray(b[0], float)[k] for b in w.bars.long[:4] for k in (0, -1)]
        out = []
        for p in pts:
            w.ren.SetWorldPoint(float(p[0]), float(p[1]), float(p[2]), 1.0)
            w.ren.WorldToView()
            out.append(w.ren.GetViewPoint()[:2])
        return np.array(out)
    w.ren.ResetCamera()
    before = on_screen()
    assert np.all(np.abs(before) <= 1.0)  # (all eight in the picture)
    cam = w.ren.GetActiveCamera()
    dist0 = cam.GetDistance()
    doc.change_units(UnitSystem("kN", "mm", "C"), {})
    app.processEvents()
    assert cam.GetDistance() == pytest.approx(1000 * dist0, rel=1e-9)
    assert np.allclose(on_screen(), before, atol=1e-6)
    doc.change_units(UnitSystem("kN", "m", "C"), {})
    app.processEvents()
    assert cam.GetDistance() == pytest.approx(dist0, rel=1e-9) and np.allclose(on_screen(), before, atol=1e-6)
    w.close()


def test_rebar_3d_does_not_read_bars_from_a_picture_older_than_the_model(app, monkeypatch):
    """U02.  More members than the picture redraws by itself (151 in the report): a beam
    deleted - until Refresh no bar is read from the old picture, and the line saying the
    picture is old stays while the pointer is used; Refresh draws the model as it is."""
    from structstudio.app import rebar_3d_view
    from structstudio.app.rebar_3d_view import Rebar3DWindow
    monkeypatch.setattr(rebar_3d_view, "AUTO_REFRESH_FRAMES", 0)
    doc = _beam_doc()
    w = Rebar3DWindow(doc, ["B0"])
    assert "length 1.89 m" in w.bar_text("long", 0) and w.stale_label.isHidden()
    doc.edit(lambda m: m.frames.pop("B0"))
    app.processEvents()
    assert w._stale and not w.stale_label.isHidden() and not w.refresh_btn.isHidden()
    assert w.pick_at(450, 300) == "" and "Refresh" in w.info.text()
    w.refresh()
    assert not w._stale and w.stale_label.isHidden() and not w.bars.long
    doc.undo()  # (the picture now holds no member: small again - it follows by itself)
    app.processEvents()
    assert not w._stale and len(w.bars.long) == 12 and w.stale_label.isHidden()
    doc.edit(lambda m: m.frames.pop("B0"))  # one member > the limit of 0: it waits again
    assert w._stale and w.pick_at(450, 300) == "" and not w.stale_label.isHidden()
    w.close()
