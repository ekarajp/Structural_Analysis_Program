"""23 Dec 2026 (Codex P0-03, P0-05, P1-03, P3-01, P3-02): frame hinges against hand equations, over the whole range asked for:
interaction surfaces at every angle, quadrant and axial force, force-controlled hinges, the last segment extended.
A cantilever of 6 m is statically determinate: the tip's force is the hinge's moment over its arm, whatever the stiffness."""
import dataclasses
import math

import numpy as np
import pytest

import test_hinge_define_gaps_20261223 as G
from structstudio import analyze
from structstudio.model.nonlinear import HingeProperty

ANGLES = (0.0, 11.25, 22.5, 30.0, 45.0, 60.0, 67.5, 78.75, 90.0)
FY, AREA = 345e3, 2 * 0.2 * 0.016 + 0.268 * 0.010  # (WS: 300 x 200, flanges 16, web 10 mm)
MP3 = (0.2 * 0.016 * 0.284 + 0.010 * 0.268 ** 2 / 4) * FY
MP2 = (2 * 0.016 * 0.2 ** 2 / 4 + 0.268 * 0.010 ** 2 / 4) * FY
PY = AREA * FY


def _push(prop, angle=0.0, P=0.0, target=3.0, n=30, place=0.0, dof="M3", **over):
    m = G._model(prop=prop, dof=dof, axial=P, geometric="None", target=target)
    f = m.frames["F"]
    f.angle, f.hinge_no_drop = angle, False
    f.hinges = [dataclasses.replace(f.hinges[0], relative_distance=place)]
    for k, v in over.items():
        setattr(f, k, v)
    m.load_cases["PU"].n_steps = n
    return analyze(m, ["G", "PU"] if P else ["PU"])


def _peak(r):
    return max(abs(q["BaseForce"]) for q in r.pushover_curve("PU"))


def _epp(surface, **k):
    return HingeProperty("H", "IPMM", [(0.0, 1.0), (0.5, 1.0)], force_sf=0.0, deformation_sf=1.0, pm_surface=surface, drop_after_e=False,
                         **k)


# ---------------------------------------------------------------- P0-05: ASCE 41-17 Eq. 9-7, 9-10, 9-11
@pytest.mark.parametrize("p", [0.0, 0.1, 0.2, 0.35, 0.6, -0.1, -0.4])
@pytest.mark.parametrize("quadrant", [0, 1, 2, 3])
def test_the_steel_surface_is_the_standards_at_every_angle(p, quadrant):
    """Eq. 9-7: Mpce = Mpe (1 - p / 2), p < 0.2, else 9/8 Mpe (1 - p); two axes at once: Eq. 9-10 / 9-11 with m = 1 and
    kappa = 1 - the sum of the two ratios.  (C9.4.2.3: Eq. 9-7 itself does not say what biaxial bending does.)"""
    a = abs(p)
    f = 1 - a / 2 if a < 0.2 else 9 / 8 * (1 - a)
    for ang in ANGLES if p in (0.0, 0.35) else ANGLES[::4]:
        t = math.radians(ang + 90 * quadrant)
        r = _push(_epp("ASCE 41-17 Eq 9-7", yield_from_member=True), ang + 90 * quadrant, p * PY)
        assert 6.0 * _peak(r) == pytest.approx(f / (abs(math.cos(t)) / MP3 + abs(math.sin(t)) / MP2), rel=1e-6)
        h = r.hinge_results("PU")[0]  # (Eq. 9-10 / 9-11 of the forces shown)
        ratio = abs(h["M3"]) / MP3 + abs(h["M2"]) / MP2
        assert (a / 2 + ratio if a < 0.2 else a + 8 / 9 * ratio) == pytest.approx(1.0, rel=1e-6)


def test_what_the_window_shows_is_what_the_solver_uses():
    """The section lines of the surface window against the same equations."""
    from structstudio.engine.nonlinear.hinge_place import surface_sections
    m = G._model(prop=_epp("ASCE 41-17 Eq 9-7", yield_from_member=True), dof="M3", geometric="None")
    got = surface_sections(m, m.hinge_properties["H"], "F")
    assert set(got) == {"P-M3", "P-M2", "M2-M3"}
    for m2, m3 in got["M2-M3"]:
        assert abs(m2) / MP2 + abs(m3) / MP3 == pytest.approx(1e3, rel=1e-6)
    for what, Mp in (("P-M3", MP3), ("P-M2", MP2)):
        for M, P in got[what]:
            a = abs(P) / (PY * 1e3)
            assert abs(M) / (Mp * 1e3) == pytest.approx(1 - a / 2 if a < 0.2 else 9 / 8 * (1 - a), abs=1e-6)


# ---------------------------------------------------------------- P3-02: typed surfaces, circular and doubly symmetric
FINE = sorted({*ANGLES, 5.625, 16.875, 33.75})


def _typed(symmetry, sf=(2000.0, 400.0, 400.0)):
    """|P| / Pn + the moment's share = 1: normalised points and scale factors."""
    v = [[(-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)], [(-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)]]
    return _epp("User", pm_user_surface=v[:1] if symmetry == "circular" else v,
                par={"surf_symmetry": symmetry, "surf_sf": list(sf)})


@pytest.mark.parametrize("sf", [(2000.0, 400.0, 400.0), (2000.0, 300.0, 400.0), (2000.0, 40.0, 400.0)])
@pytest.mark.parametrize("symmetry", ["double", "circular"])
def test_a_typed_surface_with_symmetry_at_every_angle(symmetry, sf):
    """Double: straight between the axes.  Circular: a circle of the normalised moments, drawn with 36 corners - 0.38 %
    (cos 5 degrees) inside it at most, never outside."""
    rows = [(a, 0.0) for a in FINE] + [(a + 90 * q, 500.0) for q in (1, 2, 3) for a in (0.0, 5.625, 45.0, 78.75)]
    for ang, P in rows if sf[1] == 400.0 else rows[::3]:
        c, s = abs(math.cos(math.radians(ang))) / sf[2], abs(math.sin(math.radians(ang))) / sf[1]
        ref = (1 - P / sf[0]) / (c + s if symmetry == "double" else math.hypot(c, s))
        M = 6.0 * _peak(_push(_typed(symmetry, sf), ang, P, target=12.0 if sf[1] < 100.0 else 3.0))
        if symmetry == "double":
            assert M == pytest.approx(ref, rel=1e-6)
        else:
            assert ref * math.cos(math.radians(5.0)) * (1 - 1e-6) <= M <= ref * (1 + 1e-6)


def test_the_surface_joins_at_the_end_of_the_turn():
    a, b = (_peak(_push(_typed("circular"), ang)) for ang in (0.01, 359.99))
    assert a == pytest.approx(b, rel=1e-6)


# ---------------------------------------------------------------- P0-03: force controlled, P-M2-M3
@pytest.mark.parametrize("factor", [0.5, 0.75, 1.0, 1.25])
@pytest.mark.parametrize("P", [0.0, 250.0, 500.0, 1000.0, -250.0, -500.0])
def test_a_force_controlled_surface_loses_its_strength_at_its_factor(factor, P):
    """|P| / 2000 + (|M2| + |M3|) / 400 = factor: M = 400 (factor - |P| / 2000), over the arm from the hinge to the load."""
    M = 400.0 * (factor - abs(P) / 2000.0)
    for ang, place in ((0.0, 0.0), (0.0, 0.02), (0.0, 0.1), (45.0, 0.02), (90.0, 0.0)):
        t = math.radians(ang)
        r = _push(G._brittle(True, factor), ang, P, target=0.6 if ang < 90 else 2.0, place=place)
        V, said = _peak(r), r.cases["PU"].history["failed"]
        assert V == pytest.approx(M / (abs(math.cos(t)) + abs(math.sin(t))) / (6.0 * (1 - place)), rel=1e-6, abs=1e-6)
        if M > 0:  # (none left for moment: at its strength from the gravity case on, and stopped at the first push)
            assert (">E", ">CP") == tuple(r.hinge_results("PU")[0][k] for k in ("State", "Performance"))
        if P or said:  # (it carries the axial force no more: said, with how far it came; without one the member may go on)
            assert "force controlled" in said and "collapse" in said and "displacement reached" in said


@pytest.mark.parametrize("factor", [0.5, 0.75, 1.0, 1.25])
@pytest.mark.parametrize("P", [0.0, 500.0, -500.0])
def test_kept_after_its_strength_it_is_judged_by_its_ratio(factor, P):
    """Its force kept: elastic to the target; demand / capacity (|P| / 2000 + |M| / 400) / factor, the factor once."""
    for ang in (0.0, 45.0):
        w = abs(math.cos(math.radians(ang))) + abs(math.sin(math.radians(ang)))
        r = _push(G._brittle(False, factor), ang, P, target=0.2, n=20)
        c = r.pushover_curve("PU")
        assert r.cases["PU"].history["failed"] is None and c[-1]["Displacement"] == pytest.approx(0.2, rel=1e-9)
        for j, q in enumerate(c[1:]):
            h = r.hinge_results("PU", j)[0]
            x = (abs(q["BaseForce"]) * 6.0 * w / 400.0 + abs(P) / 2000.0) / factor
            assert h["Demand/Capacity"] == pytest.approx(x, rel=1e-6) and h["State"] == "A to B"
            assert h["Performance"] == ("<IO" if x <= 0.5 else "IO to LS" if x <= 0.8 else "LS to CP" if x <= 1.0 else ">CP")


# ---------------------------------------------------------------- P1-03: shear, force controlled
@pytest.mark.parametrize("dof,angle", [("V2", 0.0), ("V3", 90.0)])
@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("lose", [True, False])
def test_a_shear_hinge_by_force_both_axes_and_ways(dof, angle, sign, lose):
    """40 kN: the levels at half and 0.8 of it; lost for good at it, or kept and judged."""
    p = HingeProperty("H", dof, [(0.0, 1.0)], force_sf=1.0, max_force=40.0, behavior="brittle", lose_at_max=lose, acceptance=(0.5, 0.8, 1.0))
    r = _push(p, angle, target=sign * (0.2 if angle == 0 else 1.2), n=60, dof=dof)
    c = [q["BaseForce"] for q in r.pushover_curve("PU")][1:]
    seen = []
    for j, F in enumerate(c):
        h, x = r.hinge_results("PU", j)[0], abs(F) / 40.0
        seen.append(h["State"])
        if h["State"] != ">E":
            assert h["Performance"] == ("<IO" if x <= 0.5 else "IO to LS" if x <= 0.8 else "LS to CP" if x <= 1 + 1e-9 else ">CP")
            assert h["Demand/Capacity"] == pytest.approx(x, rel=1e-6)
    if lose:
        assert max(map(abs, c)) == pytest.approx(40.0, rel=1e-6) and c[-1] == pytest.approx(0.0, abs=1e-3)
        k = seen.index(">E")
        assert set(seen[k:]) == {">E"} and np.all(np.diff(np.abs(c[k:])) <= 1e-9)  # (let go in stages, never taken up again)
    else:
        assert set(seen) == {"A to B"} and abs(c[-1]) > 60.0 and np.sign(c[-1]) == np.sign(c[0])


# ---------------------------------------------------------------- P3-01: the last segment after E
CURVE = [(0.0, 100.0), (0.006, 103.0), (0.012, 106.0), (0.020, 110.0)]


def _after_e(dof, points, points_neg=None, extend=True, **k):
    if dof == "M3":
        return HingeProperty("H", "M3", points, points_neg=points_neg, drop_after_e=not extend, hysteresis="Isotropic", **k)
    top = points[0][1]
    return HingeProperty("H", "P-M3", [(d, f / top) for d, f in points], force_sf=0.0, deformation_sf=1.0, pm_surface="User",
                         pm_user_surface=[[(-1e5, 0.0, 0.0), (0.0, 0.0, y * top), (1e5, 0.0, 0.0)] for y in (1, -1)], drop_after_e=not extend, **k)


@pytest.mark.parametrize("dof", ["M3", "P-M3"])
@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("P", [0.0, 300.0])
@pytest.mark.parametrize("last", [110.0, 106.0, 104.0])
def test_beyond_e_the_last_segment_goes_on(dof, sign, P, last):
    """M = M_E + slope (rotation - 0.02), the slope up, flat or down.  P-M3 with an axial force: |P| / 1e5 + |M| / 100 = the
    curve's share s, the rotation of the curve the plastic work over the yield moment 100 - 0.1 P / 100: the flow normal to
    the surface does the work 100 kN m per radian, whatever P."""
    r = _push(_after_e(dof, CURVE[:3] + [(0.020, last)]), P=P, target=0.8 * sign, n=40)
    h, slope = r.hinge_results("PU")[0], (last - 106.0) / 0.008
    pl = abs(h["PlasticDeformation"])
    less = 0.0 if dof == "M3" else 100.0 * P / 1e5
    pl_c = pl * 100.0 / (100.0 - less)
    assert h["State"] == ">E" and pl > 0.05
    assert abs(h["M3"] if dof != "M3" else h["Force"]) == pytest.approx(
        max(last + slope * (pl_c - 0.020) - less, 0.0), rel=5e-5, abs=2e-3)


def test_unequal_sides_after_e():
    neg = [(0.0, 60.0), (0.006, 61.0), (0.012, 62.0), (0.020, 64.0)]
    for sign, pts in ((1.0, CURVE), (-1.0, neg)):
        for s in (1.0, -1.0):  # (which way the member's positive moment turns is not the point here: each way its own curve)
            r = _push(_after_e("M3", CURVE, neg), target=0.8 * s, n=40)
            h = r.hinge_results("PU")[0]
            c = CURVE if h["Force"] > 0 else neg
            slope = (c[3][1] - c[2][1]) / 0.008
            assert abs(h["Force"]) == pytest.approx(c[3][1] + slope * (abs(h["PlasticDeformation"]) - 0.020), rel=1e-5)


def test_dropped_after_e_instead():
    r = _push(_after_e("M3", CURVE, extend=False), target=0.8, n=40)
    assert abs(r.pushover_curve("PU")[-1]["BaseForce"]) < 0.02 * 110.0 / 6.0
    assert max(abs(q["BaseForce"]) for q in r.pushover_curve("PU")) == pytest.approx(110.0 / 6.0, rel=0.02)
