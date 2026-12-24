"""24 Dec 2026 (Codex's hinge gap report, item 5; retest P2-02): every loop rule of a single hinge put through the same paths, and the
interacting hinge with its axial force changed between the cycles.

What holds whatever the rule: the answer does not depend on the number of steps, the force has no jump, it stays under the backbone,
energy is taken and never made, a curve alike both ways gives loops alike both ways, a trial leaves no trace.  Then each rule's own loop
by hand: areas of parallelograms and triangles, the corners of the Pivot loop from the lines of the paper (Dowell, Seible and Wilson
1998, p. 610: rules 1-8 and the pinching point F_max / F_t beta past the peak).

Before: Pivot went on along the elastic line when a step ended at the pinching point, 11 times over its strength on a falling curve;
Concrete jumped from no force to the reloading line; Degrading jumped at the origin the first time back; BRB Hardening with the
accumulated deformation hardened in a push one way."""
import math

import numpy as np
import pytest

from structstudio import analyze
from structstudio.engine.nonlinear.materials import HingeMaterial

K = 1e5
CURVES = {"flat": [(0.001, 100.0), (0.05, 100.0)], "hard": [(0.001, 100.0), (0.05, 140.0)], "three": [(0.001, 100.0), (0.01, 130.0), (0.05, 150.0)],
          "fall": [(0.001, 100.0), (0.02, 130.0), (0.03, 60.0), (0.06, 60.0)]}
WEAK = [(0.0005, -50.0), (0.05, -80.0)]  # (the other side, of the same stiffness)
WEAK3 = [(0.0005, -50.0), (0.02, -80.0), (0.04, -30.0), (0.06, -30.0)]
DEG = dict(f0_pos=1.0, f1_pos=0.7, f2_pos=0.5, x1_pos=0.005, x2_pos=0.02, f0_neg=1.0, f1_neg=0.7, f2_neg=0.5, x1_neg=0.005, x2_neg=0.02)
BRB = dict(h_pos=1.2, h_neg=1.2, x2_pos=0.02, x2_neg=0.02, x4_pos=0.2, x4_neg=0.2, a_pos=0.0, a_neg=0.0)
RULES = {"isotropic": ("Isotropic", {}), "kinematic": ("Kinematic", {}), "takeda": ("Takeda", {}), "elastic": ("Elastic", {}),
         "pivot": ("Pivot", dict(a1=8.0, a2=8.0, b1=0.5, b2=0.5, eta=0.0)), "pivot eta": ("Pivot", dict(a1=2.0, a2=5.0, b1=0.3, b2=0.8, eta=2.0)),
         "concrete 0": ("Concrete", dict(f=0.0)), "concrete 0.3": ("Concrete", dict(f=0.3)), "concrete 1": ("Concrete", dict(f=1.0)),
         "brb": ("BRB Hardening", BRB), "brb accumulated": ("BRB Hardening", dict(BRB, a_pos=0.7, a_neg=0.7)),
         "degrading": ("Degrading", dict(DEG, s=0.5)), "degrading s 1": ("Degrading", dict(DEG, s=1.0)),
         "degrading accumulated": ("Degrading", dict(DEG, s=0.0, w=1.0, a_pos=0.5, a_neg=0.5))}
_r = np.random.default_rng(1)
PATHS = {"steady": [0.02, -0.02] * 3, "growing": [0.0005, -0.0005, 0.003, -0.003, 0.01, -0.01, 0.03, -0.03, 0.045, -0.045, 0.0],
         "shrinking": [0.03, -0.03, 0.015, -0.015, 0.006, -0.006, 0.002, -0.002, 0.0], "inside": [0.03, -0.03, 0.01, 0.0, 0.01, -0.005, 0.005, -0.03, 0.03],
         "one way": [0.01, 0.004, 0.02, 0.012, 0.04, 0.03, 0.045], "off centre": [0.03, 0.02, 0.03, 0.01, 0.03, -0.002, 0.035],
         "random": list(_r.uniform(-0.045, 0.045, 20))}


def _path(peaks, n):
    out = []
    for a, b in zip([0.0] + list(peaks[:-1]), peaks):
        out += np.linspace(a, b, n + 1)[1:].tolist()
    return np.array(out)


def _run(rule, pos, neg, xs):
    m = HingeMaterial(pos, neg, RULES[rule][0], drop=False, hparams=RULES[rule][1])
    F = []
    for x in xs:
        m.set_trial(np.array([x]))
        F.append(float(m.stress[0]))
        m.commit()
    return np.array(F)


def _made(rule, curve, neg):
    try:
        return HingeMaterial(CURVES[curve], neg, RULES[rule][0], drop=False, hparams=RULES[rule][1])
    except ValueError:
        return None


@pytest.mark.parametrize("neg", (None, "weak"), ids=("alike", "unlike"))
@pytest.mark.parametrize("curve", sorted(CURVES))
@pytest.mark.parametrize("rule", sorted(RULES))
def test_what_holds_whatever_the_rule(rule, curve, neg):
    neg = None if neg is None else (WEAK3 if curve in ("three", "fall") else WEAK)
    if _made(rule, curve, neg) is None:
        pytest.fail(f"{rule} refused {curve}")
    pos, h = CURVES[curve], 1.2 if "brb" in rule else 1.0
    cap_p, cap_n = max(f for _d, f in pos) * h, max(abs(f) for _d, f in (neg or [(0, -f) for _x, f in pos])) * h
    for name, peaks in PATHS.items():
        n = 60
        xs = _path(peaks, n)
        F = _run(rule, pos, neg, xs)
        # any number of steps (the accumulated deformation, a sum over the steps, to 3e-4 of the strength)
        tol = 3e-4 if "accumulated" in rule else 1e-4 if neg else 1e-6
        assert F[n - 1::n] == pytest.approx(_run(rule, pos, neg, _path(peaks, 1)), abs=tol * 140.0), name
        # no jump: nothing steeper than the elastic line (times the hardening), or than the backbone's own fall
        assert np.abs(np.diff(np.r_[0.0, F])).max() <= K * h * 1.02 * np.abs(np.diff(np.r_[0.0, xs])).max(), name
        assert F.max() <= cap_p * (1 + 1e-9) and F.min() >= -cap_n * (1 + 1e-9), name
        # energy: what has been put in never falls below what the elastic part gives back
        x, f = np.r_[0.0, xs], np.r_[0.0, F]
        W = np.r_[0.0, np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(x))]
        tol = 0.5 * 140.0 * np.abs(np.diff(x)).max()  # (corners within a step: the trapezoid's own error)
        assert (W - 0.5 * f * f / K).min() >= -tol, name
        if rule == "elastic":
            assert abs(W[np.abs(x) < 1e-12]).max(initial=0.0) <= 2 * tol, name
        if neg is None and not rule.startswith("concrete") and rule != "pivot eta":  # (its two sides' parameters are not alike)
            assert _run(rule, pos, None, -xs) == pytest.approx(-F, abs=1e-7), name


@pytest.mark.parametrize("rule", sorted(RULES))
def test_a_trial_leaves_no_trace(rule):
    xs = _path(PATHS["inside"], 7)
    a, b = (HingeMaterial(CURVES["hard"], WEAK, RULES[rule][0], drop=False, hparams=RULES[rule][1]) for _ in range(2))
    for x in xs:
        a.set_trial(np.array([x]))
        for y in (0.05, -0.05, -x, x):
            b.set_trial(np.array([y]))
        assert float(a.stress[0]) == float(b.stress[0]) and float(a.tangent[0]) == float(b.tangent[0])
        a.commit()
        b.commit()
        b.set_trial(np.array([0.03]))
        b.revert()


@pytest.mark.parametrize("rule", [r for r in sorted(RULES) if r != "elastic"])
@pytest.mark.parametrize("curve", ("hard", "fall"))
def test_one_way_is_the_backbone(rule, curve):
    d, f = zip((0.0, 0.0), *CURVES[curve])
    xs = np.linspace(0.0, 0.05, 101)[1:]
    assert _run(rule, CURVES[curve], None, xs) == pytest.approx(np.interp(xs, d, f), abs=1e-7)


# ------------------------------------------------------------------ the loops by hand
def _area(rule, curve="flat", D=0.02, cycles=4, neg=None, hp=None, n=2000):
    """The last full cycle's work, exact to the corners (n steps a way)."""
    xs = _path([D, -D] * cycles, n)
    m = HingeMaterial(CURVES[curve], neg, RULES[rule][0] if rule in RULES else rule, drop=False, hparams=hp or RULES.get(rule, ("", {}))[1])
    F = []
    for x in xs:
        m.set_trial(np.array([x]))
        F.append(float(m.stress[0]))
        m.commit()
    x, f = xs[-2 * n - 1:], np.array(F[-2 * n - 1:])
    return float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(x)))


def test_the_areas_by_hand():
    """Elastic - perfectly plastic, Fy 100, dy 0.001, to +-0.02."""
    Fy, dy, D = 100.0, 0.001, 0.02
    whole = 4 * Fy * (D - dy)  # (a parallelogram: base 2 (D - dy), height 2 Fy)
    assert _area("isotropic") == pytest.approx(whole, rel=1e-4) and _area("kinematic") == pytest.approx(whole, rel=1e-4)
    # Takeda (simplified): down at K from (D, Fy), from no force at D - dy straight to (-D, -Fy): two triangles, each on the base
    # 2 (D - dy) ... of height Fy: 2 x (1/2) x (2 D - dy) x Fy, less the unloading triangles counted twice
    corners = [(D, Fy), (D - dy, 0.0), (-D, -Fy), (-D + dy, 0.0)]
    shoe = 0.5 * abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(corners, corners[1:] + corners[:1])))
    assert shoe == pytest.approx(2 * Fy * (D - dy)) and _area("takeda") == pytest.approx(shoe, rel=1e-4)
    assert _area("elastic") == pytest.approx(0.0, abs=1e-6)
    # Degrading: f2 = 0.5 of the kinematic (plastic deformation 0.019 of the levels 0.005, 0.02: f = 0.7 - 0.2 x 0.014 / 0.015)
    f = 0.7 - 0.2 * (D - dy - 0.005) / 0.015
    for s in (0.0, 0.4, 1.0):
        assert _area("Degrading", hp=dict(DEG, s=s)) == pytest.approx(f * whole, rel=1e-3)
    # BRB: each side times 1 + 0.2 x 0.019 / 0.02
    assert _area("brb") == pytest.approx((1 + 0.2 * 0.019 / 0.02) * whole, rel=1e-4)


def test_brb_by_hand_unlike_sides_and_accumulated():
    """The tension strength hardened by the shortening and the other way; the factor is set when the force turns to that side."""
    hp = dict(h_pos=1.5, h_neg=1.2, x2_pos=0.04, x2_neg=0.02, x4_pos=0.1, x4_neg=0.2, a_pos=0.25, a_neg=1.0)
    m = HingeMaterial(CURVES["flat"], None, "BRB Hardening", drop=False, hparams=hp)
    got = []
    for x in _path([0.02, -0.01, 0.02], 300):
        m.set_trial(np.array([x]))
        got.append(float(m.stress[0]))
        m.commit()
    p = 0.019  # (plastic deformation at +0.02; back to -0.01 + 0.001 = -0.009; kinematic: the same, 0.028 more)
    fn = 0.25 * (1 + 0.5 * p / 0.1) + 0.75 * (1 + 0.5 * p / 0.04)
    fp = 1 + 0.2 * (p + 0.028) / 0.2
    assert got[299] == pytest.approx(100.0) and got[599] == pytest.approx(-100.0 * fn, rel=1e-9) and got[899] == pytest.approx(100.0 * fp, rel=1e-9)


def test_concrete_by_hand():
    """Compression +, 0.3 and 1: down from (0.02, F) aimed at the pivot P (2 Fmax / K - d(Fmax), K times that); no force past zero;
    back up from there along a line from P to the reloading secant, which starts at (1 - f) of the unloading line's zero."""
    pos = CURVES["fall"]
    dpk, Fpk = 0.02, 130.0
    xp = 2 * Fpk / K - dpk
    yp = K * xp
    k = (Fpk - yp) / (dpk - xp)
    x0 = dpk - Fpk / k
    assert k == pytest.approx(K / 2)
    for f in (0.0, 0.3, 1.0):
        m = HingeMaterial(pos, None, "Concrete", drop=False, hparams=dict(f=f))

        def go(a, b, n=50):
            for x in np.linspace(a, b, n + 1)[1:]:
                m.set_trial(np.array([x]))
                out = float(m.stress[0])
                m.commit()
            return out
        go(0.0, dpk)
        assert go(dpk, 0.019) == pytest.approx(Fpk - k * 0.001, rel=1e-9)
        assert go(0.019, 0.012) == pytest.approx(0.0, abs=1e-9)
        xs = (1 - f) * x0
        for back in (0.0121, 0.013, 0.015, 0.018, 0.0199):  # (on the way up, further each time)
            line = -yp / (0.012 - xp) * (back - 0.012)  # (from the pivot through no force at 0.012)
            sec = max(Fpk / (dpk - xs) * (back - xs), 0.0) if back > xs else 0.0
            m.set_trial(np.array([back]))
            assert float(m.stress[0]) == pytest.approx(min(line, sec), rel=1e-6, abs=1e-6)
            m.revert()


def test_pivot_corners_by_hand():
    """a 8, b 0.5, a falling curve, to +0.03 (F 60, past the peak 130) and back: unloading aims at P1 (-8 Fy / K, -8 Fy); from no
    force to PP2 on the elastic line at b2 Fy (that side has not lost strength); from there the elastic line up to the backbone.
    Then from -0.03: b1* = 60 / 130 x 0.5 (F_t, the strength at the peak - not the yield force, read so before)."""
    Fy, F1 = 100.0, 60.0
    m = HingeMaterial(CURVES["fall"], None, "Pivot", drop=False, hparams=dict(a1=8.0, a2=8.0, b1=0.5, b2=0.5, eta=0.0))

    def go(a, b, n=1):
        for x in np.linspace(a, b, n + 1)[1:]:
            m.set_trial(np.array([x]))
            out = float(m.stress[0])
            m.commit()
        return out
    go(0.0, 0.03, 60)
    k = (F1 + 8 * Fy) / (0.03 + 8 * Fy / K)
    x0 = 0.03 - F1 / k
    assert go(0.03, 0.028) == pytest.approx(F1 - k * 0.002, rel=1e-9)
    assert go(0.028, 0.01) == pytest.approx(-50.0 * (x0 - 0.01) / (x0 + 0.0005), rel=1e-9)
    assert go(0.01, -0.0005) == pytest.approx(-50.0, rel=1e-9)  # (at the pinching point itself)
    assert go(-0.0005, -0.0009) == pytest.approx(-90.0, rel=1e-9)
    assert go(-0.0009, -0.03, 60) == pytest.approx(-F1, rel=1e-9)
    b1 = F1 / 130.0 * 0.5
    go(-0.03, b1 * Fy / K, 1)
    assert float(m.stress[0]) == pytest.approx(b1 * Fy, rel=1e-9)
    # on: the line from PP4 to S1, the strength it has left
    x = 0.015
    assert go(b1 * Fy / K, x) == pytest.approx(b1 * Fy + (F1 - b1 * Fy) * (x - b1 * Fy / K) / (0.03 - b1 * Fy / K), rel=1e-9)


# ------------------------------------------------------------------ in the structure
def _cases(m, chain, **kw):
    before = None
    for name, loads, control, to in chain:
        a = dict(geometric_nonlinearity="None", n_steps=10, monitored_point="Z", monitored_dof="UX")
        if control == "Displacement":
            a["target_displacement"] = to
        m.add_nonlinear_static_case(name, loads, control=control, initial_case=before, **{**a, **kw})
        before = name


@pytest.mark.parametrize("angle", (0.0, 22.5, 45.0, 67.5, 90.0, 200.0))
def test_the_axial_force_changed_between_the_cycles(angle):
    """|P| / 2000 + |M2| / 400 + |M3| / 400 = 1, elastic - perfectly plastic: pushed, the axial force changed 0, 600, -400, 1000 kN,
    pushed the other way: the tip's force over its arm is the surface's at the axial force of the moment, whatever went before; and
    taken away, the hinge stays turned."""
    import test_hinge_define_gaps_20261223 as G
    import test_hinge_surfaces_independent_20261223 as S
    m = G._model(prop=S._typed("double"), dof="M3", geometric="None", target=0.5)
    f = m.frames["F"]
    f.angle, f.hinge_no_drop = angle, False
    z = m.points["Z"] if "Z" in m.points else max(m.points.values(), key=lambda p: p.z)
    m.add_load_pattern("DP", "Other", 0.0)
    m.add_point_load(z, "DP", force=(0.0, 0.0, -1.0))
    m.load_cases.clear()
    lat = next(p for p in m.load_patterns if any(q.pattern == p and q.force[0] for q in z.loads))
    P, chain, want = [0.0, 600.0, -400.0, 1000.0], [], {}
    for i, p in enumerate(P):
        s = 1.0 if i % 2 == 0 else -1.0
        want[f"L{i}"] = s * 400.0 * (1 - abs(p) / 2000.0) / (abs(math.cos(math.radians(angle))) + abs(math.sin(math.radians(angle)))) / 6.0
        if i:  # (the lateral load taken off first: at its strength the hinge carries no more axial force)
            chain.append((f"U{i}", {lat: -want[f"L{i - 1}"] / m_load(z, lat)}, "Load", None))
            chain.append((f"P{i}", {"DP": p - P[i - 1]}, "Load", None))
        chain.append((f"L{i}", {lat: 1.0}, "Displacement", s * 3.0))
    _cases(m, chain, monitored_point=z.name)
    r = analyze(m, [c[0] for c in chain])
    turned = [math.hypot(h["R2"], h["R3"]) for h in (r.hinge_results(f"U{i}")[0] for i in (1, 2, 3))]
    assert min(turned) > 0.02  # (no load, still turned)
    for i, p in enumerate(P):
        h, c = r.hinge_results(f"L{i}")[0], r.pushover_curve(f"L{i}")
        assert h["P"] == pytest.approx(-p, abs=1e-3)
        assert c[-1]["BaseForce"] == pytest.approx(want[f"L{i}"], rel=1e-5)
        assert max(abs(q["BaseForce"]) for q in c) <= max(abs(want[f"L{i}"]), abs(c[0]["BaseForce"])) * (1 + 1e-6)
        assert (abs(h["M2"]) + abs(h["M3"])) / 400.0 + p_share(p) == pytest.approx(1.0, rel=1e-5)


def p_share(p):
    return abs(p) / 2000.0


def m_load(point, pattern):
    return next(q.force[0] for q in point.loads if q.pattern == pattern)


def test_files_of_before_are_told_which_hinges():
    from structstudio.model import Model
    from structstudio.model.nonlinear import HingeProperty
    from test_fiber_with_hinges_20261224 import column
    m = column(None, P=0.0)
    flat2, three = [(0, 1), (0.01, 1)], [(0, 1), (0.01, 1.1), (0.02, 1.2)]
    for name, rule, hp, neg in (("PV", "Pivot", {}, None), ("C0", "Concrete", {"f": 0.0}, None), ("C7", "Concrete", {"f": 0.7}, None),
                                ("DG", "Degrading", {}, None), ("B0", "BRB Hardening", {"h_pos": 1.2}, None), ("BA", "BRB Hardening", {"a_pos": 0.3}, None),
                                ("KU", "Kinematic", {}, [(0, -1), (0.01, -1), (0.02, -0.2)]), ("KS", "Kinematic", {}, [(0, -1), (0.01, -1.1), (0.02, -1.2)]),
                                ("TK", "Takeda", {}, None), ("IS", "Isotropic", {}, None)):
        m.add_hinge_property(HingeProperty(name, "M3", three if neg else flat2, points_neg=neg, force_sf=50.0, hysteresis=rule, hyst_params=hp))
        m.assign_hinge("F", name, 0.0)

    def said(version):
        return [x for x in Model.from_dict({**m.to_dict(), "schema_version": version}).older_hinges if "loops" in x or "rotation" in x]
    m.load_cases["PU"].initial_case = None
    assert said("2.22") == []  # (one push from rest: nothing turns them back)
    m.add_nonlinear_static_case("PB", {"LAT": 1.0}, control="Displacement", monitored_point="Z", monitored_dof="RY", target_displacement=0.01,
                                initial_case="PU")
    a, b = said("2.22")
    assert a.endswith(": PV, C7, DG, BA, KU") and b.endswith(": PB") and said("2.23") == []


def test_sides_that_harden_over_unlike_points():
    """Three points one way, a peak at the second the other: each side pushed alone is its own backbone, and a push back after the other
    side has yielded comes to it too (before: the positive side's springs both ways, 160 where the backbone has 80)."""
    pos, neg = CURVES["three"], WEAK3
    for rule in ("kinematic", "degrading", "brb"):
        f = _run(rule, pos, neg, np.linspace(0, -0.06, 121)[1:])
        assert f == pytest.approx(-np.interp(np.linspace(0, 0.06, 121)[1:], *zip((0.0, 0.0), *[(d, -q) for d, q in neg])), abs=1e-7)
        g = _run(rule, pos, neg, _path([0.02, -0.02], 200))
        assert -80.0 * 1.2 * (1 + 1e-9) <= g[-1] <= -80.0 * (1 - 1e-6)
