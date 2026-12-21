"""23 Dec 2026 (owner: finish what has documents - leave only the comparison with ETABS) - the Pivot hysteresis
(Dowell, Seible & Wilson 1998, ACI Structural Journal 95(5), read from the paper: quadrants, pivot and pinching
points, modified model with eta), the Degrading hysteresis (CSI Analysis Reference Manual: the loop squeezed
toward the diagonal to f times the kinematic energy, split by s) and the Kinematic hysteresis of an unsymmetric
curve (CSI: "symmetrical pairs of points will be linked").  Expected values worked out here by hand."""
from __future__ import annotations

import numpy as np
import pytest

from structstudio.engine.nonlinear.materials import HingeMaterial

POS = [(0.001, 100.0), (0.05, 140.0)]  # K 1e5, Fy 100, hardening (140 - 100) / 0.049


def _go(m, d):
    m.set_trial(d)
    m.commit()
    return float(m.stress[0])


def _path(m, a, b, n=40):
    f = None
    for d in np.linspace(a, b, n)[1:]:
        f = _go(m, d)
    return f


def _bb(d):
    return 100.0 + 40.0 / 0.049 * (d - 0.001)


def test_pivot_rules_by_hand():
    """a1 = a2 = 10, b1 = b2 = 0.5, eta 0.  From +0.03 (F = S1) unloading aims at P1 (-10 Fy / K, -10 Fy) =
    (-0.01, -1000) and crosses zero at 0.03 - F/k; then (Q2) loading aims at PP2 (-0.0005, -50); past it the
    negative elastic line up to yield, then the backbone."""
    m = HingeMaterial(POS, None, "Pivot", drop=False, hparams=dict(a1=10, a2=10, b1=0.5, b2=0.5, eta=0.0))
    _path(m, 0.0, 0.03)
    F1 = _bb(0.03)
    k = (F1 + 1000.0) / (0.03 + 0.01)
    x0 = 0.03 - F1 / k
    assert _path(m, 0.03, 0.026) == pytest.approx(F1 - k * 0.004, rel=1e-9)
    f = _path(m, 0.026, 0.02)
    assert f == pytest.approx(-50.0 / (-0.0005 - x0) * (0.02 - x0), rel=1e-9)
    assert _path(m, 0.02, -0.0005, 80) == pytest.approx(-50.0, rel=1e-9)
    assert _path(m, -0.0005, -0.0008, 5) == pytest.approx(-80.0, rel=1e-9)
    assert _path(m, -0.0008, -0.02) == pytest.approx(-_bb(0.02), rel=1e-9)


def test_pivot_eta_rotates_the_elastic_line():
    """eta 1: the unloading line S1-P1 carried to (1 + eta) x P1's force gives P1*, the new elastic line K1* =
    F(P1*) / d(P1*); reloading from the negative side (Q4) aims at PP4*, where the line PP4-S1 meets K1*."""
    for eta in (0.0, 1.0):
        m = HingeMaterial(POS, None, "Pivot", drop=False, hparams=dict(a1=10, a2=10, b1=0.5, b2=0.5, eta=eta))
        _path(m, 0.0, 0.03)
        _path(m, 0.03, -0.03, 200)
        F1 = _bb(0.03)
        t = (F1 + (1 + eta) * 1000.0) / (F1 + 1000.0)
        xs = 0.03 + t * (-0.01 - 0.03)
        k1s = (1 + eta) * 1000.0 / -xs
        a, b = (0.0005, 50.0), (0.03, F1)
        kab = (b[1] - a[1]) / (b[0] - a[0])
        x_pp = (a[1] - kab * a[0]) / (k1s - kab)  # where F = k1s x meets the line a-b
        # from -0.03 up to zero force (toward P3), then on toward PP4* (x_pp, k1s x_pp)
        f = _path(m, -0.03, x_pp, 400)
        assert f == pytest.approx(k1s * x_pp, rel=1e-7)
        if eta == 0.0:
            assert x_pp == pytest.approx(0.0005) and f == pytest.approx(50.0)
        else:
            assert k1s < 1e5 and f > 50.0


def _loop_area(h, hp, amp=0.03, n=600):
    m = HingeMaterial(POS, None, h, drop=False, hparams=hp)
    path = [0.0]
    for a, b in ((0, amp), (amp, -amp), (-amp, amp), (amp, -amp), (-amp, amp)):
        path += list(np.linspace(a, b, n + 1))[1:]
    F = np.array([_go(m, d) for d in path])
    P = np.array(path)
    last = slice(len(P) - 2 * n - 1, len(P))
    return abs(np.trapezoid(F[last], P[last])), P[last], F[last]


DEG = dict(f0_pos=1, f1_pos=0.5, f2_pos=0.5, x1_pos=0.01, x2_pos=0.02, f0_neg=1, f1_neg=0.5, f2_neg=0.5,
           x1_neg=0.01, x2_neg=0.02)


def test_degrading_loop_is_f_times_the_kinematic_for_any_s():
    """Plastic excursion 0.03 - F / K > x2 (deformation SF 1): f = f2 = 0.5 - each steady cycle dissipates half
    the kinematic one, whatever s; s = 0 keeps the elastic unloading slope, s = 1 softens it."""
    kin, _p, _f = _loop_area("Kinematic", {})
    slopes = {}
    for s in (0.0, 0.5, 1.0):
        a, P, F = _loop_area("Degrading", dict(DEG, s=s))
        assert a == pytest.approx(0.5 * kin, rel=1e-5)  # (the trapezoid rule on 1200 samples)
        slopes[s] = (F[1] - F[0]) / (P[1] - P[0])
    assert slopes[0.0] == pytest.approx(1e5, rel=1e-6)
    assert slopes[1.0] < slopes[0.5] < slopes[0.0]


def test_degrading_no_change_while_loading_monotonically():
    m = HingeMaterial(POS, None, "Degrading", drop=False, hparams=dict(DEG, s=0.5))
    for d in np.linspace(0, 0.04, 81)[1:]:
        assert _go(m, d) == pytest.approx(_bb(d) if d > 0.001 else 1e5 * d, rel=1e-9)


def test_kinematic_unsymmetric_pairs_the_points():
    """+ side (0.001, 100), (0.05, 140); - side (0.002, -80), (0.04, -100).  Paired springs: k1+ = 1e5 - 816.3
    yielding at 0.001, k1- = 4e4 - 526.3 at 0.002, last slopes 816.3 / 526.3.  Back from +0.03 the first spring
    yields again after 0.001 + 0.002 (the loaded segment and its counterpart): the force there is
    -k1- x 0.002 + 816.3 x 0.027."""
    neg = [(0.002, -80.0), (0.04, -100.0)]
    m = HingeMaterial(POS, neg, "Kinematic", drop=False)
    assert m.iwan_paired and m.iwan_kn is not None
    kl_p, kl_n = 40.0 / 0.049, 20.0 / 0.038
    k1p, k1n = 1e5 - kl_p, 4e4 - kl_n
    assert _path(m, 0.0, 0.03) == pytest.approx(_bb(0.03), rel=1e-9)
    f = _path(m, 0.03, 0.027, 61)
    assert f == pytest.approx(-k1n * 0.002 + kl_p * 0.027, rel=1e-9)
    # elastic back from +0.03: the spring's + stiffness until its force is zero, then its - stiffness
    m2 = HingeMaterial(POS, neg, "Kinematic", drop=False)
    _path(m2, 0.0, 0.03)
    f1 = _path(m2, 0.03, 0.0295, 11)
    assert f1 == pytest.approx(_bb(0.03) - (k1p + kl_p) * 0.0005, rel=1e-9)
    # monotonic on the negative side: its own backbone
    m3 = HingeMaterial(POS, neg, "Kinematic", drop=False)
    assert _path(m3, 0.0, -0.03) == pytest.approx(-(80.0 + kl_n * 0.028), rel=1e-9)


def test_unsymmetric_kinematic_hinge_no_warning():
    import os
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from test_etabs_hinge_data_20261223 import _cant, _push
    from structstudio.model.nonlinear import HingeProperty
    p = HingeProperty("HK", "M3", points=[(0.0, 1.0), (0.02, 1.2)], points_neg=[(0.0, 0.8), (0.02, 0.9)],
                      force_sf=50.0, deformation_sf=1.0, hysteresis="Kinematic", drop_after_e=False)
    m, top = _cant(p)
    res = _push(m, top, 0.05, n=10)
    assert not [w for w in getattr(res, "warnings", []) or [] if "symmetric here" in w or "pairs the points" in w]


def test_pivot_degrading_parameters_checked():
    with pytest.raises(ValueError):
        HingeMaterial(POS, None, "Pivot", hparams=dict(a1=10, a2=10, b1=1.5, b2=0.5)).set_trial(0.001)
    with pytest.raises(ValueError):
        HingeMaterial(POS, None, "Degrading", hparams=dict(DEG, f1_pos=1.2)).set_trial(0.001)


def test_pivot_and_degrading_hinges_push_on_the_backbone():
    """A monotonic push is on the backbone whatever the hysteresis (the window's parameters reach the engine)."""
    import os
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from test_etabs_hinge_data_20261223 import _cant, _push
    from structstudio.model.nonlinear import HingeProperty
    out = []
    for h, hp in (("Kinematic", {}), ("Pivot", dict(a1=10, a2=10, b1=0.5, b2=0.5, eta=0.5)),
                  ("Degrading", dict(DEG, s=0.5))):
        p = HingeProperty("H", "M3", points=[(0.0, 1.0), (0.02, 1.2)], force_sf=50.0, deformation_sf=1.0,
                          hysteresis=h, hyst_params=hp, drop_after_e=False)
        m, top = _cant(p)
        out.append([c["BaseForce"] for c in _push(m, top, 0.05, n=10).pushover_curve("PUSH")])
    assert out[1] == pytest.approx(out[0], rel=1e-9) and out[2] == pytest.approx(out[0], rel=1e-9)
