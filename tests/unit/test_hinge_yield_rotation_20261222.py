"""22 Dec 2026 (Codex P0-03): Use Yield Rotation of an interacting hinge is one physical curve however many angles it is
typed at - the shape is interpolated between the angles, the yield rotation is that of the hinge's own angle."""
import dataclasses
import math

import pytest

from structstudio.api import analyze
from structstudio.engine.nonlinear.builder import NonlinearBuilder
from structstudio.engine.solvers import Engine
from structstudio.mesh.mesher import build_analysis_model
from structstudio.model.nonlinear import HingeProperty
from test_hinge_place_exact_20261222 import _built, _model

SHAPE = [(0.0, 1.0), (1.0, 1.1), (1.0, 0.2), (3.0, 0.2)]
ANGLES = [0.0, 15.0, 22.5, 30.0, 45.0, 60.0, 67.5, 75.0, 90.0]


def _prop(angles=None, dof="IPMM", **k):
    p = HingeProperty("H", dof, list(SHAPE), force_sf=0.0, deformation_sf=1.0, acceptance=(0.25, 0.5, 1.0),
                      hysteresis="Isotropic", pm_surface="AISC H1", yield_from_member=True, use_yield_deformation=True, **k)
    if angles:
        p.pm_curves = [{"P": 0.0, "angle": a, "points": list(SHAPE), "acceptance": (0.25, 0.5, 1.0)} for a in angles]
    return p


def _hinge(p, shape=None, drop=False):
    m = _model(prop=p, dof=p.dof)
    m.frames["F"].hinge_no_drop = not drop
    if shape:
        for k, v in shape.items():
            setattr(m.frame_sections["WS"], k, v)
        m.frame_sections["WS"].update_properties()
    am = build_analysis_model(m)
    b = NonlinearBuilder(m, am, Engine(m, am).asm)
    return m, b.coupled_hinge(p, b.asm.frames[0], "I", m.frames["F"])


def _at(h, th):
    q = [0.0] * len(h.dims)
    q[h.dims.index("M2")], q[h.dims.index("M3")] = 1e4 * math.cos(math.radians(th)), 1e4 * math.sin(math.radians(th))
    y = h._first_yield(q)
    return float(y["pts"][1, 0]), tuple(float(v) for v in y["acc"])


@pytest.mark.parametrize("shape", [None, {"t2b": 0.12, "tfb": 0.02}])
def test_one_physical_curve_however_it_is_typed(shape):
    from structstudio.model.section_shapes import section_properties
    m, one = _hinge(_prop(), shape)
    s = m.frame_sections["WS"]
    sp = section_properties(s, torsion=False)
    fye = m.materials["ST"].fye or 345e3 * (one and _prop().yield_factor or 1.0)
    t2, t3 = (Z / I * fye / 200e6 * 6.0 / 6.0 for Z, I in ((sp.Z22, sp.I22), (sp.Z33, sp.I33)))
    many = [_hinge(_prop(a), shape)[1] for a in ([0.0, 90.0, 180.0, 270.0], [0.0, 45.0, 90.0, 180.0, 270.0],
                                                 [15.0 * k for k in range(24)])]
    for quad in (0.0, 90.0, 180.0, 270.0):
        for a in ANGLES:
            th = quad + a
            want = 1.0 / math.sqrt((math.cos(math.radians(th)) / t2) ** 2 + (math.sin(math.radians(th)) / t3) ** 2)
            for h in [one] + many:
                c, acc = _at(h, th)
                assert c == pytest.approx(want, rel=1e-9), th
                assert acc == pytest.approx((0.25 * want, 0.5 * want, want), rel=1e-9)
    # nothing jumps at 0 / 360, nor anywhere between
    for h in [one] + many:
        assert _at(h, 359.999)[0] == pytest.approx(_at(h, 0.001)[0], rel=1e-9)
        v = [_at(h, 0.5 * k)[0] for k in range(721)]
        assert max(abs(x - y) for x, y in zip(v, v[1:])) < 0.02 * max(v)


def test_shapes_that_differ_are_between_their_angles():
    p = _prop([0.0, 90.0, 180.0, 270.0])
    for c in p.pm_curves:
        if c["angle"] in (90.0, 270.0):
            c["points"] = [(0.0, 1.0), (3.0, 1.1), (3.0, 0.2), (4.0, 0.2)]
    _m, h = _hinge(p)
    k = h.yield_rotation(30.0)
    assert _at(h, 30.0)[0] == pytest.approx(k * (1.0 + 2.0 * 30.0 / 90.0), rel=1e-12)


def test_the_analysis_and_the_converted_hinge_follow():
    """Pushed at 45 degrees: one curve, the same typed at 45 too, and the generated hinge converted - one answer."""
    def push(p):
        m = _model(prop=p, dof="IPMM", target=0.3, geometric="None")
        z = m.points["Z"]
        z.loads = [dataclasses.replace(z.loads[0], force=(1.0, 1.0, 0.0))]
        r = analyze(m, ["PU"])
        return m, r, [q["BaseForce"] for q in r.pushover_curve("PU")]
    m, r, a = push(_prop())
    _m, _r, b = push(_prop([0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]))
    assert a == pytest.approx(b, rel=1e-9)
    assert abs(r.hinge_results("PU")[0]["PlasticDeformation"]) > 0.005
    pytest.importorskip("PySide6")
    from structstudio.app.hinge_dialogs import converted_property
    row = _built(m)[0]
    q = converted_property(m, row, m.hinge_properties["H"], "H")
    q.name = "H"
    _m, _r, c = push(q)
    assert a == pytest.approx(c, rel=1e-9)
