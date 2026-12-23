"""22 Dec 2026 (Codex P0-04, P0-05): the falling parts of a hinge's curve - the strength is the curve's whatever the step,
the state is of the curve the case follows, the negative stiffness limit acts where it is given."""
import dataclasses
import json

import numpy as np
import pytest

from structstudio.api import analyze
from structstudio.model import Model
from structstudio.model.nonlinear import HingeProperty
from test_hinge_place_exact_20261222 import L, _curved, _model
from test_hinge_yield_rotation_20261222 import _hinge

POINTS = [(0.0, 1.0), (0.010, 1.08), (0.020, 1.10), (0.025, 0.55), (0.030, 0.20), (0.060, 0.20)]
NAMES = ["B", "BC", "C", "CD", "D", "E"]


def _curve(r):
    if r > POINTS[-1][0]:
        return 0.02  # (nothing left: the least the program keeps)
    return float(np.interp(r, [p[0] for p in POINTS], [p[1] for p in POINTS]))


def _extra(dof="IPMM", **k):
    return HingeProperty("H", dof, list(POINTS), force_sf=0.0 if dof == "IPMM" else 100.0, deformation_sf=1.0,
                         acceptance=(0.005, 0.01, 0.02), hysteresis="Isotropic", pm_surface="AISC H1",
                         yield_from_member=dof == "IPMM", point_labels=list(NAMES), **k)


# ------------------------------------------------------------------ the hinge itself, its rotation given
@pytest.mark.parametrize("ax", ["M3", "M2"])
def test_the_strength_at_every_point_of_the_curve(ax):
    """Rotation given: the moment is the curve's just before, at and after each point - in one step from the origin or
    in many."""
    _m, h = _hinge(_extra(), drop=True)
    i = h.dims.index(ax)
    My = float(h.ref[i])  # (the surface on this axis)
    at = [1e-7] + [r + e for r in (0.010, 0.020, 0.025, 0.030, 0.060) for e in (-1e-6, 0.0, 1e-6)] + [0.005, 0.0225, 0.0275,
                                                                                                     0.045, 0.08]
    for steps in (1, 50):
        for r in sorted(at):
            h.reset()
            for f in np.linspace(1.0 / steps, 1.0, steps):
                x = np.zeros(3)
                x[i] = f * r + My * _curve(f * r) / h.kh[i]  # (the plastic rotation and the hinge's own elastic part)
                q, _K = h.set_trial(x)
                h.commit()
            near = min(abs(r - p[0]) for p in POINTS) <= 1.1e-6
            if not (near and r > 0.059):  # (at E itself: before or after the loss)
                assert abs(q[i]) / My == pytest.approx(_curve(r), abs=2e-6), (steps, r)
            st = h.state_and_performance()[0]
            lab = "B to C" if r <= 0.020 else "C to D" if r <= 0.030 else "D to E" if r <= 0.060 else ">E"
            assert st == lab or near, (steps, r, st)


def test_unloading_and_reloading_on_the_way_down():
    _m, h = _hinge(_extra(), drop=True)
    i = h.dims.index("M3")

    def go(r):
        x = np.zeros(3)
        x[i] = r
        q, _K = h.set_trial(x)
        h.commit()
        return float(q[i])
    for r in np.linspace(0.0, 0.0275, 56):
        top = go(r)
    s = h.state_and_performance()[0]
    q0 = abs(top)
    back = abs(go(0.0275 - 0.5 * q0 / h.kh[i]))  # (elastic: half the force off)
    assert back == pytest.approx(0.5 * q0, rel=1e-6) and h.state_and_performance()[0] == s == "C to D"
    again = abs(go(0.0275))
    assert again == pytest.approx(q0, rel=1e-9)  # (no strength lost or won by the loop)


# ------------------------------------------------------------------ in a member
def _push(p, n, dof, target=0.48, limit=None):
    m = _model(prop=p, dof=dof, target=target, geometric="None")
    m.frames["F"].hinge_no_drop = False
    m.frames["F"].hinge_negative_stiffness = limit
    if dof == "IPMM":
        z = m.points["Z"]
        from structstudio.mesh.geometry import frame_axes
        z.loads = [dataclasses.replace(z.loads[0], force=tuple(frame_axes(np.zeros(3), np.array([0, 0, L]), 0.0)[1]))]
        m.load_cases["PU"].monitored_dof = "UX" if abs(z.loads[0].force[0]) > 0.5 else "UY"
        sg = np.sign(z.loads[0].force[0] or z.loads[0].force[1])
        m.load_cases["PU"].target_displacement = float(sg) * target
    m.load_cases["PU"].n_steps = n
    r = analyze(m, ["PU"])
    return r, r.pushover_curve("PU")


def test_step_size_does_not_change_the_strength():
    """A curve that falls faster than the member unloads: the hinge falls on to D - E whatever the step, and carries
    what the curve says there (it carried the strength after E); told in words."""
    base = None
    for n in (30, 60, 120, 240, 480):
        r, c = _push(_extra(), n, "IPMM")
        rows = [r.hinge_results("PU", s)[0] for s in range(len(c) - 1)]
        My = base = base or max(abs(x["Force"]) for x in rows) / 1.10
        peak = max(abs(q["BaseForce"]) for q in c)
        assert peak == pytest.approx(1.10 * My / L, rel=3e-3)
        for x in rows:
            p = abs(x["PlasticDeformation"])
            if x["State"] != "A to B" and p > 1e-6:
                assert abs(x["Force"]) == pytest.approx(My * _curve(p), rel=5e-3), (n, p)
        assert any("snap-back" in w for w in r.cases["PU"].warnings)
        first = next(x for x in rows if x["State"] == "D to E")
        # equilibrium after the fall: what the elastic member gives back, 3 E I / L
        EI = 200e6 * r.model.frame_sections["WS"].I33
        k = next(s for s, x in enumerate(rows) if x is first)
        tip = abs(c[k + 1]["Displacement"])
        want = tip / L - 0.20 * My * L / (3.0 * EI) - 0.20 * My / L / (80e6 * 0.3 * 0.010) / L * L / L
        assert abs(first["PlasticDeformation"]) == pytest.approx(want, rel=2e-2)


def test_a_curve_the_member_can_follow_is_followed():
    """The same points twice as far apart in the falling part: C - D is on the way, no word of a snap-back."""
    p = _extra("M3")
    p.points = [(0.0, 1.0), (0.010, 1.08), (0.020, 1.10), (0.045, 0.55), (0.070, 0.20), (0.100, 0.20)]
    r, c = _push(p, 120, "M3", 0.6)
    seen = [r.hinge_results("PU", s)[0] for s in range(len(c) - 1)]
    down = [x for x in seen if x["State"] == "C to D"]
    assert len(down) > 5
    xs, ys = zip(*p.points)
    for x in down:
        assert abs(x["Force"]) == pytest.approx(100.0 * np.interp(abs(x["PlasticDeformation"]), xs, ys), abs=0.02)


@pytest.mark.parametrize("limit", [None, 0.01, 0.025, 0.05, 0.10, 0.20])
@pytest.mark.parametrize("rest", [0.2, 0.5, 0.0])
def test_state_and_force_are_of_one_curve(limit, rest):
    """100 -> 110 at 0.02, down to ``rest``, E at 0.04: at every step the force is that of the state shown - the drops as
    defined, or with the limit no steeper than that part of 4 E I / L."""
    p = HingeProperty("H", "M3", [(0.0, 1.0), (0.02, 1.1), (0.02, rest), (0.04, rest)], force_sf=100.0, deformation_sf=1.0,
                      acceptance=(0.005, 0.01, 0.02), hysteresis="Isotropic")
    r, c = _push(p, 120, "M3", limit=limit)
    rows = [r.hinge_results("PU", s)[0] for s in range(len(c) - 1)]
    k = 4.0 * 200e6 * r.model.frame_sections["WS"].I33 / L
    if limit is None:
        xC = xD = 0.02
        xE, x0 = 0.04, 0.04
    else:
        xC, xD = 0.02, 0.02 + (110.0 - 100.0 * rest) / (limit * k)
        xE = max(0.04, xD)
        x0 = xE + 100.0 * rest / (limit * k)
    seen = set()
    for x in rows:
        d, f, s = abs(x["PlasticDeformation"]), abs(x["Force"]), x["State"]
        seen.add(s)
        if s == "A to B":
            assert f <= 100.0 + 1e-6
        elif s == "B to C":
            assert d <= xC + 2e-4 and f == pytest.approx(100.0 + 500.0 * d, rel=1e-3)
        elif s == "C to D":
            assert xC - 1e-9 <= d <= max(xD, 0.0) + 0.03 * (limit is None) + 1e-4
            if limit is not None:
                assert f == pytest.approx(110.0 - limit * k * (d - xC), abs=0.3)
        elif s == "D to E":
            assert d <= xE + (0.02 if limit is None else 1e-3)
            assert f == pytest.approx(100.0 * rest, abs=1e-3) or (limit is None and f <= 100.0 * rest + 1e-3)
        else:
            assert s == ">E" and d >= xE - 1e-3 and f <= 100.0 * rest + 1e-3
            if d > x0 + 1e-3:
                assert f == pytest.approx(0.0, abs=1e-6)
    assert "C to D" in seen
    if limit is None:
        assert ">E" in seen
        # (once the drop is released, no more C to D: Codex's five stayed there to the end with nothing left)
        last = [x for x in rows if abs(x["Force"]) < 1e-6]
        assert last and (rest == 0.0 or all(x["State"] == ">E" for x in last))


def test_the_limit_acts_on_interacting_hinges_too():
    r, c = _push(_extra(), 120, "IPMM", limit=0.25)
    rows = [r.hinge_results("PU", s)[0] for s in range(len(c) - 1)]
    My = max(abs(x["Force"]) for x in rows) / 1.10
    k = 0.25 * 4.0 * 200e6 * r.model.frame_sections["WS"].I33 / L
    down = [x for x in rows if x["State"] == "C to D"]
    assert len(down) > 10
    for x in down:
        d = abs(x["PlasticDeformation"])
        if d < 0.020 + 0.55 * My / k:
            assert abs(x["Force"]) == pytest.approx(1.10 * My - k * (d - 0.020), rel=5e-3)


def test_a_ratio_over_a_half_is_said():
    p = _extra("M3")
    r, _c = _push(p, 20, "M3", limit=0.9)
    assert any("0.5 used" in w for w in r.am.warnings + r.cases["PU"].warnings + getattr(r, "warnings", []))


# ------------------------------------------------------------------ files of before
def test_an_older_file_is_read_as_it_was():
    m = _curved(offsets=(0.3, 0.3, 0.0))
    m.frames["F"].hinges[0].relative_distance = 0.4
    d = json.loads(m.to_json())
    assert d["schema_version"] == "2.19"
    new = Model.from_json(json.dumps(d))
    assert new.hinge_properties["H"].curve_length_of == "clear" and not new.older_hinges
    d["schema_version"] = "2.14"
    d["frames"]["F"]["hinge_negative_stiffness"] = 0.1
    d["hinge_properties"]["H"].pop("curve_length_of", None)
    d.get("defaults", {}).get("HingeProperty", {}).pop("curve_length_of", None)
    old = Model.from_json(json.dumps(d))
    assert old.hinge_properties["H"].curve_length_of == "joints" and old.frames["F"].hinge_negative_stiffness is None
    from test_hinge_place_exact_20261222 import _built
    assert _built(old)[0]["used"]["points"][1][0] == pytest.approx(0.030, rel=1e-9)  # (0.05 x 0.1 x 6)
    text = " ".join(old.older_hinges)
    assert "between their ends" in text and "Joint to joint" in text
    old.hinge_properties["H"].curve_length_of = "clear"
    assert _built(old)[0]["used"]["points"][1][0] == pytest.approx(0.027, rel=1e-9)
    assert Model.from_json(old.to_json()).hinge_properties["H"].curve_length_of == "clear"


def test_the_window_offers_the_clear_length_to_an_older_property():
    pytest.importorskip("PySide6")
    from PySide6 import QtWidgets
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
    m = _curved()
    P = m.hinge_properties
    for old in (True, False):
        P["H"].curve_length_of = "joints" if old else "clear"
        d = HG.HingePropertiesDialog(Document(m), None, edit="H", props=P)
        assert d.curve_of.isHidden() is not old and d.curve_of.isChecked() is old
        if old:
            d.curve_of.setChecked(False)
        d.accept()
        assert P["H"].curve_length_of == "clear"
        d.deleteLater()
