"""22 Dec 2026 (owner: both ways, and go on) - the steel P-M2-M3 yield surfaces that ASCE 41-13 Eq. 9-4 does not give
(it is a one-plane curve), the yield deformations of concrete parametric hinges and strength loss inside a step.

* AISC 342-22: Eq. C3-4 to C3-8, read on the pages of the standard (pp. 40, 41; Commentary pp. 170 - 178, where C3-4
  is called the yield surface and a worked case is given);
* Section plastic: the section's outline and Fye only - answers by hand (rectangle, square, I, tee);
* the closest point on a polytope of thousands of planes (went round for minutes);
* ASCE 41-17 Table 10-5 (p. 147): the effective rigidities of columns."""
from __future__ import annotations

import math
import os
import sys
import time

import numpy as np
import pytest
from PySide6 import QtWidgets

sys.path.insert(0, os.path.dirname(__file__))
from test_codex_hinge_e1_e5_20261222 import _generated, _rc_column  # noqa: E402
from test_codex_retest_20261222 import E, FY, FYE, H, W1, W3, _column, _rows, _z  # noqa: E402

from structstudio import Model, analyze  # noqa: E402
from structstudio.engine.nonlinear import pmm_hinge as PH  # noqa: E402
from structstudio.model import section_shapes as SS  # noqa: E402
from structstudio.model.base import ModelError  # noqa: E402
from structstudio.model.nonlinear import HingeProperty  # noqa: E402
from structstudio.model.properties import FrameSection  # noqa: E402


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _loops(shape, **d):
    sol, hol = SS.shape_outline(SS.SHAPES[shape], dict(d, r=0.0) if shape == "I" else d)
    return list(sol) + list(hol)


def _mpc3(p):  # C3-5, C3-6
    return 1.0 - p / 2 if p < 0.2 else 9 / 8 * (1.0 - p)


def _mpc2(p):  # C3-7, C3-8 (wide flange)
    return 1.0 - p / 4 if p < 0.4 else 3 / 2 * (1.0 - p)


# ------------------------------------------------------------------ AISC 342-22
def test_aisc342_surface_by_its_equations():
    S = PH.Surface(PH.aisc342_c34(1000.0, 50.0, 100.0, True), (1000.0, 50.0, 100.0))
    for p in (0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.9):
        for sg in (-1.0, 1.0):
            assert S.gauge(np.array([sg * p, 0.0, _mpc3(p)])) == pytest.approx(1.0)
            assert S.gauge(np.array([sg * p, _mpc2(p), 0.0])) == pytest.approx(1.0)
    # (the Commentary's case, p. 178: P / Py = 0.3: 0.35 / 0.788 + 0.35 / 0.925 = 0.82)
    assert (_mpc3(0.3), _mpc2(0.3)) == (pytest.approx(0.788, abs=6e-4), pytest.approx(0.925))
    assert 0.35 / _mpc3(0.3) + 0.35 / _mpc2(0.3) == pytest.approx(0.82, abs=5e-3)
    # both moments: C3-4 itself at P = 0 and from 0.4 Pye; between, the convex surface of Fig. C-C3.4 up to 6 % past it
    worst = 0.0
    for p in np.linspace(0.0, 0.95, 39):
        for t in np.linspace(0.05, 0.95, 19):
            z = np.array([-p, t * _mpc2(p), (1.0 - t) * _mpc3(p)])  # (on C3-4)
            m = z.copy()
            lo, hi = 1.0, 1.5
            for _ in range(50):
                c = 0.5 * (lo + hi)
                m[1:] = c * z[1:]
                lo, hi = (c, hi) if S.gauge(m) <= 1.0 + 1e-12 else (lo, c)
            assert lo >= 1.0
            worst = max(worst, lo)
            if p == 0.0 or p >= 0.4:
                assert lo == pytest.approx(1.0, abs=1e-9)
    assert 1.05 < worst < 1.06


def test_other_sections_take_the_major_axis_curve_as_h1():
    a = PH.Surface(PH.aisc342_c34(1000.0, 50.0, 100.0, False), (1000.0, 50.0, 100.0))
    b = PH.Surface(PH.aisc_h1(1000.0, 1000.0, 50.0, 100.0), (1000.0, 50.0, 100.0))
    for d in np.random.default_rng(3).normal(size=(200, 3)):
        assert a.gauge(d) == pytest.approx(b.gauge(d), rel=1e-12)


# ------------------------------------------------------------------ the section's own surface
def _m_at(S, p, d):
    """The moments along the direction d (m2, m3) at the axial force p (reference units)."""
    lo, hi = 0.0, 3.0
    for _ in range(60):
        c = 0.5 * (lo + hi)
        lo, hi = (c, hi) if S.gauge(np.array([p, c * d[0], c * d[1]])) <= 1.0 else (lo, c)
    return lo


def test_plastic_surface_of_a_rectangle_and_a_square_by_hand():
    b, h = 0.2, 0.5
    P = SS.plastic_surface([np.array([(0, 0), (b, 0), (b, h), (0, h)])])
    A, Z3, Z2 = b * h, b * h ** 2 / 4, h * b ** 2 / 4
    S = PH.Surface(P, (A, Z2, Z3))
    for k in range(0, 20):  # M = Mp (1 - (P / Py)^2)
        p = k / 20.0
        assert _m_at(S, p, (0, 1)) == pytest.approx(1 - p * p, rel=1e-9)
        assert _m_at(S, -p, (1, 0)) == pytest.approx(1 - p * p, rel=1e-9)
    # a square bent about its diagonal: Z = a^3 / (3 sqrt 2), each component a^3 / 6 = 2/3 of a^3 / 4
    a = 0.3
    S = PH.Surface(SS.plastic_surface([np.array([(0, 0), (a, 0), (a, a), (0, a)])]), (a * a, a ** 3 / 4, a ** 3 / 4))
    assert _m_at(S, 0.0, (1, 1)) == pytest.approx(2 / 3, rel=1e-9)


@pytest.mark.parametrize("s", [W1, W3, dict(t3=0.6, t2=0.2, tf=0.017, tw=0.011)])
def test_plastic_surface_of_i_sections(s):
    """About the major axis by hand (the axis in the web, then in a flange); AISC 342-22's surface nowhere outside."""
    h, b, tf, tw = s["t3"], s["t2"], s["tf"], s["tw"]
    A, Z3, Z2, _i3, _i2 = _z(s)
    S = PH.Surface(SS.plastic_surface(_loops("I", **s)), (A, Z2, Z3))
    for k in range(0, 20):
        p = k / 20.0
        if p * A <= tw * (h - 2 * tf):
            m = 1 - (p * A) ** 2 / (4 * tw * Z3)
        else:
            y = h / 2 - (1 - p) * A / (2 * b)  # (the outer strips left for the moment)
            m = b * ((h / 2) ** 2 - y * y) / Z3
        assert _m_at(S, p, (0, 1)) == pytest.approx(m, rel=1e-9)
    W = PH.Surface(PH.aisc342_c34(1.0, 1.0, 1.0, True), (1.0, 1.0, 1.0))
    for d in np.random.default_rng(0).normal(size=(3000, 3)):
        assert S.gauge(d) <= W.gauge(d) * 1.012  # (1.2 %: its straight lines against the 0.6 % of the hull)


def _surface_column(surf, sec, shape="I", P=600.0, x=1.0, y=0.0, n=15, target=0.12):
    m = _column(W3, P=P, n=n, target=target if abs(x) >= abs(y) else 0.0, x=x, y=y)
    if shape != "I":
        s = FrameSection("B", material="S", shape=shape, **sec)
        s.update_properties()
        m.frame_sections["B"] = s
    c = m.load_cases["PUSH"]
    if abs(y) > abs(x):
        c.monitored_dof, c.target_displacement = "UY", math.copysign(target, y)
    else:
        c.target_displacement = math.copysign(target, x)
    m.hinge_properties["H"] = HingeProperty("H", "IPMM", points=[(0.0, 1.0), (0.3, 1.0)], yield_from_member=True,
                                            deformation_sf=1.0, pm_surface=surf, drop_after_e=False)
    return m


def test_analysis_on_the_new_surfaces():
    """A column pushed about both axes under P: the moments on each surface - AISC 342-22 at P = 0.5 Pye on C3-4."""
    A, z3, z2, _i3, _i2 = _z(W3)
    P = 0.5 * A * FYE
    t = time.time()
    r = _rows(analyze(_surface_column("AISC 342-22", W3, P=P, y=0.4), ["PUSH"]))[-1]
    u3, u2 = abs(r["M3"]) / (z3 * FYE), abs(r["M2"]) / (z2 * FYE)
    assert u3 / _mpc3(0.5) + u2 / _mpc2(0.5) == pytest.approx(1.0, rel=1e-6)
    q = _rows(analyze(_surface_column("Section plastic", W3, P=P, y=0.4), ["PUSH"]))[-1]
    S = PH.Surface(SS.plastic_surface(_loops("I", **W3), 192), (A, z2, z3))
    g = S.gauge(np.array([-0.5, abs(q["M2"]) / (z2 * FYE), abs(q["M3"]) / (z3 * FYE)]))
    assert 0.99 < g <= 1.0 + 1e-6 and abs(q["M3"]) > abs(r["M3"])
    assert time.time() - t < 30.0


def test_tee_has_its_own_strength_each_way():
    """A tee (300 x 20 flange, 280 x 12 stem) under 600 kN, by hand.  Local 2 is +X (the flange's side): pushed to +X
    the flange is compressed - the neutral axis in it, 227.07 kN m; to -X the stem - 169.18."""
    b, tf, tw, h = 0.3, 0.02, 0.012, 0.3
    A = b * tf + tw * (h - tf)
    yc = (b * tf * tf / 2 + tw * (h - tf) * (tf + (h - tf) / 2)) / A  # (from the flange's face)
    c = ((A * FYE + 600.0) / 2 / FYE) / b
    plus = FYE * (b * c * (yc - c / 2) + b * (tf - c) * ((c + tf) / 2 - yc) + tw * (h - tf) * ((tf + h) / 2 - yc))
    # stem compressed: the compressed area (A + P / Fye) / 2 = 5471 mm2 = the stem and part of the flange
    a = (A + 600.0 / FYE) / 2 - tw * (h - tf)
    y = tf - a / b
    minus = FYE * (b * y * (yc - y / 2) + a * (yc - (y + tf) / 2) * -1 + tw * (h - tf) * ((tf + h) / 2 - yc))
    T = dict(t3=h, t2=b, tf=tf, tw=tw)
    got = [abs(_rows(analyze(_surface_column("Section plastic", T, "Tee", x=s), ["PUSH"]))[-1]["M3"]) for s in (1.0, -1.0)]
    # (between the axial forces the surface is sampled at: straight, 1e-4 inside)
    assert got[0] == pytest.approx(plus, rel=2e-4) and got[1] == pytest.approx(minus, rel=2e-4)
    assert plus == pytest.approx(227.09, abs=0.01) and got[0] > 1.3 * got[1]
    m = _surface_column("AISC 342-22", T, "Tee")
    r = analyze(m, ["PUSH"])
    assert any("not symmetric" in w for w in r.am.warnings)


def test_section_plastic_needs_the_member():
    m = _surface_column("Section plastic", W3)
    p = m.hinge_properties["H"]
    p.yield_from_member, p.pm_strengths = False, (1e3, 1e3, 100.0, 100.0)
    with pytest.raises(ModelError) as e:
        analyze(m, ["PUSH"])
    assert "Section plastic" in str(e.value)


def test_closest_point_on_thousands_of_planes():
    """The point returned is the closest: no vertex of the surface lies on the trial's side of the plane through it
    (the variational inequality - exact, for a convex polytope), from just outside to 1e6 times out; in milliseconds
    (it went round the same planes before: 0.13 s a point, and not the closest)."""
    A, Z3, Z2, _i3, _i2 = _z(W3)
    pts = SS.plastic_surface(_loops("I", **W3)) * FYE
    S = PH.Surface(pts, (A * FYE, Z2 * FYE, Z3 * FYE))
    assert len(S.b) > 2000
    kh = np.array([1e7, 3e5, 8e5])
    h = PH.CoupledHinge(PH.COMP, "I", S, [{"P": 0.0, "angle": 0.0, "points": [(0.0, 1.0), (1.0, 1.0)]}], kh)
    rng = np.random.default_rng(5)
    t, n = time.time(), 0
    for _ in range(300):
        q = rng.normal(size=3) * S.ref * 10 ** rng.uniform(0.0, 6.0)
        got, _K, plastic = h._project(q, 1.0, kh)
        if not plastic:
            assert S.gauge(q / S.ref) <= 1.0 + 1e-9
            continue
        n += 1
        assert S.gauge(got / S.ref) == pytest.approx(1.0, abs=1e-9)
        w = (q - got) / kh
        assert float(np.max((pts - got) @ w)) <= 1e-9 * float(np.abs(w * S.ref).sum())
    assert n > 200 and time.time() - t < 20.0


def test_aci_surface_pushed_about_both_axes_in_seconds():
    """A concrete column on its ACI surface (about a thousand planes) under 600 kN, pushed at X : Y = 1 : 0.4: the
    moments in that ratio, on the surface, the same at every step after yield (over 100 s before; now seconds)."""
    p = HingeProperty("I", "IPMM", points=[(0.0, 1.0), (0.3, 1.0)], deformation_sf=1.0, pm_surface="ACI 318 phi 1",
                      drop_after_e=False)
    m = _rc_column(P_hinge=p)
    top = m.frames["C0"].point_j
    for a in list(m.areas):
        del m.areas[a]
    m.add_load_pattern("GG")
    m.add_load_pattern("XX")
    m.add_point_load(m.points[top], "GG", force=(0, 0, 1.0))
    m.add_point_load(m.points[top], "XX", force=(1.0, 0.4, 0))
    m.add_nonlinear_static_case("GR", {"GG": -600.0}, geometric_nonlinearity="None")
    m.add_nonlinear_static_case("PUSH", {"XX": 1.0}, initial_case="GR", geometric_nonlinearity="None",
                                control="Displacement", monitored_point=top, target_displacement=0.08, n_steps=20)
    t = time.time()
    r = analyze(m, ["PUSH"])
    assert time.time() - t < 45.0
    pts, ref = PH.aci_points(m, "C0")
    S = PH.Surface(pts, ref)
    rows = [x for x in _rows(r) if abs(x["PlasticDeformation"]) > 1e-9]
    assert len(rows) >= 16
    for x in rows:
        assert x["P"] == pytest.approx(-600.0, rel=1e-6) and abs(x["M2"] / x["M3"]) == pytest.approx(0.4, rel=1e-6)
        assert S.gauge(np.array([x["P"], x["M2"], x["M3"]]) * 1e3 / S.ref) == pytest.approx(1.0, abs=1e-6)


# ------------------------------------------------------------------ strength loss
LOSS = dict(loss="independent", c2=5.0, c3=5.0, dc=1.6, dB_axial=0.6, dB_bend=0.3)


def test_strength_loss_does_not_depend_on_the_step_size():
    """No axial force: M = M3 SF x (1 to C at 5 SF, falling to 0.3 at D 8 SF, then 0.3), at every step of 12 and of
    96 steps (the loss acted one step late)."""
    _A, z3, _z2, i3, _i2 = _z(W3)
    Mo = z3 * FYE
    sf = Mo * H / (6 * E * i3)
    last = []
    for n in (12, 96):
        rows = _rows(analyze(_column(W3, n=n, target=0.24, par=LOSS), ["PUSH"]))
        assert len(rows) == n
        seen = set()
        for x in rows:
            th = abs(x["PlasticDeformation"]) / sf
            if th < 1e-9:
                continue
            want = Mo * float(np.interp(th, [0.0, 5.0, 8.0, 1e3], [1.0, 1.0, 0.3, 0.3]))
            assert abs(x["M3"]) == pytest.approx(want, rel=1e-6)
            assert x["State"] == ("B to C" if th < 5.0 else "C to D" if th < 8.0 else "D to E")
            seen.add(x["State"])
        last.append(rows[-1]["M3"])
        if n == 96:
            assert seen == {"B to C", "C to D", "D to E"}
    assert last[0] == pytest.approx(last[1], rel=1e-9)


def test_lost_strength_does_not_come_back():
    """Pushed into C - D, then back through the start: the strength the other way is what was left (it grew again
    while the plastic rotation fell)."""
    m = _column(W3, n=60, target=0.17, par=LOSS)
    c = m.load_cases["PUSH"]
    m.add_nonlinear_static_case("BACK", {"X": -1.0}, initial_case="PUSH", geometric_nonlinearity="None",
                                control="Displacement", monitored_point=c.monitored_point, target_displacement=-0.17,
                                n_steps=60)
    r = analyze(m, ["PUSH", "BACK"])
    top = _rows(r)[-1]
    assert top["State"] == "C to D"
    left = abs(top["M3"])
    assert max(abs(x["M3"]) for x in _rows(r, "BACK")) <= left * (1 + 1e-9)


# ------------------------------------------------------------------ concrete yield deformations
def test_concrete_yield_deformations_by_table_10_5():
    from structstudio.engine.nonlinear.builder import NonlinearBuilder as NB
    assert [NB.column_stiffness_factor(r) for r in (-0.1, 0.0, 0.1, 0.3, 0.5, 0.9)] == \
        pytest.approx([0.3, 0.3, 0.3, 0.5, 0.7, 0.7])
    fc, Ag, As, L = 30e6, 0.16, 8 * math.pi * 0.02 ** 2 / 4, 3.0
    got = {}
    for Pg in (0.0, 0.3 * fc * Ag / 1e3):  # (kN: 0.3 Ag f'c - 0.5 Ec Ig)
        p = HingeProperty("PC", "PARC", yield_from_member=True, use_yield_deformation=True, par={"stiff_P": Pg})
        m = _rc_column(P_hinge=p)
        Ec = m.materials[m.frame_sections[m.frames["C0"].section].material].E * m.units.factor("stress")
        row = next(r for r in _generated(m) if r["property"] == "PC")
        assert row["error"] is None
        h = row["hinge"]
        k = 0.3 if Pg == 0.0 else 0.5
        Ig = 0.4 ** 4 / 12
        for ax in ("M2", "M3"):
            assert h["dsf"][ax] == pytest.approx(h["sf"][ax] * L / (6 * k * Ec * Ig), rel=1e-6)
        assert h["dsf"]["Pt"] == pytest.approx(400e6 * L / 200e9, rel=1e-6)  # (fy / Es x L)
        assert h["dsf"]["Pc"] == pytest.approx((0.85 * fc * (Ag - As) + 400e6 * As) * L / (Ec * Ag), rel=1e-4)
        got[k] = h["dsf"]["M3"]
        assert any("T10-5" in src for _n, _q, _x, src in row["param"])
    assert got[0.3] / got[0.5] == pytest.approx(5 / 3)
    q = HingeProperty("PC", "PARC", par={"stiff_P": 100.0}).convert_units(Model("a", "kN m").units, Model("b", "N mm").units)
    assert q.par["stiff_P"] == pytest.approx(1e5)


# ------------------------------------------------------------------ the forms
def test_forms_offer_and_keep_the_new_choices(app):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    m = _surface_column("AISC H1", W3)
    for dof in ("IPMM", "M2-M3"):
        assert HG.default_hinge("I", "steel", dof).pm_surface == "AISC 342-22"
    props = {"H": HG.default_hinge("H", "steel", "IPMM")}
    d = HG.InteractingHingeDialog(Document(m), None, "H", props)
    assert d.surf.currentData() == "AISC 342-22" and d.typed.isEnabled()
    d.surf.setCurrentIndex(d.surf.findData("Section plastic"))
    # (22 Dec 2026, changed on purpose - owner: no sentence for what the choice's name says)
    assert not d.typed.isEnabled() and d.typed.isHidden() and d.note.isHidden()
    d.accept()
    assert props["H"].pm_surface == "Section plastic" and props["H"].yield_from_member
    m2 = Model.from_dict(dict(m.to_dict()))
    m2.hinge_properties["H"] = props["H"]
    assert Model.from_dict(m2.to_dict()).hinge_properties["H"].pm_surface == "Section plastic"
    # concrete parametric: from each member, with the gravity force
    q = HG.default_hinge("C", "concrete", "PARC", m.units)
    assert q.use_yield_deformation
    # (22 Dec 2026, changed on purpose - owner: new hinges start from the standard's table; typed as before here)
    q.par = {"limits": "typed"}
    props = {"C": q}
    w = HG.ParametricHingeDialog(Document(m), None, "C", props)
    assert w.use_d.isChecked() and w.w["dsf_M3"].text() == "from member" and w.w["stiff_P"].isEnabled()
    w.w["stiff_P"].setValue(750.0)
    w.accept()
    assert props["C"].use_yield_deformation and props["C"].par["stiff_P"] == 750.0
    assert FY < FYE
