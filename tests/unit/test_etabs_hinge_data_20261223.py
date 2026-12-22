"""23 Dec 2026 (owner: the Hinge Property Data as detailed as ETABS's) - the hysteresis models of CSI's
Analysis Reference Manual (Hysteresis Models) the engine now has (Isotropic, BRB Hardening, Concrete), the
curve types (Moment-Curvature, Stress-Strain with a hinge length), Use Yield Moment / Rotation for steel
members, and the window's ETABS groups.  Expected values worked out here from the manual's words and the
section's plates."""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest
from PySide6 import QtWidgets

from structstudio import Model, analyze
from structstudio.engine.nonlinear.materials import HingeMaterial
from structstudio.model import FIXED, FrameSection
from structstudio.model.nonlinear import HingeProperty

sys.path.insert(0, os.path.dirname(__file__))


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _walk(m, path):
    out = []
    for d in path:
        m.set_trial(d)
        m.commit()
        out.append(float(m.stress[0]))
    return out


def _lin(a, b, n=50):
    return list(np.linspace(a, b, n))[1:]


# ------------------------------------------------------------------ hysteresis models
BB = [(0.01, 100.0), (0.05, 140.0)]  # elastic to 0.01 (k0 1e4), hardening 1000 per unit


def _bb(d):
    a = abs(d)
    f = 1e4 * a if a <= 0.01 else 100.0 + 1000.0 * (a - 0.01)
    return math.copysign(f, d)


def test_isotropic_reverse_yield_at_the_backbone_force_of_the_same_deformation():
    """Loaded to +0.03 (force 120), reversed: parallel to the elastic line until -120 (the backbone's force at
    the same deformation in reverse), then flat to -0.03, then the backbone; reloaded from -0.04 (force -130):
    elastic to +130, flat to +0.04."""
    m = HingeMaterial(BB, None, "Isotropic", drop=False)
    path = [0.0] + _lin(0.0, 0.03) + _lin(0.03, -0.04, 141) + _lin(-0.04, 0.04, 161)
    f = _walk(m, path)
    d = np.array(path)
    F = np.array(f)
    i_up = 49  # (+0.03)
    assert F[i_up] == pytest.approx(_bb(0.03))
    down = slice(i_up + 1, i_up + 141)
    dd, ff = d[down], F[down]
    el = F[i_up] + 1e4 * (dd - 0.03)
    for x, y, e in zip(dd, ff, el):
        if x >= -0.03:
            assert y == pytest.approx(max(e, -120.0), abs=1e-9)
        else:
            assert y == pytest.approx(_bb(x), abs=1e-9)
    up = slice(i_up + 141, None)
    for x, y in zip(d[up], F[up]):
        assert y == pytest.approx(min(-130.0 + 1e4 * (x + 0.04), 130.0), abs=1e-9)


def test_isotropic_dissipates_more_than_kinematic():
    """The manual: Isotropic dissipates the most energy of all the models."""
    path = [0.0] + _lin(0.0, 0.03) + _lin(0.03, -0.03, 121) + _lin(-0.03, 0.03, 121)
    areas = {}
    for h in ("Kinematic", "Isotropic"):
        f = _walk(HingeMaterial(BB, None, h, drop=False), path)
        areas[h] = float(np.trapezoid(f, path))
    assert areas["Isotropic"] > areas["Kinematic"] > 0


def test_brb_hardening_is_kinematic_when_h_is_1_and_scales_the_other_side():
    path = [0.0] + _lin(0.0, 0.04) + _lin(0.04, -0.04, 161) + _lin(-0.04, 0.0)
    hp1 = {f"{k}_{s}": v for s in ("pos", "neg") for k, v in (("h", 1.0), ("x2", 1.0), ("x4", 1.0), ("a", 0.0))}
    hp1.update(d_sf_pos=0.01, d_sf_neg=0.01)
    kin = _walk(HingeMaterial(BB, None, "Kinematic", drop=False), path)
    brb1 = _walk(HingeMaterial(BB, None, "BRB Hardening", drop=False, hparams=hp1), path)
    assert brb1 == pytest.approx(kin, abs=1e-9)
    # h 1.5 at x2 = 1 x SF (0.01): +0.04 gives plastic deformation 0.04 - 130/1e4 = 0.027 > 0.01 - full
    # hardening of the negative side (a = 0): negative forces 1.5 times the kinematic ones; positive ones as
    # long as no negative plastic deformation has occurred
    hp = dict(hp1, h_pos=1.5)
    brb = _walk(HingeMaterial(BB, None, "BRB Hardening", drop=False, hparams=hp), path)
    up = 50
    assert brb[:up] == pytest.approx(kin[:up], abs=1e-9)
    for k, b in zip(kin[up:up + 160], brb[up:up + 160]):
        assert b == pytest.approx(1.5 * k if k < 0 else k, abs=1e-6)


def test_brb_hardening_parameters_checked():
    with pytest.raises(ValueError, match="h >= 1"):
        HingeMaterial(BB, None, "BRB Hardening", drop=False, hparams={"h_pos": 0.9})


CONC = [(0.001, 20.0), (0.004, 30.0), (0.008, 20.0)]  # compression +, peak at 0.004 (k0 2e4)
TENS = [(-0.0001, -2.0), (-0.001, -0.0)]


def test_concrete_unloading_pivot_gap_and_reloading_by_f():
    """Unloading from the peak (0.004, 30) aims at the pivot on the elastic line placed so the slope there is
    k0 / 2: pivot (2 x 30 / 2e4 - 0.004 = -0.001, -20).  f = 0: reloading on the unloading line; f = 1: on the
    secant from the origin; zero force in between (the gap)."""
    k0 = 2e4
    piv = (-0.001, -20.0)
    path = [0.0] + _lin(0.0, 0.004) + _lin(0.004, -0.00005) + _lin(-0.00005, 0.004)
    u0 = 0.004 - 30.0 * (0.004 - piv[0]) / (30.0 - piv[1])  # where the unloading line reaches 0
    for fac in (0.0, 1.0):
        m = HingeMaterial(CONC, TENS, "Concrete", drop=False, hparams={"f": fac})
        f = _walk(m, path)
        down = list(zip(path[50:99], f[50:99]))
        for x, y in down:
            if x >= 0.0:
                assert y == pytest.approx(max(30.0 + (30.0 - piv[1]) / (0.004 - piv[0]) * (x - 0.004), 0.0), abs=1e-9)
        up = list(zip(path[99:], f[99:]))
        us = (1.0 - fac) * u0
        for x, y in up:
            if x >= 0.0:
                assert y == pytest.approx(max(30.0 * (x - us) / (0.004 - us), 0.0), abs=1e-9)
    assert (30.0 - piv[1]) / (0.004 - piv[0]) == pytest.approx(k0 / 2)


def test_concrete_tension_on_the_secant_to_the_origin():
    path = [0.0] + _lin(0.0, -0.00005) + _lin(-0.00005, 0.0)
    m = HingeMaterial(CONC, TENS, "Concrete", drop=False, hparams={"f": 0.5})
    f = _walk(m, path)
    ft = f[49]
    assert ft == pytest.approx(-1.0)  # (on the tension backbone: 2 x 0.5)
    for x, y in zip(path[50:], f[50:]):
        assert y == pytest.approx(ft * x / -0.00005, abs=1e-9)


def test_concrete_refuses_a_pivot_inside_the_compression_range():
    with pytest.raises(ValueError, match="pivot"):
        HingeMaterial([(0.001, 20.0), (0.0015, 30.0)], TENS, "Concrete", drop=False, hparams={"f": 0.0})


# ------------------------------------------------------------------ curve types and Use Yield (engine)
E, NU, L = 200e6, 0.3, 3.0


def _cant(prop, section=None, steel=False, force=(1.0, 0, 0)):
    m = Model("cant", "kN m")
    if steel:
        m.add_material("S", E=E, nu=NU)
        m.materials["S"].type = "Steel"
        m.materials["S"].fy = 275e3
        s = FrameSection("B", material="S", shape="I", t3=0.4, t2=0.2, tf=0.016, tw=0.008)
        s.update_properties()
        m.add_frame_section(s)
    else:
        m.add_material("S", E=E, nu=NU)
        m.add_frame_section(FrameSection.general("B", "S", A=0.01, I33=2e-4, I22=1e-4, J=1e-5))
    a = m.add_point(0, 0, 0, restraints=FIXED)
    b = m.add_point(0, 0, L)
    m.add_frame(a, b, "B", name="COL")
    m.add_hinge_property(prop)
    m.assign_hinge("COL", prop.name, 0.0)
    m.add_load_pattern("L")
    m.add_point_load(b, "L", force=force)
    return m, b


def _push(m, top, target, n=40, dof="UX"):
    m.add_nonlinear_static_case("PUSH", {"L": 1.0}, control="Displacement", monitored_point=top.name,
                                monitored_dof=dof, target_displacement=target, n_steps=n,
                                geometric_nonlinearity="None")
    return analyze(m, ["PUSH"])


def _curve(res):
    return [(p["Displacement"], p["BaseForce"]) for p in res.pushover_curve("PUSH")]


def _same(a, b):
    """Two curves point by point (22 Dec 2026: nested lists are not for approx in every pytest; the same tolerances)."""
    assert len(a) == len(b) > 0
    for p, q in zip(a, b):
        assert tuple(p) == pytest.approx(tuple(q), rel=1e-9, abs=1e-12)


def test_moment_curvature_is_rotation_of_curvature_times_the_hinge_length():
    """Curvature points with a hinge length 0.1 L (relative) push as rotation points times 0.3 m."""
    curv = HingeProperty("HK", "M3", points=[(0.0, 1.0), (0.05, 1.2), (0.05, 0.3), (0.08, 0.3)], force_sf=60.0,
                         deformation_sf=1.0, curve_kind="curvature", curve_length_rel=0.1, curve_length_relative=True)
    rot = HingeProperty("HR", "M3", points=[(d * 0.3, f) for d, f in curv.points], force_sf=60.0, deformation_sf=1.0)
    a = _curve(_push(*_cant(curv), 0.05))
    b = _curve(_push(*_cant(rot), 0.05))
    _same(a, b)
    absl = HingeProperty("HA", "M3", points=curv.points, force_sf=60.0, deformation_sf=1.0, curve_kind="curvature",
                         curve_length_abs=0.3, curve_length_relative=False)
    _same(_curve(_push(*_cant(absl), 0.05)), b)


def test_stress_strain_is_force_of_the_area_and_displacement_of_the_length():
    """P hinge, Stress-Strain: stress x A (0.01 m2), strain x hinge length 0.6 m."""
    st = HingeProperty("HS", "P", points=[(0.0, 1.0), (0.01, 1.0)], force_sf=250e3, deformation_sf=1.0,
                       drop_after_e=False, curve_kind="strain", curve_length_abs=0.6, curve_length_relative=False)
    fd = HingeProperty("HF", "P", points=[(0.0, 1.0), (0.006, 1.0)], force_sf=2500.0, deformation_sf=1.0,
                       drop_after_e=False)
    a = _curve(_push(*_cant(st, force=(0, 0, -1.0)), -0.004, dof="UZ"))
    b = _curve(_push(*_cant(fd, force=(0, 0, -1.0)), -0.004, dof="UZ"))
    _same(a, b)
    assert abs(a[-1][1]) == pytest.approx(2500.0, rel=1e-6)


def _z33():
    return 0.2 * 0.016 * (0.4 - 0.016) + 0.008 * (0.4 - 2 * 0.016) ** 2 / 4


def test_use_yield_moment_and_rotation_of_a_steel_member():
    """Use Yield Moment: Z fy (plates); Use Yield Rotation: My / (6 E I / L) (ASCE 41-13 Eq. 9-1, P = 0) - the
    curve drops at a plastic rotation of 2 theta_y."""
    My = _z33() * 275e3
    I33 = (0.2 * 0.4 ** 3 - 0.192 * 0.368 ** 3) / 12
    p = HingeProperty("HY", "M3", points=[(0.0, 1.0), (2.0, 1.0), (2.0, 0.2), (3.0, 0.2)], force_sf=0.0,
                      yield_from_member=True, use_yield_deformation=True)
    m, top = _cant(p, steel=True)
    I_used = m.frame_sections["B"].I33
    th_y = My / (6 * E * I_used / L)
    # the member's own elastic stiffness (bending and shear) from a first elastic push
    m0, top0 = _cant(HingeProperty("HE", "M3", points=[(0.0, 1.0), (1.0, 1.0)], force_sf=1e9), steel=True)
    c0 = _push(m0, top0, 0.001, n=2).pushover_curve("PUSH")
    k_el = abs(c0[-1]["BaseForce"] / c0[-1]["Displacement"])
    target = My / L / k_el + 1.5 * th_y * L
    res = _push(m, top, target, n=60)
    h = res.hinge_results("PUSH")[0]
    assert abs(h["Force"]) == pytest.approx(My, rel=1e-6) and h["State"] == "B to C"
    assert abs(h["PlasticDeformation"]) == pytest.approx(1.5 * th_y, rel=3e-3)
    assert I_used == pytest.approx(I33, rel=1e-3)
    m2, top2 = _cant(p, steel=True)
    res2 = _push(m2, top2, My / L / k_el + 2.4 * th_y * L, n=80)
    # (22 Dec 2026, changed on purpose - Codex P0-05: the state is of the curve the case follows) at C the hinge loses 0.8 My
    # at the held tip: the member gives back 0.8 My / (3 E I / L) = 1.6 theta_y, 3.6 theta_y in all - past E at 3
    h2 = res2.hinge_results("PUSH")[0]
    assert h2["State"] == ">E" and abs(h2["PlasticDeformation"]) > 3.0 * th_y


def test_use_yield_rotation_refused_for_a_member_not_of_steel():
    p = HingeProperty("HY", "M3", points=[(0.0, 1.0), (2.0, 1.0)], force_sf=50.0, use_yield_deformation=True)
    m, top = _cant(p)
    with pytest.raises(Exception, match="steel"):
        _push(m, top, 0.05)


# ------------------------------------------------------------------ the window
def test_window_groups_store_and_load(app):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    m, _top = _cant(HingeProperty("FH1", "M3", points=[(0.0, 1.0), (0.015, 1.1), (0.015, 0.2), (0.025, 0.2)],
                                  force_sf=100.0, deformation_sf=1.0, acceptance=(0.003, 0.012, 0.015)))
    doc = Document(m)
    props = dict(m.hinge_properties)
    d = HG.HingePropertiesDialog(doc, edit="FH1", props=props)
    assert d.sym.isChecked() and not d.acc_neg[0].isEnabled()
    assert d.pts.rowCount() == 9 and d.pts.item(4, 0).text() == "A" and d.pts.item(0, 0).text() == "E-"
    assert d.pts.item(8, 1).text() == "0.2" and d.pts.item(8, 2).text() == "0.025"
    assert d.pts.item(0, 1).text() == "-0.2" and d.pts.item(0, 2).text() == "-0.025"
    d.type_alt.setChecked(True)
    d.curve_len.setValue(0.25)
    d.hyst.setCurrentText("BRB Hardening")
    d.brb_w["h_neg"].setValue(1.4)
    d.show_acc.setChecked(False)
    d.sym.setChecked(False)
    d.pts.item(0, 1).setText("-0.5")
    p = props["FH1"]
    assert p.curve_kind == "curvature" and p.curve_length_rel == pytest.approx(0.25) and p.curve_length_relative
    assert p.hysteresis == "BRB Hardening" and p.hyst_params["h_neg"] == pytest.approx(1.4)
    assert p.show_acceptance is False and p.points_neg is not None and p.points_neg[-1][1] == pytest.approx(0.5)
    assert d.sfgroup.title() == "Scale factors: moment and curvature"
    # (changed on purpose 23 Dec 2026: Pivot (Dowell et al. 1998 read) and Degrading are done - pickable with
    # their parameters)
    i = d.hyst.findText("Pivot")
    assert i >= 0 and d.hyst.model().item(i).isEnabled()
    # P: Force - Displacement / Stress - Strain; Use Yield Displacement for steel only
    d.dof.setCurrentText("P")
    assert d.type_def.text() == "Force - Displacement" and d.type_alt.text() == "Stress - Strain"
    d.hyst.setCurrentText("Concrete")
    d.conc_f.setValue(0.6)
    assert props["FH1"].hyst_params == {"f": pytest.approx(0.6)} and props["FH1"].curve_kind == "strain"
    d2 = HG.HingePropertiesDialog(doc, edit="FH1", props=props)
    assert d2.type_alt.isChecked() and d2.hyst.currentText() == "Concrete" and d2.conc_f.value() == pytest.approx(0.6)


def test_new_property_starts_from_steel_concrete_or_user(app, monkeypatch):
    """(owner, 23 Dec 2026: the same workflow as ETABS - Add New first asks Steel, Concrete or User Defined)"""
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    m, _top = _cant(HingeProperty("X", "M3", points=[(0.0, 1.0), (1.0, 1.0)], force_sf=1.0), steel=True)
    d = HG.HingeListDialog(Document(m))
    order = []

    def defaults_exec(self):
        order.append("defaults")
        # (22 Dec 2026, changed on purpose - owner: material, standard, member and type in one window)
        self.steel.setChecked(True)
        self.standard.setCurrentText("FEMA 273")
        return QtWidgets.QDialog.Accepted
    monkeypatch.setattr(HG.HingeDefaultsDialog, "exec", defaults_exec)
    n = d.add()
    p = d.props[n]
    assert order == ["defaults"]
    assert p.dof == "M3" and p.yield_from_member and p.use_yield_deformation and p.yield_factor == pytest.approx(1.10)
    # (changed on purpose 23 Dec 2026: steel defaults from FEMA 273 Table 5-4 beams a. as ETABS - d 10, e 12,
    # c 0.6, IO 2 / LS 7 / CP 9 as total ratios, 3 % hardening; were ASCE 41-13 Table 9-6)
    assert p.points == [(0.0, 1.0), (9.0, 1.27), (9.0, 0.6), (11.0, 0.6)] and p.acceptance == (1.0, 6.0, 8.0)
    monkeypatch.setattr(HG.HingeDefaultsDialog, "exec", lambda self: QtWidgets.QDialog.Rejected)
    assert d.add() is None


def test_steel_defaults_push_at_z_times_1_1_fy():
    from structstudio.app.hinge_dialogs import default_hinge
    p = default_hinge("HS", "steel")
    m, top = _cant(p, steel=True)
    m0, top0 = _cant(HingeProperty("HE", "M3", points=[(0.0, 1.0), (1.0, 1.0)], force_sf=1e9), steel=True)
    c0 = _push(m0, top0, 0.001, n=2).pushover_curve("PUSH")
    k_el = abs(c0[-1]["BaseForce"] / c0[-1]["Displacement"])
    My = _z33() * 275e3 * 1.10
    th_y = My / (6 * E * m.frame_sections["B"].I33 / L)
    res = _push(m, top, My / L / k_el + 5.0 * th_y * L, n=60)
    h = res.hinge_results("PUSH")[0]
    # (changed on purpose 23 Dec 2026: FEMA 273's 3 % hardening B-C - the force My (1 + 0.03 theta_p / theta_y),
    # and the top's deformation the member's elastic part at that force plus theta_p L)
    tp = abs(h["PlasticDeformation"])
    F = abs(h["Force"])
    assert F == pytest.approx(My * (1 + 0.03 * tp / th_y), rel=2e-5)  # (the hinge is 1000 x stiff, not rigid)
    assert F / L / k_el + tp * L == pytest.approx(My / L / k_el + 5.0 * th_y * L, rel=2e-3)
    assert 4.0 * th_y < tp < 5.0 * th_y
