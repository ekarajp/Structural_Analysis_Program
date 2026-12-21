"""22 Dec 2026 - Codex's check of the frame hinges against ETABS 21 (E1 - E5, reports\\Codex-ETABS-Hinge-20261224 on
the owner's machine; ETABS is a benchmark only).  The defects it showed, each with an answer worked by hand
from the geometry, ACI 318-19 or AISC 360-16 - not from ETABS's numbers:

* the plastic moduli of polygonal sections by strips (0.25 - 0.3 % off for I sections): exact now;
* the parametric concrete surface measured |P - PB| on the tension side in Pt units against PB in Pc units;
* the parametric concrete balance point: the section's balanced strain condition with Use Yield Forces;
* the parametric deformation scale factors 0 by default (accepted by the window, stopped the analysis);
* the concrete axial hinge's yield force from the member (As fy, Po);
* the typed scale factors of the user curves were 1 model unit (1 m in kN m, 1 mm in N mm models);
* the steel compression at the member's buckling strength with an effective length factor K (option)."""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest
from PySide6 import QtWidgets

sys.path.insert(0, os.path.dirname(__file__))
from test_etabs_hinge_data_20261223 import _cant, _push  # noqa: E402
from test_rebar_qa import _model  # noqa: E402

from structstudio.model.column_rebar import ColumnRebar  # noqa: E402
from structstudio.model.nonlinear import FrameHingeAssignment, HingeProperty  # noqa: E402
from structstudio.model.section_shapes import SHAPES, plastic_modulus, shape_properties  # noqa: E402


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


# ------------------------------------------------------------------ plastic moduli (Codex "Z33")
@pytest.mark.parametrize("h,b,tw,tf", [(0.3, 0.2, 0.010, 0.016), (0.3, 0.32, 0.012, 0.020)])
def test_i_section_plastic_moduli_closed_form(h, b, tw, tf):
    """Z33 = b tf (h - tf) + tw (h - 2 tf)^2 / 4, Z22 = tf b^2 / 2 + (h - 2 tf) tw^2 / 4 (no fillets).  Codex's
    W1 1,088,360 and W3 1,994,800 mm3; the strips gave 1,085,176.758 and 1,999,803.797."""
    p = shape_properties(SHAPES["I"], dict(t3=h, t2=b, tf=tf, tw=tw, r=0.0), torsion=False)
    assert p.Z33 == pytest.approx(b * tf * (h - tf) + tw * (h - 2 * tf) ** 2 / 4, rel=1e-12)
    assert p.Z22 == pytest.approx(tf * b ** 2 / 2 + (h - 2 * tf) * tw ** 2 / 4, rel=1e-12)


def test_tee_and_hollow_box_plastic_moduli():
    """A tee (flange b x tf over a stem tw x hs; the plastic axis in the flange when b tf > tw hs) and a box with
    a hole (clockwise loop), by hand."""
    b, tf, tw, hs = 0.2, 0.02, 0.01, 0.18
    flange = np.array([(-b / 2, hs), (b / 2, hs), (b / 2, hs + tf), (-b / 2, hs + tf)])
    stem = np.array([(-tw / 2, 0.0), (tw / 2, 0.0), (tw / 2, hs), (-tw / 2, hs)])
    A = b * tf + tw * hs
    yp = hs + tf - (A / 2) / b  # (in the flange: b tf = 0.004 > tw hs = 0.0018)
    Z = b * (hs + tf - yp) ** 2 / 2 + b * (yp - hs) ** 2 / 2 + tw * hs * (yp - hs / 2)
    z, pna = plastic_modulus([flange, stem], 1)
    assert pna == pytest.approx(yp, rel=1e-12) and z == pytest.approx(Z, rel=1e-12)
    B, H, t = 0.3, 0.5, 0.02
    outer = np.array([(-B / 2, -H / 2), (B / 2, -H / 2), (B / 2, H / 2), (-B / 2, H / 2)])
    hole = np.array([(-B / 2 + t, -H / 2 + t), (-B / 2 + t, H / 2 - t), (B / 2 - t, H / 2 - t), (B / 2 - t, -H / 2 + t)])
    zb = B * H ** 2 / 4 - (B - 2 * t) * (H - 2 * t) ** 2 / 4
    assert plastic_modulus([outer, hole], 1)[0] == pytest.approx(zb, rel=1e-12)


# ------------------------------------------------------------------ concrete: balanced point, axial yield
def _rc_column(fc=30e3, P_hinge=None):
    """A 400 x 400 column 3 m high, fixed at the base, 8 DB20 (3 a face), ties RB10, cover 40 mm, f'c 30 MPa."""
    m = _model(xs=(0,), cols=(0,))
    m.materials["C28"].fc = fc
    m.frames["C0"].rebar = ColumnRebar(long_material="SD40", tie_material="SR24", cover=0.04, bar_size="DB20",
                                       tie_size="RB10", bars_2=3, bars_3=3, tie_spacing=0.15)
    if P_hinge is not None:
        m.hinge_properties[P_hinge.name] = P_hinge
        m.frames["C0"].hinges = [FrameHingeAssignment(P_hinge.name, 0.0)]
    return m


def _generated(m):
    from structstudio.engine.nonlinear import hinge_place as HP
    from structstudio.engine.solvers import Engine
    from structstudio.mesh.mesher import build_analysis_model
    am = build_analysis_model(m)
    return HP.generated(m, am, Engine(m, am).asm)


def test_balanced_point_by_hand():
    """The 400 x 400 column, compression on the +2 face: the far bars' depth dt from the bar layout (the corner
    bars sit in the ties' bends), c_b = 0.003 dt / (0.003 + fy / Es), a = beta1 c_b (beta1 = 0.85 - 0.05 (30 -
    28) / 7), Cc = 0.85 f'c a b at h/2 - a/2; each bar at Es eps within +-fy, less 0.85 f'c where inside the
    block.  Pb = sum, Mb about the centroid."""
    from structstudio.design.hinges_dpt1303 import balanced_point
    from structstudio.design.interaction import column_section
    m = _rc_column()
    cs = column_section(m, "C0")
    dt = max(0.2 - y2 for y2, _y3, _a in cs.bars)
    cb = 0.003 * dt / (0.003 + 400.0 / 200e3)
    a = (0.85 - 0.05 * 2 / 7) * cb
    Cc = 0.85 * 30e6 * a * 0.4
    Pb, Mb = Cc, Cc * (0.2 - a / 2)
    for y2, _y3, Ab in cs.bars:
        d = 0.2 - y2
        fs = max(-400e6, min(400e6, 200e9 * 0.003 * (cb - d) / cb)) - (0.85 * 30e6 if d <= a else 0.0)
        Pb += fs * Ab
        Mb += fs * Ab * y2
    got = balanced_point(cs, 0.0)
    assert got[0] == pytest.approx(Pb, rel=1e-9) and got[1] == pytest.approx(Mb, rel=1e-9)
    assert 1.6e6 < Pb < 1.8e6  # (about 1.7 MN: roughly 0.34 Po)


def test_parametric_concrete_takes_the_balanced_point(app):
    """Use Yield Forces: PB = Pb / Po of the section (above), M3 SF = Mn at Pb; Pt = As fy, Pc = Po."""
    from structstudio.design.hinges_dpt1303 import balanced_point, mn_at
    from structstudio.design.interaction import column_section
    p = HingeProperty("PC", "PARC", yield_from_member=True,
                      par={"dsf_Pt": 0.001, "dsf_Pc": 0.001, "dsf_M2": 0.01, "dsf_M3": 0.01})
    m = _rc_column(P_hinge=p)
    cs = column_section(m, "C0")
    Po = 0.85 * cs.fc * (cs.Ag - cs.Ast) + cs.fy * cs.Ast
    Pb = balanced_point(cs, 0.0)[0]
    row = next(r for r in _generated(m) if r["property"] == "PC")
    assert row["error"] is None
    note = row["note"]
    assert float(note.split("PB ")[1].split(" ")[0]) == pytest.approx(Pb / Po, rel=1e-3)
    assert float(note.split("M3 ")[1].split(" ")[0]) == pytest.approx(mn_at(cs, Pb, 0.0), rel=1e-5)
    assert float(note.split("Pc ")[1].split(" ")[0]) == pytest.approx(Po, rel=1e-5)
    assert float(note.split("Pt ")[1].split(",")[0]) == pytest.approx(cs.fy * cs.Ast, rel=1e-5)


def test_concrete_axial_hinge_yield_from_the_member_and_800_kN(app):
    """The concrete P default: Use Yield Force - tension As fy (ACI 318-19 22.4.3.1), compression Po (22.4.2.2).
    800 kN either way is far below both: the column stays rigid-elastic and the analysis runs (Codex A8 did not
    converge with the earlier 1 kN placeholder - a mechanism, not a solver fault)."""
    from structstudio.api import analyze
    from structstudio.app.hinge_dialogs import default_hinge
    from structstudio.design.interaction import column_section
    m = _rc_column()
    p = default_hinge("AX", "concrete", "P", units=m.units)
    assert p.yield_from_member and p.deformation_sf == pytest.approx(0.001)  # (1 mm in a kN m model)
    m.hinge_properties["AX"] = p
    m.frames["C0"].hinges = [FrameHingeAssignment("AX", 0.0)]
    cs = column_section(m, "C0")
    row = next(r for r in _generated(m) if r["property"] == "AX")
    assert row["error"] is None
    pts, ptn = row["used"]["points"], row["used"]["points_neg"]
    assert pts[0][1] == pytest.approx(cs.fy * cs.Ast, rel=1e-9)
    assert ptn[0][1] == pytest.approx(0.85 * cs.fc * (cs.Ag - cs.Ast) + cs.fy * cs.Ast, rel=1e-9)
    m.add_load_pattern("AXL")
    m.add_point_load(m.points["P0"], "AXL", force=(0, 0, 1.0))
    for sign in (1.0, -1.0):
        name = "T800" if sign > 0 else "C800"
        m.add_nonlinear_static_case(name, {"AXL": 800.0 * sign}, geometric_nonlinearity="None", n_steps=4)
        r = analyze(m, [name])
        h = r.hinge_results(name)[0]
        assert h["Force"] == pytest.approx(800.0 * sign, rel=1e-6) and h["PlasticDeformation"] == 0.0


def test_typed_scale_factors_are_the_same_in_any_units():
    """1 kN and 1 mm (1 kN m, 1 rad) whatever the model's units: kN m and N mm give the same physical SFs."""
    from structstudio.app.hinge_dialogs import default_hinge
    from structstudio.model.model import Model
    for dof, fq, dq in (("P", "force", "length"), ("V2", "force", "length"), ("T", "moment", None)):
        got = []
        for u in ("kN m", "N mm"):
            U = Model("u", u).units
            p = default_hinge("U", "user", dof, units=U)
            f = p.force_sf * U.factor(fq) if not p.yield_from_member else None
            d = p.deformation_sf * (U.factor(dq) if dq else 1.0)
            got.append((f, d))
        assert got[0] == pytest.approx(got[1], rel=1e-12), dof
    U = Model("u", "N mm").units
    q = default_hinge("PC", "concrete", "PARC", units=U)
    assert q.par["dsf_Pt"] * U.factor("length") == pytest.approx(1e-3) and q.par["dsf_M3"] == 1.0


# ------------------------------------------------------------------ parametric scale factors over 0
def test_zero_deformation_sf_named_before_the_run():
    """A parametric concrete hinge with a deformation SF of 0: the analysis stops with the property, the frame,
    the axis and the unit named (Codex C0: the window had accepted it)."""
    from structstudio.engine.solvers import Engine
    from structstudio.mesh.mesher import build_analysis_model
    from structstudio.model.base import ModelError
    p = HingeProperty("C0", "PARC", yield_from_member=True,
                      par={"dsf_Pt": 0.0, "dsf_Pc": 0.001, "dsf_M2": 0.01, "dsf_M3": 0.01})
    m = _rc_column(P_hinge=p)
    am = build_analysis_model(m)
    from structstudio.engine.nonlinear.builder import NonlinearBuilder
    b = NonlinearBuilder(m, am, Engine(m, am).asm)
    from structstudio.engine.nonlinear import hinge_place as HP
    t = HP.targets(m, am, "C0")[0]
    with pytest.raises(ModelError) as ei:
        b.coupled_hinge(p, b.asm.frames[t["element"]], t["end"], m.frames["C0"])
    msg = str(ei.value)
    assert "C0" in msg and "frame C0" in msg and "tension" in msg and "[m]" in msg


def test_parametric_window_fills_and_refuses_zero(app, monkeypatch):
    from types import SimpleNamespace
    from structstudio.app.hinge_dialogs import ParametricHingeDialog
    from structstudio.model.model import Model
    m = Model("w", "kN mm")
    props = {"C0": HingeProperty("C0", "PARC", yield_from_member=True)}
    d = ParametricHingeDialog(SimpleNamespace(model=m), None, "C0", props)
    assert d.w["dsf_Pt"].value() == pytest.approx(1.0) and d.w["dsf_M3"].value() == pytest.approx(1.0)  # 1 mm, 1 rad
    assert not d.w["pb"].isEnabled()  # (Use Yield Forces: the section's balanced point)
    d.w["dsf_Pc"].setValue(0.0)
    seen = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a, **k: seen.append(a[2]))
    d.accept()
    assert seen and "Compression" in seen[0] and d.result() != QtWidgets.QDialog.Accepted
    d.w["dsf_Pc"].setValue(2.0)
    d.accept()
    assert props["C0"].par["dsf_Pc"] == 2.0
    d.deleteLater()


# ------------------------------------------------------------------ steel compression: Pcr with K
def _w3():
    p = HingeProperty("PS", "PARS", yield_from_member=True, use_yield_deformation=True)
    m, top = _cant(p, steel=True)
    s = m.frame_sections["B"]
    s.t3, s.t2, s.tf, s.tw = 0.3, 0.32, 0.02, 0.012
    s.update_properties()
    m.materials["S"].fye = 379.21168e3
    return p, m


def test_parametric_steel_compression_buckling_with_k(app):
    """Compression: Pcr, K 2 (a cantilever, AISC 360-16 Commentary Table C-A-7.1, theory): Pn by AISC 360-16 E3
    with phi 1 and Fye about the minor axis, KL = 2 x 3 m (by hand); off: A Fye (ASCE 41-13 Eq. 9-4, Pye)."""
    p, m = _w3()
    A = 2 * 0.32 * 0.02 + 0.26 * 0.012
    Fye = 379.21168e6
    row = next(r for r in _generated(m) if r["property"] == "PS")
    assert float(row["note"].split("Pc ")[1].split(" ")[0]) == pytest.approx(A * Fye, rel=2e-6)  # (6 digits)
    p.compression_yield, p.buckling_k = "buckling", 2.0
    Iy = 2 * 0.02 * 0.32 ** 3 / 12 + 0.26 * 0.012 ** 3 / 12
    r = math.sqrt(Iy / A)
    E = m.materials["S"].E * 1e3
    Fe = math.pi ** 2 * E / (2.0 * 3.0 / r) ** 2
    Fcr = 0.658 ** (Fye / Fe) * Fye if Fye / Fe <= 2.25 else 0.877 * Fe
    row = next(r for r in _generated(m) if r["property"] == "PS")
    assert float(row["note"].split("Pc ")[1].split(" ")[0]) == pytest.approx(Fcr * A, rel=1e-6)
    assert "Pcr, K 2" in row["note"]


# ------------------------------------------------------------------ E4: capacities dependent on P (and V)
def _caps(kind, cols, P=0.0, V=0.0, **f):
    from structstudio.engine.nonlinear.pmm_hinge import ParametricHinge
    sf = dict(Pt=1000.0, Pc=1000.0, M2=50.0, M3=100.0)
    dsf = dict(Pt=1e-3, Pc=1e-3, M2=0.01, M3=0.01)
    par = {"cap": "dependent", "cap_dep": cols, **f}
    h = ParametricHinge("I", par, sf, dsf, kh=(1e9, 1e8, 1e8), kind=kind)
    h.V = V
    return h.capacities({"q": np.array([P, 0.0, 0.0])})


def test_dependent_capacities_steel():
    """Linear between the columns at PL and PU (compression +), held outside; tension is below PL."""
    cols = [[1, 2, 3], [3, 5, 7]]  # (at PU, at PL)
    kw = dict(PUf=900.0, PLf=100.0)
    assert _caps("steel", cols, P=-900.0, **kw) == pytest.approx((1, 2, 3))
    assert _caps("steel", cols, P=-100.0, **kw) == pytest.approx((3, 5, 7))
    assert _caps("steel", cols, P=-500.0, **kw) == pytest.approx((2, 3.5, 5))
    assert _caps("steel", cols, P=-2000.0, **kw) == pytest.approx((1, 2, 3))
    assert _caps("steel", cols, P=+300.0, **kw) == pytest.approx((3, 5, 7))
    # PU = PL: the PU column at and above it
    assert _caps("steel", cols, P=-400.0, PUf=400.0, PLf=400.0) == pytest.approx((1, 2, 3))
    assert _caps("steel", cols, P=-399.0, PUf=400.0, PLf=400.0) == pytest.approx((3, 5, 7))


def test_dependent_capacities_concrete_p_and_v():
    """In V at PU and at PL, then in P: unequal corners so the order matters (bilinear)."""
    cols = [[0.004, 0.010, 0.016], [0.008, 0.014, 0.020], [0.012, 0.018, 0.024], [0.020, 0.030, 0.040]]
    kw = dict(PUf=500.0, PLf=100.0, VUf=150.0, VLf=30.0)
    up = np.array(cols[1]) + 0.5 * (np.array(cols[0]) - np.array(cols[1]))   # V = 90: half way
    lo = np.array(cols[3]) + 0.5 * (np.array(cols[2]) - np.array(cols[3]))
    want = lo + 0.25 * (up - lo)  # P = -200: a quarter from PL to PU
    assert _caps("concrete", cols, P=-200.0, V=90.0, **kw) == pytest.approx(tuple(want))
    assert _caps("concrete", cols, P=-200.0, V=-90.0, **kw) == pytest.approx(tuple(want))  # (|V|)
    assert _caps("concrete", cols, P=-600.0, V=500.0, **kw) == pytest.approx(tuple(cols[0]))
    assert _caps("concrete", cols, P=0.0, V=0.0, **kw) == pytest.approx(tuple(cols[3]))


def test_dependent_capacities_in_the_analysis_and_the_window(app):
    """A parametric steel cantilever pushed with no axial force, capacities dependent on P: the performance of
    each step agrees with the plastic rotation against the PL column (P = 0 below PL); the window stores the
    columns and the forces."""
    from types import SimpleNamespace
    from structstudio.app.hinge_dialogs import ParametricHingeDialog
    p = HingeProperty("PS", "PARS", yield_from_member=True, use_yield_deformation=True,
                      par={"cap": "dependent", "capPU": 500.0, "capPL": 100.0, "cap_dep": [[0.5, 1, 1.5], [1, 2, 3]]})
    m, top = _cant(p, steel=True)
    r = _push(m, top, 0.08, n=40)
    from structstudio.model.section_shapes import section_properties
    sec = m.frame_sections["B"]
    sp = section_properties(sec, torsion=False)
    E_ = m.materials["S"].E
    th_y = sp.Z33 * 275e3 * 3.0 / (6.0 * E_ * sec.I33)  # (My L / (6 E I), kN m; the cantilever is 3 m)
    seen = set()
    for k in range(len(r.pushover_curve("PUSH")) - 1):
        h = r.hinge_results("PUSH", k)[0]
        lv = abs(h["PlasticDeformation"]) / th_y  # (P = 0: below PL - the PL column (1, 2, 3))
        want = "<IO" if lv <= 1 else "IO to LS" if lv <= 2 else "LS to CP" if lv <= 3 else ">CP"
        if min(abs(lv - c) for c in (1, 2, 3)) > 1e-6:
            assert h["Performance"] == want, (k, lv)
        seen.add(want)
    assert len(seen) >= 3  # (the push passes several levels)
    props = {"PS": p}
    d = ParametricHingeDialog(SimpleNamespace(model=m), None, "PS", props)
    assert d.w["capPU"].isEnabled() and not d.w["io"].isEnabled()
    d.capd[1][2].setValue(4.0)
    d.accept()
    assert props["PS"].par["cap_dep"][1] == [1.0, 2.0, 4.0] and props["PS"].par["capPU"] == 500.0
    d.deleteLater()


def test_missing_scale_factors_are_said():
    """A user hinge with no force / deformation SF still takes one model unit (old models unchanged) - now
    said in the analysis's warnings with the unit (Codex E2: '1 kN' and '1 m' came silently)."""
    from structstudio.engine.nonlinear import hinge_place as HP
    from structstudio.engine.nonlinear.builder import NonlinearBuilder
    from structstudio.engine.solvers import Engine
    from structstudio.mesh.mesher import build_analysis_model
    p = HingeProperty("UP", "P", points=[(0.0, 1.0), (0.015, 1.1), (0.015, 0.2), (0.025, 0.2)], force_sf=0.0,
                      deformation_sf=0.0)
    m, _top = _cant(p)
    am = build_analysis_model(m)
    b = NonlinearBuilder(m, am, Engine(m, am).asm)
    t = HP.targets(m, am, "COL")[0]
    b.hinge(p, b.asm.frames[t["element"]], t["end"], m.frames["COL"])
    text = " ".join(b.warnings)
    assert "no force scale factor - 1 kN" in text and "no deformation scale factor - 1 m" in text
