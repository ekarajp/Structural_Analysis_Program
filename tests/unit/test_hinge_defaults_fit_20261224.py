"""24 Dec 2026 (owner: the first choices of a new hinge ready to use, and the best there are): concrete at its expected strength
(ASCE 41-17 Table 10-1), a cantilever told by itself, a concrete column's loops of Takeda's energy - and what was there before kept
as it was.  And a fault of the parametric hinges found with it: energy degradation put off the loss of strength."""
import dataclasses
import math

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6 import QtWidgets  # noqa: E402

from structstudio.design import hinge_limits as HL  # noqa: E402
from structstudio.design import hinges_dpt1303 as HD  # noqa: E402
from structstudio.engine.nonlinear import pmm_hinge as PH  # noqa: E402
from structstudio.model.nonlinear import FrameHingeAssignment as At, HingeProperty  # noqa: E402
from test_auto_hinge_options_20261222 import _generated, _mixed  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _new(material, use, std=None, model=None):
    from structstudio.app import hinge_dialogs as HG
    d = HG.HingeDefaultsDialog(None, model or _mixed())
    getattr(d, material).setChecked(True)
    d.member.setCurrentText(use)
    if std:
        d.standard.setCurrentText(std)
    p = d.make()
    d.deleteLater()
    return p


def _on(m, frame, p, end=0.0):
    m.hinge_properties[p.name] = p
    for f in m.frames.values():
        f.hinges = []
    m.frames[frame].hinges = [At(p.name, end)]
    row, = _generated(m)
    assert not row["error"], row["error"]
    return row


# ------------------------------------------------------------------ expected strengths
def _moment(b, h, bars, fc, fy, Es=200e9):
    """Mn (N m), sagging, of a rectangle by ACI 318's block, on its own; bars [(depth from the top, area)]."""
    b1 = min(max(0.85 - 0.05 * (fc / 1e6 - 28) / 7, 0.65), 0.85)

    def state(c):
        N, M = 0.85 * fc * b * min(b1 * c, h), 0.0
        M += N * (h / 2 - min(b1 * c, h) / 2)
        for d, a in bars:
            s = max(min(Es * 0.003 * (c - d) / c, fy), -fy)
            s -= 0.85 * fc if d < b1 * c else 0.0
            N, M = N + s * a, M + s * a * (h / 2 - d)
        return N, M
    lo, hi = 1e-4, h
    for _ in range(200):
        c = 0.5 * (lo + hi)
        lo, hi = (c, hi) if state(c)[0] < 0 else (lo, c)
    return state(c)[1]


def test_a_new_concrete_beam_yields_at_its_expected_strength(app):
    m, p = _mixed(), _new("concrete", "Beam")
    from structstudio.design.hinges_dpt1303 import _beam_ends
    from structstudio.model.beam_lines import beam_lines
    sec = m.frame_sections[m.frames["B0"].section]
    L, S = m.units.factor("length"), m.units.factor("stress")
    bars, _t, _s, r = _beam_ends(m, "B0", beam_lines(m, ["B0"]))["I"]
    fc, fy, h = m.materials[sec.material].fc * S, m.materials[r.long_material].fy * S, sec.t3 * L
    rows = [(h / 2 - y, a) for y, _z, a in ((q[0], q[1], q[2]) for q in bars)]
    got = {k: _on(m, "B0", q)["used"]["force_sf"] if "force_sf" in _on(m, "B0", q)["used"] else _on(m, "B0", q)["used"]["points"][0][1]
           for k, q in (("expected", p), ("specified", dataclasses.replace(p, table={k: v for k, v in p.table.items() if k != "inputs"})))}
    want = {"expected": _moment(sec.t2 * L, h, rows, 1.5 * fc, 1.25 * fy), "specified": _moment(sec.t2 * L, h, rows, fc, fy)}
    alt = {k: _moment(sec.t2 * L, h, [(h - d, a) for d, a in rows], *q) for k, q in (
        ("expected", (1.5 * fc, 1.25 * fy)), ("specified", (fc, fy)))}
    for k in want:
        assert min(abs(got[k] / want[k] - 1), abs(got[k] / alt[k] - 1)) < 5e-3, (k, got[k], want[k], alt[k])
    assert got["expected"] / got["specified"] == pytest.approx(1.25, abs=0.03)


def test_a_new_concrete_columns_surface_and_rotations_take_the_same_strengths(app):
    """Po and Pt by hand; the rotations of Table 10-8 with N / (Ag f'cE)."""
    m, p = _mixed(), _new("concrete", "Column")
    from structstudio.design.interaction import column_section
    cs = column_section(m, "C0")
    row = _on(m, "C0", p)
    surf = next(v for v in row["param"] if v[0] == "Reference P")
    fc, fy = 1.5 * cs.fc, 1.25 * cs.fy
    assert surf[2] == pytest.approx(0.85 * fc * (cs.Ag - cs.Ast) + fy * cs.Ast, rel=1e-9)
    P = 0.3 * cs.Ag * fc / m.units.factor("force")
    d = HL.member_curve(m, None, "C0", HL.with_inputs(p, {"P": P, "NUD": P, "rho_t": 0.0100, "ratio": 0.5}), "M3")
    assert d["pos"]["points"][1][0] == pytest.approx(0.042 - 0.043 * 0.30 + 0.63 * 0.0100 - 0.023 * 0.5, rel=1e-9)


def test_auto_hinges_and_define_give_the_same(app):
    m = _mixed()
    base = dict(standard="ASCE 41-17", steel_standard=HD.AISC_342, col_dofs="P-M2-M3", steel_dofs=HD.PARAMETRIC)
    rep = HD.auto_hinges(m, list(m.frames), HD.AutoOptions(**base, fc_factor=1.5, fy_factor=1.25))
    for name, (mat, use) in {"Concrete Beam": ("concrete", "Beam"), "Concrete Column": ("concrete", "Column"),
                             "Steel Beam": ("steel", "Beam"), "Steel Column": ("steel", "Column")}.items():
        assert dataclasses.replace(rep.props[name], name="x") == dataclasses.replace(_new(mat, use), name="x"), name
    # asked for with the materials' own strengths: without them, as before
    rep = HD.auto_hinges(m, list(m.frames), HD.AutoOptions(**base))
    assert "inputs" not in rep.props["Concrete Beam"].table


def test_the_auto_window_starts_with_the_standards_strengths(app):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    d = HG.AutoHingesDialog(Document(_mixed()))
    assert (d.fc_f.value(), d.fy_f.value()) == (1.5, 1.25)
    d.standard.setCurrentIndex(d.standard.findData(HD.SOURCE))
    assert (d.fc_f.value(), d.fy_f.value()) == (1.0, 1.0)
    d.deleteLater()


# ------------------------------------------------------------------ cantilevers
@pytest.mark.parametrize("use,frame", [("Beam", "SB"), ("Column", "SC")])
def test_a_steel_cantilever_is_told_by_itself(app, use, frame):
    """The property of Define on a member with a free end is the cantilever one of Auto Hinges; held at both ends, the other."""
    def model(free):
        m = _mixed()
        if free:  # the other steel member away: this one's far end is joined to nothing
            del m.frames["SC" if frame == "SB" else "SB"]
        return m

    def curve(m, p):
        r = _on(m, frame, p, 0.0)
        if r.get("hinge"):
            q = r["hinge"]
            return [q["par"][k] * q["dsf"]["M3"] for k in ("c3", "e3", "io", "ls", "cp")]
        return [x for q in r["used"]["points"] for x in q] + list(r["used"]["acceptance"])
    kinds = HL.recommended_kinds()
    p = _new("steel", use)
    # Lb long enough for lateral-torsional buckling to matter
    for free in (False, True):
        ref = dataclasses.replace(kinds[(use, True, free)][0], name="ref")
        t = "par" if ref.par else "table"
        plain = dataclasses.replace(ref, **{t: {k: v for k, v in getattr(ref, t).items() if k != "ends"}})
        assert curve(model(free), p) == pytest.approx(curve(model(free), plain), rel=1e-12)
    a = HL.at_free_end(p, model(True), None, frame)
    own = a.par if use == "Column" else a.table
    assert (a.lc_ratio if use == "Column" else own["lv_ratio"]) == 1.0
    assert HL.at_free_end(p, model(False), None, frame) is p
    # LC given for the frame: that one
    b = HL.at_free_end(p, model(True), None, frame, {"LC": 0.7})
    assert (b.lc_ratio if use == "Column" else b.table["lv_ratio"]) == (p.lc_ratio if use == "Column" else p.table["lv_ratio"])


# ------------------------------------------------------------------ loops
MY, DY = 100e3, 0.008


def _hinge(takeda, by_rotation=True, C=0.05):
    pts = np.array([[1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0], [0, -1.0, 0], [0, 0, 1.0], [0, 0, -1.0]])
    curves = [{"P": 0.0, "angle": 90.0, "points": [(0.0, 1.0), (C, 1.0), (C, 0.2), (C + 0.03, 0.2)], "acceptance": (0.01, 0.03, 0.05)}]
    s = PH.Surface(pts * np.array([1e6, MY, MY]), (1e6, MY, MY), PH.COMP, "test")
    h = PH.CoupledHinge(("P", "M2", "M3"), "I", s, curves, [1e12, 1e11, 1e11], axial_hardening=False, by_rotation=by_rotation)
    h.takeda = (DY, DY) if takeda else None
    return h


def _path(h, xs, k=2):
    M = []
    for x in xs:
        v = np.zeros(3)
        v[k] = x
        q, _K = h.set_trial(v)
        h.commit()
        M.append(q[k])
    return np.array(M)


@pytest.mark.parametrize("mu", [1.5, 2.0, 4.0, 6.0])
@pytest.mark.parametrize("axis", [1, 2])
def test_a_loop_takes_takedas_energy(mu, axis):
    """At a steady amplitude: 2 My dy (mu - sqrt mu) a cycle, Takeda's loop drawn by hand; the full one 4 My dy (mu - 1)."""
    a = DY * (mu - 1.0)
    n = 400
    path = np.concatenate([np.linspace(0, a, n)] + [np.linspace(a, -a, 2 * n), np.linspace(-a, a, 2 * n)] * 3)
    pts = [(0.0, 0.0), (mu * DY, MY), (mu * DY - DY * mu ** 0.5, 0.0), (-mu * DY, -MY), (-(mu * DY - DY * mu ** 0.5), 0.0)][1:]
    x, y = np.array(pts).T
    takeda = abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2
    assert takeda == pytest.approx(2 * MY * DY * (mu - math.sqrt(mu)))
    for on, want in ((True, takeda), (False, 4 * MY * a)):
        M = _path(_hinge(on), path, axis)
        last = slice(-4 * n, None)
        assert np.trapezoid(M[last], path[last]) == pytest.approx(want, rel=2e-2)


def test_a_push_one_way_is_the_same_with_and_without():
    x = np.linspace(0, 0.09, 181)
    a, b = _hinge(True), _hinge(False)
    assert np.allclose(_path(a, x), _path(b, x), rtol=1e-6, atol=1.0)
    assert a.state_and_performance() == b.state_and_performance()
    assert a.rotation()[1] == pytest.approx(b.rotation()[1], rel=1e-6)


def test_unloading_and_loading_again_goes_on_along_the_curve():
    """Out to 0.02, back to no force, out again: the curve where it was left; its loss at 0.05 as without."""
    h = _hinge(True)
    out = np.linspace(0, 0.02, 41)
    M = _path(h, np.concatenate([out, np.linspace(0.02, 0.012, 20), np.linspace(0.012, 0.049, 80), np.linspace(0.0492, 0.0510, 10)]))
    assert M[40] == pytest.approx(MY, rel=1e-6) and M[60] < 0.99 * MY and M[139] == pytest.approx(MY, rel=1e-6)
    assert M[-1] == pytest.approx(0.2 * MY, rel=1e-3)


def test_a_new_concrete_column_has_them_and_an_old_one_keeps_its_own(app):
    assert _new("concrete", "Column").par == {"loops": "takeda"}
    old = HingeProperty("O", "IPMM", [(0.0, 1.0), (0.02, 1.0)], deformation_sf=1.0, pm_surface="ACI 318 phi 1")
    from structstudio.engine.nonlinear.builder import NonlinearBuilder
    from structstudio.engine.solvers import Engine
    from structstudio.mesh.mesher import build_analysis_model
    for p, want in ((old, False), (_new("concrete", "Column"), True)):
        m = _mixed()
        m.hinge_properties[p.name] = p
        m.frames["C0"].hinges = [At(p.name, 0.0)]
        am = build_analysis_model(m)
        els = NonlinearBuilder(m, am, Engine(m, am).asm).frames()
        ch = next(c for e in els.values() for c in getattr(e, "chinges", ()))
        assert (ch.takeda is not None) is want


@pytest.mark.parametrize("dof", ["IPMM", "P-M3"])
def test_the_hysteresis_is_kept_by_its_window(app, dof):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    m = _mixed()
    p = dataclasses.replace(_new("concrete", "Column"), dof=dof)
    d = HG.InteractingHingeDialog(Document(m), None, p.name, {p.name: p})
    assert d.hyst.currentData() == "takeda"
    d.accept()
    assert d.p.par.get("loops") == "takeda" and d.p.table["ends"] == "auto" and d.p.table["inputs"] == {"strength": "expected"}
    d.hyst.setCurrentIndex(0)
    d.accept()
    assert "loops" not in d.p.par
    d.deleteLater()


# ------------------------------------------------------------------ the parametric hinge's loss of strength
@pytest.mark.parametrize("kind", ["steel", "concrete"])
@pytest.mark.parametrize("steps", [70, 141, 700])
def test_energy_degradation_leaves_a_push_one_way_alone(kind, steps):
    """C at 0.030 rad, D at 0.045, E at 0.060: with the unloading softened C came at 0.046, and D and E as late."""
    def run(cyc):
        par = dict(PH.PARAM_DEFAULTS, curve="epp", loss="independent", c2=0.03, c3=0.03, dc=1.5, dB_axial=0.2, dB_bend=0.2, e2=0.06,
                   e3=0.06, eT=1.0, eC=1.0, cyclic=cyc, cyc_f=[1.0, 0.6, 0.5, 0.4, 0.3], cyc_defs2=[0, 0.01, 0.02, 0.03, 0.06],
                   cyc_defs3=[0, 0.01, 0.02, 0.03, 0.06])
        h = PH.ParametricHinge("I", par, dict(Pt=500e3, Pc=2e6, M2=MY, M3=MY), dict(Pt=1.0, Pc=1.0, M2=1.0, M3=1.0),
                               np.array([1e12, 1e11, 1e11]), kind)
        return _path(h, np.linspace(0, 0.0699, steps)), h
    (a, ha), (b, hb) = run("none"), run("user")
    x = np.linspace(0, 0.0699, steps)
    assert np.allclose(a, b, rtol=1e-6, atol=5.0)
    assert b[x <= 0.0295][-1] == pytest.approx(MY, rel=1e-6)
    mid = x[(x > 0.031) & (x < 0.044)]
    assert b[(x > 0.031) & (x < 0.044)] == pytest.approx(MY * (1 - 0.8 * (mid - 0.03) / 0.015), rel=5e-3)
    assert ha.state_and_performance()[0] == hb.state_and_performance()[0] == ">E"
