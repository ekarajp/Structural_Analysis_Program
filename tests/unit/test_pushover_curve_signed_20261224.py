"""24 Dec 2026 (Codex's Windows retest of build 4b80b2517990, X1 and X2): the curve of a nonlinear static case.

X1: a case that goes on from another was drawn from (0, 0), and every value without its sign - a way back folded over the way out.
X2: a case controlled by a rotation was drawn as a displacement in length units against the base shear FX.
Answers of their own: N = E A u / L held at the limits; an elastic - perfectly plastic column; theta = M L / E I and T L / G J; the
moment of the applied forces about a point, by statics; the work of the loads."""
import csv
import math

import numpy as np
import pytest

from structstudio import analyze
from structstudio.model import FrameSection, Model, ModelError
from structstudio.units import UnitSystem
from test_axial_limits_20261224 import UNITS, bar, law
from test_fiber_with_hinges_20261224 import column, flat

E, NU, H = 25e6, 0.2, 6.0
A, I = 0.16, 0.4 ** 4 / 12
J, G = 2 * I, E / 2.4


def xy(rows):
    return np.array([r["Displacement"] for r in rows]), np.array([r["BaseForce"] for r in rows])


# ------------------------------------------------------------------ X1: where it starts, and the signs
@pytest.mark.parametrize("units", list(UNITS))
def test_the_way_back_starts_where_the_way_out_ended(units):
    """Codex's model: +5 mm at the limit of 100 kN, then to -5 mm at that of -50 kN."""
    fL, fF = UNITS[units]
    r = analyze(bar(units, back=-0.005), ["PU", "PB"])
    out, back = r.pushover_curve("PU"), r.pushover_curve("PB")
    assert (out[0]["Displacement"], out[0]["BaseForce"]) == (0.0, 0.0)
    for k in ("Displacement", "BaseForce", "FX", "FY", "FZ", "MX", "MY", "MZ"):
        assert back[0][k] == pytest.approx(out[-1][k], rel=1e-9, abs=1e-9)
    assert back[0]["Step"] == 0 and back[0]["LoadFactor"] == 0.0
    u, V = xy(back)
    assert u / fL == pytest.approx(0.005 - 0.001 * np.arange(11), abs=1e-12)
    assert V / fF == pytest.approx(law(u / fL), abs=1e-4)
    assert (u[1] / fL, V[1] / fF) == pytest.approx((0.004, 100.0)) and (u[6] / fL, V[6] / fF) == pytest.approx((-0.001, -50.0))
    assert back[5]["Displacement"] / fL == pytest.approx(0.0, abs=1e-12) and back[5]["BaseForce"] / fF == pytest.approx(0.0, abs=1e-4)
    # the work done from +5 to -5 mm, of the clipped line: its sign kept (the member gives back what it took, then takes more)
    a, b = 100.0 / (E * A / H), 50.0 / (E * A / H)
    fine = analyze(bar(units, back=-0.005, n=2000), ["PU", "PB"]).pushover_curve("PB")
    x, y = xy(fine)
    W = np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)) / fL / fF
    assert W == pytest.approx(-(100.0 * (0.005 - a) + 50.0 * a) + 50.0 * (0.005 - b) + 25.0 * b, rel=1e-4)


def test_the_way_back_without_a_compression_limit():
    r = analyze(bar(limits=(100.0, None), back=-0.005), ["PU", "PB"])
    c = r.pushover_curve("PB")
    assert c[0]["BaseForce"] == pytest.approx(100.0, rel=1e-6) and c[-1]["BaseForce"] == pytest.approx(-E * A / H * 0.005, rel=1e-6)


def _epp(K, Fy, path):
    """Forces of an elastic - perfectly plastic spring along ``path`` (from rest)."""
    f, out, last = 0.0, [], 0.0
    for x in path:
        f = min(max(f + K * (x - last), -Fy), Fy)
        last = x
        out.append(f)
    return np.array(out)


def _more(m, name, frm, to, n=20, **kw):
    a = dict(control="Displacement", monitored_point="Z", monitored_dof="UX", geometric_nonlinearity="None", n_steps=n)
    m.add_nonlinear_static_case(name, kw.pop("loads", {"LAT": 1.0}), target_displacement=to, initial_case=frm, **{**a, **kw})


def test_a_chain_of_cases_is_one_unbroken_path():
    """Gravity, push, unload, push the other way, load again: an elastic - perfectly plastic column (My 60 kN m, 6 m)."""
    m = column(None, [(flat("H", "M3", 60.0), 0.0)], P=100.0)
    for name, frm, to in (("C1", "G", 0.03), ("C2", "C1", 0.022), ("C3", "C2", -0.03), ("C4", "C3", 0.01)):
        _more(m, name, frm, to)
    r = analyze(m, ["G", "C1", "C2", "C3", "C4"])
    path, force, last = [], [], None
    for k in ("C1", "C2", "C3", "C4"):
        c = r.pushover_curve(k)
        if last is not None:
            assert (c[0]["Displacement"], c[0]["BaseForce"], c[0]["FZ"]) == pytest.approx(last, rel=1e-9, abs=1e-9)
            assert c[0].get("B to C", 0) == 1  # (its hinge too, as it was left)
        last = c[-1]["Displacement"], c[-1]["BaseForce"], c[-1]["FZ"]
        path += [q["Displacement"] for q in c]
        force += [q["BaseForce"] for q in c]
        assert c[0]["FZ"] == pytest.approx(100.0, rel=1e-6)  # (the vertical load from the start on)
    x, F = np.array(path), np.array(force)
    phi = 12 * E * I / (G * A * 5 / 6 * H ** 2)
    ks = []
    for kk in (3 * E * I / H ** 3, 3 * E * I / H ** 3 / (1 + phi / 4)):  # (without / with the shear strain)
        ks.append(np.abs(F - _epp(kk, 10.0, x)).max())
    assert min(ks) < 0.02, ks
    assert F.max() == pytest.approx(10.0, rel=2e-3) and F.min() == pytest.approx(-10.0, rel=2e-3)


def test_from_the_cases_start():
    r = analyze(bar(back=-0.005), ["PU", "PB"])
    t, i = r.pushover_curve("PB"), r.pushover_curve("PB", response="increment")
    assert (i[0]["Displacement"], i[0]["BaseForce"]) == (0.0, 0.0)
    for a, b in zip(t, i):
        assert b["Displacement"] == pytest.approx(a["Displacement"] - 0.005, abs=1e-12)
        assert b["BaseForce"] == pytest.approx(a["BaseForce"] - 100.0, abs=1e-6)
    with pytest.raises(ModelError):
        r.pushover_curve("PB", response="other")


@pytest.mark.parametrize("sign", (1, -1))
def test_another_control_reads_its_own_start(sign):
    """UX of the top, then UY, then UZ, then RY of the middle joint: step 0 is that joint's own movement at the end of the case
    before, not the last control's."""
    m = Model("bar", "kN m")
    m.add_material("C", E=E, nu=NU)
    m.add_frame_section(FrameSection.general("S", "C", A=A, I33=I, I22=I / 2, J=J))
    p = [m.add_point(0, 0, 3.0 * i, restraints=[True] * 6 if i == 0 else None) for i in range(3)]
    for i in range(2):
        m.add_frame(p[i], p[i + 1], "S", name=f"F{i}")
    m.add_load_pattern("P", "Other", 0.0)
    m.add_point_load(p[2], "P", force=(3.0, 2.0, -5.0), moment=(0.0, 1.0, 0.0))
    kw = dict(control="Displacement", geometric_nonlinearity="None", n_steps=3)
    chain = [("A", p[2], "UX", 0.01), ("B", p[2], "UY", 0.02), ("C", p[1], "UZ", -2e-5), ("D", p[1], "RY", -0.001), ("E", p[2], "UX", 0.0)]
    before = None
    for name, pt, dof, to in chain:
        m.add_nonlinear_static_case(name, {"P": 1.0}, monitored_point=pt.name, monitored_dof=dof, target_displacement=sign * to,
                                    initial_case=before, **kw)
        before = name
    r = analyze(m, [c[0] for c in chain])
    prev = None
    for name, pt, dof, to in chain:
        c, ax = r.pushover_curve(name), r.pushover_axes(name)
        k = ("UX", "UY", "UZ", "RX", "RY", "RZ").index(dof)
        assert ax["control"] == dof and ax["force"] == ("FX", "FY", "FZ", "MX", "MY", "MZ")[k] and ax["joint"] == pt.name
        assert c[0]["Displacement"] == pytest.approx(0.0 if prev is None else r.joint_displacement(pt.name, prev)[k], abs=1e-15)
        assert c[-1]["Displacement"] == pytest.approx(sign * to, abs=1e-12)
        if prev is not None:
            assert c[0]["FX"] == pytest.approx(r.pushover_curve(prev)[-1]["FX"], abs=1e-9)
        prev = name


def test_an_ordinary_push_is_as_it_was():
    r = analyze(bar(limits=(None, None), target=-0.002, n=4), ["PU"])
    c = r.pushover_curve("PU")
    assert [q["Step"] for q in c] == [0, 1, 2, 3, 4]
    u, V = xy(c)
    assert u == pytest.approx(-0.0005 * np.arange(5)) and V == pytest.approx(E * A / H * u)


# ------------------------------------------------------------------ X2: rotations
def _cantilever(moment=(0.0, 0.0, 0.0), force=(0.0, 0.0, 0.0), dof="RY", to=0.001, n=4, x=0.0, angle=0.0, units=None):
    m = Model("c", "kN m")
    m.add_material("C", E=E, nu=NU)
    m.add_frame_section(FrameSection.general("S", "C", A=A, I33=I, I22=I, J=J))
    a, b = m.add_point(x, 0, 0, restraints=[True] * 6), m.add_point(x, 0, H)
    m.add_frame(a, b, "S", name="F").angle = angle
    m.add_load_pattern("P", "Other", 0.0)
    m.add_point_load(b, "P", force=force, moment=moment)
    m.add_nonlinear_static_case("PU", {"P": 1.0}, control="Displacement", monitored_point=b.name, monitored_dof=dof,
                                target_displacement=to, geometric_nonlinearity="None", n_steps=n)
    return m.convert_units(UnitSystem(*units)) if units else m


@pytest.mark.parametrize("units", [None, ("kN", "mm"), ("N", "mm"), ("kip", "in"), ("lb", "ft")])
@pytest.mark.parametrize("sign", (1, -1))
@pytest.mark.parametrize("dof,axis,k", [("RX", 0, E * I / H), ("RY", 1, E * I / H), ("RZ", 2, G * J / H)])
def test_a_rotation_is_an_angle_against_its_moment(dof, axis, k, sign, units):
    """theta = M L / E I and theta = T L / G J, the moment by its sign; the angle the same in every length unit."""
    mo = [0.0] * 3
    mo[axis] = 1.0
    r = analyze(_cantilever(tuple(mo), dof=dof, to=sign * 0.001, units=units, angle=30.0), ["PU"])
    c, ax = r.pushover_curve("PU"), r.pushover_axes("PU")
    assert (ax["quantity"], ax["unit"], ax["force"], ax["force_quantity"]) == ("angle", "rad", "M" + dof[1], "moment")
    fM = r.U.factor("moment") / 1e3
    u, M = xy(c)
    assert u == pytest.approx(sign * 0.00025 * np.arange(5), abs=1e-15) and M * fM == pytest.approx(k * u, rel=1e-6)
    assert np.sum(0.5 * (M[1:] + M[:-1]) * np.diff(u)) * fM == pytest.approx(0.5 * k * 1e-6, rel=1e-6)  # (the work: 0.5 M theta)
    assert ax["force_unit"] == r.U.label("moment")
    # (no shear at the base: said as such when asked for, not put in place of the moment)
    assert max(abs(q["BaseForce"]) for q in r.pushover_curve("PU", "FX")) * r.U.factor("force") < 1e-3


def test_the_target_of_a_rotation_in_the_case_form(app, monkeypatch):
    """Typed in radians whatever the lengths are shown in; a length again when the control is a displacement."""
    from structstudio.app import forms
    from structstudio.app.dialogs import DataclassForm
    from structstudio.display_units import DisplayUnits
    m = _cantilever((0, 1.0, 0), to=0.02)
    m.display_units.update({"coordinates": "mm", "displacement": "mm"})
    monkeypatch.setattr(forms, "display_units", lambda: DisplayUnits.of(m))
    c = m.load_cases["PU"]
    f = DataclassForm(c, model=m)
    ed, dof = f.editors["target_displacement"], f.editors["monitored_dof"]
    label = lambda: f.form.labelForField(ed).text()  # noqa: E731
    assert float(ed.text()) == pytest.approx(0.02) and "rad" in label()
    ed.setText("0.03")
    assert f.values()["target_displacement"] == pytest.approx(0.03)
    dof.setCurrentText("UX")
    ed.setText("30")
    assert "mm" in label() and f.values()["target_displacement"] == pytest.approx(0.030)
    dof.setCurrentText("RZ")
    assert "rad" in label() and f.values()["target_displacement"] == pytest.approx(30.0)
    back = m.convert_units(UnitSystem("N", "mm"))
    assert back.load_cases["PU"].target_displacement == 0.02
    c.monitored_dof = "UX"
    assert m.convert_units(UnitSystem("N", "mm")).load_cases["PU"].target_displacement == pytest.approx(20.0)


def test_an_unknown_direction_is_refused():
    r = analyze(_cantilever((0, 1.0, 0)), ["PU"])
    for bad in ("U4", "M3", "R", "x"):
        with pytest.raises(ModelError):
            r.pushover_curve("PU", bad)
    r.cases["PU"].history["control_dof"] = "Q"
    with pytest.raises(ModelError):
        r.pushover_curve("PU")


@pytest.mark.parametrize("x0", (0.0, 4.0, -7.5))
def test_moments_are_about_the_point_named(x0):
    """Two bases, the loads off the origin, members turned about their axis: the base moment is that of the applied forces, r x F."""
    m = Model("p", "kN m")
    m.add_material("C", E=E, nu=NU)
    m.add_frame_section(FrameSection.general("S", "C", A=A, I33=I, I22=I / 3, J=J))
    a, b = m.add_point(x0, 1, 0, restraints=[True] * 6), m.add_point(x0 + 5, 1, 0, restraints=[True] * 6)
    c, d = m.add_point(x0, 1, 4), m.add_point(x0 + 5, 1, 4)
    for i, (p, q) in enumerate(((a, c), (b, d), (c, d))):
        m.add_frame(p, q, "S", name=f"F{i}").angle = 25.0
    m.add_load_pattern("P", "Other", 0.0)
    F, Mo, r0 = np.array((10.0, 4.0, -30.0)), np.array((1.0, 2.0, 3.0)), np.array((x0 + 5, 1.0, 4.0))
    m.add_point_load(d, "P", force=tuple(F), moment=tuple(Mo))
    m.add_nonlinear_static_case("PU", {"P": 1.0}, control="Displacement", monitored_point=d.name, monitored_dof="RY",
                                target_displacement=0.001, geometric_nonlinearity="None", n_steps=2)
    r = analyze(m, ["PU"])
    for about, at in ((None, np.zeros(3)), (d.name, r0), ((1.0, 2.0, 3.0), np.array((1.0, 2.0, 3.0)))):
        for k, dof in enumerate(("RX", "RY", "RZ")):
            last = r.pushover_curve("PU", dof, about)[-1]
            assert last["BaseForce"] == pytest.approx(last["LoadFactor"] * (Mo + np.cross(r0 - at, F))[k], rel=1e-6, abs=1e-6)
    with pytest.raises(ModelError):
        r.pushover_curve("PU", "RY", "no such joint")


def _turned(My=60.0):
    """Codex's C2-ry: the base turned by a moment, held in all else; the top held in X; a hinge at the base."""
    m = column(None, [(flat("H", "M3", My), 0.0)], P=0.0)
    z, a = m.points["Z"], next(p for p in m.points.values() if p.name != "Z")
    a.restraints, z.restraints = [True, True, True, True, False, True], [True, False, False, False, False, False]
    z.loads[:] = [q for q in z.loads if q.pattern != "LAT"]
    m.add_point_load(a, "LAT", moment=(0.0, 1.0, 0.0))
    before = "G"
    for name, to in (("A", 0.02), ("B", -0.02), ("C", 0.01), ("D", -0.01)):
        _more(m, name, before, to, 40, monitored_point=a.name, monitored_dof="RY")
        before = name
    return m, a


def test_a_base_turned_back_and_forth():
    """0, +0.02, -0.02, +0.01, -0.01 rad: elastic - perfectly plastic, 3 E I / L theta (with the shear strain) up to My."""
    m, _a = _turned()
    r = analyze(m, list("GABCD"))
    th, M = [], []
    for k in "ABCD":
        c = r.pushover_curve(k)
        if th:
            assert (c[0]["Displacement"], c[0]["BaseForce"]) == pytest.approx((th[-1], M[-1]), rel=1e-9)
        th += [q["Displacement"] for q in c]
        M += [q["BaseForce"] for q in c]
        assert max(abs(q["BaseForce"]) for q in r.pushover_curve(k, "FX")) < 1e-6  # (both ends' shears: none left over)
        assert max(abs(q["BaseForce"]) for q in c) == pytest.approx(60.0, rel=2e-3)
    phi = 12 * E * I / (G * A * 5 / 6 * H ** 2)
    x = np.array(th)
    err = min(np.abs(np.array(M) - _epp(kk, 60.0, x)).max() for kk in (3 * E * I / H, 3 * E * I / H / (1 + phi / 4)))
    assert err < 0.15 and [x[40], x[81], x[122], x[163]] == pytest.approx([0.02, -0.02, 0.01, -0.01])
    # the hinge's own moment is another thing, and has its own name
    h = r.hinge_results("A")[0]
    assert h["DOF"] == "M3" and abs(h["Force"]) == pytest.approx(60.0, rel=2e-3)


def test_a_displacement_then_a_rotation_then_a_displacement():
    m = _cantilever((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), "UX", 0.002)
    kw = dict(control="Displacement", monitored_point=next(p.name for p in m.points.values() if p.z > 1), geometric_nonlinearity="None", n_steps=2)
    m.add_nonlinear_static_case("R", {"P": 1.0}, monitored_dof="RY", target_displacement=-0.0004, initial_case="PU", **kw)
    m.add_nonlinear_static_case("U", {"P": 1.0}, monitored_dof="UX", target_displacement=0.0, initial_case="R", **kw)
    r = analyze(m, ["PU", "R", "U"])
    a, b, c = (r.pushover_curve(k) for k in ("PU", "R", "U"))
    ratio = b[0]["Displacement"] / a[-1]["Displacement"]
    phi = 12 * E * I / (G * A * 5 / 6 * H ** 2)
    # by hand, H = 1 and M = 1 at the tip: theta = H L^2 / 2EI + M L / EI, u = H L^3 / 3EI (+ shear) + M L^2 / 2EI
    th = H ** 2 / (2 * E * I) + H / (E * I)
    u = [H ** 3 / (3 * E * I) * k + H ** 2 / (2 * E * I) for k in (1.0, 1 + phi / 4)]
    assert min(abs(ratio / (th / x) - 1) for x in u) < 1e-6
    assert c[0]["Displacement"] == pytest.approx(b[-1]["Displacement"] / ratio, rel=1e-6) and c[-1]["Displacement"] == pytest.approx(0.0, abs=1e-12)
    # the load at the base, from the load factors by statics: FX = 1, MY = 1 + 1 x 6 per unit
    total = 0.0
    for rows, per in ((a, 1.0), (b, 7.0), (c, 1.0)):
        for q in rows:
            assert q["BaseForce"] == pytest.approx((total + q["LoadFactor"]) * per, rel=1e-6, abs=1e-6)
        total += rows[-1]["LoadFactor"]


# ------------------------------------------------------------------ the methods that take the curve
def test_the_curve_for_a_target_displacement():
    from structstudio.design.target_dpt1303 import idealise, lateral_curve, target_displacement
    # a push to -X from a state already 2 mm over under the vertical loads: bilinear, 100 kN at 10 mm, to 200 mm
    d, v = [0.002, -0.008, -0.198], [0.0, -100.0, -140.0]
    D, V, s, d0 = lateral_curve("UX", d, v)
    assert (s, d0) == (-1.0, 0.002) and D == pytest.approx([0.0, 0.01, 0.2]) and V == pytest.approx([0.0, 100.0, 140.0])
    b = idealise(D, V)
    assert (b.Vy, b.Dy, b.Dd) == pytest.approx((100.0, 0.01, 0.2), rel=1e-6)
    r = target_displacement(D, V, Ti=0.5, W=500.0, sa_of=lambda T: 0.4, soil="D", C0=1.3, Cm=0.9)
    dt = 1.3 * (1 + 0.8 / 15) * (1 + 1.6 ** 2 / 800) * 0.4 * 0.25 / (4 * math.pi ** 2) * 9.80665  # (Eq. 5.3-8 by hand)
    assert r.dt == pytest.approx(dt, rel=1e-6)
    for control, d, v, why in (("RY", d, v, "lateral displacement"), ("UZ", d, v, "lateral displacement"),
                               ("UX", [0.05, 0.02, -0.05], [100.0, -50.0, -100.0], "lateral load"),
                               ("UX", [0.0, 0.05, 0.01], [0.0, 100.0, 1.0], "turns round"),
                               ("UX", [0.0, 0.05, 0.06], [0.0, -60.0, 100.0], "not against the push"),
                               ("UX", [None, None, None], [0.0, 1.0, 2.0], "too few")):
        with pytest.raises(ValueError, match=why):
            lateral_curve(control, d, v)
    # after a collapse the structure has to be held back: the curve ends where its shear is gone
    D, V, _s, _d = lateral_curve("UY", [0.0, -0.01, -0.05, -0.06, -0.07], [0.0, -100.0, -60.0, 12.0, 8.0])
    assert D == pytest.approx([0.0, 0.01, 0.05]) and V == pytest.approx([0.0, 100.0, 60.0])


# ------------------------------------------------------------------ the window, its table and its files
@pytest.fixture(scope="module")
def app():
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _window(m, cases, case, monkeypatch, shown=None):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    from structstudio.display_units import DisplayUnits
    if shown:
        m.display_units.update(shown)
    r = analyze(m, cases)
    doc = Document(m)
    doc.results = r
    monkeypatch.setattr(HG, "_du", lambda: DisplayUnits.of(m))
    d = HG.PushoverCurveDialog(doc)
    d.case.setCurrentText(case)
    return d, r


def _table(d):
    t = d.table
    return [t.horizontalHeaderItem(c).text() for c in range(t.columnCount())], np.array(
        [[float(t.item(i, c).text()) for c in range(3)] for i in range(t.rowCount())])


def _file(d, tmp_path, monkeypatch, ext):
    from PySide6 import QtWidgets
    path = tmp_path / f"c.{ext}"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), ""))
    d.export_btn.click()
    if ext == "csv":
        rows = list(csv.reader(open(path, encoding="utf-8-sig")))
    else:
        import openpyxl
        rows = [list(r) for r in openpyxl.load_workbook(path).worksheets[0].iter_rows(values_only=True)]
    return rows[0], rows[1:]


@pytest.mark.parametrize("shown,kL,kF,lu,fu", [({}, 1.0, 1.0, "m", "kN"), ({"coordinates": "mm", "force": "N"}, 1e3, 1e3, "mm", "N"),
                                               ({"coordinates": "in", "force": "kip"}, 1 / 0.0254, 1 / 4.4482216152605, "in", "kip")])
def test_window_table_plot_and_files_say_the_same(app, tmp_path, monkeypatch, shown, kL, kF, lu, fu):
    d, r = _window(bar(back=-0.005), ["PU", "PB"], "PB", monkeypatch, shown)
    u, V = xy(r.pushover_curve("PB"))
    xs, ys = np.array(d.plot.series[0][0]), np.array(d.plot.series[0][1])
    assert xs == pytest.approx(u * kL, abs=1e-12) and ys == pytest.approx(V * kF, rel=1e-9, abs=1e-6)
    head, t = _table(d)
    assert head[1] == d.plot.xlabel == f"Displacement UZ of {r.pushover_axes('PB')['joint']} ({lu})"
    assert head[2] == d.plot.ylabel == f"Vertical force FZ ({fu})"
    assert t[:, 1] == pytest.approx(xs, rel=1e-3, abs=1e-6) and t[:, 2] == pytest.approx(ys, rel=1e-3, abs=1e-3) and t[6, 2] < 0
    for ext in ("csv", "xlsx"):
        h, rows = _file(d, tmp_path, monkeypatch, ext)
        cx, cy = h.index(head[1]), h.index(head[2])
        assert [float(q[cx]) for q in rows] == pytest.approx(list(xs), abs=1e-9)
        assert [float(q[cy]) for q in rows] == pytest.approx(list(ys), rel=1e-9, abs=1e-6)
    d.response.setCurrentIndex(d.response.findData("increment"))
    assert (d.plot.series[0][0][0], d.plot.series[0][1][0]) == (0.0, 0.0) and "from the start" in d.plot.xlabel
    # a target displacement of a vertical control: refused, and why
    assert not d.t_btn.isEnabled() and "UZ" in d.t_out.text() and d.calc_target() is None
    d.reject()


def test_window_of_a_rotation(app, tmp_path, monkeypatch):
    m, a = _turned()
    d, r = _window(m, list("GABCD"), "B", monkeypatch, {"coordinates": "mm", "moment": "kN-mm"})
    assert d.plot.xlabel == f"Rotation RY of {a.name} (rad)" and d.plot.ylabel == "Base moment MY about the origin (kN-mm)"
    xs, ys = np.array(d.plot.series[0][0]), np.array(d.plot.series[0][1])
    assert (xs[0], xs[-1]) == pytest.approx((0.02, -0.02)) and (ys[0], ys[-1]) == pytest.approx((60e3, -60e3), rel=2e-3)
    h, rows = _file(d, tmp_path, monkeypatch, "csv")
    assert float(rows[0][h.index(d.plot.xlabel)]) == pytest.approx(0.02)
    d.force.setCurrentIndex(d.force.findData("FX"))
    assert d.plot.ylabel.startswith("Base shear FX") and np.abs(d.plot.series[0][1]).max() < 1e-6 and d.about.isHidden()
    d.force.setCurrentIndex(d.force.findData("MY"))
    d.about.setCurrentIndex(1)
    assert "about the control joint" in d.plot.ylabel and not d.about.isHidden()
    assert "RY" in d.t_out.text() and not d.t_btn.isEnabled()
    d.reject()


# ------------------------------------------------------------------ what is said of a case that starts with load on it
def test_a_second_case_that_loses_its_strength_is_told():
    """The hinge breaks in the second push: before, its load factor went from 0 to -10 and nothing was said.  A way back, and a
    push along the plateau, lose nothing."""
    from structstudio.model.nonlinear import HingeProperty
    brittle = HingeProperty("H", "M3", [(0.0, 1.0), (0.006, 1.0), (0.006001, 0.0)], force_sf=60.0, deformation_sf=1.0)
    for sign in (1.0, -1.0):
        m = column(None, [(brittle, 0.0)], P=0.0)
        for name, frm, to in (("C1", "G", 0.03), ("C2", "C1", 0.035), ("C3", "C2", 0.06), ("B1", "C2", 0.02), ("B0", "C2", 0.01)):
            _more(m, name, frm, sign * to)
        r = analyze(m, ["G", "C1", "C2", "C3", "B1", "B0"])
        h = {k: r.cases[k].history for k in ("C1", "C2", "C3", "B1", "B0")}
        assert h["C3"]["load_on_at_start"] == pytest.approx(sign * 10.0, rel=2e-3)
        assert h["C3"]["capacity_points"]["peak"]["total"] == pytest.approx(sign * 10.0, rel=2e-3)
        assert h["C3"]["capacity_points"]["strength_loss_20"] is not None and h["C3"].get("no_strength")
        assert any("collapse" in w for w in r.cases["C3"].warnings)
        for k in ("C1", "C2", "B1", "B0"):
            assert not h[k].get("no_strength") and h[k]["capacity_points"]["strength_loss_20"] is None and not r.cases[k].warnings, k
        from structstudio.results.nonlinear_summary import summary
        got = {n: v for _g, n, v, _u in summary(r, "C2")}
        assert abs(got["Largest load factor"]) == pytest.approx(10.0, rel=2e-3) == abs(got["- of it on when the case starts"])
