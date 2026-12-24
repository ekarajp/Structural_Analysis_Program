"""Symmetry of an interacting hinge's curves and typed surface, its scale factors, and the 3D drawings (23 Dec 2026).
Answers: the geometry written out - an octahedron, a double cone, points mirrored by hand."""
import math

import numpy as np
import pytest

from structstudio.engine.nonlinear import pmm_hinge as PH
from structstudio.model.nonlinear import HingeProperty
from test_auto_hinge_options_20261222 import _mixed
from test_hinge_place_exact_20261222 import _model

pytest.importorskip("PySide6")
from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402

from structstudio import analyze  # noqa: E402
from structstudio.app import hinge_dialogs as HG  # noqa: E402
from structstudio.app.document import Document  # noqa: E402
from structstudio.app.plot3d import SURFACE_VIEWS, Plot3D  # noqa: E402

QUARTER = [[(-2000.0, 0.0, 0.0), (0.0, 0.0, 400.0), (2000.0, 0.0, 0.0)], [(-2000.0, 0.0, 0.0), (0.0, 100.0, 0.0), (2000.0, 0.0, 0.0)]]


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _surface(pts):
    a = np.array(pts, float)
    return PH.Surface(pts, tuple(float(np.abs(a[:, k]).max()) for k in range(3)), PH.COMP)


def test_a_quarter_stands_for_the_whole():
    pts = PH.user_points(QUARTER, "double", (0.5, 2.0, 1.0))
    assert set(pts) == {(-1000.0, 0.0, 0.0), (1000.0, 0.0, 0.0), (0.0, 200.0, 0.0), (0.0, -200.0, 0.0), (0.0, 0.0, 400.0),
                        (0.0, 0.0, -400.0)}
    s = _surface(pts)
    faces = s.polygons()
    assert len(faces) == 8 and all(len(f) == 3 for f in faces)  # (an octahedron)
    for f in faces:
        assert sorted(np.count_nonzero(np.abs(f), axis=0)) == [1, 1, 1]


def test_a_circular_surface():
    pts = PH.user_points([[(-1000.0, 0.0, 0.0), (0.0, 0.0, 300.0), (500.0, 0.0, 0.0)]], "circular")
    s = _surface(pts)
    for t in np.linspace(0.0, 2 * math.pi, 50):
        q = np.array([0.0, math.cos(t), math.sin(t)])
        assert 300.0 * math.cos(math.pi / PH.CIRCLE) - 1e-6 <= s.radius(q) * s.ref[1] <= 300.0 + 1e-6
    q = np.array([-0.5, 0.35355339, 0.35355339])  # (half the compression left: half the moment, at 45 degrees)
    assert s.gauge(q) == pytest.approx(1.0, rel=0.004)


def test_faces_of_a_box_are_its_six_rectangles():
    pts = [(p, a, b) for p in (-1.0, 1.0) for a in (-2.0, 2.0) for b in (-3.0, 3.0)]
    faces = _surface(pts).polygons()
    area = [0.5 * np.linalg.norm(sum(np.cross(f[i], f[(i + 1) % len(f)]) for i in range(len(f)))) for f in faces]
    assert len(faces) == 6 and sorted(round(a, 6) for a in area) == [8.0, 8.0, 12.0, 12.0, 24.0, 24.0]


def test_the_analysis_uses_the_symmetry_and_the_factors():
    """P 500 of 1000 (2000 x 0.5): half the moment left of 400 x 0.6 = 240 - 120 kN m at 6 m - whichever way it is pushed."""
    for target in (0.2, -0.2):
        p = HingeProperty("H", "IPMM", [(0.0, 1.0), (0.05, 1.0)], force_sf=0.0, deformation_sf=1.0, pm_surface="User",
                          pm_user_surface=QUARTER, par={"surf_symmetry": "double", "surf_sf": [0.5, 1.0, 0.6]}, behavior="brittle",
                          max_force_ratio=1.0, lose_at_max=True, acceptance=(0.5, 0.8, 1.0))
        m = _model(prop=p, dof="M3", axial=500.0, geometric="None", target=target)
        m.frames["F"].hinge_no_drop = False
        r = analyze(m, ["G", "PU"])
        assert max(abs(q["BaseForce"]) for q in r.pushover_curve("PU")) == pytest.approx(20.0, rel=1e-5)
        # (24 Dec 2026, Codex P2-03: its strength lost, nothing carries the 500 kN: a collapse there)
        assert r.cases["G"].history["failed"] is None and r.cases["PU"].history["failure"]["cause"] == "hinge failed"


def test_circular_curves_are_the_first_angles_everywhere():
    s = _surface(PH.user_points(QUARTER, "double"))
    cv = [{"P": 0.0, "angle": a, "points": [(0.0, 1.0), (x, 1.0)], "acceptance": (x, x, x)} for a, x in ((0.0, 0.01), (90.0, 0.03))]

    def end(symmetric, m2, m3):
        h = PH.CoupledHinge(("P", "M2", "M3"), "I", s, cv, (1e9, 1e9, 1e9), symmetric=symmetric)
        return float(h._first_yield(np.array([0.0, m2, m3]))["pts"][-1][0])
    assert end("circular", 0.0, 400.0) == end("circular", -100.0, 0.0) == pytest.approx(0.01)
    assert end(False, 0.0, 400.0) == end(True, 0.0, -400.0) == pytest.approx(0.03)


def test_the_windows(app, monkeypatch):
    m = _mixed()
    doc = Document(m)
    P = {"I": HG.default_hinge("I", "user", "IPMM", m.units)}
    d = HG.InteractingHingeDialog(doc, None, "I", P)
    d.a_edit.setText("0, 90")
    d.a_edit.editingFinished.emit()
    assert d.pick.count() == 2
    d.sym.setChecked(True)
    d.circ.setChecked(True)  # (one or the other)
    assert not d.sym.isChecked() and d.pick.count() == 1 and not d.a_edit.isEnabled()
    d.circ.setChecked(False)
    assert d.pick.count() == 2 and d.a_edit.text() == "0, 90"
    d.circ.setChecked(True)
    d.surf.setCurrentIndex(d.surf.findData("User"))

    def user(self):
        assert self.sym.currentData() == "" and [w.value() for w in self.sf] == [1.0, 1.0, 1.0]
        self.sym.setCurrentIndex(self.sym.findData("double"))
        self.sf[2].setValue(250.0)
        assert self.solid.faces  # (drawn as the analysis takes it)
        self.accept()
        return QtWidgets.QDialog.Accepted
    monkeypatch.setattr(HG.UserSurfaceDialog, "exec", user)
    d.edit_user()
    said = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", lambda *a, **k: said.append(a[2]))
    d.check_surface()
    assert said == ["The surface is fine."]
    d.accept()
    p = P["I"]
    assert p.par["symmetry"] == "circular" and p.par["surf_symmetry"] == "double" and p.par["surf_sf"] == [1.0, 1.0, 250.0]
    assert len(p.pm_curves) == 1
    d = HG.InteractingHingeDialog(doc, None, "I", P)
    assert d.circ.isChecked() and d.surf_sym == "double" and d.surf_sf == (1.0, 1.0, 250.0)
    d.surf.setCurrentIndex(d.surf.findData("AISC H1"))
    d.accept()
    assert not any(k.startswith("surf_") for k in P["I"].par)  # (another surface: nothing of the typed one)


def test_the_curves_in_space(app):
    cv = [{"P": 0.0, "angle": a, "points": [(0.0, 1.0), (x, 1.1), (x, 0.2), (2 * x, 0.2)], "acceptance": (0.2 * x, 0.5 * x, x)}
          for a, x in ((0.0, 0.02), (90.0, 0.03))]
    from structstudio.units import UnitSystem
    d = HG.CurvesViewDialog(None, cv, "double", ["B", "C", "D", "E"], "Rotation / SF", 1, UnitSystem("kN", "m"))
    assert [a for a, _c in d.all_curves(0.0)] == [0.0, 90.0, 180.0, 270.0]
    end = {tuple(np.round(p[-1], 9)) for p, c, _w in d.plot.lines if c != "#9e9e9e"}
    assert end == {(0.04, 0.0, 0.2), (-0.04, 0.0, 0.2), (0.0, 0.06, 0.2), (0.0, -0.06, 0.2)}
    assert [c for _p, c, _w in d.plot.lines].count("#c62828") == 1 and len(d.plot.marks) == 12
    d.show_acc.setChecked(False)
    d.show_web.setChecked(False)
    assert not d.plot.marks and len(d.plot.lines) == 4
    assert len(HG.CurvesViewDialog(None, cv[:1], "circular", ["B"], "", 0, UnitSystem("kN", "m")).all_curves(0.0)) == 24


def test_the_drawing_turns_and_paints(app):
    g = Plot3D(views=SURFACE_VIEWS)
    g.resize(400, 300)
    s = _surface(PH.user_points(QUARTER, "double"))
    HG.draw_solid(g, s, _mixed().units)
    assert len(g.faces) == 8
    g.view("P-M3")  # (M3 across, P up)
    c, right, up = g.project([(0, 0, 0), (0, 1.0, 0), (0, 0, 1.0)])
    assert right[0] > c[0] and abs(right[1] - c[1]) < 1e-6 and up[1] < c[1] and abs(up[0] - c[0]) < 1e-6
    g.view("P-M2")
    c, right = g.project([(0, 0, 0), (1.0, 0, 0)])
    assert right[0] > c[0] and abs(right[1] - c[1]) < 1e-6
    g.view("M2-M3")
    c, right, up = g.project([(0, 0, 0), (1.0, 0, 0), (0, 1.0, 0)])
    assert right[0] > c[0] and up[1] < c[1] and abs(up[0] - c[0]) < 1e-6
    im = g.grab().toImage().convertToFormat(QtGui.QImage.Format_RGB32)
    assert len({im.pixel(x, 150) for x in range(0, im.width(), 3)}) > 3
    az = g.az
    g._drag = QtCore.QPointF(0, 0)
    g.mouseMoveEvent(QtGui.QMouseEvent(QtCore.QEvent.MouseMove, QtCore.QPointF(40, 0), QtCore.QPointF(40, 0), QtCore.Qt.LeftButton,
                                       QtCore.Qt.LeftButton, QtCore.Qt.NoModifier))
    assert g.az != az


@pytest.mark.parametrize("frame, mat, faces", [("C0", "asce4117", 100), ("SC", "aisc342", 12)])
def test_the_surface_of_a_member(app, frame, mat, faces):
    m = _mixed()
    d = HG.HingeSurfaceDialog(None, Document(m), HG.default_hinge("H", mat, "IPMM", m.units), frame)
    assert len(d.solid.faces) >= faces and not d.solid.message
    top = np.abs(np.vstack(d.solid.faces)).max(axis=0)
    flat = [max(abs(x) for x in d.plots["P-M3"].series[0][0]), max(abs(y) for y in d.plots["P-M3"].series[0][1])]
    assert top[2] == pytest.approx(flat[1], rel=0.01) and top[1] >= 0.99 * flat[0]


# ------------------------------------------------------------------ after point E
@pytest.mark.parametrize("dof", ["M3", "P-M3"])
@pytest.mark.parametrize("last", [110.0, 90.0])
@pytest.mark.parametrize("case", ["static", "back"])
def test_the_last_segment_goes_on_after_e(dof, last, case):
    """100 kN m to ``last`` over 0.02 rad, then on at that slope (before: flat, against the window's words).  Tip of the
    cantilever: d = F L^3 / 3 E I + L (M - 100) / k; falling, it comes to nothing at 0.2 rad."""
    k = (last - 100.0) / 0.02
    cv = [(0.0, 100.0), (0.02, last)]
    p = HingeProperty("H", "M3", cv, drop_after_e=False, hysteresis="Isotropic") if dof == "M3" else HingeProperty(
        "H", "P-M3", [(d, f / 100.0) for d, f in cv], force_sf=0.0, deformation_sf=1.0, pm_surface="User",
        pm_user_surface=[[(-1e6, 0.0, 0.0), (0.0, 0.0, 100.0), (1e6, 0.0, 0.0)]], par={"surf_symmetry": "double"},
        drop_after_e=False)
    m = _model(prop=p, dof="M3", geometric="None", target=0.8 if case == "static" else -0.8)
    m.frames["F"].hinge_no_drop = False
    c = analyze(m, ["PU"]).pushover_curve("PU")
    EI = 200e6 * 1.4522682666666666e-4
    M = np.linspace(100.0, 100.0 + k * 0.19, 400)
    d = M * 6.0 / (3 * EI) * 6.0 + 6.0 * (M - 100.0) / k
    for q in c:
        u = abs(q["Displacement"])
        if u > d[0] + 0.01 and u < min(d[-1], 0.8):
            assert abs(q["BaseForce"]) * 6.0 == pytest.approx(float(np.interp(u, d, M)), rel=5e-3)
    assert abs(c[-1]["BaseForce"]) * 6.0 == pytest.approx(float(np.interp(0.8, d, M)), rel=5e-3)


def test_a_flat_end_and_no_drop_stay_flat_and_older_files_say():
    from structstudio.model import Model
    from structstudio.model.nonlinear import FrameHingeAssignment
    p = HingeProperty("H", "M3", [(0.0, 100.0), (0.02, 110.0)], drop_after_e=False)
    m = _model(prop=p, dof="M3", geometric="None", target=0.6)  # (Hinge Overwrites: no drop - flat, as it was)
    assert m.frames["F"].hinge_no_drop
    assert abs(analyze(m, ["PU"]).pushover_curve("PU")[-1]["BaseForce"]) * 6.0 == pytest.approx(110.0, rel=1e-3)
    m.frames["F"].hinge_no_drop = False
    m.hinge_properties["FLAT"] = HingeProperty("FLAT", "M3", [(0.0, 100.0), (0.02, 100.0)], drop_after_e=False)
    m.frames["F"].hinges.append(FrameHingeAssignment("FLAT", 1.0))
    d = m.to_dict()
    assert Model.from_dict(d).older_hinges == []
    said = [t for t in Model.from_dict({**d, "schema_version": "2.16"}).older_hinges if "point E" in t]
    assert len(said) == 1 and said[0].endswith("again: H")
