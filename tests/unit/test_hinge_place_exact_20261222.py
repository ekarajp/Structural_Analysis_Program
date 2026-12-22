"""22 Dec 2026 (Codex P0-01, P0-02): a hinge acts where it was put - whatever its place along the member, its end offsets,
direction and mesh -, a relative hinge length is of the clear length.  Answers: statics by hand, and the same member drawn
in two pieces with the hinge at their joint."""
import dataclasses
import math

import numpy as np
import pytest

from structstudio.api import analyze
from structstudio.mesh.mesher import build_analysis_model
from structstudio.model import FrameSection, Model
from structstudio.model.base import ModelError
from structstudio.model.nonlinear import FrameHingeAssignment, HingeProperty, NonlinearStaticCase
from structstudio.units import UnitSystem

L = 6.0
CURVE = [(0.0, 1.0), (0.02, 1.1), (0.02, 0.2), (0.04, 0.2)]


def _model(rd=(0.0,), end=(0.0, 0.0, L), angle=0.0, split=None, offsets=None, dof="M3", w=0.0, wrap=None, both=False,
           target=0.30, prop=None, reverse=False, axial=0.0, geometric="PDelta"):
    """A cantilever of an I section with M3 (or ``dof``) hinges of 100 -> 110 kN m that never drop, pushed at its tip
    across its axis; ``split``: drawn in two pieces at that place, the hinge there."""
    m = Model("arm", units=UnitSystem("kN", "m"))
    m.add_material("ST", E=200e6, nu=0.3)
    m.materials["ST"].type, m.materials["ST"].fy, m.materials["ST"].fu = "Steel", 345e3, 450e3
    s = FrameSection("WS", material="ST", shape="I", t3=0.3, t2=0.2, tf=0.016, tw=0.010, t2b=0.2, tfb=0.016)
    s.update_properties()
    m.add_frame_section(s)
    m.add_point(0, 0, 0, restraints=[True] * 6, name="A")
    m.add_point(*end, name="Z")
    e = np.array(end, float)
    if split is None:
        m.add_frame(*(("Z", "A") if reverse else ("A", "Z")), "WS", name="F")
        pieces = ["F"]
    else:
        m.add_point(*(split * e), name="M")
        m.add_frame("A", "M", "WS", name="F1")
        m.add_frame("M", "Z", "WS", name="F")
        pieces = ["F1", "F"]
    for n in pieces:
        f = m.frames[n]
        f.type, f.angle, f.auto_end_offsets, f.hinge_no_drop = "Beam", angle, False, True
    m.hinge_properties["H"] = prop or HingeProperty("H", dof, list(CURVE), force_sf=100.0, deformation_sf=1.0,
                                                    acceptance=(0.005, 0.01, 0.02), hysteresis="Isotropic")
    m.frames["F"].hinges = [FrameHingeAssignment("H", x) for x in ((0.0,) if split is not None else rd)]
    if offsets:
        f = m.frames["F"]
        f.end_offset_i, f.end_offset_j, f.rigid_factor = offsets
    m.add_load_pattern("LAT", "Other", 0.0)
    from structstudio.mesh.geometry import frame_axes
    ax = frame_axes(np.zeros(3), e, angle)
    d = ax[1] if dof in ("M3", "P-M3", "V2") else ax[2] if dof in ("M2",) else ax[1] + 0.35 * ax[2]
    m.add_point_load("Z", "LAT", force=tuple(d))
    m.add_load_pattern("W", "Other", 0.0)
    if axial:
        m.add_point_load("Z", "W", force=tuple(-axial * ax[0]))
    if w:
        for n in pieces:
            m.add_frame_distributed_load(n, "W", w)
    u = "XYZ"[int(np.argmax(np.abs(d)))]
    initial = None
    if w or axial:
        m.load_cases["G"] = NonlinearStaticCase("G", loads={"W": 1.0}, control="Load", n_steps=4)
        initial = "G"
    m.load_cases["PU"] = NonlinearStaticCase("PU", loads={"LAT": 1.0}, control="Displacement", monitored_point="Z",
                                             monitored_dof="U" + u, target_displacement=float(np.sign(d["XYZ".index(u)])) * target,
                                             n_steps=40, initial_case=initial)
    if geometric != "PDelta":  # (P-Delta by the chord of each element: one or two elements are not alike in it)
        for c in m.load_cases.values():
            c.geometric_nonlinearity = geometric
    return m


def _tip(r, step=-1):
    c = r.pushover_curve("PU")
    return abs(c[step]["BaseForce"]), c


@pytest.mark.parametrize("rd", [0.0, 0.01, 0.02, 0.021, 0.05, 0.10, 0.25, 0.50, 0.75])
def test_yield_load_is_statics(rd):
    """F = 110 / (6 - x): one element end or another gave 110 / 6 for every place up to the middle."""
    r = analyze(_model((rd,), target=0.48 if rd < 0.6 else 0.6), ["PU"])
    F, c = _tip(r)
    assert F == pytest.approx(110.0 / (L - rd * L), rel=1e-6)
    h = r.hinge_results("PU")[0]
    assert h["Distance"] == pytest.approx(rd * L) and abs(h["Force"]) == pytest.approx(110.0, rel=1e-6)


@pytest.mark.parametrize("rd", [0.98, 1.0])
def test_near_the_free_end_it_stays_elastic(rd):
    r = analyze(_model((rd,), target=0.05), ["PU"])
    plain = analyze(_model((), target=0.05), ["PU"])
    F, c = _tip(r)
    # (a rigid-plastic hinge: its elastic stiffness 1000 times the member's)
    assert F == pytest.approx(_tip(plain)[0], rel=2e-3)
    assert abs(r.hinge_results("PU")[0]["Force"]) == pytest.approx(F * L * (1.0 - rd), abs=1e-6)


@pytest.mark.parametrize("case", [
    dict(rd=(0.3,)), dict(rd=(0.3,), end=(6.0, 0.0, 0.0), w=6.0), dict(rd=(0.3,), end=(3.0, 2.0, 4.0), w=4.0),
    dict(rd=(0.3,), end=(3.0, 2.0, 4.0), angle=30.0), dict(rd=(0.3,), dof="M2", target=0.6),
    dict(rd=(0.3,), end=(3.0, 2.0, 4.0), angle=30.0, w=4.0, dof="M2", target=0.6), dict(rd=(0.3,), axial=300.0)])
def test_as_the_member_drawn_in_two_pieces(case):
    """Direction, local axes, span loads, axial force: the same curve, step by step, as with a joint drawn there."""
    case = dict(case, geometric="None")
    a = analyze(_model(**case), ["G", "PU"] if case.get("w") or case.get("axial") else ["PU"])
    two = {k: v for k, v in case.items() if k != "rd"}
    b = analyze(_model(split=0.3, **two), ["G", "PU"] if case.get("w") or case.get("axial") else ["PU"])
    ca, cb = a.pushover_curve("PU"), b.pushover_curve("PU")
    assert len(ca) == len(cb)
    big = max(abs(q["BaseForce"]) for q in cb)
    for p, q in zip(ca, cb):  # (the hinge's own elastic part, 1/1000 of the element's flexibility, is all that differs)
        assert p["Displacement"] == pytest.approx(q["Displacement"], abs=1e-4)
        assert p["BaseForce"] == pytest.approx(q["BaseForce"], abs=5e-4 * big)
    ha, hb = a.hinge_results("PU")[0], b.hinge_results("PU")[0]
    assert abs(ha["PlasticDeformation"]) > 0.001  # (it did yield)
    assert ha["Force"] == pytest.approx(hb["Force"], rel=1e-4)
    assert ha["PlasticDeformation"] == pytest.approx(hb["PlasticDeformation"], rel=2e-3)


@pytest.mark.parametrize("w", [0.0, 5.0])
@pytest.mark.parametrize("dof", ["M3", "M2", "V2"])
def test_within_an_element_as_with_a_joint(dof, w):
    """A hinge at 1 % of the length: within the first element, the same as at a joint drawn there."""
    k = dict(end=(6.0, 0.0, 0.0), dof=dof, w=w, target=0.4, geometric="None")
    if dof == "V2":
        k["prop"] = HingeProperty("H", "V2", [(0.0, 1.0), (0.05, 1.1), (0.06, 1.1), (0.07, 1.1)], force_sf=20.0 + 6.0 * w,
                                  deformation_sf=1.0, hysteresis="Isotropic")
    cases = ["G", "PU"] if w else ["PU"]
    a, b = analyze(_model((0.01,), **k), cases), analyze(_model(split=0.01, **k), cases)
    assert len(a.am.object_to_frames["F"]) == 1
    ca, cb = a.pushover_curve("PU"), b.pushover_curve("PU")
    big = max(abs(q["BaseForce"]) for q in cb)
    assert [q["BaseForce"] for q in ca] == pytest.approx([q["BaseForce"] for q in cb], abs=5e-4 * big)
    ha, hb = a.hinge_results("PU")[0], b.hinge_results("PU")[0]
    assert abs(hb["PlasticDeformation"]) > 0.001
    assert ha["PlasticDeformation"] == pytest.approx(hb["PlasticDeformation"], rel=2e-3)


def test_interacting_hinge_within_and_between():
    p = HingeProperty("H", "IPMM", list(CURVE), force_sf=0.0, deformation_sf=1.0, acceptance=(0.005, 0.01, 0.02),
                      hysteresis="Isotropic", pm_surface="AISC H1", yield_from_member=True)
    for rd in (0.01, 0.3):
        k = dict(end=(6.0, 0.0, 0.0), dof="IPMM", prop=p, w=3.0, axial=200.0, target=0.5, geometric="None")
        a, b = analyze(_model((rd,), **k), ["G", "PU"]), analyze(_model(split=rd, **k), ["G", "PU"])
        ca, cb = a.pushover_curve("PU"), b.pushover_curve("PU")
        big = max(abs(q["BaseForce"]) for q in cb)
        assert [q["BaseForce"] for q in ca] == pytest.approx([q["BaseForce"] for q in cb], abs=2e-4 * big)
        ha, hb = a.hinge_results("PU")[0], b.hinge_results("PU")[0]
        assert abs(hb["PlasticDeformation"]) > 0.001
        for c in ("P", "M2", "M3"):
            assert ha[c] == pytest.approx(hb[c], abs=1e-3 * max(abs(hb["M3"]), abs(hb["P"])))


def test_the_face_of_an_end_offset():
    """Offsets of 0.6 m: relative 0 is the face - none, half or all of the offset rigid."""
    for rigid in (0.0, 0.5, 1.0):
        for rd in (0.0, 0.25):
            r = analyze(_model((rd,), offsets=(0.6, 0.3, rigid), target=0.48), ["PU"])
            x = 0.6 + rd * (L - 0.9)
            F, c = _tip(r)
            assert F == pytest.approx(110.0 / (L - x), rel=1e-6), (rigid, rd)
            assert r.hinge_results("PU")[0]["Distance"] == pytest.approx(x)


def test_reversed_and_several_hinges():
    a = analyze(_model((0.25,), target=0.4), ["PU"])
    b = analyze(_model((0.75,), reverse=True, target=0.4), ["PU"])
    assert _tip(a)[0] == pytest.approx(110.0 / 4.5, rel=1e-6)
    assert _tip(b)[0] == pytest.approx(110.0 / 4.5, rel=1e-6)
    # at 0, 0.01, 0.4 and 0.4 again of another axis: the one at the support governs, the others below their strength
    m = _model((0.0, 0.01, 0.4), target=0.4)
    m.hinge_properties["H2"] = dataclasses.replace(m.hinge_properties["H"], name="H2", dof="M2")
    m.frames["F"].hinges.append(FrameHingeAssignment("H2", 0.4))
    r = analyze(m, ["PU"])
    F, _c = _tip(r)
    assert F == pytest.approx(110.0 / 6.0, rel=1e-6)
    h = r.hinge_results("PU")
    assert [x["Distance"] for x in h] == pytest.approx([0.0, 0.06, 2.4, 2.4])
    assert [abs(x["Force"]) for x in h] == pytest.approx([110.0, F * 5.94, F * 3.6, 0.0], abs=1e-4)
    assert [x["Name"] for x in h] == ["FH1", "FH2", "FH3", "FH4"]


def test_no_very_short_pieces_and_no_joint_without_hinges():
    def pieces(m):
        am = build_analysis_model(m)
        return sorted((e.rel_end - e.rel_start) for e in am.frames), am
    assert pieces(_model(()))[0] == [1.0]
    assert pieces(_model((0.0, 1.0, 0.015, 0.99)))[0] == [1.0]
    p, am = pieces(_model((0.3, 0.301, 0.3, 0.7)))
    assert p == pytest.approx([0.3, 0.3, 0.4])
    m = _model((0.3,))
    # a member crossing there that does not meet it is not joined to the hinge's joint
    m.add_point(-1, 0, 1.8, restraints=[True] * 6, name="B1")
    m.add_point(1, 0, 1.8, restraints=[True] * 6, name="B2")
    m.add_frame("B1", "B2", "WS", name="X")
    for f in m.frames.values():
        f.mesh_at_intersections = False
    am = build_analysis_model(m)
    ends = {n for e in am.object_to_frames["X"] for n in (am.frames[e].node_i, am.frames[e].node_j)}
    assert not ends & {n for e in am.object_to_frames["F"] for n in (am.frames[e].node_i, am.frames[e].node_j)}


def test_the_axis_of_a_cut_member_with_unequal_offsets_is_one_line():
    """Joint offsets that differ at the two ends: the pieces meet on the member's axis."""
    m = _model((0.5,), end=(6.0, 0.0, 0.0))
    f = m.frames["F"]
    f.joint_offset_i, f.joint_offset_j = (0.0, 0.0, 0.2), (0.0, 0.0, -0.4)
    am = build_analysis_model(m)
    a, b = (am.frames[e] for e in am.object_to_frames["F"])
    assert np.allclose(np.asarray(am.nodes[a.node_j].xyz) + a.offset_j, np.asarray(am.nodes[b.node_i].xyz) + b.offset_i)
    assert np.allclose(np.asarray(am.nodes[a.node_j].xyz) + a.offset_j, (3.0, 0.0, -0.1))


# ------------------------------------------------------------------ P0-02
def _built(m):
    from structstudio.engine.nonlinear.hinge_place import generated
    from structstudio.engine.solvers import Engine
    am = build_analysis_model(m)
    return generated(m, am, Engine(m, am).asm)


def _curved(rel=0.10, absolute=None, units=("kN", "m"), dof="M3", **k):
    p = HingeProperty("H", dof, [(0.0, 1.0), (0.05, 1.1), (0.05, 0.2), (0.10, 0.2)], force_sf=100.0, deformation_sf=1.0,
                      hysteresis="Isotropic", curve_kind="curvature", curve_length_relative=absolute is None,
                      curve_length_rel=rel, curve_length_abs=absolute or 0.0)
    m = _model(prop=p, **k)
    if units != ("kN", "m"):
        m.convert_units(UnitSystem(*units))
    return m


@pytest.mark.parametrize("offsets,want", [(None, 0.030), ((0.3, 0.3, 0.0), 0.027), ((0.3, 0.3, 1.0), 0.027),
                                          ((0.6, 0.0, 0.5), 0.027), ((0.2, 0.7, 0.0), 0.0255)])
@pytest.mark.parametrize("units", [("kN", "m"), ("kN", "mm"), ("N", "mm"), ("kip", "in")])
def test_relative_hinge_length_is_of_the_clear_length(offsets, want, units):
    """0.05 /m x 0.10 x (6 - offsets)."""
    row = _built(_curved(offsets=offsets, units=units))[0]
    assert not row["error"], row["error"]
    assert row["used"]["points"][1][0] == pytest.approx(want, rel=1e-9)


def test_absolute_length_and_the_mesh_change_nothing_else():
    assert _built(_curved(absolute=0.54, offsets=(0.3, 0.3, 0.0)))[0]["used"]["points"][1][0] == pytest.approx(0.027)
    for n, rd in ((1, 0.0), (4, 0.0), (1, 0.4), (3, 0.4)):  # (however many analysis elements)
        m = _curved(offsets=(0.3, 0.3, 0.0), rd=(rd,))
        m.frames["F"].mesh_segments = n
        assert _built(m)[0]["used"]["points"][1][0] == pytest.approx(0.027, rel=1e-9)


def test_automatic_end_offsets_count_too():
    m = _curved(end=(6.0, 0.0, 0.0))
    m.add_point(0, 0, -3, name="C")
    s = FrameSection("COL", material="ST", shape="Rectangular", t3=0.8, t2=0.8)
    s.update_properties()
    m.add_frame_section(s)
    m.add_frame("C", "A", "COL", name="K")
    m.frames["K"].type, m.frames["F"].auto_end_offsets = "Column", True
    assert _built(m)[0]["used"]["points"][1][0] == pytest.approx(0.05 * 0.10 * 5.6, rel=1e-9)


def test_no_clear_length_is_refused():
    row = _built(_curved(offsets=(3.0, 3.0, 0.0)))[0]
    assert "no clear length" in (row["error"] or "")


def test_interacting_and_parametric_curvatures_too():
    from structstudio.engine.nonlinear.builder import NonlinearBuilder
    from structstudio.engine.solvers import Engine
    p = HingeProperty("H", "IPMM", [(0.0, 1.0), (0.05, 1.1), (0.05, 0.2), (0.10, 0.2)], force_sf=0.0, deformation_sf=1.0,
                      hysteresis="Isotropic", pm_surface="AISC H1", yield_from_member=True, curve_kind="curvature",
                      curve_length_relative=True, curve_length_rel=0.10)
    q = HingeProperty("H", "PARS", list(CURVE), force_sf=0.0, deformation_sf=1.0, yield_from_member=True,
                      curve_kind="curvature", curve_length_relative=True, curve_length_rel=0.10,
                      par={"dsf_M2": 0.01, "dsf_M3": 0.02, "dsf_Pt": 0.001, "dsf_Pc": 0.001})
    for prop in (p, q):
        m = _model(prop=prop, dof=prop.dof, offsets=(0.3, 0.3, 0.0))
        am = build_analysis_model(m)
        b = NonlinearBuilder(m, am, Engine(m, am).asm)
        h = b.coupled_hinge(prop, b.asm.frames[0], "I", m.frames["F"])
        if prop is p:
            assert h.curves[0]["points"][1][0] == pytest.approx(0.027, rel=1e-9)
        else:
            assert h.dsf["M3"] == pytest.approx(0.02 * 0.54) and h.length == pytest.approx(0.54)


def test_yield_rotation_is_the_members_however_it_is_meshed():
    """Z Fye L / (6 E I) of the whole member: a member in 4 analysis elements had a quarter of it."""
    p = HingeProperty("H", "M3", list(CURVE), force_sf=0.0, deformation_sf=1.0, yield_from_member=True,
                      use_yield_deformation=True, hysteresis="Isotropic")
    got = []
    for n in (1, 4):
        m = _model(prop=p)
        m.frames["F"].mesh_segments = n
        got.append(_built(m)[0]["used"]["points"][1][0])
    s = _model().frame_sections["WS"]
    from structstudio.model.section_shapes import section_properties
    Z = section_properties(s, torsion=False).Z33
    assert got[0] == pytest.approx(0.02 * Z * 345e3 * 1.0 * L / (6 * 200e6 * s.I33) * (p.yield_factor or 1.0), rel=1e-6)
    assert got[1] == pytest.approx(got[0], rel=1e-9)


# ------------------------------------------------------------------ the pictures and the results window
def test_the_dot_is_where_the_hinge_is():
    vtk = pytest.importorskip("vtk")  # noqa: F841
    from structstudio.app.scene import hinge_marks
    for rd in (0.35, 0.01):
        m = _model((rd,), end=(6.0, 0.0, 0.0), target=0.4)
        r = analyze(m, ["PU"])
        marks, shown = hinge_marks(m, r, "PU", 0.0)
        assert len(marks) == 1 and marks[0][1] == pytest.approx((6.0 * rd, 0.0, 0.0), abs=1e-9)


def test_two_hinges_of_a_property_near_one_end_are_two_in_the_results():
    pytest.importorskip("PySide6")
    from PySide6 import QtWidgets
    from structstudio.app.document import Document
    from structstudio.app.hinge_dialogs import _hinge_key
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
    m = _model((0.005, 0.015), target=0.4)
    r = analyze(m, ["PU"])
    rows = r.hinge_results("PU")
    assert len({_hinge_key(x) for x in rows}) == 2 and [x["Name"] for x in rows] == ["FH1", "FH2"]
    a, b = (abs(x["Force"]) for x in rows)  # (each at its own moment: 110 at the first, 5.91 / 5.97 of it at the second)
    assert a == pytest.approx(110.0, rel=1e-6) and b == pytest.approx(110.0 * 5.91 / 5.97, rel=1e-6)
    assert abs(rows[1]["PlasticDeformation"]) == pytest.approx(0.02 * (b - 100.0) / 10.0, rel=2e-3)
    assert Document(m).model is m
