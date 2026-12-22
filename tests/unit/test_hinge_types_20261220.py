"""Hinge kinds added for parity with ETABS's Define > Frame/Wall Nonlinear Hinges (owner, 20 Dec
2026): shear V2 / V3 and torsion T hinges, force-controlled (brittle) hinges, extra backbone
points between B-C and C-D, the negative side's own scale factors, the yield force from the
member's bars.  Closed-form checks on a cantilever (kN, m)."""
from __future__ import annotations

import math
import os
import sys

import pytest

from structstudio import Model, analyze
from structstudio.model import FIXED, FrameSection
from structstudio.model.nonlinear import HingeProperty

E, NU, A, I33, I22, J, L = 200e6, 0.3, 0.01, 2e-4, 1e-4, 1e-5, 3.0
G = E / (2 * (1 + NU))


def _cant(prop: HingeProperty, force=(1.0, 0, 0), moment=(0, 0, 0)):
    m = Model("cant", "kN m")
    m.add_material("S", E=E, nu=NU)
    m.add_frame_section(FrameSection.general("B", "S", A=A, I33=I33, I22=I22, J=J))
    a = m.add_point(0, 0, 0, restraints=FIXED)
    b = m.add_point(0, 0, L)
    m.add_frame(a, b, "B", name="COL")
    m.add_hinge_property(prop)
    m.assign_hinge("COL", prop.name, 0.0)
    m.add_load_pattern("L")
    m.add_point_load(b, "L", force=force, moment=moment)
    return m, b


def _push(m, top, target, n=40, dof="UX"):
    m.add_nonlinear_static_case("PUSH", {"L": 1.0}, control="Displacement", monitored_point=top.name,
                                monitored_dof=dof, target_displacement=target, n_steps=n,
                                geometric_nonlinearity="None")
    return analyze(m, ["PUSH"])


# ------------------------------------------------------------------ shear and torsion
def test_shear_hinge_caps_the_base_shear_and_slips():
    """V2 hinge (EPP, Vy 30 kN) at the base of a cantilever pushed sideways: the base shear stays at
    Vy and the hinge slips by the top displacement less the elastic part Vy / (3EI/L^3)."""
    Vy = 30.0
    m, top = _cant(HingeProperty("HV", "V2", points=[(0.0, Vy), (0.5, Vy)], drop_after_e=False))
    res = _push(m, top, 0.2)
    pc = res.pushover_curve("PUSH")
    assert abs(pc[-1]["BaseForce"]) == pytest.approx(Vy, rel=1e-6)
    k_el = 3 * E * I33 / L ** 3
    assert abs(pc[1]["BaseForce"] / pc[1]["Displacement"]) == pytest.approx(k_el, rel=2e-3)
    h = res.hinge_results("PUSH")[0]
    assert h["DOF"] == "V2" and abs(h["Force"]) == pytest.approx(Vy, rel=1e-6)
    assert abs(h["PlasticDeformation"]) == pytest.approx(0.2 - Vy / k_el, rel=1e-3)
    assert h["State"] == "B to C"


def test_shear_hinge_feels_the_span_load():
    """A V2 hinge at the base of a cantilever with a lateral span load w: its force is the base
    shear w L (the span loads' share), not only the end moments' share."""
    m = Model("c", "kN m")
    m.add_material("S", E=E, nu=NU)
    m.add_frame_section(FrameSection.general("B", "S", A=A, I33=I33, I22=I22, J=J))
    a = m.add_point(0, 0, 0, restraints=FIXED)
    b = m.add_point(0, 0, L)
    m.add_frame(a, b, "B", name="COL")
    m.add_hinge_property(HingeProperty("HV", "V2", points=[(0.0, 1e4), (0.5, 1e4)], drop_after_e=False))
    m.assign_hinge("COL", "HV", 0.0)
    m.add_load_pattern("W")
    m.add_frame_distributed_load("COL", "W", 4.0, direction="X")
    m.add_nonlinear_static_case("G", {"W": 1.0}, n_steps=2, geometric_nonlinearity="None")
    res = analyze(m, ["G"])
    h = res.hinge_results("G")[0]
    assert abs(h["Force"]) == pytest.approx(4.0 * L, rel=1e-6)


def test_torsion_hinge_caps_the_torque():
    """T hinge, Ty 2 kN m then +50 % over 1 rad: a torque of 2.4 kN m twists the top by
    T L / (G J) + 0.4 rad (load control)."""
    Ty = 2.0
    m, top = _cant(HingeProperty("HT", "T", points=[(0.0, Ty), (1.0, 1.5 * Ty)], drop_after_e=False),
                   force=(0, 0, 0), moment=(0, 0, 1.0))
    m.add_nonlinear_static_case("TQ", {"L": 2.4}, n_steps=12, geometric_nonlinearity="None")
    res = analyze(m, ["TQ"])
    h = res.hinge_results("TQ")[0]
    assert h["DOF"] == "T" and abs(h["Force"]) == pytest.approx(2.4, rel=1e-6)
    assert abs(h["PlasticDeformation"]) == pytest.approx(0.4, rel=2e-3)


# ------------------------------------------------------------------ brittle
def test_brittle_hinge_loses_all_at_the_maximum_force():
    """Force controlled M3, max 0.8 x My (My 100): the base moment reaches 80 kN m, then the hinge
    loses its force; state >E, performance >CP."""
    p = HingeProperty("HB", "M3", force_sf=100.0, behavior="brittle", max_force_ratio=0.8, lose_at_max=True,
                      acceptance=(0.5, 0.8, 1.0))
    m, top = _cant(p)
    res = _push(m, top, 0.2, n=60)
    pc = res.pushover_curve("PUSH")
    peak = max(abs(r["BaseForce"]) for r in pc)
    assert peak == pytest.approx(80.0 / L, rel=2e-2)
    assert abs(pc[-1]["BaseForce"]) < 0.05 * peak
    h = res.hinge_results("PUSH")[0]
    assert h["State"] == ">E" and h["Performance"] == ">CP"


def test_brittle_hinge_that_keeps_its_force_stays_elastic_and_reports_the_ratio():
    p = HingeProperty("HB", "M3", max_force=60.0, behavior="brittle", lose_at_max=False, acceptance=(0.5, 0.8, 1.0))
    m, top = _cant(p)
    k_el = 3 * E * I33 / L ** 3
    # top displacement giving a base moment of 45 kN m (ratio 0.75: IO to LS)
    d = 45.0 / L / k_el
    res = _push(m, top, d, n=10)
    pc = res.pushover_curve("PUSH")
    assert abs(pc[-1]["BaseForce"]) == pytest.approx(45.0 / L, rel=1e-3)
    h = res.hinge_results("PUSH")[0]
    assert h["State"] == "A to B" and h["Performance"] == "IO to LS"
    assert res.hinge_results("PUSH", 2)[0]["Performance"] == "<IO"


# ------------------------------------------------------------------ extra points, SF of the negative side
def test_extra_point_between_b_and_c_is_not_a_state():
    """B (0, 1) BC (0.01, 1.2) C (0.03, 1.3) D (0.03, 0.2) E (0.06, 0.2), My 100: at a plastic
    rotation of 0.02 the state is B to C (not C to D)."""
    p = HingeProperty("HX", "M3", points=[(0, 1.0), (0.01, 1.2), (0.03, 1.3), (0.03, 0.2), (0.06, 0.2)],
                      point_labels=["B", "BC", "C", "D", "E"], force_sf=100.0, deformation_sf=1.0,
                      drop_after_e=False)
    m, top = _cant(p)
    k_el = 3 * E * I33 / L ** 3
    M = 125.0  # on B-BC-C: 1.2 + (1.25 - 1.2) / (0.1 / 0.02) ... plastic rotation 0.01 + 0.02 * 0.5 = 0.02
    th_p = 0.01 + (M / 100.0 - 1.2) / (1.3 - 1.2) * 0.02
    res = _push(m, top, M / L / k_el + th_p * L, n=60)
    h = res.hinge_results("PUSH")[0]
    assert abs(h["PlasticDeformation"]) == pytest.approx(th_p, rel=2e-3)
    assert abs(h["Force"]) == pytest.approx(M, rel=2e-3)
    assert h["State"] == "B to C"


def test_negative_side_scale_factor():
    """Force SF 100 (+), 50 (-): pushed one way the base moment stays at 100, the other way at 50
    (which way is negative: the hinge's own sign, CSI's).  Takeda: the Kinematic model is
    symmetric (built on the positive side; the builder warns)."""
    caps = []
    for sgn in (1.0, -1.0):
        p = HingeProperty("HN", "M3", points=[(0.0, 1.0), (0.5, 1.0)], force_sf=100.0, force_sf_neg=50.0,
                          deformation_sf=1.0, drop_after_e=False, hysteresis="Takeda")
        m, top = _cant(p, force=(sgn, 0, 0))
        res = _push(m, top, 0.2 * sgn)
        caps.append(abs(res.pushover_curve("PUSH")[-1]["BaseForce"]) * L)
        sgn_h = res.hinge_results("PUSH")[0]["Force"]
        assert abs(sgn_h) == pytest.approx(caps[-1], rel=1e-6)
    assert sorted(caps) == pytest.approx([50.0, 100.0], rel=1e-6)


def test_extrapolated_after_e_keeps_the_force():
    """drop_after_e False (ETABS "Is Extrapolated"): beyond E the force stays at E's."""
    p = HingeProperty("HE", "M3", points=[(0.0, 1.0), (0.01, 1.0), (0.01, 0.4), (0.02, 0.4)], force_sf=100.0,
                      deformation_sf=1.0, drop_after_e=False)
    m, top = _cant(p)
    res = _push(m, top, 0.3, n=80)
    assert abs(res.pushover_curve("PUSH")[-1]["BaseForce"]) == pytest.approx(40.0 / L, rel=2e-3)


# ------------------------------------------------------------------ the yield force from the member
def test_yield_force_from_the_members_bars():
    sys.path.insert(0, os.path.dirname(__file__))
    from test_hinges_dpt1303_20261220 import _portal
    from structstudio.design import hinges_dpt1303 as HD
    from structstudio.model.nonlinear import FrameHingeAssignment
    m = _portal(dead=False)
    vals, _row = HD.table_values({})
    m.hinge_properties["HT"] = HingeProperty("HT", "M3", points=HD.table_points(vals), deformation_sf=1.0,
                                             acceptance=tuple(vals[3:6]), table=dict(HD.TABLE_DEFAULTS),
                                             yield_from_member=True)
    m.frames["B0"].hinges = [FrameHingeAssignment("HT", 0.0), FrameHingeAssignment("HT", 1.0)]
    rows = HD.generated_hinges(m)
    assert [r["name"] for r in rows] == ["B0H1", "B0H2"] and all("error" not in r for r in rows)
    # the same as Auto's My of these ends (3 DB20 top, 2 DB16 bottom): 89.0 / 197.9 kN m
    rep = HD.auto_hinges(m, ["B0"], HD.AutoOptions(), None)
    h = next(x for x in rep.hinges if x.name == "B0-M3-I")
    fM = m.units.factor("moment")
    assert rows[0]["my_pos"] == pytest.approx(h.my_pos / fM, rel=1e-9)
    assert rows[0]["my_neg"] == pytest.approx(h.my_neg / fM, rel=1e-9)
    # a column without bars: said, not guessed
    m.frames["C0"].rebar = None
    m.frames["C0"].hinges = [FrameHingeAssignment("HT", 0.0)]
    m.hinge_properties["HT"].table["member"] = "column"
    err = [r for r in HD.generated_hinges(m) if r["frame"] == "C0"]
    assert err and "error" in err[0]


def test_units_of_the_new_fields_convert():
    p = HingeProperty("H", "V2", points=[(0.0, 1.0), (0.1, 1.0)], force_sf=10.0, deformation_sf=0.01,
                      force_sf_neg=5.0, max_force=7.0)
    m = Model("u", "kN m")
    m.add_hinge_property(p)
    q = m.convert_units("N mm C").hinge_properties["H"]
    assert q.force_sf == pytest.approx(10000.0) and q.force_sf_neg == pytest.approx(5000.0)
    assert q.deformation_sf == pytest.approx(10.0) and q.max_force == pytest.approx(7000.0)


# ------------------------------------------------------------------ the Define window
@pytest.fixture(scope="module")
def app():
    from PySide6 import QtWidgets
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_define_window_brittle_extra_points_after_e_and_generated(app, monkeypatch):
    sys.path.insert(0, os.path.dirname(__file__))
    from test_hinges_dpt1303_20261220 import _portal
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    from structstudio.model.nonlinear import FrameHingeAssignment
    m = _portal(dead=False)
    doc = Document(m)
    d = HG.HingePropertiesDialog(doc)
    # (changed on purpose 21 Dec 2026: PMM - the fiber P-M2-M3 hinge - offered in the window too)
    # (changed on purpose 23 Dec 2026: Fiber P-M3 added)
    assert [d.dof.itemText(i) for i in range(d.dof.count())] == ["M3", "M2", "P", "V2", "V3", "T", "PMM", "FPM3"]
    d.add()  # a table hinge, its yield force from the member
    assert d.yield_member.isChecked() and not d.force_sf.isEnabled() and d.force_label.text() == "My" and \
        "member" in (d.force_sf.text() + d.force_sf.lineEdit().placeholderText())
    assert not d.b_brittle.isEnabled()
    # user-defined: brittle
    d.source.setCurrentIndex(d.source.findData("user"))
    d.b_brittle.setChecked(True)
    assert d.dgroup.isHidden() and not d.bgroup.isHidden()
    d.dof.setCurrentText("V2")
    d.bf_by_force.setChecked(True)
    d.bf_force.setValue(80.0)
    d.bf_lose.setChecked(True)
    p = d.props["H1"]
    assert (p.behavior, p.dof, p.max_force, p.lose_at_max, p.table) == ("brittle", "V2", 80.0, True, {})
    assert p.acceptance == (0.5, 0.8, 1.0)
    # ductile, an extra point between B and C, extrapolated after E, the negative side's SF
    d.add()
    d.source.setCurrentIndex(d.source.findData("user"))
    d.extra_bc.setChecked(True)
    q = d.props["H2"]
    assert q.point_labels == ["B", "BC", "C", "D", "E"] and len(q.points) == 5
    # (changed on purpose 23 Dec 2026, owner: as ETABS's Hinge Property Data - one table of both sides, E- ... A
    # ... E, the point names in its first column)
    assert d.tab_pos[1].rowCount() == 11 and d.tab_pos[1].item(7, 0).text() == "BC"
    assert d.tab_pos[1].item(3, 0).text() == "BC-" and d.tab_pos[1].item(5, 0).text() == "A"
    d.after_extra.setChecked(True)
    assert q.drop_after_e is False
    d.unsym.setChecked(True)
    d.force_sf_neg.setValue(0.5)
    assert q.force_sf_neg == 0.5 and q.points_neg is not None
    d.extra_bc.setChecked(False)
    assert q.point_labels is None and len(q.points) == 4
    # the list says the kind
    texts = [d.list.item(i).text() for i in range(d.list.count())]
    assert any("V2 · Brittle · User" in x for x in texts)
    # generated: a table hinge with the yield force from the member, on B0
    d.add()
    d.accept()
    m.frames["B0"].hinges = [FrameHingeAssignment("H3", 0.0), FrameHingeAssignment("H3", 1.0)]
    g = HG.GeneratedHingesDialog(m)
    assert g.table.rowCount() == 2 and g.table.item(0, 0).text() == "B0H1"
    # (22 Dec 2026) the yield force it is built with: in the read-only detail of the hinge picked (was column 5)
    lab = [g.detail.item(i, 0).text() for i in range(g.detail.rowCount())]
    k = next(i for i, x in enumerate(lab) if x.startswith("Yield force B"))
    assert float(g.detail.item(k, 1).text()) > 0
    # the whole thing analyses (B0 hinges with My from the bars)
    from structstudio import analyze
    m.add_load_pattern("Lx") if "Lx" not in m.load_patterns else None
    m.add_point_load("P6" if "P6" in m.points else list(m.points)[-1], "Lx", force=(1.0, 0, 0))
    m.add_nonlinear_static_case("PX", {"Lx": 1.0}, control="Displacement",
                                monitored_point="P6" if "P6" in m.points else list(m.points)[-1],
                                monitored_dof="UX", target_displacement=0.05, n_steps=10,
                                geometric_nonlinearity="None")
    res = analyze(m, ["PX"])
    assert any(h["Hinge"] == "H3" for h in res.hinge_results("PX"))


# ------------------------------------------------------------------ hinges on the model, hinge plot
def test_hinge_categories_and_marks_on_the_deformed_shape(app):
    """Hinges past B drawn on the deformed shape; elastic ones not drawn.  (Changed on purpose 21 Dec
    2026, QA H04: the view mixed state and range - B / IO / LS / CP by range between B and C, C / D /
    E by state past C - so B0-I showed yellow "C" while Hinge Results showed red ">CP".  Now one
    scheme at a time, from the colour table the tables share: by performance (the Range column)
    or by state (the State column).)"""
    from structstudio.app import hinge_colours as HC
    from structstudio.app import scene
    assert scene.hinge_category("A to B", "<IO", "performance") is None
    assert scene.hinge_category("A to B", "<IO", "state") is None
    assert [scene.hinge_category("B to C", p, "performance") for p in ("<IO", "IO to LS", "LS to CP", ">CP")] == \
        ["B to IO", "IO to LS", "LS to CP", ">CP"]
    # past C the range still decides in the performance scheme (B0-I of the QA: C to D and >CP -> >CP)
    assert scene.hinge_category("C to D", ">CP", "performance") == ">CP"
    assert [scene.hinge_category(s, "", "state") for s in ("B to C", "C to D", "D to E", ">E")] == \
        ["B to C", "C to D", "D to E", ">E"]
    assert scene.hinge_category("B to C", "", "performance") == "No IO/LS/CP"
    p = HingeProperty("HB", "M3", force_sf=100.0, behavior="brittle", max_force_ratio=0.8, lose_at_max=True,
                      acceptance=(0.5, 0.8, 1.0))
    m, top = _cant(p)
    res = _push(m, top, 0.2, n=20)
    marks, shown = scene.hinge_marks(m, res, "PUSH", scale=1.0, scheme="state")
    assert len(marks) == 1 and marks[0][0] == ">E" and len(shown) == 1
    marks_p, _ = scene.hinge_marks(m, res, "PUSH", scale=1.0, scheme="performance")
    assert marks_p[0][0] == ">CP"
    # near the base of the cantilever (the hinge at I), inside the member: 10 % of its length up
    # (at most 2.5 % of the model's size), on the deformed shape (the base does not move)
    import numpy as np
    assert marks[0][1][0] >= 0.0 and 0.0 < marks[0][1][2] <= 0.10 * L + 1e-9
    assert np.hypot(marks[0][1][0], marks[0][1][1]) < 0.2 * marks[0][1][2] + 1e-9
    acts = scene.build_hinge_state_actors(m, res, "PUSH", 1.0, scheme="state")
    import vtk
    texts = [a.GetInput() for a in acts if isinstance(a, vtk.vtkTextActor)]
    # (22 Dec 2026) State and Status named apart, the count said to be of hinges, the step of how many
    import re
    assert re.fullmatch(r"Hinge state \(B, C, D, E\): number of hinges, step (\d+) of \1", texts[0])
    assert texts[1:] == [">E   1"]
    # the legend at the top left, clear of the axes at the bottom left
    assert all(a.GetPosition()[1] > 0.5 for a in acts if isinstance(a, vtk.vtkTextActor))
    dots = [a for a in acts if isinstance(a, vtk.vtkActor) and not isinstance(a, vtk.vtkTextActor)]
    assert len(dots) == 1 and dots[0].GetProperty().GetColor() == pytest.approx(
        tuple(c / 255 for c in HC.rgb("state", ">E")))
    assert scene.build_hinge_state_actors(m, res, "PUSH", 1.0, scheme="off") == []
    # a linear case: nothing
    if "L" in res.case_names:
        assert scene.hinge_marks(m, res, "L", 1.0) == ([], [])
    # two hinges at one place: one dot, the more severe colour; the legend counts hinges (both)
    rows = [{"State": "B to C", "Performance": "<IO", "Element": 0, "End": "I"},
            {"State": "C to D", "Performance": ">CP", "Element": 0, "End": "I"}]
    marks2 = ([("B to IO", (0.0, 0.0, 0.0), rows[0]), (">CP", (0.0, 0.0, 0.0), rows[1])], rows)
    old = scene.hinge_marks
    try:
        scene.hinge_marks = lambda *a, **k: marks2
        acts = scene.build_hinge_state_actors(m, res, "PUSH", 1.0, scheme="performance")
    finally:
        scene.hinge_marks = old
    dots = [a for a in acts if isinstance(a, vtk.vtkActor) and not isinstance(a, vtk.vtkTextActor)]
    assert len(dots) == 1 and dots[0].GetProperty().GetColor() == pytest.approx(
        tuple(c / 255 for c in HC.rgb("performance", ">CP")))
    texts = [a.GetInput() for a in acts if isinstance(a, vtk.vtkTextActor)]
    assert texts[0].startswith("Hinge status (IO, LS, CP): number of hinges, step ")
    assert texts[1:] == [">CP   1", "B to IO   1", "2 yielded hinges at 1 place: one dot per place, the most severe"]


def test_hinge_results_window_plots_the_picked_hinge(app):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    p = HingeProperty("HP", "M3", points=[(0.0, 1.0), (0.5, 1.0)], force_sf=100.0, deformation_sf=1.0,
                      drop_after_e=False)
    m, top = _cant(p)
    doc = Document(m)
    doc.results = _push(m, top, 0.2, n=10)
    d = HG.HingeResultsDialog(doc)
    assert d.table.rowCount() == 1 and d.table.currentRow() == 0
    xs, ys, _c, _n = d.plot.series[0]
    assert len(xs) == 11 and xs[0] == 0.0
    assert max(abs(y) for y in ys) == pytest.approx(100.0, rel=1e-6)
    assert d.plot.marks[0][2] == "step 10"
    d.step.setValue(3)
    assert d.plot.marks[0][2] == "step 3"
