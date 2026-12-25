"""Frame nonlinear hinges (20 Dec 2026, owner's ask): Auto hinges of DPT 1303-57 (Tables 7.3-1 and
7.3-2, read from the standard), the nonlinear cases made with them (QG = 1.1 (D + 0.25 L), pushes
by the fundamental mode), the windows - Define, Assign, Auto, Pushover Curve, Hinge Results."""
from __future__ import annotations

import math
import os
import sys

import pytest
from PySide6 import QtCore, QtWidgets

sys.path.insert(0, os.path.dirname(__file__))
from test_beam_rebar import _bars, _span  # noqa: E402
from test_rebar_qa import _model  # noqa: E402

from structstudio.design import hinges_dpt1303 as HD  # noqa: E402
from structstudio.model.beam_rebar import write_span  # noqa: E402
from structstudio.model.column_rebar import ColumnRebar  # noqa: E402
from structstudio.model.loads import LoadPattern  # noqa: E402


@pytest.fixture(scope="module")
def app():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _portal(dead=True):
    m = _model(xs=(0, 6), cols=(0, 6))
    m.materials["C28"].weight_density = 24.0
    for c in ("C0", "C6"):
        m.frames[c].rebar = ColumnRebar(long_material="SD40", tie_material="SR24", cover=0.04, bar_size="DB20",
                                        tie_size="RB9", bars_2=3, bars_3=3, tie_spacing=0.15)
    write_span(m, _span(m, "B0"), _bars(top_start=(3, "DB20"), top_end=(3, "DB20")))
    if dead:
        m.load_patterns["Dead"] = LoadPattern("Dead", "Dead", 1.0)
    return m


def _run(m):
    from structstudio.engine.solvers import Engine
    from structstudio.mesh.mesher import build_analysis_model
    from structstudio.results import Results
    am = build_analysis_model(m)
    eng = Engine(m, am)
    return Results(m, am, eng.run(), eng)


# ------------------------------------------------------------------------- the tables
def test_table_rows_as_printed():
    """Table 7.3-1 / 7.3-2 corners return their rows (primary: LS, CP of primary components)."""
    v, row = HD.beam_params(0.0, True, 0.25)
    assert v == (0.025, 0.05, 0.2, 0.010, 0.02, 0.025) and row.startswith("flexure")
    assert HD.beam_params(0.0, True, 0.25, primary=False)[0][4:] == (0.025, 0.05)
    assert HD.beam_params(0.6, False, 0.7)[0] == (0.005, 0.01, 0.2, 0.0015, 0.005, 0.005)
    assert HD.beam_params(0.0, True, 0.2, shear_controlled=True, s_over_d=0.4)[0] == (
        0.0030, 0.02, 0.2, 0.0015, 0.0020, 0.0030)
    assert HD.beam_params(0.0, True, 0.2, shear_controlled=True, s_over_d=0.6)[0][1] == 0.01
    # columns: flexure 0.1 / >= 0.006 (0.035 ...) and flexure-shear 0.1 / >= 0.006 / <= 0.25
    # (0.032 ...): the lower governs
    v, _ = HD.column_params(0.05, 0.01, 0.2)
    assert v == (0.032, 0.060, 0.2, 0.005, 0.024, 0.032)
    v, _ = HD.column_params(0.6, 0.006, 0.6, primary=False)
    assert v == (0.008, 0.008, 0.0, 0.003, 0.007, 0.008)
    v, row = HD.column_params(0.1, 0.006, 0.6, shear_controlled=True)
    assert v == (0.0, 0.060, 0.0, 0.0, 0.0, 0.0) and row.startswith("shear")
    # P / (Ag f'c) > 0.7, hoops not as the note asks: no plastic rotation
    v, row = HD.column_params(0.8, 0.01, 0.2)
    assert v == (0.0,) * 6 and "> 0.7" in row
    assert HD.column_params(0.8, 0.01, 0.2, hoops_ok=True)[0][0] > 0


def test_linear_between_rows():
    # (rho - rho')/rho_bal 0.25, C, v 0.25: between 0.025 and 0.02 -> a 0.0225, b 0.04
    v, _ = HD.beam_params(0.25, True, 0.25)
    assert v[0] == pytest.approx(0.0225) and v[1] == pytest.approx(0.04)
    # column flexure, P 0.35 (half way), rho 0.006: a (0.035 + 0.010) / 2 against flexure-shear
    # (0.032 + 0.010) / 2 at v <= 0.25: 0.021
    v, _ = HD.column_params(0.35, 0.006, 0.2)
    assert v[0] == pytest.approx(0.021)


def test_gravity_loads_and_balanced_ratio():
    m = _portal()
    m.load_patterns["L"] = LoadPattern("L", "Live", 0.0)
    m.load_patterns["W"] = LoadPattern("W", "Wind", 0.0)
    assert HD.gravity_case_loads(m) == {"Dead": pytest.approx(1.1), "L": pytest.approx(0.275)}
    # rho_bal for f'c 28, fy 400 MPa: 0.85 x 0.85 x 28 / 400 x 600 / 1000 = 0.030345
    assert HD.rho_balanced(28e6, 400e6) == pytest.approx(0.85 * 0.85 * 28 / 400 * 0.6, rel=1e-9)


def test_beam_moments_from_the_bars_by_hand():
    """3 DB20 top (942 mm2), 2 DB16 bottom (402 mm2), 300 x 600, f'c 28, fy 400."""
    m = _portal(dead=False)
    rep = HD.auto_hinges(m, ["B0"], HD.AutoOptions(), None)
    h = next(x for x in rep.hinges if x.name == "B0-M3-I")
    # hogging by hand: a = As fy / (0.85 f'c b) (the compression bars' share small - the solved
    # value within 3 % of the singly reinforced one)
    As = 3 * math.pi * 0.02 ** 2 / 4
    cov = 0.03 + 0.009 + 0.010
    d = 0.6 - cov
    a = As * 400e6 / (0.85 * 28e6 * 0.3)
    assert h.my_neg == pytest.approx(As * 400e6 * (d - a / 2), rel=0.03)
    assert h.my_pos < h.my_neg and h.params_neg != h.params or h.my_pos < h.my_neg
    assert "no gravity forces" in " ".join(h.notes)


def test_columns_and_skipped_frames():
    m = _portal(dead=False)
    m.frames["C6"].rebar = None
    rep = HD.auto_hinges(m, list(m.frames), HD.AutoOptions(), None)
    names = {h.name for h in rep.hinges}
    assert {"C0-M3-I", "C0-M3-J", "C0-M2-I", "C0-M2-J"} <= names and not any(n.startswith("C6") for n in names)
    assert any(f == "C6" and "column bars" in why for f, why in rep.skipped)


def test_apply_and_cases_and_a_push(app):
    m = _portal()
    grav = HD.gravity_forces(m, HD.gravity_case_loads(m))
    rep = HD.auto_hinges(m, list(m.frames), HD.AutoOptions(), grav)
    HD.apply(m, rep, HD.AutoOptions())
    p = m.hinge_properties["B0-M3-I"]
    assert p.generated.startswith("Auto (DPT 1303-57)") and p.points_neg is not None
    assert [x.property for x in m.frames["B0"].hinges] == ["B0-M3-I", "B0-M3-J"]
    assert [x.relative_distance for x in m.frames["B0"].hinges] == [0.0, 1.0]
    made = HD.setup_cases(m, HD.CaseOptions(directions=("+X", "-X"), n_steps=40))
    assert made == ["Modal", "NLGRAV", "PUSH+X", "PUSH-X"]
    c = m.load_cases["PUSH+X"]
    assert c.initial_case == "NLGRAV" and c.mode_loads == [("Modal", 0, 1.0)] and c.control == "Displacement"
    assert c.monitored_point in ("P0", "P6") and c.target_displacement == pytest.approx(0.04 * 3.0)
    assert m.load_cases["NLGRAV"].loads == {"Dead": pytest.approx(1.1)}
    R = _run(m)
    up, dn = R.pushover_curve("PUSH+X"), R.pushover_curve("PUSH-X")
    # a symmetric portal: the same peak both ways; hinges yield
    vmax = max(r["BaseForce"] for r in up)
    assert vmax > 50 and max(-r["BaseForce"] for r in dn) == pytest.approx(vmax, rel=0.02)
    hs = R.hinge_results("PUSH+X")
    assert any(h["State"] != "A to B" for h in hs)
    # re-applying replaces (no doubled hinges); the old auto properties go
    HD.apply(m, rep, HD.AutoOptions())
    assert len(m.frames["B0"].hinges) == 2


def test_mode_zero_is_the_fundamental_mode_in_the_push_direction():
    m = _portal()
    from structstudio.model.nonlinear import NonlinearStaticCase
    m.load_cases.clear()
    from structstudio.model.loads import ModalCase
    m.load_cases["Modal"] = ModalCase("Modal", max_modes=6)
    R0 = _run(m)
    md = R0.cases["Modal"].modal
    k = int(max(range(md.n_modes), key=lambda i: md.mass_ratios[i, 0])) + 1
    sgn = 1.0 if md.participation[k - 1, 0] > 0 else -1.0
    for name, mode, sc in (("A", 0, 1.0), ("B", k, sgn)):
        m.load_cases[name] = NonlinearStaticCase(name, {}, mode_loads=[("Modal", mode, sc)], control="Displacement",
                                                 monitored_point="P6", monitored_dof="UX", target_displacement=0.01,
                                                 n_steps=4)
    R = _run(m)
    a, b = R.pushover_curve("A"), R.pushover_curve("B")
    assert a[-1]["BaseForce"] == pytest.approx(b[-1]["BaseForce"], rel=1e-6)
    assert a[-1]["BaseForce"] > 0  # (pushing +X: the shear the positive way)


def test_negative_side_has_its_own_states():
    from structstudio.engine.nonlinear.elements import FrameHinge
    from structstudio.engine.nonlinear.materials import Elastic
    h = FrameHinge("M3", "I", Elastic(1.0), acceptance=(0.01, 0.02, 0.03), yield_deformation=0.001,
                   backbone_points=[(0.001, 1), (0.03, 1), (0.03, 0.2), (0.05, 0.2)],
                   acceptance_neg=(0.002, 0.004, 0.006), yield_deformation_neg=0.002,
                   backbone_points_neg=[(0.002, 2), (0.01, 2), (0.01, 0.4), (0.02, 0.4)])
    assert h.performance(0.008) == "<IO" and h.performance(-0.009) == ">CP" and h.performance(-0.005) == "IO to LS"
    assert h.state_label(0.02) == "B to C" and h.state_label(-0.02) == "D to E"


# ------------------------------------------------------------------------- the windows
def test_windows(app, monkeypatch):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    doc = Document(_portal())
    shown = []
    monkeypatch.setattr(HG.AutoReportDialog, "exec", lambda self: shown.append(self.table.rowCount()) or 0)
    d = HG.AutoHingesDialog(doc)
    assert d.which.currentData() == "all"
    # (22 Dec 2026, changed on purpose - owner: the window opens on ASCE 41-17; DPT 1303-57 is under test here)
    d.standard.setCurrentIndex(d.standard.findData("DPT 1303-57"))
    # (... and on P-M2-M3 columns; the two hinges of each axis are under test here)
    d.tabs.dofs.setCurrentIndex(d.tabs.dofs.findData("M2+M3"))
    d.dirs["+Y"].setChecked(False)
    d.dirs["-Y"].setChecked(False)
    d.accept()
    assert shown == [10] and "PUSH+X" in doc.model.load_cases and "PUSH+Y" not in doc.model.load_cases
    assert len(doc.model.hinge_properties) == 10
    # define: typed hinge, its plot; deleting one in use refused
    dd = HG.HingePropertiesDialog(doc)
    dd.add()
    assert dd.current == "H1" and dd.props["H1"].generated == ""
    n = len(dd.plot.series)
    assert n >= 1 and len(dd.plot.marks) == 3
    dd.list.setCurrentRow(0)
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", lambda *a, **k: None)
    dd.delete()
    assert "B0-M3-I" in dd.props
    dd.accept()
    assert "H1" in doc.model.hinge_properties
    # assign (owner, 20 Dec 2026: simpler): the list shows the frame's hinges; Remove one, OK
    a = HG.AssignHingesDialog(doc, ["B0"])
    assert a.list.topLevelItemCount() == 2 and a.list.topLevelItem(0).text(0) == "Start (I)"
    assert not a.replace.isVisible() and a.replace.isChecked()
    a.list.setCurrentItem(a.list.topLevelItem(1))
    a.remove()
    a.accept()
    assert [(h.property, h.relative_distance) for h in doc.model.frames["B0"].hinges] == [("B0-M3-I", 0.0)]
    # no Auto in Define: it makes properties only (22 Dec 2026, changed on purpose - owner: Define makes, Assign
    # assigns; Assign's list now has Auto as ETABS's does, before it was only Assign > Frame > Auto Hinges)
    assert not any("auto" in n.lower() for n in vars(HG.HingePropertiesDialog)) and hasattr(HG.AssignHingesDialog, "add_auto")
    # results windows
    doc.results = _run(doc.model)
    pc = HG.PushoverCurveDialog(doc)
    assert [pc.case.itemText(i) for i in range(pc.case.count())] == ["PUSH+X", "PUSH-X"]
    assert pc.table.rowCount() == len(pc.rows) > 2
    hr = HG.HingeResultsDialog(doc)
    assert hr.case.currentText() == "PUSH+X" and hr.table.rowCount() == 9
    hr.only.setChecked(True)
    assert hr.table.rowCount() <= 9


def test_menus_define_holds_assign_puts(app):
    """(Owner's choice, 2026-12-20) Define > Nonlinear Hinges > Frame Hinges / Wall Hinges (planned)
    - not under Section Properties; Assign > Frame > Hinges and Auto Hinges (DPT 1303-57)."""
    from structstudio.app import menus as M
    define = dict((x[0], x[1]) for x in dict(M.ETABS_MENUS)["&Define"] if isinstance(x, tuple))
    assert [c for _, c in define["Nonlinear Hinges"]] == ["define.hinges", "define.wall_hinges"]
    assert all(x[1] != "define.hinges" for x in define["Section Properties"] if isinstance(x, tuple))
    assign = dict((x[0], x[1]) for x in dict(M.ETABS_MENUS)["&Assign"] if isinstance(x, tuple))
    cmds = [x[1] for x in assign["Frame"] if isinstance(x, tuple)]
    assert cmds.index("assign.auto_hinges") == cmds.index("assign.hinges") + 1


def test_assign_window_add_where(app, monkeypatch):
    """Property + Where (both ends / start / end / at x L) + Add; frames with different hinges:
    the list is added unless Replace is ticked; no properties: Add off and a note says so."""
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    from structstudio.model.nonlinear import FrameHingeAssignment, HingeProperty
    m = _portal(dead=False)
    doc = Document(m)
    a = HG.AssignHingesDialog(doc, ["B0", "C0"])
    # (22 Dec 2026, changed on purpose - owner: as ETABS, Auto is one of the properties to add, so Add is on)
    assert a.add_btn.isEnabled() and a.prop.count() == 1 and a.prop.currentData() == "auto" and not a.empty.isHidden()
    a.reject()
    m.hinge_properties["H1"] = HingeProperty("H1")
    m.hinge_properties["H2"] = HingeProperty("H2", "V2")  # (24 Dec 2026, on purpose: two M3 at one place are refused here now, not at the run)
    m.frames["C0"].hinges = [FrameHingeAssignment("H2", 0.0)]
    a = HG.AssignHingesDialog(doc, ["B0", "C0"])
    assert a.add_btn.isEnabled() and a.list.topLevelItemCount() == 0 and not a.replace.isChecked()
    a.prop.setCurrentText("H1")
    a.add()  # both ends
    a.where.button(3).setChecked(True)
    assert a.at.isEnabled()
    a.at.setValue(0.25)
    a.add()
    a.add()  # (the same again: not doubled)
    assert [x.relative_distance for x in a.items] == [0.0, 0.25, 1.0]
    # (22 Dec 2026) "At" is along the clear length (as ETABS's Relative to clear length): said so
    assert [a.list.topLevelItem(i).text(0) for i in range(3)] == ["Start (I)", "0.25 clear L", "End (J)"]
    a.accept()
    assert [(h.property, h.relative_distance) for h in m.frames["B0"].hinges] == [("H1", 0.0), ("H1", 0.25), ("H1", 1.0)]
    assert [(h.property, h.relative_distance) for h in m.frames["C0"].hinges] == [
        ("H2", 0.0), ("H1", 0.0), ("H1", 0.25), ("H1", 1.0)]
    assert HG.where_text(0.5) == "0.50 L"


def test_table_values_from_define():
    """(Owner, 20 Dec 2026) a hinge from the standard's table: the row's values, the backbone in My."""
    vals, row = HD.table_values({"rho_ratio": 0.25})
    assert vals[:2] == pytest.approx((0.0225, 0.04)) and "Table 7.3-1" in row
    assert HD.table_points(vals) == [(0.0, 1.0), (0.0225, 1.0), (0.0225, 0.2), (0.04, 0.2)]
    v, row = HD.table_values({"member": "column", "p_ratio": 0.05, "rho_t": 0.01, "v_index": 0.2})
    assert v == (0.032, 0.060, 0.2, 0.005, 0.024, 0.032) and "Table 7.3-2" in row
    v, _ = HD.table_values({"member": "beam", "mode": "shear", "s_close": False, "primary": False})
    assert v == HD.beam_params(0, True, 0, False, True, 0.6)[0]
    with pytest.raises(ValueError):
        HD.table_values({"standard": "not read"})


def test_define_window_table_source(app, tmp_path):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    from structstudio.model.model import Model
    m = _portal(dead=False)
    doc = Document(m)
    d = HG.HingePropertiesDialog(doc)
    d.add()  # (from the table by default)
    assert d.source.currentData() == HD.SOURCE and not d.tgroup.isHidden()
    assert d.force_label.text().startswith("My") and not d.def_sf.isEnabled()
    d.force_sf.setValue(150.0)
    d.t_rho.setValue(0.25)
    p = d.props["H1"]
    assert p.points[1][0] == pytest.approx(0.0225) and p.acceptance == pytest.approx((0.0075, 0.015, 0.0225))
    assert d.t_rho_t.isHidden() and not d.t_rho.isHidden()
    d.t_member.setCurrentIndex(d.t_member.findData("column"))
    assert not d.t_rho_t.isHidden() and d.t_rho.isHidden() and "Table 7.3-2" in d.source.toolTip()
    # (25 Dec 2026, changed on purpose - Codex P2-01: the backbone is the row's, and C, D, E can be typed over; B, and what follows
    # from another point, not)
    typed = {(d.pts.item(r, 0).text(), c) for r in range(d.pts.rowCount()) for c in (1, 2)
             if d.pts.item(r, c).flags() & QtCore.Qt.ItemIsEditable}
    assert typed == {("C", 1), ("C", 2), ("D", 1), ("E", 2)}
    # user-defined again: typed
    d.source.setCurrentIndex(d.source.findData("user"))
    assert d.tgroup.isHidden() and d.props["H1"].table == {}
    assert d.tab_pos[1].editTriggers() != QtWidgets.QAbstractItemView.NoEditTriggers
    d.source.setCurrentIndex(d.source.findData(HD.SOURCE))
    d.accept()
    hp = doc.model.hinge_properties["H1"]
    assert hp.table["member"] == "column" and hp.force_sf == pytest.approx(150.0)
    # kept through a save and reopen
    m2 = Model.from_json(doc.model.to_json())
    assert m2.hinge_properties["H1"].table == hp.table
    # an Auto hinge shows its source as Auto, not a table
    grav = HD.gravity_forces(_portal(), HD.gravity_case_loads(_portal()))
    m3 = _portal()
    HD.apply(m3, HD.auto_hinges(m3, ["B0"], HD.AutoOptions(), grav), HD.AutoOptions())
    d3 = HG.HingePropertiesDialog(Document(m3))
    assert d3.source.currentData() == "auto" and d3.tgroup.isHidden()
    d3.reject()
