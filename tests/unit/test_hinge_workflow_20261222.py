"""22 Dec 2026 - the hinge workflow after Codex's check of ETABS Ultimate 21.1.0 (report
Codex-ETABS-Hinge-UI, "ผลตรวจต่อด้วยโมเดลสังเคราะห์และ Pushover"):

* Assign on several frames at once, the place relative to the clear length or as a distance from
  the I- / J-end offset face, and a Check of every hinge each frame gets (generated name, place
  from the I joint with its unit) before OK;
* the generated hinges traced to their frame, end, DOF and property, the curve, scale factors and
  IO / LS / CP they are built with, read only;
* State (part of the curve) and Status (acceptance) apart in the table, the graph, the legend;
  the case and step of the table, the graph and the model window one; the rows filtered by frame,
  hinge and step; the counts of hinges and of places;
* Enter in the fields does not press OK; Tab goes through the windows in reading order.

A synthetic model: two bays (beams B0 and B6, 6 m, columns 40 x 40 cm, so the beams' end offsets
are 0.2 m by the automatic rule), user M3 hinges My = 150 kN m on the beams, pushed through yield
and IO.  The places expected are worked out by hand from the geometry, not from the code tested."""
from __future__ import annotations

import os
import sys

import pytest
from PySide6 import QtCore, QtWidgets
from PySide6.QtTest import QTest

sys.path.insert(0, os.path.dirname(__file__))
from test_rebar_qa import _model  # noqa: E402

from structstudio.model.nonlinear import FrameHingeAssignment, HingeProperty  # noqa: E402

MY = 150.0  # kN m
IO, LS, CP = 0.005, 0.010, 0.015  # rad (plastic)
L, OFF = 6.0, 0.2  # beam length and its end offsets (half the 0.4 m column) - by hand


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    a = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from structstudio.app import enter_guard
    enter_guard.install(a)
    return a


def _frame():
    from structstudio.model.loads import LoadPattern
    m = _model(xs=(0, 6, 12), cols=(0, 6, 12))
    m.hinge_properties["HB"] = HingeProperty("HB", "M3", points=[(0.0, 1.0), (0.02, 1.1), (0.02, 0.2), (0.03, 0.2)],
                                             force_sf=MY, deformation_sf=1.0, acceptance=(IO, LS, CP),
                                             drop_after_e=False)
    m.load_patterns["L"] = LoadPattern("L", "Other", 0.0)
    return m


def _doc(m):
    from structstudio.app.document import Document
    return Document(m)


def _assign_two_rows(app, doc, frames=("B0", "B6")):
    """One Assign on both beams: At relative 0, At 0 from the J-end offset - as Codex's ETABS run."""
    from structstudio.app import hinge_dialogs as HG
    a = HG.AssignHingesDialog(doc, list(frames))
    a.prop.setCurrentText("HB")
    a.where.button(3).setChecked(True)
    a.loc.setCurrentIndex(0)
    a.at.setValue(0.0)
    a.add()
    a.loc.setCurrentIndex(2)  # Distance from J-end offset
    a.at.setValue(0.0)
    a.add()
    return a


@pytest.fixture(scope="module")
def pushed(app):
    from structstudio import analyze
    m = _frame()
    doc = _doc(m)
    a = _assign_two_rows(app, doc)
    a.accept()
    m.add_point_load("P0", "L", force=(1.0, 0, 0))
    m.add_nonlinear_static_case("PUSH", {"L": 1.0}, control="Displacement", monitored_point="P0",
                                monitored_dof="UX", target_displacement=0.08, n_steps=24,
                                geometric_nonlinearity="None")
    doc.results = analyze(m, ["PUSH"])
    return doc


# ---------------------------------------------------------------- assign
def test_one_assign_gives_four_hinges_named_and_placed(app):
    m = _frame()
    doc = _doc(m)
    a = _assign_two_rows(app, doc)
    # before OK: the check lists every hinge each frame gets, with its place and unit
    assert a.check.rowCount() == 4 and "After OK: 4 hinge(s) on 2 frame(s)" in a.count.text()
    heads = [a.check.horizontalHeaderItem(i).text() for i in range(a.check.columnCount())]
    assert heads[:4] == ["Frame", "Name", "Property", "Given"] and heads[5] == "From I (m)"
    got = [(a.check.item(i, 0).text(), a.check.item(i, 1).text(), a.check.item(i, 3).text(),
            float(a.check.item(i, 5).text()), float(a.check.item(i, 6).text())) for i in range(4)]
    Lc = L - 2 * OFF
    assert got == [("B0", "B0H1", "Start (I)", pytest.approx(OFF), pytest.approx(Lc)),
                   ("B0", "B0H2", "0 m from J", pytest.approx(L - OFF), pytest.approx(Lc)),
                   ("B6", "B6H1", "Start (I)", pytest.approx(OFF), pytest.approx(Lc)),
                   ("B6", "B6H2", "0 m from J", pytest.approx(L - OFF), pytest.approx(Lc))]
    a.accept()
    for b in ("B0", "B6"):
        hs = m.frames[b].hinges
        assert [(h.property, h.location, h.distance) for h in hs] == [("HB", "relative", 0.0), ("HB", "from_j", 0.0)]
        assert hs[1].relative_distance == pytest.approx(1.0)  # the place it gave, kept
    assert "C0" not in {f for f, fr in m.frames.items() if fr.hinges}


def test_distance_from_an_end_and_beyond_the_clear_length(app, monkeypatch):
    from structstudio.app import hinge_dialogs as HG
    m = _frame()
    doc = _doc(m)
    a = HG.AssignHingesDialog(doc, ["B0"])
    a.prop.setCurrentText("HB")
    a.where.button(3).setChecked(True)
    a.loc.setCurrentIndex(2)
    assert a.at.suffix() == " m" and a.loc.isEnabled() and a.at.isEnabled()
    a.at.setValue(0.5)
    a.add()
    rd = 1.0 - 0.5 / (L - 2 * OFF)
    assert float(a.check.item(0, 4).text()) == pytest.approx(rd, abs=1e-3)
    assert float(a.check.item(0, 5).text()) == pytest.approx(L - OFF - 0.5, rel=1e-4)
    # 9 m from I on a 5.6 m clear length: red, and OK refuses it
    a.clear()
    a.loc.setCurrentIndex(1)
    a.at.setValue(9.0)
    a.add()
    assert "beyond the clear length" in a.count.text()
    said = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *x, **k: said.append(x[2]))
    a.accept()
    assert said and "B0H1" in said[0] and m.frames["B0"].hinges == [] and a.tabs.currentIndex() == 1


def test_place_rule_of_the_analysis_and_frame_flip():
    """The analysis has a hinge where it is (22 Dec 2026, changed on purpose - Codex P0-01; before: at the nearest element
    end, with a warning); reversing a frame keeps the hinge at the same face."""
    from structstudio.engine.nonlinear.hinge_place import targets
    from structstudio.mesh.mesher import build_analysis_model
    from structstudio.model.frame_ops import reverse_frame
    m = _frame()
    m.frames["B0"].hinges = [FrameHingeAssignment("HB", 0.0, "from_i", 0.0),
                             FrameHingeAssignment("HB", 0.0, "from_j", 1.0)]
    am = build_analysis_model(m)
    t = targets(m, am, "B0")
    assert [x["name"] for x in t] == ["B0H1", "B0H2"]
    assert t[0]["x"] == pytest.approx(OFF) and t[0]["end"] == "I" and not t[0]["moved"]
    assert t[1]["x"] == pytest.approx(L - OFF - 1.0) and not t[1]["moved"]
    assert t[1]["at"] == pytest.approx(L - OFF - 1.0) and len(am.object_to_frames["B0"]) == 2
    reverse_frame(m.frames["B0"], L)
    assert [h.location for h in m.frames["B0"].hinges] == ["from_j", "from_i"]


def test_location_saved_and_converted(tmp_path):
    from structstudio.model.model import Model
    m = _frame()
    m.frames["B0"].hinges = [FrameHingeAssignment("HB", 0.9, "from_j", 0.5)]
    back = Model.from_json(m.to_json())
    h = back.frames["B0"].hinges[0]
    assert (h.property, h.location, h.distance, h.relative_distance) == ("HB", "from_j", 0.5, 0.9)
    mm = m.convert_units("kN mm")
    assert mm.frames["B0"].hinges[0].distance == pytest.approx(500.0)


# ---------------------------------------------------------------- results
def test_results_carry_the_generated_names_and_places(pushed):
    res = pushed.results
    rows = res.hinge_results("PUSH", -1)
    got = sorted((r["Name"], r["Frame"], r["End"], round(r["Distance"], 6)) for r in rows)
    assert got == [("B0H1", "B0", "I", OFF), ("B0H2", "B0", "J", L - OFF),
                   ("B6H1", "B6", "I", OFF), ("B6H2", "B6", "J", L - OFF)]


def _crossing(res, name):
    """(first step past B, first step past IO) of hinge ``name`` - 1-based."""
    n = len(res.cases["PUSH"].history["steps"])
    yb = io = None
    for s in range(n):
        r = next(x for x in res.hinge_results("PUSH", s) if x["Name"] == name)
        if yb is None and r["State"] != "A to B":
            yb = s + 1
        if io is None and r["Performance"] not in ("", "<IO"):
            io = s + 1
    return yb, io, n


def test_the_push_crosses_yield_then_io(pushed):
    res = pushed.results
    yb, io, n = _crossing(res, "B0H1")
    assert yb is not None and io is not None and 1 < yb < io <= n
    r = next(x for x in res.hinge_results("PUSH", io - 1) if x["Name"] == "B0H1")
    assert abs(r["PlasticDeformation"]) >= IO - 1e-9  # Status IO to LS at |plastic| >= IO, by hand
    r0 = next(x for x in res.hinge_results("PUSH", io - 2) if x["Name"] == "B0H1")
    assert abs(r0["PlasticDeformation"]) < IO


def test_table_graph_and_view_of_one_case_and_step(app, pushed):
    from structstudio.app import hinge_colours as HC
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app import scene
    res = pushed.results
    yb, io, n = _crossing(res, "B0H1")
    seen = []
    d = HG.HingeResultsDialog(pushed, on_view=seen.append)
    assert d.same.isChecked() and d.step.value() == n and d.of.text() == f"of {n}"
    d.step.setValue(io)
    assert seen[-1] == "PUSH" and scene.DISPLAY["nl_step"]["PUSH"] == io - 1
    d.colours.setCurrentIndex(1)  # State
    assert scene.DISPLAY["hinges"] == "state"
    # the model window's marks at that step = the table's rows at that step
    marks, shown = scene.hinge_marks(pushed.model, res, "PUSH", 1.0, scheme="state")
    cols = [d.table.horizontalHeaderItem(i).text() for i in range(d.table.columnCount())]
    ist, ips, iname = cols.index("State"), cols.index("Status"), cols.index("Name")
    table = {d.table.item(i, iname).text(): (d.table.item(i, ist).text(), d.table.item(i, ips).text())
             for i in range(d.table.rowCount())}
    assert {r["Name"]: (r["State"], r["Performance"]) for r in shown} == table
    assert table["B0H1"][1] == "IO to LS"
    # the graph: the picked hinge, its mark at that step, coloured by the State picked
    i = next(i for i in range(d.table.rowCount()) if d.table.item(i, iname).text() == "B0H1")
    d.table.selectRow(i)
    x, y, label, col = d.plot.marks[0]
    r = next(x for x in res.hinge_results("PUSH", io - 1) if x["Name"] == "B0H1")
    assert label == f"step {io}" and x == pytest.approx(r["Deformation"])
    assert col.getRgb()[:3] == HC.rgb_of_value("state", r["State"])
    assert f"PUSH step {io}: State {r['State']}, Status IO to LS" in d.plot.title
    # Status colours again
    d.colours.setCurrentIndex(0)
    assert scene.DISPLAY["hinges"] == "performance" and d.plot.marks[0][3].getRgb()[:3] == HC.rgb_of_value(
        "performance", "IO to LS")
    assert f"step {io} of {n}" in d.summary.text() and "4 hinges" in d.summary.text()


def test_all_steps_and_filters(app, pushed):
    from structstudio.app import hinge_dialogs as HG
    d = HG.HingeResultsDialog(pushed)
    n = d.n_steps()
    d.scope.setCurrentIndex(1)  # All steps
    assert d.table.rowCount() == 4 * n
    cols = [d.table.horizontalHeaderItem(i).text() for i in range(d.table.columnCount())]
    assert cols[0] == "Step" and "From I (m)" in cols and "Moment (kN-m)" in cols
    d.frame_f.setCurrentIndex(d.frame_f.findData("B6"))
    assert d.table.rowCount() == 2 * n and {d.rows[i]["Frame"] for i in range(len(d.rows))} == {"B6"}
    d.hinge_f.setCurrentIndex(d.hinge_f.findData("B6H2"))
    assert d.table.rowCount() == n and [r["Step"] for r in d.rows] == list(range(1, n + 1))
    # the row of the step shown is the one picked; moving the step moves the mark, not the rows
    assert d.rows[d.table.currentRow()]["Step"] == d.step.value()
    d.step.setValue(3)
    assert d.table.rowCount() == n and d.plot.marks[0][2] == "step 3"
    d.scope.setCurrentIndex(0)
    assert d.table.rowCount() == 1


# ---------------------------------------------------------------- generated
def test_generated_hinges_traced_and_read_only(app, pushed):
    from structstudio.app import hinge_dialogs as HG
    g = HG.GeneratedHingesDialog(pushed.model, doc=pushed)
    assert "read only" in g.windowTitle()
    names = [g.table.item(i, 0).text() for i in range(g.table.rowCount())]
    assert names == ["B0H1", "B0H2", "B6H1", "B6H2"]
    heads = [g.table.horizontalHeaderItem(i).text() for i in range(g.table.columnCount())]
    row = {h: g.table.item(1, k).text() for k, h in enumerate(heads)}
    assert (row["Frame"], row["End"], row["Type"], row["Property"], row["Given"]) == ("B0", "J", "M3", "HB", "0 m from J")
    assert float(row["From I (m)"]) == pytest.approx(L - OFF)
    assert not (g.table.editTriggers() or g.detail.editTriggers())
    g.table.selectRow(0)
    det = {g.detail.item(i, 0).text(): g.detail.item(i, 1).text() for i in range(g.detail.rowCount())}
    assert float(det["Force SF (kN-m)"]) == pytest.approx(MY)
    assert float(det["Yield force B (kN-m)"]) == pytest.approx(MY)
    assert float(det["IO plastic (rad)"]) == pytest.approx(IO) and float(det["CP / SF"]) == pytest.approx(CP)
    # (22 Dec 2026, changed on purpose - owner: said once, in the title)
    assert g.note.text() == ""


# ---------------------------------------------------------------- keyboard
def _enter(w):
    w.setFocus()
    QTest.keyClick(w, QtCore.Qt.Key_Return)


def test_enter_in_the_fields_does_not_press_ok(app):
    from structstudio.app import hinge_dialogs as HG
    m = _frame()
    doc = _doc(m)
    a = _assign_two_rows(app, doc)
    a.show()
    a.activateWindow()
    for w in (a.at, a.loc, a.prop, a.list, a.check):
        _enter(w)
        app.processEvents()
        assert a.isVisible() and a.result() == 0
    assert all(not fr.hinges for fr in m.frames.values())  # nothing reached the model
    for b in (a.add_btn, a.define_btn, *a.remove_btns):
        assert not b.autoDefault()
    a.close()


def test_enter_in_the_results_and_generated_windows(app, pushed):
    from structstudio.app import hinge_dialogs as HG
    d = HG.HingeResultsDialog(pushed)
    d.show()
    for w in (d.step, d.case, d.frame_f, d.table):
        _enter(w)
        app.processEvents()
        assert d.isVisible()
    assert not d.check_btn.autoDefault()
    d.close()
    g = HG.GeneratedHingesDialog(pushed.model, doc=pushed)
    g.show()
    _enter(g.table)
    app.processEvents()
    assert g.isVisible()
    g.close()


def _tab_walk(app, d, start, n):
    d.show()
    d.activateWindow()
    start.setFocus()
    app.processEvents()
    out = [QtWidgets.QApplication.focusWidget()]
    for _ in range(n):
        QTest.keyClick(QtWidgets.QApplication.focusWidget() or d, QtCore.Qt.Key_Tab)
        app.processEvents()
        out.append(QtWidgets.QApplication.focusWidget())
    return out


def test_tab_goes_in_reading_order(app):
    m = _frame()
    doc = _doc(m)
    a = _assign_two_rows(app, doc)  # (At picked: the place fields are on)
    seen = _tab_walk(app, a, a.prop, 20)
    want = [a.prop, a.define_btn, a.loc, a.at, a.add_btn, a.remove_btns[0]]
    pos = [seen.index(w) for w in want]
    assert pos == sorted(pos), [type(w).__name__ for w in seen]
    a.close()
