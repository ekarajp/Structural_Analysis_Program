"""Program QA of 11 Dec 2026: the cases of the report, each on its own fixture
(tests/data/qa20261211, the models of the report unchanged)."""
import csv
import math
import os
from pathlib import Path

import numpy as np
import pytest

from structstudio import analyze
from structstudio.model import Model

QA = Path(__file__).parents[1] / "data" / "qa20261211"


# ------------------------------------------------------------------ O01
@pytest.mark.parametrize("name", ["inputs", "variable-first-inputs"])
def test_envelope_reactions_keep_the_minimum_of_every_support(name, tmp_path):
    """O01.  An envelope whose first support has max = min: the table and the exports
    still carry the minimum of the other support, whatever the order of the supports."""
    from structstudio.app.panels import _all_columns, export_rows, table_in_display_units
    m = Model.from_json(str(QA / "outputs" / f"{name}.ssj.json"))
    res = analyze(m)
    env = next(n for n, c in m.load_combinations.items() if c.type == "Envelope")
    rows = res.joint_reactions(env)
    by = {r["Point"]: r for r in rows}
    cols = ["Point", "Story", "OutputCase", "FX", "FXMin", "FY", "FYMin", "FZ", "FZMin", "MX", "MXMin", "MY", "MYMin",
            "MZ", "MZMin"]
    assert all(list(r) == cols for r in rows)  # every row the same columns
    b2 = by["ฐาน ๒"]  # (model units kN, m)
    assert (b2["FZ"], b2["FZMin"]) == pytest.approx((10.0, -12.0))
    assert (b2["MY"], b2["MYMin"]) == pytest.approx((36.0, -30.0))
    assert (b2["FX"], b2["FXMin"], b2["FY"], b2["FYMin"], b2["MZ"], b2["MZMin"]) == pytest.approx((5, -6, 3, -2, 9, -6))
    b1 = by["ฐาน ๑"]  # max = min: the same value in both
    assert (b1["FZ"], b1["FZMin"], b1["MY"], b1["MYMin"]) == pytest.approx((4.0, 4.0, -12.0, -12.0))
    # as shown (forces in N by the file's display units) and as written to CSV / XLSX
    shown = table_in_display_units(m, "Joint reactions", rows)
    assert "FZMin [N]" in _all_columns(shown) and "MYMin [kN-m]" in _all_columns(shown)
    for ext in ("csv", "xlsx"):
        path = str(tmp_path / f"r.{ext}")
        export_rows(shown, path)
        if ext == "csv":
            with open(path, encoding="utf-8", newline="") as fh:
                got = {r["Point"]: r for r in csv.DictReader(fh)}
        else:
            from openpyxl import load_workbook
            ws = load_workbook(path, read_only=True).active
            vals = list(ws.values)
            got = {r[0]: dict(zip(vals[0], r)) for r in vals[1:]}
        assert float(got["ฐาน ๒"]["FZMin [N]"]) == pytest.approx(-12000.0)
        assert float(got["ฐาน ๒"]["MYMin [kN-m]"]) == pytest.approx(-30.0)
        assert float(got["ฐาน ๑"]["FZMin [N]"]) == pytest.approx(4000.0)
    # a plain case: no Min columns at all
    case = next(iter(m.load_cases))
    assert not any(k.endswith("Min") for r in res.joint_reactions(case) for k in r)


def test_table_columns_are_those_of_every_row():
    from structstudio.app.panels import _all_columns
    assert _all_columns([{"a": 1}, {"a": 2, "aMin": 0, "b": 3}]) == ["a", "aMin", "b"]
    assert _all_columns([]) == []


def test_shell_force_rows_have_the_same_columns_whatever_the_first_element():
    """O01 (the same fault in the shell forces table): the Min columns do not depend
    on whether the first element happens to have max = min."""
    from structstudio.results import Envelope, ShellForcesTable
    comps = ["F11", "M11"]
    mx = np.array([[[1.0, 2.0]], [[5.0, 6.0]]])  # 2 elements x 1 node x 2 components
    mn = np.array([[[1.0, 2.0]], [[-5.0, 3.0]]])  # element 0: max = min
    for order in ([0, 1], [1, 0]):
        el = np.array(order)
        t = ShellForcesTable("ENV", comps, Envelope(mx, mn), np.array([False, True]), el, np.zeros(2, int),
                             np.array([7, 8]), np.array(order) + 100, ["A"] * 2)
        assert t.columns(0) == t.columns(1) == ["Area", "Element", "Node", "Case", "F11", "F11Min", "M11", "M11Min"]
        r = {t.value(k, "Element"): t.row(k) for k in range(2)}
        assert (r[101]["F11"], r[101]["F11Min"], r[101]["M11Min"]) == (5.0, -5.0, 3.0)
        assert (r[100]["F11"], r[100]["F11Min"], r[100]["M11Min"]) == (1.0, 1.0, 2.0)
    one = ShellForcesTable("P", comps, Envelope(mx, mx), np.array([False, False]), np.array([0, 1]), np.zeros(2, int),
                           np.array([7, 8]), np.array([100, 101]), ["A"] * 2)
    assert one.columns(0) == ["Area", "Element", "Node", "Case", "F11", "M11"]


# ------------------------------------------------------------------ U03
SAP_005A = Path(__file__).parents[1] / "verification" / "data" / "sap2000" / "Example 1-005a.SAP2000.tables.txt"


@pytest.fixture(scope="module")
def app():
    from PySide6 import QtWidgets
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _window(app, model):
    from structstudio.app.document import Document
    from structstudio.app.mainwindow import MainWindow
    w = MainWindow(Document(model))
    w.doc.ask_unlock = lambda: True
    app.processEvents()  # (not shown: nothing here needs a drawn view)
    return w


def _close(app, w):
    w.doc.dirty = False
    w.views.finalize()
    w.close()
    w.deleteLater()
    app.processEvents()


def _settlement(model, case="1", joint="4"):
    res = analyze(model)
    uz = next(r for r in res.joint_displacements(case, [joint]))["Uz"]
    fz = next(r for r in res.joint_reactions(case) if r["Point"] == joint)["FZ"]
    return uz, fz


@pytest.mark.parametrize("choice, extra_force", [("(all patterns)", False), ("1", False), ("(all patterns)", True),
                                                 ("1", True)])
def test_delete_loads_takes_the_prescribed_displacement_too(app, tmp_path, monkeypatch, choice, extra_force):
    """U03.  Load > Delete Loads on Selection on a joint with an imported settlement
    (Joint 4, pattern 1, U3 = -0.5 in): the settlement goes with its pattern, alone or
    with an ordinary force; undo brings it back; saved, reopened and analysed it stays
    gone."""
    from PySide6 import QtWidgets
    from structstudio.io.importers import import_model
    from structstudio.model.objects import PointLoad
    m = import_model(str(SAP_005A)).model
    assert m.units.text.startswith("kip, in")
    assert [(g.pattern, tuple(g.translations)) for g in m.points["4"].ground_displacements] == [("1", (0.0, 0.0, -0.5))]
    assert _settlement(m) == pytest.approx((-0.5, -6.293402761), abs=1e-8)
    other = next(p for p in m.load_patterns if p != "1") if len(m.load_patterns) > 1 else None
    if extra_force:
        m.points["4"].loads.append(PointLoad(pattern="1", force=(1.0, 0.0, 0.0)))
    w = _window(app, m)
    try:
        asked = []
        monkeypatch.setattr(QtWidgets.QInputDialog, "getItem",
                            staticmethod(lambda *a, **k: (asked.append(list(a[3])) or (choice, True))))
        said = []
        w.state.status.connect(said.append)
        w.state.set_selection(points=["4"])
        w.menu_actions["load.delete"].trigger()
        app.processEvents()
        assert asked == [["(all patterns)", "1"]], said  # the settlement's pattern is offered
        mm = w.doc.model
        assert not mm.points["4"].ground_displacements and not mm.points["4"].loads
        assert _settlement(mm) == pytest.approx((0.0, 0.0), abs=1e-9)
        # saved, reopened, analysed
        path = str(tmp_path / "after.ssj.json")
        w.doc.save(path)
        back = Model.from_json(path)
        assert not back.points["4"].ground_displacements
        assert _settlement(back) == pytest.approx((0.0, 0.0), abs=1e-9)
        # undo / redo
        w.doc.undo()
        mm = w.doc.model
        assert len(mm.points["4"].ground_displacements) == 1 and len(mm.points["4"].loads) == int(extra_force)
        if not extra_force:
            assert _settlement(mm) == pytest.approx((-0.5, -6.293402761), abs=1e-8)
        w.doc.redo()
        assert not w.doc.model.points["4"].ground_displacements and not w.doc.model.points["4"].loads
    finally:
        _close(app, w)


def test_delete_loads_of_one_pattern_keeps_the_settlement_of_another(app, monkeypatch):
    """U03.  Only the chosen pattern goes: a settlement of another pattern stays."""
    from PySide6 import QtWidgets
    from structstudio.io.importers import import_model
    from structstudio.model.objects import PointLoad
    m = import_model(str(SAP_005A)).model
    m.add_load_pattern("OTHER", "Other") if "OTHER" not in m.load_patterns else None
    m.points["4"].loads.append(PointLoad(pattern="OTHER", force=(0.0, 0.0, -2.0)))
    w = _window(app, m)
    try:
        monkeypatch.setattr(QtWidgets.QInputDialog, "getItem", staticmethod(lambda *a, **k: ("OTHER", True)))
        w.state.set_selection(points=["4"])
        w.menu_actions["load.delete"].trigger()
        app.processEvents()
        p = w.doc.model.points["4"]
        assert not p.loads and [(g.pattern, g.translations[2]) for g in p.ground_displacements] == [("1", -0.5)]
    finally:
        _close(app, w)


# ------------------------------------------------------------------ A1
def test_undo_of_a_rebar_edit_keeps_the_results_and_the_lock():
    """Bars are design data: giving a beam bars after the analysis keeps the results,
    and so do undoing and redoing it - no question to unlock."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_beam_rebar import _bars, _model, _span
    from structstudio.app.document import Document
    from structstudio.model.beam_rebar import write_span
    from structstudio.model.column_rebar import ColumnRebar
    m = _model()
    m.add_load_pattern("D", "Dead", self_weight_multiplier=1.0)
    m.add_linear_static_case("D", {"D": 1.0})
    doc = Document(m)
    res = analyze(doc.model)
    doc.set_results(res)
    asked = []
    doc.ask_unlock = lambda: asked.append(1) or False
    doc.edit_design(lambda mm: write_span(mm, _span(mm, "B0"), _bars()))
    assert doc.model.frames["B0"].rebar is not None and doc.results is res and doc.locked
    col = next(n for n, f in doc.model.frames.items() if f.type == "Column")
    doc.edit_design(lambda mm: setattr(mm.frames[col], "rebar", ColumnRebar(bars_total=8)))
    for step, has_beam, has_col in ((doc.undo, True, False), (doc.undo, False, False), (doc.redo, True, False),
                                    (doc.redo, True, True)):
        step()
        assert (doc.model.frames["B0"].rebar is not None, doc.model.frames[col].rebar is not None) == (has_beam, has_col)
        assert doc.results is res and doc.locked and not asked
    # a change the analysis depends on is still asked about
    doc.ask_unlock = lambda: asked.append(1) or True
    doc.edit(lambda mm: setattr(mm.frames["B0"], "angle", 10.0))
    assert asked and doc.results is None
