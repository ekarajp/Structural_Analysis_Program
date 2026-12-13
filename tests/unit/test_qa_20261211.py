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


# ------------------------------------------------- column bars (D01 - D08, P01 - P03)
def _col(size="DB20", **kw):
    from structstudio.model.column_rebar import ColumnRebar
    return ColumnRebar(**{**dict(long_material="SD40", tie_material="SR24", cover=0.04, bar_size=size, tie_size="RB9",
                                 bars_2=3, bars_3=3, bars_total=8, tie_spacing=0.10, tie_spacing_end=0.075,
                                 tie_legs_2=3, tie_legs_3=3), **kw})


def _load(folder, name):
    return Model.from_json(str(QA / folder / f"{name}.ssj.json"))


def _z_ends(model, frames):
    from structstudio.app.rebar_3d import model_bars
    b = model_bars(model, frames)
    return b, {n: [(float(p[:, 2].min()), float(p[:, 2].max())) for p, _d, o, _s in b.long if o == n] for n in frames}


@pytest.mark.parametrize("fy, spacing, limit", [(420, 0.12, None), (420, 0.13, 120), (550, 0.10, None), (550, 0.11, 100),
                                                (550, 0.13, 100)])
def test_ties_beyond_lo_by_the_grade_of_the_bars(fy, spacing, limit):
    """D01.  ACI 318M-19 18.7.5.5: beyond lo the ties are no farther apart than 150 mm,
    6 db of the smallest Grade 420 longitudinal bar, 5 db of the smallest Grade 550 one -
    DB20: 120 mm and 100 mm.  At the limit: no warning; above it: the limit said."""
    from structstudio.model.properties import Material
    from structstudio.model.seismic import column_limits, column_seismic_problems
    m = _load("design", "seismic-grade550-ties-110")
    assert m.design.concrete_frame.seismic and m.design.concrete_frame.seismic_frame == "special"
    m.materials["Grade"] = Material("Grade", type="Rebar", E=200e6, fy=fy * 1000.0, fu=fy * 1200.0)
    m.frames["C0"].rebar = _col(long_material="Grade", tie_spacing=spacing)
    r = m.frames["C0"].rebar
    assert column_limits(m, "C0", r)[1] == (pytest.approx((5 if fy > 420 else 6) * 0.020), "ACI 318-19 18.7.5.5")
    said = [p for p in column_seismic_problems(m, "C0", r) if "beyond lo" in p]
    if limit is None:
        assert not said
    else:
        assert said == [f"ties @{spacing * 1000:.0f} > {limit} mm beyond lo (ACI 318-19 18.7.5.5)"]


def test_the_fixture_of_grade_550_at_110_mm_warns_in_check_model_and_the_window(app):
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    from structstudio.app.document import Document
    from structstudio.model.checks import geometry_issues
    m = _load("design", "seismic-grade550-ties-110")
    assert any(i.code == "REBAR_SEISMIC_SPACING" and "ties @110 > 100 mm beyond lo" in i.message for i in geometry_issues(m))
    d = ColumnRebarDialog(Document(m), ["C0"])
    d.redraw()
    assert any("ties @110 > 100 mm beyond lo" in x["text"] for x in d.checks.items)
    d.reject()


@pytest.mark.parametrize("name, below, above, length, rule", [
    ("lap-equal", "DB20", "DB20", 1.156127, ""),
    ("lap-small-to-large", "DB16", "DB32", 1.422925, "ld of DB32 governs (ACI 318-19 25.5.2.2)"),
    ("lap-large-to-small", "DB32", "DB16", 1.422925, "ld of DB32 governs (ACI 318-19 25.5.2.2)")])
def test_lap_of_column_bars_of_two_sizes(name, below, above, length, rule):
    """D02.  25.5.2.2: the greater of ld of the larger bar and the tension lap of the
    smaller.  f'c 28, fy 400, 25.4.2.3: lap DB16 = 1.3 x 400 x 16 / (2.1 sqrt 28) = 748.730,
    ld DB32 = 400 x 32 / (1.7 sqrt 28) = 1422.925, lap DB20 = 1.3 x 400 x 20 / (1.7 sqrt 28)
    = 1156.127 mm - the same whichever size is below, in the table and in the 3-D bars."""
    from structstudio.model.column_rebar import column_splice
    hand = {"lap-equal": 1.3 * 400 * 0.020 / (1.7 * math.sqrt(28)),
            "lap-small-to-large": max(400 * 0.032 / (1.7 * math.sqrt(28)), 1.3 * 400 * 0.016 / (2.1 * math.sqrt(28))),
            "lap-large-to-small": max(400 * 0.032 / (1.7 * math.sqrt(28)), 1.3 * 400 * 0.016 / (2.1 * math.sqrt(28)))}[name]
    assert hand == pytest.approx(length, abs=1e-6)
    m = _load("design", name)
    assert (m.frames["C0"].rebar.bar_size, m.frames["U0"].rebar.bar_size) == (below, above)
    sp = column_splice(m, "C0", "U0")
    assert sp["kind"] == "lap" and sp["length"] == pytest.approx(hand, abs=1e-9) and sp["rule"] == rule
    for seismic in (False, True):  # (from the floor; in a special frame about the middle of the storey)
        m.design.concrete_frame.seismic = seismic
        sp = column_splice(m, "C0", "U0")
        start = (3.0 / 2 - hand / 2) if seismic else 0.0
        assert sp["start"] == pytest.approx(start, abs=1e-9)
        _, z = _z_ends(m, ["C0", "U0"])
        assert len(z["C0"]) == 8 and all(hi == pytest.approx(3.0 + start + hand, abs=1e-6) for _lo, hi in z["C0"])
        assert all(lo == pytest.approx(3.0 + start, abs=1e-6) for lo, _hi in z["U0"])
        # units: the same splice in N mm and kip ft
    for units in ("N mm", "kip ft"):
        mm = m.convert_units(units)
        assert column_splice(mm, "C0", "U0")["length"] == pytest.approx(hand, abs=1e-9)


def test_no_lap_is_drawn_where_none_is_permitted(app):
    """D03.  43 mm bars (above No. 36, 25.5.1.1): the table says no lap, and the 3-D bars
    stop at the floor with a splice sleeve on each - not a 1912 mm 'lap' (their ld)."""
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    from structstudio.app.document import Document
    from structstudio.model.column_rebar import column_rows, column_splice
    m = _load("design", "lap-large-prohibited")
    sp = column_splice(m, "C0", "U0")
    assert sp["kind"] == "mechanical" and sp["length"] == 0.0 and "25.5.1.1" in sp["rule"]
    b, z = _z_ends(m, ["C0", "U0"])
    assert all(hi == pytest.approx(3.0) for _lo, hi in z["C0"]) and all(lo == pytest.approx(3.0) for lo, _hi in z["U0"])
    sleeves = [s for s in b.splice if s[2] == "C0"]
    assert len(sleeves) == 8 and all(s[0][:, 2].mean() == pytest.approx(3.0) and s[3] == "No14" for s in sleeves)
    row = next(r for r in column_rows(m) if r["column"] == "C0")
    assert "lap: not permitted" in row["lap"] and "to U0 above: mechanical or welded splice" in row["lap"]
    d = ColumnRebarDialog(Document(m), ["C0", "U0"])
    d.redraw()
    note = next(x for x in d.checks.items if "mechanical or welded splice" in x["text"])
    assert note["clause"] == "ACI 318-19 25.5.1.1" and note["target"] == "U0"
    d.reject()
    # a size that may be lapped meeting one that may not: no lap either
    m.frames["C0"].rebar = _col("DB20")
    assert column_splice(m, "C0", "U0")["kind"] == "mechanical"


def test_lap_of_a_special_frame_lies_in_the_centre_half_of_the_column():
    """D04.  18.7.4.4: lap splices only within the centre half of the member length.  The
    two-storey frame: floor at 3.0, beam 600 deep above - clear height 2.4, its centre half
    3.6 to 4.8; DB20 lap 1156 about the middle: 3.622 to 4.778.  Ordinary: from the floor."""
    from structstudio.model.checks import geometry_issues
    from structstudio.model.column_rebar import clear_height, column_splice
    m = _load("design", "two-storey-special-frame")
    assert m.design.concrete_frame.seismic and m.design.concrete_frame.seismic_frame == "special"
    assert clear_height(m, "U0") == pytest.approx(2.4)
    lap = 1.3 * 400 * 0.020 / (1.7 * math.sqrt(28))
    sp = column_splice(m, "C0", "U0")
    assert sp["start"] == pytest.approx(1.2 - lap / 2) and not sp["problems"]
    b, z = _z_ends(m, ["C0", "U0"])
    lo, hi = z["U0"][0][0], z["C0"][0][1]  # (the lap: from where the upper bars start to where the lower end)
    assert (lo, hi) == pytest.approx((3.0 + 1.2 - lap / 2, 3.0 + 1.2 + lap / 2), abs=1e-6)
    assert 3.6 <= lo and hi <= 4.8
    # the lap is enclosed in the closer ties of the ends (18.7.5.3 spacing)
    zs = sorted({round(float(p[0][2]), 6) for p, _d, o, _s in b.tie if o == "U0" and len(p) > 20})
    gaps = [(a, b_ - a) for a, b_ in zip(zs, zs[1:]) if lo <= a and b_ <= hi]
    assert gaps and max(g for _a, g in gaps) <= 0.075 + 1e-6
    # seismic detailing off, or an intermediate frame: the lap from the floor
    for seismic, kind in ((False, "special"), (True, "intermediate")):
        m.design.concrete_frame.seismic, m.design.concrete_frame.seismic_frame = seismic, kind
        _, z = _z_ends(m, ["C0", "U0"])
        assert z["U0"][0][0] == pytest.approx(3.0) and z["C0"][0][1] == pytest.approx(3.0 + lap, abs=1e-6)
    # no room: a lap longer than half the clear height is a problem (Check Model says it)
    m.design.concrete_frame.seismic, m.design.concrete_frame.seismic_frame = True, "special"
    m.frames["C0"].rebar = _col("DB32")
    m.frames["U0"].rebar = _col("DB32")
    sp = column_splice(m, "C0", "U0")
    assert sp["length"] > 1.2 and sp["start"] == pytest.approx(1.2 - sp["length"] / 2)  # (still about the middle)
    assert sp["problems"] == [f"lap {sp['length'] * 1000:.0f} > half the clear height 1200 mm (ACI 318-19 18.7.4.4)"]
    assert any(i.code == "REBAR_COLUMN_SPLICE" and "half the clear height" in i.message for i in geometry_issues(m))


def test_bars_under_a_steel_column_end_in_the_floor(app):
    """D06.  A concrete column under a steel one (no bars above to lap with): its bars are
    turned into the floor, not run 1156 mm up into the steel column."""
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    from structstudio.app.document import Document
    from structstudio.model.column_rebar import column_splice
    m = _load("design", "steel-above")
    assert m.materials[m.frame_sections[m.frames["U0"].section].material].type == "Steel"
    sp = column_splice(m, "C0", "U0")
    assert sp["kind"] == "hook" and sp["notes"] == ["U0 above is not concrete: bars end in the floor"]
    b, z = _z_ends(m, ["C0"])
    assert len(z["C0"]) == 8 and all(hi <= 3.0 for _lo, hi in z["C0"])
    assert all(hi == pytest.approx(3.0 - 0.04 - 2 * 0.020) for _lo, hi in z["C0"])  # (under the floor's top bars)
    assert all(len(p) > 2 for p, _d, o, _s in b.long if o == "C0")  # (hooked)
    d = ColumnRebarDialog(Document(m), ["C0"])
    d.redraw()
    assert any("U0 above is not concrete" in x["text"] for x in d.checks.items)
    d.reject()
    # concrete on concrete with bars: lapped as before
    m2 = _load("design", "lap-equal")
    assert column_splice(m2, "C0", "U0")["kind"] == "lap"
    # a concrete column above that has no bars yet: nothing to lap with either
    m2.frames["U0"].rebar = None
    assert column_splice(m2, "C0", "U0")["kind"] == "hook"


@pytest.mark.parametrize("units", ["kN m", "kip in"])
def test_circular_hoop_is_lapped_and_hooked(units):
    """D07.  ACI 318M-19 25.7.2.4.1 / 25.3.4: a circular tie's ends lap at least 150 mm and
    end in hooks of at least 90 degrees that engage a longitudinal bar, their extensions into
    the core (RB9: the greater of 6 db and 75 mm, Table 25.3.2); the laps of adjacent hoops
    staggered round the column."""
    from structstudio.app.rebar_3d import model_bars
    m = _load("design", "round-hoops")
    if units != "kN m":
        m = m.convert_units(units)
    L = m.units.factor("length")
    hoops = [p * L for p, _d, o, _s in model_bars(m, ["C0"]).tie if o == "C0"]
    assert len(hoops) > 10
    rr = 0.200 - 0.040 - 0.0045  # (the hoop's centre line)
    R = 2.5 * 0.009  # (bend: 4 db inside diameter)
    starts = []
    for p in hoops[:6]:
        xy = p[:, :2]
        rad = np.linalg.norm(xy, axis=1)
        on = rad > rr - 1e-6
        assert rad.max() == pytest.approx(rr, abs=1e-6)
        ang = np.unwrap(np.arctan2(xy[on, 1], xy[on, 0]))
        sweep = abs(ang[-1] - ang[0])
        assert (sweep - 2 * math.pi) * rr >= 0.150 - 1e-6  # (lapped 150 mm at least)
        assert (sweep - 2 * math.pi) == pytest.approx(math.pi / 2, abs=1e-6)  # (8 bars: over two bar spacings)
        for end, nxt in ((0, 1), (-1, -2)):  # (each end: straight into the core)
            tail = xy[end] - xy[nxt]
            assert np.linalg.norm(tail) == pytest.approx(0.075, abs=1e-6)
            mid = (xy[end] + xy[nxt]) / 2
            inward = -xy[nxt] / np.linalg.norm(xy[nxt])
            # the tail runs parallel to the radius at the bar it wraps (a 90-degree bend)
            a_end = ang[0] if end == 0 else ang[-1]
            radial_in = -np.array([math.cos(a_end), math.sin(a_end)])
            assert float(tail @ radial_in) / np.linalg.norm(tail) == pytest.approx(1.0, abs=1e-6)
            assert np.linalg.norm(xy[end]) < np.linalg.norm(mid) < rr and float(tail @ inward) > 0
        # the hook is at a longitudinal bar (the bars at 0, 45, 90 ... degrees)
        assert (ang[0] / (math.pi / 4)) == pytest.approx(round(ang[0] / (math.pi / 4)), abs=1e-6)
        starts.append(round(ang[0] % (2 * math.pi), 6))
    assert len(set(starts[:4])) == 4  # (the laps go round the column from hoop to hoop)


def test_one_tag_for_a_column_stack_is_not_a_conflict():
    """D08.  A tag names a column stack: storeys with different bars under one tag are one
    detail; two stacks under one tag must match storey by storey."""
    from structstudio.model.checks import geometry_issues
    from structstudio.model.column_rebar import auto_tag_columns, column_tag_conflicts
    m = _load("design", "tag-stack")
    assert {n: m.frames[n].rebar.label for n in ("C0", "U0")} == {"C0": "K1", "U0": "K1"}
    assert m.frames["C0"].rebar.bar_size != m.frames["U0"].rebar.bar_size
    assert column_tag_conflicts(m) == []
    assert not [i for i in geometry_issues(m) if i.code == "REBAR_TAG_CONFLICT"]
    for n in ("C0", "U0"):
        m.frames[n].rebar.tag_locked = False
    auto_tag_columns(m)
    assert not [i for i in geometry_issues(m) if i.code == "REBAR_TAG_CONFLICT"]
    # the other stack (C6, U6): the same tag with other details - still a conflict
    tag = m.frames["C0"].rebar.label
    m.frames["C6"].rebar = _col("DB20", label=tag, tag_locked=True)
    m.frames["U6"].rebar = _col("DB20", label=tag, tag_locked=True)
    assert column_tag_conflicts(m) == [(tag, ["C0", "U0", "C6", "U6"])]
    assert [i.code for i in geometry_issues(m) if i.code == "REBAR_TAG_CONFLICT"] == ["REBAR_TAG_CONFLICT"]
    # the same details storey by storey: one tag for both stacks
    m.frames["C6"].rebar.bar_size = m.frames["C0"].rebar.bar_size
    m.frames["U6"].rebar.bar_size = m.frames["U0"].rebar.bar_size
    for a, b in (("C0", "C6"), ("U0", "U6")):
        for f in ("tie_spacing", "tie_spacing_end", "end_length", "end_length_top", "bars_2", "bars_3", "tie_legs_2",
                  "tie_legs_3", "cover", "long_material", "tie_material", "tie_size", "aggregate", "bars_total"):
            setattr(m.frames[b].rebar, f, getattr(m.frames[a].rebar, f))
    assert column_tag_conflicts(m) == []


def test_copied_bars_leave_the_stack_one_tag():
    """A3.  Copying a column's bars onto one storey of another stack: that storey keeps
    its stack's tag."""
    from structstudio.model.column_rebar import copy_to_columns
    m = _load("design", "tag-stack")
    m.frames["C6"].rebar = _col("DB20", label="K9", tag_locked=True)
    m.frames["U6"].rebar = _col("DB20", label="K9", tag_locked=True)
    assert copy_to_columns(m, "C0", ["U6"])["done"] == ["U6"]
    assert m.frames["U6"].rebar.bar_size == m.frames["C0"].rebar.bar_size
    assert (m.frames["U6"].rebar.label, m.frames["U6"].rebar.tag_locked) == ("K9", True)
    m.frames["U6"].rebar = None  # (a storey without bars: its stack's tag)
    copy_to_columns(m, "C0", ["U6"])
    assert m.frames["U6"].rebar.label == "K9"


def test_a_lap_by_hand_does_not_hide_that_laps_are_not_permitted(app, tmp_path):
    """P01.  43 mm bars: 600 mm typed as their lap in Project Settings - the length is used
    and what the code says (no lap above No. 36) stays, in the window, the table and XLSX."""
    from openpyxl import load_workbook
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    from structstudio.app.document import Document
    from structstudio.app.reinforcement_dialogs import export_rebar_table
    from structstudio.model.column_rebar import column_rows
    before = _load("project", "large-bar-before")
    assert "lap: not permitted" in column_rows(before)[0]["lap"]
    doc = Document(Model("x", "kN m"))
    doc.open(str(QA / "project" / "large-bar-after.ssj.json"))
    m = doc.model
    assert m.design.project.detailing_own["No43"]["lap"] == pytest.approx(0.6)
    said = column_rows(m)[0]["lap"]
    for text in ("lap 600", "lap by hand (Project Settings)", "no lap above No. 36 (25.5.1.1)"):
        assert text in said
    w = ColumnRebarDialog(doc, ["C0"])
    assert "lap 600" in w.tab_of["C0"].laps.text() and "no lap above No. 36 (25.5.1.1)" in w.tab_of["C0"].laps.text()
    w.reject()
    path = str(tmp_path / "bars.xlsx")
    export_rebar_table(m, path)
    cells = [str(v) for row in load_workbook(path, read_only=True).active.values for v in row if v]
    assert any("lap 600" in c and "no lap above No. 36 (25.5.1.1)" in c for c in cells)
    # a lap by hand where laps are permitted: nothing more to say
    m.design.project.detailing_own = {"DB20": {"lap": 0.9}}
    from structstudio.model.reinforcement import set_lengths
    row = set_lengths(m, "Column", _col("DB20"), [m.frames["C0"].section])[0]["bottom"]
    assert row["lap"] == pytest.approx(0.9) and row["lap_note"] == "" and not row.get("lap_not_permitted")


def test_cross_ties_of_a_column_alternate_and_run_75_mm():
    """P02, P03.  ACI 318M-19 Table 25.3.2: the 90-degree hook of a No. 10 tie runs the
    greater of 6 db and 75 mm = 75 mm (not 57); 25.3.5(e): the 90-degree hooks of successive
    cross ties on the same bars alternate end for end - every level, both directions."""
    from structstudio.app.rebar_3d import hooks_of, model_bars
    m = _load("project", "crossties")
    r = m.frames["C0"].rebar
    assert (r.tie_size, r.tie_legs_2, r.tie_legs_3) == ("No10", 3, 2)
    assert hooks_of(m, "No10", 0.0095)["tie_ext90"] == pytest.approx(0.075)
    assert hooks_of(m, "No10", 0.0095)["ext135"] == pytest.approx(0.075)
    ties = [p for p, _d, o, _s in model_bars(m, ["C0"]).tie if o == "C0"]
    legs = [p for p in ties if len(p) < 20]  # (the cross ties: one at each tie level)
    rings = [p for p in ties if len(p) >= 20]
    assert len(legs) == len(rings) == 33
    sides = []
    for p in legs:
        tail = p[-1] - p[-2]  # (the 90-degree end: its straight extension)
        assert np.linalg.norm(tail) == pytest.approx(0.075, abs=1e-6)
        sides.append(round(float(p[-1][0]), 4) if abs(p[-1][0]) > abs(p[-1][1]) else round(float(p[-1][1]), 4))
    assert len(set(sides)) == 2 and all(a == -b for a, b in zip(sides, sides[1:]))  # (alternated, level by level)
    # both directions: legs the other way too
    m.frames["C0"].rebar.tie_legs_3 = 3
    ties = [p for p, _d, o, _s in model_bars(m, ["C0"]).tie if o == "C0"]
    legs = [p for p in ties if len(p) < 20]
    assert len(legs) == 66
    for group in (legs[0::2], legs[1::2]):  # (the legs one way, then the other: level by level)
        ends = [np.round(p[-1][:2], 4) for p in group]
        assert all(np.allclose(a, c) for a, c in zip(ends, ends[2:]))  # (every second: the same end)
        for a, b in zip(ends, ends[1:]):  # (the next: the far bar - mirrored along the leg)
            same = np.isclose(a, b)
            assert same.sum() == 1 and np.allclose(a[~same], -b[~same]) and abs(a[~same][0]) > 0.1
    # the closed ties: their hooks go round the corners from one tie to the next
    corners = [tuple(np.sign(np.round(p[0][:2], 6)).astype(int)) for p in rings[:4]]
    assert len(set(corners)) == 4


def test_plain_bars_are_said_not_to_have_their_own_lengths():
    """B2.  25.4.2 is for deformed bars: a plain round bar's ld / lap are not passed off
    as its own."""
    from structstudio.model.properties import RebarSize
    from structstudio.model.reinforcement import PLAIN_NOTE, is_plain_bar, lengths_text, set_lengths
    m = _load("design", "lap-equal")
    assert is_plain_bar(m.rebar_sizes["RB9"]) and not is_plain_bar(m.rebar_sizes["DB20"])
    assert is_plain_bar(RebarSize("R12", 0.012, 1.13e-4, standard="TIS 20 (round, SR24)"))
    sec = m.frames["C0"].section
    assert PLAIN_NOTE in lengths_text(set_lengths(m, "Column", _col("RB9"), [sec]), 1000.0, "mm", "Column")
    assert PLAIN_NOTE not in lengths_text(set_lengths(m, "Column", _col("DB20"), [sec]), 1000.0, "mm", "Column")


def test_a_new_column_does_not_start_with_a_spacing_warning(app):
    """B3.  The bars first offered for a column of a special frame: ties no farther apart
    than 18.7.5.5 allows (DB20: 120 mm, rounded down to 100)."""
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    from structstudio.app.document import Document
    m = _load("design", "lap-equal")
    for n in ("C0", "U0"):
        m.frames[n].rebar = None
    d = ColumnRebarDialog(Document(m), ["C0"])
    d.redraw()
    assert d.column_value("C0").tie_spacing == pytest.approx(0.100)
    assert not [x for x in d.checks.items if x["severity"] == "warning"]
    d.reject()


# ------------------------------------------------------- beam bars and the 3-D picture
@pytest.mark.parametrize("name, width", [("beam-width-0.5-0.3", 0.3), ("beam-width-0.3-0.5", 0.5),
                                         ("beam-width-0.3-0.3", 0.3)])
def test_stirrups_keep_the_cover_in_each_frame_of_a_span(name, width):
    """D05.  A span of two frames of different widths: each stirrup is as wide as its own
    frame (cover 30 mm to its outer side in both), and the bars that run through lie inside
    the narrower."""
    from structstudio.app.rebar_3d import model_bars
    m = _load("design", name)
    b = model_bars(m, ["B3"])
    w1 = float(name.split("-")[2])
    for x_lo, x_hi, w in ((0.3, 2.9, w1), (3.1, 5.7, width)):
        rings = [p for p, _d, _o, _s in b.tie if len(p) > 20 and x_lo < p[:, 0].mean() < x_hi]
        assert rings
        for p in rings:
            outer = float(np.abs(p[:, 1]).max()) + 0.009 / 2
            assert w / 2 - outer == pytest.approx(0.030, abs=1e-6)
    least = min(w1, width)
    for p, d, _o, _s in b.long:
        if p[:, 0].min() < 2.5 and p[:, 0].max() > 3.5:  # (through both frames)
            assert float(np.abs(p[:, 1]).max()) + d / 2 <= least / 2 - 0.030 + 1e-6


def test_beam_end_hooks_lie_inside_the_column_bars():
    """B1.  At an end column the hooked bars turn inside the column's far-face bars (its
    cover + tie + bar from the face), the bottom bars' hooks one bar further in than the
    top bars' - not at the beam's cover from the face, outside the column's ties."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_beam_rebar import _bars, _model, _span
    from structstudio.app.rebar_3d import model_bars
    from structstudio.model.beam_rebar import write_span
    m = _model()
    write_span(m, _span(m, "B0"), _bars())

    def hooked(model):
        out = {}
        for p, d, o, _s in model_bars(model, ["B0"]).long:
            if o == "B0" and len(p) > 2 and p[:, 0].min() < 0.0:
                top = p[np.argmin(p[:, 0])][2] < p[:, 2].max() - 1e-6  # (turned down: a top bar)
                out.setdefault(top, set()).add((round(float(p[:, 0].min()), 4), d))
        return out
    h = hooked(m)  # (no bars on the column: the beam's cover to the bar's outer side)
    assert h[True] == {(round(-(0.200 - 0.030 - 0.008), 4), 0.016)}
    assert h[False] == {(round(-(0.200 - 0.030 - 0.016 - 0.008), 4), 0.016)}
    for c in ("C0", "C6", "C12"):
        m.frames[c].rebar = _col("DB20")
    h = hooked(m)
    inside = 0.200 - (0.040 + 0.009 + 0.020)  # (the inner side of the column's far-face bars)
    assert h[True] == {(round(-(inside - 0.008), 4), 0.016)}
    assert h[False] == {(round(-(inside - 0.016 - 0.008), 4), 0.016)}


def test_bars_need_sizes_and_a_material_to_choose_from(app, monkeypatch):
    """A2.  A model with no bar sizes and no rebar material (the shipped office example):
    Add/Edit Beam / Column Rebar says what to define first - no window, no bars of no size."""
    from PySide6 import QtWidgets
    m = Model.from_json(str(Path(__file__).parents[2] / "examples" / "office.ssj.json"))
    assert not m.rebar_sizes
    w = _window(app, m)
    try:
        said = []
        monkeypatch.setattr(QtWidgets.QMessageBox, "information", staticmethod(lambda *a, **k: said.append(a[2])))
        opened = []
        monkeypatch.setattr(QtWidgets.QDialog, "exec", lambda self, *a, **k: opened.append(type(self).__name__) or 0)
        before = w.doc.model.to_json()
        beam = next(n for n, f in w.doc.model.frames.items() if f.type == "Beam")
        col = next(n for n, f in w.doc.model.frames.items() if f.type == "Column")
        for name, action in ((beam, "design.concrete.add_beam"), (col, "design.concrete.add_column")):
            w.state.set_selection(frames=[name])
            w.menu_actions[action].trigger()
            app.processEvents()
        assert len(said) == 2 and all("Define first: bar sizes (Define > Reinforcing Bar Sizes) and a rebar material"
                                      in s for s in said)
        assert not opened and w.doc.model.to_json() == before
    finally:
        _close(app, w)


def test_join_frames_tells_a_refused_pair_once():
    """A4.  A pair that cannot be joined is tried from each of its frames: told once."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_beam_rebar import _model
    from structstudio.app import commands as C
    from structstudio.app.document import Document
    doc = Document(_model(xs=(0, 6, 12), cols=(0, 6, 12)))  # (B0 and B6 meet on the column at 6)
    assert C.join_frames(doc, ["B0", "B6"]) == []
    told = C.join_frames.last_problems
    assert len(told) == 1 and "is on a column" in told[0]
    assert sorted(told[0].split(":")[0].split(" + ")) == ["B0", "B6"]


def test_ties_of_one_shape_are_worked_out_once():
    """C1.  The 3-D picture of a whole building: a tie's ring placed in one go, its shape
    kept - the same points as one by one."""
    from structstudio.app.rebar_3d import _Place, _hoop_2d, hoop_2d
    m = _load("design", "lap-equal")
    pts, n = _hoop_2d(0.15, 0.25, 0.02, 0.075)
    arr, n2 = hoop_2d(0.15, 0.25, 0.02, 0.075)
    assert n == n2 and np.allclose(arr, np.array(pts)) and hoop_2d(0.15, 0.25, 0.02, 0.075)[0] is arr
    pl = _Place(m, "C0")
    one = np.array([pl.at(0.3, v, u) for u, v in pts])
    assert np.allclose(pl.at_many(0.3, arr[:, 1], arr[:, 0]), one)


# ------------------------------------------------ windows left open (U01, U02, U04, U05)
def _beam_doc():
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_beam_rebar import _bars, _model, _span
    from structstudio.app.document import Document
    from structstudio.model.beam_rebar import write_span
    m = _model()
    write_span(m, _span(m, "B0"), _bars())
    return Document(m)


def test_rebar_3d_keeps_a_bars_length_through_a_change_of_units(app):
    """U01.  The window left open while the units go kN m -> N mm -> kip ft and back by
    undo: the bar clicked is 1.89 m long every time, as in a window opened anew."""
    from structstudio.app.rebar_3d_view import Rebar3DWindow
    from structstudio.units import UnitSystem
    doc = _beam_doc()
    w = Rebar3DWindow(doc, ["B0"])
    first = w.bar_text("long", 0)
    assert "length 1.89 m" in first
    for units in (UnitSystem("N", "mm", "C"), UnitSystem("kip", "ft", "F")):
        doc.change_units(units, {})
        assert w.bar_text("long", 0) == first  # (before the picture is drawn again: its own units)
        app.processEvents()
        assert w.bar_text("long", 0) == first and w.bar_text("tie", 0).startswith("RB9")
        assert Rebar3DWindow(doc, ["B0"]).bar_text("long", 0) == first
    doc.undo()
    app.processEvents()
    assert w.bar_text("long", 0) == first
    w.close()


def test_rebar_3d_follows_the_model_and_closes_with_its_project(app, tmp_path):
    """U02.  A member deleted: the open window draws the model as it is (no bars of the
    deleted beam, the filters work); undo: its bars are back; another project opened: the
    window of the project before is closed."""
    from structstudio.app.rebar_3d_view import Rebar3DWindow
    doc = _beam_doc()
    w = Rebar3DWindow(doc, ["B0"])
    assert len(w.bars.long) == 12 and "1 members with bars" in w.info.text()
    doc.edit(lambda m: m.frames.pop("B0"))
    w.show_cols.setChecked(False)  # (a filter clicked before the picture is drawn again: no KeyError)
    w.show_cols.setChecked(True)
    app.processEvents()
    assert not w.bars.long and not w.bars.tie and w.info.text().startswith("No members with bars")
    w.show_beams.setChecked(False)
    w.show_beams.setChecked(True)
    doc.undo()
    app.processEvents()
    assert len(w.bars.long) == 12 and w.bar_text("long", 0).startswith("DB16 (16 mm) bar of B0")
    # a change of the bars themselves is followed too
    doc.edit_design(lambda m: setattr(m.frames["B0"], "rebar", None))
    app.processEvents()
    assert not w.bars.long
    doc.undo()
    app.processEvents()
    # another project (one with a frame of the same name B0, and an empty one)
    import shiboken6
    path = str(tmp_path / "b.ssj.json")
    Model("B", "kN m").to_json(path)
    doc.open(path)
    app.processEvents()
    assert not shiboken6.isValid(w) or (not w.bars.frames and not w.bars.long and not w.isVisible())
    w2 = Rebar3DWindow(doc, None)
    assert not w2.bars.frames and w2.info.text().startswith("No members with bars")
    w2.close()


def test_a_large_picture_waits_for_refresh(app, monkeypatch):
    from structstudio.app import rebar_3d_view as V
    doc = _beam_doc()
    monkeypatch.setattr(V, "AUTO_REFRESH_FRAMES", 0)
    w = V.Rebar3DWindow(doc, ["B0"])
    doc.edit_design(lambda m: setattr(m.frames["B0"], "rebar", None))
    app.processEvents()
    assert len(w.bars.long) == 12 and not w.refresh_btn.isHidden() and "Refresh" in w.info.text()
    w.refresh_btn.click()
    assert not w.bars.long and w.refresh_btn.isHidden()
    w.close()


def _tip_model():
    from structstudio.model.properties import FrameSection
    m = Model("t", "kN m")
    m.add_material("C", type="Concrete", E=25e6, fc=28000.0)
    m.add_frame_section(FrameSection.rectangular("B", "C", depth=0.5, width=0.3))
    m.add_point(0, 0, 0, name="A")
    m.add_point(3, 0, 0, name="TIP")
    m.points["A"].restraints = (True,) * 6
    m.add_frame("A", "TIP", "B", name="F")
    m.add_load_pattern("P", "Other")
    m.add_linear_static_case("P", {"P": 1.0})
    m.add_point_load("TIP", "P", force=(0, 0, -10.0), moment=(0, 1.5, 0))
    m.add_frame_distributed_load("F", "P", 5.0)
    m.add_frame_point_load("F", "P", 2.0, rel=0.5)
    return m


def _loads_tab(d):
    i = next(i for i in range(d.tabs.count()) if d.tabs.tabText(i) == "Loads")
    g = d.tabs.widget(i)
    return [(g.item(r, 0).text(), g.item(r, 1).text()) for r in range(g.rowCount())]


@pytest.mark.parametrize("display, force, moment", [
    ({}, "F = (0.00, 0.00, -10.00) kN", "M = (0.00, 1.50, 0.00) kN-m"),
    ({"force": "N", "moment": "N-mm"}, "F = (0, 0, -10000) N", "M = (0, 1500000, 0) N-mm"),
    ({"force": "kgf", "moment": "kgf-cm"}, "", ""),
    ({"force": "kip", "moment": "kip-ft"}, "F = (0.00, 0.00, -2.25) kip", "M = (0.00, 1.11, 0.00) kip-ft")])
def test_joint_information_shows_loads_in_the_display_units(app, display, force, moment):
    """U05.  Forces shown in N for a kN model: the joint's -10 kN reads -10000 N, the
    moment in its own unit, each with the unit - as the labels in the model windows."""
    from structstudio.app.document import Document
    from structstudio.app.object_info import FrameInfoDialog, JointInfoDialog
    m = _tip_model()
    m.display_units = dict(display)
    doc = Document(m)
    d = JointInfoDialog(doc, "TIP")
    (name, text), = _loads_tab(d)
    assert name == "Force P"
    if display.get("force") == "kgf":
        f = float(text.split("(")[1].split(")")[0].split(",")[2])
        assert f == pytest.approx(-10000 / 9.80665, abs=0.51) and " kgf  M = " in text and text.endswith("kgf-cm")
    else:
        assert force in text and moment in text
    fr = dict(_loads_tab(FrameInfoDialog(doc, "F")))
    unit = display.get("force", "kN")
    assert fr["Distributed Force P"].startswith("Gravity: 5") and "kN/m" in fr["Distributed Force P"]
    assert fr["Point Force P"].split(" at ")[0].endswith(" " + unit)
    d.close()


def test_joint_information_follows_loads_deleted_and_undone(app, monkeypatch):
    """U04.  The form left open: Delete Loads on Selection, Undo, Redo each show in its
    Loads tab; a value typed and not applied is kept, the loads still shown as they are."""
    from PySide6 import QtWidgets
    from structstudio.app.object_info import JointInfoDialog
    w = _window(app, _tip_model())
    try:
        doc = w.doc
        d = JointInfoDialog(doc, "TIP")
        d.show()
        app.processEvents()
        assert "F = (0.00, 0.00, -10.00) kN" in _loads_tab(d)[0][1]
        monkeypatch.setattr(QtWidgets.QInputDialog, "getItem", staticmethod(lambda *a, **k: ("(all patterns)", True)))
        w.state.set_selection(points=["TIP"])
        w.menu_actions["load.delete"].trigger()
        app.processEvents()
        assert not doc.model.points["TIP"].loads and _loads_tab(d) == [("Loads", "none")]
        doc.undo()
        app.processEvents()
        assert "F = (0.00, 0.00, -10.00) kN" in _loads_tab(d)[0][1]
        doc.redo()
        app.processEvents()
        assert _loads_tab(d) == [("Loads", "none")]
        doc.undo()
        app.processEvents()
        # a value typed, not applied: kept through a change of the loads, and said
        d._edit("x", 2.0)
        doc.edit(lambda m: setattr(m.points["TIP"], "loads", []))
        app.processEvents()
        assert d._changes == {"x": 2.0} and _loads_tab(d) == [("Loads", "none")]
        assert "typed values kept" in d.hint.text()
        d.reject()
    finally:
        _close(app, w)


# ------------------------------------------- project settings (P04, P05, P06), imports
def _detail_cell(d, size, key):
    from structstudio.model.project_settings import DETAIL_KEYS
    row = next(i for i, x in enumerate(d._rows) if x["size"] == size)
    col = 2 + [k for k, _ in DETAIL_KEYS].index(key)
    return d.detail.item(row, col), row, col


@pytest.mark.parametrize("typed, kept", [("900", 0.9), ("1e309", 0.85), ("inf", 0.85), ("NaN", 0.85), ("abc", 0.85),
                                         ("-5", 0.85), ("", None), ("0", None)])
def test_a_length_by_hand_is_a_finite_number_or_stays_as_it_was(app, tmp_path, typed, kept):
    """P04.  Project Settings > Rebar, a length typed over the code's: a number is kept;
    Infinity (1e309), NaN, text, a negative leave the length given before (850 mm); empty or
    0 goes back to the code's.  The saved file is strict JSON either way."""
    import json
    from structstudio.app.document import Document
    from structstudio.app.project_settings_dialog import ProjectSettingsDialog
    m = _load("design", "lap-equal")
    m.display_units = {"section_dim": "mm"}  # (the table in mm)
    m.design.project.detailing_own = {"DB20": {"lap": 0.85}}
    doc = Document(m)
    d = ProjectSettingsDialog(doc, page="Rebar")
    item, row, col = _detail_cell(d, "DB20", "lap")
    d.detail.setCurrentCell(row, col)
    item.setText(typed)
    app.processEvents()
    d.accept()
    got = doc.model.design.project.detailing_own.get("DB20", {}).get("lap")
    assert got == (pytest.approx(kept) if kept is not None else None)
    path = str(tmp_path / "p.ssj.json")
    doc.save(path)

    def refuse(x):
        raise ValueError(x)
    json.loads(open(path, encoding="utf-8").read(), parse_constant=refuse)  # (no Infinity / NaN in it)


def test_a_file_holding_infinity_as_a_length_is_read_without_it():
    """P04.  A file written before (lap = Infinity for DB20): the value is not a length -
    the code's lap is used, never 'lap inf'."""
    from structstudio.model.column_rebar import column_rows
    from structstudio.model.project_settings import own_lengths
    m = _load("project", "value-1e309")
    assert own_lengths(m).get("DB20", {}).get("lap") is None
    assert "inf" not in column_rows(m)[0]["lap"] and "lap 1156" in column_rows(m)[0]["lap"]


def test_ok_on_another_page_leaves_the_working_units(app):
    """P05.  The project's default units kN m, the model switched to kip in: Project
    Settings opened on Standards and OK keeps kip in.  Ticking 'Switch the model to these
    now', or changing the units on the Units page, still switches."""
    from structstudio.app.document import Document
    from structstudio.app.project_settings_dialog import ProjectSettingsDialog
    from structstudio.units import UnitSystem

    def doc_in_kip():
        m = _load("design", "lap-equal")
        m.design.project.units = "kN, m, C"
        m.design.project.display_units = {"section_dim": "mm"}
        doc = Document(m)
        doc.change_units(UnitSystem("kip", "in", "F"), {"section_dim": "in"})
        return doc
    doc = doc_in_kip()
    d = ProjectSettingsDialog(doc, page="Standards")
    assert not d.units_now.isChecked()
    d.accept()
    assert doc.model.units.text == "kip, in, F" and doc.model.display_units == {"section_dim": "in"}
    assert doc.model.design.project.units == "kN, m, C"  # (the default itself: untouched)
    # the switch asked for
    doc = doc_in_kip()
    d = ProjectSettingsDialog(doc, page="Units")
    d.units_now.setChecked(True)
    d.accept()
    assert doc.model.units.text == "kN, m, C"
    # the units changed on the page: switched to them (as before)
    doc = doc_in_kip()
    d = ProjectSettingsDialog(doc, page="Units")
    d.units.set_units(UnitSystem("N", "mm", "C"), {})
    d.units.changed.emit()
    assert d.units_now.isChecked()
    d.accept()
    assert doc.model.units.text == "N, mm, C"
    # a model already in the project's units: ticked, nothing to switch, nothing changes
    m = _load("design", "lap-equal")
    doc = Document(m)
    d = ProjectSettingsDialog(doc, page="Standards")
    assert d.units_now.isChecked()
    d.accept()
    assert doc.model.units == m.units


def test_thai_regulation_reference_says_where_the_values_apply():
    """P06.  MR 2566 (Royal Gazette vol. 140 part 54 Kor): clause 12 beside the live loads
    (a heavier actual load governs the part that carries it), clause 13's scope beside the
    reductions (loads carried down to foundations, columns, walls; dead load in full; other
    reductions by announcement, not added) and clause 14's exceptions - reference only."""
    from structstudio.model.project_settings import LOCAL_LAWS
    by = {c: (what, use, vals) for c, what, use, vals in LOCAL_LAWS["Thailand"]}
    live = by["MR 2566 · 11-12"]
    assert live[1] == "not used yet" and ("Office areas", "250", "kg/m²") in live[2]
    assert any("clause 12" in n and "the part that carries it" in n for _i, _v, n in live[2])
    red = by["MR 2566 · 13-16"]
    assert red[1] == "not used yet"
    scope = next(x for x in red[2] if x[0] == "Reduction applies to")
    assert scope[1] == "foundations, columns, walls" and "clause 14" in scope[2] and "dead load in full" in scope[2]
    pct = {i: v for i, v, _n in red[2]}
    assert (pct["Roof; 1st and 2nd floors below it"], pct["3rd floor below the roof"], pct["4th"], pct["5th"],
            pct["6th"], pct["7th and below"]) == ("0 %", "10 %", "20 %", "30 %", "40 %", "50 %")
    assert any(i == "Other parts of the building" and "not added" in n for i, _v, n in red[2])
    assert any(i == "Not reduced" and "clause 14" in n and "500 kg/m²" in n for i, _v, n in red[2])


@pytest.mark.parametrize("name, legacy", [("clean", False), ("comma", False), ("bom", False), ("utf16be", False),
                                          ("thai-new", False), ("french-new", False), ("thai-legacy", True),
                                          ("french-legacy", True)])
def test_text_tables_in_any_encoding_give_the_same_model(name, legacy):
    """I01, I02.  The same two-joint model saved as UTF-8 (with / without a mark), UTF-16
    little- and big-endian, and in the Thai and Western code pages of older programs: two
    joints, one frame, kip in, 1.5 kip at the support - never two names turned into one.  A
    file that does not say its encoding is read byte for byte and the import says so."""
    from structstudio.io.importers import import_model
    res = import_model(str(QA / "imports" / f"{name}.s2k"))
    m = res.model
    assert len(m.points) == 2 and len(m.frames) == 1 and m.units.text == "kip, in, F"
    assert not res.skipped and "�" not in "".join(m.points)
    case = next(iter(m.load_cases))
    rx = [r for r in analyze(m).joint_reactions(case)]
    assert len(rx) == 1 and rx[0]["FZ"] == pytest.approx(1.5)
    said = [w for w in res.warnings if "does not say its encoding" in w]
    assert bool(said) == legacy
    if name == "thai-new":
        assert set(m.points) == {"Pก", "Pข"}
    if name == "french-new":
        assert set(m.points) == {"Pé", "Pè"}


def test_a_code_page_file_reads_right_in_its_code_page():
    """I02.  The Thai file of an older program read as cp874 (the code page of a Thai
    Windows, taken there by itself): the names as written."""
    from structstudio.io.text_decode import decode_bytes, read_text
    text, enc, note = read_text(str(QA / "imports" / "thai-legacy.s2k"), "cp874")
    assert "Pก" in text and "Pข" in text and enc == "cp874" and note == ""
    assert decode_bytes("Pé".encode("utf-16"))[:2] == ("Pé", "utf-16")
    assert decode_bytes(b"\xef\xbb\xbfP1")[0] == "P1" and decode_bytes(b"plain")[1:] == ("utf-8", "")
    t, e, n = decode_bytes(b"P\xe9 P\xe8")
    assert len(set(t.split())) == 2 and "�" not in t and "does not say its encoding" in n


# ------------------------------------------------------------------------ the rest
def test_mass_source_ok_with_nothing_changed_leaves_the_model(app, monkeypatch):
    """Define > Mass Source, OK as it is: no edit (multipliers written 1 stay 1 - the file is
    not marked changed, the results stay).  (13 Dec 2026: the patterns are rows of a table -
    pattern chosen from the model's, multiplier - no longer a line "P=1" to type.)"""
    from structstudio.app.dialogs import MassSourceDialog
    m = _tip_model()
    ms = next(iter(m.mass_sources.values()))
    ms.load_patterns = {"P": 1}
    w = _window(app, m)
    try:
        before = w.doc.model.to_json()
        seen = {}

        def run(d):
            t = d.patterns.table
            seen["rows"] = [(t.cellWidget(r, 0).currentText(), t.item(r, 1).text()) for r in range(t.rowCount())]
            seen["choices"] = [t.cellWidget(0, 0).itemText(k) for k in range(t.cellWidget(0, 0).count())]
            if "set" in seen:
                t.item(0, 1).setText(seen["set"])
            return 1
        monkeypatch.setattr(MassSourceDialog, "exec", run)
        w.doc.dirty = False
        w.define_mass_source()
        assert seen["rows"] == [("P", "1")] and seen["choices"] == list(m.load_patterns)
        assert w.doc.model.to_json() == before and not w.doc.dirty
        seen["set"] = "0.5"  # (a real change is still made)
        w.define_mass_source()
        assert next(iter(w.doc.model.mass_sources.values())).load_patterns == {"P": 0.5}
    finally:
        _close(app, w)


def test_no_other_programs_named_in_these_texts(app):
    """The menu and the hints name no other program."""
    from structstudio.app import menus, object_info, panel_dialog
    import inspect
    for mod in (menus, object_info, panel_dialog):
        src = inspect.getsource(mod)
        strings = [line for line in src.splitlines() if not line.strip().startswith("#") and '"""' not in line]
        assert not any("SAPFire" in line for line in strings)
    assert "CYPE" not in inspect.getsource(object_info.JointInfoDialog.build)
