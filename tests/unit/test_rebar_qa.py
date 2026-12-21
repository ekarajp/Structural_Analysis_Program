"""Regression tests of the rebar sets QA of 2026-12-08 (P1): each test names its QA code.

Synthetic models only (as the QA's own models: a beam line over columns, a column stack)."""
import copy
import math
import os

import pytest
from PySide6 import QtWidgets

from structstudio.model import Model, ModelError
from structstudio.model.objects import Area, Frame, Point
from structstudio.model.properties import FrameSection, Material, RebarSize, ShellSection
from structstudio.model.reinforcement import (BarLayer, BeamReinforcement, BeamZone, ColumnReinforcement,
                                              clear_need, column_stacks, development, fit_problems, lap_length,
                                              rebar_set_rows, ring_fit, set_lengths, zone_for)


@pytest.fixture(scope="module")
def app():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _model(xs=(0, 6, 12), cols=(0, 6, 12), beam="B30x60"):
    m = Model("qa", "kN m")
    # (changed on purpose 15 Dec 2026: seismic detailing is "None" by default now; these tests were
    # written with it on - special frames - and keep it so)
    m.design.concrete_frame.seismic = True
    m.add_material("C28", E=25e6, fc=28e3)
    m.materials["SD40"] = Material("SD40", type="Rebar", E=200e6, fy=400e3, fu=560e3)
    m.materials["SR24"] = Material("SR24", type="Rebar", E=200e6, fy=240e3, fu=385e3)
    m.materials["S275"] = Material("S275", type="Steel", E=200e6, fy=275e3, fu=430e3)
    for n, d in (("DB20", 0.020), ("DB16", 0.016), ("DB12", 0.012), ("RB9", 0.009), ("RB10", 0.010)):
        m.rebar_sizes[n] = RebarSize(n, d, math.pi * d * d / 4)
    for n, mat, b, h in (("B30x60", "C28", 0.3, 0.6), ("G40x80", "C28", 0.4, 0.8), ("C40", "C28", 0.4, 0.4),
                         ("STEEL", "S275", 0.2, 0.4)):
        sec = FrameSection(n, material=mat, shape="Rectangular", t3=h, t2=b)
        sec.update_properties()
        m.add_frame_section(sec)
    for x in xs:
        m.points[f"P{x}"] = Point(f"P{x}", x, 0, 3)
    for x in cols:
        m.points[f"Q{x}"] = Point(f"Q{x}", x, 0, 0, restraints=(True,) * 6)
        m.frames[f"C{x}"] = Frame(f"C{x}", f"Q{x}", f"P{x}", "C40", type="Column", story="S1")
    for a, b in zip(xs, xs[1:]):
        m.frames[f"B{a}"] = Frame(f"B{a}", f"P{a}", f"P{b}", beam, story="S1")
    return m


def _zone(top=(2, "DB16"), extra=0, legs=2, sp=0.15):
    return BeamZone(top=BarLayer(top[0], top[1], extra, top[1] if extra else ""), bottom=BarLayer(2, "DB16"),
                    stirrup_size="RB9", stirrup_legs=legs, stirrup_spacing=sp)


def _reopen(m):
    return Model.from_dict(m.to_dict())


# --------------------------------------------------------------------------------- W01
def test_W01_renaming_a_bar_size_keeps_the_sets_bars(app):
    from structstudio.app.document import Document
    from structstudio.app import rebar_manager as rm
    from structstudio.app import reinforcement_dialogs as rd
    m = _model()
    m.design.column_reinforcement["CS1"] = ColumnReinforcement("CS1", "SD40", "SR24", 0.04, "DB20", 3, 3, 8, "RB9",
                                                               2, 2, 0.15)
    m.frames["C0"].reinforcement = "CS1"
    m.design.beam_reinforcement["BS1"] = BeamReinforcement("BS1", "SD40", "SR24", 0.03,
                                                           {"mid": _zone((2, "DB20"), 2)}, corner_top="DB20")
    doc = Document(m)
    d = rm.RebarSizesDialog(doc)
    row = list(d.sizes).index("DB20")
    d.table.item(row, 0).setText("DB20-งาน")  # (only the name)
    d._ok()
    md = doc.model
    assert "DB20" not in md.rebar_sizes and md.rebar_sizes["DB20-งาน"].diameter == pytest.approx(0.020)
    assert md.design.column_reinforcement["CS1"].bar_size == "DB20-งาน"
    z = md.design.beam_reinforcement["BS1"]
    assert z.corner_top == "DB20-งาน" and z.zones["mid"].top.size == z.zones["mid"].top.extra_size == "DB20-งาน"
    # the window opened and OK: the size kept (never the smallest size instead)
    cd = rd.ColumnScheduleDialog(doc, select="CS1")
    assert cd.bar_size.size() == "DB20-งาน"
    cd.accept()
    r = _reopen(doc.model).design.column_reinforcement["CS1"]
    assert r.bar_size == "DB20-งาน" and r.bar_count() == 8
    # a size not in the project (deleted elsewhere): shown by its name, kept on OK, never replaced
    del doc.model.rebar_sizes["DB20-งาน"]
    cd = rd.ColumnScheduleDialog(doc, select="CS1")
    assert cd.bar_size.size() == "DB20-งาน" and "not in Define" in cd.bar_size.currentText()
    cd.accept()
    assert doc.model.design.column_reinforcement["CS1"].bar_size == "DB20-งาน"


def test_W10_bar_sizes_refuse_non_finite_and_non_positive_values(app):
    from structstudio.app.document import Document
    from structstudio.app import rebar_manager as rm
    doc = Document(_model())
    d = rm.RebarSizesDialog(doc)
    row = list(d.sizes).index("DB16")
    for bad in ("NaN", "Infinity", "1e309", "0", "-5", "abc"):
        d.table.item(row, 2).setText(bad)
        assert d.error.text() and d.sizes["DB16"].diameter == pytest.approx(0.016)
        d.table.item(row, 3).setText(bad)
        assert d.sizes["DB16"].area == pytest.approx(math.pi * 0.016 ** 2 / 4)
    f = d.du.factor("section_dim")  # (model -> the unit shown)
    d.table.item(row, 2).setText(f"{0.0165 * f:g}".replace(".", ","))  # (a decimal comma: 16,5 mm read)
    assert d.sizes["DB16"].diameter == pytest.approx(0.0165)


# --------------------------------------------------------------------------------- X01
def test_X01_bars_kept_by_size_or_for_a_cantilever_are_not_lost(app):
    from structstudio.app.document import Document
    from structstudio.app import reinforcement_dialogs as rd
    m = _model(xs=(0, 6, 12, 18, 20), cols=(0, 6, 12, 18))
    m.frames["B6"].section = "G40x80"
    z4, z7, z6 = _zone((2, "DB16"), 2), _zone((2, "DB16"), 5), _zone((2, "DB16"), 4)
    m.design.beam_reinforcement["BS1"] = BeamReinforcement(
        "BS1", "SD40", "SR24", 0.03,
        {"end|B30x60": copy.deepcopy(z4), "mid|B30x60": copy.deepcopy(z4), "mid|G40x80": copy.deepcopy(z7),
         "interior|B30x60": copy.deepcopy(z4), "interior|G40x80": copy.deepcopy(z4),
         "cant_supp": copy.deepcopy(z4), "cantilever": copy.deepcopy(z6)})
    for n in ("B0", "B6", "B12", "B18"):
        m.frames[n].reinforcement = "BS1"
    m2 = _reopen(m)  # (an earlier version's file opened)
    t = m2.design.beam_reinforcement
    f = m2.frames
    assert all("|" not in k and k != "cantilever" for r in t.values() for k in r.zones)
    assert zone_for(t[f["B6"].reinforcement], "mid_int").top.total() == 7  # (the wide span keeps 7)
    assert zone_for(t[f["B0"].reinforcement], "mid").top.total() == 4
    assert zone_for(t[f["B18"].reinforcement], "cant_supp").top.total() == 6  # (the cantilever keeps 6)
    assert zone_for(t[f["B12"].reinforcement], "cant_supp").top.total() == 4  # (its support keeps 4)
    assert len({f[n].reinforcement for n in ("B0", "B6", "B12", "B18")}) == 4
    assert m2.migrated_rebar_sections
    # opened, OK in every set, saved, opened again: the same bars
    doc = Document(m2)
    before = {n: copy.deepcopy(t[f[n].reinforcement].zones) for n in ("B0", "B6", "B12", "B18")}
    for name in list(t):
        rd.BeamScheduleDialog(doc, select=name).accept()
    m3 = _reopen(doc.model)
    after = {n: m3.design.beam_reinforcement[m3.frames[n].reinforcement].zones for n in before}
    for n in before:
        for p, z in before[n].items():
            assert after[n][p].top.total() == z.top.total(), (n, p)
    assert not m3.migrated_rebar_sections  # (once: the file of this version has nothing to move)


# --------------------------------------------------------------------------- X02 - X06
def test_X02_lap_lengths_per_concrete_the_controlling_named():
    m = _model()
    m.add_material("C49", E=30e6, fc=49e3)
    m.add_material("C21", E=20e6, fc=21e3)
    for n, mat in (("A", "C49"), ("Z", "C21")):
        s = FrameSection(n, material=mat, shape="Rectangular", t3=0.6, t2=0.3)
        s.update_properties()
        m.add_frame_section(s)
    m.materials["SD40"].fy = 420e3
    m.design.beam_reinforcement["BS1"] = BeamReinforcement("BS1", "SD40", "SR24", 0.03,
                                                           {"mid": _zone((2, "DB20"))}, corner_top="DB20")
    m.frames["B0"].section, m.frames["B6"].section = "A", "Z"
    for n in ("B0", "B6"):
        m.frames[n].reinforcement = "BS1"
    rows = set_lengths(m, "Beam", m.design.beam_reinforcement["BS1"], ["A", "Z"])
    top = {r["section"]: round(r["top"]["lap"] * 1000) for r in rows if r["size"] == "DB20"}
    assert top == {"A": 1193, "Z": 1822}
    lap = rebar_set_rows(m)[0]["lap"]
    assert "lap 1402 (top 1822)" in lap and "controls: Z, f'c 21 MPa" in lap
    # the names the other way round: the same
    m.frame_sections["A"].material, m.frame_sections["Z"].material = "C21", "C49"
    assert "lap 1402 (top 1822)" in rebar_set_rows(m)[0]["lap"] and "controls: A" in rebar_set_rows(m)[0]["lap"]


def test_X03_X04_X06_lap_rules():
    # X06: 1.3 x ld as computed, then 300 mm (25.5.2.1) - DB10
    assert [round(development(0.010, fy, fc)["lap"] * 1000, 2) for fy, fc in ((280, 49), (420, 64), (420, 36))] == \
        [300.0, 325.0, 433.33]
    # X03: no tension lap for bars larger than No. 36 (25.5.1.1); ld still given
    for db, ok in ((0.0358, True), (0.043, False), (0.057, False)):
        r = development(db, 420, 28)
        assert (r["lap"] is not None) == ok and r["ld"] > 0
        assert ok or "25.5.1.1" in r["lap_note"]
    assert lap_length(0.043, 420, 28) == 0.0
    # X04: clear cover below db: the general equation (Ktr = 0), said
    r = development(0.020, 420, 28, cover_clear=0.014, spacing_clear=0.05)
    cb = 0.014 + 0.010
    want = 420 / (1.1 * 28 ** 0.5) * (1.0 / (cb / 0.020)) * 0.020
    assert r["method"] == "25.4.2.4" and r["ld_calc"] == pytest.approx(want) and "clear cover 14 mm < db 20 mm" in \
        r["notes"][0]
    ok = development(0.020, 420, 28, cover_clear=0.049, spacing_clear=0.05)
    assert ok["method"] == "25.4.2.3"
    unknown = development(0.020, 420, 28)
    assert "assumed" in unknown["notes"][0]
    assert development(0.020, 420, 0)["ld"] == 0 and "not given" in development(0.020, 420, 0)["notes"][0]


def test_X05_only_longitudinal_bars_have_lap_lengths():
    m = _model()
    z = BeamZone(top=BarLayer(2, "DB12"), bottom=BarLayer(2, "DB12"), stirrup_size="DB16", stirrup_spacing=0.15)
    m.design.beam_reinforcement["BS1"] = BeamReinforcement("BS1", "SD40", "SR24", 0.03, {"mid": z})
    rows = set_lengths(m, "Beam", m.design.beam_reinforcement["BS1"], ["B30x60"])
    assert {r["size"] for r in rows} == {"DB12"}


# -------------------------------------------------------------------- COL-08, COL-01
def test_COL08_COL01_column_bar_gaps_by_ACI_25_2_3_straight_between_bars():
    assert clear_need(0.020, "Column") == pytest.approx(0.040)
    assert clear_need(0.032, "Column") == pytest.approx(0.048)
    assert clear_need(0.020, "Column", 0.040) == pytest.approx(0.040 * 4 / 3)
    assert clear_need(0.020, "Beam") == pytest.approx(0.020 * 4 / 3)  # (20 mm aggregate assumed)
    # a circle 200 mm, cover 37 + RB9: bars' axis radius 44 mm, 6-DB20 - the straight gap 24 mm
    ok, gap, need = ring_fit(0.200, 0.037, 0.009, 6, 0.020)
    assert gap == pytest.approx(2 * 0.044 * math.sin(math.pi / 6) - 0.020) and gap == pytest.approx(0.024)
    assert not ok
    m = _model()
    for w, gap_mm, fits in ((0.286, 22, False), (0.326, 32, False), (0.378, 45, True)):
        s = FrameSection("CT", material="C28", shape="Rectangular", t3=0.6, t2=w)
        s.update_properties()
        m.frame_sections["CT"] = s
        r = ColumnReinforcement("A", "SD40", "SR24", 0.04, "DB20", 3, 5, 12, "RB9", 2, 2, 0.15)
        probs = fit_problems(m, r, ["CT"])
        assert (not any("local 3 faces" in p for p in probs)) == fits, (w, probs)
        if not fits:
            assert f"clear gap {gap_mm} mm < 40 mm" in " ".join(probs) and "25.2.3" in " ".join(probs)


def test_COL05_tie_legs_beyond_the_bars_found_by_the_model_check():
    m = _model()
    r = ColumnReinforcement("A", "SD40", "SR24", 0.04, "DB20", 3, 5, 12, "RB9", 8, 2, 0.15)
    assert any("more legs than bars" in p for p in fit_problems(m, r, ["C40"]))
    r.tie_legs_2 = 3
    assert not any("legs" in p for p in fit_problems(m, r, ["C40"]))


# --------------------------------------------------------------------------------- W02
def test_W02_a_set_not_in_the_project_is_never_written(app):
    from structstudio.app.document import Document
    from structstudio.app import reinforcement_dialogs as rd
    from structstudio.app.tools import AssignFormTool, AssignSpec
    m = _model()
    m.design.column_reinforcement["CS1"] = ColumnReinforcement("CS1", "SD40", "SR24", 0.04, "DB20", 3, 3, 8, "RB9",
                                                               2, 2, 0.15)
    m.frames["C0"].reinforcement = "CS1"
    doc = Document(m)
    rd.assign_sets(doc, ["C0"], "Column", None, "column")  # (the last user cleared: the set goes)
    assert "CS1" not in doc.model.design.column_reinforcement
    with pytest.raises(ModelError, match="not in this project"):
        rd.assign_sets(doc, ["C6"], "Column", "CS1", "column")
    assert doc.model.frames["C6"].reinforcement is None
    # an Assign started in one project, another opened: nothing assigned
    tool = AssignFormTool(doc, None, AssignSpec("k", "Assign Column Rebar Set", ("frame",),
                                                lambda names, v: "done"))
    tool.read_values = lambda: {}
    assert tool.apply_many(["C6"]) == "done"
    doc.project_serial = getattr(doc, "project_serial", 0) + 1
    with pytest.raises(ModelError, match="another project"):
        tool.apply_many(["C6"])


# -------------------------------------------------------------------------- W03/COL-04
def test_W03_a_form_opened_and_OK_keeps_the_values_to_the_last_digit(app):
    from structstudio.app.document import Document
    from structstudio.app import reinforcement_dialogs as rd
    m = _model()
    r = ColumnReinforcement("CS1", "SD40", "SR24", 0.041275, "DB20", 3, 3, 8, "RB9", 2, 2, 0.1524, 0.0, 0.0)
    m.design.column_reinforcement["CS1"] = r
    m.design.column_reinforcement["CS2"] = ColumnReinforcement("CS2", "SD40", "SR24", 0.125, "DB20", 3, 3, 8,
                                                               "RB9", 2, 2, 0.65)  # (outside the form's range)
    m.frames["C0"].reinforcement, m.frames["C6"].reinforcement = "CS1", "CS2"
    m.design.beam_reinforcement["BS1"] = BeamReinforcement("BS1", "SD40", "SR24", 0.03755, {"mid": _zone()})
    m.frames["B0"].reinforcement = "BS1"
    from structstudio.display_units import PRESETS
    for preset in (None, "Metric SI (kN, m, mm, MPa)", "U.S. (kip, ft, in, ksi)", "Thai legacy - kgf (kgf, kgf-m, "
                   "kgf/m, kgf/m^2, ksc)"):
        doc = Document(copy.deepcopy(m))
        if preset:  # (the values shown in mm, inches or cm: the model's kept)
            doc.model.display_units = dict(PRESETS[preset][1])
        d = rd.ColumnScheduleDialog(doc, select="CS1")
        d._select("CS2")
        d.accept()
        t = doc.model.design.column_reinforcement
        assert t["CS1"].cover == 0.041275 and t["CS1"].tie_spacing == 0.1524
        assert t["CS2"].cover == 0.125 and t["CS2"].tie_spacing == 0.65
        b = rd.BeamScheduleDialog(doc, select="BS1")
        b.accept()
        assert doc.model.design.beam_reinforcement["BS1"].cover == 0.03755
    # changed in the form: the value typed
    doc = Document(copy.deepcopy(m))
    d = rd.ColumnScheduleDialog(doc, select="CS1")
    d.cover.setValue(d.cover.value() + 5 * (d.k / doc.model.units.factor("length")) / 1000)
    d.accept()
    assert doc.model.design.column_reinforcement["CS1"].cover == pytest.approx(0.046275, abs=1e-6)


# --------------------------------------------------------------------------------- COL-02
def test_COL02_a_forked_column_is_not_one_stack(app):
    from structstudio.app.document import Document
    from structstudio.app import reinforcement_dialogs as rd
    m = _model(xs=(0,), cols=())
    m.points["B"] = Point("B", 0, 0, 0, restraints=(True,) * 6)
    m.points["F"] = Point("F", 0, 0, 3)
    m.points["W"] = Point("W", -0.3, 0, 6)
    m.points["E"] = Point("E", 0.3, 0, 6)
    m.frames["Stem"] = Frame("Stem", "B", "F", "C40", type="Column", story="S1")
    m.frames["West"] = Frame("West", "F", "W", "C40", type="Column", story="S2")
    m.frames["East"] = Frame("East", "E", "F", "C40", type="Column", story="S2")  # (drawn top down)
    assert sorted(column_stacks(m)) == [["East"], ["Stem"], ["West"]]
    doc = Document(m)
    rd.assign_sets(doc, ["East"], "Column", rd.NEW_SET, "stack")
    assert doc.model.frames["East"].reinforcement and doc.model.frames["West"].reinforcement is None
    doc.undo()
    assert doc.model.frames["East"].reinforcement is None
    # a straight stack stays one stack (the control)
    m2 = _model(xs=(0,), cols=())
    for i, z in enumerate((0, 3, 6, 9)):
        m2.points[f"K{i}"] = Point(f"K{i}", 0, 0, z)
    for i in range(3):
        m2.frames[f"K{i}"] = Frame(f"K{i}", f"K{i}", f"K{i + 1}", "C40", type="Column", story=f"S{i + 1}")
    assert column_stacks(m2) == [["K0", "K1", "K2"]]


# -------------------------------------------------------------------------- W05/COL-06
def test_W05_rebar_sets_only_for_concrete_members(app):
    from structstudio.app.document import Document
    from structstudio.app import reinforcement_dialogs as rd
    m = _model()
    m.frames["B6"].section = "STEEL"
    m.frames["C6"].section = "STEEL"
    doc = Document(m)
    n, _made = rd.assign_sets(doc, ["B0"], "Beam", rd.NEW_SET, "line")
    assert n == 1 and doc.model.frames["B6"].reinforcement is None and doc.model.frames["B0"].reinforcement
    assert rd.assign_sets(doc, ["C6"], "Column", rd.NEW_SET, "column")[0] == 0
    assert doc.model.frames["C6"].reinforcement is None
    assert rd.assign_sets(doc, ["C0", "C6"], "Column", rd.NEW_SET, "column")[0] == 1


# --------------------------------------------------------------------------------- D01
def test_D01_the_state_of_a_set_is_not_said_to_be_a_strength_check(app):
    from structstudio.app import reinforcement_dialogs as rd
    m = _model()
    m.design.beam_reinforcement["BS1"] = BeamReinforcement("BS1", "SD40", "SR24", 0.03, {"mid": _zone()},
                                                           locked=False)
    rows = rd.rebar_table_rows(m)
    head = [t for _k, t in rd.TABLE_COLUMNS]
    assert rows[0][head.index("Status")] == "unlocked - bars kept aside, to be designed"
    assert rows[0][head.index("Strength check")] == "not run"
    assert "designed)" not in " ".join(rows[0])


# ------------------------------------------------------------------- RB-B04, B05, B06
def _elevation(doc, name):
    from structstudio.app import reinforcement_dialogs as rd
    d = rd.BeamScheduleDialog(doc, select=name)
    d.resize(1600, 900)
    d.show()
    QtWidgets.QApplication.processEvents()
    d.elev.grab()
    return d


def test_RB_B04_B05_B06_stirrups_from_the_real_faces_continuous_and_covers_of_each_set(app):
    from structstudio.app.document import Document
    # a wall 600 thick at the start (the line square to it), a column 400 at the end
    m = _model(xs=(0, 5.7), cols=(5.7,))
    m.shell_sections["W600"] = ShellSection("W600", material="C28", thickness=0.6)
    for n, (x, y, z) in {"W1": (0, -2, 0), "W2": (0, 2, 0), "W3": (0, 2, 3), "W4": (0, -2, 3)}.items():
        m.points[n] = Point(n, x, y, z, restraints=(True,) * 6 if z == 0 else (False,) * 6)
    m.areas["WALL"] = Area("WALL", ["W1", "W2", "W3", "P0", "W4"], section="W600", type="Wall")
    m.design.beam_reinforcement["BS1"] = BeamReinforcement("BS1", "SD40", "SR24", 0.03,
                                                           {p: _zone(sp=0.15) for p in ("end", "mid")})
    m.frames["B0"].reinforcement = "BS1"
    d = _elevation(Document(m), "BS1")
    xs = sorted(d.elev.stirrup_xs)
    gaps = [b - a for a, b in zip(xs, xs[1:])]
    assert xs[0] == pytest.approx(0.30 + 0.05)  # (the wall's face, 300 mm off its axis, + 50 mm)
    assert xs[-1] == pytest.approx(5.7 - 0.20 - 0.05)  # (the last 50 mm off the column's face)
    assert max(gaps) <= 0.15 + 1e-9  # (no gap wider than @150, at the zones' junctions too)
    # two sets, covers 30 and 75: each span's bars at its own set's cover, whichever set is open
    m = _model()
    for name, cover, beam in (("BS1", 0.030, "B0"), ("BS2", 0.075, "B6")):
        m.design.beam_reinforcement[name] = BeamReinforcement(name, "SD40", "SR24", cover,
                                                              {p: _zone() for p in ("end", "mid", "interior")})
        m.frames[beam].reinforcement = name
    doc = Document(m)
    depths = []
    for name in ("BS1", "BS2"):
        d = _elevation(doc, name)
        parts = d.elev._parts()
        depths.append(sorted({(parts[pi][4], round(o, 4)) for pi, top, li, o in d.elev.bar_offsets if top}))
    assert depths[0] == depths[1] == [("BS1", 0.047), ("BS2", 0.092)]


def test_W05_a_set_on_a_steel_member_is_told_and_can_be_taken_off(app):
    from structstudio.app.document import Document
    from structstudio.app import reinforcement_dialogs as rd
    from structstudio.model.checks import geometry_issues
    m = _model()
    m.design.column_reinforcement["CS1"] = ColumnReinforcement("CS1", "SD40", "SR24", 0.04, "DB20", 3, 3, 8, "RB9",
                                                               2, 2, 0.15)
    m.frames["C6"].section = "STEEL"
    m.frames["C6"].reinforcement = "CS1"  # (as an earlier version could give)
    codes = [i.code for i in geometry_issues(m) if i.code.startswith("REBAR")]
    assert "REBAR_SET_NOT_CONCRETE" in codes and "REBAR_BARS_DONT_FIT" not in codes
    doc = Document(m)
    assert rd.assign_sets(doc, ["C6"], "Column", None, "column")[0] == 1
    assert doc.model.frames["C6"].reinforcement is None


# ================================================================== P2 / P3 (2026-12-08)
def test_W06_a_set_without_grade_or_sizes_is_left_unlocked_and_told(app):
    from structstudio.app.document import Document
    from structstudio.app import reinforcement_dialogs as rd
    from structstudio.model.checks import geometry_issues
    from structstudio.model.reinforcement import missing_data
    m = _model()
    for n in ("SD40", "SR24"):
        del m.materials[n]
    m.rebar_sizes.clear()
    doc = Document(m)
    n, made = rd.assign_sets(doc, ["C0"], "Column", rd.NEW_SET, "column")
    r = doc.model.design.column_reinforcement[made[0]]
    assert n == 1 and not r.locked
    lack = missing_data("Column", r, doc.model.materials)
    assert "size of the longitudinal bars" in lack and "material of the longitudinal bars" in lack
    iss = [i for i in geometry_issues(doc.model) if i.code == "REBAR_SET_INCOMPLETE"]
    assert iss and iss[0].frames == ["C0"] and "no material of the longitudinal bars" in iss[0].message
    # the grade and sizes given later: complete
    m2 = _model()
    assert not missing_data("Column", rd.default_set(m2, "Column", "CS9"), m2.materials)


def test_W04_one_tag_on_two_details_is_found_and_a_copy_does_not_take_the_tag(app):
    from structstudio.app.document import Document
    from structstudio.app import reinforcement_dialogs as rd
    from structstudio.model.checks import geometry_issues
    m = _model()
    m.design.column_reinforcement["CS1"] = ColumnReinforcement("CS1", "SD40", "SR24", 0.04, "DB20", 3, 3, 8, "RB9",
                                                               2, 2, 0.15, label="C-BASE", tag_locked=True)
    m.frames["C0"].reinforcement = "CS1"
    doc = Document(m)
    _n, made = rd.assign_sets(doc, ["C6"], "Column", rd.NEW_SET, "column", bars_from="CS1")
    c = doc.model.design.column_reinforcement[made[0]]
    assert c.bar_size == "DB20" and c.label == "" and not c.tag_locked
    c.bar_size, c.label = "DB12", "C-BASE"  # (the same tag given by hand to other bars)
    iss = [i for i in geometry_issues(doc.model) if i.code == "REBAR_TAG_CONFLICT"]
    assert iss and "C-BASE" in iss[0].message and set(iss[0].frames) == {"C0", "C6"}
    c.bar_size = "DB20"  # (the same details may share a tag)
    assert not [i for i in geometry_issues(doc.model) if i.code == "REBAR_TAG_CONFLICT"]


def test_RB_B03_stirrup_legs_shown_in_the_section_and_the_elevation(app):
    from structstudio.app.document import Document
    m = _model()
    # (2026-12-09, on purpose: an inner leg hangs on a middle bar top and bottom - 5 bars each side,
    # 3 middle pairs: up to 5 legs)
    z = BeamZone(top=BarLayer(5, "DB16"), bottom=BarLayer(5, "DB16"), stirrup_size="RB9", stirrup_spacing=0.15)
    m.design.beam_reinforcement["BS1"] = BeamReinforcement("BS1", "SD40", "SR24", 0.03,
                                                           {p: copy.deepcopy(z) for p in ("end", "mid", "interior")})
    m.frames["B0"].reinforcement = "BS1"
    doc = Document(m)
    imgs = {}
    for legs in (2, 3, 5):
        for zz in doc.model.design.beam_reinforcement["BS1"].zones.values():
            zz.stirrup_legs = legs
        d = _elevation(doc, "BS1")
        v = d.panels["mid"].view
        assert v.legs == legs and v.problem == ""
        imgs[legs] = v.grab().toImage()
        d.reject()
    assert imgs[2] != imgs[3] != imgs[5] and imgs[2] != imgs[5]
    r2 = _reopen(doc.model).design.beam_reinforcement["BS1"]
    assert r2.zones["mid"].stirrup_legs == 5


def test_RB_B01_B02_the_drawing_and_the_check_lay_the_bars_alike():
    from structstudio.model.reinforcement import layer_fit, layer_gap, layer_xs, stack_height
    dbs = [0.020, 0.012, 0.020, 0.012]
    xs = layer_xs(0.304, 0.030, 0.010, dbs)
    gaps = [(b - db_b / 2) - (a + db_a / 2) for a, b, db_a, db_b in zip(xs, xs[1:], dbs, dbs[1:])]
    ok, gap, need = layer_fit(0.304, 0.030, 0.010, dbs)
    assert all(g == pytest.approx(gap) for g in gaps)  # (every pair: the gap the check finds)
    assert xs[0] - 0.010 == pytest.approx(-0.152 + 0.040) and xs[-1] + 0.006 == pytest.approx(0.152 - 0.040)
    # layers DB12 over DB40 or DB40 over DB12: the same gap, the same height
    assert layer_gap(0.012, 0.040) == layer_gap(0.040, 0.012) == pytest.approx(0.040)
    assert stack_height([0.040, 0.012]) == pytest.approx(stack_height([0.012, 0.040]))


def test_RB_B07_a_mix_of_layers_that_fits_is_not_barred():
    from structstudio.model.reinforcement import layers_room, max_layers
    h, c, td = 0.280, 0.030, 0.010
    assert layers_room(h, c, td, [0.040, 0.012, 0.012], [0.016])[0]  # (130 mm room left, as the QA's sum)
    assert max_layers(h, c, td, [0.040, 0.012], [0.016]) >= 3  # (a 3rd layer of DB12 may be added)
    assert max_layers(h, c, td, [0.040, 0.012, 0.012], [0.016]) >= 3  # (a file with 3: not "at most 2")
    assert max_layers(0.180, c, td, [0.040, 0.012], [0.016]) == 2  # (too shallow: the 3rd refused)


def test_W07_auto_tag_floor_numbers_from_the_base_given_0_included():
    from structstudio.model.objects import Story
    from structstudio.model.reinforcement import auto_tags
    for base, want in ((-1, "0B1"), (0, "1B1"), (1, "2B1"), (2, "3B1")):
        m = _model()
        m.stories.clear()
        for n, e in (("Base", 0.0), ("Story1", 3.0), ("Story2", 6.0)):
            m.stories[n] = Story(n, e, 3.0)
        for f in m.frames.values():
            f.story = "Story1"
        m.design.beam_reinforcement["BS1"] = BeamReinforcement("BS1", "SD40", "SR24", 0.03, {"mid": _zone()})
        m.frames["B0"].reinforcement = "BS1"
        auto_tags(m, ("Beam",), by_floor=True, first_floor=base)
        assert m.design.beam_reinforcement["BS1"].label == want, base


def test_COL07_auto_tag_of_circular_columns_by_their_real_steel():
    from structstudio.model.reinforcement import auto_tags
    for order in (("Heavy", "Light"), ("Light", "Heavy")):
        m = _model(xs=(0,), cols=())
        s = FrameSection("D450", material="C28", shape="Circular", t3=0.45)
        s.update_properties()
        m.add_frame_section(s)
        for i, nm in enumerate(order):
            x = 0 if nm == "Heavy" else 5
            m.points[f"a{nm}"] = Point(f"a{nm}", x, 0, 0, restraints=(True,) * 6)
            m.points[f"b{nm}"] = Point(f"b{nm}", x, 0, 3)
            m.frames[nm] = Frame(nm, f"a{nm}", f"b{nm}", "D450", type="Column", story="S1")
            n = 16 if nm == "Heavy" else 6
            m.design.column_reinforcement[f"CS{i + 1}"] = ColumnReinforcement(
                f"CS{i + 1}", "SD40", "SR24", 0.04, "DB16", 4, 4, n, "RB9", 2, 2, 0.15)  # (faces 4 x 4 hidden)
            m.frames[nm].reinforcement = f"CS{i + 1}"
        auto_tags(m, ("Column",))
        lab = {f: m.design.column_reinforcement[m.frames[f].reinforcement].label for f in ("Heavy", "Light")}
        assert lab == {"Light": "C1", "Heavy": "C2"}, order  # (the least steel first, its real count)


def test_W09_tags_keep_thai_letters_and_say_what_they_keep():
    from structstudio.model.reinforcement import auto_tags, clean_tag
    assert clean_tag("คาน") == "คาน" and clean_tag("ชั้น-๑") == "ชั้น-๑" and clean_tag("B 1#") == "B1"
    m = _model()
    m.design.beam_reinforcement["BS1"] = BeamReinforcement("BS1", "SD40", "SR24", 0.03, {"mid": _zone()})
    m.frames["B0"].reinforcement = "BS1"
    auto_tags(m, ("Beam",), {"Beam": clean_tag("คาน")})
    assert m.design.beam_reinforcement["BS1"].label == "คาน1"
    assert _reopen(m).design.beam_reinforcement["BS1"].label == "คาน1"
    from structstudio.app import reinforcement_dialogs as rd
    assert rd.rebar_table_rows(m)[0][2] == "คาน1"


def test_X07_X08_the_table_and_its_excel_keep_layouts_names_and_tags_apart(app, tmp_path):
    pytest.importorskip("openpyxl")
    from openpyxl import load_workbook
    from structstudio.app import reinforcement_dialogs as rd
    m = _model()
    m.design.column_reinforcement["001"] = ColumnReinforcement("001", "SD40", "SR24", 0.04, "DB20", 4, 3, 10, "RB9",
                                                               3, 2, 0.15, 0.10, 0.6, label="1")
    m.design.column_reinforcement["1"] = ColumnReinforcement("1", "SD40", "SR24", 0.04, "DB20", 5, 2, 10, "RB9",
                                                             2, 2, 0.15, label="²")
    m.design.column_reinforcement["ชุดเสา-123456789012345"] = ColumnReinforcement(
        "ชุดเสา-123456789012345", "SD40", "SR24", 0.04, "DB20", 3, 3, 8, "RB9", 2, 2, 0.15, label="001")
    m.frames["C0"].reinforcement = "001"
    rows = rd.rebar_table_rows(m)
    head = [t for _k, t in rd.TABLE_COLUMNS]
    bars = {r[1]: r[head.index("Column bars / ties")] for r in rows}
    assert bars["001"] != bars["1"] and "4 on each local-2 face x 3" in bars["001"] and \
        "5 on each local-2 face x 2" in bars["1"]
    assert "3x2 legs" in bars["001"] and "ends @100 over 600" in bars["001"] and "cover 40" in bars["001"] and \
        "SD40 / SR24 [mm]" in bars["001"]
    p = str(tmp_path / "t.xlsx")
    rd.export_rebar_table(m, p)
    ws = load_workbook(p).active
    got = {ws.cell(row=i, column=2).value: (ws.cell(row=i, column=3).value, ws.cell(row=i, column=2).data_type,
                                            ws.cell(row=i, column=3).data_type, ws.cell(row=i, column=7).value)
           for i in range(2, ws.max_row + 1)}
    assert got["001"][:3] == ("1", "s", "s") and got["1"][:3] == ("²", "s", "s")
    assert got["ชุดเสา-123456789012345"][0] == "001" and got["001"][3] == 1  # (members: a number)
    assert set(got) == {"001", "1", "ชุดเสา-123456789012345"}


def test_X09_the_table_works_the_beam_lines_out_once(app):
    import structstudio.model.beam_lines as bl
    from structstudio.model.reinforcement import rebar_set_rows
    m = _model(xs=tuple(range(0, 61, 6)), cols=tuple(range(0, 61, 6)))
    for i, x in enumerate(range(0, 60, 6)):
        m.design.beam_reinforcement[f"BS{i}"] = BeamReinforcement(f"BS{i}", "SD40", "SR24", 0.03, {"mid": _zone()})
        m.frames[f"B{x}"].reinforcement = f"BS{i}"
    calls = [0]
    orig = bl.beam_lines

    def counted(*a, **k):
        calls[0] += 1
        return orig(*a, **k)
    bl.beam_lines = counted
    try:
        rows = rebar_set_rows(m)
    finally:
        bl.beam_lines = orig
    assert calls[0] == 1 and len(rows) == 10 and all(r["members"] == 1 for r in rows)


def test_W08_bar_sizes_read_by_the_number_format(app):
    from structstudio.app import numbers
    from structstudio.app import rebar_manager as rm
    from structstudio.app.document import Document
    old = numbers.mode()
    try:
        numbers.set_mode("comma")
        d = rm.RebarSizesDialog(Document(_model()))
        row = list(d.sizes).index("DB16")
        f = d.du.factor("section_dim")
        d.table.item(row, 2).setText(f"{0.0165 * f:g}".replace(".", ","))
        assert d.sizes["DB16"].diameter == pytest.approx(0.0165)
        assert d.sizes["DB16"].area == pytest.approx(math.pi * 0.0165 ** 2 / 4)
        d.table.item(row, 2).setText("1,2,3")
        assert "not a number" in d.error.text() and d.table.item(row, 2).text() == "1,2,3"  # (kept to put right)
    finally:
        numbers.set_mode(old)


def test_add_and_copy_pick_the_members_in_the_model_as_assign_does(app, request):
    """(2026-12-08) Add in the rebar sets window: the window closes, the beam spans (columns)
    are picked in the model, Enter or right-click - a new set on them, and the window opens
    on it; the section drawn is the members' own (no section to choose)."""
    from structstudio.app.document import Document
    from structstudio.app.mainwindow import MainWindow
    from structstudio.app import reinforcement_dialogs as rd
    m = _model(xs=(0, 6, 12), cols=(0, 6, 12))
    m.frames["B6"].section = "G40x80"
    w = MainWindow(Document(m))

    def _close():
        w.doc.dirty = False
        w.close()
        w.deleteLater()
    request.addfinalizer(_close)
    opened = []
    w.beam_reinforcement_schedule = lambda select=None: opened.append(select)
    d = rd.BeamScheduleDialog(w.doc, w)
    assert not d.section_box.isVisible() and not d.section_box.isVisibleTo(d)
    d.add()
    assert d.result() == QtWidgets.QDialog.Accepted and w._pending_assign is not None
    assert not w.state.frames  # (picked anew)
    w.state.set_selection(["B6"])
    assert w.run_pending_assign()  # (Enter / right-click)
    assert opened and opened[0] in w.doc.model.design.beam_reinforcement
    new = opened[0]
    assert w.doc.model.frames["B6"].reinforcement == new and w.doc.model.frames["B0"].reinforcement is None
    # the window on it: each section drawn in the members' own section (G40x80), none chosen
    d2 = rd.BeamScheduleDialog(w.doc, w, new)
    assert d2._position_sections() and set(d2._position_sections().values()) == {"G40x80"}
    assert list(d2.panels) == ["mid", "interior", "end"]  # (B6 is an end span)
    assert all(d2.panels[p].view.shape["b"] == pytest.approx(0.4) for p in d2.panels)
    # Copy: the bars of the set shown, on other members picked
    d2.panels["mid"].top.extra.setValue(3)
    d2.copy_mark()
    w.state.set_selection(["B0"])
    w.run_pending_assign()
    copy_name = opened[-1]
    r0 = w.doc.model.design.beam_reinforcement
    assert copy_name != new and w.doc.model.frames["B0"].reinforcement == copy_name
    assert zone_for(r0[copy_name], "mid").top.total() == zone_for(r0[new], "mid").top.total() == 5
    # nothing picked: nothing added (and said)
    told = []
    import structstudio.app.menu_commands as mc
    orig = mc.QtWidgets.QMessageBox.information
    mc.QtWidgets.QMessageBox.information = lambda *a, **k: told.append(a[2])
    request.addfinalizer(lambda: setattr(mc.QtWidgets.QMessageBox, "information", orig))
    rd.BeamScheduleDialog(w.doc, w, new).add()
    n = len(w.doc.model.design.beam_reinforcement)
    w.state.set_selection(["C0"])  # (a column, not a beam)
    w.run_pending_assign()
    assert len(w.doc.model.design.beam_reinforcement) == n and told and "No concrete beam" in told[0]


def _stack_model(storeys=3):
    """_model with the columns at x = 0 and 6 going up ``storeys`` storeys (C, U, V ...)."""
    m = _model(xs=(0, 6), cols=(0, 6))
    names = ["C", "U", "V", "W"]
    for x in (0, 6):
        below = f"P{x}"
        for k in range(1, storeys):
            top = f"R{x}_{k}"
            m.points[top] = Point(top, x, 0, 3 * (k + 1))
            m.frames[f"{names[k]}{x}"] = Frame(f"{names[k]}{x}", below, top, "C40", type="Column", story=f"S{k + 1}")
            below = top
    return m


def _window(request, m):
    from structstudio.app.document import Document
    from structstudio.app.mainwindow import MainWindow
    w = MainWindow(Document(m))

    def _close():
        w.doc.dirty = False
        w.close()
        w.deleteLater()
    request.addfinalizer(_close)
    return w


def test_add_rebar_works_as_assign_beams_by_span_columns_each(app, request):
    """(2026-12-09) Design > Concrete Frame Design: Add/Edit Beam Rebar opens the bars of the
    selected beams' spans, Add/Edit Column Rebar those of the selected columns (one above the
    other) - a property of the members, no rebar sets; the members selected first, or picked
    after (Enter / right-click).  (On purpose: beams and columns had rebar sets until
    2026-12-09.)"""
    from structstudio.app import menus
    from structstudio.app import beam_rebar_dialog as brd
    from structstudio.app import column_rebar_dialog as crd
    m = _stack_model(2)
    w = _window(request, m)
    labels = [e[0] for e in menus._rebar_items() if isinstance(e, tuple)]
    # (2026-12-10, on purpose: Show Rebar in 3D added; Rebar Table taken off; Show Rebar in
    # Windows called Show Rebar Labels; 2026-12-16: Interaction Diagram added; 2026-12-22, on purpose
    # (owner): the rebar commands moved to the Detailing menu with Add/Edit Wall Rebar, the Interaction
    # Diagram kept in Design > Concrete Frame Design)
    assert labels == ["Add/Edit Beam Rebar...", "Add/Edit Column Rebar...", "Add/Edit Wall Rebar...",
                      "Copy Beam Rebar to Other Beams...", "Copy Column Rebar to Other Columns...",
                      "Remove Rebar from Selection", "Show Rebar Labels", "Show Rebar in 3D...", "More Rebar Commands"]
    assert [e[0] for e in menus._concrete_frame_design() if isinstance(e, tuple)][2] == "Interaction Diagram..."
    seen = []
    ob, oc = brd.BeamRebarDialog.exec, crd.ColumnRebarDialog.exec
    brd.BeamRebarDialog.exec = lambda self: (seen.append([sp.frames for sp in self.spans]), self.accept(), 1)[2]
    crd.ColumnRebarDialog.exec = lambda self: (seen.append(list(self.columns)), self.accept(), 1)[2]
    try:
        w.state.set_selection(["B0"])
        w.add_beam_rebar()
        assert seen[-1] == [["B0"]] and w.doc.model.frames["B0"].rebar is not None
        assert not w.doc.model.design.beam_reinforcement
        w.state.set_selection([])
        w.add_column_rebar()
        assert w._pending_assign is not None
        w.state.set_selection(["U0", "C0"])
        w.run_pending_assign()
        assert seen[-1] == ["C0", "U0"]
        fr = w.doc.model.frames
        assert fr["C0"].rebar is not None and fr["U0"].rebar is not None and fr["C0"].reinforcement is None
        assert not w.doc.model.design.column_reinforcement
    finally:
        brd.BeamRebarDialog.exec, crd.ColumnRebarDialog.exec = ob, oc


def test_column_rebar_window_one_stack_copy_and_remove(app, request):
    """(2026-12-09) Add/Edit Column Rebar: columns one above the other in one stack (else told
    why); a column without bars starts from the one below; lo of ACI 318-19 18.7.5.1 for the
    closer ties; Copy Column Rebar to columns of the same size only; Remove takes them off; the
    column rebar sets of earlier versions become each column's bars.  (On purpose: replaces the
    column rebar set flows.)"""
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    from structstudio.model.column_rebar import (ColumnRebar, column_problems, column_rows, convert_column_sets,
                                                 end_length_lo, own_bars, auto_tag_columns)
    m = _stack_model(3)
    w = _window(request, m)
    doc = w.doc
    # (2026-12-11, on purpose: the whole column is shown - storeys with one between them are fine)
    dg = ColumnRebarDialog(doc, ["C0", "V0"])
    assert dg.columns == ["C0", "U0", "V0"] and dg.picked == ["C0", "V0"] and not dg.gets_bars("U0")
    dg.reject()
    with pytest.raises(ValueError, match="2 column stacks"):
        ColumnRebarDialog(doc, ["C0", "C6"])
    with pytest.raises(ValueError, match="No concrete column"):
        ColumnRebarDialog(doc, ["B0"])
    d = ColumnRebarDialog(doc, ["C0"])
    t = d.tab_of["C0"]
    t.bar_size.set_size("DB16")
    t.bars_2.setValue(4)
    t.closer.setChecked(True)
    t._lo()
    assert t.end_length.model_value() == pytest.approx(end_length_lo(doc.model, "C0")) == pytest.approx(0.45)
    d.accept()
    c0 = own_bars(doc.model.frames["C0"])
    assert c0.bar_size == "DB16" and c0.bars_2 == 4 and c0.tie_spacing_end > 0
    d = ColumnRebarDialog(doc, ["U0"])  # (starts from the column below)
    assert d.tab_of["U0"].bar_size.size() == "DB16" and d.tab_of["U0"].bars_2.value() == 4
    d.reject()
    # copy: the same size only
    doc.model.frames["C6"].section = "C40"
    doc.model.frames["U6"].section = "G40x80"
    w.state.set_selection(["C0"])
    w.copy_column_rebar()
    w.state.set_selection(["C6", "U6"])
    w.run_pending_assign()
    assert own_bars(doc.model.frames["C6"]).bar_size == "DB16" and own_bars(doc.model.frames["U6"]) is None
    assert [r["column"] for r in column_rows(doc.model)] == ["C0", "C6"]
    assert auto_tag_columns(doc.model) == 2 and own_bars(doc.model.frames["C0"]).label == "C1" == \
        own_bars(doc.model.frames["C6"]).label
    # (2026-12-09, on purpose: seismic detailing on by default - its spacing warnings are tested apart)
    assert not [p for p in column_problems(doc.model) if p[1] != "REBAR_SEISMIC_SPACING"]
    own_bars(doc.model.frames["C6"]).bars_2 = 12
    assert "REBAR_BARS_DONT_FIT" in {c for _s, c, _m, _f in column_problems(doc.model)}
    w.state.set_selection(["C6"])
    w.remove_rebar()
    assert doc.model.frames["C6"].rebar is None
    # the sets of earlier versions
    m2 = _stack_model(2)
    m2.design.column_reinforcement["CS1"] = ColumnReinforcement("CS1", "SD40", "SR24", 0.04, "DB20", 3, 3, 8, "RB9",
                                                                2, 2, 0.15, label="C9", locked=False)
    m2.frames["C0"].reinforcement = m2.frames["U0"].reinforcement = "CS1"
    res = convert_column_sets(m2)
    assert res["columns"] == 2 and not m2.design.column_reinforcement
    r = own_bars(m2.frames["U0"])
    assert isinstance(r, ColumnRebar) and r.bar_size == "DB20" and r.label == "C9" and not r.locked


def test_rebar_set_labels_say_na_for_concrete_members_without_a_set():
    """(2026-12-09) Show Rebar Sets in Windows: every concrete beam / column is labelled - its set,
    or N.A when it has none; members of another material get no label."""
    from structstudio.app.scene import NO_REBAR_SET, build_rebar_set_labels
    from structstudio.model.reinforcement import is_concrete_frame
    m = _model(xs=(0, 6, 12), cols=(0, 6, 12))
    concrete = [n for n, f in m.frames.items() if f.type in ("Beam", "Column") and is_concrete_frame(m, n)]
    assert concrete and NO_REBAR_SET == "N.A"
    acts = build_rebar_set_labels(m)
    assert set(acts) == {"rebar_none"}
    lab = acts["rebar_none"]
    hier = lab.GetMapper().GetInputAlgorithm()  # (the label hierarchy over the points and texts)
    arr = hier.GetInputDataObject(0, 0).GetPointData().GetAbstractArray("labels")
    assert arr.GetNumberOfValues() == len(concrete)
    assert {arr.GetValue(i) for i in range(arr.GetNumberOfValues())} == {"N.A"}
    # only the frames asked for
    assert build_rebar_set_labels(m, frames=set()) == {}


def test_rebar_set_windows_show_and_change_the_members_section_and_make_a_new_one(app):
    """(2026-12-09) The beam window names the section of the set's beams and gives another to all
    of them (on OK - a change of the model); New Section... makes one the project lacks (from the
    one shown) and gives it; the column window does the same for the storey picked."""
    from structstudio.app.document import Document
    from structstudio.app import reinforcement_dialogs as rd
    from structstudio.app import section_manager as sm
    m = _model()
    m.add_frame_section(FrameSection("B30x70", material="C28", shape="Rectangular", t3=0.7, t2=0.3))
    m.design.beam_reinforcement["BS1"] = BeamReinforcement("BS1", "SD40", "SR24", 0.03,
                                                           {"mid": _zone(), "interior": _zone(), "end": _zone()},
                                                           corner_top="DB16", corner_bottom="DB16")
    m.design.column_reinforcement["CS1"] = ColumnReinforcement("CS1", "SD40", "SR24", 0.04, "DB20", 3, 3, 8, "RB9",
                                                               2, 2, 0.15)
    for n in ("B0", "B6"):
        m.frames[n].reinforcement = "BS1"
    m.frames["C0"].reinforcement = "CS1"
    doc = Document(m)
    d = rd.BeamScheduleDialog(doc, select="BS1")
    assert d.beam_section.currentData() == "B30x60" and "2 beam(s) now" in d.beam_section_note.text()
    assert d.beam_section.findData("C40") < 0  # (a column size not offered for beams)
    d.beam_section.setCurrentIndex(d.beam_section.findData("B30x70"))
    d._beam_section_chosen()
    assert d.section_changes == {"B0": "B30x70", "B6": "B30x70"} and "changed here from B30x60" in \
        d.beam_section_note.text()
    assert doc.model.frames["B0"].section == "B30x60"  # (not before OK)
    # New Section...: the form starts from the section shown; its section is stored and given
    seen = {}

    def fake_exec(self):
        seen["start"] = (self.sec.t3, self.sec.t2, self.name.text())
        out = copy.deepcopy(self.sec)
        out.t3, out.name = 0.8, "B30x80"
        out.update_properties()
        self.result_section = out
        return QtWidgets.QDialog.Accepted
    orig = sm.ShapeSectionDialog.exec
    sm.ShapeSectionDialog.exec = fake_exec
    try:
        d._beam_new_section()
    finally:
        sm.ShapeSectionDialog.exec = orig
    assert seen["start"][:2] == (0.7, 0.3) and seen["start"][2] != "B30x70"
    assert "B30x80" in doc.model.frame_sections and d.section_changes == {"B0": "B30x80", "B6": "B30x80"}
    assert d.beam_section.currentData() == "B30x80"
    d.accept()
    assert [doc.model.frames[n].section for n in ("B0", "B6")] == ["B30x80", "B30x80"]
    assert doc.model.frames["B0"].reinforcement == "BS1"
    # back to the old section: no change kept
    d = rd.BeamScheduleDialog(doc, select="BS1")
    d.beam_section.setCurrentIndex(d.beam_section.findData("B30x80"))
    d._beam_section_chosen()
    assert d.section_changes == {}
    d.reject()
    # the column window: the storey's section named; New Section... gives this storey a new size
    c = rd.ColumnScheduleDialog(doc, select="CS1")
    assert "section C40" in c.storey_label.text()

    def col_exec(self):
        out = copy.deepcopy(self.sec)
        out.t3 = out.t2 = 0.5
        out.name = "C50"
        out.update_properties()
        self.result_section = out
        return QtWidgets.QDialog.Accepted
    sm.ShapeSectionDialog.exec = col_exec
    try:
        c._storey_new_section()
    finally:
        sm.ShapeSectionDialog.exec = orig
    assert c.section_changes == {"C0": "C50"} and "changed here from C40" in c.storey_label.text()
    c.accept()
    assert doc.model.frames["C0"].section == "C50" and doc.model.frames["C6"].section == "C40"


def test_rebar_labels_off_takes_the_na_labels_away_too(app, request):
    """(2026-12-11) Show Rebar Labels turned off: every rebar label goes - the "N.A" of the
    concrete members without bars too (they stayed: their actor was not in the labels layer)."""
    from structstudio.app import scene
    m = _stack_model(2)
    w = _window(request, m)
    for k in ("rebar_locked", "rebar_unlocked", "rebar_none"):
        assert scene.model_layer_of(k) == "labels"
    rebar_keys = {"rebar_locked", "rebar_unlocked", "rebar_none"}

    vp = next(v for v in w.views.viewports if v.config.kind == "3d")
    vp._build_scene()  # (the 3-D window's model drawn, as on screen)

    def shown():
        return set(vp._scene_keys) & rebar_keys
    w.toggle_rebar_set_labels()  # (on: through the same path as the menu - the labels layer again)
    vp._build_layer("labels")
    assert "rebar_none" in shown()
    w.toggle_rebar_set_labels()  # (off)
    vp._build_layer("labels")
    assert shown() == set()


def test_rebar_toolbar_on_top(app, request):
    """(2026-12-11) The top toolbar's Rebar group: a button for beams and one for columns - a
    click opens Add/Edit ... Rebar, the arrow the rest (copy, remove, lock, unlock) - Rebar
    Labels on / off (pressed while shown, as the menu) and Show Rebar in 3D."""
    from PySide6 import QtCore
    m = _stack_model(2)
    w = _window(request, m)
    tb = w.rebar_toolbar
    assert w.toolBarArea(tb) == QtCore.Qt.TopToolBarArea
    beam, col = w.rebar_buttons["beam"], w.rebar_buttons["column"]
    assert beam.defaultAction() is w.menu_actions["design.concrete.add_beam"]
    assert col.defaultAction() is w.menu_actions["design.concrete.add_column"]
    names = [a.text() for a in beam.menu().actions()]
    assert names == ["Copy Beam Rebar to Other Beams...", "Remove Rebar from Selection", "Lock Rebar of Selection",
                     "Unlock Rebar of Selection"]
    assert [a.text() for a in col.menu().actions()][0] == "Copy Column Rebar to Other Columns..."
    called = []
    w.menu_actions["design.concrete.copy_beam"].triggered.disconnect()
    w.menu_actions["design.concrete.copy_beam"].triggered.connect(lambda: called.append("copy"))
    beam.menu().actions()[0].trigger()
    assert called == ["copy"]
    # Rebar Labels: pressed with the option, both ways
    assert not w.act_rebar_labels.isChecked()
    w.act_rebar_labels.trigger()
    assert all(v.display_options.rebar_sets for v in w.views.viewports)
    w.toggle_rebar_set_labels()  # (the menu: the button follows)
    assert not w.act_rebar_labels.isChecked()
    acts = [a for a in tb.actions()]
    assert w.menu_actions["design.concrete.rebar_3d"] in acts and w.act_rebar_labels in acts
