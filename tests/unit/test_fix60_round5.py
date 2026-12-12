"""The 60-item list of 12 Dec 2026, fifth round: the detailing of the bars (group 5).

The models under tests/data/fix60/detail are the reviewer's, unchanged.  Independent answers
are in each test (the section's own outline, the reviewer's control of the rectangle, the
length formula written out).
"""
import copy
import csv
import io
import math
import os
from pathlib import Path

import numpy as np
import pytest

from structstudio import Model
from structstudio.model import FrameSection

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

DETAIL = Path(__file__).parents[1] / "data" / "fix60" / "detail"
UNITS = ("kN m", "N mm", "kip ft")


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def two_storey() -> Model:
    return Model.from_json(str(DETAIL / "input-two-storey.ssj.json"))


def doc_of(model):
    from structstudio.app.document import Document
    return Document(model)


def checks_of(dialog):
    return [(x.get("severity"), x["text"]) for x in dialog.checks.items]


# ------------------------------------------------------------------ CD05
def _entry(standard, name):
    from structstudio.catalog import rebar_catalog
    return next(e for e in rebar_catalog()[standard] if e.name == name)


@pytest.mark.parametrize("unit", UNITS)
def test_cd05_the_nominal_mass_of_the_catalog_stays_with_the_size(unit):
    """ASTM #4: 12.7 mm, 129 mm2, 0.994 kg/m in the catalog (the standard's nominal values);
    area x 7850 kg/m3 would be 1.013."""
    from structstudio.model.properties import rebar_mass
    e = _entry("ASTM A615", "#4")
    assert (e.diameter, e.area, e.mass) == (12.7, 129.0, 0.994)
    m = two_storey().convert_units(unit)
    size = e.rebar_size(m.units)
    assert rebar_mass(size, m.units) == (0.994, True)
    assert 129e-6 * 7850 == pytest.approx(1.01265)  # (what went out before: not the nominal mass)


@pytest.mark.parametrize("unit", UNITS)
def test_cd05_table_and_export_give_the_nominal_mass(app, unit):
    from structstudio.app.rebar_manager import RebarSizesDialog
    from structstudio.catalog import rebar_csv
    d = doc_of(two_storey().convert_units(unit))
    w = RebarSizesDialog(d)
    w.add_entries([_entry("ASTM A615", "#4")])
    i = list(w.sizes).index("#4")
    assert w.table.item(i, 4).text() == "0.994"
    row = next(r for r in csv.DictReader(io.StringIO(rebar_csv(list(w.sizes.values()), d.model.units)))
               if r["name"] == "#4")
    assert (row["diameter"], row["area"], row["mass"], row["mass_source"]) == ("12.7", "129", "0.994", "nominal")
    assert float(row["mass"]) * 1000 == pytest.approx(994.0)  # (1000 m of it: 994 kg, not 1013)


@pytest.mark.parametrize("unit", UNITS)
def test_cd05_mass_kept_through_ok_save_open_and_a_change_of_units(app, tmp_path, unit):
    from structstudio.app.rebar_manager import RebarSizesDialog
    from structstudio.model.properties import rebar_mass
    d = doc_of(two_storey().convert_units(unit))
    w = RebarSizesDialog(d)
    w.add_entries([_entry("ASTM A615", "#4"), _entry("JIS G3112", "D16")])
    w._ok()
    path = tmp_path / "sizes.ssj.json"
    d.save(str(path))
    back = Model.from_json(str(path))
    assert rebar_mass(back.rebar_sizes["#4"], back.units) == (0.994, True)
    jis = _entry("JIS G3112", "D16")
    assert rebar_mass(back.rebar_sizes["D16"], back.units) == (jis.mass, True)
    for other in UNITS:
        conv = back.convert_units(other)
        assert rebar_mass(conv.rebar_sizes["#4"], conv.units) == (0.994, True)


def test_cd05_a_size_without_a_nominal_mass_says_it_is_worked_out(app):
    from structstudio.app.rebar_manager import RebarSizesDialog
    from structstudio.catalog import read_rebar, rebar_csv
    d = doc_of(two_storey())
    w = RebarSizesDialog(d)
    w.add()  # (a size of the user's own: 12 mm, no nominal mass)
    name = [n for n in w.sizes if n.startswith("Bar")][0]
    i = list(w.sizes).index(name)
    worked = math.pi * 0.012 ** 2 / 4 * 7850
    assert w.table.item(i, 4).text() == f"{worked:.3g} *"
    assert not w.mass_note.isHidden() and "7850" in w.mass_note.text()
    text = rebar_csv(list(w.sizes.values()), d.model.units)
    row = next(r for r in csv.DictReader(io.StringIO(text)) if r["name"] == name)
    assert row["mass_source"].startswith("area") and float(row["mass"]) == pytest.approx(worked, rel=1e-3)
    again = {e.name: e for e in read_rebar(text)}
    assert again[name].mass is None  # (a mass this program worked out does not come back as nominal)


def test_cd05_a_new_diameter_or_area_drops_the_nominal_mass(app):
    from structstudio.app.rebar_manager import RebarSizesDialog
    for col, typed in ((2, "13"), (3, "130")):
        d = doc_of(two_storey())
        d.model.display_units.update(section_dim="mm", section_area="mm^2")
        w = RebarSizesDialog(d)
        w.add_entries([_entry("ASTM A615", "#4")])
        i = list(w.sizes).index("#4")
        assert w.sizes["#4"].mass == 0.994
        w.table.item(i, col).setText(typed)
        assert w.sizes["#4"].mass is None and w.sizes["#4"].standard == ""
        assert w.table.item(list(w.sizes).index("#4"), 4).text().endswith(" *")


def test_cd05_the_mass_of_a_supplier_file_is_kept(app):
    from structstudio.catalog import read_rebar, rebar_csv
    entries = read_rebar("standard,name,diameter,area,mass\nQA,Valid16,16,201.1,1.579\nQA,NoMass,10,78.5,\n")
    m = two_storey()
    sizes = [e.rebar_size(m.units) for e in entries]
    rows = {r["name"]: r for r in csv.DictReader(io.StringIO(rebar_csv(sizes, m.units)))}
    assert (rows["Valid16"]["mass"], rows["Valid16"]["mass_source"]) == ("1.579", "nominal")
    assert rows["NoMass"]["mass_source"].startswith("area")
    assert float(rows["NoMass"]["mass"]) == pytest.approx(78.5e-6 * 7850, rel=1e-3)


def test_cd05_a_file_with_a_mass_that_is_no_mass_is_told(tmp_path):
    m = two_storey()
    m.rebar_sizes["DB16"].mass = -1.0
    codes = [(i.code, i.message) for i in m.validate() if i.code == "REBAR_SIZE"]
    assert codes and "mass" in codes[0][1]


def test_cd05_control_a_file_from_before_has_no_nominal_mass():
    """The reviewer's models were saved before sizes carried a mass: they open, and their
    masses are the worked-out ones."""
    m = two_storey()
    assert all(getattr(s, "mass", None) is None for s in m.rebar_sizes.values())
    assert not [i for i in m.validate() if i.code == "REBAR_SIZE"]


# ------------------------------------------------------------------ CD07
def _other_material(m, kind):
    """U0 and RoofBeam of a section of a ``kind`` material, the same size as the concrete ones."""
    if kind == "Aluminum":
        mat = copy.deepcopy(m.materials["S275"])
        mat.name, mat.type = "A6061", "Aluminum"
        m.materials[mat.name] = mat
    name = "S275" if kind == "Steel" else "A6061"
    for frame, like, sec in (("U0", "C40", "X-col"), ("RoofBeam", "B30x60", "X-beam")):
        src = m.frame_sections[like]
        m.add_frame_section(FrameSection.rectangular(sec, name, src.t3, src.t2))
        m.frames[frame].section = sec
        m.frames[frame].rebar = None
    return m


@pytest.mark.parametrize("kind", ["Steel", "Aluminum"])
def test_cd07_column_bars_are_not_copied_onto_another_material(kind):
    from structstudio.model.column_rebar import copy_to_columns
    m = _other_material(two_storey(), kind)
    res = copy_to_columns(m, "C0", ["U0"])
    assert res["done"] == [] and m.frames["U0"].rebar is None
    assert res["skipped"] == [("U0", f"not concrete ({kind} {'S275' if kind == 'Steel' else 'A6061'})")]


@pytest.mark.parametrize("kind", ["Steel", "Aluminum"])
def test_cd07_beam_bars_are_not_copied_onto_another_material(kind):
    from structstudio.model.beam_rebar import copy_to_spans, read_span, spans_of
    m = _other_material(two_storey(), kind)
    src = spans_of(m, ["B0"])[0][0]
    target = spans_of(m, ["RoofBeam"])[0][0]
    res = copy_to_spans(m, src, [target])
    assert res["done"] == [] and read_span(m, target) is None and m.frames["RoofBeam"].rebar is None
    assert [(t.frames, why) for t, why in res["skipped"]] == \
        [(target.frames, f"not concrete ({kind} {'S275' if kind == 'Steel' else 'A6061'})")]


def test_cd07_mixed_targets_only_the_concrete_ones_of_the_size_get_bars():
    from structstudio.model.column_rebar import copy_to_columns, own_bars
    m = _other_material(two_storey(), "Steel")
    m.add_frame_section(FrameSection.rectangular("C45", "C28", 0.45, 0.45))  # (wider by 50 mm)
    m.frames["C6"].section = "C45"
    m.frames["U6"].rebar = None  # (concrete, the same size, no bars yet)
    before = copy.deepcopy(own_bars(m.frames["C6"]))
    res = copy_to_columns(m, "C0", ["U0", "C6", "U6"])
    assert res["done"] == ["U6"] and own_bars(m.frames["U6"]).bar_size == own_bars(m.frames["C0"]).bar_size
    assert dict(res["skipped"]) == {"U0": "not concrete (Steel S275)",
                                    "C6": "another size (C45; the bars are of C40)"}
    assert m.frames["U0"].rebar is None and own_bars(m.frames["C6"]) == before  # (the skipped: as they were)


def test_cd07_undo_and_redo_never_leave_bars_on_the_steel_member():
    from structstudio.model.column_rebar import copy_to_columns, own_bars
    d = doc_of(_other_material(two_storey(), "Steel"))
    d.model.frames["U6"].rebar = None
    d.edit_design(lambda model: copy_to_columns(model, "C0", ["U0", "U6"]), "design")
    assert own_bars(d.model.frames["U6"]) is not None and d.model.frames["U0"].rebar is None
    d.undo()
    assert d.model.frames["U6"].rebar is None and d.model.frames["U0"].rebar is None
    d.redo()
    assert own_bars(d.model.frames["U6"]) is not None and d.model.frames["U0"].rebar is None
    steel = doc_of(_other_material(two_storey(), "Steel"))
    undo = len(steel._undo)
    steel.edit_design(lambda model: copy_to_columns(model, "C0", ["U0"]), "design")
    assert len(steel._undo) == undo and not steel.dirty  # (nothing copied: no step, nothing to save)
    from structstudio.model.checks import geometry_issues
    assert not [i for i in geometry_issues(steel.model) if i.code == "REBAR_SET_NOT_CONCRETE"]


def test_cd07_control_concrete_of_the_same_size_is_copied_as_before():
    from structstudio.model.beam_rebar import copy_to_spans, read_span, spans_of
    from structstudio.model.column_rebar import copy_to_columns, own_bars
    m = two_storey()
    m.frames["U0"].rebar = None
    assert copy_to_columns(m, "C0", ["U0"]) == {"done": ["U0"], "skipped": []}
    assert own_bars(m.frames["U0"]).bars_2 == own_bars(m.frames["C0"]).bars_2
    src, target = spans_of(m, ["B0"])[0][0], spans_of(m, ["RoofBeam"])[0][0]
    m.frames["RoofBeam"].rebar = None
    res = copy_to_spans(m, src, [target])
    assert len(res["done"]) == 1 and not res["skipped"] and read_span(m, target) is not None


# ------------------------------------------------------------------ CD01
def _outline(m, frame):
    """The concrete outline of a beam's section in (y across, z down from the top) metres -
    worked out here from the section's own dimensions, not from the program's profile."""
    s = m.frame_sections[m.frames[frame].section]
    L = m.units.factor("length")
    h, b = s.t3 * L, s.t2 * L
    if s.shape == "Concrete Tee":
        return lambda y, down: abs(y) <= (b / 2 if down <= s.tf * L else s.tw * L / 2) and 0 <= down <= h
    return lambda y, down: abs(y) <= b / 2 and 0 <= down <= h


def _mid_bars(m, frame="B0", x_m=3.0):
    """(y, z) in metres of every longitudinal bar of ``frame`` where it crosses x = x_m, and
    (half width of the ties' axes, their length) near there."""
    from structstudio.app.rebar_3d import model_bars
    L = m.units.factor("length")
    bars = model_bars(m, [frame])
    at = []
    for pts, db, _owner, _size in bars.long:
        pts = pts * L
        for p, q in zip(pts, pts[1:]):
            if min(p[0], q[0]) < x_m < max(p[0], q[0]):
                x = p + (q - p) * (x_m - p[0]) / (q[0] - p[0])
                at.append((float(x[1]), float(x[2]), db))
    ties = [(float(np.abs((p * L)[:, 1]).max()), float(np.linalg.norm(np.diff(p * L, axis=0), axis=1).sum()), db)
            for p, db, _o, _s in bars.tie if abs((p * L)[:, 0].mean() - x_m) < 0.2]
    return at, ties


def _tee_and_rectangle():
    tee = Model.from_json(str(DETAIL / "CD01-Tee.ssj.json"))
    rect = copy.deepcopy(tee)
    rect.frames["B0"].section = "B30x60"
    return tee, rect


@pytest.mark.parametrize("unit", UNITS)
def test_cd01_every_bar_of_the_tee_lies_in_its_concrete(unit):
    """Flange 1200, web 300, depth 600, flange 120 thick, cover 30, RB9 stirrups, DB16: at
    mid-span the bottom bars are in the web (|y| <= 150 mm) with their cover - they were at
    +-550.071 mm, 400.071 mm outside the web."""
    tee, _rect = _tee_and_rectangle()
    m = tee.convert_units(unit)
    inside = _outline(m, "B0")
    top = max(p.z for p in m.points.values() if p.name in ("P0", "P6")) * m.units.factor("length")
    bars, ties = _mid_bars(m)
    assert len(bars) == 4 and ties
    for y, z, db in bars:
        for side in (-1, 1):  # (both faces of the bar, not only its axis)
            assert inside(y + side * db / 2, top - z), (y, z)
    bottom = sorted(y for y, z, _d in bars if z == min(z_ for _y, z_, _d2 in bars))
    assert bottom == pytest.approx([-0.100071, 0.100071], abs=2e-6)
    for half, _length, dt in ties:
        assert half + dt / 2 == pytest.approx(0.150 - 0.030, abs=1e-6)  # (30 mm of cover to the web's face)


@pytest.mark.parametrize("unit", UNITS)
def test_cd01_the_stirrup_of_the_tee_is_the_web_s_as_long_as_the_rectangle_s(unit):
    """The reviewer's control: the stirrup of the 300 x 600 rectangle is 1.705536 m; the tee's
    was 3.505536 m (1.800 m more = 2 x (1.20 - 0.30))."""
    tee, rect = _tee_and_rectangle()
    lengths = {}
    for key, model in (("tee", tee), ("rect", rect)):
        _bars, ties = _mid_bars(model.convert_units(unit))
        lengths[key] = sorted({round(length, 6) for _h, length, _d in ties})
    assert lengths["rect"] == [1.705536]
    assert lengths["tee"] == lengths["rect"]


def test_cd01_a_beam_turned_in_plan_keeps_the_same_cage():
    """The member turned 37 degrees about Z: the same distances from its own axis."""
    from structstudio.app.rebar_3d import model_bars
    tee, _rect = _tee_and_rectangle()
    ang = math.radians(37)
    for p in tee.points.values():
        p.x, p.y = p.x * math.cos(ang) - p.y * math.sin(ang), p.x * math.sin(ang) + p.y * math.cos(ang)
    bars = model_bars(tee, ["B0"])
    across = np.array([-math.sin(ang), math.cos(ang), 0.0])
    off = sorted({round(float(abs(np.dot(p[len(p) // 2], across))), 6) for p, _d, _o, _s in bars.long})
    assert off == [0.100071]
    assert {round(float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()), 6) for p, _d, _o, _s in bars.tie} == {1.705536}


def test_cd01_form_fit_check_and_3d_use_one_width(app):
    from structstudio.app.beam_rebar_dialog import BeamRebarDialog
    from structstudio.model.reinforcement import cage_width, section_shape
    tee, rect = _tee_and_rectangle()
    assert cage_width(tee, "T1200x600-w300") == pytest.approx(0.30)
    assert cage_width(rect, "B30x60") == pytest.approx(0.30)
    assert section_shape(tee, "T1200x600-w300")["b"] == pytest.approx(0.30)
    w = BeamRebarDialog(doc_of(tee), ["B0"])
    shape = w._shape("T1200x600-w300")
    assert (shape["b"], shape["bf"]) == pytest.approx((0.30, 1.20))
    w.reject()


def test_cd01_a_beam_framing_into_a_tee_girder_sees_its_web():
    """The support a beam finds in a T girder is the girder's web: the hooks of its bars stay
    in the web (they were taken to the flange's edge)."""
    from structstudio.app.reinforcement_dialogs import support_geometry
    from structstudio.model.beam_lines import beam_lines
    m = two_storey()
    m.add_frame_section(FrameSection.from_shape("Concrete Tee", "T", "C28", t3=0.60, t2=1.20, tf=0.12, tw=0.30))
    m.add_point(0.0, 3.0, 3.0, name="GA")
    m.add_point(0.0, -3.0, 3.0, name="GB")
    m.add_frame("GA", "P0", "T", name="G1", type="Beam")
    m.add_frame("P0", "GB", "T", name="G2", type="Beam")
    for n in ("C0", "U0"):  # (no column at the joint: the girder is the support)
        m.remove_frame(n) if hasattr(m, "remove_frame") else m.frames.pop(n)
    line = next(ln for ln in beam_lines(m, ["B0"]) if "B0" in ln.frames)
    kind, width, _depth = support_geometry(m, line)[0.0]
    assert kind == "beam" and width == pytest.approx(0.30)


# ------------------------------------------------------------------ CD02
def _no14_columns(lower_n, upper_n):
    """650 x 650 columns, No14 (43 mm) bars: n on each face below / above (3 -> 8 bars)."""
    m = two_storey()
    m.design.concrete_frame.seismic = False
    s = FrameSection.rectangular("C650", "C28", 0.65, 0.65)
    m.add_frame_section(s)
    for n, nb in (("C0", lower_n), ("U0", upper_n)):
        f = m.frames[n]
        f.section = s.name
        r = f.rebar
        r.bar_size, r.bars_2, r.bars_3, r.tie_legs_2, r.tie_legs_3 = "No14", nb, nb, 2, 2
    return m


def _sleeves_and_uppers(m):
    from structstudio.app.rebar_3d import model_bars
    b = model_bars(m, ["C0", "U0"])
    L = m.units.factor("length")
    sleeves = np.array([(p * L).mean(axis=0)[:2] for p, _d, n, _s in b.splice if n == "C0"]).reshape(-1, 2)
    uppers = np.array([(p * L)[0, :2] for p, _d, n, _s in b.long if n == "U0"]).reshape(-1, 2)
    lowers = np.array([(p * L)[-1, :2] for p, _d, n, _s in b.long if n == "C0"]).reshape(-1, 2)
    return sleeves, uppers, lowers


@pytest.mark.parametrize("lower_n, upper_n, pairs, lower_only, upper_only",
                         [(3, 2, 4, 4, 0), (2, 3, 4, 0, 4), (3, 3, 8, 0, 0)])
def test_cd02_a_sleeve_only_where_a_bar_above_is_in_line(lower_n, upper_n, pairs, lower_only, upper_only):
    """8 -> 4 bars drew 8 sleeves, 4 of them 254.5 mm from any bar above."""
    from structstudio.app.rebar_3d import column_joint
    m = _no14_columns(lower_n, upper_n)
    sleeves, uppers, lowers = _sleeves_and_uppers(m)
    assert len(sleeves) == pairs
    gap = np.linalg.norm(sleeves[:, None, :] - uppers[None, :, :], axis=2).min(axis=1)
    assert gap.max() < 1e-9  # (every sleeve on the axis of a bar above)
    j = column_joint(m, "C0", "U0")
    assert (len(j["pairs"]), len(j["lower_only"]), len(j["upper_only"])) == (pairs, lower_only, upper_only)
    assert len(lowers) == (lower_n * 4 - 4) and len(uppers) == (upper_n * 4 - 4)  # (no bar taken away)
    if lower_only:  # (the reviewer's measure: the mid-face bars below, 254.5 mm from a corner bar above)
        assert sorted(round(g * 1000, 1) for g in j["gap"])[-lower_only:] == [254.5] * lower_only


@pytest.mark.parametrize("lower_n, upper_n, said", [
    (3, 2, "4 of 8 bars of C0 have no bar above in line"),
    (2, 3, "4 of 8 bars of U0 have no bar below in line")])
def test_cd02_bars_without_a_partner_are_told_in_checks_form_and_table(app, lower_n, upper_n, said):
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    from structstudio.app.reinforcement_dialogs import rebar_table_rows
    from structstudio.model.checks import geometry_issues
    from structstudio.model.column_rebar import column_rows
    m = _no14_columns(lower_n, upper_n)
    told = [i.message for i in geometry_issues(m) if i.code == "REBAR_COLUMN_SPLICE"]
    assert len(told) == 1 and said in told[0] and "C0 to U0" in told[0]
    w = ColumnRebarDialog(doc_of(m), ["C0", "U0"])
    w.redraw()
    items = checks_of(w)
    w.reject()
    assert [t for sev, t in items if sev == "warning" and said in t]
    assert [t for sev, t in items if sev == "info" and "4 bars in line" in t]
    lap = next(r["lap"] for r in column_rows(m) if r["column"] == "C0")
    assert "to U0 above" in lap and "4 bars in line" in lap and said in lap
    assert any(said in str(v) for row in rebar_table_rows(m) for v in row)  # (the exported table: its rows)


def test_cd02_control_equal_bars_have_nothing_to_tell(app):
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    from structstudio.model.checks import geometry_issues
    m = _no14_columns(3, 3)
    assert not [i for i in geometry_issues(m) if i.code == "REBAR_COLUMN_SPLICE"]
    w = ColumnRebarDialog(doc_of(m), ["C0", "U0"])
    w.redraw()
    items = checks_of(w)
    w.reject()
    assert not [t for sev, t in items if sev == "warning" and "in line" in t]
    assert [t for sev, t in items if "8 bars in line" in t]


def test_cd02_a_joint_is_matched_by_where_the_bars_are_not_by_their_number():
    """The column above turned 90 degrees with other bars on its two faces: paired where
    they meet, in any unit system."""
    from structstudio.app.rebar_3d import column_joint
    m = _no14_columns(3, 3)
    m.frames["U0"].rebar.bars_2 = 2  # (2 on the local-2 faces, 3 on the local-3 faces: 6 bars)
    plain = column_joint(m, "C0", "U0")
    m.frames["U0"].angle = 90.0
    turned = column_joint(m, "C0", "U0")
    for j in (plain, turned):
        assert (len(j["pairs"]), len(j["lower_only"]), len(j["upper_only"])) == (6, 2, 0)
    missing = lambda j: sorted(tuple(np.round(j["lower"][i, :2], 6)) for i in j["lower_only"])
    assert missing(plain) != missing(turned)  # (the other two mid-face bars are left without one)
    for unit in UNITS[1:]:
        k = column_joint(m.convert_units(unit), "C0", "U0")
        assert (len(k["pairs"]), len(k["lower_only"])) == (6, 2)
        assert np.allclose(k["lower"], turned["lower"], atol=1e-9)  # (metres, whatever the units)


# ------------------------------------------------------------------ RD02
def _c14_option():
    return Model.from_json(str(DETAIL / "C28-with-C14-option-before-edit.ssj.json"))


def _choose_section(dialog, frame, section):
    t = dialog.tab_of[frame]
    t.section.setCurrentText(section)
    t.section.activated.emit(t.section.currentIndex())
    dialog.redraw()


def test_rd02_checks_follow_the_section_chosen_before_ok(app):
    """U0 400 x 400 from C28 to C14: ld of DB32 = 400 x 32 / (1.7 sqrt 14) = 2012.320 mm, more
    than half the clear height 1500 mm - said at once, not after OK and a new window."""
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    assert 400 * 32 / (1.7 * math.sqrt(14)) == pytest.approx(2012.320, abs=1e-3)
    d = doc_of(_c14_option())
    saved = d.model.frames["U0"].section
    w = ColumnRebarDialog(d, ["C0", "U0"])
    w.redraw()
    start = checks_of(w)
    assert ("info", "DB16 below, DB32 here: lap 1.42 m, ld of DB32 governs") in start
    assert not [t for _s, t in start if "half the clear height" in t]
    _choose_section(w, "U0", "400x400 C14")
    pending = checks_of(w)
    assert ("info", "DB16 below, DB32 here: lap 2.01 m, ld of DB32 governs") in pending
    assert ("warning", "splice with C0 below: lap 2012 > half the clear height 1500 mm") in pending
    assert not [t for _s, t in pending if "1.42" in t]
    assert d.model.frames["U0"].section == saved  # (nothing written before OK)
    _choose_section(w, "U0", saved)
    assert checks_of(w) == start  # (back to C28: 1.42 m, no warning)
    _choose_section(w, "U0", "400x400 C14")
    w.reject()
    assert d.model.frames["U0"].section == saved and not d.dirty  # (Cancel: the saved section)


def test_rd02_after_ok_and_a_new_window_the_same_lines(app, tmp_path):
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    from structstudio.model.column_rebar import column_splice
    d = doc_of(_c14_option())
    w = ColumnRebarDialog(d, ["C0", "U0"])
    _choose_section(w, "U0", "400x400 C14")
    pending = checks_of(w)
    w.accept()
    assert d.model.frames["U0"].section == "400x400 C14"
    path = tmp_path / "c14.ssj.json"
    d.save(str(path))
    back = doc_of(Model.from_json(str(path)))
    again = ColumnRebarDialog(back, ["C0", "U0"])
    again.redraw()
    assert checks_of(again) == pending
    again.reject()
    assert column_splice(back.model, "C0", "U0")["length"] == pytest.approx(2.012320, abs=1e-6)


def test_rd02_lo_follows_a_larger_section_chosen_before_ok(app):
    """Every number of the window from the same section: lo (the larger of the side, 1/6 of
    the clear height, 450 mm) of a 650 mm column chosen here is 650 mm, not the saved 500."""
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    from structstudio.model.column_rebar import end_length_lo
    m = _c14_option()
    m.add_frame_section(FrameSection.rectangular("C650", "C28", 0.65, 0.65))
    w = ColumnRebarDialog(doc_of(m), ["C0", "U0"])
    saved = max(0.40, 3.0 / 6, 0.45)  # (no beam at its top in this model: the clear height is 3.0 m)
    assert end_length_lo(w.section_model(), "U0") == pytest.approx(saved)
    _choose_section(w, "U0", "C650")
    assert end_length_lo(w.section_model(), "U0") == pytest.approx(0.65)
    assert end_length_lo(w.model, "U0") == pytest.approx(saved)  # (the saved model: untouched)
    t = w.tab_of["U0"]
    if t.end_std.isChecked():
        assert t.end_length.model_value() == pytest.approx(0.65)
    w.reject()


# ------------------------------------------------------------------ RD03
def _mixed_concrete():
    return Model.from_json(str(DETAIL / "same-bars-mixed-fc-nonseismic.ssj.json"))


def test_rd03_the_table_names_the_lap_that_governs_the_joint():
    """DB20 below (C28) and above (C14): the joint's lap is 1.3 x 400 x 20 / (1.7 sqrt 14) =
    1635.010 mm; C0's own row alone said 1156 mm."""
    from structstudio.app.rebar_3d import model_bars
    from structstudio.model.column_rebar import column_rows, column_splice
    assert 1.3 * 400 * 20 / (1.7 * math.sqrt(14)) == pytest.approx(1635.010, abs=1e-3)
    assert 1.3 * 400 * 20 / (1.7 * math.sqrt(28)) == pytest.approx(1156.127, abs=1e-3)
    m = _mixed_concrete()
    sp = column_splice(m, "C0", "U0")
    assert sp["length"] == pytest.approx(1.635010, abs=1e-6) and sp["governs"] == "U0"
    assert sp["own"] == pytest.approx((1.156127, 1.635010), abs=1e-6)
    rows = {r["column"]: r["lap"] for r in column_rows(m)}
    assert rows["C0"] == ("[mm] DB20: ld 889, lap 1156 | to U0 above: lap 1635 mm, lap of U0 governs "
                          "(1156 mm in the other column alone)")
    assert rows["U0"] == "[mm] DB20: ld 1258, lap 1635"  # (each storey's own values: as before)
    b = model_bars(m, ["C0", "U0"])  # (the 3-D bars: the same 1635 mm of overlap)
    lo_top = max(float(p[:, 2].max()) for p, _d, n, _s in b.long if n == "C0")
    up_bot = min(float(p[:, 2].min()) for p, _d, n, _s in b.long if n == "U0")
    assert lo_top - up_bot == pytest.approx(1.635010, abs=1e-6)


def test_rd03_the_form_says_it_too(app):
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    w = ColumnRebarDialog(doc_of(_mixed_concrete()), ["C0", "U0"])
    w.redraw()
    items = checks_of(w)
    w.reject()
    assert items == [("info", "DB20 below, DB20 here: lap 1.64 m, lap of U0 governs (1.16 m in the other column alone)")]


def test_rd03_control_one_concrete_one_lap_nothing_added():
    from structstudio.model.column_rebar import column_rows, column_splice
    m = Model.from_json(str(DETAIL / "lap-equal.ssj.json"))
    sp = column_splice(m, "C0", "U0")
    assert sp["kind"] == "lap" and not sp.get("governs") and sp["own"][0] == sp["own"][1] == sp["length"]
    assert all(" | to " not in r["lap"] for r in column_rows(m) if r["column"] == "C0")


# ------------------------------------------------------------------ RD04
def _steel_above():
    return Model.from_json(str(DETAIL / "input-steel-above.ssj.json"))


def test_rd04_a_steel_column_above_gets_no_dowel_advice(app):
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    from structstudio.app.rebar_3d import model_bars
    m = _steel_above()
    w = ColumnRebarDialog(doc_of(m), ["C0"])
    w.redraw()
    items = checks_of(w)
    w.reject()
    assert items == [("info", "U0 above is not concrete: bars end in the floor")]
    tops = {round(float(p[:, 2].max()), 6) for p, _d, n, _s in model_bars(m, ["C0"]).long if n == "C0"}
    assert len(tops) == 1 and max(tops) < 3.0  # (and the bars do end under the floor's top)


def test_rd04_a_concrete_column_above_without_bars_gets_none_either(app):
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    m = _steel_above()
    m.add_frame_section(FrameSection.rectangular("C30", "C28", 0.30, 0.30))
    m.frames["U0"].section = "C30"
    w = ColumnRebarDialog(doc_of(m), ["C0"])
    w.redraw()
    items = checks_of(w)
    w.reject()
    assert items == [("info", "U0 above has no bars: bars end in the floor")]


def test_rd04_control_two_concrete_columns_with_a_setback_still_get_it(app):
    """RC on RC, the column above 100 mm smaller in all (50 mm a face, < 75 mm): bent 1 in 6;
    200 mm smaller (100 mm a face): bars stop, dowels - ACI 318-19 10.7.4 still told."""
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    from structstudio.model.column_rebar import offset_notes
    m = two_storey()
    m.design.concrete_frame.seismic = False
    for name, side in (("C30", 0.30), ("C20", 0.20)):
        m.add_frame_section(FrameSection.rectangular(name, "C28", side, side))
    m.frames["U0"].section = "C30"
    lines = offset_notes(m, "C0", "U0", "C40", "C30", 1000.0, "mm")
    assert len(lines) == 1 and "bars bent 1 in 6" in lines[0] and "set back 50 mm" in lines[0]
    w = ColumnRebarDialog(doc_of(m), ["C0", "U0"])
    _choose_section(w, "U0", "C20")  # (chosen in the window, not yet saved)
    items = checks_of(w)
    w.reject()
    assert ("info", "U0 above set back 0.1 m (both sides, \u2265 75 mm): bars stop, dowels") in items
    far = offset_notes(m, "C0", "U0", "C40", "C20", 1000.0, "mm")
    assert len(far) == 1 and far[0].endswith("bars stop, dowels (ACI 318-19 10.7.4.2)")


# ------------------------------------------------------------------ P-I
def test_pi_joint_details_name_materials_exact_length_and_room():
    """Special frame, DB20 in C28 both storeys: the lap before rounding is
    1.3 x 400 x 20 / (1.7 sqrt 28) = 1156.127 mm; the room is half the clear height above,
    (3.0 - 0.6) / 2 = 1.2 m."""
    from structstudio.model.column_rebar import splice_detail_lines, splice_details
    m = two_storey()
    d = splice_details(m, "C0", "U0")
    assert d["members"] == ("C0", "U0") and d["kind"] == "lap"
    assert d["exact"] * 1000 == pytest.approx(1156.127, abs=1e-3)
    assert d["room"] == pytest.approx(1.2) and "18.7.4.4" in d["room_rule"]
    lo, up = d["materials"]
    assert (lo["concrete"], lo["fc"], lo["steel"], lo["fy"], lo["size"]) == ("C28", pytest.approx(28.0), "SD40",
                                                                            pytest.approx(400.0), "DB20")
    assert up["concrete"] == "C28" and len(d["in_line"]) == 8 and not d["lower_alone"] and not d["upper_alone"]
    lines = splice_detail_lines(d)
    assert "lap 1156.127 mm before rounding" in lines
    assert "room 1200 mm: half the clear height above (ACI 318-19 18.7.4.4)" in lines
    assert "bars in line 8; alone below 0, above 0" in lines
    for unit in UNITS[1:]:  # (the same joint in other units: the same metres and MPa)
        e = splice_details(m.convert_units(unit), "C0", "U0")
        assert e["exact"] == pytest.approx(d["exact"], rel=1e-9) and e["materials"][0]["fc"] == pytest.approx(28.0)


def test_pi_the_joint_line_shows_its_bars_in_both_sections(app):
    """8 bars below, 4 above (650 x 650, No14 43 mm, cover 40, ties RB9... as the model has
    them): pressed, the 4 corner bars are ringed in both sections and the 4 mid-face bars
    below crossed - at the places the 3-D bars have."""
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    from structstudio.app.rebar_3d import column_joint
    m = _no14_columns(3, 2)
    w = ColumnRebarDialog(doc_of(m), ["C0", "U0"])
    w.redraw()
    t = w.tab_of["U0"]
    assert not t.joint.isHidden() and w.tab_of["C0"].joint.isHidden()  # (C0 has no column below)
    assert t.joint.text().startswith("Joint with C0: mechanical or welded splice") and "4 bars in line" in t.joint.text()
    tip = t.joint.toolTip().split("\n")
    assert "C0: No14, SD40 fy 400 MPa, C28 f'c 28 MPa" in tip and "bars in line 4; alone below 4, above 0" in tip
    assert w.tab_of["C0"].view.marks == [] and w.tab_of["U0"].view.marks == []
    t.joint.click()
    lower, upper = w.tab_of["C0"].view, w.tab_of["U0"].view
    assert sorted(k for _a, _b, k in lower.marks) == ["alone"] * 4 + ["paired"] * 4
    assert [k for _a, _b, k in upper.marks] == ["paired"] * 4
    assert lower.marks_note == "joint with U0: 4 in line, 4 alone (x)" and upper.marks_note == "joint with C0: 4 in line"
    j = column_joint(m, "C0", "U0")  # (the 3-D bars: the same four mid-face bars, about the column's axis)
    axis = j["lower"].mean(axis=0)[:2]
    alone_3d = sorted(tuple(np.round(np.abs(j["lower"][i, :2] - axis), 6)) for i in j["lower_only"])
    alone_form = sorted(tuple(np.round(np.abs([y3, y2]), 6)) for y2, y3, k in lower.marks if k == "alone")
    assert alone_form == alone_3d and {min(a) for a in alone_form} == {0.0}  # (mid-face: on an axis)
    w.tab_of["U0"].bars_2.setValue(3)  # (edited with the joint shown: the rings follow)
    w.tab_of["U0"].bars_3.setValue(3)
    assert [k for _a, _b, k in lower.marks] == ["paired"] * 8 and lower.marks_note == "joint with U0: 8 in line"
    t.joint.click()  # (pressed again: off)
    assert lower.marks == [] and upper.marks == []
    w.reject()


def test_pi_a_row_of_the_checks_about_a_joint_shows_it_too(app):
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    w = ColumnRebarDialog(doc_of(_no14_columns(3, 2)), ["C0", "U0"])
    w.redraw()
    rows = w.joint_items()
    assert rows and all(it["joint"] == ("C0", "U0") for it in rows)
    row = w.checks.table.topLevelItem(w.checks.items.index(rows[0]))
    assert "C0: No14, SD40 fy 400 MPa, C28 f'c 28 MPa" in row.toolTip(1)
    w.checks.table.itemClicked.emit(row, 1)
    assert len(w.tab_of["C0"].view.marks) == 8 and len(w.tab_of["U0"].view.marks) == 4
    w.reject()


def test_pi_a_lap_by_hand_for_a_bar_above_no36_is_said_at_the_field_before_ok(app):
    """No14 is 43 mm (above No. 36, 36.2 mm at most): ACI 318-19 25.5.1.1 permits no lap."""
    from structstudio.app.project_settings_dialog import ProjectSettingsDialog
    from structstudio.model.project_settings import DETAIL_KEYS
    from structstudio.model.reinforcement import LAP_MAX_DB
    d = doc_of(two_storey())
    L = d.model.units.factor("length")
    assert d.model.rebar_sizes["No14"].diameter * L > LAP_MAX_DB > d.model.rebar_sizes["DB32"].diameter * L
    w = ProjectSettingsDialog(d)
    col = 2 + [k for k, _t in DETAIL_KEYS].index("lap")
    row = {r["size"]: i for i, r in enumerate(w._rows)}
    assert w.lap_warn.isHidden()
    w.detail.item(row["DB20"], col).setText(f"{1.5 * w._show:g}")  # (a bar that may be lapped: nothing said)
    app.processEvents()
    assert w.lap_warn.isHidden()
    w.detail.item(row["No14"], col).setText(f"{2.5 * w._show:g}")
    app.processEvents()
    assert not w.lap_warn.isHidden()
    assert w.lap_warn.text() == ("Lap by hand: No14 - no lap above No. 36 (ACI 318-19 25.5.1.1). "
                                 "Use a mechanical or welded splice.")
    assert "No lap above No. 36" in w.detail.item(row["No14"], col).toolTip()
    w.detail.item(row["No14"], col).setText("")  # (taken away: the warning goes)
    app.processEvents()
    assert w.lap_warn.isHidden()
    w.reject()


# ------------------------------------------------------------------ U07
class _Win(QtWidgets.QWidget):
    """What the drift form asks of the main window: its document."""

    def __init__(self, doc):
        super().__init__()
        self.doc = doc


# the client area a window has on a 1024 x 560 work area: 16 px kept free all round (fit.MARGIN)
# and a title bar and frame of up to 40 x 16 px
SMALL = (1024 - 2 * 16 - 16, 560 - 2 * 16 - 40)


@pytest.mark.parametrize("form", ["drift", "settings", "column"])
def test_u07_the_forms_can_be_as_small_as_a_1024_x_560_work_area(app, form):
    """Their least size was 1244 x 484 (drift), 652 x 540 (settings), 793 x 567 (column): a
    window cannot be made smaller than that, so its buttons were off the screen."""
    d = doc_of(two_storey())
    if form == "drift":
        from structstudio.app.slab_drift_dialog import SlabColumnDriftDialog
        holder = _Win(d)
        w = SlabColumnDriftDialog(holder)
    elif form == "settings":
        from structstudio.app.project_settings_dialog import ProjectSettingsDialog
        w = ProjectSettingsDialog(d)
    else:
        from structstudio.app.column_rebar_dialog import ColumnRebarDialog
        w = ColumnRebarDialog(d, ["C0", "U0"])
    w.ensurePolished()
    w.layout().activate()
    least = w.minimumSizeHint()
    assert least.width() <= SMALL[0] and least.height() <= SMALL[1], (least.width(), least.height())
    buttons = [b for b in w.findChildren(QtWidgets.QAbstractButton) if b.text().replace("&", "") in ("OK", "Close")]
    assert buttons
    for b in buttons:  # (the main button is outside every scrolling page: it cannot scroll away)
        p = b.parentWidget()
        while p is not None and p is not w:
            assert not isinstance(p, QtWidgets.QAbstractScrollArea)
            p = p.parentWidget()
    w.reject()


# ------------------------------------------------------------------ P-F
OUTPUTS = Path(__file__).parents[1] / "data" / "fix60" / "outputs"


def _winds():
    from structstudio import analyze
    m = Model.from_json(str(OUTPUTS / "winds-new.ssj.json"))
    m.add_combination("sum", {"Wind+X": 1.0, "Wind-Y": 1.0})
    m.add_combination("neg", {"Wind+X": -1.0, "Wind-Y": 2.0}, type="Envelope")
    return m, analyze(m)


def test_pf_the_value_of_the_picture_is_traced_to_its_event():
    """The reviewer's R01 model: each wind moves the top 5.371733 mm.  The envelope's value is
    one wind's (named, with its signed components); the sum's is both together, 7.596778 mm;
    an envelope item with a factor 2 is named with it."""
    from structstudio.app import scene
    m, r = _winds()
    k = scene.display_length(m)[0]
    one = r.displacement_trace("Wind+X")
    assert (one["point"], one["kind"], one["chain"], one["bound"]) == ("Top", "load case", ["Wind+X"], False)
    assert one["value"] * k == pytest.approx(5.371733, abs=1e-6)
    env = r.displacement_trace("Two winds")
    assert env["chain"] == ["Two winds", "Wind+X"] and env["kind"].startswith("envelope") and not env["bound"]
    assert env["value"] * k == pytest.approx(5.371733, abs=1e-6)
    assert np.array(env["components"]) * k == pytest.approx([5.371733, 0.0, 0.0], abs=1e-6)
    both = r.displacement_trace("sum")
    assert both["value"] * k == pytest.approx(7.596778, abs=1e-6) and both["kind"] == "combination: sum of its items"
    assert np.array(both["components"]) * k == pytest.approx([5.371733, -5.371733, 0.0], abs=1e-6)  # (the signs)
    neg = r.displacement_trace("neg")
    assert neg["chain"] == ["neg", "Wind-Y"] and neg["scale"] == 2.0
    assert neg["value"] * k == pytest.approx(2 * 5.371733, abs=1e-5)
    table = {row["Point"]: row for row in r.joint_displacements("Wind+X")}  # (the table: the same joint, the same number)
    assert table["Top"]["Ux"] * k == pytest.approx(5.371733, abs=1e-6)
    lines = scene.trace_lines(m, env, 44.678)
    assert lines[:4] == ["5.372 mm at Top", "UX +5.372, UY +0, UZ +0 mm", "Two winds > Wind+X",
                         "envelope: the item that moves this joint most"]
    assert lines[-1] == "shape x 44.68"
    assert scene.trace_lines(m, both)[1] == "UX +5.372, UY -5.372, UZ +0 mm"  # (a minus sign, not a colour)
    assert scene.trace_lines(m, neg)[2] == "neg > Wind-Y (x 2)"


def test_pf_the_picture_carries_a_label_at_its_largest_value():
    from structstudio.app import scene
    m, r = _winds()
    actors, scale = scene.build_deformed_mesh_actors(m, r, "Two winds")
    said = [a.trace_text for a in actors if hasattr(a, "trace_text")]
    assert said == ["max 5.372 mm - Wind+X"]
    assert scene.trace_lines(m, r.displacement_trace("Two winds"), scale)[-1] == f"shape x {scale:.4g}"
    plain, _ = scene.build_deformed_mesh_actors(m, r, "Wind-Y")
    assert [a.trace_text for a in plain if hasattr(a, "trace_text")] == ["max 5.372 mm"]


@pytest.mark.parametrize("every, recorded", [(1, 41), (20, 3)])
def test_pf_a_time_history_says_what_its_value_is_and_how_much_was_recorded(every, recorded):
    """The reviewer's R02 model, 40 steps: the picture's 13.56 mm is the largest of each
    component over all steps - not one moment's (an upper bound, said); the largest resultant
    of the steps recorded and its time are given beside it, with how many steps there are."""
    from structstudio import analyze
    from structstudio.app import scene
    m = Model.from_json(str(OUTPUTS / f"history-every-{every}.ssj.json"))
    r = analyze(m)
    k = scene.display_length(m)[0]
    t = r.displacement_trace("TH")
    env = r.displacement_envelope("TH")
    nid = t["node"]
    comp = np.maximum(np.abs(env.max[nid, :3]), np.abs(env.min[nid, :3]))
    assert t["bound"] is True and t["value"] == pytest.approx(float(np.linalg.norm(comp)), rel=1e-12)
    assert float(np.abs(comp).max()) * 1000 == pytest.approx(11.971657, abs=1e-6)  # (the reviewer's 11.971657 mm)
    assert t["steps"] == {"extremes": "all", "recorded": recorded}
    lines = scene.trace_lines(m, t)
    assert lines[0].endswith("- upper bound") and f"extremes of all steps; {recorded} recorded" in lines
    if t["time"] is not None:  # (the joint's history is recorded: the true resultant at one time is no larger)
        assert t["at_time"] <= t["value"] + 1e-12
        time_, ux = r.time_history("TH", t["point"], "UX")
        _t, uy = r.time_history("TH", t["point"], "UY")
        _t, uz = r.time_history("TH", t["point"], "UZ")
        res = np.sqrt(np.asarray(ux) ** 2 + np.asarray(uy) ** 2 + np.asarray(uz) ** 2)
        assert t["at_time"] == pytest.approx(float(res.max()), rel=1e-12)
        assert t["time"] == pytest.approx(float(time_[int(np.argmax(res))]))
        assert any(line.startswith(f"t = {t['time']:.4g} s: {t['at_time'] * k:.4g} mm together") for line in lines)


def test_pf_a_spectrum_is_named_as_combined_peaks():
    """A cantilever column with its own mass under a spectrum: peaks combined from the modes -
    no sign, not at one time; the picture says upper bound and the trace says why."""
    from structstudio import analyze
    from structstudio.app import scene
    from structstudio.model import FIXED
    m = Model("rs", "kN m")
    m.add_material("S", E=200e6, nu=0.3, weight_density=77.0, type="Steel")
    m.add_frame_section(FrameSection.general("B", "S", A=0.01, I33=1e-4, I22=2e-4, J=1e-4))
    m.add_point(0, 0, 0, name="A", restraints=FIXED)
    m.add_point(0, 0, 3, name="T")
    m.add_frame("A", "T", "B", name="C", type="Column")
    m.add_load_pattern("DL", "Dead", 1.0)
    m.add_linear_static_case("DL")
    m.add_modal_case("Modal", max_modes=3)
    m.add_spectrum_function("SF", [0, 0.2, 1, 3], [0.4, 1.0, 0.5, 0.1])
    m.add_response_spectrum_case("RS", "Modal", [("U1", "SF", 9.81), ("U2", "SF", 2.9)])
    r = analyze(m)
    t = r.displacement_trace("RS")
    assert t["bound"] is True and t["kind"] == "response spectrum: combined peaks" and t["value"] > 0
    assert "peaks have no sign and do not occur together" in t["notes"]
    assert scene.trace_lines(m, t)[0].endswith("- upper bound")
    actors, _scale = scene.build_deformed_mesh_actors(m, r, "RS")
    assert [a.trace_text for a in actors if hasattr(a, "trace_text")][0].endswith("- upper bound")


# ------------------------------------------------------------------ P-H
SURVEY = [(0.0, 0.0), (500000.0, 1530000.0), (531237.154, 1527098.683), (-495123.21, 6399999.872)]


def _translated(kind, x, y, unit):
    from structstudio.app.templates import build_model
    m = build_model(name="QA " + kind, structure=kind, x_ordinates=(x, x + 5.25, x + 11.5),
                    y_ordinates=(y, y + 4.75, y + 10.25), stories=[("S1", 3.5)])
    q = max(m.points.values(), key=lambda p: p.x + p.y + p.z)
    m.add_point_load(q.name, "Live", force=(25, -10, -60))
    return Model.from_json(m.convert_units(unit).to_json())


def _measure(kind, x, y, unit):
    from structstudio import analyze
    m = _translated(kind, x, y, unit)
    r = analyze(m, ["Dead", "Live"])
    row = {"mesh": (len(r.am.nodes), len(r.am.frames), len(r.am.shells))}
    for case in ("Dead", "Live"):
        b = r.base_reaction_envelope(case).max
        f = b[:3] * m.units.force_factor / 1000
        mom = b[3:] * m.units.force_factor * m.units.length_factor / 1000 - np.cross([x, y, 0.0], f)  # (about the grid's corner)
        disp = np.array(r.displacement_envelope(case).max)[:, :3] * m.units.length_factor * 1000
        row[case] = (np.array(list(f) + list(mom)), np.max(np.abs(disp), axis=0))
    return row


@pytest.mark.parametrize("kind", ["flat_slab", "rc_frame", "steel_deck", "core_frame", "frame_only", "flat_slab_edge"])
def test_ph_the_mesh_and_the_results_do_not_depend_on_where_the_building_stands(kind):
    """The reviewer's 72 cases (6 buildings x 4 places x 3 unit systems): the same building
    at survey coordinates of millions of metres is meshed into the same elements and gives
    the same forces, moments (taken back to its own corner) and displacements.  The flat slab
    had 1,188 shells near the origin and 1,332 at (-495123.21, 6399999.872)."""
    ref = _measure(kind, 0.0, 0.0, "kN m")
    for x, y in SURVEY:
        for unit in UNITS[:2] + ("kip in",):
            if (x, y, unit) == (0.0, 0.0, "kN m"):
                continue
            row = _measure(kind, x, y, unit)
            assert row["mesh"] == ref["mesh"], (x, y, unit)
            for case in ("Dead", "Live"):
                assert row[case][0][:3] == pytest.approx(ref[case][0][:3], abs=1e-6)  # kN
                assert row[case][0][3:] == pytest.approx(ref[case][0][3:], abs=1e-4)  # kN-m, about the corner
                assert row[case][1] == pytest.approx(ref[case][1], abs=1e-7)  # mm
    if kind == "flat_slab":
        assert ref["mesh"] == (1268, 9, 1188)


def test_ph_the_live_load_is_all_there_in_three_directions():
    """Statics by hand: the Live point load (25, -10, -60) kN is the whole Live pattern."""
    row = _measure("frame_only", *SURVEY[3], "kN m")
    assert row["Live"][0][:3] == pytest.approx([-25.0, 10.0, 60.0], abs=1e-6)  # (reactions: minus the load)


def test_ph_a_length_that_is_a_whole_number_of_sizes_is_that_number():
    from structstudio.mesh.geometry import coordinate_noise, divisions, restore_coordinate_noise, set_coordinate_noise
    assert coordinate_noise() == 0.0
    assert divisions(6.25, 1.25) == 5 and divisions(6.26, 1.25) == 6 and divisions(0.1, 1.25) == 1
    y0 = 6399999.872
    grid = float(np.spacing(y0))  # (the step between two numbers a computer can hold at 6.4 million m)
    assert 9e-10 < grid < 1e-9
    span = 6.25 + 2 * grid  # (a span of 6.25 m as arithmetic at survey coordinates leaves it)
    assert divisions(span, 1.25) == 6  # (near the origin 2 nm more than 6.25 m is taken as more: one piece more)
    before = set_coordinate_noise(y0 + 10.25)
    try:
        assert coordinate_noise() == 8 * float(np.spacing(y0 + 10.25)) < 1e-8  # (nanometres: no real difference is hidden)
        assert divisions(span, 1.25) == 5 and divisions(6.25 - 2 * grid, 1.25) == 5
        assert divisions(6.2501, 1.25) == 6  # (a tenth of a millimetre more is more, here too)
    finally:
        restore_coordinate_noise(before)
    assert coordinate_noise() == 0.0


def test_ph_the_model_s_own_coordinates_are_not_touched():
    """World coordinates stay as given (a linked drawing, an export): the analysis reads them."""
    from structstudio import analyze
    m = _translated("flat_slab", *SURVEY[3], "kN m")
    before = {n: (p.x, p.y, p.z) for n, p in m.points.items()}
    r = analyze(m, ["Dead"])
    assert {n: (p.x, p.y, p.z) for n, p in m.points.items()} == before
    L = m.units.factor("length")
    for name, (x, y, z) in list(before.items())[:20]:  # (and the mesh's joints are at them)
        assert np.allclose(r.am.nodes[r.am.point_to_node[name]].xyz, [x * L, y * L, z * L], atol=1e-6)


# ------------------------------------------------------------------ P-N
def _beam_results():
    from structstudio import analyze
    from structstudio.model import FIXED
    m = Model("Job 12 - Client A", "kN m")
    m.add_material("Steel", E=200e6, nu=0.3, weight_density=0, type="Steel")
    m.add_frame_section(FrameSection.general("Beam", "Steel", A=0.018, I33=0.0002, I22=0.0002, J=0.0003))
    m.add_point(0, 0, 0, name="A", restraints=FIXED)
    m.add_point(3, 0, 0, name="B")
    m.add_frame("A", "B", "Beam", name="F", type="Beam")
    m.add_load_pattern("P", "Live")
    m.add_linear_static_case("P")
    m.add_point_load("B", "P", force=(0.0, 0.0, -10.0))
    return m, analyze(m)


def test_pn_the_build_is_one_number_for_the_same_files():
    from structstudio import __version__, provenance
    b = provenance.build_id()
    assert b["program"] == "Structural Studio" and b["version"] == __version__
    assert len(b["build"]) == 12 and int(b["build"], 16) >= 0 and b["files"] > 100
    assert provenance.build_id()["build"] == b["build"]
    assert provenance.build_text().startswith(f"{__version__} build {b['build']}")
    provenance._BUILD[0] = None  # (worked out again from the files: the same)
    assert provenance.build_id()["build"] == b["build"]


def test_pn_the_block_names_build_model_units_signs_and_source():
    from structstudio.provenance import build_id, model_hash, provenance
    m, r = _beam_results()
    info = provenance(m, r, path="/jobs/Client A/job 12.ssj.json", table="Joint reactions", case="P", status="current")
    assert (info["build"], info["version"]) == (build_id()["build"], build_id()["version"])
    assert info["model"] == {"sha256": model_hash(m), "name": "Job 12 - Client A", "file": "job 12.ssj.json",
                             "folder": os.path.abspath("/jobs/Client A")}
    assert info["units"] == {"force": "kN", "length": "m", "temperature": "C"}
    assert (info["table"], info["case"], info["case_kind"]) == ("Joint reactions", "P", "load case")
    assert info["results"]["status"] == "current" and info["results"]["cases"] == ["P"]
    assert "not rounded" in info["precision"] and set(info["values"]) == {"0", "(blank)", "n/a"}
    # the sign convention it states, checked on this beam: 10 kN down at B, the support pushes up
    assert "Reactions: the force of the support on the structure" in info["signs"]
    assert r.joint_reaction("A", "P")[2] == pytest.approx(10.0)
    same = provenance(m, r)
    assert same["model"]["sha256"] == info["model"]["sha256"]
    m.points["B"].x = 3.5
    assert provenance(m, r)["model"]["sha256"] != info["model"]["sha256"]  # (another model: another hash)


def test_pn_a_file_for_support_hides_whose_model_it_is():
    from structstudio.provenance import provenance
    m, r = _beam_results()
    info = provenance(m, r, path="/jobs/Client A/job 12.ssj.json", hide_customer=True)
    text = str(info)
    assert "Client A" not in text and "job 12" not in text and "/jobs" not in text
    assert info["model"] == {"sha256": info["model"]["sha256"], "customer_data": "hidden"}
    assert info["build"] and info["units"]["force"] == "kN"  # (what support needs is still there)


def test_pn_a_csv_stays_a_plain_table_and_gets_a_file_beside_it(tmp_path):
    """Read back with the csv module alone (not this program): the full numbers, an empty
    cell where a row has no such value, "n/a" where a number could not be evaluated, 0 for zero."""
    import hashlib
    import json
    from structstudio.app.panels import export_rows
    from structstudio.provenance import provenance
    m, r = _beam_results()
    rows = [{"Point": "A", "FZ [kN]": float(r.joint_reaction("A", "P")[2]), "MY [kN-m]": 0.0, "Drift": float("nan"),
             "Story": None},
            {"Point": "B", "FZ [kN]": 1.0 / 3.0}]
    path = tmp_path / "reactions.csv"
    export_rows(rows, str(path), info=provenance(m, r, table="Joint reactions", case="P", status="current"))
    with open(path, encoding="utf-8", newline="") as fh:
        back = list(csv.DictReader(fh))
    assert back[0] == {"Point": "A", "FZ [kN]": repr(float(r.joint_reaction("A", "P")[2])), "MY [kN-m]": "0.0",
                       "Drift": "n/a", "Story": ""}  # (zero, not evaluated, no such value: three different cells)
    assert back[1] == {"Point": "B", "FZ [kN]": repr(1.0 / 3.0), "MY [kN-m]": "", "Drift": "", "Story": ""}
    assert float(back[1]["FZ [kN]"]) == 1.0 / 3.0  # (every digit: not rounded)
    side = json.loads((tmp_path / "reactions.csv.meta.json").read_text(encoding="utf-8"))
    assert side["columns"] == ["Point", "FZ [kN]", "MY [kN-m]", "Drift", "Story"] and side["table"] == "Joint reactions"
    assert side["file"] == {"name": "reactions.csv", "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    plain = tmp_path / "plain.csv"
    export_rows(rows, str(plain))  # (no block asked: only the table, as before)
    assert not (tmp_path / "plain.csv.meta.json").exists() and plain.read_bytes() == path.read_bytes()


def test_pn_a_workbook_gets_a_sheet_about_it(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    from structstudio.app.panels import export_rows
    from structstudio.provenance import build_id, provenance
    m, r = _beam_results()
    rows = [{"Point": "A", "FZ [kN]": 1.0 / 3.0, "Drift": float("nan")}, {"Point": "B", "FZ [kN]": 0.0}]
    path = tmp_path / "t.xlsx"
    export_rows(rows, str(path), info=provenance(m, r, table="Joint reactions", case="P", status="current"))
    wb = openpyxl.load_workbook(str(path))  # (an independent reader of the file)
    assert wb.sheetnames == ["Sheet", "About"]
    data = [[c.value for c in row] for row in wb["Sheet"].iter_rows()]
    assert data == [["Point", "FZ [kN]", "Drift"], ["A", 1.0 / 3.0, "n/a"], ["B", 0, None]]
    about = {row[0].value: row[1].value for row in wb["About"].iter_rows(min_row=2)}
    assert about["build"] == build_id()["build"] and about["units.force"] == "kN" and about["case"] == "P"
    assert about["columns"] == "Point; FZ [kN]; Drift" and about["results.status"] == "current"


def test_pn_the_rebar_table_is_traced_too(tmp_path):
    import json
    from structstudio.app.reinforcement_dialogs import export_rebar_table
    from structstudio.provenance import model_hash, provenance
    m = two_storey()
    path = tmp_path / "rebar.csv"
    n = export_rebar_table(m, str(path), provenance(m, table="Rebar sets"))
    assert n > 0
    side = json.loads((tmp_path / "rebar.csv.meta.json").read_text(encoding="utf-8"))
    assert side["model"]["sha256"] == model_hash(m) and side["table"] == "Rebar sets" and "results" not in side
    plain = tmp_path / "plain.csv"
    export_rebar_table(m, str(plain))
    assert plain.read_bytes() == path.read_bytes()  # (the table itself: as before)


# ------------------------------------------------------------------ P-K
def test_pk_the_entry_point_names_its_build_without_a_window():
    """python -m structstudio.app --version: the build of Help > About and of the exported
    files, and the folder the program runs from - what tells two installations apart."""
    import subprocess
    import sys
    import structstudio
    from structstudio.provenance import build_id
    root = os.path.dirname(os.path.dirname(os.path.abspath(structstudio.__file__)))
    env = dict(os.environ, PYTHONPATH=root + os.pathsep + os.environ.get("PYTHONPATH", ""))
    env.pop("STRUCTSTUDIO_BUILD_TAG", None)
    out = subprocess.run([sys.executable, "-m", "structstudio.app", "--version"], capture_output=True, text=True,
                         env=env, timeout=120, cwd=root)
    assert out.returncode == 0
    b = build_id()
    assert out.stdout.strip() == f"Structural Studio {b['version']} build {b['build']} - {root}"
    tagged = subprocess.run([sys.executable, "-m", "structstudio.app", "--version"], capture_output=True, text=True,
                            env=dict(env, STRUCTSTUDIO_BUILD_TAG="candidate x"), timeout=120, cwd=root)
    assert f"build {b['build']} [candidate x] - " in tagged.stdout
