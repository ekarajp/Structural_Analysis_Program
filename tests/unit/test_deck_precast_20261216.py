"""(2026-12-16) Deck / precast floors: a slab property with the product of a metal deck (concrete
over a profiled sheet) or of precast units (hollow core, solid plank, double-T), from a catalog
(country, company, product) or typed in; the floor is laid in panels of the product's width and
checked against the product's load table.

The catalogs of this test are SYNTHETIC (made-up numbers, for the arithmetic only): the
manufacturers' catalogs are not in the repository."""
import copy
import json
import math
import os

import pytest
from PySide6 import QtWidgets

from structstudio.app.templates import new_building
from structstudio.mesh.panel_loads import membrane_floors
from structstudio.design import deck_check as DC
from structstudio.model import deck as D
from structstudio.model.model import Model
from structstudio.units import UnitSystem

G = 9.80665

DECK_CAT = {
    "format": D.CATALOG_FORMAT, "version": 1, "country": "Testland", "company": "Synthetic Deck Co",
    "title": "Synthetic deck", "units": {"length": "mm", "span": "m", "load": "kPa", "weight": "kgf/m2",
                                         "concrete_weight": "kPa"},
    "products": [{
        "name": "SD50", "kind": "metal_deck",
        "geometry": {"hr": 50, "rib_top": 180, "rib_bottom": 120, "pitch": 300, "cover_width": 900},
        "variants": [{"name": "1.00 mm", "t": 1.0, "weight": 10.0}],
        "load_tables": [
            {"variant": "1.00 mm", "total_thickness": 120, "concrete_weight": 2.0, "n_spans": 1,
             "spans": [2.0, 2.5, 3.0, 3.5], "loads": [10.0, 8.0, 5.0, 3.0], "shore": [False, False, True, True]},
            {"variant": "1.00 mm", "total_thickness": 120, "concrete_weight": 2.0, "n_spans": 2,
             "spans": [2.0, 2.5, 3.0, 3.5], "loads": [11.0, 9.0, 6.0, 6.5], "shore": [False, False, False, True]},
            {"variant": "1.00 mm", "total_thickness": 120, "concrete_weight": 2.0, "n_spans": 3,
             "spans": [2.0, 2.5, 3.0, 3.5], "loads": [12.0, 10.0, 7.0, 4.0]}]}]}

HC_CAT = {
    "format": D.CATALOG_FORMAT, "version": 1, "country": "Testland", "company": "Synthetic Precast Co",
    "title": "Synthetic hollow core", "units": {"length": "mm", "span": "m", "load": "kgf/m2", "weight": "kgf/m2"},
    "products": [{
        "name": "HC150x1200", "kind": "hollow_core", "geometry": {"h": 150, "width": 1200},
        "self_weight": 200, "topping_weights": {"50": 320},
        "load_tables": [
            {"variant": "8 strands", "topping": 50, "shoring": "unshored", "spans": [4.0, 5.0, 6.0], "loads": [900, 600, 400]},
            {"variant": "8 strands", "topping": 50, "shoring": "shored", "spans": [4.0, 5.0, 6.0], "loads": [1000, 700, 500]},
            {"variant": "8 strands", "topping": 0, "spans": [4.0, 5.0], "loads": [700, 450]}]}]}


@pytest.fixture
def cats(tmp_path, monkeypatch):
    d = tmp_path / "cats"
    d.mkdir()
    (d / "deck.json").write_text(json.dumps(DECK_CAT), encoding="utf-8")
    (d / "hc.json").write_text(json.dumps(HC_CAT), encoding="utf-8")
    (d / "broken.json").write_text("{not json", encoding="utf-8")
    monkeypatch.setenv("STRUCTSTUDIO_DECK_CATALOGS", str(d))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "user"))
    return d


def _model(xs=(3.0, 3.0, 3.0), ys=(5.4,)):
    return new_building(x_spacings=xs, y_spacings=ys, story_heights=(3.0,), grid_only=False)


def _assign(m, d, name="DK"):
    sec = copy.deepcopy(next(iter(m.shell_sections.values())))
    sec.name, sec.deck = name, d
    D.apply_deck(m, sec)
    m.shell_sections[name] = sec
    for a in m.areas.values():
        a.section = name
    return sec


def _deck(m, cats):
    path, cat = next((p, c) for p, c in D.catalogs() if c["company"] == "Synthetic Deck Co")
    return D.deck_from_product(cat, cat["products"][0], "1.00 mm", 70.0, m.units, path)


def _hc(m, cats, topping=50.0):
    path, cat = next((p, c) for p, c in D.catalogs() if c["company"] == "Synthetic Precast Co")
    return D.deck_from_product(cat, cat["products"][0], "8 strands", topping, m.units, path)


# ------------------------------------------------------------------------------ catalogs
def test_catalogs_are_read_checked_and_imported(cats, tmp_path):
    found = {c["company"] for _, c in D.catalogs()}
    assert found == {"Synthetic Deck Co", "Synthetic Precast Co"}  # (the broken file is skipped)
    assert any("broken.json" in p for p in D.catalog_problems())
    with pytest.raises(D.CatalogError):
        D.check_catalog({"format": "other"})
    bad = copy.deepcopy(HC_CAT)
    bad["products"][0]["load_tables"][0]["loads"] = [1, 2, 3, 4]  # more loads than spans
    with pytest.raises(D.CatalogError):
        D.check_catalog(bad)
    out = D.import_catalog(str(cats / "hc.json"))
    out2 = D.import_catalog(str(cats / "hc.json"))
    assert out != out2 and os.path.dirname(out) == D.user_catalog_dir()  # never overwrites
    assert D.product_toppings(DECK_CAT, DECK_CAT["products"][0]) == [70.0]
    assert D.product_toppings(HC_CAT, HC_CAT["products"][0]) == [0.0, 50.0]


def test_product_in_model_units_weight_and_membrane(cats):
    m = _model()
    d = _deck(m, cats)
    assert (d.h, d.width, d.topping, d.pitch) == pytest.approx((0.05, 0.9, 0.07, 0.3))
    assert d.unit_weight == pytest.approx(10.0 * G / 1000)  # kgf/m2 -> kN/m2
    assert d.total_weight == pytest.approx(2.0 + 10.0 * G / 1000)  # the table's concrete + the sheet
    assert [t.n_spans for t in d.tables] == [1, 2, 3] and d.tables[0].spans == pytest.approx([2.0, 2.5, 3.0, 3.5])
    sec = _assign(m, d)
    wd = m.materials[sec.material].weight_density
    assert (sec.type, sec.model_type, sec.one_way_load) == ("Deck", "Membrane", True)
    assert sec.thickness == pytest.approx(0.07)  # the concrete over the ribs
    assert wd * sec.thickness + sec.weight_per_area == pytest.approx(d.total_weight)
    assert sec.mass_per_area == pytest.approx(sec.weight_per_area / m.units.gravity)
    # the weight the floor puts on the beams is the product's
    assert membrane_floors(m)[next(iter(m.areas))] == pytest.approx(d.total_weight)
    # without the catalog weight: the sheet and the concrete (topping + ribs 50 x 150 / 300)
    d.total_weight = None
    assert D.deck_weight(d, wd) == pytest.approx(d.unit_weight + wd * (0.07 + 0.05 * 0.15 / 0.3))


def test_precast_weight_and_units(cats):
    m = _model()
    d = _hc(m, cats)
    assert d.total_weight == pytest.approx(320 * G / 1000) and d.unit_weight == pytest.approx(200 * G / 1000)
    assert d.span_basis == "clear" and [t.shoring for t in d.tables] == ["unshored", "shored"]
    assert d.tables[0].loads == pytest.approx([900 * G / 1000, 600 * G / 1000, 400 * G / 1000])
    d0 = _hc(m, cats, topping=0.0)
    assert d0.total_weight == pytest.approx(d0.unit_weight) and len(d0.tables) == 1
    plank = D.DeckData(kind="solid_plank", h=0.1, width=1.2)
    assert D.deck_weight(plank, 24.0) == pytest.approx(2.4)
    dt = D.DeckData(kind="double_tee", h=0.5, width=2.4, flange_t=0.05, stem_top=0.15, stem_bottom=0.1, topping=0.06)
    assert D.unit_depth(dt) == pytest.approx(0.05 + 2 * 0.125 * 0.45 / 2.4)
    assert D.membrane_thickness(dt) == pytest.approx(0.06)


# ------------------------------------------------------------------------------ capacity
def test_allowable_is_the_next_tabulated_span(cats):
    m = _model()
    d = _deck(m, cats)
    assert D.allowable_load(d, 2.5, 1)[0] == pytest.approx(8.0)  # on a tabulated span
    v, shore, how = D.allowable_load(d, 2.6, 1)
    assert v == pytest.approx(5.0) and shore and "1 span" in how  # next span 3.0, no interpolation
    assert D.allowable_load(d, 2.6, 2)[0] == pytest.approx(6.0)
    assert D.allowable_load(d, 2.6, 5)[0] == pytest.approx(7.0)  # 3 or more: the 3-span table
    # a table that rises (6.0 then 6.5): the smaller value of the span before it
    assert D.allowable_load(d, 3.2, 2)[0] == pytest.approx(6.0)
    assert D.allowable_load(d, 3.6, 1) == (None, False, "")  # beyond the table
    d.allowable, d.max_span = 2.0, 4.0
    assert D.allowable_load(d, 3.6, 1)[:2] == (pytest.approx(2.0), False)
    h = _hc(m, cats)
    assert D.allowable_load(h, 4.5)[0] == pytest.approx(600 * G / 1000)
    h.shored = True
    assert D.allowable_load(h, 4.5)[0] == pytest.approx(700 * G / 1000)


# -------------------------------------------------------------------------------- layout
def _flat(b):
    return [x for ab in b for x in ab]


def test_panel_bounds_start_end_centre():
    assert _flat(DC.panel_bounds(0.0, 5.0, 1.2)) == pytest.approx([0, 1.2, 1.2, 2.4, 2.4, 3.6, 3.6, 4.8, 4.8, 5.0])
    assert _flat(DC.panel_bounds(0.0, 5.0, 1.2, "end"))[:2] == pytest.approx([0.0, 0.2])
    c = DC.panel_bounds(0.0, 5.0, 1.2, "center")
    assert len(c) == 6 and _flat(c[:1] + c[-1:]) == pytest.approx([0.0, 0.1, 4.9, 5.0])
    o = DC.panel_bounds(0.0, 5.0, 1.2, "start", 0.5)
    assert _flat(o[:2]) == pytest.approx([0.0, 0.5, 0.5, 1.7])


def test_layout_spans_supports_and_continuity(cats):
    m = _model()
    d = _deck(m, cats)
    _assign(m, d)
    lay = DC.deck_layout(m, "F1")
    assert len(lay.panels) == 6 and [p.cut for p in lay.panels] == [False] * 6  # 5.4 / 0.9
    pc = lay.panels[0].pieces[0]
    assert pc.u1 - pc.u0 == pytest.approx(3.0) and all(pc.supports)
    beam_w = m.frame_sections[m.frames[pc.supports[0]].section].t2
    assert pc.clear == pytest.approx(3.0 - beam_w)
    checks = DC.deck_checks(m)
    assert {c.n_spans for c in checks} == {3}  # the sheet runs on over the three bays
    # precast units: each span its own unit, the clear span
    h = _hc(m, cats)
    _assign(m, h, "HC")
    checks = DC.deck_checks(m)
    assert {c.n_spans for c in checks} == {1} and checks[0].span == pytest.approx(3.0 - beam_w)
    assert sum(c.cut for c in checks if c.area == "F1") == 1  # 5.4 = 4 x 1.2 + a cut 0.6


def test_check_results(cats):
    m = _model(xs=(3.0,))
    d = _deck(m, cats)
    _assign(m, d)
    m.add_area_load("F1", "Live", 4.0)
    m.add_area_load("F1", "Dead", 1.5)
    w, by = DC.superimposed_load(m, "F1")
    assert w == pytest.approx(5.5) and dict(by) == {"Live": 4.0, "Dead": 1.5}
    cs = DC.deck_checks(m)
    assert {(c.status, c.n_spans) for c in cs} == {("NG", 1)}  # 3.0 m, single span: 5.0 < 5.5
    assert cs[0].ratio == pytest.approx(5.5 / 5.0) and cs[0].shore
    # a beam taken away: the span has no support at one end - a cantilever, not checked as a span
    m2 = _model(xs=(3.0,))
    _assign(m2, _deck(m2, cats))
    beams = [f for f in m2.frames.values() if f.type == "Beam"
             and abs(m2.points[f.point_i].x - m2.points[f.point_j].x) < 1e-9 and m2.points[f.point_i].x > 1]
    for f in beams:
        del m2.frames[f.name]
    assert {c.status for c in DC.deck_checks(m2)} == {"Cantilever"}


def test_saved_and_converted(cats):
    m = _model(xs=(3.0,))
    d = _deck(m, cats)
    _assign(m, d)
    m2 = Model.from_dict(json.loads(json.dumps(m.to_dict())))
    d2 = m2.shell_sections["DK"].deck
    assert d2.product == "SD50" and d2.tables[1].loads == pytest.approx(d.tables[1].loads)
    m3 = m.convert_units(UnitSystem("N", "mm"))
    d3 = m3.shell_sections["DK"].deck
    assert d3.width == pytest.approx(900.0) and d3.tables[0].spans[0] == pytest.approx(2000.0)
    assert d3.tables[0].loads[0] == pytest.approx(10.0e-3)  # 10 kN/m2 = 0.01 N/mm2
    assert d3.total_weight == pytest.approx(d.total_weight * 1e-3)


# --------------------------------------------------------------------------------- screens
@pytest.fixture(scope="module")
def app():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_define_dialog_from_catalog_and_typed(app, cats):
    from structstudio.app.deck_dialog import DeckSectionsDialog
    from structstudio.app.document import Document
    doc = Document(_model(xs=(3.0,)))
    dl = DeckSectionsDialog(doc)
    dl.add()
    assert dl.from_cat.isChecked() and dl.country.currentText() == "Testland"
    dl.company.setCurrentText("Synthetic Precast Co")
    dl.top_choice.setCurrentIndex(dl.top_choice.findData(50.0))
    d = dl.table[dl.current].deck
    assert d.product == "HC150x1200" and d.topping == pytest.approx(0.05) and len(d.tables) == 2
    # (changed on purpose 16 Dec 2026, owner's ask: catalog values are shown, not edited - Manual
    # first; Manual keeps them, editable, and the weight comes from the geometry)
    assert dl.geo[("topping", "t")].isReadOnly()
    dl.typed.setChecked(True)
    assert not dl.geo[("topping", "t")].isReadOnly() and dl.geo[("topping", "t")].value() == pytest.approx(50.0)
    dl.geo[("topping", "t")].setValue(80)
    assert "from the geometry" in dl.weight_info.text()
    dl.from_cat.setChecked(True)  # back to the catalog's values
    assert dl.geo[("topping", "t")].value() == pytest.approx(50.0) and dl.geo[("topping", "t")].isReadOnly()
    dl.accept()
    sec = doc.model.shell_sections["DECK1"]
    assert sec.deck.product == "HC150x1200" and sec.model_type == "Membrane" and sec.thickness == pytest.approx(0.05)
    dl.close()


def test_check_dialog_rows(app, cats):
    from structstudio.app.deck_check_dialog import DeckCheckDialog, check_rows
    m = _model(xs=(3.0,))
    _assign(m, _deck(m, cats))
    m.add_area_load("F1", "Live", 4.0)
    rows, summary = check_rows(m)
    # (columns Mu / Vu / deflection added 16 Dec 2026: Result and Note moved to 11, 12)
    assert len(rows) == 6 and rows[0][11] == "OK" and "1 floor(s), 6 span(s): 0 fail" in summary
    assert "shore at mid-span" in rows[0][12]
    dl = DeckCheckDialog(m)
    assert dl.table.rowCount() == 6
    dl.close()


def test_panels_drawn(app, cats):
    from structstudio.app import scene
    m = _model(xs=(3.0,), ys=(5.0,))
    _assign(m, _deck(m, cats))
    acts = scene._deck_panel_actors(m, list(m.areas.values()))
    assert len(acts) == 3  # joints, the cut panel (5.0 = 5 x 0.9 + 0.5), the ribs


def test_narrow_cut_panel_and_short_bearing(cats):
    m = _model(xs=(3.0, 3.0), ys=(5.4,))
    h = _hc(m, cats)
    beam_w = m.frame_sections[next(f.section for f in m.frames.values() if f.type == "Beam")].t2
    h.min_width = 0.7  # 5.4 = 4 x 1.2 + 0.6: the cut panel is too narrow
    h.min_bearing = 0.6 * beam_w  # the interior beam gives each unit half its width
    _assign(m, h, "HC")
    cs = DC.deck_checks(m)
    narrow = [c for c in cs if c.cut]
    assert narrow and all("narrower" in " ".join(c.problems) and c.status == "NG" for c in narrow)
    whole = [c for c in cs if not c.cut]
    # each unit: one end on an edge beam (its whole width), the other on the interior beam (half)
    assert all(sum("bearing" in p for p in c.problems) == 1 for c in whole)


def test_quantities_and_product_selection(cats):
    m = _model(xs=(3.0, 3.0), ys=(5.4,))
    h = _hc(m, cats)
    _assign(m, h, "HC")
    q = DC.deck_quantities(m)
    assert len(q) == 1 and (q[0].full, q[0].cut) == (8, 2)  # 4 whole + 1 cut per bay, 2 bays
    assert q[0].length_full == pytest.approx(8 * 3.0) and q[0].area == pytest.approx(6.0 * 5.4)
    m.add_area_load("F1", "Live", 3.0)
    m.add_area_load("F2", "Live", 3.0)
    # the synthetic line has one variant: it passes (3 m clear-ish spans, table from 4 m)
    assert DC.suggest_products(m) == [("HC", "8 strands", "8 strands", "")]
    m.add_area_load("F1", "Live", 20.0)
    assert DC.suggest_products(m)[0][2] is None


def test_check_dialog_tabs(app, cats):
    from structstudio.app.deck_check_dialog import DeckCheckDialog
    m = _model(xs=(3.0,))
    _assign(m, _deck(m, cats))
    dl = DeckCheckDialog(m)
    # (Spans, Quantities, Product Selection; Combinations, Top Bars added on purpose 16 Dec 2026)
    assert dl.tabs.count() == 5 and dl.qty_table.rowCount() == 1
    assert dl.combo_list.count() == len(m.load_combinations) and not dl.combo_btn.isEnabled()  # (no document)
    dl.find_variants()
    assert dl.sel_table.rowCount() == 1 and dl.sel_table.item(0, 2).text() == "1.00 mm"
    dl.close()


# ------------------------------------------------- strength and deflection (CYPECAD's checks)
def test_strength_and_deflection_of_precast_units(cats):
    """HC 1200 wide on a 3 m bay: clear 3.0 - 0.3 (beam t2) = 2.7, h = 0.15 + 0.05: l = min(2.7 +
    0.2, 3.0) = 2.9.  The model has no combinations: 1.2D + 1.6L governs (1.4D smaller).  The
    floor's weight 320 kgf/m2 in Dead (self weight multiplier 1)."""
    m = _model(xs=(3.0,))
    h = _hc(m, cats)
    h.phi_mn, h.phi_vn = 20.0, 40.0  # kN-m/m, kN/m
    h.unit_E, h.unit_I = 30e6, 1.0e-4  # kN/m2, m4 per 1.2 m panel
    _assign(m, h, "HC")
    m.add_area_load("F1", "Live", 3.0)
    m.add_area_load("F1", "Dead", 1.0)
    wt = h.total_weight
    sw = m.load_patterns["Dead"].self_weight_multiplier
    wu = 1.2 * (1.0 + sw * wt) + 1.6 * 3.0
    assert DC.factored_load(m, "F1", wt) == (pytest.approx(wu), "1.2D+1.6L")
    c = DC.deck_checks(m)[0]
    beam_w = m.frame_sections[next(f.section for f in m.frames.values() if f.type == "Beam")].t2
    clear, hh = 3.0 - beam_w, 0.2
    l = min(clear + hh, 3.0)
    assert c.mu_ratio == pytest.approx(wu * l * l / 8 / 20.0)
    assert c.vu_ratio == pytest.approx(wu * (clear / 2 - hh / 2) / 40.0)
    EI = 30e6 * 1.0e-4 / 1.2
    k = 5 * l ** 4 / (384 * EI)
    sus = sw * wt + 1.0
    assert c.defl_ratio == pytest.approx(max(k * 3.0 / (l / 360), k * (3 * sus + 3.0) / (l / 240)))
    # a combination of the model's (chosen in the window): its factors
    m.add_combination("U9", {"Dead": 1.0, "Live": 2.0})
    m.design.deck_combos = ["U9"]
    assert DC.factored_load(m, "F1", wt) == (pytest.approx(1.0 + sw * wt + 6.0), "U9")
    h2 = m.shell_sections["HC"].deck
    h2.phi_mn = 0.1  # far too small: the span fails, with the reason
    c = DC.deck_checks(m)[0]
    assert c.status == "NG" and "Mu over phi Mn" in c.problems


def test_combination_factors_follow_cases_and_envelopes(cats):
    m = _model(xs=(3.0,))
    m.add_combination("A", {"Dead": 1.2, "Live": 1.6})
    m.add_combination("B", {"Dead": 0.9})
    env = m.add_combination("E", {"A": 1.0, "B": 1.0})
    env.type = "Envelope"
    for it in env.items:
        it.is_combo = True
    sets = DC.combo_factor_sets(m, "E")
    assert {tuple(sorted(s.items())) for s in sets} == {(("Dead", 1.2), ("Live", 1.6)), (("Dead", 0.9),)}


def test_continuous_deck_strength_from_the_tables(cats):
    m = _model()
    d = _deck(m, cats)
    d.phi_mn, d.phi_vn = 10.0, 10.0
    _assign(m, d)
    cs = DC.deck_checks(m)
    assert all(c.mu_ratio is None and "from the tables" in " ".join(c.notes) for c in cs)


# --------------------------------------------- top bars over the supports (CYPECAD's negatives)
def _with_bars(m):
    import math as _m
    from structstudio.model import RebarSize
    from structstudio.model.properties import Material
    m.materials[next(iter(m.materials))].fc = 28e3
    m.materials["SD40"] = Material("SD40", type="Rebar", E=200e6, fy=400e3, fu=560e3)
    for n, dd in (("DB12", 0.012), ("DB16", 0.016)):
        m.rebar_sizes[n] = RebarSize(n, dd, _m.pi * dd * dd / 4)


def test_three_moment_equation():
    # two equal spans: -w L^2 / 8; three: -w L^2 / 10 at the inner supports
    assert DC.three_moment([5.0, 5.0], [1.0, 1.0]) == pytest.approx([0.0, -3.125, 0.0])
    assert DC.three_moment([4.0, 4.0, 4.0], [2.0, 2.0, 2.0]) == pytest.approx([0.0, -3.2, -3.2, 0.0])
    # live on the first two of three spans: -0.1167 w L^2 at the first inner support
    assert DC.three_moment([1.0, 1.0, 1.0], [1.0, 1.0, 0.0])[1] == pytest.approx(-7.0 / 60.0)


def test_top_bars_over_the_supports_of_precast(cats):
    """HC 150 + 50 topping on three 5 m bays, unshored: the loads after the topping sets - 1.5 kPa
    Dead and 3 kPa Live; 1.2D + 1.6L governs with the live on the two spans next to the support:
    Mu- = 0.100 x 1.8 x 25 + 0.1167 x 4.8 x 25 = 18.5 kN-m/m.  d = 200 - 30 = 170 mm."""
    m = _model(xs=(5.0, 5.0, 5.0), ys=(4.8,))
    _with_bars(m)
    _assign(m, _hc(m, cats), "HC")
    for a in m.areas:
        m.add_area_load(a, "Live", 3.0)
        m.add_area_load(a, "Dead", 1.5)
    rows = DC.deck_top_bars(m)
    assert len(rows) == 2 and {r.support for r in rows} == {"B8", "B9"}
    r = rows[0]
    mu = (0.1 * 1.8 + 7.0 / 60.0 * 4.8) * 25.0 * 1e3
    assert r.mu == pytest.approx(mu) and "the two spans" in r.combo and r.d == pytest.approx(0.17)
    Rn = mu / (0.9 * 0.17 ** 2)
    As = 0.85 * 28e6 / 400e6 * (1 - (1 - 2 * Rn / (0.85 * 28e6)) ** 0.5) * 0.17
    assert r.as_req == pytest.approx(As) and r.as_min == pytest.approx(0.0018 * 0.05)
    Ab = 3.14159265 * 0.012 ** 2 / 4
    assert r.bar == "DB12" and r.spacing == pytest.approx(int(Ab / As / 0.005) * 0.005) and r.as_prov >= As
    # ld (Table 25.4.2.3, <= No. 19, spacing >= 2 db, cover >= db): fy / (2.1 sqrt f'c) db, >= 300 mm
    assert r.ld == pytest.approx(max(400 / (2.1 * 28 ** 0.5) * 0.012, 0.3))
    # past the support: the farthest point of inflection + max(d, 12 db, ln / 16); the end span with
    # its own live load and the inner support's moment of the two-spans pattern
    beam_w = m.frame_sections[m.frames["B8"].section].t2
    ln = 5.0 - beam_w
    wl, Mb = 1.8 + 4.8, -mu / 1e3
    x = 5.0 - (wl * 5.0 / 2 + Mb / 5.0) / (wl / 2)  # M(x) = Mb x / L + w x (L - x) / 2 = 0, from B8
    left = {rr.support: rr for rr in rows}["B8"]
    assert left.ext_left >= x + max(0.17, 12 * 0.012, ln / 16) - 1e-9
    assert left.ext_left == pytest.approx(math.ceil((x + max(0.17, 0.144, ln / 16)) / 0.05 - 1e-9) * 0.05, abs=0.051)
    assert r.status == "OK" and not r.notes
    # a larger bar: wider apart, at most min(3h, 450 mm) (7.7.2.3)
    r16 = DC.deck_top_bars(m, bar="DB16")[0]
    assert r16.bar == "DB16" and r16.spacing == pytest.approx(0.45)
    # no topping: the units rest simply supported - no top bars
    _assign(m, _hc(m, cats, topping=0.0), "HC0")
    assert DC.deck_top_bars(m) == []


def test_top_bars_tab(app, cats):
    from structstudio.app.deck_check_dialog import DeckCheckDialog
    from structstudio.app.document import Document
    m = _model(xs=(5.0, 5.0), ys=(4.8,))
    _with_bars(m)
    _assign(m, _hc(m, cats), "HC")
    for a in m.areas:
        m.add_area_load(a, "Live", 3.0)
    doc = Document(m)
    dl = DeckCheckDialog(m, doc=doc)
    assert dl.top_table.rowCount() == 1 and dl.top_table.item(0, 2).text() == "B6"
    assert dl.top_table.item(0, 8).text().startswith("DB12 @ ")
    dl.top_bar.setCurrentIndex(dl.top_bar.findData("DB16"))
    assert dl.top_table.item(0, 8).text().startswith("DB16 @ ") and doc.model.design.deck_top_bar == "DB16"
    dl.close()


# ------------------------------------- the capacity chosen from the table (owner's ask, D/C)
def test_capacity_chosen_from_the_table(cats):
    m = _model(xs=(3.0, 3.0, 3.0))
    d = _deck(m, cats)
    d.capacity, d.allowable, d.max_span = "chosen", 5.0, 3.0  # the cell of span 3.0 (single span)
    assert D.allowable_load(d, 2.4, 1) == (pytest.approx(5.0), False, "capacity chosen")
    assert D.allowable_load(d, 2.4, 3)[0] == pytest.approx(5.0)  # (the value chosen, whatever the table)
    assert D.allowable_load(d, 3.1, 1) == (None, False, "span over that of the capacity chosen")
    _assign(m, d)
    for a in m.areas:
        m.add_area_load(a, "Live", 4.0)
    rows = DC.deck_checks(m)
    ok = [c for c in rows if c.status == "OK"]
    assert ok and all(c.ratio == pytest.approx(4.0 / 5.0) for c in ok)  # D/C = load / capacity chosen
    d2 = copy.deepcopy(d)
    d2.max_span = 2.5  # shorter than the spans: they fail, with the reason
    c = DC.deck_checks(m, decks={"DK": d2})[0]
    assert c.status == "NG" and "span over that of the capacity chosen" in c.problems


def test_capacity_table_in_the_form(app, cats):
    """(owner's asks) The catalog's table shown, not picked from (changed on purpose: the cell pick of
    earlier today removed); its source in the tooltip; no table: not designed here."""
    from structstudio.app.deck_dialog import DeckSectionsDialog
    from structstudio.app.document import Document
    doc = Document(_model(xs=(3.0,)))
    dl = DeckSectionsDialog(doc)
    dl.add()
    dl.company.setCurrentText("Synthetic Precast Co")
    dl.top_choice.setCurrentIndex(dl.top_choice.findData(50.0))
    assert dl.source.text() == "" and "Source:" in dl.source.toolTip()
    assert dl.cap_table.rowCount() == 1 and dl.cap_table.columnCount() == 3 and "manufacturer" in dl.cap_label.text()
    assert dl.cap_table.selectionMode() == QtWidgets.QAbstractItemView.NoSelection
    assert dl.g_ps.isHidden() and dl.unit_w.isHidden()  # (no strands, no sheet weight to type)
    # (changed on purpose 17 Dec 2026, owner's ask: Check / No check, one of two)
    dl.check_off.setChecked(True)
    assert "No check" in dl.cap_label.text() and dl.cap_table.isHidden()
    dl.accept()
    assert doc.model.shell_sections["DECK1"].deck.design is False


# ------------------------------ a typed precast unit: its strength computed (owner's asks)
HC = dict(kind="hollow_core", b=1.2, h=0.2, t=0.05, fc=40e6, fc_top=28e6, n_strands=8, a_strand=98.7e-6,
          cover=0.04, fpu=1860e6, gamma_p=0.28, fpi_ratio=0.70, losses=0.20, cores=6, core_d=0.15)


def test_precast_strength_by_hand():
    from structstudio.design import precast as PC
    ps = PC.strength(**HC)
    # the unit: 1.2 x 0.2 less 6 cores of 150 at mid-depth
    A = 1.2 * 0.2 - 6 * math.pi * 0.075 ** 2
    I = 1.2 * 0.2 ** 3 / 12 - 6 * math.pi * 0.075 ** 4 / 4
    assert ps.A_unit == pytest.approx(A, rel=1e-9) and ps.yb_unit == pytest.approx(0.1) and ps.I_unit == pytest.approx(I, rel=2e-3)
    # fps (20.3.2.3.1): gamma_p 0.28, beta1 0.85 (topping 28 MPa), rho_p = Aps / (b dp), dp = 250 - 40
    Aps, dp = 8 * 98.7e-6, 0.21
    fps = 1860e6 * (1 - 0.28 / 0.85 * Aps / (1.2 * dp) * 1860 / 28)
    a = Aps * fps / (0.85 * 28e6 * 1.2)  # in the 50 mm topping
    assert ps.fps == pytest.approx(fps) and ps.a == pytest.approx(a, rel=1e-6) and a < 0.05
    assert ps.Mn == pytest.approx(Aps * fps * (dp - a / 2), rel=1e-6) and ps.phi == 0.9
    assert ps.phi_mn == pytest.approx(0.9 * Aps * fps * (dp - a / 2) / 1.2, rel=1e-6)
    # shear (Table 22.5.6.2): bw = 1200 - 6 x 150, d = max(dp, 0.8 h); near the support Vu dp / Mu -> 1
    rt = math.sqrt(40)
    vc = min(0.05 * rt + 4.8, 0.42 * rt) * 1e6 * 0.3 * max(0.21, 0.8 * 0.25)
    assert ps.phi_vc(0.01, 6.0) == pytest.approx(0.75 * vc / 1.2, rel=1e-6)
    # mid-span: Vu = 0, (a) gives 0.05 sqrt(f'c) bw d, at least 0.17 sqrt(f'c) bw d
    assert ps.phi_vc(3.0, 6.0) == pytest.approx(0.75 * 0.17 * rt * 1e6 * 0.3 * 0.21 / 1.2, rel=1e-6)
    # the table: the least of moment, shear and live deflection
    rows = PC.load_table(ps, 3.5e3, [6.0])
    wM = (8 * ps.phi_mn / 36 - 1.2 * 3.5e3) / 1.6
    wV = (ps.phi_vc(0.125, 6.0) / (3.0 - 0.125) - 1.2 * 3.5e3) / 1.6
    wD = 384 * ps.EI * (6 / 360) / (5 * 6 ** 4)
    assert rows[0][1] == pytest.approx(min(wM, wV, wD))
    # crack control (24.4.3.2, 24.4.3.3): 0.0018 t, spacing <= min(5 t, 450)
    req, smax, dc, ok = PC.crack_control(0.05, math.pi * 0.006 ** 2 / 4 / 0.2, 0.2)
    assert req == pytest.approx(90e-6) and smax == pytest.approx(0.25) and ok and dc == pytest.approx(0.8)


def _manual_hc(m):
    # (5 strands from 20 Dec 2026, on purpose: of the 8 before, one sat inside a core - the strand
    # check now says so; 5 fill the inner webs with the cover asked)
    d = D.DeckData(kind="hollow_core", h=0.2, width=1.2, cores=6, core_d=0.15, topping=0.05, unit_fc=40e3,
                   strands=5, strand_area=98.7e-6, strand_d=0.0127, strand_cover=0.04, strand_fpu=1860e3,
                   strand_form="strand")
    _assign(m, d, "HCM")
    return d


def test_manual_precast_checked_by_its_strength():
    m = _model(xs=(6.0,), ys=(4.8,))
    m.materials[next(iter(m.materials))].fc = 28e3
    d = _manual_hc(m)
    for a in m.areas:
        m.add_area_load(a, "Live", 3.0)
    rows = DC.deck_checks(m)
    c = rows[0]
    assert c.status == "OK" and c.calc["cls"] in ("U", "T", "C")
    assert c.ratio == pytest.approx(max(c.mu_ratio, c.vu_ratio, c.defl_ratio))
    # Mu / phi Mn by hand: l = clear + h (<= centres), wu the largest factored load with its own weight
    from structstudio.design import precast as PC
    ps = PC.from_deck(d, m.units, 28e3)
    wts = D.deck_weight(d, m.materials[m.shell_sections["HCM"].material].weight_density)
    wu, _ = DC.factored_load(m, rows[0].area, wts)
    beam = next(f for f in m.frames.values() if f.type == "Beam")
    clear = 6.0 - m.frame_sections[beam.section].t2
    l = min(clear + 0.25, 6.0)
    assert c.mu_ratio == pytest.approx(wu * 1e3 * l * l / 8 / ps.phi_mn)
    # not designed: no check at all
    d.design = False
    assert {r.status for r in DC.deck_checks(m)} == {"Not checked"}  # (renamed on purpose 17 Dec 2026)


def test_manual_form_computes_the_table(app, cats):
    from structstudio.app.deck_dialog import DeckSectionsDialog
    from structstudio.app.document import Document
    m = _model(xs=(3.0,))
    m.materials[next(iter(m.materials))].fc = 28e3
    doc = Document(m)
    dl = DeckSectionsDialog(doc)
    dl.add()
    dl.company.setCurrentText("Synthetic Precast Co")
    dl.top_choice.setCurrentIndex(dl.top_choice.findData(50.0))
    dl.typed.setChecked(True)  # Manual from the catalog's values
    # (changed on purpose 17 Dec 2026, owner's ask: the strands a catalog does not give start from
    # the kind's typical values, so the table is computed at once)
    # (4 from 20 Dec 2026, on purpose: the typical hollow core's wires - what fits its webs)
    assert not dl.g_ps.isHidden() and dl.strands.value() == 4 and "Computed" in dl.cap_label.text()
    for w, v in ((dl.unit_fc, 40000.0), (dl.strands, 8), (dl.strand_area, 98.7), (dl.strand_d, 12.7),
                 (dl.strand_cover, 40.0), (dl.strand_fpu, 1860000.0)):
        w.setValue(v)
    # (3 rows from 17 Dec 2026, on purpose: phi Vc at h/2 added under the live load and what governs)
    assert "Computed" in dl.cap_label.text() and dl.cap_table.rowCount() == 3 and dl.cap_table.columnCount() > 3
    assert "phi Mn" in dl.ps_note.text()
    dl.mesh.setCurrentIndex(dl.mesh.findData("mesh"))
    dl.mesh_d.setValue(6.0)
    dl.mesh_s.setValue(200.0)
    assert "D/C 0.80 OK" in dl.mesh_info.text()
    dl.lay_from.setCurrentIndex(dl.lay_from.findData("manual"))
    dl.lay_off.setValue(0.3)
    dl.accept()
    d = doc.model.shell_sections["DECK1"].deck
    assert d.edited and d.strands == 8 and not d.tables and d.mesh == "mesh" and d.layout_offset == pytest.approx(0.3)
    from structstudio.design import precast as PC
    assert PC.designable(d)


def test_layout_per_floor_direction_and_arrangement(app, cats):
    """(owner's ask) Assign > Slab > Deck / Precast Layout: the panels' span along X, Y, an angle or
    a beam (the floor's local 1), and the arrangement of the panels for that floor."""
    from types import SimpleNamespace
    from structstudio.app.deck_layout_dialog import DeckLayoutDialog
    from structstudio.app.document import Document
    from structstudio.mesh.geometry import shell_axes
    import numpy as np
    m = _model(xs=(5.0,), ys=(4.0,))
    _assign(m, _hc(m, cats))
    an = next(iter(m.areas))
    P = np.array([m.points[p].xyz for p in m.areas[an].points], float)
    for u in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (math.cos(0.5), math.sin(0.5), 0.0)):
        e1 = shell_axes(P, DC.deck_angle(m, an, u))[0]
        assert e1 @ np.array(u) == pytest.approx(1.0, abs=1e-9)
    doc = Document(m)
    beam_y = next(n for n, f in m.frames.items() if f.type == "Beam"
                  and abs(m.points[f.point_i].x - m.points[f.point_j].x) < 1e-9)
    dl = DeckLayoutDialog(doc, [an], [beam_y])
    assert dl.dir.currentData() == "beam" and dl.beam.currentText() == beam_y
    dl.layout_.setCurrentIndex(dl.layout_.findData("center"))
    dl.accept()
    a = doc.model.areas[an]
    e1 = shell_axes(P, a.angle)[0]
    assert abs(e1[1]) == pytest.approx(1.0) and a.deck_layout == "center"  # (spans along Y now)
    lay = DC.deck_layout(doc.model, an)
    widths = [p.v1 - p.v0 for p in lay.panels]
    assert widths[0] == pytest.approx(widths[-1]) and widths[0] < 1.2  # (equal remainders both edges)
    doc.undo()
    assert doc.model.areas[an].deck_layout is None
    # the menu: floors without a deck section are not taken
    from structstudio.app.menu_commands import MenuCommandsMixin
    told = []
    me = SimpleNamespace(doc=doc, state=SimpleNamespace(areas=[], frames=[]))
    import structstudio.app.menu_commands as MC
    orig = MC.QtWidgets.QMessageBox.information
    MC.QtWidgets.QMessageBox.information = lambda *a: told.append(a[2])
    try:
        MenuCommandsMixin.assign_deck_layout(me)
    finally:
        MC.QtWidgets.QMessageBox.information = orig
    assert told and "Select the deck / precast floors" in told[0]


def test_slab_wall_window_leaves_deck_out_and_mesh_colour(app, cats):
    """(owner's asks) Slab / Wall Sections: no deck sections, no Deck in "Used for" - kept as they are
    on OK; the crack-control result green when it passes, red when not; the arrangement drawn."""
    from structstudio.app.dialogs import DefineDialog, shell_section_factory
    from structstudio.app.document import Document
    m = _model(xs=(3.0,))
    _assign(m, _hc(m, cats), "HCD")
    doc = Document(m)
    d = DefineDialog(doc, "shell_sections", "Slab / Wall Sections", shell_section_factory)
    names = [d.list.item(i).text() for i in range(d.list.count())]
    assert "HCD" not in names and names
    d.list.setCurrentRow(0)
    cb = d.form.editors["type"]
    assert [cb.itemText(i) for i in range(cb.count())] == ["Slab", "Wall"]
    assert d._new_name("HCD") != "HCD1" or "HCD1" not in d.hidden
    d.copy()  # (a change, so OK writes the table)
    d.accept()
    assert "HCD" in doc.model.shell_sections and doc.model.shell_sections["HCD"].deck is not None
    from structstudio.app.deck_dialog import DeckSectionsDialog
    dl = DeckSectionsDialog(doc)
    dl.typed.setChecked(True)
    dl.mesh.setCurrentIndex(dl.mesh.findData("mesh"))
    dl.mesh_d.setValue(6.0)
    dl.mesh_s.setValue(200.0)
    assert "OK" in dl.mesh_info.text() and "20, 130, 40" in dl.mesh_info.styleSheet()
    dl.mesh_s.setValue(300.0)  # (over 5 t = 250 mm)
    assert "NG" in dl.mesh_info.text() and "200, 30, 30" in dl.mesh_info.styleSheet()
    dl.lay_from.setCurrentIndex(dl.lay_from.findData("center"))
    assert dl.lay_sketch.mode == "center"
    dl.reject()
