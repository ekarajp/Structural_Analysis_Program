"""ASTM A615 tables (14 Dec 2026): SI default and inch-pound choice, from the printed tables."""
import os
from unittest.mock import patch

import pytest

from structstudio import Model
from structstudio.catalog import rebar_catalog
from structstudio.model import project_settings as ps

# ACI CODE-318M-25 Appendix D (ASTM A615/A615M-24): bar No., diameter mm, area mm2, mass kg/m
SI = {"#3": (9.5, 71, .560), "#4": (12.7, 129, .994), "#5": (15.9, 199, 1.552), "#6": (19.1, 284, 2.235),
      "#7": (22.2, 387, 3.042), "#8": (25.4, 510, 3.973), "#9": (28.7, 645, 5.060),
      "#10": (32.3, 819, 6.404), "#11": (35.8, 1006, 7.907), "#14": (43.0, 1452, 11.38),
      "#18": (57.3, 2581, 20.24)}
# ACI 318-14 Appendix A: diameter in, area in2, weight lb/ft
INCH = {"#3": (.375, .11, .376), "#4": (.500, .20, .668), "#5": (.625, .31, 1.043), "#6": (.750, .44, 1.502),
        "#7": (.875, .60, 2.044), "#8": (1.000, .79, 2.670), "#9": (1.128, 1.00, 3.400),
        "#10": (1.270, 1.27, 4.303), "#11": (1.410, 1.56, 5.313), "#14": (1.693, 2.25, 7.65),
        "#18": (2.257, 4.00, 13.60)}


def test_default_astm_table_is_the_si_table_as_printed():
    cat = {e.name: e for e in rebar_catalog()["ASTM A615"]}
    assert set(cat) == set(SI)
    for name, (d, a, w) in SI.items():
        assert (cat[name].diameter, cat[name].area, cat[name].mass) == pytest.approx((d, a, w), abs=1e-9), name


def test_inch_pound_table_is_an_exact_conversion_and_named_apart():
    cat = {e.name: e for e in rebar_catalog()["ASTM A615 (inch-pound)"]}
    assert set(cat) == {f"{n} (in)" for n in INCH}
    lb_ft = .45359237 / .3048
    for name, (d, a, w) in INCH.items():
        e = cat[f"{name} (in)"]
        assert e.diameter == pytest.approx(d * 25.4, abs=1e-9)
        assert e.area == pytest.approx(a * 645.16, abs=.005)
        assert e.mass == pytest.approx(w * lb_ft, abs=5e-5)


def _model(standard, names):
    m = Model("astm")
    for e in rebar_catalog()[standard]:
        if e.name in names:
            m.rebar_sizes[e.name] = e.rebar_size(m.units)
    return m


def test_hooks_recognise_each_table_by_its_own_diameter():
    m = _model("ASTM A615 (inch-pound)", {"#6 (in)", "#11 (in)"})
    s = ps.hook_status(m, "#6 (in)")
    assert s["number"] == 19 and not s["review"]
    assert ps.hook_status(m, "#11 (in)", tie=True)["note"] == "Review tie size. Table 25.3.2 stops at No. 25."
    m.rebar_sizes["#6 (in)"].diameter = .0191 / m.units.factor("length")
    s = ps.hook_status(m, "#6 (in)")
    assert s["number"] is None and s["review"] and "0.750 in" in s["note"]
    # an SI name under the inch-pound standard (or the reverse) is not taken as a known bar
    m.rebar_sizes["#6"] = m.rebar_sizes.pop("#6 (in)")
    m.rebar_sizes["#6"].name = "#6"
    assert ps.hook_status(m, "#6")["number"] is None
    si = _model("ASTM A615", {"#6"})
    assert ps.hook_status(si, "#6")["number"] == 19
    si.rebar_sizes["#6"].standard = "ASTM A615 (inch-pound)"
    assert ps.hook_status(si, "#6")["number"] is None


@pytest.fixture(scope="module")
def app():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize("units", ["kN m", "N mm"])
def test_old_area_is_offered_only_with_consent(app, units):
    from PySide6.QtWidgets import QMessageBox as Msg
    from structstudio.app.document import Document
    from structstudio.app.rebar_manager import RebarSizesDialog
    m = _model("ASTM A615", {"#5", "#6"})
    m.rebar_sizes["#5"].area = 200.0 / 1e6 / m.units.factor("length") ** 2     # the old catalog's #5
    doc = Document(Model.from_json(m.convert_units(units).to_json()))
    before = doc.model.to_json()
    w = RebarSizesDialog(doc)
    try:
        w.table.selectRow(list(w.sizes).index("#6"))
        assert not w.btn_nominal.isEnabled()
        w.table.selectRow(list(w.sizes).index("#5"))
        assert w.btn_nominal.isEnabled()
        with patch.object(Msg, "question", return_value=Msg.No) as prompt:
            w.btn_nominal.click()
        assert "→ 199" in prompt.call_args.args[2]
        f = doc.model.units.factor("length")
        assert w.sizes["#5"].area * f * f * 1e6 == pytest.approx(200.0)
        with patch.object(Msg, "question", return_value=Msg.Yes):
            w.btn_nominal.click()
        assert doc.model.to_json() == before
        w._ok()
        size = doc.model.rebar_sizes["#5"]
        assert size.area * f * f * 1e6 == pytest.approx(199.0)
        assert size.diameter * f * 1000 == pytest.approx(15.9)
        assert doc.undo() and doc.model.to_json() == before
    finally:
        w.reject()


@pytest.mark.parametrize("units", ["kN m", "N mm", "kip in"])
def test_ok_without_review_leaves_an_old_model_as_it_was(app, units):
    """(review of 8095319) An old model whose #5 differs from the catalog in area and mass and
    carries notes: opening the sizes and pressing OK, with no Review, changes nothing."""
    from structstudio.app.document import Document
    from structstudio.app.rebar_manager import RebarSizesDialog
    m = _model("ASTM A615", {"#5", "#6"})
    old = m.rebar_sizes["#5"]
    old.area, old.mass, old.notes = 200.0 / 1e6 / m.units.factor("length") ** 2, None, "mark 17"
    doc = Document(Model.from_json(m.convert_units(units).to_json()))
    before = doc.model.to_json()
    w = RebarSizesDialog(doc)
    try:
        w.table.selectRow(list(w.sizes).index("#5"))
        assert w.btn_nominal.isEnabled()
        icons = [j for j in range(5) if not w.table.item(list(w.sizes).index("#5"), j).icon().isNull()]
        assert icons == [3, 4]
        w.ok_button.click()
        assert doc.model.to_json() == before and not doc.dirty and not doc.undo()
    finally:
        w.reject()
