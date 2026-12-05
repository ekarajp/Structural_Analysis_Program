"""Define > Materials / Slab and Wall Sections forms (2026-12-05): the material type from a
list (Concrete, Steel, Rebar, Tendon, Other) with only its own fields and its typical values,
the colour picked (not typed), new floor sections thin shells, the one-way option only for
membranes."""
import os

import pytest

QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from structstudio.app import dialogs  # noqa: E402
from structstudio.app.document import Document  # noqa: E402
from structstudio.app.panels import ColorEditor  # noqa: E402
from structstudio.app.templates import new_building  # noqa: E402
from structstudio.model.properties import Material, ShellSection  # noqa: E402


@pytest.fixture(scope="module")
def app():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _model():
    return new_building(x_spacings=(6,), y_spacings=(5,), story_heights=(3.5,), grid_only=False)


def _form(app, obj, model):
    f = dialogs.DataclassForm(obj, skip=("name",), model=model)
    f.show()
    app.processEvents()
    return f


def _shown(f, name):
    return f.show_if.shown(name)


def test_material_type_list_and_its_own_fields(app):
    m = _model()
    f = _form(app, dialogs.material_factory("M1", m), m)
    cb = f.editors["type"]
    assert [cb.itemText(i) for i in range(cb.count())] == ["Concrete", "Steel", "Rebar", "Tendon", "Other"]
    assert _shown(f, "fc") and not _shown(f, "fy") and not _shown(f, "fu") and _shown(f, "nu")
    cb.setCurrentText("Steel")
    assert not _shown(f, "fc") and _shown(f, "fy") and _shown(f, "fu") and _shown(f, "nu")
    cb.setCurrentText("Rebar")
    assert _shown(f, "fy") and not _shown(f, "nu") and not _shown(f, "G")  # a bar: uniaxial
    cb.setCurrentText("Other")
    assert all(_shown(f, n) for n in ("fc", "fy", "fu", "nu", "G"))


def test_type_change_fills_the_typical_values_but_keeps_what_was_typed(app):
    m = _model()  # kN, m
    f = _form(app, dialogs.material_factory("M1", m), m)
    f.editors["weight_density"].setText("25")  # typed by the user
    f.editors["type"].setCurrentText("Rebar")
    assert float(f.editors["E"].text()) == pytest.approx(200e6)  # the concrete E was the default
    assert float(f.editors["fy"].text()) == pytest.approx(390e3)
    assert f.editors["weight_density"].text() == "25"  # kept
    v = f.values()
    assert v["type"] == "Rebar" and v["fy"] == pytest.approx(390e3) and v["weight_density"] == 25.0


def test_an_older_type_is_kept_and_marked(app):
    m = _model()
    f = _form(app, Material("AL", type="Aluminum", E=70e6), m)
    cb = f.editors["type"]
    assert cb.currentText() == "Aluminum" and "not supported" not in cb.currentText()
    assert f.values()["type"] == "Aluminum"


def test_colour_is_picked_not_typed(app):
    m = _model()
    mat = dialogs.material_factory("M1", m)
    f = _form(app, mat, m)
    ed = f.editors["color"]
    assert isinstance(ed, ColorEditor) and ed.value() is None
    ed.set_value("#FF8800")
    assert f.values()["color"] == "#ff8800"
    ed.set_value(None)  # Automatic
    assert f.values()["color"] is None
    sec = ShellSection("S", "C28", color="#123456")
    f2 = _form(app, sec, m)
    assert isinstance(f2.editors["color"], ColorEditor) and f2.values()["color"] == "#123456"


def test_new_floor_section_is_a_thin_shell_without_the_one_way_option(app):
    m = _model()
    sec = dialogs.shell_section_factory("S_NEW", m)
    assert (sec.type, sec.model_type) == ("Slab", "ShellThin")
    f = _form(app, sec, m)
    assert isinstance(f.editors["material"], QtWidgets.QComboBox)  # the model's materials
    assert not _shown(f, "one_way_load")
    f.editors["model_type"].setCurrentText("Membrane")
    assert _shown(f, "one_way_load") and not _shown(f, "bending_thickness")
    f.editors["one_way_load"].setChecked(True)
    assert f.values()["one_way_load"] is True
    f.editors["model_type"].setCurrentText("ShellThick")  # a shell: no one-way load
    assert not _shown(f, "one_way_load") and f.values()["one_way_load"] is False
    assert not _shown(f, "fpc1")
    f.editors["post_tensioned"].setChecked(True)
    assert _shown(f, "fpc1") and _shown(f, "fpc2")


def test_units_on_every_field_with_a_quantity(app):
    from structstudio.app import forms
    from structstudio.display_units import DisplayUnits
    m = _model()
    old = forms.DISPLAY["units"]
    forms.DISPLAY["units"] = DisplayUnits.of(m)
    try:
        f = _form(app, dialogs.material_factory("M1", m), m)
        labels = {}
        for i in range(f.form.rowCount()):
            lab = f.form.itemAt(i, QtWidgets.QFormLayout.LabelRole)
            fld = f.form.itemAt(i, QtWidgets.QFormLayout.FieldRole)
            if lab and fld:
                labels[next(k for k, v in f.editors.items() if v is fld.widget())] = lab.widget().text()
        for name in ("E", "G", "weight_density", "mass_density", "alpha", "fc", "fy", "fu"):
            assert "[" in labels[name], (name, labels[name])
    finally:
        forms.DISPLAY["units"] = old


def test_automatic_colour_is_shown_and_notes_take_lines(app):
    m = _model()
    f = _form(app, dialogs.material_factory("M1", m), m)
    ed = f.editors["color"]
    assert ed.value() is None and ed.auto_color and ed.auto_color.startswith("#")
    assert ed.auto_color in ed.button.text() and ed.auto_color in ed.button.styleSheet()
    notes = f.editors["notes"]
    assert isinstance(notes, QtWidgets.QPlainTextEdit)
    notes.setPlainText("line 1\nline 2")
    assert f.values()["notes"] == "line 1\nline 2"
    assert "nonlinear" not in f.editors  # (its own dialog)


def test_nonlinear_properties_default_curve_and_saved_with_the_materials(app):
    from structstudio.app.nonlinear_material_dialog import NonlinearMaterialDialog, default_nonlinear, stress_strain
    m = _model()
    con = m.materials["C28"]
    nm = default_nonlinear(con, m)
    assert nm.type == "Concrete02" and nm.params["fpc"] == pytest.approx(-abs(con.fc))
    (e, s), _ = stress_strain(nm)
    assert s.min() == pytest.approx(-abs(con.fc), rel=2e-3)  # the peak of the curve is f'c
    reb = Material("SD40", type="Rebar", E=200e6, fy=390e3)
    nr = default_nonlinear(reb, m)
    assert nr.type == "Steel02" and nr.params["Fy"] == 390e3
    (e, s), _ = stress_strain(nr)
    assert s.max() == pytest.approx(390e3, rel=0.1)
    cyc = stress_strain(nr, cyclic=True)
    assert len(cyc) == 1 and cyc[0][1].min() < 0 < cyc[0][1].max()
    # the dialog: confined concrete (Mander) chosen, OK -> saved with the materials on OK
    doc = Document(m)
    d = dialogs.DefineDialog(doc, "materials", "Materials", dialogs.material_factory)
    mat = d.table["C28"]
    n = NonlinearMaterialDialog(mat, m, None, d)
    assert n.curve.currentData() == "unconfined"
    assert float(n.edits["fc"].text()) == pytest.approx(abs(mat.fc))  # from the material
    n.curve.setCurrentIndex(n.curve.findData("mander"))
    n._ok()
    assert n.result.type == "Concrete02" and n.result.curve == "mander"
    assert abs(n.result.params["fpc"]) > abs(mat.fc)  # f'cc > f'c
    d.nl_table[n.result.name] = n.result
    mat.nonlinear = n.result.name
    d.accept()
    assert doc.model.materials["C28"].nonlinear == "C28"
    got = doc.model.nonlinear_materials["C28"]
    assert got.curve == "mander" and got.inputs["rho_s"] == 0.01


def test_nonlinear_link_saved_and_opened():
    from structstudio.app.nonlinear_material_dialog import default_nonlinear
    from structstudio.model import Model
    m = _model()
    nm = default_nonlinear(m.materials["C28"], m)
    m.nonlinear_materials[nm.name] = nm
    m.materials["C28"].nonlinear = nm.name
    m.materials["C28"].notes = "two\nlines"
    m2 = Model.from_json(m.to_json())
    assert m2.materials["C28"].nonlinear == "C28" and m2.materials["C28"].notes == "two\nlines"
    assert m2.nonlinear_materials["C28"].params == pytest.approx(nm.params)


def test_model_names_shown_say_the_behaviour_not_another_programs_code():
    import re
    from structstudio.app.nonlinear_material_dialog import CURVES, MODELS
    for t, (title, rows) in MODELS.items():
        assert not re.search(r"(Concrete|Steel)0\d|OpenSees", title), title
    for c, (title, help_, rows) in CURVES.items():
        assert not re.search(r"(Concrete|Steel)0\d|OpenSees", title + help_), title
        assert all(not re.search(r"(Concrete|Steel)0\d|OpenSees", lab) for _, lab, _, _ in rows)


def test_curve_inputs_follow_the_units():
    from structstudio.app.nonlinear_material_dialog import make_curve
    from structstudio.units import UnitSystem
    nm = make_curve("X", "mander", {"fc": 28e3, "fyh": 390e3, "rho_s": 0.01, "ke": 0.75})
    km, nmm = UnitSystem("kN", "m", "C"), UnitSystem("N", "mm", "C")
    c = nm.convert_units(km, nmm)
    assert c.inputs["fc"] == pytest.approx(28.0) and c.inputs["fyh"] == pytest.approx(390.0)
    assert c.inputs["rho_s"] == 0.01


def test_every_material_has_a_curve_concrete_default_with_tension(app):
    from structstudio.app.nonlinear_material_dialog import NonlinearMaterialDialog, default_nonlinear, stress_strain
    m = _model()
    nm = default_nonlinear(m.materials["C28"], m)
    assert nm.params["ft"] == pytest.approx(0.1 * abs(m.materials["C28"].fc))  # with tension
    comp, ten = stress_strain(nm)
    assert ten[1].max() == pytest.approx(nm.params["ft"], rel=0.02)  # the tension branch reaches ft
    doc = Document(m)
    d = dialogs.DefineDialog(doc, "materials", "Materials", dialogs.material_factory)
    assert "default" in d.nl_state.text()  # no switch: the default curve, said
    n = NonlinearMaterialDialog(d.table["C28"], m, None, d)
    n.show()
    app.processEvents()
    assert n.tplot.isVisible() and n.tplot.branches  # the enlarged tension graph
    assert not any(b.text() == "Keep it linear" for b in n.findChildren(QtWidgets.QPushButton))
