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
