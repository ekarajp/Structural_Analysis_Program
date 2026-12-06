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


# ---------------------------------------------------------------- nonlinear properties
def _nl():
    from structstudio.app import nonlinear_material_dialog as nl
    return nl


@pytest.fixture()
def quiet(monkeypatch):
    """Message boxes recorded, not shown."""
    seen = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", staticmethod(lambda *a, **k: seen.append(a[2])))
    return seen


def _define(m):
    doc = Document(m)
    return doc, dialogs.DefineDialog(doc, "materials", "Materials", dialogs.material_factory)


def _edit_law(d, curve=None, **typed):
    """What the Nonlinear Properties button does, with ``curve`` chosen and values typed."""
    nl = _nl()
    d._commit_form()
    mat = d.table[d._current]
    cur = d.nl_table.get(mat.nonlinear) if mat.nonlinear else None
    n = nl.NonlinearMaterialDialog(mat, d.doc.model, cur, d, name=d._free_law_name(mat.name))
    if curve:
        n.curve.setCurrentIndex(n.curve.findData(curve))
    for k, v in typed.items():
        n.edits[k].setText(v)
    n._ok()
    assert n.result is not None or n.is_default, "the values were refused"
    d.set_law(mat, n.result)
    return n


def test_default_curves_from_the_material_and_the_points_of_the_graph(app):
    nl = _nl()
    m = _model()
    con = m.materials["C28"]
    # default (6 Dec 2026, deliberate): Popovics-Thorenfeldt - starts with E, peaks at f'c
    dn = nl.default_nonlinear(con, m)
    assert (dn.curve, dn.type) == ("thorenfeldt", "ConcreteThorenfeldt") and nl.is_default(dn, con, m)
    assert dn.params["Ec"] == con.E and dn.params["fpc"] == -con.fc and dn.params["epscu"] == -0.0035
    assert nl.key_points(dn)["peak"][1] == pytest.approx(-con.fc)
    # Kent-Park, chosen
    nm = nl.make_curve("C28", "unconfined", nl.default_inputs("unconfined", con, m), con, m)
    assert (nm.curve, nm.type) == ("unconfined", "Concrete02") and not nl.is_default(nm, con, m)
    assert nm.params["fpc"] == pytest.approx(-abs(con.fc)) and nm.params["ft"] == pytest.approx(0.1 * con.fc)
    # eps_c0 = 2 f'c / E: the curve starts with the modulus of the material
    assert nm.params["epsc0"] == pytest.approx(-2 * con.fc / con.E)
    assert 2 * nm.params["fpc"] / nm.params["epsc0"] == pytest.approx(con.E)
    comp, ten = nl.stress_strain(nm)
    assert comp[1].min() == pytest.approx(-con.fc, rel=1e-12)  # the drawn curve passes through the peak
    assert ten[1].max() == pytest.approx(0.1 * con.fc, rel=1e-12)
    kp = nl.key_points(nm)
    assert kp["peak"] == pytest.approx((-2 * con.fc / con.E, -con.fc)) and kp["ultimate"][0] == -0.005
    # steel: the hardening goes to fu at eps_u; no fu: fu = 1.25 fy assumed
    reb = Material("SD40", type="Rebar", E=200e6, fy=390e3, fu=560e3)
    # default (6 Dec 2026, deliberate): yield plateau and hardening for rebar and mild steel
    pl = nl.default_nonlinear(reb, m)
    assert (pl.curve, pl.type) == ("plateau", "SteelPlateau")
    assert pl.inputs == {"eps_sh": 0.01, "eps_u": 0.10, "p": 2.0}
    kpp = nl.key_points(pl)
    assert kpp["hardening"] == (0.01, 390e3) and kpp["at_eu"][1] == pytest.approx(560e3, rel=1e-9)
    nr = nl.make_curve("SD40", "smooth", {"eps_u": 0.10}, reb, m)
    assert (nr.curve, nr.type) == ("smooth", "Steel02")
    assert nr.params["b"] == pytest.approx((560e3 - 390e3) / (200e6 * (0.10 - 390e3 / 200e6)))
    kp = nl.key_points(nr)
    assert kp["yield"] == pytest.approx((390e3 / 200e6, 390e3)) and kp["at_eu"][1] == pytest.approx(560e3, rel=5e-3)
    ss = nl.default_nonlinear(Material("SS", type="Steel", E=200e6, fy=245e3), m)
    assert ss.curve == "plateau" and ss.params["epssh"] == 0.015 and ss.params["fu"] == pytest.approx(1.25 * 245e3)
    assert nl.key_points(ss)["at_eu"][1] == pytest.approx(1.25 * 245e3, rel=1e-9)
    assert nl.default_nonlinear(Material("T", type="Tendon", E=195e6, fy=1675e3, fu=1860e3), m).curve == "smooth"
    sb = nl.make_curve("SS", "bilinear", {"eps_u": 0.15}, Material("SS", type="Steel", E=200e6, fy=245e3), m)
    assert nl.key_points(sb)["at_eu"][1] == pytest.approx(1.25 * 245e3, rel=1e-6)
    cyc = nl.stress_strain(nr, cyclic=True)
    assert len(cyc) == 1 and cyc[0][1].min() < 0 < cyc[0][1].max()
    # other types by what they have; a material without the value: said in words
    assert nl.default_nonlinear(Material("A", type="Aluminum", E=70e6, fy=240e3), m).curve == "smooth"
    assert nl.default_nonlinear(Material("O", type="Other", E=70e6, fy=240e3), m).curve == "plateau"
    assert nl.default_nonlinear(Material("O", type="Other", E=20e6, fc=20e3), m).curve == "thorenfeldt"
    with pytest.raises(ValueError, match="compressive strength f'c"):
        nl.default_nonlinear(Material("N", type="Concrete", E=25e6), m)


def test_mander_curve_starts_with_e_and_matches_its_formula(app):
    # (the engine material of a confined core: kept for the sections, no longer a material's curve)
    from structstudio.model.nonlinear import NonlinearMaterial
    nl = _nl()
    m = _model()
    con = m.materials["C28"]
    nm = NonlinearMaterial.mander_concrete("C", con.fc, 390e3, 0.01, 0.75, Ec=con.E, ft_ratio=0.1)
    assert nm.type == "ConcreteMander" and nm.params["Ec"] == con.E
    fco, fl = con.fc, 0.5 * 0.75 * 0.01 * 390e3
    fcc = fco * (-1.254 + 2.254 * (1 + 7.94 * fl / fco) ** 0.5 - 2 * fl / fco)
    ecc = 0.002 * (1 + 5 * (fcc / fco - 1))
    assert nm.params["fpc"] == pytest.approx(-fcc) and nm.params["epsc0"] == pytest.approx(-ecc)
    assert nm.params["epscu"] == pytest.approx(-(0.004 + 1.4 * 0.01 * 390e3 * 0.09 / fcc))
    from structstudio.engine.nonlinear.materials import make_material
    import numpy as np
    mat = make_material(nm.type, nm.params)
    assert mat.initial_tangent[0] == con.E  # (the parabola fit started with 0.57 E)
    r = con.E / (con.E - fcc / ecc)
    for x in (0.2, 0.7, 1.0, 1.8, 3.0):
        mat.set_trial(np.array([-x * ecc]))
        assert mat.stress[0] == pytest.approx(-fcc * x * r / (r - 1 + x ** r), rel=1e-12)
        e = 1e-9
        s0 = -fcc * (x - e) * r / (r - 1 + (x - e) ** r)
        s1 = -fcc * (x + e) * r / (r - 1 + (x + e) ** r)
        assert mat.tangent[0] == pytest.approx((s1 - s0) / (-2 * e * ecc), rel=1e-5, abs=1e-3 * con.E)
        mat.commit()
    comp, ten = nl.stress_strain(nm)
    assert comp[1].min() == pytest.approx(-fcc, rel=1e-12) and ten[1].max() == pytest.approx(0.1 * fco, rel=1e-9)


def test_mander_engine_material_cycles_and_clones(app):
    import numpy as np
    from structstudio.engine.nonlinear.materials import make_material
    from structstudio.model.nonlinear import NonlinearMaterial
    nm = NonlinearMaterial.mander_concrete("x", 28e3, 390e3, 0.01, 0.75, Ec=25e6, ft_ratio=0.1)
    m = make_material(nm.type, nm.params, n=3)
    c = m.clone()
    assert c.params() == m.params() and m.warning is None
    e0, lo = nm.params["epsc0"], []
    for a in (0.5, 1.0, 2.0, 3.0):
        for e in list(np.linspace(0, a * e0, 25)) + list(np.linspace(a * e0, 3e-4, 25)):
            m.set_trial(np.full(3, e))
            m.commit()
            lo.append(m.stress[0])
            env, _ = m._compr(np.array([min(e, 0.0)]))
            assert m.stress[0] >= env[0] - 1e-9 * abs(nm.params["fpc"])  # never beyond the envelope
    assert np.all(np.isfinite(lo)) and min(lo) == pytest.approx(nm.params["fpc"]) and 0 < max(lo) <= 2800.0 + 1e-9
    # Ec not above the secant stiffness at the peak: raised, said
    w = make_material("ConcreteMander", dict(fpc=-30e3, epsc0=-0.002, epscu=-0.004, Ec=10e6))
    assert w.warning and w.initial_tangent[0] == pytest.approx(1.02 * 15e6)


def test_values_no_curve_can_be_made_from_are_refused_in_words(app, quiet):
    nl = _nl()
    m = _model()
    con = m.materials["C28"]
    reb = Material("SD40", type="Rebar", E=200e6, fy=390e3, fu=560e3)
    for curve, mat, bad, word in (
            ("unconfined", con, {"eps_cu": 0.001}, "must be larger than the strain at f'c"),
            ("unconfined", con, {"eps_cu": 0.00224}, "must be larger than the strain at f'c"),
            ("unconfined", con, {"eps_c0": 0.05}, "out of range"),
            ("smooth", reb, {"eps_u": 0.001}, "beyond the yield strain")):
        inp = {**nl.default_inputs(curve, mat, m), **bad}
        with pytest.raises(ValueError, match=word):
            nl.make_curve("x", curve, inp, mat, m)
    # the hardening slope is not typed: it follows from the material's fu (b = 0 when fu = fy)
    assert nl.make_curve("x", "smooth", {"eps_u": 0.1, "b": 0.5}, reb, m).params["b"] == pytest.approx(
        (560e3 - 390e3) / (200e6 * (0.1 - 390e3 / 200e6)))
    flat = Material("SD40", type="Rebar", E=200e6, fy=390e3, fu=390e3)
    assert nl.make_curve("x", "smooth", {"eps_u": 0.1}, flat, m).params["b"] == 0.0
    assert "b" not in [r[0] for c in ("smooth", "bilinear") for r in nl.CURVES[c][3]]
    with pytest.raises(ValueError, match="fy / E"):
        nl.make_curve("x", "epp", {}, Material("W", type="Steel", E=1.0, fy=390e3), m)
    # the dialog: the message, no Python error text; nothing accepted
    n = nl.NonlinearMaterialDialog(con, m, None)
    n.edits["eps_cu"].setText("0.0019")
    assert "must be larger" in n.plot.message and "division" not in n.plot.message
    n._ok()
    assert n.result is None and not n.is_default and quiet and "must be larger" in quiet[-1]
    n.edits["eps_cu"].setText("abc")
    assert n.plot.message.startswith("Ultimate strain")  # (which box)


def test_the_dialog_reads_the_material_and_stores_only_what_differs(app, quiet):
    nl = _nl()
    m = _model()
    doc, d = _define(m)
    mat = d.table["C28"]
    assert d.nl_state.text() == "Popovics-Thorenfeldt (Collins & Mitchell) (default)"
    n = nl.NonlinearMaterialDialog(mat, m, None, d)
    assert n.curve.currentData() == "thorenfeldt" and "fc" not in n.edits and "fy" not in n.edits
    texts = [n.mat_form.itemAt(i, QtWidgets.QFormLayout.FieldRole).widget().text() for i in range(n.mat_form.rowCount())]
    assert texts == ["28000", "25000000"]  # f'c and E of the material, shown - not typed again
    assert not any(b.text() == "Keep it linear" for b in n.findChildren(QtWidgets.QPushButton))
    assert "not applied" in n.status.text()  # (what the curve does in this version, said)
    n.show()
    app.processEvents()
    assert n.tplot.isVisible() and n.tplot.branches and [t for *_, t in n.plot.markers][0].startswith("f'c 28000 at")
    # cyclic loading shown all the time, for concrete as for steel (no switch)
    assert n.cplot.branches and not hasattr(n, "cyclic")
    s2 = nl.NonlinearMaterialDialog(Material("SD40", type="Rebar", E=200e6, fy=390e3, fu=560e3), m, None)
    assert s2.cplot.branches and s2.tplot.isHidden()
    # OK with nothing changed: the default curve, nothing stored, the model untouched
    _edit_law(d)
    assert mat.nonlinear is None and d.nl_table == {} and d._same_as_model()
    # confined concrete is not a material's curve (the section's ties): not offered
    assert [n.curve.itemData(i) for i in range(n.curve.count())] == [
        "thorenfeldt", "unconfined", "hognestad", "concrete_epp"]
    n.curve.setCurrentIndex(n.curve.findData("unconfined"))
    assert "section" in n.help.text()
    # Kent-Park with another ultimate strain: stored, linked, named after the material
    n = _edit_law(d, "unconfined", eps_cu="0.004")
    assert not n.is_default and mat.nonlinear == "C28" and d.nl_table["C28"].curve == "unconfined"
    assert d.nl_state.text() == "Unconfined concrete (Kent-Park)"
    d.accept()
    got = doc.model.nonlinear_materials["C28"]
    assert doc.model.materials["C28"].nonlinear == "C28" and got.type == "Concrete02"
    assert got.inputs == {"eps_cu": 0.004, "tension": 1.0} and got.params["epscu"] == -0.004
    # the Default curve button: back to nothing stored
    doc, d = _define(doc.model)
    n = nl.NonlinearMaterialDialog(d.table["C28"], doc.model, d.nl_table["C28"], d)
    assert n.edits["eps_cu"].text() == "0.004"
    n.reset_default()
    assert n.curve.currentData() == "thorenfeldt" and n.edits["eps_cu"].text() == "0.0035"
    n._ok()
    d.set_law(d.table["C28"], n.result)
    d.accept()
    assert doc.model.materials["C28"].nonlinear is None and doc.model.nonlinear_materials == {}


def test_a_stored_curve_follows_the_material(app, quiet):
    m = _model()
    doc, d = _define(m)
    _edit_law(d, "unconfined", eps_cu="0.004")
    assert d.nl_table["C28"].params["fpc"] == -28000.0
    d.form.editors["fc"].setText("40000")  # f'c changed in the material form
    d.accept()
    law = doc.model.nonlinear_materials["C28"]
    assert doc.model.materials["C28"].fc == 40000.0 and law.inputs["eps_cu"] == 0.004
    assert law.params["fpc"] == -40000.0 and law.params["epsc0"] == pytest.approx(-2 * 40000.0 / 25e6)  # made again
    assert law.params == _nl().regenerate(law, doc.model.materials["C28"], doc.model).params
    # the type changed to steel: the concrete curve is not kept for it
    doc, d = _define(doc.model)
    d.form.editors["type"].setCurrentText("Steel")
    assert d.nl_state.text() == "Yield plateau and strain hardening (Mander) (default)"  # (follows the form at once)
    d.accept()
    assert doc.model.materials["C28"].nonlinear is None and doc.model.nonlinear_materials == {}
    assert doc.model.materials["C28"].fc is None  # (and the hidden f'c is not carried by a steel)


def test_copy_gets_its_own_curve_and_delete_leaves_none_behind(app, quiet):
    m = _model()
    doc, d = _define(m)
    _edit_law(d, eps_cu="0.004")
    d.copy()
    cp = d._current
    assert cp == "C28-1" and d.table[cp].nonlinear == "C28-1" and d.table["C28"].nonlinear == "C28"
    _edit_law(d, eps_cu="0.006")  # the copy's curve edited
    assert d.nl_table["C28-1"].inputs["eps_cu"] == 0.006 and d.nl_table["C28"].inputs["eps_cu"] == 0.004
    d.delete()
    assert "C28-1" not in d.nl_table and "C28" in d.nl_table


def test_a_curve_made_for_a_fiber_section_is_never_written_over(app, quiet):
    from structstudio.model.nonlinear import FiberSectionDef, NonlinearMaterial
    m = _model()
    own = {"fpc": -35000.0, "epsc0": -0.0025, "fpcu": -7000.0, "epscu": -0.006}
    m.nonlinear_materials["C28"] = NonlinearMaterial("C28", "Concrete01", dict(own))  # (as an API script names it)
    m.fiber_sections["F"] = FiberSectionDef("F", core_material="C28", cover_material="C28")
    doc, d = _define(m)
    assert d.nl_state.text().endswith("(default)")  # not the material's: it has no link
    _edit_law(d, eps_cu="0.004")
    assert d.table["C28"].nonlinear == "C28 (2)" and d.nl_table["C28"].params == own
    d.accept()
    assert doc.model.nonlinear_materials["C28"].params == own and "C28 (2)" in doc.model.nonlinear_materials
    doc, d = _define(doc.model)
    _edit_law(d, eps_cu="0.0035")  # back to the default: its own curve goes, the fiber one stays
    d.accept()
    assert list(doc.model.nonlinear_materials) == ["C28"] and doc.model.nonlinear_materials["C28"].params == own


def test_nonlinear_link_saved_opened_checked_and_pasted(app):
    from structstudio.app import commands
    from structstudio.model import Model
    nl = _nl()
    m = _model()
    con = m.materials["C28"]
    law = nl.make_curve("C28", "unconfined", {"eps_cu": 0.004, "tension": 1.0}, con, m)
    m.nonlinear_materials["C28"] = law
    con.nonlinear, con.notes = "C28", "two\nlines"
    m2 = Model.from_json(m.to_json())
    assert m2.materials["C28"].nonlinear == "C28" and m2.materials["C28"].notes == "two\nlines"
    assert m2.nonlinear_materials["C28"].params == pytest.approx(law.params)
    assert m2.nonlinear_materials["C28"].curve == "unconfined" and not m2.validate()
    # copied to another model with a member that uses the material: the curve goes with it
    f = next(iter(m.frames))
    clip = commands.copy_objects(m, [f], [], [])
    assert "C28" in clip.definitions["nonlinear_materials"]
    # a link to nothing: Check finds it (it used to be silently the default)
    del m2.nonlinear_materials["C28"]
    assert any(e.code == "UNKNOWN_NL_MATERIAL" for e in m2.validate())


def test_curve_inputs_follow_the_units():
    from structstudio.model.nonlinear import NonlinearMaterial
    from structstudio.units import UnitSystem
    nm = NonlinearMaterial("X", "ConcreteMander", {"fpc": -37e3, "epsc0": -0.005, "epscu": -0.017, "Ec": 25e6,
                                                   "lam": 0.1, "ft": 2.8e3, "Ets": 2.5e6},
                           curve="mander", inputs={"fyh": 390e3, "rho_s": 0.01, "ke": 0.75})
    c = nm.convert_units(UnitSystem("kN", "m", "C"), UnitSystem("N", "mm", "C"))
    assert c.inputs["fyh"] == pytest.approx(390.0) and c.inputs["rho_s"] == 0.01
    assert c.params["Ec"] == pytest.approx(25e3) and c.params["fpc"] == pytest.approx(-37.0)
    assert c.params["epsc0"] == -0.005


def test_a_curve_of_the_first_version_of_the_form_is_read(app):
    nl = _nl()
    m = _model()
    con = m.materials["C28"]
    from structstudio.model.nonlinear import NonlinearMaterial
    old = NonlinearMaterial("C28", "Concrete02", {"fpc": -28e3, "epsc0": -0.002, "fpcu": -5.6e3, "epscu": -0.005,
                                                  "lam": 0.1, "ft": 2.8e3, "Ets": 2.8e6},
                            curve="unconfined", inputs={"fc": 28e3, "eps_c0": 0.002, "eps_cu": 0.005, "tension": 1.0})
    assert nl.clean_inputs("unconfined", old.inputs) == {"eps_cu": 0.005, "tension": 1.0}
    # it was the default then; the default is another curve now, so it stays the Kent-Park it was
    again = nl.regenerate(old, con, m)
    assert again.curve == "unconfined" and not nl.is_default(again, con, m)
    assert again.params["epsc0"] == pytest.approx(-2 * con.fc / con.E)


def test_names_shown_say_the_behaviour_not_another_programs_code():
    import re
    nl = _nl()
    words = list(nl.MODELS.values())
    for title, help_, _, rows in nl.CURVES.values():
        words += [title, help_] + [r[1] for r in rows]
    assert not [w for w in words if re.search(r"(Concrete|Steel)0\d|OpenSees|ETABS|SAP2000", w)]


# ---------------------------------------------------------------- the forms
def test_a_new_material_has_the_values_of_its_type_and_round_ones_in_ksc(app):
    from structstudio.units import UnitSystem
    m = _model()
    con = dialogs.material_factory("N", m)
    assert (con.fc, con.E, con.weight_density, con.alpha) == (28e3, 25e6, 24.0, 9.9e-6)  # (f'c and alpha were missing)
    st = dialogs.material_factory("S", m, "Steel")
    assert (st.type, st.fy, st.fu, st.fc) == ("Steel", 245e3, 400e3, None)  # SS400, as the section manager's
    assert dialogs.material_factory("O", m, "Other").type == "Other"
    mt = _model().convert_units(UnitSystem("tonf", "m", "C"))  # a model in tonf: ksc values
    assert mt.units.force == "tonf"
    ksc = 98066.5 / mt.units.factor("stress")
    c2 = dialogs.material_factory("N", mt)
    assert c2.fc / ksc == pytest.approx(280.0) and c2.weight_density == pytest.approx(2.4)
    assert dialogs.material_factory("R", mt, "Rebar").fy / ksc == pytest.approx(4000.0)
    # changing the type in the form fills those round values (shown in ksc)
    from structstudio.app import forms
    from structstudio.display_units import DisplayUnits
    old = forms.DISPLAY["units"]
    forms.DISPLAY["units"] = DisplayUnits.of(mt)
    try:
        f = _form(app, c2, mt)
        f.editors["type"].setCurrentText("Rebar")
        shown = float(f.editors["fy"].text()) / f.scales["fy"][0] / ksc
        assert shown == pytest.approx(4000.0)
    finally:
        forms.DISPLAY["units"] = old


def test_add_says_why_a_name_is_refused_and_takes_a_type(app, quiet):
    m = _model()
    doc, d = _define(m)
    assert not d.add_named("") and "name" in quiet[-1]
    assert not d.add_named("C28") and "already defined" in quiet[-1]
    assert d.add_named("SD40", "Rebar") and d.table["SD40"].type == "Rebar" and d.table["SD40"].fy == 390e3
    assert d.nl_state.text() == "Yield plateau and strain hardening (Mander) (default)"


def test_a_value_refused_at_ok_can_be_typed_back(app, quiet):
    m = _model()
    doc, d = _define(m)
    d.form.editors["E"].setText("0")
    d.accept()
    assert d.result() == 0 and "E > 0" in quiet[-1]
    d.form.editors["E"].setText("25000000")  # as it was
    d.accept()
    assert d.result() == 1 and doc.model.materials["C28"].E == 25e6


def test_values_that_are_not_strengths_are_refused(app, quiet):
    m = _model()
    doc, d = _define(m)
    d.form.editors["fc"].setText("-28000")
    d.accept()
    assert d.result() == 0 and "cannot be negative" in quiet[-1]
    d.form.editors["fc"].setText("28000")
    d.form.editors["weight_density"].setText("x")
    d.accept()
    assert quiet[-1].startswith("C28: Unit weight:")  # (the label of the box, not the field's name)
    d.form.editors["weight_density"].setText("24")
    d.form.editors["type"].setCurrentText("Steel")
    d.form.editors["fy"].setText("400000")
    d.form.editors["fu"].setText("300000")
    d.accept()
    assert d.result() == 0 and "fu is smaller" in quiet[-1]


def test_blank_auto_fields_show_their_value_and_the_form_ends_with_the_notes(app):
    m = _model()
    f = _form(app, dialogs.material_factory("M1", m), m)
    assert f.editors["G"].placeholderText() == "auto: E / 2(1 + \u03bd) = 10416700"
    f.editors["E"].setText("30000000")
    assert f.editors["G"].placeholderText().endswith("= 12500000")
    sec = ShellSection("S", "C28")
    f2 = _form(app, sec, m)
    order = list(f2.editors)
    assert order[-2:] == ["color", "notes"] and "lateral_modifiers" not in order
    assert f2.editors["bending_thickness"].placeholderText() == "auto: the thickness"
    assert f2.editors["rebar_cover"].placeholderText() == "auto: 0.03 (30 mm)"


def test_section_form_one_way_for_floors_only_and_its_material_list(app):
    m = _model()
    m.materials["SD40"] = Material("SD40", type="Rebar", E=200e6, fy=390e3)
    sec = ShellSection("S", "C28", model_type="Membrane", one_way_load=True)
    f = _form(app, sec, m)
    assert _shown(f, "one_way_load")
    f.editors["type"].setCurrentText("Wall")  # a wall: no one-way load
    assert not _shown(f, "one_way_load") and f.values()["one_way_load"] is False
    cb = f.editors["material"]
    assert [cb.itemText(i) for i in range(cb.count())] == ["C28"]  # (a bar is not the material of a slab)
    f3 = _form(app, ShellSection("S", "GONE"), m)
    assert f3.editors["material"].currentText() == "GONE (not defined)"


def test_colour_row_says_reset_and_when_the_colour_shows(app):
    from structstudio.app import scene
    m = _model()
    old = scene.DISPLAY.get("color_by")
    try:
        scene.DISPLAY["color_by"] = "object"
        ed = _form(app, dialogs.material_factory("M1", m), m).editors["color"]
        assert ed.auto.text() == "Reset" and "by object type" in ed.hint.text() and "Automatic" in ed.button.text()
        scene.DISPLAY["color_by"] = "material"
        assert _form(app, dialogs.material_factory("M1", m), m).editors["color"].hint.text() == ""
    finally:
        scene.DISPLAY["color_by"] = old


def test_load_forms_offer_lists_and_say_what_the_boxes_are(app):
    from structstudio.model.loads import LinearStaticCase, LoadCombination, LoadPattern
    m = _model()
    f = _form(app, LoadPattern("Dead", "Dead", 1.0), m)
    assert isinstance(f.editors["type"], QtWidgets.QComboBox) and f.editors["type"].findText("Seismic") >= 0
    f = _form(app, LinearStaticCase("D", {"Dead": 1.0}), m)
    assert "type" not in f.editors and f.labels["nonlinear"].startswith("Iterate for tension")
    assert "Cd" in f.labels["cd"] and "Ie" in f.labels["ie"]
    assert isinstance(_form(app, LoadCombination("C"), m).editors["type"], QtWidgets.QComboBox)


def test_a_material_confined_curve_of_an_older_file_goes_back_to_unconfined(app, tmp_path):
    """Confinement is the section's (its ties), not the concrete's: a material that stored a
    confined (Mander) curve opens with the unconfined one and the user is told what it had;
    a confined curve that a fiber section names stays (as that section's material)."""
    from structstudio.model import Model
    from structstudio.model.nonlinear import FiberSectionDef, NonlinearMaterial
    m = _model()
    con = m.materials["C28"]
    old = NonlinearMaterial.mander_concrete("C28", con.fc, 390e3, 0.01, 0.75, Ec=con.E, ft_ratio=0.1)
    old.curve, old.inputs = "mander", {"fyh": 390e3, "rho_s": 0.01, "ke": 0.75, "eps_su": 0.09, "tension": 1.0}
    m.nonlinear_materials["C28"] = old
    con.nonlinear = "C28"
    core = NonlinearMaterial.mander_concrete("Core", con.fc, 390e3, 0.02, 0.75, Ec=con.E)
    core.curve, core.inputs = "mander", {"fyh": 390e3, "rho_s": 0.02}
    m.nonlinear_materials["Core"] = core
    m.add_material("C35", E=27e6, nu=0.2, fc=35e3)
    m.materials["C35"].type, m.materials["C35"].nonlinear = "Concrete", "Core"
    m.fiber_sections["F"] = FiberSectionDef("F", core_material="Core", cover_material="Core")
    path = tmp_path / "old.json"
    path.write_text(m.to_json(), encoding="utf-8")
    m2 = Model.from_json(str(path))
    assert m2.materials["C28"].nonlinear is None and m2.materials["C35"].nonlinear is None
    assert "C28" not in m2.nonlinear_materials  # (only the material used it)
    kept = m2.nonlinear_materials["Core"]  # (a fiber section's: its parameters unchanged)
    assert kept.type == "ConcreteMander" and kept.params == pytest.approx(core.params) and kept.curve == ""
    assert [n for n, _ in m2.retired_confinement] == ["C28", "C35"]
    assert not [e for e in m2.validate() if e.code == "UNKNOWN_NL_MATERIAL" and "Material" in e.message]
    # opened in the program: a warning per material, with the tie values it had
    doc = Document(_model())
    doc.notes.clear()
    doc.open(str(path))
    warn = [t for lvl, t in doc.notes if lvl == "warning" and "confined" in t]
    assert len(warn) == 2 and "ρs = 0.01" in warn[0] and "unconfined" in warn[0]
    # a file without one: no message, nothing changed
    assert Model.from_json(_model().to_json()).retired_confinement == []


@pytest.mark.parametrize("units, fc, E", [("kN m C", 28e3, 25e6), ("kgf cm C", 280.0, 253000.0),
                                          ("N mm C", 40.0, 30000.0)])
def test_the_other_concrete_curves_follow_their_formulas(app, units, fc, E):
    """Popovics-Thorenfeldt (Collins & Mitchell), Hognestad and the simple elastic-perfectly
    plastic curve: each starts with E, peaks at f'c, and has the stress of its formula at εcu;
    the same curve (in MPa) whatever the units; λ raised so unloading has no jump."""
    import numpy as np
    from structstudio.engine.nonlinear.materials import make_material
    from structstudio.model import Model
    nl = _nl()
    m = Model("x", units)
    mat = Material("C", type="Concrete", E=E, fc=fc)
    mpa = m.units.factor("stress") / 1e6
    f = fc * mpa
    for curve in ("thorenfeldt", "hognestad", "concrete_epp"):
        nm = nl.make_curve("C", curve, nl.default_inputs(curve, mat, m), mat, m)
        eng = make_material(nm.type, nm.params)
        assert eng.initial_tangent[0] == pytest.approx(E) and eng.warning is None
        kp = nl.key_points(nm)
        e0, s0 = kp["peak"]
        assert s0 == pytest.approx(-fc)
        ecu, scu = kp["ultimate"]
        if curve == "thorenfeldt":
            n, k = 0.8 + f / 17, max(1.0, 0.67 + f / 62)
            assert -e0 == pytest.approx(fc / E * n / (n - 1)) and nm.params["k"] == pytest.approx(k)
            x = ecu / e0
            assert scu == pytest.approx(-fc * x * n / (n - 1 + x ** (n * k)))
            assert ecu == -0.0035
        elif curve == "hognestad":
            assert -e0 == pytest.approx(2 * fc / E) and scu == pytest.approx(-0.85 * fc) and ecu == -0.0038
        else:
            assert -e0 == pytest.approx(fc / E) and scu == pytest.approx(-fc)
        # follows the envelope on the way up (engine stress at the formula points)
        mm = make_material(nm.type, nm.params)
        mm.set_trial(np.array([0.5 * e0]))
        assert mm.stress[0] == pytest.approx(eng._compr(np.array([0.5 * e0]))[0][0])
        # tension: ft = 0.1 f'c by default, none when switched off
        assert nm.params["ft"] == pytest.approx(0.1 * fc)
        off = nl.make_curve("C", curve, {**nl.default_inputs(curve, mat, m), "tension": 0.0}, mat, m)
        assert off.params["ft"] == 0.0
        # cyclic history: finite
        assert all(np.all(np.isfinite(b[1])) for b in nl.stress_strain(nm, True))


def test_steel_with_a_yield_plateau(app):
    """Skeleton: E to fy, flat to εsh, Mander's power curve to fu at εu (exact values, tangent
    = the derivative), the same in compression; cyclic: the plateau until the first reversal
    after yielding, then Bauschinger yielding (Steel02) from the reversal point; refused values
    in words; revert keeps the committed state."""
    import numpy as np
    from structstudio.engine.nonlinear.materials import SteelPlateau
    nl = _nl()
    m = _model()
    reb = Material("SD40", type="Rebar", E=200e6, fy=390e3, fu=560e3)
    st = SteelPlateau(390e3, 200e6, 560e3, 0.01, 0.10, p=2.0)
    ey = 390e3 / 200e6
    for e, want in ((0.5 * ey, 0.5 * 390e3), (0.005, 390e3), (0.01, 390e3), (0.10, 560e3), (0.12, 560e3),
                    (0.04, 560e3 - 170e3 * ((0.10 - 0.04) / 0.09) ** 2)):
        s, _ = st.skeleton(np.array([e]))
        assert s[0] == pytest.approx(want)
        assert st.skeleton(np.array([-e]))[0][0] == pytest.approx(-want)
    e = np.linspace(0.0105, 0.0995, 50)
    h = 1e-8
    num = (st.skeleton(e + h)[0] - st.skeleton(e - h)[0]) / (2 * h)
    assert np.allclose(num, st.skeleton(e)[1], rtol=1e-5)
    # cyclic: on the plateau, then a reversal - Bauschinger (yields before -fy), no plateau after
    mat = SteelPlateau(390e3, 200e6, 560e3, 0.01, 0.10)
    for x in np.linspace(0, 0.008, 40)[1:]:
        mat.set_trial(np.array([x])); mat.commit()
    assert mat.stress[0] == pytest.approx(390e3) and mat.P["virgin"][0]
    for x in np.linspace(0.008, 0.008 - 1.9 * ey, 40)[1:]:
        mat.set_trial(np.array([x])); mat.commit()
    # (an elastic unloading would be at 390 - 1.9 x 390 = -351 MPa: Bauschinger yields earlier, so less)
    assert not mat.P["virgin"][0] and 390e3 - 1.9 * 390e3 < mat.stress[0] < 0.0
    # a trial that is not committed changes nothing
    before = mat.stress.copy()
    mat.set_trial(np.array([-0.02])); mat.revert()
    mat.set_trial(np.array([mat.P["eps"][0]]))
    assert mat.stress[0] == pytest.approx(before[0])
    # the form: εsh outside, p outside - in words
    with pytest.raises(ValueError, match="start of hardening"):
        nl.make_curve("x", "plateau", {"eps_sh": 0.001, "eps_u": 0.1, "p": 2.0}, reb, m)
    with pytest.raises(ValueError, match="exponent p"):
        nl.make_curve("x", "plateau", {"eps_sh": 0.01, "eps_u": 0.1, "p": 0.5}, reb, m)
    # units: the same curve in N-mm
    from structstudio.model.nonlinear import NonlinearMaterial
    from structstudio.units import UnitSystem
    law = nl.default_nonlinear(reb, m)
    c = law.convert_units(UnitSystem("kN", "m", "C"), UnitSystem("N", "mm", "C"))
    assert c.params["Fy"] == pytest.approx(390.0) and c.params["fu"] == pytest.approx(560.0)
    assert c.params["epssh"] == 0.01 and isinstance(c, NonlinearMaterial)
