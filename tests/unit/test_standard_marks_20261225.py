"""(owner, 24 Dec 2026) Hinge property windows: a value that is not the standard's any more stands out and goes back with one press;
what the standard gives is shown; "Typed" is "User Defined".

Expected numbers: ASCE 41-17 Table 10-7 (beams controlled by flexure, conforming, rho-ratio <= 0, V/(bw d sqrt f'c) <= 0.25) - a 0.025,
b 0.05, c 0.2, IO 0.010, LS 0.025, CP 0.05 - not the program's own."""
import pytest

pytest.importorskip("PySide6")
from PySide6 import QtCore, QtGui, QtTest, QtWidgets  # noqa: E402

from structstudio.app import hinge_dialogs as HG  # noqa: E402
from structstudio.app import standard_marks as SM  # noqa: E402
from structstudio.app.document import Document  # noqa: E402
from test_auto_hinge_options_20261222 import _mixed  # noqa: E402

KINDS = [("concrete", "Beam", s) for s in range(4)] + [("concrete", "Column", s) for s in (0, 1, 2)] + [
    ("steel", "Beam", 0), ("steel", "Beam", 1), ("steel", "Column", 0)]


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _made(m, mat, use, std=0, dof=None):
    d = HG.HingeDefaultsDialog(None, m)
    getattr(d, mat).setChecked(True)
    d.member.setCurrentText(use)
    d.standard.setCurrentIndex(std)
    d.member.setCurrentText(use)
    if dof:
        d.kind.setCurrentIndex(d.kind.findData(dof))
    p = d.make()
    p.name = "H"
    m.hinge_properties["H"] = p
    return p


def _open(m, name="H"):
    p, doc = m.hinge_properties[name], Document(m)
    w = HG.window_of(p.dof)
    d = HG.ParametricHingeDialog(doc, None, name, m.hinge_properties) if w == "par" else HG.InteractingHingeDialog(
        doc, None, name, m.hinge_properties) if w == "inter" else HG.HingePropertiesDialog(doc, None, edit=name,
                                                                                         props=m.hinge_properties)
    d.show()
    _run()
    return d


def _run():
    for _ in range(4):
        QtWidgets.QApplication.processEvents()


@pytest.mark.parametrize("mat,use,std", KINDS)
def test_a_new_property_has_nothing_marked(app, mat, use, std):
    m = _mixed()
    _made(m, mat, use, std)
    d = _open(m)
    assert d.marks.changed() == []
    assert not d.marks.button.isEnabled() and d.marks.button.isVisible()


@pytest.mark.parametrize("dof", ["P", "V2", "V3", "T"])
def test_nor_one_of_another_type(app, dof):
    m = _mixed()
    for mat in ("concrete", "steel"):
        d0 = HG.HingeDefaultsDialog(None, m)
        getattr(d0, mat).setChecked(True)
        if d0.kind.findData(dof) < 0:
            continue
        _made(m, mat, "Beam", 0, dof)
        assert _open(m).marks.changed() == []


def test_a_user_defined_one_has_no_standard_to_go_back_to(app):
    m = _mixed()
    m.hinge_properties["H"] = HG.default_hinge("H", "user", "M3", m.units)
    d = _open(m)
    d.residual.setValue(0.2)
    _run()
    assert d.marks.changed() == [] and not d.marks.button.isVisible()


def test_a_changed_field_is_coloured_and_goes_back(app):
    m = _mixed()
    _made(m, "concrete", "Beam")
    d = _open(m)
    h = d.size().height()
    d.hyst.setCurrentText("Kinematic")
    d.residual.setValue(0.2)
    d.shape.f[("rot", "pos")].setValue(0.8)
    _run()
    assert set(d.marks.changed()) == {"hyst", "residual", "shape.f[('rot', 'pos')]"}
    for w in (d.hyst, d.residual, d.shape.f[("rot", "pos")]):
        assert w.property("changed") is True and w._back.isVisible() and SM.CHANGED_BG.name() in w.styleSheet()
        got = w.grab().toImage().pixelColor(w.width() - (26 if w is d.hyst else 4), w.height() // 2)
        assert abs(got.blue() - got.red()) > 30, got.name()  # (orange, not the theme's white or grey)
    assert "Takeda" in d.hyst._back.toolTip()
    QtTest.QTest.mouseClick(d.hyst._back, QtCore.Qt.LeftButton)
    _run()
    assert d.hyst.currentText() == "Takeda" and d.hyst.property("changed") is False and not d.hyst._back.isVisible()
    assert d.residual.value() == 0.2  # (only its own)
    assert m.hinge_properties["H"].hysteresis == "Takeda"
    assert d.size().height() == h  # (24 Dec: the window grew by half at the first value changed)


def test_the_cells_show_the_standards_values(app):
    m = _mixed()
    p = _made(m, "concrete", "Beam")
    p.table["inputs"] = {"V": 1.0, "rho": 0.0, "stirrups": "yes", "beam_condition": "i"}  # (the first row of Table 10-7)
    d = _open(m)
    want = {(1, 1): "1", (1, 2): "0.025", (2, 1): "0.2", (3, 2): "0.05", (4, 2): "0.01", (5, 2): "0.025", (6, 2): "0.05"}
    assert {k: d.shape._std_words(*k) for k in want} == want
    assert d.shape.of.text() == "Grey: concrete beam B0"
    assert not d.shape.values()[0]  # (shown, not set)


def test_a_changed_cell_shows_the_standards_and_goes_back(app):
    m = _mixed()
    p = _made(m, "concrete", "Beam")
    p.table["inputs"] = {"V": 1.0, "rho": 0.0, "stirrups": "yes", "beam_condition": "i"}
    d = _open(m)
    t = d.shape.tab
    t.item(1, 2).setText("0.03")
    _run()
    assert m.hinge_properties["H"].table["set"]["C"] == 0.03 and d.marks.button.isEnabled()
    assert t.item(1, 2).toolTip() == "Standard: 0.025"
    r = t.visualItemRect(t.item(1, 2))
    img = t.viewport().grab().toImage()
    assert img.pixelColor(r.left() + 3, r.top() + 3) == SM.CHANGED_BG
    r2 = t.visualItemRect(t.item(3, 2))
    assert img.pixelColor(r2.left() + 3, r2.top() + 3) != SM.CHANGED_BG
    QtTest.QTest.mouseClick(t.viewport(), QtCore.Qt.LeftButton, pos=QtCore.QPoint(r.right() - 6, r.center().y()))
    _run()
    assert t.item(1, 2).text() == "" and "set" not in m.hinge_properties["H"].table


def test_the_cells_say_when_no_member_gives_them(app):
    m = _mixed()
    _made(m, "concrete", "Beam")
    for n in [n for n, f in m.frames.items() if f.type == "Beam"]:
        del m.frames[n]
    for n in [n for n in m.frames if n.startswith("C")]:
        del m.frames[n]
    d = _open(m)
    assert d.shape._std_words(1, 2) == "" and "no concrete beam" in d.shape.of.text()


@pytest.mark.parametrize("mat,use,std", KINDS)
def test_back_to_standard_gives_what_new_makes(app, mat, use, std):
    m, fresh = _mixed(), _mixed()
    want = _made(fresh, mat, use, std)
    d0 = _open(fresh)
    d0.accept()
    want = fresh.hinge_properties["H"]
    _made(m, mat, use, std)
    d = _open(m)
    for w in d.marks.fields.values():  # (every field seen moved)
        if not w.isVisibleTo(d) or not w.isEnabled():
            continue
        if isinstance(w, QtWidgets.QComboBox) and w.count() > 1 and w is not getattr(d, "t_member", None):
            w.setCurrentIndex((w.currentIndex() + 1) % w.count())
        elif isinstance(w, QtWidgets.QAbstractSpinBox):
            w.setValue(w.value() * 0.9 + 0.1)
        elif isinstance(w, HG._Input):
            w.how.setCurrentIndex(1)
    if getattr(d, "shape", None) is not None and d.shape.isVisibleTo(d):
        d.shape.tab.item(1, 2).setText("0.03")
        d.shape.tab.item(6, 2).setText("0.09")
    _run()
    assert d.marks.changed() or d.marks._cells_changed()
    if std in (1, 2) and hasattr(d, "_set_table") and want.table:  # (what picks its row is a choice, not a change of the standard)
        for k, w in d.marks.fields.items():
            if k.startswith("t_"):
                w.blockSignals(True)
        d._set_table(want.table)
        for k, w in d.marks.fields.items():
            if k.startswith("t_"):
                w.blockSignals(False)
        d._changed()
    d.marks.button.click()
    _run()
    assert d.marks.changed() == [] and not d.marks.button.isEnabled()
    d.accept()
    got = m.hinge_properties["H"]
    a, b = vars(got), vars(want)
    unlike = {k: (a[k], b[k]) for k in b if k != "source_info" and a[k] != b[k]}
    for k, (x, y) in list(unlike.items()):
        if isinstance(x, dict):
            unlike[k] = {i: (x.get(i), y.get(i)) for i in {*x, *y} if x.get(i) != y.get(i)}
    assert unlike == {}


def test_a_free_end_is_told_by_itself_again(app):
    """LC typed, stored, opened again and put back: the property tells free ends by itself as a new one does."""
    for mat, use in (("concrete", "Beam"), ("steel", "Column"), ("concrete", "Column")):
        m = _mixed()
        p = _made(m, mat, use)
        (p.par if p.dof == "PARS" else p.table).pop("ends", None)
        if p.dof == "PARS":
            p.lc_ratio = 0.7
        else:
            p.table["lv_ratio"] = 0.7
        if p.dof == "IPMM":
            p.table["standard"] = "Section analysis"  # (LC is asked there)
        d = _open(m)
        d.marks.button.click()
        _run()
        d.accept()
        q = m.hinge_properties["H"]
        assert ((q.par if q.dof == "PARS" else q.table).get("ends"), q.lc_ratio if q.dof == "PARS" else q.table["lv_ratio"]) == \
            ("auto", 0.5), (mat, use)


def test_a_curve_of_numbers_is_marked_too(app):
    """ATC-40: C at 0.02 typed over with 0.04; IO, LS, CP of the negative side follow while both sides are one curve."""
    m = _mixed()
    _made(m, "concrete", "Beam", 3)
    d = _open(m)
    assert d.source.currentText() == "User Defined, from ATC-40"
    d.pts.item(6, 2).setText("0.04")
    d.acc_pos[1].setValue(0.012)
    _run()
    idx = d.pts.model().index(6, 2)
    assert d.marks.cells.own(idx) and not d.marks.cells.own(d.pts.model().index(7, 2))
    assert d.acc_neg[1].value() == 0.012
    r = d.pts.visualItemRect(d.pts.item(6, 2))
    QtTest.QTest.mouseClick(d.pts.viewport(), QtCore.Qt.LeftButton, pos=QtCore.QPoint(r.right() - 6, r.center().y()))
    _run()
    assert d.pts.item(6, 2).text() == "0.02" and m.hinge_properties["H"].points[1][0] == 0.02
    assert d.marks.changed() == ["acc_pos[1]"]


def test_words():
    """No choice of a hinge window says "Typed"."""
    import inspect
    from structstudio.app import auto_hinge_options as AO
    for mod in (HG, AO):
        src = inspect.getsource(mod)
        assert '("Typed' not in src and '"User-defined"' not in src


def test_values_of_members_marked(app):
    """Assign > Frame > Hinges > Values: an input given for the frames stands out and goes back."""
    m = _mixed()
    p = _made(m, "concrete", "Beam")
    c = HG.MemberCurve(Document(m))
    c.show_for(p, ["B0"], {"rho": 0.5})
    c.show()
    _run()
    w = c.rows["rho"]
    assert w.how.property("changed") is True and w._back.isVisible() and not c.rows["V"].how.property("changed")
    w._back.click()
    _run()
    assert "rho" not in c.inputs


def test_gravity_forces_of_a_model_with_a_combination():
    """A column with 100 kN dead and 40 kN live on its top and the combination 1.2D+1.6L: P = 100 + 0.25 x 40 = 110 kN (ASCE 41-17
    Eq. 7-3).  Before, any model with a combination - as every new building has - could not be analysed for it, so its column
    hinges had no curve, and Auto Hinges took P as 0."""
    from structstudio.app.templates import new_building
    from structstudio.design import hinge_limits as HL
    m = new_building(x_spacings=(6.0,), y_spacings=(5.0,), story_heights=[3.0], grid_only=False)
    assert m.load_combinations  # (as the program makes it)
    col = next(n for n, f in m.frames.items() if f.type == "Column")
    for n in [n for n in m.areas]:
        m.delete_area(n) if hasattr(m, "delete_area") else m.areas.pop(n)
    for n in [n for n, f in m.frames.items() if f.type != "Column"]:
        m.frames.pop(n)
    for lp in m.load_patterns.values():
        lp.self_weight_multiplier = 0.0
    f = m.frames[col]
    top = max((f.point_i, f.point_j), key=lambda q: m.points[q].z)
    k = m.units.factor("force") / 1e3  # (kN in a model unit)
    m.add_point_load(top, "Dead", force=(0, 0, -100.0 / k))
    m.add_point_load(top, "Live", force=(0, 0, -40.0 / k))
    P, src = HL.gravity_P(m, None, col)
    assert P == pytest.approx(110e3, rel=1e-9) and "7-3" in src


def test_a_large_model_is_not_analysed_unasked(app, monkeypatch):
    """The window opens at once; the analysis for each member's P only when Show Standard Values is pressed."""
    m = _mixed()
    _made(m, "steel", "Column")
    monkeypatch.setattr(SM, "SMALL", 3)
    d = _open(m)
    assert d.shape.ask.isVisible() and d.shape._std_words(1, 2) == ""
    d.shape.ask.click()
    _run()
    assert not d.shape.ask.isVisible() and d.shape._std_words(1, 2)


def test_auto_hinges_made_without_gravity_forces_are_told(monkeypatch):
    """A file of before with a combination: the Auto hinges of its columns took P as 0 - named when it is opened; not those made
    now, nor those of a model with no combination."""
    from structstudio.design import hinges_dpt1303 as HD
    from structstudio.model.nonlinear import read_older_loops
    m = _mixed()
    m.add_linear_static_case("CASE1", {next(iter(m.load_patterns)): 1.0})
    m.add_combination("U", {"CASE1": 1.2})
    opt = HD.AutoOptions(standard="DPT 1303-57")
    cols = [n for n, f in m.frames.items() if f.type == "Column"]
    grav = HD.gravity_forces(m, HD.gravity_case_loads(m, "DPT 1303-57"))
    for g, told in ((None, True), (grav, False)):
        rep = HD.auto_hinges(m, cols, opt, g)
        assert rep.hinges
        m.hinge_properties = {h.name: HD.make_property(m, h, opt) for h in rep.hinges}
        said = [x for x in read_older_loops(m) if "no gravity force" in x]
        assert bool(said) is told, (told, [p.generated for p in m.hinge_properties.values()][:2])
    m.load_combinations = {}
    assert not [x for x in read_older_loops(m) if "no gravity force" in x]
