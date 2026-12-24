"""24 Dec 2026: Define > Spring Properties and Assign > ... Springs through their windows - typed, chosen, cancelled, renamed,
undone, assigned, analysed, exported.  In a child interpreter under a virtual screen (on Windows: on the screen there is)."""
import csv
import itertools
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from unittest.mock import patch

import pytest

CHILD = os.environ.get("STRUCTSTUDIO_GUI_CHILD") == "1"
gui = pytest.mark.skipif(not CHILD, reason="runs in the child interpreter (test_gui_in_subprocess)")
core = pytest.mark.skipif(CHILD, reason="parent only")


@core
@pytest.mark.parametrize("screen, select", [("1920x1080", ""), ("1093x614", "whole_on_the_screen"), ("911x512", "whole_on_the_screen")])
def test_gui_in_subprocess(screen, select):
    pytest.importorskip("PySide6.QtWidgets")
    if os.environ.get("DISPLAY") is None and not shutil.which("xvfb-run") and sys.platform != "win32":
        pytest.skip("needs a screen (xvfb-run)")
    if select and not shutil.which("xvfb-run"):
        pytest.skip("needs a virtual screen of a given size (xvfb-run)")
    env = dict(os.environ, STRUCTSTUDIO_GUI_CHILD="1")
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__] + (["-k", select] if select else [])
    if shutil.which("xvfb-run"):
        cmd = ["xvfb-run", "-a", "-s", f"-screen 0 {screen}x24"] + cmd
        env.pop("QT_QPA_PLATFORM", None)
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    lines = [ln for ln in (proc.stdout + proc.stderr).splitlines() if "WARN|" not in ln]
    assert "passed" in proc.stdout and "failed" not in proc.stdout and "error" not in proc.stdout.lower(), "\n".join(lines[-60:])


@pytest.fixture(scope="module")
def app():
    from PySide6 import QtWidgets

    from structstudio.app import fit
    from structstudio.app.main import start_look
    start_look()
    a = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    fit.install_guard(a)
    return a


def _doc():
    from test_springs_model import building

    from structstudio.app.document import Document
    return Document(building())


@contextmanager
def answering(*steps):
    """The windows that open one after the other are given to ``steps``: each does what the user does and closes it."""
    from PySide6 import QtWidgets
    left = list(steps)

    def run(dlg, *_a):
        assert left, f"a window nobody expected: {dlg.windowTitle()}"
        dlg.show()
        QtWidgets.QApplication.processEvents()
        left.pop(0)(dlg)
        return dlg.result()
    with patch.object(QtWidgets.QDialog, "exec", run):
        yield left
    assert not left, "a window that did not open"


def ok(d):
    d.accept()


def _wait(app, n=6):
    for _ in range(n):
        app.processEvents()


# ------------------------------------------------------------------ the windows
@gui
def test_every_window_is_whole_on_the_screen(app):
    from PySide6 import QtWidgets

    from structstudio.app import spring_dialogs as D
    doc = _doc()
    room = app.primaryScreen().availableGeometry()
    dlgs = []
    for kind in D.FORMS:
        dlgs.append(D.SpringListDialog(doc, kind))
        for name in list(getattr(doc.model, D.TABLES[kind])):
            dr = D.Draft(doc.model)
            dlgs.append(D.FORMS[kind](None, kind, dr, dr.tables[kind][name], "x", []))
    for d in dlgs:
        d.show()
        _wait(app)
        assert d.frameGeometry().width() <= room.width() and d.frameGeometry().height() <= room.height(), type(d).__name__
        for b in d.findChildren(QtWidgets.QDialogButtonBox)[0].buttons():
            at = b.mapToGlobal(b.rect().center())
            assert room.contains(at) and b.isVisible(), (type(d).__name__, d.windowTitle())
        d.close()


@gui
def test_menu_entries_open_and_footings_are_not_there(app):
    from structstudio.app.menus import ETABS_MENUS

    def flat(items, path=()):
        for it in items:
            if isinstance(it, str):
                continue
            if isinstance(it[1], list):
                yield from flat(it[1], path + (it[0],))
            else:
                yield path + (it[0],), it[1]
    define = [(p, c) for t, e in ETABS_MENUS if t == "&Define" for p, c in flat(e) if p[0] == "Spring Properties"]
    assert [p[1] for p, _c in define] == ["Point Springs...", "Line Springs...", "Area Springs...", "Link Properties...",
                                          "Soil Profiles..."]


@gui
def test_nine_line_and_three_area_options_from_the_boxes(app):
    from structstudio.app import spring_dialogs as D
    from structstudio.model.springs import ONE_WAY
    doc = _doc()
    d = D.SpringListDialog(doc, "frame")
    for n, (a, b) in enumerate(itertools.product(ONE_WAY, ONE_WAY)):
        def fill(f, a=a, b=b, n=n):
            f.name.setText(f"N{n}")
            f.k[1].setText("100")
            f.k[2].setText("50")
            f.ways[1].setCurrentIndex(f.ways[1].findData(a))
            f.ways[2].setCurrentIndex(f.ways[2].findData(b))
            want = {k: -1 if v == "Compression Only" else 1 for k, v in ((1, a), (2, b)) if v != "None"}
            assert f.picture.ways == want  # the picture says which side bears
            f.accept()
        with answering(fill):
            d.add()
    d.accept()
    got = {(p.nonlinear2, p.nonlinear3) for k, p in doc.model.line_spring_properties.items() if k.startswith("N")}
    assert got == set(itertools.product(ONE_WAY, ONE_WAY))
    d = D.SpringListDialog(doc, "area")
    for a in ONE_WAY:
        def fill(f, a=a):
            f.name.setText("A " + a)
            f.k[2].setText("20000")
            f.ways[2].setCurrentIndex(f.ways[2].findData(a))
            f.accept()
        with answering(fill):
            d.add()
    d.accept()
    assert {p.nonlinear3 for k, p in doc.model.area_spring_properties.items() if k.startswith("A ")} == set(ONE_WAY)


@gui
def test_cancel_at_every_level_and_one_undo_step(app):
    """Area Springs > Modify > Link Properties > Add: OK, OK, then Cancel in the list - nothing in the model.  OK all the way:
    one undo step for all of it."""
    from structstudio.app import spring_dialogs as D
    doc = _doc()
    before = doc.model.to_dict()

    def new_link(f):
        f.name.setText("NewLink")
        f.kn[0].setText("123")
        f.accept()

    def register(dlg):
        assert dlg.kind == "link"
        dlg.add()
        dlg.accept()  # (plain OK: defined, not chosen)

    def modify(f):
        f.by_link.setChecked(True)
        f.manage_links(f.link)
        assert f.link.currentData() == "" and f.link.findData("NewLink") > 0  # there to choose, not chosen by itself
        f.reject()
    d = D.SpringListDialog(doc, "area")
    with answering(modify, register, new_link):
        d.modify()
    assert "NewLink" not in d.draft.tables["link"]  # (the property's window was cancelled)

    def modify2(f):
        f.by_link.setChecked(True)
        f.manage_links(f.link)
        f.link.setCurrentIndex(f.link.findData("NewLink"))
        f.accept()
    with answering(modify2, register, new_link):
        d.modify()
    assert d.draft.tables["area"]["AS1"].link == "NewLink"
    assert doc.model.to_dict() == before
    d.reject()
    assert doc.model.to_dict() == before
    d = D.SpringListDialog(doc, "area")
    with answering(modify2, register, new_link):
        d.modify()
    d.accept()
    assert doc.model.area_spring_properties["AS1"].link == "NewLink" and doc.model.link_properties["NewLink"].dofs[0].k == 123.0
    doc.undo()
    assert doc.model.to_dict() == before


@gui
def test_use_takes_the_link_marked_and_names_stay_in_their_own_box(app):
    """OK, Use It gives the field the link marked; the property's own name is not touched by the register (P23 - P26)."""
    from structstudio.app import spring_dialogs as D
    doc = _doc()

    def form(f):
        f.name.setText("My line")
        f.by_link.setChecked(True)
        f.manage_links(f.link)
        assert f.link.currentData() == "LK2" and f.name.text() == "My line"
        f.accept()

    def use(dlg):
        dlg.table.selectRow(1)
        assert dlg.current() == "LK2"
        dlg.use()
    d = D.SpringListDialog(doc, "frame")
    with answering(form, use):
        d.add()
    d.accept()
    assert doc.model.line_spring_properties["My line"].link == "LK2"
    assert "My line" not in doc.model.link_properties and "My line" not in doc.model.point_spring_properties


@gui
def test_what_cannot_be_is_told_and_keeps_the_window(app):
    from structstudio.app import spring_dialogs as D
    doc = _doc()
    dr = D.Draft(doc.model)
    f = D.LineSpringForm(None, "frame", dr, dr.tables["frame"]["LS1"], "x", ["LS2"])
    f.show()
    for typed, word in (("abc", "not a number"), ("-5", "negative"), ("", "type a number")):
        f.k[1].setText(typed)
        assert word in f.message.text(), typed
        f.accept()
        assert f.isVisible()
    f.k[1].setText("9000")
    f.name.setText("LS2")
    assert "used" in f.message.text()
    f.accept()
    assert f.isVisible()
    f.name.setText("  ")
    assert "Type a name" in f.message.text()
    f.name.setText("LS1")
    f.accept()
    assert not f.isVisible()


@gui
def test_fields_follow_what_is_chosen(app):
    from structstudio.app import spring_dialogs as D
    doc = _doc()
    dr = D.Draft(doc.model)
    f = D.LineSpringForm(None, "frame", dr, dr.tables["frame"]["LS1"], "x", [])
    f.show()
    assert f.values_box.isVisible() and not f.link_box.isVisible()
    f.by_link.setChecked(True)
    assert not f.values_box.isVisible() and f.link_box.isVisible() and "choose a link" in f.message.text().lower()
    f.by_values.setChecked(True)  # (what was typed is still there)
    f.accept()
    assert f.prop.stiffness[1] == 9000.0 and f.prop.link is None
    g = D.LinkForm(None, "link", dr, dr.tables["link"]["LK1"], "x", [])
    g.show()
    assert g.kn[0].isEnabled() and not g.kn[1].isEnabled() and not g.more[0].isEnabled()
    g.on[1].setChecked(True)
    g.type[1].setCurrentIndex(g.type[1].findData("Fixed"))
    assert not g.kn[1].isEnabled() and not g.cn[1].isEnabled()
    g.type[1].setCurrentIndex(g.type[1].findData("Gap"))
    assert g.kn[1].isEnabled() and g.more[1].isEnabled() and "needs a stiffness" in g.message.text()
    g.fix_all()
    assert all(d.type == "Fixed" for d in g.result_property().dofs) and len(g.result_property().dofs) == 6
    g.clear_all()
    assert "no direction" in g.message.text().lower()
    g.reject()


@gui
def test_the_coupled_matrix_is_symmetric_and_only_of_active_directions(app):
    from structstudio.app import spring_dialogs as D
    doc = _doc()
    dr = D.Draft(doc.model)
    f = D.LinkForm(None, "link", dr, dr.tables["link"]["LK2"], "x", [])
    f.show()
    assert not f.kn[1].isEnabled()  # (in the matrix)

    def typed(d):
        assert not d.cells[(0, 0)].isEnabled() and not d.cells[(2, 1)].isEnabled() and d.cells[(1, 2)].isEnabled()
        d.cells[(1, 2)].setText("250")
        assert d.cells[(2, 1)].text() == "250"
        d.accept()
    with answering(typed):
        f.edit_matrix("k_matrix")
    p = f.result_property()
    assert p.k_matrix[1][2] == p.k_matrix[2][1] == 250.0 and p.k_matrix[1][1] == 900.0
    f.coupled["k_matrix"][0].setChecked(False)  # back to one value a direction: the diagonal is kept
    q = f.result_property()
    assert q.k_matrix is None and q.dofs[1].k == 900.0 and q.dofs[2].k == 700.0
    f.reject()


@gui
def test_the_same_link_twice_is_asked(app):
    from PySide6 import QtWidgets

    from structstudio.app import spring_dialogs as D
    doc = _doc()
    dr = D.Draft(doc.model)
    f = D.PointSpringForm(None, "point", dr, dr.tables["point"]["PS1"], "x", [])
    f.show()
    from structstudio.model.springs import SpringLink
    f.add_row(SpringLink("LK1", "+X", 30.0))
    assert "2 times" in f.message.text()
    with patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.No):
        f.accept()
    assert f.isVisible()
    with patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.Yes):
        f.accept()
    assert len(f.prop.links) == 3


@gui
def test_delete_names_the_users_and_a_copy_is_its_own(app):
    from PySide6 import QtWidgets

    from structstudio.app import spring_dialogs as D
    doc = _doc()
    d = D.SpringListDialog(doc, "area")
    with patch.object(QtWidgets.QMessageBox, "information") as said:
        d.delete()
    assert "MAT" in said.call_args[0][2] and "AS1" in d.draft.tables["area"]

    def as_copy(f):
        assert f.name.text() == "AS2" and f.k[2].text() in ("20000", "20,000")
        f.k[2].setText("1")
        f.accept()
    with answering(as_copy):
        d.copy()
    assert d.draft.tables["area"]["AS1"].stiffness[2] == 20000.0 and d.draft.tables["area"]["AS2"].stiffness[2] == 1.0
    d._fill("AS2")
    d.delete()
    assert "AS2" not in d.draft.tables["area"]
    d.reject()


@gui
def test_soil_layers_typed_added_and_worked_out(app):
    from structstudio.app import spring_dialogs as D
    doc = _doc()
    dr = D.Draft(doc.model)
    f = D.SoilForm(None, "soil", dr, dr.tables["soil"]["SP1"], "x", [])
    f.show()
    _wait(app)
    f.table.selectRow(0)
    f.fill_from("shear_modulus")
    g = f.layers[0].shear_modulus
    assert g == pytest.approx(16.0 / 9.80665 * 100.0 ** 2, rel=1e-9)
    f.add_layer()
    assert f.layers[2].top == -30.0 and f.layers[2].unit_weight is None  # (as thick as the one above; its values not made up)
    assert f.table.item(1, 2).text() == "15"
    f.table.item(2, 1).setText("-5")
    _wait(app)
    assert "not below" in f.message.text()
    f.table.item(2, 1).setText("-20")
    _wait(app)
    assert f.table.item(1, 2).text() == "5"
    f.table.item(2, 3).setText("x1")
    _wait(app)
    assert "not a number" in f.message.text()
    f.accept()
    assert f.isVisible()
    f.table.item(2, 3).setText("21")
    _wait(app)
    f.accept()
    assert not f.isVisible() and [a.top for a in f.prop.layers] == [0.0, -15.0, -20.0]


@gui
def test_values_of_a_nonlinear_direction(app):
    from structstudio.app import spring_dialogs as D
    doc = _doc()
    dr = D.Draft(doc.model)
    f = D.LinkForm(None, "link", dr, D.new_property("link", "LX"), "x", [])
    f.show()
    f.type[0].setCurrentIndex(f.type[0].findData("Gap"))
    f.kn[0].setText("5000")
    with patch("structstudio.app.forms.ask", return_value={"open": 0.002, "k_linear": None}):
        f.edit_values(0)
    d = f.result_property().dofs[0]
    assert (d.type, d.k, d.open, d.k_linear) == ("Gap", 5000.0, 0.002, None)
    f.type[0].setCurrentIndex(f.type[0].findData("MultiLinearElastic"))

    def curve(c):
        while c.table.rowCount():
            c.table.removeRow(0)
        for a, b in ((-0.02, -30.0), (0.0, 0.0), (0.01, 5.0)):
            c._add(a, b)
        c.accept()
    with answering(curve):
        f.edit_values(0)
    assert f.result_property().dofs[0].points == [(-0.02, -30.0), (0.0, 0.0), (0.01, 5.0)] and not f.check()
    f.reject()


# ------------------------------------------------------------------ the whole way in the main window
@pytest.fixture
def window(app, tmp_path, monkeypatch):
    pytest.importorskip("vtk")
    monkeypatch.setenv("STRUCTSTUDIO_THUMBS", str(tmp_path / "thumbs"))
    from PySide6 import QtCore

    from structstudio.app.mainwindow import MainWindow
    doc = _doc()
    for o in (doc.model.points["G"], doc.model.frames["GB"], doc.model.areas["MAT"]):
        o.spring_property = None
    w = MainWindow(doc, QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.IniFormat))
    w.show()
    w.resize(1600, 950)
    _wait(app)
    yield w
    w.doc.dirty = False
    w.views.finalize()
    w.close()
    w.deleteLater()
    _wait(app)


@gui
def test_define_assign_check_analyse_results_export(app, window, tmp_path):
    """The mat on a new compression-only property defined from the Assign form, the grade beam and the joint on theirs; a
    nonlinear case; the table, balanced against the loads (200 kN down, 3 kN and 2 kN sideways), exported and read back."""
    from structstudio.app import panels
    w, m = window, window.doc.model
    p, st = w.assign_panel, w.state

    def register(d):  # (from the Assign form: Add New, then OK, Use It)
        d.add()
        d.use()

    def new(f):
        f.name.setText("Clay")
        for k, v in zip(f.k, ("400", "500", "20000")):
            k.setText(v)
        f.ways[2].setCurrentIndex(f.ways[2].findData("Compression Only"))
        f.accept()
    st.set_selection([], ["MAT"])
    w.menu_actions["assign.area_springs"].trigger()
    from PySide6 import QtWidgets
    define = next(b for b in p._form.findChildren(QtWidgets.QPushButton) if b.text() == "Define...")
    with answering(register, new):
        define.click()
    assert p._form.values()["prop"] == "Clay"
    says = p._form.findChild(QtWidgets.QLabel, "says_prop")
    assert "K3 20000 (compression only)" in says.text()  # (what the chosen one is, under it)
    p.ok_button.click()
    assert w.doc.model.areas["MAT"].spring_property == "Clay" and st.tool.name == "select"
    for cmd, sel, name in (("assign.line_springs", (["GB"], []), "LS1"), ("assign.point_springs", ([], [], ["G"]), "PS1")):
        st.set_selection(*sel)
        w.menu_actions[cmd].trigger()
        p._form.set_value("prop", name)
        p.ok_button.click()
    m = w.doc.model
    assert m.frames["GB"].spring_property == "LS1" and m.points["G"].spring_property == "PS1"
    w.doc.edit(lambda q: q.add_nonlinear_static_case("NL", {"P": 1.0}, n_steps=2))
    issues = w.model_check_issues()
    assert not [i for i in issues if i.severity == "error"]
    assert any("act both ways" in i.message for i in issues)  # the limit of the linear case, before the run
    # drawn, each in its colour
    from structstudio.app import scene
    marks = scene.spring_marks(m, [m.points["G"]], [m.frames["GB"]], [m.areas["MAT"]])
    assert sum(len(v) for v in marks.values()) == 3 + 5 + 5
    from structstudio import analyze
    w.doc.results = analyze(m)
    r = w.doc.results
    rows = r.table("Spring totals", "NL")
    # (the gap and the one-way springs carry their own share; what holds the whole is in balance)
    assert sum(x["FZ"] for x in rows) == pytest.approx(200.0, rel=1e-5)
    assert sum(x["FX"] for x in rows) == pytest.approx(-3.0, abs=1e-3) and sum(x["FY"] for x in rows) == pytest.approx(-2.0, abs=1e-3)
    box = panels.ResultsPanel(w.doc)
    box.show()
    box._on_change("results")
    box.table_box.setCurrentText("Spring totals")
    box.case_box.setCurrentText("NL")
    box.refresh()
    assert box.model_rows.rowCount() == len(rows) == 3
    box.close()
    path = tmp_path / "springs.csv"
    panels.export_rows(panels.table_in_display_units(m, "Spring totals", rows), str(path))
    got = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    fz = next(c for c in got[0] if c.startswith("FZ"))
    from structstudio.display_units import DisplayUnits
    assert sum(float(x[fz]) for x in got) == pytest.approx(200.0 * DisplayUnits.of(m).factor("force"), rel=1e-5)
    # saved, opened: the same
    file = tmp_path / "s.ssj.json"
    m.to_json(str(file))
    from structstudio import Model
    q = Model.from_json(str(file))
    again = analyze(q).table("Spring totals", "NL")
    assert [x["FZ"] for x in again] == pytest.approx([x["FZ"] for x in rows], rel=1e-9)


@gui
def test_objects_that_differ_keep_their_own_property(app, window):
    """Assign only chooses: the form has no stiffness to type.  Two joints with different properties: it says "varies", and OK
    leaves each its own.  A property renamed from the form's Define... is still the one shown."""
    w = window
    from structstudio.model.springs import PointSpringProperty
    w.doc.edit(lambda m: m.point_spring_properties.__setitem__("PS2", PointSpringProperty("PS2", (1.0, 1.0, 1.0))))
    from structstudio.app import commands as C
    C.assign(w.doc, "point", ["T0"], spring_property="PS1")
    C.assign(w.doc, "point", ["T1"], spring_property="PS2")
    w.state.set_selection([], [], ["T0", "T1"])
    w.menu_actions["assign.point_springs"].trigger()
    p = w.assign_panel
    assert "varies" in p._form._widgets["prop"].currentText()

    def rename(d):
        d._fill("PS2")
        d.modify()
        d.accept()

    def form(f):
        f.name.setText("Pile")
        f.accept()
    from PySide6 import QtWidgets
    define = next(b for b in p._form.findChildren(QtWidgets.QPushButton) if b.text() == "Define...")
    with answering(rename, form):
        define.click()
    assert "varies" in p._form._widgets["prop"].currentText()
    assert list(p._form._widgets) == ["prop"]
    p.ok_button.click()
    a, b = w.doc.model.points["T0"], w.doc.model.points["T1"]
    assert (a.spring_property, b.spring_property) == ("PS1", "Pile")
    # one object, renamed from the form: the same property under its new name
    w.state.set_selection([], [], ["T1"])
    w.menu_actions["assign.point_springs"].trigger()

    def rename2(d):
        d._fill("Pile")
        d.modify()
        d.accept()

    def form2(f):
        f.name.setText("Pile 2")
        f.accept()
    define = next(b for b in p._form.findChildren(QtWidgets.QPushButton) if b.text() == "Define...")
    with answering(rename2, form2):
        define.click()
    assert p._form.values()["prop"] == "Pile 2"
    p.ok_button.click()
    assert w.doc.model.points["T1"].spring_property == "Pile 2"


@gui
def test_values_left_on_an_object_are_named_and_kept_unless_unticked(app, window):
    """Values a property cannot hold (a frame of an import): the form names them; they go only when the box is unticked."""
    w = window
    w.doc.edit(lambda m: setattr(m.frames["GB"], "foundation", (0.0, 123.0, 0.0)))
    p = w.assign_panel
    for keep in (True, False):
        w.state.set_selection(["GB"])
        w.menu_actions["assign.line_springs"].trigger()
        assert "0, 123, 0" in p._form._widgets["keep"].text()
        p._form.set_value("prop", "LS1")
        p._form.set_value("keep", keep)
        p.ok_button.click()
        f = w.doc.model.frames["GB"]
        assert f.spring_property == "LS1" and f.foundation == ((0.0, 123.0, 0.0) if keep else (0.0, 0.0, 0.0))
    w.doc.undo()
    assert w.doc.model.frames["GB"].foundation == (0.0, 123.0, 0.0)


@gui
def test_select_by_spring_property(app, window):
    from structstudio.app import commands as C
    C.assign(window.doc, "area", ["MAT"], spring_property="AS1")
    assert C.objects_with_spring(window.doc.model, "area", "AS1") == ([], ["MAT"], [])
    for mode in ("add", "remove"):
        for k in ("point", "line", "area"):
            assert f"select.{mode}.{k}_spring" in window.menu_actions, (mode, k)


@gui
def test_properties_of_an_object_show_and_change_its_spring(app, window):
    from structstudio.app.object_info import AreaInfoDialog, FrameInfoDialog, JointInfoDialog
    for cls, name, new, get in ((JointInfoDialog, "G", "PS1", lambda q: q.points["G"]), (FrameInfoDialog, "GB", "LS2", lambda q: q.frames["GB"]),
                                (AreaInfoDialog, "MAT", "AS1", lambda q: q.areas["MAT"])):
        d = cls(window.doc, name, window)
        d._edit("spring_property", new)
        d.apply()
        assert get(window.doc.model).spring_property == new
        d.close()
        d = cls(window.doc, name, window)
        d._edit("spring_property", "None")
        d.apply()
        assert get(window.doc.model).spring_property is None
        d.close()


@gui
def test_the_comma_as_decimal_sign(app):
    """12,5 is twelve and a half where the comma is the decimal sign, in the fields and in the soil table."""
    from structstudio.app import numbers as N
    from structstudio.app import spring_dialogs as D
    was = N.mode()
    N.set_mode("comma")
    try:
        doc = _doc()
        dr = D.Draft(doc.model)
        f = D.LineSpringForm(None, "frame", dr, D.new_property("frame", "X"), "x", [])
        f.k[1].setText("12,5")
        assert f.result_property().stiffness[1] == 12.5
        s = D.SoilForm(None, "soil", dr, dr.tables["soil"]["SP1"], "x", [])
        assert s.table.item(0, 5).text() == "0,45"
        s.table.item(0, 3).setText("16,25")
        _wait(app)
        assert s.result_property().layers[0].unit_weight == 16.25
    finally:
        N.set_mode(was)


@gui
def test_an_older_file_opened_in_the_window_has_its_springs_in_define(app, window, tmp_path):
    from test_springs_model import old_file_model

    from structstudio.app import spring_dialogs as D
    path = tmp_path / "old.ssj.json"
    old_file_model().to_json(str(path))
    assert window._open(str(path), asked=True)
    m = window.doc.model
    assert m.points["B0"].spring_property == "PS1" and not any(m.points["B0"].springs)
    d = D.SpringListDialog(window.doc, "point")
    assert [d.table.item(r, 1).text() for r in range(d.table.rowCount())] == ["PS1", "PS2"] and d.table.item(0, 3).text() == "3"
    d.reject()
