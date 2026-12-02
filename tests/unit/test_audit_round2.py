"""References / View / forms, audit of 2026-12-02 (round 2): units, scales, coordinates.

* R01 two DXF imported at once, one in mm (a 5000 mm line) and one in m (5 m): the second
  was read in mm - 0.005 m, and a beam snapped to it 0.005 m long.  Each file in its unit;
* R02 two PDF sheets at 1:100 and 1:200 put in place by points: the second became 1:100,
  and Undo took back one sheet.  Each keeps its scale; one Undo for the placement;
* R03 Edit Reference, OK on the form as it was, moved a drawing at survey coordinates
  344 mm (the rounded numbers of the form were read back), an elevation off its plane;
* R04 Reload, a question about the new unit cancelled: taken as "Keep as it was" (a
  drawing in m kept in mm: 0.005 m), the copy in the model renewed;
* R06 several files: the file shown unticked - the points picked on it placed another;
* X01 German number format: the forms wrote 1.234, read back as 1234 (Edit Reference,
  3D Cut by Numbers);
* X04 3D Cut by Numbers opened again: an open side got the model's edge;
* V02 two grid lines named A in two systems: Set Elevation View took the first;
* V04 a change of units (and its Undo): the 3D Cut of a window showing a plan, a plan at
  a typed level stayed in the old unit.

The window part runs in a child interpreter, as the other window tests."""
import os
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pytest

from structstudio.app import cadref
from structstudio.app.document import Document

sys.path.insert(0, os.path.dirname(__file__))
import test_references as fx  # noqa: E402

CHILD = os.environ.get("STRUCTSTUDIO_GUI_CHILD") == "1"
gui = pytest.mark.skipif(not CHILD, reason="runs in the child interpreter (test_gui_in_subprocess)")
core = pytest.mark.skipif(CHILD, reason="parent only")


def _line_file(path, x0, length, insunits):
    """A line ``length`` long (5000 in a mm file, 5 in a m file) at y 2.1 m."""
    y = 2100 if insunits == 4 else 2.1
    path.write_text(fx.dxf(fx.line(x0, y, x0 + length, y), insunits=insunits), encoding="ascii")
    return str(path)


def _width(doc, name):
    r = doc.model.references[name]
    seg = cadref.drawing_of(r, doc.model, doc.path)[0].seg.reshape(-1, 2)
    p = np.array([r.to_plane(q, doc.model.units.length) for q in seg])
    return round(float(np.linalg.norm(p[1] - p[0])), 8)


# ------------------------------------------------------------------- without a window
@core
def test_numbers_are_written_as_they_are_read_and_kept_exact():
    from structstudio.app import numbers as N

    class Field:  # (a line edit)
        def __init__(self):
            self._t, self._p = "", {}

        def setText(self, t):  # noqa: N802
            self._t = t

        def text(self):
            return self._t

        def setProperty(self, k, v):  # noqa: N802
            self._p[k] = v

        def property(self, k):
            return self._p.get(k)
    for dec in (".", ","):
        with patch.object(N, "decimal_sign", lambda dec=dec: dec):
            f = Field()
            N.set_number(f, 1432109.87654321, ".10g")
            assert f.text() == ("1432109.877" if dec == "." else "1432109,877")
            assert N.get_number(f) == 1432109.87654321  # (left as it was: the value itself)
            N.set_number(f, 1.234)
            assert f.text() == ("1.234" if dec == "." else "1,234") and N.get_number(f) == 1.234
            assert N.parse_number(f.text()) == pytest.approx(1.234)  # (not 1234 in German)
            f.setText("2" + dec + "5")  # typed: read as typed
            assert N.get_number(f) == pytest.approx(2.5)


@core
def test_same_place_keeps_each_drawing_in_its_own_real_size():
    """(A sheet at 1:200 beside one at 1:100, a file in m beside one in mm.)"""
    from structstudio.model.references import CadReference
    lead = CadReference(name="A", unit="mm", scale=100.0, base=(30.0, 40.0), origin=(27.0, 36.0), rotation=15.0)
    follower = CadReference(name="B", unit="mm", scale=200.0)
    cadref.same_place(follower, cadref.placement_of(lead))
    assert follower.scale == 200.0 and follower.unit == "mm" and follower.rotation == 15.0
    # a point of the project: 3 m east, 4 m north of the sheet's 0, 0 - the same place in both
    for q_lead, q_fol in (((30.0, 40.0), (15.0, 20.0)), ((60.0, 0.0), (30.0, 0.0))):
        assert lead.to_plane(q_lead, "m") == pytest.approx(follower.to_plane(q_fol, "m"))
    met = CadReference(name="C", unit="m", scale=1.0)
    cadref.same_place(met, cadref.placement_of(CadReference(name="D", unit="mm", base=(5000.0, 0.0), origin=(1, 2))))
    assert met.unit == "m" and met.base == pytest.approx((5.0, 0.0)) and met.to_plane((5.0, 0.0), "m") == (1, 2)


@core
def test_r04_a_reload_cancelled_keeps_the_drawing_and_its_copy(tmp_path):
    from structstudio.app.ref_ui import settle_reload
    d = fx._doc()
    fn = tmp_path / "r.dxf"
    _line_file(fn, 0, 5000, 4)
    n = cadref.add_reference(d, str(fn), embed=True, stories=["Story1"])
    blob = d.model.references[n].embedded
    assert _width(d, n) == 5.0
    _line_file(fn, 0, 5, 6)  # (the file now in m: the same 5 m)
    readings = cadref.reload_check(d, None, None)
    with patch("structstudio.app.ref_ui.ask_reading", lambda *a, **k: None):  # (Cancel)
        choices, notes = settle_reload(None, "Reload", readings, "m")
    assert choices[n] == "cancel" and "not reloaded" in notes[0]
    cadref.keep_old_readings(d, readings, [n], None)
    assert cadref.changes_for(readings, choices) == {}
    assert _width(d, n) == 5.0 and d.model.references[n].unit == "mm"  # (was 0.005 m)
    assert d.model.references[n].embedded == blob  # (the copy not renewed)
    path = tmp_path / "p.ssj.json"
    d.save(str(path))
    fn.rename(tmp_path / "gone.dxf")
    d2 = Document()
    d2.open(str(path))
    assert _width(d2, n) == 5.0  # (from the copy in the model)


# ------------------------------------------------------------------- the window
def test_gui_in_subprocess():
    import shutil
    pytest.importorskip("vtk")
    pytest.importorskip("PySide6.QtWidgets")
    if CHILD:
        pytest.skip("the child")
    env = dict(os.environ, STRUCTSTUDIO_GUI_CHILD="1")
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__]
    if not env.get("DISPLAY") and shutil.which("xvfb-run"):
        cmd = ["xvfb-run", "-a", "-s", "-screen 0 1600x1000x24"] + cmd
        env.pop("QT_QPA_PLATFORM", None)
    else:
        env.setdefault("QT_QPA_PLATFORM", "offscreen")
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    lines = [ln for ln in (proc.stdout + proc.stderr).splitlines() if "WARN|" not in ln]
    assert "passed" in proc.stdout and "failed" not in proc.stdout and "error" not in proc.stdout.lower(), \
        "\n".join(lines[-60:])


@pytest.fixture(scope="module")
def app():
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def win(app, tmp_path):
    from PySide6 import QtCore
    from structstudio.app.mainwindow import MainWindow
    w = MainWindow(fx._doc(), QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.IniFormat))
    w.resize(1300, 850)
    w.show()
    app.processEvents()
    yield w
    w.doc.dirty = False
    w.views.finalize()
    w.close()
    w.deleteLater()
    app.processEvents()


def _plan(win, app, story="Story1"):
    vp = next(v for v in win.views.viewports if v.config.kind == "plan")
    win.views.set_active(vp)
    vp.set_view("plan", story=story)
    app.processEvents()
    return vp


def _import(win, files, form):
    from PySide6 import QtWidgets
    from structstudio.app import ref_ui
    with patch.object(QtWidgets.QFileDialog, "getOpenFileNames", return_value=(files, "")), \
            patch.object(ref_ui.PlaceReferenceDialog, "exec", form):
        win.menu_actions["ref.place"].trigger()


@gui
@pytest.mark.parametrize("first", ["mm", "m"])
def test_r01_files_in_mm_and_in_m_imported_at_once_keep_their_size(win, app, tmp_path, first):
    from PySide6 import QtWidgets
    mm = _line_file(tmp_path / "Story1.dxf", 0, 5000, 4)
    met = _line_file(tmp_path / "Story2.dxf", 0, 5, 6)
    _plan(win, app)

    def own(dlg):
        dlg.rows_table.setCurrentCell(0 if first == "mm" else 1, 1)  # (the one shown)
        units = [dlg.rows_table.item(r, 4).text() for r in range(dlg.rows_table.rowCount())]
        assert units == ["mm", "m"]  # (each file's unit in the list)
        dlg.pos_own.setChecked(True)
        return QtWidgets.QDialog.Accepted
    _import(win, [mm, met], own)
    d = win.doc
    got = {r.source_label(): (r.unit, _width(d, n)) for n, r in d.model.references.items()}
    assert got == {"Story1.dxf": ("mm", 5.0), "Story2.dxf": ("m", 5.0)}  # (was 0.005 m)
    # imported one at a time: the same
    path = tmp_path / "p.ssj.json"
    d.save(str(path))
    d2 = Document()
    d2.open(str(path))
    assert sorted(_width(d2, n) for n in d2.model.references) == [5.0, 5.0]


@gui
def test_r02_sheets_at_1_100_and_1_200_placed_by_points_keep_their_scales(win, app, tmp_path):
    from PySide6 import QtWidgets
    import pypdf
    src = os.path.join(os.path.dirname(__file__), "data", "cad_review", "mixed-scales.pdf")
    files = []
    for i, p in enumerate(pypdf.PdfReader(src).pages[:2]):
        w_ = pypdf.PdfWriter()
        w_.add_page(p)
        f = tmp_path / f"Story{i + 1}.pdf"
        w_.write(str(f))
        files.append(str(f))
    vp = _plan(win, app)

    def by_points(dlg):
        dlg.pos_pick.setChecked(True)
        dlg.preview._places = [(0.0, 0.0)]
        return QtWidgets.QDialog.Accepted
    _import(win, files, by_points)
    d = win.doc
    before = {r.source_label(): (r.scale, _width(d, n)) for n, r in d.model.references.items()}
    assert before["Story1.pdf"][0] == 100.0 and before["Story2.pdf"][0] == 200.0
    tool = win.state.tool
    tool.set_plane(vp.plane())
    tool.click((27, 36, vp.plane().value))
    app.processEvents()
    after = {r.source_label(): (r.scale, _width(d, n), tuple(r.origin)) for n, r in d.model.references.items()}
    assert after["Story2.pdf"][:2] == before["Story2.pdf"]  # (was 1:100 - half its size)
    assert after["Story1.pdf"][:2] == before["Story1.pdf"]
    # the same real point of the project on both: the sheets' 0, 0 at one place
    r1, r2 = (d.model.references[n] for n in sorted(d.model.references))
    assert r1.to_plane((0, 0), "m") == pytest.approx(r2.to_plane((0, 0), "m"))
    # one Undo: both back where they were imported (was: one sheet back, the other not)
    assert win.doc.undo_name() == "Place Reference"
    win.act_undo.trigger()
    assert all(tuple(r.origin) != (27.0, 36.0) for r in d.model.references.values())


@gui
def test_r03_ok_on_edit_reference_left_as_it_was_moves_nothing(win, app, tmp_path):
    from PySide6 import QtWidgets
    from structstudio.app import ref_ui
    d = win.doc
    fn = _line_file(tmp_path / "plan.dxf", 0, 5000, 4)
    n = cadref.add_reference(d, fn, stories=["Story1"], origin=(512345.67890123, 1432109.87654321),
                             rotation=17.23456789)
    _plan(win, app)
    r = d.model.references[n]
    old, steps = np.array(r.to_plane((0, 0), "m")), len(d._undo) + len(d._place_undo)
    seen = {}

    def ok(dlg):
        seen.update(x=dlg.keep_x.text(), y=dlg.keep_y.text())
        return QtWidgets.QDialog.Accepted
    with patch.object(ref_ui.PlaceReferenceDialog, "exec", ok):
        win.menu_actions["ref.edit"].trigger()
    r = d.model.references[n]
    assert seen == {"x": "512345.6789", "y": "1432109.877"}  # (was "1.43211e+06")
    assert np.linalg.norm(np.array(r.to_plane((0, 0), "m")) - old) * 1000 < 1e-6  # (was 344 mm)
    assert r.rotation == 17.23456789 and len(d._undo) + len(d._place_undo) == steps
    # an elevation at a survey ordinate: still on its plane
    e = cadref.add_reference(d, fn, view="xz", level=1432109.87654321)
    with patch.object(ref_ui.PlaceReferenceDialog, "exec", lambda dlg: QtWidgets.QDialog.Accepted):
        win.reference_edit(e)
    assert d.model.references[e].level == 1432109.87654321
    assert cadref.shown_in(d.model, "xz", 1432109.87654321, None)


@gui
def test_r06_the_file_shown_unticked_shows_another_and_its_points_are_picked_again(win, app, tmp_path):
    from PySide6 import QtCore, QtWidgets
    a = _line_file(tmp_path / "Story1.dxf", 0, 5000, 4)
    b = tmp_path / "L2 plan.dxf"
    b.write_text(fx.dxf(fx.line(1000000, 5000, 1004000, 5000), insunits=4), encoding="ascii")
    _plan(win, app)
    seen = {}

    def form(dlg):
        dlg.rows_table.setCurrentCell(0, 1)  # (Story1.dxf shown)
        dlg.pos_pick.setChecked(True)
        dlg.preview._places = [(0.0, 2100.0)]  # picked on Story1.dxf
        dlg.rows_table.item(0, 0).setCheckState(QtCore.Qt.Unchecked)  # ... then Story1 unticked
        seen.update(shown=os.path.basename(dlg.path), picked=dlg.preview.picked_places())
        box = dlg.rows_table.cellWidget(1, 3)
        box.setCurrentIndex(max(1, box.findText("Story2")))
        dlg.rows_table.item(1, 0).setCheckState(QtCore.Qt.Checked)
        v = dlg.values()
        seen.update(rows=[os.path.basename(o["path"]) for o in v["rows"]], pick=v["pick"])
        return QtWidgets.QDialog.Accepted
    _import(win, [a, str(b)], form)
    assert seen["shown"] == "L2 plan.dxf" and seen["picked"] == []  # (the point of Story1 dropped)
    assert seen["rows"] == ["L2 plan.dxf"] and seen["pick"] != [(0.0, 2100.0)]


def _locale(name):
    from PySide6 import QtCore
    QtCore.QLocale.setDefault(QtCore.QLocale(name))


@gui
@pytest.mark.parametrize("loc", ["en_US", "de_DE"])
def test_x01_x04_forms_left_as_they_were_change_nothing_in_any_locale(win, app, tmp_path, loc):
    from PySide6 import QtWidgets
    from structstudio.app import ref_ui
    from structstudio.app.view_limits import ViewLimits, ViewLimitsDialog
    _locale(loc)
    try:
        d = win.doc
        fn = tmp_path / "m.dxf"
        fn.write_text(fx.dxf(fx.line(0, 0, 5, 0), insunits=6), encoding="ascii")
        n = cadref.add_reference(d, str(fn), stories=["Story1"], origin=(1.234, 2.345), rotation=3.456)
        _plan(win, app)
        texts = {}

        def ok(dlg):
            texts.update(x=dlg.keep_x.text())
            return QtWidgets.QDialog.Accepted
        with patch.object(ref_ui.PlaceReferenceDialog, "exec", ok):
            win.menu_actions["ref.edit"].trigger()
        r = d.model.references[n]
        assert texts["x"] == ("1,234" if loc == "de_DE" else "1.234")
        assert r.to_plane((0, 0), "m") == pytest.approx((1.234, 2.345)) and r.rotation == pytest.approx(3.456)
        # 3D Cut by Numbers: a range kept, an open side kept open
        dlg = ViewLimitsDialog(d.model, ViewLimits(x=(1.234, 2.345)))
        assert dlg.lo["x"].text() == ("1,234" if loc == "de_DE" else "1.234")
        assert dlg.values().x == pytest.approx((1.234, 2.345))  # (was 1234, 2345 in German)
        dlg.deleteLater()
        dlg = ViewLimitsDialog(d.model, ViewLimits(x=(None, 6.0)))
        assert dlg.lo["x"].text() == "" and dlg.values().x == (None, 6.0)  # (was 0, 6)
        dlg.deleteLater()
        # a number typed in the locale's own way
        dlg = ViewLimitsDialog(d.model, ViewLimits(x=(0.0, 6.0)))
        dlg.hi["x"].setText("2,5" if loc == "de_DE" else "2.5")
        assert dlg.values().x == pytest.approx((0.0, 2.5))
        dlg.deleteLater()
    finally:
        _locale("C")


@gui
def test_v02_an_elevation_at_a_grid_line_of_the_same_name_in_another_system(win, app, monkeypatch):
    from structstudio.app import menu_commands
    from structstudio.model.objects import GridLine, GridSystem
    m = win.doc.model
    a0 = next(g for g in m.grid_lines if g.direction == "X")
    m.grid_systems["Shifted"] = GridSystem("Shifted", origin=(100, 0))
    m.grid_lines.append(GridLine("Shifted", a0.name, "X", 0))
    win.doc._emit("model")
    vp = _plan(win, app)
    seen = {}

    def pick(parent, title, fields, *a, **k):
        seen["choices"] = fields[0][3]["choices"]
        return {"grid": next(c for c in seen["choices"] if "[Shifted]" in c)}
    monkeypatch.setattr(menu_commands, "ask", pick)
    win.view_set_elevation()
    assert any("[G" in c or "[" in c for c in seen["choices"] if "X = 0" in c)  # (two "A": told apart)
    assert vp.config.kind == "yz" and vp.plane().value == pytest.approx(100.0)  # (was 0)


@gui
def test_v04_the_cut_and_a_typed_level_follow_a_change_of_units_and_its_undo(win, app):
    from structstudio.app.view_limits import ViewLimits
    d = win.doc
    vp3 = next(v for v in win.views.viewports if v.config.kind == "3d")
    vp3.set_view_limits(ViewLimits(x=(0.0, 6.0)))
    vp3.set_view("plan", story="Story1")  # (the cut kept while the window shows a plan)
    pl = next(v for v in win.views.viewports if v is not vp3)
    pl.set_view("plan")
    pl.set_custom_coordinate(1.5)
    z0 = pl.plane().value
    d.change_units("kN mm")
    assert vp3.config.limits and ViewLimits.from_dict(vp3.config.limits).x == pytest.approx((0.0, 6000.0))
    assert pl.plane().value == pytest.approx(z0 * 1000)  # (was 1.5 mm)
    win.act_undo.trigger()
    assert d.model.units.length == "m"
    assert ViewLimits.from_dict(vp3.config.limits).x == pytest.approx((0.0, 6.0))  # (was 6000 m)
    assert pl.plane().value == pytest.approx(z0)
    win.act_redo.trigger()
    assert ViewLimits.from_dict(vp3.config.limits).x == pytest.approx((0.0, 6000.0))
    assert pl.plane().value == pytest.approx(z0 * 1000)
