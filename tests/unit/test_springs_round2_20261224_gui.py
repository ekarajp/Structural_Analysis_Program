"""24 Dec 2026, second round: reading spring results (filters, totals, rows and objects that find each other), springs from a
soil profile through the windows, what Assign says of the property chosen, the pictures in the menus."""
import csv
import json
import os
import shutil
import subprocess
import sys
from unittest.mock import patch

import pytest

CHILD = os.environ.get("STRUCTSTUDIO_GUI_CHILD") == "1"
gui = pytest.mark.skipif(not CHILD, reason="runs in the child interpreter (test_gui_in_subprocess)")
core = pytest.mark.skipif(CHILD, reason="parent only")


@core
def test_gui_in_subprocess():
    pytest.importorskip("PySide6.QtWidgets")
    if os.environ.get("DISPLAY") is None and not shutil.which("xvfb-run") and sys.platform != "win32":
        pytest.skip("needs a screen (xvfb-run)")
    env = dict(os.environ, STRUCTSTUDIO_GUI_CHILD="1")
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__]
    if shutil.which("xvfb-run"):
        cmd = ["xvfb-run", "-a", "-s", "-screen 0 1600x900x24"] + cmd
        env.pop("QT_QPA_PLATFORM", None)
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    lines = [ln for ln in (proc.stdout + proc.stderr).splitlines() if "WARN|" not in ln]
    assert "passed" in proc.stdout and "failed" not in proc.stdout and "error" not in proc.stdout.lower(), "\n".join(lines[-60:])


def loaded(tmp=None):
    """The small building, with a nonlinear case, a combination and an envelope."""
    from test_springs_model import building
    m = building()
    m.add_nonlinear_static_case("NL", {"P": 1.0}, n_steps=2, geometric_nonlinearity="None")
    m.add_combination("U", {"P": 1.5})
    m.add_combination("ENV", {"P": 1.0, "U": -1.0}, "Envelope")
    return m


# ------------------------------------------------------------------ the summary itself
@core
def test_the_summary_is_the_statics_of_the_model():
    """Everything stands on springs: their sum is the load turned round - forces, and moments about the origin by r x F."""
    from structstudio import analyze
    m = loaded()
    res = analyze(m)
    for case, f in (("P", 1.0), ("NL", 1.0), ("U", 1.5)):
        t = res.spring_summary(case)["total"]
        # 20 kN/m on BM0 (y = 0, x 0..4) and BM2 (y = 3): 80 kN each; at G (7, 0, 0): (3, 2, -40)
        want = [-3.0, -2.0, 200.0, 80 * 1.5 * 2 - 0.0, -(160 * 2.0 + 40 * 7.0), -2.0 * 7.0]
        assert t == pytest.approx([f * v for v in want], abs=2e-6), case
    s = res.spring_summary("ENV")
    assert s["total"] is None and "not at one time" in s["why"]  # (largest values of different moments are not added up)


@core
def test_what_is_counted_is_what_the_rows_say():
    from structstudio import analyze
    m = loaded()
    for b in ("BM0", "BM2"):
        m.frames[b].loads.clear()
    m.add_point_load("T0", "P", force=(60.0, 0.0, -5.0))  # (pushed over: one side of the mat lifts)
    res = analyze(m)
    for case, linear in (("P", True), ("NL", False)):
        s, rows = res.spring_summary(case), res.spring_forces(case)
        one = [r for r in rows if r["Type"] in ("Area", "Line")]  # (both one-way)
        assert s["springs"] == len(one) and s["linear"] is linear
        assert s["open"] == sum(r["State"] == "Open" for r in one)
        assert s["wrong"] == sum("linear case" in r["State"] for r in one)
        assert s["open"] + s["contact"] + s["wrong"] == s["springs"]
        assert (s["wrong"] > 0) is linear and (s["open"] > 0) is not linear
        hi, at, lo, at2 = s["extremes"]["Pressure"]
        p = [r["Pressure"] for r in rows if r["Type"] == "Area"]
        assert hi == max(p) == at["Pressure"] and lo == min(p) == at2["Pressure"]
    assert lo >= -1e-9  # (nonlinear: the ground does not pull)


# ------------------------------------------------------------------ in the window
@pytest.fixture(scope="module")
def app():
    from PySide6 import QtWidgets

    from structstudio.app import fit
    from structstudio.app.main import start_look
    start_look()
    a = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    fit.install_guard(a)
    return a


def _wait(app, n=8):
    from PySide6 import QtTest
    for _ in range(n):
        app.processEvents()
        QtTest.QTest.qWait(10)


@pytest.fixture
def window(app, tmp_path):
    from PySide6 import QtCore

    from structstudio.app.document import Document
    from structstudio.app.mainwindow import MainWindow
    w = MainWindow(Document(loaded()), QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.IniFormat))
    w.show()
    w.dock_results.show()
    w.dock_results.raise_()
    _wait(app)
    yield w
    w.doc.dirty = False
    w.close()


def _run(w, app):
    from structstudio import analyze
    w.doc.results = analyze(w.doc.model)
    w.doc._emit("results")
    _wait(app)
    return w.results


@gui
def test_filters_totals_and_export(app, window, tmp_path):
    from PySide6 import QtWidgets
    r = _run(window, app)
    assert not r.spring_bar.isVisible()  # (only beside the spring tables)
    r.table_box.setCurrentText("Spring forces")
    r.case_box.setCurrentText("NL")
    _wait(app)
    assert r.spring_bar.isVisible()
    everything = r.model_rows.rowCount()
    text = r.spring_text.text()
    assert "All springs totals: FX -3.00, FY -2.00, FZ 200.00 kN" in text.replace("−", "-") or "FZ 200" in text, text
    assert "about the origin" in text and "One-way joints" in text and "Pressure: max" in text
    r.prop_box.setCurrentText("AS1")
    _wait(app)
    assert 0 < r.model_rows.rowCount() < everything and {x["Property"] for x in r._rows} == {"AS1"}
    assert r.shown_rows.text() == f"{r.model_rows.rowCount()} of {everything} rows" and r.spring_text.text() == text
    path = tmp_path / "f.csv"
    with patch.object(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), "CSV (*.csv)")):
        r.export_table()
    with open(path, newline="", encoding="utf-8-sig") as f:
        assert len(list(csv.DictReader(f))) == r.model_rows.rowCount()
    assert "Property AS1" in json.dumps(json.load(open(str(path) + ".meta.json", encoding="utf-8")))  # (said: not all of them)
    r.state_box.setCurrentIndex(r.state_box.findData("open"))
    assert all("open" in x["State"].lower() for x in r._rows)
    r.state_box.setCurrentIndex(0)
    r.prop_box.setCurrentIndex(0)
    assert r.model_rows.rowCount() == everything
    r.case_box.setCurrentText("ENV")
    _wait(app)
    assert "no total" in r.spring_text.text() and "All springs totals:" not in r.spring_text.text()
    r.case_box.setCurrentText("P")
    _wait(app)
    assert "linear" in r.spring_text.text()
    r.table_box.setCurrentText("Base reactions")
    _wait(app)
    assert not r.spring_bar.isVisible() and r.model_rows.rowCount() > 0


@gui
def test_a_row_finds_its_object_and_an_object_its_row(app, window):
    r = _run(window, app)
    r.table_box.setCurrentText("Spring totals")
    r.case_box.setCurrentText("NL")
    _wait(app)
    at = {(x["Type"], x["Object"]): i for i, x in enumerate(r._rows)}
    st = window.state
    for (kind, name), attr in ((("Area", "MAT"), "areas"), (("Line", "GB"), "frames"), (("Point", "G"), "points")):
        r.table.selectRow(at[(kind, name)])
        _wait(app)
        assert list(getattr(st, attr)) == [name] and len(st.areas) + len(st.frames) + len(st.points) == 1
    st.set_selection([], areas=["MAT"])
    _wait(app)
    assert r.table.currentIndex().row() == at[("Area", "MAT")]
    st.set_selection(["GB"])
    _wait(app)
    assert r.table.currentIndex().row() == at[("Line", "GB")] and list(st.frames) == ["GB"]
    st.set_selection(["C0"])  # (no spring of its own: nothing moves)
    _wait(app)
    assert list(st.frames) == ["C0"]


@gui
def test_springs_from_the_soil_profile_through_the_windows(app, window):
    """Area Springs > Modify > From Soil Profile...: the plan is taken from the slab, the strips become properties, one undo."""
    from PySide6 import QtWidgets

    from structstudio.app import spring_dialogs as D
    G = 1.6 * 9.80665  # (kN/m3)
    window.doc.edit(lambda m: setattr(m.soil_profiles["SP1"].layers[0], "unit_weight", G))
    d = D.SpringListDialog(window.doc, "area")
    dr = d.draft
    f = D.AreaSpringForm(d, "area", dr, dr.tables["area"]["AS1"], "Area Spring", [n for n in dr.tables["area"] if n != "AS1"])
    assert {k: f.plan()[k] for k in ("side_1", "side_2", "base")} == {"side_1": 4.0, "side_2": 3.0, "base": 0.0}

    def use(dlg):
        assert isinstance(dlg, D.SoilSpringDialog) and dlg.fields["side_1"].value() == 4.0
        dlg.show()
        _wait(app)
        assert "NIST GCR 12-917-21" in dlg.out.text() and "Even springs give" in dlg.out.text()
        dlg.fields["side_1"].setText("abc")
        assert not dlg.box.button(QtWidgets.QDialogButtonBox.Ok).isEnabled() and "abc" in dlg.message.text() and dlg.values == []
        dlg.fields["side_1"].setText("4")
        dlg.strips.setChecked(True)
        dlg.accept()
        return dlg.result()
    told = []
    with patch.object(D.SoilSpringDialog, "exec", use), \
            patch.object(QtWidgets.QMessageBox, "information", lambda _p, _t, text: told.append(text)):
        f.from_soil()
    # by hand: Vs 100 m/s, 1.6 t/m3, reduced by 0.5 -> G = 8000 kPa; Poisson 0.45; B = 1.5, L = 2 m
    red = window.doc.model.soil_profiles["SP1"].g_reduction
    k3 = red * 16000 * 1.5 / 0.55 * (3.1 * (4 / 3) ** 0.75 + 1.6) / 12
    assert f.k[2].value() == pytest.approx(k3, rel=1e-6) and "From soil profile SP1" in f.notes
    assert {"AS1 Ends", "AS1 Sides", "AS1 Corners"} <= set(dr.tables["area"]) and "Divide the slab" in told[0]
    e, s, c = (dr.tables["area"][f"AS1 {w}"].stiffness[2] / k3 for w in ("Ends", "Sides", "Corners"))
    assert c == pytest.approx(e + s - 1, rel=1e-6) and min(e, s) > 1
    assert dr.tables["area"]["AS1 Ends"].nonlinear3 == "Compression Only"
    f.accept()
    dr.tables["area"]["AS1"] = f.prop
    was = window.doc.model.area_spring_properties["AS1"].stiffness
    d.accept()
    m = window.doc.model
    assert m.area_spring_properties["AS1"].stiffness[2] == pytest.approx(k3, rel=1e-6) and m.validate() == []
    window.doc.undo()
    assert window.doc.model.area_spring_properties["AS1"].stiffness == was and list(window.doc.model.area_spring_properties) == ["AS1"]


@gui
def test_what_assign_says(app, window):
    """Every value with its unit, zeros too; names as they are, not as markup; how a one-way spring acts in which cases."""
    from structstudio.app import spring_dialogs as D
    m = window.doc.model
    m.link_properties["LK2"].name = "A<b>"
    m.link_properties["A<b>"] = m.link_properties.pop("LK2")
    p = m.point_spring_properties["PS1"]
    p.links[1].link = "A<b>"
    p.stiffness = (0.0, 200.0, -0.0)
    t = D.details("point", p, m.units, m.link_properties)
    assert "KX 0, KY 200, KZ" in t and "kN/m" in t and "KRX 5, KRY 6, KRZ 7 kN·m/rad" in t and "A&lt;b&gt;: axis 1 -Z, angle 0" in t
    assert "Linear cases" in t and "both ways" in t and "one way" in t
    t = D.details("frame", m.line_spring_properties["LS1"], m.units, m.link_properties)
    assert "K2 9000 (compression only)" in t and "KR1 12 kN/rad" in t and "Nonlinear cases" in t
    t = D.details("frame", m.line_spring_properties["LS2"], m.units, m.link_properties)
    assert "LK1" in t and "Linear cases" not in t


@gui
def test_the_spring_commands_have_their_pictures(app, window):
    from structstudio.app.icons import ICON_NAMES
    seen = set()
    for cid, name in window.MENU_ICONS.items():
        a = window.menu_actions[cid]
        assert not a.icon().isNull() and a.property("icon_name") == name and name in ICON_NAMES, cid
        im = a.icon().pixmap(32, 32).toImage()
        seen.add(bytes(im.constBits()))
    assert len(seen) == 5  # (five pictures, the same one where a kind is defined and where it is assigned)
