"""(25 Dec 2026, Codex P2-01 / C2) A hinge property's window keeps its size whatever is changed in it, on every standard; and the
numbers of the DPT 1303-57 row, which looked like fields but took no typing, can be typed over, are marked, go back, are kept
and are what the analysis uses."""
import os
import shutil
import subprocess
import sys

import pytest

pytest.importorskip("PySide6")
from PySide6 import QtCore, QtGui, QtTest, QtWidgets  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from test_auto_hinge_options_20261222 import _mixed  # noqa: E402

CHILD = os.environ.get("STRUCTSTUDIO_GUI_CHILD") == "1"
gui = pytest.mark.skipif(not CHILD, reason="runs in the child interpreter (test_gui_in_subprocess)")
core = pytest.mark.skipif(CHILD, reason="parent only")
KINDS = [("concrete", u, s) for u in ("Beam", "Column") for s in range(4)] + [("steel", u, s) for u in ("Beam", "Column") for s in range(2)]


@pytest.fixture(scope="module")
def app():
    a = QtWidgets.QApplication.instance()
    if a is None:
        from structstudio.app.main import start_look
        start_look()
        a = QtWidgets.QApplication([])
        if os.environ.get("HINGE_TEXT"):  # (text as large as on a PC: Segoe UI, or Windows' own "text size")
            f = a.font()
            f.setPointSizeF(f.pointSizeF() * float(os.environ["HINGE_TEXT"]))
            a.setFont(f)
            from structstudio.app import fit
            fit.install_guard(a)
            fit._frames[round(a.primaryScreen().devicePixelRatio(), 3)] = QtCore.QMargins(1, 31, 1, 1)  # (and its title bar)
        if os.environ.get("HINGE_LOOK") == "dark":
            p = QtGui.QPalette()
            for r, c in ((QtGui.QPalette.Window, "#2b2b2b"), (QtGui.QPalette.Base, "#1e1e1e"), (QtGui.QPalette.Button, "#3a3a3a"),
                         (QtGui.QPalette.Text, "#eeeeee"), (QtGui.QPalette.WindowText, "#eeeeee"), (QtGui.QPalette.ButtonText, "#eeeeee")):
                p.setColor(r, QtGui.QColor(c))
            a.setPalette(p)
    return a


@core
@pytest.mark.parametrize("scale,look,text", [("1", "light", ""), ("1", "dark", "1.15"), ("1.25", "light", ""), ("1.5", "dark", "1.15"),
                                             ("2", "light", ""), ("2", "light", "1.15"), ("2", "dark", "1.3")])
def test_gui_in_subprocess(scale, look, text):
    env = dict(os.environ, STRUCTSTUDIO_GUI_CHILD="1", QT_SCALE_FACTOR=scale, HINGE_LOOK=look, HINGE_TEXT=text)
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__]
    if not env.get("DISPLAY") and shutil.which("xvfb-run"):
        cmd = ["xvfb-run", "-a", "-s", f"-screen 0 {'2560x1360' if text else '1920x1080'}x24"] + cmd  # (1440 without the taskbar)
        env.pop("QT_QPA_PLATFORM", None)
    else:
        env.setdefault("QT_QPA_PLATFORM", "offscreen")
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    lines = [ln for ln in (proc.stdout + proc.stderr).splitlines() if "WARN|" not in ln]
    assert "passed" in proc.stdout and "failed" not in proc.stdout and "error" not in proc.stdout.lower(), "\n".join(lines[-60:])


def _run():
    for _ in range(4):
        QtWidgets.QApplication.processEvents()


def _open(mat, use, std, change=None):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    m = _mixed()
    d = HG.HingeDefaultsDialog(None, m)
    getattr(d, mat).setChecked(True)
    d.member.setCurrentText(use)
    d.standard.setCurrentIndex(std)
    d.member.setCurrentText(use)
    p = d.make()
    d.deleteLater()
    p.name = "H"
    m.hinge_properties["H"] = p
    if change:
        change(p)
    return _window(m), m


def _window(m):
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    p, doc = m.hinge_properties["H"], Document(m)
    w = HG.window_of(p.dof)
    d = HG.ParametricHingeDialog(doc, None, "H", m.hinge_properties) if w == "par" else HG.InteractingHingeDialog(
        doc, None, "H", m.hinge_properties) if w == "inter" else HG.HingePropertiesDialog(doc, None, edit="H", props=m.hinge_properties)
    d.show()
    _run()
    return d


def _type(w):
    from structstudio.app.hinge_dialogs import _Input
    if isinstance(w, _Input):
        w.how.setCurrentIndex(1)
    elif isinstance(w, QtWidgets.QComboBox):
        w.setCurrentIndex((w.currentIndex() + 1) % w.count())
    elif isinstance(w, QtWidgets.QAbstractSpinBox):
        w.setValue(w.value() * 0.9 + 0.1)
    else:
        w.toggle()


def _in_sight(d):
    ok = d.bb.button(QtWidgets.QDialogButtonBox.Ok)
    r = QtCore.QRect(ok.mapTo(d, QtCore.QPoint(0, 0)), ok.size())
    return d.rect().contains(r) and d.screen().availableGeometry().contains(d.geometry())


# ------------------------------------------------------------------ the size
@gui
@pytest.mark.parametrize("mat,use,std", KINDS)
def test_no_change_of_a_value_changes_the_window(app, mat, use, std):
    d, _m = _open(mat, use, std)
    size, seen = d.size(), 0
    h = getattr(d, "hyst", None)
    if h is not None and h.isVisibleTo(d):
        now = h.currentIndex()
        for i in list(range(h.count())) + [now]:
            if h.model().item(i).isEnabled():
                h.setCurrentIndex(i)
                _run()
                assert d.size() == size, h.itemText(i)
    _surfaces(d, size)
    for k, w in d.marks.fields.items():
        if w is h or not w.isVisibleTo(d) or not w.isEnabled() or k in ("b_brittle", "b_ductile"):  # (a brittle hinge: another form)
            continue
        before = d.size()
        _type(w)
        _run()
        assert d.size() == before == size, k
        seen += 1
    assert seen >= 4 and _in_sight(d)
    # ... nor the cells, and the way back
    t = getattr(d, "pts", None) if getattr(d, "pts", None) is not None and d.pts.isVisibleTo(d) else getattr(d.shape, "tab", None)
    if t is not None and t.isVisibleTo(d):
        for r in range(t.rowCount()):
            for c in range(t.columnCount()):
                it = t.item(r, c)
                if it is not None and it.flags() & QtCore.Qt.ItemIsEditable and not t.isColumnHidden(c) and hasattr(d, "pts"):
                    it.setText("0.0123")
                    _run()
                    assert d.size() == size, (r, c)
    if d.marks.button.isEnabled():
        d.marks.button.click()
        _run()
    assert d.size() == size and d.marks.changed() == []
    d.close()


def _surfaces(d, size):
    """(25 Dec 2026, Codex P1-02: 820 x 540 -> 546 with a typed surface) every surface, every kind of curve with each."""
    lists = [c for c in (getattr(d, "surf", None), getattr(d, "ctype", None)) if c is not None and c.isVisibleTo(d)]
    if not lists:
        return 0
    was, seen = [c.currentIndex() for c in lists], 0
    for i in range(lists[0].count()):
        lists[0].setCurrentIndex(i)
        for j in range(lists[1].count()) if len(lists) > 1 else (None,):
            if j is not None:
                lists[1].setCurrentIndex(j)
            _run()
            assert d.size() == size and _in_sight(d), (lists[0].itemText(i), j)
            seen += 1
    for c, i in zip(lists, was):
        c.setCurrentIndex(i)
    _run()
    assert d.size() == size
    return seen


@gui
@pytest.mark.parametrize("dof", ("P-M2-M3", "M2-M3", "P-M3"))
@pytest.mark.parametrize("mat", ("concrete", "steel"))
def test_every_surface_of_a_typed_hinge(app, mat, dof):
    from structstudio.app.hinge_dialogs import default_hinge
    m = _mixed()
    p = m.hinge_properties["H"] = default_hinge("H", "user", "IPMM" if dof == "P-M2-M3" else dof, m.units)
    p.source_info = dict(p.source_info or {}, material=mat)
    d = _window(m)
    assert _surfaces(d, d.size()) >= 6
    d.close()


@gui
def test_the_parameters_of_every_hysteresis_can_be_reached(app):
    d, m = _open("concrete", "Beam", 0)
    size = d.size()
    for name, some in (("Pivot", d.piv_w), ("BRB Hardening", d.brb_w), ("Degrading", d.deg_w), ("Concrete", {"f": d.conc_f})):
        d.hyst.setCurrentText(name)
        _run()
        for w in some.values():
            d.hroom.ensureWidgetVisible(w)
            _run()
            p = w.mapTo(d.hroom.viewport(), QtCore.QPoint(1, 1))
            assert w.isVisible() and d.hroom.viewport().rect().contains(p), (name, p)
    d.hyst.setCurrentText("Degrading")
    d.deg_w["w"].setValue(0.25)
    _run()
    assert m.hinge_properties["H"].hyst_params["w"] == 0.25 and d.size() == size
    d.close()


@gui
@pytest.mark.parametrize("std", (0, 2))
def test_both_sides_apart_fit_in_the_same_window(app, std):
    d, _m = _open("concrete", "Beam", std)
    size = d.size()
    d.shape.sym.setChecked(False)
    _run()
    t = d.shape.tab
    assert d.size() == size and not t.isColumnHidden(4) and d.shape.plot.width() >= 170
    fm = t.fontMetrics()
    for c in range(1, 5):
        for r in range(7):
            s = d.shape._std_words(r, c)
            assert fm.horizontalAdvance(s) + 6 <= t.columnWidth(c), (r, c, s)
    d.close()


# ------------------------------------------------------------------ keys
@gui
def test_keys(app):
    """Tab goes on and Shift+Tab back in the table's fields, typing marks, Esc closes it unchanged."""
    d, m = _open("concrete", "Beam", 1)
    size = d.size()
    b = d.acc_pos[0]
    b.setFocus()
    b.selectAll()
    QtTest.QTest.keyClicks(b, "0.008")
    QtTest.QTest.keyClick(b, QtCore.Qt.Key_Tab)
    _run()
    assert m.hinge_properties["H"].acceptance[0] == 0.008 and d.marks.changed() == ["acc_pos[0]"] and d.size() == size
    now = d.focusWidget()
    assert now is not b
    QtTest.QTest.keyClick(now, QtCore.Qt.Key_Backtab)
    _run()
    assert d.focusWidget() is b
    QtTest.QTest.keyClick(d, QtCore.Qt.Key_Escape)
    _run()
    assert not d.isVisible() and d.result() == 0


@gui
@pytest.mark.parametrize("std,get", [(1, lambda d: d.acc_pos[0]), (1, lambda d: d.t_v), (0, lambda d: d.residual), (3, lambda d: d.acc_pos[1]),
                                     (0, lambda d: d.shape.f[("rot", "pos")]), (2, lambda d: d.t_lv)])
def test_a_number_typed_figure_by_figure(app, std, get):
    """The program works between the keys, as with a person typing: in a window that scrolls (150 % and more) the first figure was
    written over with 0.000 and the rest had no effect."""
    d, _m = _open("concrete", "Beam", std)
    b = get(d)
    b.setFocus()
    b.selectAll()
    for c in "0.75":
        QtTest.QTest.keyClick(b, c)
        _run()
    assert b.value() == 0.75
    d.close()


# ------------------------------------------------------------------ DPT 1303-57
def _cell(d, name, c):
    t = d.pts
    r = next(r for r in range(t.rowCount()) if t.item(r, 0).text() == name)
    return t.item(r, c)


@gui
def test_the_row_of_dpt_typed_over(app):
    d, m = _open("concrete", "Beam", 1)
    p = m.hinge_properties["H"]
    std = list(p.points), tuple(p.acceptance)
    assert std == ([(0.0, 1.0), (0.025, 1.0), (0.025, 0.2), (0.05, 0.2)], (0.01, 0.02, 0.025))  # (Table 7.3-1, the first row)
    # by the mouse and the keys, as one does it
    it = _cell(d, "C", 2)
    d.pts.setCurrentItem(it)
    d.pts.editItem(it)
    ed = d.pts.viewport().findChild(QtWidgets.QLineEdit)
    assert ed is not None  # (before: no typing at all)
    ed.selectAll()
    QtTest.QTest.keyClicks(ed, "0.03")
    QtTest.QTest.keyClick(ed, QtCore.Qt.Key_Tab)
    _run()
    assert p.points == [(0.0, 1.0), (0.03, 1.0), (0.03, 0.2), (0.05, 0.2)] and p.table["standard"].startswith("DPT")
    own = [(d.pts.item(r, 0).text(), c) for r in range(9) for c in (1, 2) if d.marks.cells.own(d.pts.model().index(r, c))]
    assert own == [("C", 2)] and d.marks.changed() == [] and d.marks.button.isEnabled()
    d.acc_pos[0].setValue(0.008)
    _run()
    assert p.acceptance == (0.008, 0.02, 0.025) and d.marks.changed() == ["acc_pos[0]"] and d.acc_neg[0].value() == 0.008
    # another row picked: what is typed stays, the rest is the row's: non-conforming, Table 7.3-1: a 0.02, b 0.03, c 0.2; 0.005, 0.01, 0.02
    d.t_conf.setCurrentIndex(1)
    _run()
    assert p.points == [(0.0, 1.0), (0.03, 1.0), (0.03, 0.2), (0.03, 0.2)] and p.acceptance == (0.008, 0.01, 0.02)
    d.t_conf.setCurrentIndex(0)
    _run()
    assert p.points == [(0.0, 1.0), (0.03, 1.0), (0.03, 0.2), (0.05, 0.2)] and p.acceptance == (0.008, 0.02, 0.025)
    # the way back of IO alone, then of all
    QtTest.QTest.mouseClick(d.acc_pos[0]._back, QtCore.Qt.LeftButton)
    _run()
    assert p.acceptance == std[1] and p.points[1][0] == 0.03
    d.marks.button.click()
    _run()
    assert (list(p.points), tuple(p.acceptance)) == std and not d.marks.button.isEnabled()
    d.close()


@gui
def test_the_typed_row_is_kept_in_the_file(app, tmp_path):
    from structstudio.model import Model
    d, m = _open("concrete", "Beam", 1)
    _cell(d, "C", 2).setText("0.03")
    _cell(d, "D", 1).setText("0.4")
    d.acc_pos[2].setValue(0.028)
    _run()
    d.accept()
    p = m.hinge_properties["H"]
    f = tmp_path / "a.ssj.json"
    m.to_json(str(f))
    q = Model.from_json(str(f)).hinge_properties["H"]
    assert [tuple(x) for x in q.points] == p.points and tuple(q.acceptance) == p.acceptance and q.table == p.table
    assert [tuple(x) for x in q.points] == [(0.0, 1.0), (0.03, 1.0), (0.03, 0.4), (0.05, 0.4)]
    m2 = Model.from_json(str(f))
    d = _window(m2)
    assert m2.hinge_properties["H"].points == q.points and d.marks.changed() == ["acc_pos[2]"]
    assert [(n, c) for n in ("C", "D", "E") for c in (1, 2) if d.marks.cells.own(d.pts.indexFromItem(_cell(d, n, c)))] == [("C", 2), ("D", 1)]
    d.reject()
    assert m2.hinge_properties["H"].points == q.points
    d.close()


@gui
def test_from_the_row_to_ones_own_keeps_the_numbers(app):
    d, m = _open("concrete", "Beam", 1)
    d.acc_pos[0].setValue(0.008)
    _cell(d, "C", 2).setText("0.03")
    _run()
    d.source.setCurrentIndex(d.source.findData("user"))
    _run()
    p = m.hinge_properties["H"]
    assert not p.table and p.points == [(0.0, 1.0), (0.03, 1.0), (0.03, 0.2), (0.05, 0.2)] and p.acceptance == (0.008, 0.02, 0.025)
    d.close()


# ------------------------------------------------------------------ opened again and again
@gui
def test_windows_opened_and_closed_leave_nothing(app):
    import gc
    n = []
    for _k in range(4):
        for mat, use, std in KINDS:
            d, _m = _open(mat, use, std)
            d.close()
            d.deleteLater()
        del d, _m
        gc.collect()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        _run()
        gc.collect()
        n.append(len(app.allWidgets()))
    assert n[-1] <= n[1] + 5, n


@core
def test_the_analysis_uses_the_typed_row():
    """The curve of the hinge as the solver has it: C at 0.03 and 40 % left, where the row says 0.025 and 20 %."""
    from structstudio import analyze
    from structstudio.app import hinge_dialogs as HG
    from structstudio.model import FrameSection, Model
    import numpy as np

    def peak_and_left(pts):
        m = Model("c", "kN m")
        m.add_material("C", E=1e9, nu=0.2)
        m.add_frame_section(FrameSection.general("S", "C", A=1.0, I33=1.0, I22=1.0, J=1.0))
        a, b = m.add_point(0, 0, 0, restraints=[True] * 6), m.add_point(0, 0, 2.0)
        m.add_frame(a, b, "S", name="F")
        p = HG.default_hinge("H", "dpt", "M3", m.units)
        assert p.points == [(0.0, 1.0), (0.025, 1.0), (0.025, 0.2), (0.05, 0.2)]
        p.points, p.force_sf, p.yield_from_member = pts or p.points, 100.0, False
        m.hinge_properties["H"] = p
        m.assign_hinge("F", "H", 0.0)
        m.add_load_pattern("P", "Other", 0.0)
        m.add_point_load(b, "P", force=(1.0, 0, 0))
        m.add_nonlinear_static_case("PU", {"P": 1.0}, control="Displacement", monitored_point=b.name, monitored_dof="UX",
                                    target_displacement=0.09, geometric_nonlinearity="None", n_steps=90)
        c = analyze(m, ["PU"]).pushover_curve("PU")
        u, V = np.array([abs(x["Displacement"]) for x in c]), np.array([abs(x["BaseForce"]) for x in c])
        i = int(np.argmax(np.diff(V) < -1.0))
        return u[i], V.max(), V[(u > u[i] + 0.004) & (u < 0.09)][0]
    # by hand: V = My / 2 = 50 kN held to u = 2 m x C (the beam's own bend nil), then c x 50 kN
    assert peak_and_left(None) == pytest.approx((0.05, 50.0, 10.0), abs=1.1e-3 * 1.5)
    assert peak_and_left([(0.0, 1.0), (0.03, 1.0), (0.03, 0.4), (0.05, 0.4)]) == pytest.approx((0.06, 50.0, 20.0), abs=1.1e-3 * 1.5)
