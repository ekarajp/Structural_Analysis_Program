"""(25 Dec 2026, Codex P0-01) A number typed is the number kept, however it is typed.  In the window of a hinge property 0.75 typed
came to 0 on Windows and went into the file: a part of the window was shown before it was put in it, a window of its own for a
moment; Windows gave it the keyboard, and the field, left at its first figure, wrote 0.000 over what was being typed."""
import copy
import os
import shutil
import subprocess
import sys

import pytest

pytest.importorskip("PySide6")
from PySide6 import QtCore, QtTest, QtWidgets  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import test_hinge_window_steady_20261225_gui as ST  # noqa: E402
from _as_windows import watch  # noqa: E402

CHILD = os.environ.get("STRUCTSTUDIO_GUI_CHILD") == "1"
gui = pytest.mark.skipif(not CHILD, reason="runs in the child interpreter (test_gui_in_subprocess)")
core = pytest.mark.skipif(CHILD, reason="parent only")
Qt, Q, W = QtCore.Qt, QtTest.QTest, QtWidgets
NUMPAD, ROW = Qt.KeypadModifier, Qt.NoModifier
KEY = {".": Qt.Key_Period, "-": Qt.Key_Minus, **{str(i): Qt.Key(Qt.Key_0 + i) for i in range(10)}}


@pytest.fixture(scope="module")
def app():
    if os.environ.get("HINGE_LOCALE"):  # (a PC that writes 0,75: the program's numbers have a point all the same)
        QtCore.QLocale.setDefault(QtCore.QLocale(os.environ["HINGE_LOCALE"]))
    if W.QApplication.instance() is None:
        from structstudio.app.main import start_look
        start_look()
        W.QApplication([])
    a = W.QApplication.instance()
    if os.environ.get("HINGE_LOOK") == "dark":
        from structstudio.app.theme import qt_palette
        a.setPalette(qt_palette("dark"))
    from structstudio.app import enter_guard, fit
    fit.install_guard(a)
    enter_guard.install(a)
    return a


@pytest.fixture(autouse=True)
def as_windows(request):
    if not CHILD:
        yield None
        return
    w = watch(request.getfixturevalue("app"))
    yield w
    assert w.shown == [], "shown as windows of their own"


@core
@pytest.mark.parametrize("scale,look,locale", [("1", "light", "de_DE"), ("1.25", "dark", "th_TH"), ("1.5", "light", ""), ("2", "dark", "fr_FR")])
def test_gui_in_subprocess(scale, look, locale):
    env = dict(os.environ, STRUCTSTUDIO_GUI_CHILD="1", QT_SCALE_FACTOR=scale, HINGE_LOOK=look, HINGE_LOCALE=locale)
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__]
    if not env.get("DISPLAY") and shutil.which("xvfb-run"):
        cmd = ["xvfb-run", "-a", "-s", "-screen 0 2560x1440x24"] + cmd
        env.pop("QT_QPA_PLATFORM", None)
    else:
        env.setdefault("QT_QPA_PLATFORM", "offscreen")
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    lines = [ln for ln in (proc.stdout + proc.stderr).splitlines() if "WARN|" not in ln]
    assert "passed" in proc.stdout and "failed" not in proc.stdout and "error" not in proc.stdout.lower(), "\n".join(lines[-60:])


def _between(gap=0):
    """The program works between two keys, as with a person typing."""
    if gap:
        Q.qWait(gap)
    ST._run()


def _dpt():
    d, m = ST._open("concrete", "Beam", 1)
    d.t_v.setValue(0.25)
    _between()
    return d, m


def _to(d, b):
    W.QApplication.setActiveWindow(d)
    b.setFocus()
    _between()
    assert W.QApplication.focusWidget() is b
    Q.keyClick(b, Qt.Key_A, Qt.ControlModifier)


def _keys(b, text, mod=ROW, gap=0):
    for c in text:
        Q.keyClick(b, KEY[c], mod | (Qt.KeypadModifier if mod == NUMPAD else ROW)) if mod == NUMPAD else Q.keyClick(b, c)
        _between(gap)


def _leave(d, b, how):
    """Tab, another field pressed, or straight on OK."""
    if how == "tab":
        Q.keyClick(b, Qt.Key_Tab)
    elif how == "click":
        Q.mouseClick(d.name, Qt.LeftButton)
        d.name.setFocus()
    else:
        Q.mouseClick(d.bb.button(W.QDialogButtonBox.Ok), Qt.LeftButton)
    _between()


def _kept(m):
    return copy.deepcopy(m.hinge_properties["H"])


def _now(d):
    """The property as the window stands (some windows give it to the model with OK only)."""
    return copy.deepcopy(d._now())


def _by_value(v):
    """The property with the number set, not typed."""
    d, m = _dpt()
    d.t_v.setValue(v)
    _between()
    d.accept()
    return _kept(m)


# ---------------------------------------------------------------------- the field Codex typed in
@gui
def test_typed_slowly_on_the_numpad(app):
    """As it was found: 0.250 there, Ctrl+A, 0 . 7 5 half a second apart, Tab, OK."""
    d, m = _dpt()
    _to(d, d.t_v)
    for c, now in zip("0.75", ("0", "0.", "0.7", "0.75")):
        _keys(d.t_v, c, NUMPAD, 500)
        assert d.t_v.text() == now
    _leave(d, d.t_v, "tab")
    assert d.t_v.text() == "0.750"
    d.accept()
    p = _kept(m)
    # DPT 1303-57 Table 7.3-1, beams controlled by flexure, (rho - rho')/rho_bal <= 0, C: between V/(bw d sqrt f'c) 0.25 (0.025, 0.05,
    # 0.2; 0.010, 0.02, 0.025) and 0.5 (0.02, 0.04, 0.2; 0.005, 0.01, 0.02); above: the latter
    assert p.table["v_index"] == 0.75 and p.points == [(0.0, 1.0), (0.02, 1.0), (0.02, 0.2), (0.04, 0.2)] and p.acceptance == (0.005, 0.01, 0.02)
    # ... and the same as by the arrows
    d, m = _dpt()
    for _k in range(10):
        Q.keyClick(d.t_v, Qt.Key_Up)
        _between()
    d.accept()
    assert _kept(m) == p


@gui
@pytest.mark.parametrize("leave", ("tab", "click", "ok"))
@pytest.mark.parametrize("mod", (NUMPAD, ROW), ids=("numpad", "row"))
@pytest.mark.parametrize("text", ("0", "0.01", "0.05", "0.25", "0.75", "1.0"))
def test_the_number_typed_is_the_number_kept(app, text, mod, leave):
    d, m = _dpt()
    _to(d, d.t_v)
    _keys(d.t_v, text, mod)
    _leave(d, d.t_v, leave)
    if leave == "ok":
        assert not d.isVisible() and d.result() == 1
    else:
        assert d.t_v.text() == f"{float(text):.3f}"
        d.accept()
    assert m.hinge_properties["H"].table["v_index"] == float(text) and _kept(m) == _by_value(float(text))


@gui
@pytest.mark.parametrize("way", ("backspace", "delete", "middle", "paste", "fast"))
def test_changed_in_other_ways(app, way):
    d, m = _dpt()
    b = d.t_v
    _to(d, b)
    e = b.lineEdit()
    if way == "backspace":  # 0.250 -> 0. -> 0.75
        Q.keyClick(b, Qt.Key_End)
        for _k in range(3):
            Q.keyClick(b, Qt.Key_Backspace)
            _between()
        _keys(b, "75", NUMPAD)
    elif way == "delete":
        Q.keyClick(b, Qt.Key_Delete)  # (all of it picked)
        _between()
        _keys(b, "0.75", NUMPAD)
    elif way == "middle":  # 0.250 -> 0.25 -> 0.75 5 -> 0.75
        e.setCursorPosition(2)
        Q.keyClick(b, Qt.Key_Delete)
        _between()
        _keys(b, "7", NUMPAD)
        Q.keyClick(b, Qt.Key_End)
        Q.keyClick(b, Qt.Key_Backspace)
        _between()
        assert b.text() == "0.75"
    elif way == "paste":
        W.QApplication.clipboard().setText("0.75")
        Q.keyClick(b, Qt.Key_V, Qt.ControlModifier)
        _between()
    else:
        Q.keyClicks(b, "0.75")
    _leave(d, b, "tab")
    assert b.text() == "0.750"
    d.accept()
    assert _kept(m) == _by_value(0.75)


@gui
def test_in_the_file_and_in_the_analysis(app, tmp_path):
    from structstudio.model import Model
    from structstudio.model.nonlinear import FrameHingeAssignment
    from structstudio.app import hinge_dialogs as HG
    from structstudio.app.document import Document
    out = []
    for typed in (True, False):
        d, m = _dpt()
        if typed:
            _to(d, d.t_v)
            _keys(d.t_v, "0.75", NUMPAD)
            _leave(d, d.t_v, "tab")
        else:
            d.t_v.setValue(0.75)
        d.accept()
        f = str(tmp_path / f"{typed}.ssj.json")
        m.to_json(f)
        m2 = Model.from_json(f)
        assert m2.hinge_properties["H"].table["v_index"] == 0.75
        d = ST._window(m2)
        assert d.t_v.text() == "0.750"
        d.reject()
        m2.frames["B0"].hinges = [FrameHingeAssignment("H", 0.0), FrameHingeAssignment("H", 1.0)]
        g = HG.GeneratedHingesDialog(m2, doc=Document(m2))
        rows = [[g.table.item(r, c).text() for c in range(g.table.columnCount())] for r in range(g.table.rowCount())]
        rows += [[g.detail.item(r, c).text() for c in range(g.detail.columnCount()) if g.detail.item(r, c)] for r in range(g.detail.rowCount())]
        out.append(rows)
        g.close()
    assert out[0] == out[1] and any("0.005" in x for x in sum(out[0], []))


# ---------------------------------------------------------------------- every number of every window of a hinge
def _fields(d):
    return [b for b in d.findChildren(W.QAbstractSpinBox) if b.isVisibleTo(d) and b.isEnabled() and not b.isReadOnly()
            and not isinstance(b.parent(), W.QAbstractItemView)]


def _other(b):
    """A number of several figures the field can hold, not the one it has."""
    dec = b.decimals() if isinstance(b, W.QDoubleSpinBox) else 0
    lo, hi, now = b.minimum(), b.maximum(), b.value()
    for v in (0.75, 0.0125, 1.25, 12.5, 3, 25, 0.5, lo + 0.37 * (hi - lo), lo + 0.61 * (hi - lo)):
        v = round(float(v), dec)
        if lo <= v <= hi and abs(v - now) > 10.0 ** -dec and v >= 0:
            return v, f"{v:.{dec}f}".rstrip("0").rstrip(".") if dec else str(int(v))
    return None, ""


def _user(m, dof="M3", mat="concrete"):
    from structstudio.app.hinge_dialogs import default_hinge
    p = default_hinge("H", "user", dof, m.units)
    p.source_info = dict(p.source_info or {}, material=mat)
    m.hinge_properties["H"] = p


def _all_fields_of(make, name):
    """Each number typed figure by figure, against the same number set: the field and the property alike."""
    from structstudio.app.hinge_dialogs import _Input
    d, m = make()
    for w in (d.marks.fields.values() if d.marks is not None else ()):
        if isinstance(w, _Input) and w.edit is not None and w.how.isVisibleTo(d) and w.how.isEnabled():
            w.how.setCurrentIndex(1)  # (typed, not each member's own)
            _between()
    seen, k = 0, 0
    while True:
        bs = _fields(d)
        if k >= len(bs):
            break
        b, k = bs[k], k + 1
        v, text = _other(b)
        if v is None:
            continue
        was = b.value()
        W.QApplication.setActiveWindow(d)
        for area in d.findChildren(W.QScrollArea):
            if area.isAncestorOf(b):
                area.ensureWidgetVisible(b)
        b.setFocus()
        b.selectAll()
        _keys(b, text, NUMPAD)
        Q.keyClick(b, Qt.Key_Tab)
        _between()
        typed = (round(b.value(), 9), _now(d))
        b.setValue(was)
        _between()
        b.setValue(v)
        _between()
        assert typed == (round(b.value(), 9), _now(d)) and typed[0] == pytest.approx(v), (name, d.marks and b.toolTip(), text)
        b.setValue(was)
        _between()
        seen += 1
    d.close()
    return seen


@gui
@pytest.mark.parametrize("mat,use,std", ST.KINDS)
def test_every_number_of_a_standard_s_window(app, mat, use, std):
    assert _all_fields_of(lambda: ST._open(mat, use, std), (mat, use, std)) >= 1


@gui
@pytest.mark.parametrize("mat,use,std", [k for k in ST.KINDS if k[2] == 0])
def test_every_input_of_the_table(app, mat, use, std):
    """V, P, ratio of bars, Lb, ...: "User Defined" and a number typed, against the same number put there."""
    from structstudio.app.hinge_dialogs import _Input
    d, m = ST._open(mat, use, std)
    W.QApplication.setActiveWindow(d)
    seen = 0
    for w in d.marks.fields.values():
        if not isinstance(w, _Input) or w.edit is None or not w.how.isVisibleTo(d) or not w.how.isEnabled():
            continue
        w.how.setCurrentIndex(w.how.findData("typed"))
        _between()
        e = w.edit
        e.setFocus()
        e.selectAll()
        _keys(e, "0.75", NUMPAD)
        assert e.text() == "0.75"
        Q.keyClick(e, Qt.Key_Tab)
        _between()
        typed = _now(d)
        assert w.value() == pytest.approx(0.75 / w.factor), w.key
        e.setText("0.5")
        e.editingFinished.emit()
        assert _now(d) != typed
        e.setText("0.75")
        e.editingFinished.emit()
        _between()
        assert _now(d) == typed, w.key
        w.how.setCurrentIndex(0)
        _between()
        seen += 1
    d.close()
    assert seen >= 2


@gui
@pytest.mark.parametrize("mat,use,std", ST.KINDS)
def test_every_cell_of_the_curve(app, mat, use, std):
    d, m = ST._open(mat, use, std)
    W.QApplication.setActiveWindow(d)
    t = d.pts if getattr(d, "pts", None) is not None and d.pts.isVisibleTo(d) else getattr(getattr(d, "shape", None), "tab", None) \
        or getattr(d, "tab", None)
    seen = 0
    for r in range(t.rowCount()):
        for c in range(t.columnCount()):
            it = t.item(r, c)
            if it is None or not it.flags() & Qt.ItemIsEditable or t.isColumnHidden(c):
                continue
            was = it.text()
            t.setCurrentCell(r, c)
            t.editItem(it)
            _between()
            e = W.QApplication.focusWidget()
            assert isinstance(e, W.QLineEdit), (r, c)
            e.selectAll()
            _keys(e, "0.0125", NUMPAD)
            assert e.text() == "0.0125"
            Q.keyClick(e, Qt.Key_Return)
            _between()
            typed = (t.item(r, c).text(), _now(d))
            t.item(r, c).setText(was)
            _between()
            t.item(r, c).setText("0.0125")
            _between()
            assert typed == (t.item(r, c).text(), _now(d)), (r, c)
            assert typed[0] == (  # (E: not before D)
                "0.025" if (mat, use, std, c) == ("concrete", "Beam", 1, 2) and t.item(r, 0).text() == "E" else "0.0125"), (r, c)
            t.item(r, c).setText(was)
            _between()
            seen += 1
    d.close()
    assert seen >= 2


@gui
@pytest.mark.parametrize("dof", ("M3", "P", "V2", "P-M2-M3", "PARS"))
def test_every_number_of_one_s_own(app, dof):
    def make():
        m = ST._mixed()
        _user(m, dof, "steel" if dof == "PARS" else "concrete")
        return ST._window(m), m
    assert _all_fields_of(make, dof) >= 2


@gui
@pytest.mark.parametrize("kind", ("Pivot", "BRB Hardening", "Degrading", "Concrete"))
def test_every_number_of_a_hysteresis(app, kind):
    def make():
        d, m = ST._open("concrete", "Beam", 1)
        d.hyst.setCurrentText(kind)
        _between()
        return d, m
    assert _all_fields_of(make, kind) >= 6


@gui
def test_force_controlled(app):
    def make():
        m = ST._mixed()
        _user(m)
        d = ST._window(m)
        d.b_brittle.setChecked(True)
        _between()
        return d, m
    assert _all_fields_of(make, "force controlled") >= 3


# ---------------------------------------------------------------------- the program's other windows
@gui
def test_no_part_of_a_window_is_a_window_of_its_own(app, as_windows):
    """The parts found shown before they were in their windows (25 Dec 2026, all menus gone through): Spring Properties, Insertion
    Point, Hinge Results, bar rows of several sizes."""
    from structstudio.app import insertion_dialog as IN, reinforcement_dialogs as RD, spring_dialogs as SP
    from structstudio.app.document import Document
    m = ST._mixed()
    doc = Document(m)
    made = [SP.SpringListDialog(doc, k) for k in SP.WHERE]
    made.append(IN.InsertionPointWidget(m, next(iter(m.frame_sections)), offsets=True))
    made.append(RD.BarRow(m, 1000.0, "mm"))
    made[-1].add_group()
    for d in made:
        d.deleteLater()
    assert as_windows.shown == []
