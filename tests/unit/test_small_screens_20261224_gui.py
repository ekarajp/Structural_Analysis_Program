"""24 Dec 2026 (Codex, SPR-UI-01): on a working area of 911 x 485 the Point Spring window, its title bar counted, was 3 points
taller than there was room for, and could not be made smaller.  Every spring window here, on working areas from 1093 x 574 down
to 640 x 312, with real title bars: whole on the screen on all four sides, its OK / Cancel always in reach, everything else
reached by scrolling, nothing cut; with long names, many rows, many warnings; by the keyboard alone; on two monitors.

Linux: a virtual screen of that size under a window manager (openbox, when it is installed).  Windows: the real screen, its
points made larger (QT_SCALE_FACTOR) until that much is left - with the title bars Windows draws."""
import json
import os
import shutil
import subprocess
import sys

import pytest

CHILD = os.environ.get("STRUCTSTUDIO_GUI_CHILD") == "1"
MONITORS = os.environ.get("STRUCTSTUDIO_MONITORS") == "1"
gui = pytest.mark.skipif(not CHILD or MONITORS, reason="runs in the child interpreter (test_on_a_working_area)")
two = pytest.mark.skipif(not CHILD or not MONITORS, reason="runs in the child interpreter (test_two_monitors)")
core = pytest.mark.skipif(CHILD, reason="parent only")

AREAS = [(1093, 574), (911, 485), (853, 480), (800, 450), (731, 363), (640, 480), (640, 312)]


def real_area():
    """(width, height) in points of the working area of the real screen (Windows)."""
    code = ("from PySide6 import QtWidgets; a = QtWidgets.QApplication([]); r = a.primaryScreen().availableGeometry(); "
            "print(r.width(), r.height())")
    env = {k: v for k, v in os.environ.items() if k not in ("QT_SCALE_FACTOR", "QT_QPA_PLATFORM")}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60).stdout.split()
    return int(out[-2]), int(out[-1])


def child(cmd, area, extra=None):
    """``cmd`` run where the working area is ``area`` points large; its CompletedProcess."""
    env = dict(os.environ, STRUCTSTUDIO_GUI_CHILD="1", STRUCTSTUDIO_AREA=f"{area[0]}x{area[1]}", **(extra or {}))
    if sys.platform == "win32":
        env.pop("QT_QPA_PLATFORM", None)
        w, h = real_area()
        env["QT_SCALE_FACTOR"] = f"{max(w / area[0], h / area[1], 1.0):.4f}"
    else:
        env.pop("QT_QPA_PLATFORM", None)
        env.pop("DISPLAY", None)
        if shutil.which("openbox"):
            cmd = ["sh", "-c", 'openbox >/dev/null 2>&1 & sleep 1; "$@"; rc=$?; kill $! ; exit $rc', "sh"] + cmd
        cmd = ["xvfb-run", "-a", "-s", f"-screen 0 {area[0]}x{area[1]}x24"] + cmd
    return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)


def _passed(proc):
    lines = [ln for ln in (proc.stdout + proc.stderr).splitlines() if "WARN|" not in ln]
    assert "passed" in proc.stdout and "failed" not in proc.stdout and "error" not in proc.stdout.lower(), "\n".join(lines[-60:])


@core
@pytest.mark.parametrize("area", AREAS, ids=lambda a: f"{a[0]}x{a[1]}")
def test_on_a_working_area(area):
    pytest.importorskip("PySide6.QtWidgets")
    if sys.platform != "win32" and not shutil.which("xvfb-run"):
        pytest.skip("needs a virtual screen (xvfb-run)")
    _passed(child([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__], area))


@core
@pytest.mark.parametrize("main, second", [(1.0, 1.5), (1.5, 1.0)])
def test_two_monitors(tmp_path, main, second):
    """Simulated (Qt's offscreen platform; Windows moves and rescales windows itself, which this does not show): a second
    monitor of another scale at the left of the first one, its coordinates negative."""
    pytest.importorskip("PySide6.QtWidgets")
    conf = tmp_path / "screens.json"
    conf.write_text(json.dumps({"synchronousWindowSystemEvents": True, "windowFrameMargins": True, "screens": [
        {"name": "main", "x": 0, "y": 0, "width": 1366, "height": 728, "logicalDpi": round(96 * main), "logicalBaseDpi": 96, "dpr": 1},
        {"name": "left", "x": -1366, "y": 0, "width": 1366, "height": 728, "logicalDpi": round(96 * second), "logicalBaseDpi": 96,
         "dpr": 1}]}))
    env = dict(os.environ, STRUCTSTUDIO_GUI_CHILD="1", STRUCTSTUDIO_MONITORS="1", QT_QPA_PLATFORM="offscreen:configfile=screens.json")
    env.pop("QT_SCALE_FACTOR", None)
    env["PYTHONPATH"] = os.pathsep.join([os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")), env.get("PYTHONPATH", "")])
    _passed(subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", os.path.abspath(__file__)], env=env,
                           cwd=tmp_path, capture_output=True, text=True, timeout=300))


# ------------------------------------------------------------------ in the child
@pytest.fixture(scope="module")
def app():
    from PySide6 import QtWidgets

    from structstudio.app import enter_guard, fit
    from structstudio.app.main import start_look
    start_look()
    a = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    fit.install_guard(a)
    enter_guard.install(a)
    return a


def settle(ms=320):
    """Until the window's frame is known and the guard has looked at it again."""
    from PySide6 import QtTest, QtWidgets
    for _ in range(4):
        QtWidgets.QApplication.processEvents()
        QtTest.QTest.qWait(ms // 4)


def room_of(d):
    return d.screen().availableGeometry()


def reach(d):
    """[(button, how)] of every push button of a window: "seen" (its whole outline inside the window and the screen), "scroll"
    (reached by scrolling) or "lost"."""
    from PySide6 import QtCore, QtWidgets
    out = []
    for b in d.findChildren(QtWidgets.QPushButton):
        if b.window() is not d or not b.isVisibleTo(d):
            continue
        r = QtCore.QRect(b.mapTo(d, QtCore.QPoint(0, 0)), b.size())
        on = QtCore.QRect(b.mapToGlobal(QtCore.QPoint(0, 0)), b.size())
        area, w, seen = None, b.parentWidget(), d.rect().contains(r) and room_of(d).contains(on)
        while w is not None and w is not d:
            if isinstance(w, QtWidgets.QAbstractScrollArea):
                area = w
                seen = seen and w.viewport().rect().contains(QtCore.QRect(b.mapTo(w.viewport(), QtCore.QPoint(0, 0)), b.size()))
            w = w.parentWidget()
        out.append((b, "seen" if seen else "scroll" if area is not None else "lost"))
    return out


def whole(d, what=""):
    """T01 and T02: the frame inside the working area on four sides; OK, Cancel and Use always seen; no button lost, none
    narrower than its words; no word-wrapped text cut."""
    from PySide6 import QtWidgets
    room, f = room_of(d), d.frameGeometry()
    assert room.contains(f), (what or d.windowTitle(), f, room)
    for b, how in reach(d):
        need = b.fontMetrics().horizontalAdvance(b.text().replace("&", ""))
        assert b.width() >= need, (what, b.text(), b.width(), need)
        assert how != "lost", (what or d.windowTitle(), b.text())
        if isinstance(b.parentWidget(), QtWidgets.QDialogButtonBox):
            assert how == "seen", (what or d.windowTitle(), b.text(), how)
    for lab in d.findChildren(QtWidgets.QLabel):
        if lab.isVisibleTo(d) and lab.window() is d and lab.wordWrap() and lab.text():
            assert lab.height() >= lab.heightForWidth(lab.width()) - 2, (what, lab.text()[:60], lab.height(), lab.heightForWidth(lab.width()))


@pytest.fixture
def doc():
    from test_springs_model import building

    from structstudio.app.document import Document
    return Document(building())


@pytest.fixture
def top(app):
    """The window everything is opened from."""
    from PySide6 import QtWidgets
    w = QtWidgets.QMainWindow()
    w.resize(400, 240)
    w.show()
    settle(80)
    yield w
    for x in app.topLevelWidgets():
        x.close()
    w.deleteLater()


def each_window(doc, top):
    """(name, window) of every spring window, made and shown one after the other: lists, forms, stiffness and link, both matrices,
    the values of every type of link direction."""
    from PySide6 import QtWidgets

    from structstudio.app import spring_dialogs as D
    from structstudio.model.nonlinear import LinkDOF
    m = doc.model

    def shown(name, d):
        d.show()
        settle()
        return name, d
    for kind in D.FORMS:
        lst = D.SpringListDialog(doc, kind, top, use=kind != "soil")
        yield shown(f"{kind} list", lst)
        for n in list(getattr(m, D.TABLES[kind])):
            dr = D.Draft(m)
            f = D.FORMS[kind](lst, kind, dr, dr.tables[kind][n], D.ONE[kind], [])
            yield shown(f"{kind} {n}", f)
            if hasattr(f, "by_link"):
                f.by_link.toggle() if not f.by_link.isChecked() else f.by_values.toggle()
                settle(120)
                yield f"{kind} {n}, the other way", f
            f.close()
        lst.close()
    M = [[1234567.89 if i == j else 12345.678 for j in range(6)] for i in range(6)]
    for damping in (False, True):
        yield shown(f"matrix {damping}", D.MatrixDialog(top, M, range(6), m.units, damping))
    for t in ("MultiLinearElastic", "MultiLinear"):
        yield shown(t, D.CurveDialog(top, LinkDOF("U1", t, points=[(0.01 * k, 10.0 * k) for k in range(1, 40)]), m.units))
    dr = D.Draft(m)
    s = D.SoilSpringDialog(top, dr, {"side_1": 4.0, "side_2": 3.0, "base": -1.0})
    yield shown("From Soil Profile", s)
    s.fields["period"].setText("0.8")
    s.strips.setChecked(True)
    settle(160)
    yield "From Soil Profile, everything", s
    s.close()
    f = D.LinkForm(top, "link", dr, dr.tables["link"]["LK2"], "Link Property", [])
    f.show()
    got = []

    def run(dlg, *_a):
        dlg.show()
        settle()
        got.append(dlg)
        return 0
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(QtWidgets.QDialog, "exec", run)
        for t in ("Gap", "Hook", "Wen", "Damper", "ElasticPP"):
            f.on[0].setChecked(True)
            f.type[0].setCurrentIndex(f.type[0].findData(t))
            f.more[0].click()
            yield t, got[-1]
            got[-1].close()


@gui
def test_the_working_area_is_the_one_asked_for(app):
    w, h = (int(v) for v in os.environ["STRUCTSTUDIO_AREA"].split("x"))
    r = app.primaryScreen().availableGeometry()
    assert r.width() <= w + 2 or r.height() <= h + 2, r


@gui
def test_t04_every_spring_window_is_whole(app, doc, top):
    names = []
    for name, d in each_window(doc, top):
        whole(d, name)
        names.append(name)
        if not hasattr(d, "by_link") and not hasattr(d, "strips") or name.endswith("way"):
            d.close()
    for word in ("point list", "point PS1", "frame LS1, the other way", "area AS1, the other way", "link LK2", "soil SP1",
                 "From Soil Profile, everything", "matrix False", "matrix True", "MultiLinear", "MultiLinearElastic", "Gap", "Hook", "Wen", "Damper", "ElasticPP"):
        assert word in names, names


@gui
def test_t04_the_window_on_a_corner_and_beyond_it(app, doc, top):
    """Opened from a window in the corner, moved half off the screen and grown there."""
    from structstudio.app import spring_dialogs as D
    r = room_of(top)
    for x, y in ((r.left() - 200, r.top()), (r.right() - 60, r.bottom() - 60), (r.left(), r.bottom() - 40)):
        top.move(x, y)
        settle(80)
        dr = D.Draft(doc.model)
        f = D.PointSpringForm(top, "point", dr, dr.tables["point"]["PS1"], "Point Spring", [])
        f.show()
        settle()
        whole(f, (x, y))
        f.close()


@gui
def test_t05_long_names_many_rows_many_words(app, doc, top):
    from structstudio.app import spring_dialogs as D
    from structstudio.model.springs import SoilLayer, SpringLink
    m = doc.model
    long = "ฐานรากเสาเข็มเจาะขนาดหกสิบเซนติเมตรโซนอาคารจอดรถ and a long name in English too " * 2
    lk = m.link_properties["LK1"]
    lk.name = long
    m.link_properties[long] = lk
    p = m.point_spring_properties["PS1"]
    p.links = [SpringLink("LK2" if k % 2 else long, "+Z", 1.123456789 * k) for k in range(40)]
    p.stiffness, p.rotational = (1.23456789e-7, 9.87654321e14, 0.1 + 0.2), (1e9 / 3, 0.0, 5e-9)
    m.soil_profiles["SP1"].layers = [SoilLayer(f"ชั้นดินที่ {k}", -1.5 * k, 16.0 + k / 7, shear_modulus=1e4 / 3) for k in range(40)]
    for cls, kind, n in ((D.PointSpringForm, "point", "PS1"), (D.SoilForm, "soil", "SP1"), (D.LineSpringForm, "frame", "LS1")):
        dr = D.Draft(m)
        f = cls(top, kind, dr, dr.tables[kind][n], D.ONE[kind], [])
        f.show()
        settle()
        f.name.setText(long)
        settle(80)
        whole(f, n)
        f.message.setText("<br>".join(f"Warning {k}: this property holds a movement one way only and is used by a linear case"
                                      for k in range(30)))
        f.said.refit()
        settle(120)
        whole(f, n + " with 30 warnings")
        assert f.said.isVisible() and f.said.verticalScrollBar().maximum() > 0  # (they scroll, the window does not grow)
        f.close()
    dr = D.Draft(m)
    f = D.PointSpringForm(top, "point", dr, dr.tables["point"]["PS1"], "x", [])
    assert (f.k[0].text(), f.k[2].text(), f.k[4].text()) == ("1.2345679e-07", "9.8765432e+14", "0.3")  # (as they are written)
    lst = D.SpringListDialog(doc, "link", top, use=True)
    lst.show()
    settle()
    whole(lst, "list with a long name")


@gui
def test_t05_switching_stiffness_and_link_again_and_again(app, doc, top):
    from structstudio.app import spring_dialogs as D
    dr = D.Draft(doc.model)
    f = D.LineSpringForm(top, "frame", dr, dr.tables["frame"]["LS1"], "Line Spring", [])
    f.show()
    settle()
    for k in range(6):
        (f.by_link if k % 2 == 0 else f.by_values).setChecked(True)
        settle(60)
        whole(f, k)
    assert f.result_property().stiffness == (50.0, 9000.0, 60.0)


@gui
def test_t06_the_keyboard_alone(app, doc, top):
    """Tab and Shift+Tab: every stop is in sight, both ways round; Enter keeps the window; Esc leaves the model as it was."""
    from PySide6 import QtCore, QtTest, QtWidgets

    from structstudio.app import spring_dialogs as D
    from structstudio.model.base import to_dict
    was = to_dict(doc.model.link_properties)
    dr = D.Draft(doc.model)
    f = D.LinkForm(top, "link", dr, dr.tables["link"]["LK2"], "Link Property", [])
    f.show()
    f.activateWindow()
    settle()
    f.name.setFocus()

    def visible(w):
        up = w.parentWidget()
        while up is not None and up is not f:
            if isinstance(up, QtWidgets.QScrollArea):
                at = QtCore.QRect(w.mapTo(up.viewport(), QtCore.QPoint(0, 0)), w.size())
                if not up.viewport().rect().adjusted(-1, -1, 1, 1).contains(at):
                    return False
            up = up.parentWidget()
        return True
    ways = []
    for key in (QtCore.Qt.Key_Tab, QtCore.Qt.Key_Backtab):
        seen = []
        for _ in range(60):
            QtTest.QTest.keyClick(app.focusWidget() or f, key)
            settle(8)
            w = app.focusWidget()
            if w is None or w in seen:
                break
            assert visible(w), (w.accessibleName() or getattr(w, "text", str)())
            seen.append(w)
        ways.append(seen)
    assert len(ways[0]) >= 12 and set(ways[0]) == set(ways[1])  # (the same stops, forwards and backwards)
    f.kn[1].setFocus()
    f.kn[1].setText("5")
    QtTest.QTest.keyClick(f.kn[1], QtCore.Qt.Key_Return)
    settle(60)
    assert f.isVisible() and f.result() != QtWidgets.QDialog.Accepted
    QtTest.QTest.keyClick(f.kn[1], QtCore.Qt.Key_Escape)
    settle(60)
    assert not f.isVisible() and to_dict(doc.model.link_properties) == was


@gui
def test_t06_a_wrong_value_is_shown(app, doc, top):
    """OK with a field that cannot be read, scrolled out of sight: the field comes back in sight, with the keyboard; the line
    that says what is wrong is seen."""
    from PySide6 import QtCore, QtWidgets

    from structstudio.app import spring_dialogs as D
    dr = D.Draft(doc.model)
    f = D.LinkForm(top, "link", dr, dr.tables["link"]["LK1"], "Link Property", [])
    f.show()
    f.activateWindow()
    settle()
    f.kn[0].setText("abc")
    if f._scroll_area is not None:
        f._scroll_area.verticalScrollBar().setValue(f._scroll_area.verticalScrollBar().maximum())
    f.ref_area.setFocus()
    f.accept()
    settle(120)
    assert f.isVisible() and app.focusWidget() is f.kn[0] and f.kn[0].selectedText() == "abc"
    at = QtCore.QRect(f.kn[0].mapTo(f, QtCore.QPoint(0, 0)), f.kn[0].size())
    assert f.rect().contains(at) and "abc" in f.message.text()
    if f._scroll_area is not None:
        assert f._scroll_area.viewport().rect().contains(
            QtCore.QRect(f.kn[0].mapTo(f._scroll_area.viewport(), QtCore.QPoint(0, 0)), f.kn[0].size()))
    assert f.rect().contains(QtCore.QRect(f.said.mapTo(f, QtCore.QPoint(0, 0)), f.said.size())) and f.said.height() > 8
    ok = f.findChild(QtWidgets.QDialogButtonBox).button(QtWidgets.QDialogButtonBox.Ok)
    assert dict(reach(f))[ok] == "seen"


@gui
def test_the_soil_window_scrolls_up_and_down_only(app, doc, top):
    """25 Dec 2026 (Codex 4.1): at 640 x 480 From Soil Profile scrolled sideways by 8 points too, the width its own vertical bar had
    taken.  With each thing that makes it longer or shorter: no scrolling sideways, every field and its unit whole, OK / Cancel seen."""
    from PySide6 import QtWidgets

    from structstudio.app import spring_dialogs as D
    s = D.SoilSpringDialog(top, D.Draft(doc.model), {"side_1": 4.0, "side_2": 3.0, "base": -1.0})
    s.show()
    settle()
    steps = [lambda: None, lambda: s.strips.setChecked(True), lambda: s.fields["period"].setText("0.8"),
             lambda: s.fields["side_1"].setText("abc"), lambda: s.fields["side_1"].setText("4"),
             lambda: s.fields["embed"].setText("0.5"), lambda: s.strips.setChecked(False), lambda: s.strips.setChecked(True)]
    for i, step in enumerate(steps):
        step()
        settle()
        whole(s, f"step {i}")
        area = getattr(s, "_scroll_area", None)
        if area is not None:
            assert area.horizontalScrollBar().maximum() == 0, (i, s.width(), area.widget().minimumSizeHint().width())
        for x in (*s.fields.values(), s.re, s.profile, *s.findChildren(QtWidgets.QLabel)):
            if x.isVisibleTo(s) and x.window() is s and not (isinstance(x, QtWidgets.QLabel) and x.wordWrap()):
                need = x.sizeHint().width() if isinstance(x, QtWidgets.QLabel) else 60
                assert x.width() >= need, (i, getattr(x, "text", lambda: "")(), x.width(), need)
                assert x.mapTo(s, x.rect().topRight()).x() < s.width()
    s.close()


@gui
def test_t02_assign_windows(app, doc, top, tmp_path):
    """Assign > ... Springs on the small screen: whole, Apply / OK / Cancel and Define... in reach, whatever is chosen."""
    from PySide6 import QtCore, QtWidgets

    from structstudio.app.mainwindow import MainWindow
    w = MainWindow(doc, QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.IniFormat))
    w.show()
    settle()
    try:
        for cmd, sel in (("assign.point_springs", ([], [], ["G"])), ("assign.line_springs", (["GB"], [])),
                         ("assign.area_springs", ([], ["MAT"]))):
            w.state.set_selection(*sel)
            w.menu_actions[cmd].trigger()
            settle()
            d = w.assign_window
            combo = w.assign_panel._form._widgets["prop"]
            assert not combo.isEditable()
            for cls in (QtWidgets.QLineEdit, QtWidgets.QAbstractSpinBox):
                assert not [e for e in w.assign_panel._form.findChildren(cls) if e.isVisible()]  # (nothing to type)
            for k in range(combo.count()):
                combo.setCurrentIndex(k)
                settle(60)
                assert room_of(d).contains(d.frameGeometry()), (cmd, combo.currentText(), d.frameGeometry(), room_of(d))
                how = {b.text(): h for b, h in reach(d)}
                assert how["Apply"] == how["OK"] == how["Cancel"] == "seen" and how["Define..."] != "lost", how
            w.state.set_tool("select")
    finally:
        w.doc.dirty = False
        w.close()


@gui
def test_t07_the_screen_becomes_smaller_while_a_window_is_open(app, doc, top, monkeypatch):
    """Another resolution or scale: the open window is made to fit; larger again, it no longer scrolls."""
    from PySide6 import QtCore

    from structstudio.app import fit
    from structstudio.app import spring_dialogs as D
    dr = D.Draft(doc.model)
    f = D.LinkForm(top, "link", dr, dr.tables["link"]["LK1"], "Link Property", [])
    f.show()
    settle()
    small = QtCore.QRect(20, 10, 520, 260)
    monkeypatch.setattr(fit, "available_rect", lambda _w: small)
    fit.install_guard(app).screens_changed()
    settle()
    assert small.contains(f.frameGeometry()), f.frameGeometry()
    ok = [b for b, h in reach(f) if b.text().replace("&", "") == "OK" and h == "seen"]
    assert ok and f._scroll_area.verticalScrollBar().maximum() > 0
    monkeypatch.undo()
    if room_of(f).height() >= 574:
        fit.install_guard(app).screens_changed()
        settle()
        assert f._scroll_area.verticalScrollBar().maximum() == f._scroll_area.horizontalScrollBar().maximum() == 0


@gui
def test_the_moved_values_window(app, top):
    from test_springs_model import old_file_model

    from structstudio.app import spring_dialogs as D
    from structstudio.model.springs import own_values_to_properties
    m = old_file_model()
    m.points["T1"].springs, m.points["T1"].local_axes = (1.0, 2.0, 3.0), (10.0, 0.0, 0.0)
    rows = own_values_to_properties(m)["rows"]
    d = D.MovedValuesDialog(rows, m.units, top)
    d.show()
    settle()
    whole(d)
    text = [[d.table.item(r, c).text() for c in range(5)] for r in range(d.table.rowCount())]
    assert ["PS1", "3 joints", "B0, B1, B2", "KX 100, KY 200, KZ 0 kN/m\nKRX 0, KRY 0, KRZ 0 kN·m/rad", ""] in text
    left = next(t for t in text if t[0] == "Not moved")
    assert left[2] == "T1" and "turned axes" in left[4] and d.head.text() == "3 properties made, 5 objects moved, 1 left as they were"


# ------------------------------------------------------------------ two monitors (simulated)
def monitor(app, name):
    """(asked for each time: Qt may give a screen another object)"""
    return next(s for s in app.screens() if s.name() == name)


@two
def test_t07_a_window_opens_on_the_monitor_of_its_parent(app, doc):
    from PySide6 import QtWidgets

    from structstudio.app import spring_dialogs as D
    assert monitor(app, "left").geometry().x() < 0
    assert monitor(app, "left").devicePixelRatio() != monitor(app, "main").devicePixelRatio()
    for screen, other in (("left", "main"), ("main", "left")):
        top = QtWidgets.QMainWindow()
        top.setGeometry(monitor(app, screen).availableGeometry().adjusted(100, 100, -300, -200))
        top.show()
        settle(80)
        assert top.screen().name() == screen
        dr = D.Draft(doc.model)
        f = D.LinkForm(top, "link", dr, dr.tables["link"]["LK1"], "Link Property", [])
        f.show()
        settle()
        assert f.screen().name() == screen
        whole(f, screen)
        f.move(monitor(app, other).availableGeometry().topLeft())
        settle()
        assert f.screen().name() == other
        whole(f, f"moved to {other}")
        f.close()
        top.close()


@two
def test_t07_a_window_left_on_a_monitor_that_is_gone(app, doc):
    """Moved to the second monitor and closed; the program is on the first one: it opens there.  Then a place on no monitor at
    all (the second one taken away)."""
    from PySide6 import QtCore, QtWidgets

    from structstudio.app import fit
    from structstudio.app import spring_dialogs as D
    top = QtWidgets.QMainWindow()
    top.setGeometry(monitor(app, "main").availableGeometry().adjusted(60, 60, -200, -160))
    top.show()
    settle(80)

    def opened():
        d = D.SpringListDialog(doc, "area", top)
        d.show()
        settle()
        return d
    a = opened()
    a.move(monitor(app, "left").availableGeometry().center() - QtCore.QPoint(300, 150))
    settle()
    assert a.screen().name() == "left"
    a.close()
    guard = fit.install_guard(app)
    assert any(r.x() < 0 for r in guard._left.values())  # (it was remembered there)
    b = opened()
    assert b.screen().name() == "main"
    whole(b)
    b.close()
    for k in list(guard._left):
        guard._left[k] = QtCore.QRect(9000, 9000, 500, 300)
    c = opened()
    assert c.screen().name() == "main" and c.width() >= 500
    whole(c)
    c.close()
    top.close()
