"""22 Dec 2026 (Codex P2-01): every hinge window on small and scaled screens - no larger than the screen, its buttons in
sight, everything in it to be reached -, a picture in the fiber hinges, and the program's own number format."""
import pytest

pytest.importorskip("PySide6")
from PySide6 import QtCore, QtWidgets  # noqa: E402

from structstudio.app import fit  # noqa: E402
from structstudio.app import hinge_dialogs as HG  # noqa: E402
from structstudio.app.document import Document  # noqa: E402
from structstudio.design import hinge_limits as HL  # noqa: E402
from test_auto_hinge_options_20261222 import _mixed  # noqa: E402

SCREENS = [(w, h - 48, s) for w, h in ((1366, 768), (1920, 1080), (2560, 1440), (3840, 2160))
           for s in (1.0, 1.25, 1.5, 1.75, 2.0)]  # (48: the task bar)


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(scope="module")
def doc():
    m = _mixed()
    a, b, _n = HL.recommended(m, list(m.frames))
    HL.assign_recommended(m, a, b)
    for k in ("M3", "P", "V2", "P-M3", "M2-M3", "PARS", "PMM", "FPM3"):
        p = HG.default_hinge("U " + k, "user", "M3" if k in ("PMM", "FPM3") else k, m.units)
        if k in ("PMM", "FPM3"):
            p.dof, p.fiber_from_member, p.table, p.yield_from_member = k, True, {}, False
        m.hinge_properties[p.name] = p
    return Document(m)


def _windows(doc):
    P = doc.model.hinge_properties
    for n in list(P):
        d = P[n].dof
        yield n, (lambda n=n: HG.ParametricHingeDialog(doc, None, n, P)) if d in ("PARS", "PARC") else (
            lambda n=n: HG.InteractingHingeDialog(doc, None, n, P)) if P[n].is_interacting else (
            lambda n=n: HG.HingePropertiesDialog(doc, None, edit=n, props=P))
    yield "list", lambda: HG.HingeListDialog(doc)
    yield "new", lambda: HG.HingeDefaultsDialog(None, doc.model)
    yield "fibers", lambda: HG.FibersDialog(doc, None, [[0.1, 0.1, 0.01, "C28"]], "F")  # (23 Dec 2026)

    def brittle():
        d = HG.InteractingHingeDialog(doc, None, next(n for n in P if P[n].dof == "M2-M3"), P)
        d.b_brittle.setChecked(True)
        return d
    yield "force controlled", brittle
    yield "surface", lambda: HG.HingeSurfaceDialog(None, doc, next(p for p in P.values() if p.dof == "IPMM"), "C0")
    yield "user surface", lambda: HG.UserSurfaceDialog(None, [], doc.model.units)
    yield "curves", lambda: HG.CurvesViewDialog(None, [{"P": 0.0, "angle": 0.0, "points": [(0.0, 1.0), (0.02, 1.1)],
                                                        "acceptance": (0.01, 0.015, 0.02)}], "circular", ["B", "C"], "R", 0,
                                                doc.model.units)
    yield "analysis model", lambda: HG.HingeAnalysisDialog(doc)
    from structstudio.app.nl_summary_dialog import NonlinearSummaryDialog
    yield "nonlinear summary", lambda: NonlinearSummaryDialog(doc)  # (23 Dec 2026)
    yield "assign", lambda: HG.AssignHingesDialog(doc, ["C0", "C6"])
    yield "values", lambda: HG.HingeValuesDialog(None, doc, P["Concrete Beam"], ["B0"], {})


@pytest.mark.parametrize("w,h,scale", [(1366, 720, 1.0), (1366, 720, 1.25), (1366, 720, 1.5), (1366, 720, 2.0),
                                       (1920, 1032, 1.75), (3840, 2112, 2.0)])
def test_every_window_fits_and_shows_its_buttons(app, doc, monkeypatch, w, h, scale):
    room = QtCore.QRect(0, 0, int(w / scale), int(h / scale)).adjusted(16, 16, -16, -16)
    monkeypatch.setattr(fit, "available_rect", lambda _w: room)
    for name, make in _windows(doc):
        d = make()
        d.show()
        app.processEvents()
        assert d.width() <= room.width() and d.height() <= room.height(), (name, d.size(), room)
        bb = [b for b in d.findChildren(QtWidgets.QDialogButtonBox) if b.isVisible()][-1]
        r = QtCore.QRect(bb.mapTo(d, QtCore.QPoint(0, 0)), bb.size())
        assert d.rect().contains(r), (name, r, d.size())
        area = d._scroll_area
        if area is not None:
            assert area.geometry().bottom() <= r.top() + 1, name  # (nothing under the buttons)
            body = area.widget()
            last = max((x for x in body.findChildren(QtWidgets.QAbstractButton) + body.findChildren(QtWidgets.QComboBox)
                        if x.isVisibleTo(body)), key=lambda x: x.mapTo(body, QtCore.QPoint(0, 0)).y(), default=None)
            if last is not None:
                area.ensureWidgetVisible(last)
                at = last.mapTo(area.viewport(), QtCore.QPoint(0, 0))
                assert 0 <= at.y() <= area.viewport().height(), (name, last)
        elif scale == 1.0 and h > 1000:
            assert d.width() <= 960 or name in ("list",), name
        d.reject()
        d.deleteLater()


def test_a_window_that_scrolls_still_works(app, doc, monkeypatch):
    monkeypatch.setattr(fit, "available_rect", lambda _w: QtCore.QRect(0, 0, 600, 300))
    P = dict(doc.model.hinge_properties)
    d = HG.HingePropertiesDialog(doc, None, edit="U M3", props=P)
    d.show()
    app.processEvents()
    assert d._scroll_area is not None
    d.pts.item(6, 2).setText("0.021")
    d.source.setCurrentText("ASCE 41-17 (concrete)")
    app.processEvents()
    assert d.width() <= 600 and d.height() <= 300
    d.accept()
    assert P["U M3"].table["standard"].startswith("AISC 342")
    d.deleteLater()


def test_a_fiber_hinge_has_its_picture(app, doc):
    for n in ("U PMM", "U FPM3"):
        d = HG.HingePropertiesDialog(doc, None, edit=n, props=dict(doc.model.hinge_properties))
        d.show()
        app.processEvents()
        assert d.f_pic.isVisible() and d.f_pic.width() >= 330
        assert "Example" in d.f_pic.caption() and "member" in d.f_pic.caption()
        img = d.f_pic.grab().toImage()
        assert len({img.pixel(x, y) for x in range(0, img.width(), 7) for y in range(0, img.height(), 7)}) > 3
        d.reject()
        d.deleteLater()


def test_numbers_are_the_programs_on_a_thai_system(app):
    """The program sets its number format before its first window: 123.000 in Arabic digits whatever the region."""
    from structstudio.app.main import start_look
    was = QtCore.QLocale()
    try:
        QtCore.QLocale.setDefault(QtCore.QLocale("th_TH@numbers=thai"))
        start_look()
        w = QtWidgets.QDoubleSpinBox()
        w.setDecimals(3)
        w.setRange(0, 1e4)
        w.setValue(1123.0)
        assert w.text() == "1123.000"
        w.deleteLater()
    finally:
        QtCore.QLocale.setDefault(was)
