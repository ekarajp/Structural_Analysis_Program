"""(2026-12-15) A span shown in the beam window without bars says "no bars" on its tab - its
section pictures then show the concrete only, not the values its form starts from."""
import os
import sys

import pytest
from PySide6 import QtGui, QtWidgets

sys.path.insert(0, os.path.dirname(__file__))
from test_rebar_qa import _model  # noqa: E402
from test_beam_rebar import _bars, _span  # noqa: E402

from structstudio.model.beam_rebar import write_span  # noqa: E402
from structstudio.model.reinforcement import BarLayer  # noqa: E402


@pytest.fixture(scope="module")
def app():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _bar_pixels(view) -> int:
    img = view.grab().toImage().convertToFormat(QtGui.QImage.Format_RGB32)
    want = QtGui.QColor(view.color)
    n = 0
    for y in range(0, img.height(), 2):
        for x in range(0, img.width(), 2):
            c = img.pixelColor(x, y)
            if abs(c.red() - want.red()) < 12 and abs(c.green() - want.green()) < 12 and abs(c.blue() - want.blue()) < 12:
                n += 1
    return n


def test_a_span_without_bars_draws_no_bars(app):
    from structstudio.app.document import Document
    from structstudio.app.beam_rebar_dialog import BeamRebarDialog
    m = _model(xs=(0, 6, 12, 18), cols=(0, 6, 12, 18))
    write_span(m, _span(m, "B0"), _bars())
    d = BeamRebarDialog(Document(m), ["B12"])
    try:
        d.resize(1000, 760)
        d.show()
        for i in range(3):
            d.tabs.setCurrentIndex(i)
            app.processEvents()
        d.redraw()
        app.processEvents()
        k0, k6, k12 = (_span(m, f).key() for f in ("B0", "B6", "B12"))
        assert d.tabs.tabText(1).endswith("no bars")
        t6 = d.tab_of[k6]
        d.tabs.setCurrentIndex(1)
        app.processEvents()
        for zk, pn in t6.panels.items():
            assert _bar_pixels(pn.view) == 0, zk
            assert pn.view.empty and pn.view.problem == "", zk
        for key in (k0, k12):  # (its own bars; selected: given bars on OK)
            for zk, pn in d.tab_of[key].panels.items():
                assert not pn.view.empty, zk
        d.tabs.setCurrentIndex(0)
        app.processEvents()
        assert _bar_pixels(d.tab_of[k0].panels["mid"].view) > 0
        # edited here: it gets bars - and they are drawn
        t6.panels["mid"].bottom_stack.set_value([BarLayer.of((3, "DB20"))], "DB16")
        t6.panels["mid"].changed.emit()
        d.redraw()
        d.tabs.setCurrentIndex(1)
        app.processEvents()
        assert not d.tabs.tabText(1).endswith("no bars")
        assert not t6.panels["mid"].view.empty and _bar_pixels(t6.panels["mid"].view) > 0
    finally:
        d.reject()
