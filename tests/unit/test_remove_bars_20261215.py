"""(2026-12-15) Remove Bars in the beam and column windows: the span / storey is given no bars on
OK (to be designed); Restore Bars takes it back; a change after Remove gives it bars again."""
import os
import sys

import pytest
from PySide6 import QtWidgets

sys.path.insert(0, os.path.dirname(__file__))
from test_rebar_qa import _model, _stack_model  # noqa: E402
from test_beam_rebar import _bars, _span  # noqa: E402

from structstudio.model.beam_rebar import read_span, write_span  # noqa: E402
from structstudio.model.column_rebar import own_bars  # noqa: E402


@pytest.fixture(scope="module")
def app():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _beam_doc():
    from structstudio.app.document import Document
    m = _model(xs=(0, 6, 12), cols=(0, 6, 12))
    write_span(m, _span(m, "B0"), _bars())
    write_span(m, _span(m, "B6"), _bars())
    return Document(m)


def test_beam_remove_bars(app):
    from structstudio.app.beam_rebar_dialog import BeamRebarDialog
    doc = _beam_doc()
    d = BeamRebarDialog(doc, ["B0", "B6"])
    t6 = d._tab(_span(doc.model, "B6"))
    t6.remove_btn.click()
    d.redraw()
    assert d.tabs.tabText(1).endswith("no bars") and t6.remove_btn.text() == "Restore Bars"
    assert all(pn.view.empty for pn in t6.panels.values())
    d.accept()
    assert read_span(doc.model, _span(doc.model, "B6")) is None
    assert read_span(doc.model, _span(doc.model, "B0")) is not None
    assert doc.undo() and read_span(doc.model, _span(doc.model, "B6")) is not None


def test_beam_restore_and_change_after_remove(app):
    from structstudio.app.beam_rebar_dialog import BeamRebarDialog
    from structstudio.model.reinforcement import BarLayer
    doc = _beam_doc()
    d = BeamRebarDialog(doc, ["B0", "B6"])
    t6 = d._tab(_span(doc.model, "B6"))
    t6.remove_btn.click()
    t6.remove_btn.click()  # (Restore)
    assert d.gets_bars(t6.span.key()) and t6.remove_btn.text() == "Remove Bars"
    t6.remove_btn.click()
    t6.panels["mid"].bottom_stack.set_value([BarLayer.of((3, "DB20"))], "DB16")
    t6.panels["mid"].changed.emit()
    t6.panels["mid"].spacing.setValue(t6.panels["mid"].spacing.value() + 1)  # (a change of a field)
    assert d.gets_bars(t6.span.key()) and t6.remove_btn.text() == "Remove Bars"
    d.accept()
    assert read_span(doc.model, _span(doc.model, "B6")) is not None


def test_column_remove_bars(app):
    from structstudio.app.document import Document
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    doc = Document(_stack_model(3))
    d = ColumnRebarDialog(doc, ["C0", "U0", "V0"])
    d.accept()
    assert all(own_bars(doc.model.frames[n]) is not None for n in ("C0", "U0", "V0"))
    d = ColumnRebarDialog(doc, ["U0"])
    t = d.tab_of["U0"]
    t.remove_btn.click()
    assert d.tabs.tabText(1).endswith("no bars") and t.remove_btn.text() == "Restore Bars"
    d.accept()
    assert own_bars(doc.model.frames["U0"]) is None
    assert own_bars(doc.model.frames["C0"]) is not None and own_bars(doc.model.frames["V0"]) is not None
    assert doc.undo() and own_bars(doc.model.frames["U0"]) is not None
    # a change after Remove: bars again
    d = ColumnRebarDialog(doc, ["U0"])
    t = d.tab_of["U0"]
    t.remove_btn.click()
    t.bars_2.setValue(4)
    assert d.gets_bars("U0")
    d.accept()
    assert own_bars(doc.model.frames["U0"]).bars_2 == 4
