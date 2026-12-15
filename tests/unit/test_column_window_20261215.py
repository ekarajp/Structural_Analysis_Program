"""(2026-12-15) The column window: the bottom storey's tab on the left, "Same as" any storey of
the column, and the stack picture wide enough that no storey's line is cut off."""
import os
import sys

import pytest
from PySide6 import QtWidgets

sys.path.insert(0, os.path.dirname(__file__))
from test_rebar_qa import _stack_model  # noqa: E402


@pytest.fixture(scope="module")
def app():
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _dialog(n=4, picked=("C0", "U0", "V0", "W0")):
    from structstudio.app.document import Document
    from structstudio.app.column_rebar_dialog import ColumnRebarDialog
    doc = Document(_stack_model(n))
    return doc, ColumnRebarDialog(doc, list(picked))


def test_tabs_bottom_storey_first(app):
    _doc, d = _dialog()
    try:
        assert [d.tabs.tabText(i) for i in range(d.tabs.count())] == ["S1", "S2", "S3", "S4"]
        assert [d.tabs.tabToolTip(i) for i in range(4)] == ["Frame C0", "Frame U0", "Frame V0", "Frame W0"]
    finally:
        d.reject()


def test_same_as_any_storey(app):
    from structstudio.model.column_rebar import own_bars
    doc, d = _dialog()
    try:
        d.tab_of["C0"].bars_2.setValue(5)
        d.tab_of["C0"].bars_3.setValue(4)
        t = d.tab_of["W0"]
        menu = t.same_as.menu()
        menu.aboutToShow.emit()
        acts = {a.text(): a for a in menu.actions()}
        assert list(acts) == ["S3", "S2", "S1"]  # (the others, top first; not itself)
        acts["S1"].trigger()
        assert (d.column_value("W0").bars_2, d.column_value("W0").bars_3) == (5, 4)
        assert "W0" in d.edited
        d.accept()
        r = own_bars(doc.model.frames["W0"])
        assert (r.bars_2, r.bars_3) == (5, 4)
        assert doc.undo() and own_bars(doc.model.frames["W0"]) is None
    finally:
        d.reject()


def test_same_as_offers_no_storey_without_bars(app):
    _doc, d = _dialog(3, picked=("U0",))  # (only S2 selected: S1 and S3 shown without bars)
    try:
        t = d.tab_of["V0"]
        t.same_as.menu().aboutToShow.emit()
        acts = {a.text(): a.isEnabled() for a in t.same_as.menu().actions()}
        assert acts == {"S2": True, "S1 · no bars": False}
    finally:
        d.reject()


def test_stack_labels_are_not_cut(app):
    _doc, d = _dialog()
    try:
        long_tag = "COLUMN-TAG-WITH-A-VERY-LONG-NAME"
        d.tag.setText(long_tag)
        for t in d.tab_of.values():
            t.tie_spacing.set_model_value(0.1) if hasattr(t, "tie_spacing") else None
        d.redraw()
        d.resize(1000, 700)
        d.show()
        for _ in range(4):
            app.processEvents()
        v = d.stack_view
        fm = v.fontMetrics()
        x0 = v._labels_x()
        widest = max(fm.horizontalAdvance(t) for s in v.storeys for t, b in v.label_lines(s) if t and not b
                     for t in ([t] if ", " not in t else t.split(", ")))
        assert v.width() >= x0 + widest  # (the picture as wide as its widest line)
        assert d.stack_scroll.viewport().width() >= v.minimumWidth()  # (no part hidden sideways)
        assert d.stack_scroll.horizontalScrollBar().maximum() == 0
    finally:
        d.reject()
