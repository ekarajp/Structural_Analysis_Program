"""Design > Deck / Precast Floor Check: every span of every panel of the deck / precast floors -
the superimposed service load against the allowable load of the product's table."""
from __future__ import annotations

from PySide6 import QtGui, QtWidgets

from ..display_units import DisplayUnits
from ..design import deck_check as D

COLUMNS = ("Floor", "Section", "Panel", "Span", "Spans", "Superimposed", "Allowable", "Ratio", "Result", "Note")


def check_rows(model):
    """(rows of text, summary) for the window and the tests."""
    du = DisplayUnits.of(model)
    cf, lf = du.factor("coordinates"), du.factor("area_load")
    out, worst = [], {}
    for c in D.deck_checks(model):
        notes = []
        if c.shore:
            notes.append("shore at mid-span while poured")
        if c.cut:
            notes.append("cut panel")
        if c.how:
            notes.append(c.how)
        out.append([c.area, c.section, str(c.panel + 1), f"{c.span * cf:.3f}", str(c.n_spans or "-"),
                    f"{c.load * lf:.3f}", "-" if c.allowable is None else f"{c.allowable * lf:.3f}",
                    "-" if c.ratio is None else f"{c.ratio:.3f}", c.status, "; ".join(notes)])
        w = worst.get(c.area)
        if c.status in ("NG", "No capacity", "No support") or w is None:
            worst[c.area] = c.status if w in (None, "OK", "Cantilever") else w
    n_ng = sum(1 for r in out if r[8] == "NG")
    n_none = sum(1 for r in out if r[8] in ("No capacity", "No support"))
    summary = (f"{len(worst)} floor(s), {len(out)} span(s): {n_ng} over the allowable load, {n_none} without a "
               f"capacity or a support.  Loads: {du.label('area_load')}, spans: {du.label('coordinates')}.")
    return out, summary


class DeckCheckDialog(QtWidgets.QDialog):
    def __init__(self, model, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Deck / Precast Floor Check")
        self.resize(1000, 520)
        rows, summary = check_rows(model)
        v = QtWidgets.QVBoxLayout(self)
        head = QtWidgets.QLabel(summary)
        head.setWordWrap(True)
        v.addWidget(head)
        self.only_ng = QtWidgets.QCheckBox("Only spans that fail or have no capacity")
        v.addWidget(self.only_ng)
        self.table = QtWidgets.QTableWidget(len(rows), len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        for r, row in enumerate(rows):
            for k, text in enumerate(row):
                it = QtWidgets.QTableWidgetItem(text)
                if k == 8 and text != "OK":
                    it.setForeground(QtGui.QColor(200, 30, 30) if text == "NG" else QtGui.QColor(170, 110, 0))
                self.table.setItem(r, k, it)
        self.table.resizeColumnsToContents()
        v.addWidget(self.table, 1)
        note = QtWidgets.QLabel(
            "Superimposed: the gravity area loads of the Dead, Super Dead, Live, Roof Live and Snow patterns on the "
            "floor, unfactored, all at once (the product's self weight and its concrete are not in it). Allowable: "
            "the product table at the next tabulated span not shorter than the span (no interpolation), for the "
            "construction and the number of continuous spans of the deck. A preliminary check: the catalog's "
            "own conditions (supports, bearing, concrete, fire rating) and the manufacturer's design govern.")
        note.setWordWrap(True)
        v.addWidget(note)
        self.only_ng.toggled.connect(self._filter)
        if not rows:
            head.setText("No floor has a deck / precast section (Define > Deck / Precast Sections, then "
                         "Assign > Slab > Deck / Precast Section).")
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

    def _filter(self, on):
        for r in range(self.table.rowCount()):
            st = self.table.item(r, 8).text()
            self.table.setRowHidden(r, bool(on) and st in ("OK", "Cantilever"))
