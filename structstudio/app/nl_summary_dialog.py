"""Display > Nonlinear Case Summary (23 Dec 2026, Codex P1-01, P1-02, P3-03)."""
from __future__ import annotations

from typing import List

from PySide6 import QtGui, QtWidgets

from ..results.nonlinear_summary import nonlinear_cases, series, summary
from .fit import FitsScreen
from .hinge_dialogs import _du, _export, _num

TIPS = {
    "Kind": "Physical: the structure came to its end. Numerical: no balance was found - the structure may have more in it",
    "States kept": "The steps asked for and the sub-steps between them, each a state of balance",
    "Unbalance at the end": "What is not in balance, over the forces in the structure; when stopped early: of the step that failed",
    "Error, of the largest": "Kinetic + strain and hysteretic + damping - input, over the largest of them",
    "Steps halved for a hinge's change": "A hinge that breaks, or damping that goes with its stiffness: the step taken in halves",
    "Forces out of balance, of the largest": "What the vectors chosen cannot carry, over the largest force: more modes make it less",
    "- without mass (static)": "One at least for each hinge deformation without mass of its own",
}
ENDS = {": time": "When it was so largest",
        ": of the steps kept": "The largest a series exported shows: the peak itself may lie between two of its steps",
        "with the damping": "The structure and the damping at the same time: minus the inertia force"}


class NonlinearSummaryDialog(FitsScreen, QtWidgets.QDialog):
    """What a nonlinear case was asked for, what it came to and why, its energy, damping and FNA vectors."""

    def __init__(self, doc, parent=None, case: str = ""):
        super().__init__(parent)
        self.doc = doc
        self.setWindowTitle("Nonlinear Case Summary")
        self.resize(620, 640)
        v = QtWidgets.QVBoxLayout(self)
        row = QtWidgets.QHBoxLayout()
        self.case = QtWidgets.QComboBox()
        self.case.addItems(nonlinear_cases(doc.results) if doc.results is not None else [])
        row.addWidget(QtWidgets.QLabel("Case"))
        row.addWidget(self.case, 1)
        v.addLayout(row)
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setColumnCount(3)
        self.tree.setHeaderLabels(["", "Value", "Unit"])
        self.tree.setRootIsDecorated(False)
        self.tree.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.tree.setWordWrap(True)
        v.addWidget(self.tree, 1)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        self.export_btn = bb.addButton("Export...", QtWidgets.QDialogButtonBox.ActionRole)
        self.export_btn.setAutoDefault(False)
        self.export_btn.clicked.connect(self.export)
        self.series_btn = bb.addButton("Export Time Series...", QtWidgets.QDialogButtonBox.ActionRole)
        self.series_btn.setAutoDefault(False)
        self.series_btn.setToolTip("Each step kept: ground, base force in its parts, energies (summed over every sub-step), the highest joint")
        self.series_btn.clicked.connect(self.export_series)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        self.rows: List[tuple] = []
        self.case.currentTextChanged.connect(self._show)
        if case:
            self.case.setCurrentText(case)
        self._show()

    def _units(self) -> dict:
        """{the model's unit: (factor, the display unit)}."""
        du, u = _du(), self.doc.model.units
        if du is None:
            return {}
        f, k = du.factor("force"), du.factor("coordinates")
        fu, lu = du.label("force"), du.label("coordinates")
        return {u.force: (f, fu), u.length: (k, lu), f"{u.force} {u.length}": (f * k, f"{fu} {lu}"),
                f"{u.length}/s": (k, f"{lu}/s"), f"{u.length}/s2": (k, f"{lu}/s2")}

    def _shown(self) -> List[tuple]:
        """The rows in the display units."""
        by = self._units()
        return [(g, n, x * by[w][0], by[w][1]) if w in by and isinstance(x, (int, float)) else (g, n, x, w) for g, n, x, w in self.rows]

    def _show(self, *_):
        name = self.case.currentText()
        self.rows = summary(self.doc.results, name) if name else []
        self.export_btn.setEnabled(bool(self.rows))
        self.series_btn.setVisible(bool(name) and self.doc.results.cases[name].history.get("kind") == "TimeHistory")
        t = self.tree
        t.clear()
        if not name:
            t.addTopLevelItem(QtWidgets.QTreeWidgetItem(["No nonlinear case has results"]))
            return
        groups = {}
        for g, n, x, u in self._shown():
            if g not in groups:
                groups[g] = QtWidgets.QTreeWidgetItem([g])
                f = groups[g].font(0)
                f.setBold(True)
                groups[g].setFont(0, f)
                t.addTopLevelItem(groups[g])
            it = QtWidgets.QTreeWidgetItem([n, x if isinstance(x, str) else _num(x, ".6g"), u])
            it.setToolTip(0, TIPS.get(n) or next((t for k, t in ENDS.items() if n.endswith(k)), ""))
            it.setToolTip(1, it.text(1))
            if n in ("Result", "Kind", "Because") and self.rows[0][2] != "Complete":
                it.setForeground(1, QtGui.QColor(200, 40, 40))
            if n == "Strength: lost" or n == "Strength: exceeded, carries":
                it.setForeground(1, QtGui.QColor(200, 40, 40))
            groups[g].addChild(it)
        t.expandAll()
        t.resizeColumnToContents(0)
        t.setColumnWidth(1, max(200, self.width() - t.columnWidth(0) - 130))

    def export_list(self) -> List[dict]:
        return [{"Case": self.case.currentText(), "Group": g, "Item": n, "Value": x, "Unit": u} for g, n, x, u in self._shown()]

    def series_list(self) -> List[dict]:
        by, cols = self._units(), []
        for n, u, x in series(self.doc.results, self.case.currentText()):
            k, w = by.get(u, (1.0, u))
            cols.append((f"{n} ({w})", [float(v) * k for v in x]))
        return [dict(zip([c for c, _x in cols], row)) for row in zip(*(x for _c, x in cols))]

    def export_series(self):
        rows = self.series_list()
        path = rows and QtWidgets.QFileDialog.getSaveFileName(self, "Export time series", "nonlinear_series.csv", "CSV (*.csv);;Excel (*.xlsx)")[0]
        return _export(self, path, rows, "Nonlinear Time Series", self.case.currentText()) if path else None

    def export(self):
        path, _f = QtWidgets.QFileDialog.getSaveFileName(self, "Export case summary", "nonlinear_case.csv", "CSV (*.csv);;Excel (*.xlsx)")
        return _export(self, path, self.export_list(), "Nonlinear Case Summary", self.case.currentText()) if path else None
