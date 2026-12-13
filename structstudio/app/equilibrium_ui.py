"""Analyze > Equilibrium Check: the page of results/equilibrium.py (2026-12-12, P-E)."""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from ..results import equilibrium as eq


def _num(v: float) -> str:
    return f"{v:.6g}" if abs(v) >= 1e-12 else "0"


def _table(headers, rows, bold_last: int = 0) -> QtWidgets.QTableWidget:
    t = QtWidgets.QTableWidget(len(rows), len(headers))
    t.setHorizontalHeaderLabels(list(headers))
    t.verticalHeader().hide()
    t.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
    t.setTabKeyNavigation(False)  # (read only: Tab goes on to the next field, the arrows move in it)
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            it = QtWidgets.QTableWidgetItem(v if isinstance(v, str) else _num(float(v)))
            if not isinstance(v, str):
                it.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            if i >= len(rows) - bold_last:
                f = it.font()
                f.setBold(True)
                it.setFont(f)
            t.setItem(i, j, it)
    t.resizeColumnsToContents()
    t.horizontalHeader().setStretchLastSection(True)
    return t


class EquilibriumDialog(QtWidgets.QDialog):
    """Loads against reactions per case, the mass by source, and the load panels."""

    def __init__(self, results, parent=None):
        super().__init__(parent)
        self.results = results
        self.setWindowTitle("Equilibrium Check")
        lay = QtWidgets.QVBoxLayout(self)
        self.tabs = QtWidgets.QTabWidget()
        lay.addWidget(self.tabs, 1)
        # ---- forces and moments
        page = QtWidgets.QWidget()
        pl = QtWidgets.QVBoxLayout(page)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Case"))
        self.case = QtWidgets.QComboBox()
        self.case.addItems(list(results.case_names) + list(results.model.load_combinations))
        top.addWidget(self.case, 1)
        pl.addLayout(top)
        self.head = QtWidgets.QLabel()
        self.head.setStyleSheet("color: gray")
        pl.addWidget(self.head)
        self.holder = QtWidgets.QVBoxLayout()
        pl.addLayout(self.holder, 1)
        self.verdict = QtWidgets.QLabel()
        self.verdict.setWordWrap(True)
        pl.addWidget(self.verdict)
        self.tabs.addTab(page, "Forces")
        # ---- mass
        self.tabs.addTab(self._mass_page(), "Mass")
        panels = eq.panel_rows(results)
        if panels:
            self.tabs.addTab(self._panel_page(panels), "Load panels")
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.case.currentTextChanged.connect(self.show_case)
        self.table = None
        self.show_case(self.case.currentText())
        self.resize(760, 420)

    def show_case(self, case: str):
        if self.table is not None:
            self.holder.removeWidget(self.table)
            self.table.deleteLater()
            self.table = None
        if not case:
            return
        e = eq.equilibrium(self.results, case)
        self.last = e
        self.head.setText(f"Global axes. Forces {e['force_unit']}; moments {e['moment_unit']} about (0, 0, 0).")
        if not e["checked"]:
            self.table = _table(("Item",), [("Not checked",)])
            self.verdict.setText(f"Not checked - {e['reason']}.")
            self.verdict.setStyleSheet("")
        else:
            lf, lm = e["limit"]
            rows = [(lab, *vals) for lab, vals in e["rows"]] + [("Limit", lf, lf, lf, lm, lm, lm)]
            self.table = _table(("Item",) + eq.COMPONENTS, rows, bold_last=2)
            text = "In equilibrium." if e["ok"] else "Not in equilibrium: Difference is above Limit."
            self.verdict.setText(" ".join([text] + e["notes"]))
            self.verdict.setStyleSheet("" if e["ok"] else "color: #c0392b; font-weight: 600")
        self.holder.addWidget(self.table)

    def _mass_page(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        pl = QtWidgets.QVBoxLayout(page)
        try:
            ms = eq.mass_sources(self.results)
        except Exception as exc:  # (a page of checks never stops the window)
            pl.addWidget(QtWidgets.QLabel(f"Not available: {exc}"))
            self.mass = None
            return page
        self.mass = ms
        on = ", ".join(k for k, v in ms["switches"].items() if v) or "none"
        head = QtWidgets.QLabel(f"Translational mass, {ms['unit']}, global X / Y / Z. Mass source: {on}.")
        head.setStyleSheet("color: gray")
        head.setWordWrap(True)
        pl.addWidget(head)
        rows = [(r["Source"], r["From"], r["X"], r["Y"], r["Z"]) for r in eq.mass_rows(self.results)]
        pl.addWidget(_table(("Source", "From", "X", "Y", "Z"), rows, bold_last=3), 1)
        v = QtWidgets.QLabel("Sum equals the mass matrix." if ms["ok"] else
                             f"Sum differs from the mass matrix (limit {_num(ms['limit'])}).")
        if not ms["ok"]:
            v.setStyleSheet("color: #c0392b; font-weight: 600")
        pl.addWidget(v)
        return page

    def _panel_page(self, panels) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        pl = QtWidgets.QVBoxLayout(page)
        u = self.results.U.shown("force")
        head = QtWidgets.QLabel(f"Load given to the members, {u}. The members carry it where they are; "
                                "its moment about the origin may differ from the load's own.")
        head.setStyleSheet("color: gray")
        head.setWordWrap(True)
        pl.addWidget(head)
        rows = [(r["Panel"], r["Pattern"], r["Applied"], r["Carried"], "OK" if r["OK"] else "Not all carried")
                for r in panels]
        pl.addWidget(_table(("Panel", "Pattern", "Applied", "Carried", ""), rows), 1)
        return page
