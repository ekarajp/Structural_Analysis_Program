"""Analyze > Equilibrium Check: the page of results/equilibrium.py (2026-12-12, P-E)."""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from ..results import equilibrium as eq
from .numbers import format_number


def _num(v: float) -> str:
    return format_number(v, ".8g") if v != 0 else "0"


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
                it.setData(QtCore.Qt.UserRole, float(v))
                exact = format_number(v, ".17g")
                it.setToolTip(exact)
                it.setData(QtCore.Qt.AccessibleDescriptionRole, exact)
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
        self.head.setTextFormat(QtCore.Qt.PlainText)
        self.head.setWordWrap(True)
        pl.addWidget(self.head)
        from .partial_note import PartialNote
        self.partial_note = PartialNote(self)
        pl.addWidget(self.partial_note)
        self.holder = QtWidgets.QVBoxLayout()
        pl.addLayout(self.holder, 1)
        self.verdict = QtWidgets.QLabel()
        self.verdict.setWordWrap(True)
        self.verdict.setTextFormat(QtCore.Qt.PlainText)
        pl.addWidget(self.verdict)
        self.go_panels = QtWidgets.QPushButton("Show incomplete panel")
        self.go_panels.clicked.connect(self._select_missing)
        pl.addWidget(self.go_panels, 0, QtCore.Qt.AlignLeft)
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

    def _select_missing(self):
        missing = self.last.get("missing_panels")
        if not missing:
            return
        self.tabs.setCurrentIndex(2)
        r = missing[0]
        for i in range(self.panel_table.rowCount()):
            if (self.panel_table.item(i, 0).text() == r["Panel"] and
                    self.panel_table.item(i, 1).text() == r["Pattern"]):
                self.panel_table.setCurrentCell(i, 0)
                self.panel_table.selectRow(i)
                self.panel_table.scrollToItem(self.panel_table.item(i, 0))
                self.panel_table.setFocus()
                break

    def show_case(self, case: str):
        self.last = {"case": case, "checked": False}
        self.partial_note.show_for(self.results, case or ())
        self.go_panels.hide()
        self.head.clear()
        self.verdict.clear()
        if self.table is not None:
            self.holder.removeWidget(self.table)
            self.table.hide()
            self.table.deleteLater()
            self.table = None
        if not case:
            return
        try:
            e = eq.equilibrium(self.results, case)
        except Exception as exc:
            self.verdict.setText(f"Not checked - {exc}")
            self.last["reason"] = str(exc)
            return
        self.last = e
        self.head.setText(f"Global axes. Forces {e['force_unit']}; moments {e['moment_unit']} about (0, 0, 0). Hover for full precision.")
        if not e["checked"]:
            self.table = _table(("Item",), [("Not checked",)])
            self.verdict.setText(f"Not checked - {e['reason']}.")
            self.verdict.setStyleSheet("")
        else:
            lf, lm = e["limit"]
            rows = [(lab, *vals) for lab, vals in e["rows"]] + [("Limit", lf, lf, lf, lm, lm, lm)]
            self.table = _table(("Item",) + eq.COMPONENTS, rows, bold_last=2)
            text = "In equilibrium." if e["ok"] else "Not in equilibrium: Difference is above Limit."
            if not e["panels_ok"]:
                self.go_panels.show()
                if e["force_ok"] and e["moment_ok"] is not False:
                    text = "Incomplete load transfer. Only the carried loads balance."
            self.verdict.setText(" ".join([text] + e["notes"]))
            self.verdict.setStyleSheet("" if e["ok"] else "color: #c0392b; font-weight: 600")
        self.holder.addWidget(self.table)

    def _mass_page(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        pl = QtWidgets.QVBoxLayout(page)
        form = QtWidgets.QFormLayout()
        self.source = QtWidgets.QComboBox()
        self.source.addItems(list(self.results.model.mass_sources))
        self.source.setCurrentText(eq.default_mass_source(self.results.model) or "")
        self.source.setEnabled(self.source.count() > 1)
        form.addRow("Mass source", self.source)
        pl.addLayout(form)
        self.mass_head = QtWidgets.QLabel()
        self.mass_head.setWordWrap(True)
        self.mass_head.setTextFormat(QtCore.Qt.PlainText)
        pl.addWidget(self.mass_head)
        self.mass_table = None
        self.mass_holder = QtWidgets.QVBoxLayout()
        pl.addLayout(self.mass_holder, 1)
        self.mass_verdict = QtWidgets.QLabel()
        self.mass_verdict.setTextFormat(QtCore.Qt.PlainText)
        self.mass_verdict.setWordWrap(True)
        pl.addWidget(self.mass_verdict)
        self.source.currentTextChanged.connect(self._show_source)
        self._show_source(self.source.currentText())
        return page

    def _show_source(self, name: str):
        if self.mass_table is not None:
            self.mass_holder.removeWidget(self.mass_table)
            self.mass_table.hide()
            self.mass_table.deleteLater()
            self.mass_table = None
        self.mass = None
        self.mass_head.clear()
        self.mass_verdict.clear()
        try:
            ms = eq.mass_sources(self.results, name or None)
        except Exception as exc:
            self.mass_verdict.setText(f"Not available: {exc}")
            return
        self.mass = ms
        on = ", ".join(k for k, v in ms["switches"].items() if v) or "none"
        default = " (default)" if ms["name"] == ms["default"] else ""
        modal = ", ".join(ms["modal_cases"]) or "none"
        other = []
        for key, result in self.results.cases.items():
            if result.type == "Modal" and key not in ms["modal_cases"]:
                case = self.results.model.load_cases.get(key)
                other.append(f"{key} uses {getattr(case, 'mass_source', None) or ms['default']}")
        hint = " Other modal cases: " + ", ".join(other) + "." if other else ""
        self.mass_head.setText(f"{name or 'Built-in'}{default}  |  Modal cases: {modal}.{hint} "
                               f"Translational mass, {ms['unit']}, global X / Y / Z. Enabled: {on}.")
        rows = [(r["Source"], r["From"], r["X"], r["Y"], r["Z"]) for r in eq.mass_table(ms)]
        self.mass_table = _table(("Source", "From", "X", "Y", "Z"), rows, bold_last=3)
        self.mass_holder.addWidget(self.mass_table)
        if ms["negative"]:
            first = ms["negative"][0]
            message = (f"Negative mass at {len(ms['negative'])} translation(s), including "
                       f"{first['node']} U{first['axis']} = {_num(first['mass'])} {ms['unit']}. Check the source.")
        elif ms["ok"]:
            message = "Sum equals the mass matrix."
        else:
            message = f"Sum differs from the mass matrix (limit {_num(ms['limit'])})."
        self.mass_verdict.setText(message)
        self.mass_verdict.setStyleSheet("" if ms["ok"] else "color: #c0392b; font-weight: 600")

    def _panel_page(self, panels) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        pl = QtWidgets.QVBoxLayout(page)
        u = self.results.U.shown("force")
        from ..mesh.panel_balance import item_text
        head = QtWidgets.QLabel(f"Panel forces in {u}. Applied and Carried are signed totals. Gross and Missing "
                                "use absolute pressure before cancellation. Select a row for global XYZ by item.")
        head.setWordWrap(True)
        pl.addWidget(head)
        rows = [(r["Panel"], r["Pattern"], r["Applied"], r["Carried"], "OK" if r["OK"] else "Incomplete",
                 r["Gross"], r["Missing"], r["Excess"]) for r in panels]
        headers = ("Panel", "Pattern", "Applied", "Carried", "Status", "Gross", "Missing", "Excess")
        self.panel_table = _table(headers, rows)
        self.panel_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.panel_table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.panel_table.setColumnWidth(0, min(180, self.panel_table.columnWidth(0)))
        pl.addWidget(self.panel_table, 1)
        details = QtWidgets.QPlainTextEdit()
        details.setReadOnly(True)
        details.setTabChangesFocus(True)
        details.setMaximumHeight(100)
        details.setAccessibleName("Load transfer by item")
        pl.addWidget(details)

        def describe(i, *_):
            if i >= 0:
                status = panels[i]
                units = self.results.U.shown("length")
                title = f"{status['Panel']} / {status['Pattern']}  Applied -> carried ({u}), coordinates ({units})"
                lines = [("OK " if x["OK"] else "Incomplete ") + item_text(x) for x in status["Items"]]
                details.setPlainText("\n".join([title] + lines))

        self.panel_table.currentCellChanged.connect(describe)
        self.panel_table.setCurrentCell(next((i for i, p in enumerate(panels) if not p["OK"]), 0), 0)
        return page
