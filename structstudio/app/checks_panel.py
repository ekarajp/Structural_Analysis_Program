"""The Checks panel of the Rebar windows (2026-12-09): what is wrong with the bars given - where,
what, and the clause of the standard it falls short of - one line folded (the count and the
first), a table opened; a row clicked shows its member / section."""
from __future__ import annotations

import re
from typing import List, Optional

from PySide6 import QtCore, QtGui, QtWidgets

# a clause of the standard named in a message: "ACI 318-19 25.2.1", "ACI 318-19 Table 25.3.2",
# "ACI 318-19 10.7.4.1, 10.7.6.4"
_CLAUSE = re.compile(r"ACI 318-19(?: Table)? \d+(?:\.\d+)*(?:(?:, | / )\d+(?:\.\d+)*)*")

WARNING, INFO = "warning", "info"


def split_clause(text: str):
    """(the message without its clauses, the clauses) - a message names its clause in brackets
    or after a colon; both come out, the brackets left tidy."""
    clauses = _CLAUSE.findall(text)
    if not clauses:
        return text.strip(), ""
    t = _CLAUSE.sub("", text)
    t = re.sub(r"\(\s*[:,;]?\s*", "(", t)
    t = re.sub(r"\s*[:,;]?\s*\)", ")", t)
    t = re.sub(r"\(\s*\)", "", t)
    t = re.sub(r"\s*:\s*$", "", t)
    t = re.sub(r"\s{2,}", " ", t).strip(" ,;:")
    parts = list(dict.fromkeys(c.replace("ACI 318-19 ", "") for c in clauses))  # (once each, in order)
    return t, "ACI 318-19 " + "; ".join(parts)


def item(where: str, text: str, target=None, severity: str = WARNING) -> dict:
    msg, clause = split_clause(text)
    return {"where": where, "text": msg, "clause": clause, "target": target, "severity": severity}


class ChecksPanel(QtWidgets.QWidget):
    """The checks of a Rebar window: a line (the count, the first problem) and, opened, a table
    Where | Problem | Standard.  ``picked`` gives a row's target."""

    picked = QtCore.Signal(object)
    picked_item = QtCore.Signal(object)  # (the whole row: what it carries beside its target)
    toggled = QtCore.Signal(bool)
    height_changed = QtCore.Signal()

    def __init__(self, parent=None, open_: bool = True):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        head = QtWidgets.QHBoxLayout()
        self.btn = QtWidgets.QToolButton()
        self.btn.setCheckable(True)
        self.btn.setAutoRaise(True)
        self.btn.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.btn.setText("Detailing checks")
        f = self.btn.font()
        f.setBold(True)
        self.btn.setFont(f)
        head.addWidget(self.btn)
        self.summary = QtWidgets.QLabel("")
        self.summary.setTextFormat(QtCore.Qt.PlainText)
        self.summary.setMinimumWidth(80)
        self.summary.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self._summary = ""
        head.addWidget(self.summary, 1)
        self.strength_status = QtWidgets.QLabel("Strength not checked")
        self.strength_status.setToolTip("These are detailing checks only. No member strength check has been run.")
        head.addWidget(self.strength_status)
        lay.addLayout(head)
        self.table = QtWidgets.QTreeWidget()
        self.table.setRootIsDecorated(False)
        self.table.setUniformRowHeights(True)
        self.table.setAlternatingRowColors(True)
        self.table.setHeaderLabels(["Where", "Problem", "Standard"])
        self.table.header().setStretchLastSection(False)
        self.table.header().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        self.table.header().setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        self.table.header().setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeToContents)
        self.table.setMinimumHeight(60)
        self.table.itemClicked.connect(self._clicked)
        lay.addWidget(self.table, 1)
        self.items: List[dict] = []
        self.table.setMinimumHeight(0)
        self.btn.toggled.connect(self._fold)
        self.btn.setChecked(open_)
        self._fold(open_)

    def _fold(self, on: bool):
        self.btn.setArrowType(QtCore.Qt.DownArrow if on else QtCore.Qt.RightArrow)
        self._fit_height()
        self.toggled.emit(on)

    def preferred_height(self) -> int:
        """Folded: the line; open: the line and the table to its rows (1 - 5; more scroll)."""
        head = self.btn.sizeHint().height() + 4
        if not self.btn.isChecked() or not self.items:  # (nothing to list: the line says so)
            return head
        row = max(18, self.table.fontMetrics().height() + 4)
        hh = self.table.header().sizeHint().height()
        return head + hh + row * max(1, min(len(self.items), 5)) + 6

    def _fit_height(self):
        h = self.preferred_height()
        self.table.setVisible(self.btn.isChecked() and bool(self.items))
        if h != self.maximumHeight():
            self.setMaximumHeight(h)
            self.height_changed.emit()

    def is_open(self) -> bool:
        return self.btn.isChecked()

    def set_items(self, items: List[dict]):
        self.items = list(items)
        style = self.style()
        icons = {WARNING: style.standardIcon(QtWidgets.QStyle.SP_MessageBoxWarning),
                 INFO: style.standardIcon(QtWidgets.QStyle.SP_MessageBoxInformation)}
        self.table.clear()
        for it in self.items:
            row = QtWidgets.QTreeWidgetItem([it["where"], it["text"], it["clause"] or "-"])
            row.setIcon(0, icons.get(it["severity"], icons[WARNING]))
            row.setToolTip(1, "\n".join([it["text"]] + list(it.get("detail") or [])))
            row.setData(0, QtCore.Qt.UserRole, it["target"])
            self.table.addTopLevelItem(row)
        warn = [it for it in self.items if it["severity"] == WARNING]
        info = [it for it in self.items if it["severity"] != WARNING]
        if warn:
            first = warn[0]
            self.summary.setText(f"{len(warn)} problem{'s' if len(warn) > 1 else ''}"
                                 + (f", {len(info)} note{'s' if len(info) > 1 else ''}" if info else "")
                                 + f" - {first['where']}: {first['text']}")
        elif info:
            self.summary.setText(f"No detailing issues found - {len(info)} note{'s' if len(info) > 1 else ''}")
        else:
            self.summary.setText("No detailing issues found")
        self._summary_color()
        self._summary = self.summary.text()
        self.summary.setToolTip(self._summary)
        self._elide()
        self.btn.setIcon(icons[WARNING] if warn else QtGui.QIcon())
        self._fit_height()

    def _summary_color(self):
        # Only override the ink for warnings. All other text inherits theme
        # changes from the parent, including changes while the dialog is open.
        style = ""
        if any(it["severity"] == WARNING for it in self.items):
            dark = self.palette().color(QtGui.QPalette.Window).lightness() < 128
            style = "color: #ffb4ab;" if dark else "color: #9d1b15;"
        if self.summary.styleSheet() != style:
            self.summary.setStyleSheet(style)

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QtCore.QEvent.PaletteChange and hasattr(self, "items"):
            self._summary_color()

    def summary_text(self) -> str:
        return self._summary

    def _elide(self):
        """The line cut to the width at its end ("..."): the whole in the tooltip and the table."""
        w = max(40, self.summary.width() - 4)
        self.summary.setText(self.summary.fontMetrics().elidedText(self._summary, QtCore.Qt.ElideRight, w))

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._elide()

    def _clicked(self, row: QtWidgets.QTreeWidgetItem, _col: int):
        target = row.data(0, QtCore.Qt.UserRole)
        i = self.table.indexOfTopLevelItem(row)  # (before ``picked``: what it shows may refill the table)
        it = self.items[i] if 0 <= i < len(self.items) else None
        if target is not None:
            self.picked.emit(target)
        if it is not None:
            self.picked_item.emit(it)

    def texts(self) -> List[str]:
        """Each row as one line (the clause after it) - for the tests and a copy."""
        return [f"{it['where']}: {it['text']}" + (f" ({it['clause']})" if it["clause"] else "") for it in self.items]
