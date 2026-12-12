"""Help > Feature Status (P-M, 2026-12-12): what this build does - read from the menus and the
lists of the program itself, not from a note kept by hand.

Every command of the menu bar is one of three: *available*, *by context* (there, but off
until there is a model, a selection or results for it) or *planned* (not in this build - its
menu entry says "(planned)").  With them: the standards and the analysis cases of this build
and what each is used for, as the program's own tables give them.
"""
from __future__ import annotations

from typing import Dict, List

from PySide6 import QtCore, QtGui, QtWidgets

AVAILABLE, CONTEXT, PLANNED = "Available", "By context", "Planned"
PLANNED_MARK = " (planned)"


def inventory(menubar: QtWidgets.QMenuBar) -> List[dict]:
    """Every place of a command in the menus, in menu order: {"path": "Menu > Sub-menu >
    Command", "status": AVAILABLE | CONTEXT | PLANNED, "shortcut", "command": a number that
    is the same where one command stands in two menus}.  The list of recent files is left out."""
    rows: List[dict] = []

    def walk(menu, path):
        for a in menu.actions():
            if a.isSeparator():
                continue
            text = a.text().replace("&", "")
            if text.endswith(PLANNED_MARK):
                text = text[:-len(PLANNED_MARK)]
            if a.menu() is not None:
                if path + [text] == ["File", "Recent Models"]:
                    continue  # (the user's files, not commands of the program)
                walk(a.menu(), path + [text])
                continue
            status = PLANNED if a.property("planned") else (AVAILABLE if a.isEnabled() else CONTEXT)
            rows.append({"path": " > ".join(path + [text]), "status": status, "shortcut": a.shortcut().toString(),
                         "command": id(a)})  # (one command may be in two menus: the same number)
    for a in menubar.actions():
        if a.menu() is not None:
            walk(a.menu(), [a.text().replace("&", "")])
    return rows


def summary(rows: List[dict]) -> Dict[str, int]:
    out = {"commands": len(rows), AVAILABLE: 0, CONTEXT: 0, PLANNED: 0}
    for r in rows:
        out[r["status"]] += 1
    return out


def limits() -> List[str]:
    """The standards and analysis cases of this build with what each is used for - from the
    program's own tables (model.project_settings.CODES, the kinds of case a model takes)."""
    from ..model.project_settings import CODES, DETAIL_CODES
    titles = {"concrete_code": "Concrete", "steel_code": "Steel", "cold_formed_code": "Cold-formed steel",
              "wind_code": "Wind", "seismic_code": "Seismic"}
    out = [f"{titles.get(key, key)}: {', '.join(names)} - {note}" for key, (names, note) in CODES.items()]
    out.append(f"Rebar detailing: {', '.join(DETAIL_CODES)}")
    from ..model import Model
    cases = sorted(n[4:-5].replace("_", " ") for n in dir(Model) if n.startswith("add_") and n.endswith("_case"))
    out.append("Analysis cases: " + ", ".join(cases))
    out.append("The program does not certify a design: the engineer of record checks and signs.")
    return out


def as_text(rows: List[dict]) -> str:
    """The list as tab-separated text (Copy): path, status, shortcut."""
    s = summary(rows)
    head = [f"Commands {s['commands']}: {AVAILABLE} {s[AVAILABLE]}, {CONTEXT} {s[CONTEXT]}, {PLANNED} {s[PLANNED]}"]
    return "\n".join(head + ["\t".join((r["path"], r["status"], r["shortcut"])) for r in rows] + [""] + limits())


class FeatureStatusDialog(QtWidgets.QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.setWindowTitle("Feature Status")
        self.rows = inventory(window.menuBar())
        s = summary(self.rows)
        from ..provenance import build_text
        lay = QtWidgets.QVBoxLayout(self)
        self.head = QtWidgets.QLabel(f"Build {build_text()} - {s['commands']} commands: {s[AVAILABLE]} available, "
                                     f"{s[CONTEXT]} by context, {s[PLANNED]} planned")
        self.head.setWordWrap(True)
        lay.addWidget(self.head)
        top = QtWidgets.QHBoxLayout()
        self.show_box = QtWidgets.QComboBox()
        self.show_box.addItems(["All", AVAILABLE, CONTEXT, PLANNED])
        self.find = QtWidgets.QLineEdit()
        self.find.setPlaceholderText("Find")
        top.addWidget(self.show_box)
        top.addWidget(self.find, 1)
        lay.addLayout(top)
        self.table = QtWidgets.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Command", "Status", "Shortcut"])
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        lay.addWidget(self.table, 1)
        self.limits = QtWidgets.QPlainTextEdit("\n".join(limits()))
        self.limits.setReadOnly(True)
        self.limits.setMaximumHeight(130)
        lay.addWidget(self.limits)
        note = QtWidgets.QLabel("By context: needs a model, a selection or results.")
        note.setEnabled(False)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        copy = bb.addButton("Copy", QtWidgets.QDialogButtonBox.ActionRole)
        copy.clicked.connect(lambda: QtWidgets.QApplication.clipboard().setText(as_text(self.rows)))
        bb.rejected.connect(self.reject)
        bottom = QtWidgets.QHBoxLayout()
        bottom.addWidget(note, 1)
        bottom.addWidget(bb)
        lay.addLayout(bottom)
        self.show_box.currentTextChanged.connect(self.fill)
        self.find.textChanged.connect(self.fill)
        self.resize(820, 600)
        from .fit import install
        install(self, grow=False)
        self.fill()

    def shown(self) -> List[dict]:
        kind, word = self.show_box.currentText(), self.find.text().strip().lower()
        return [r for r in self.rows if (kind == "All" or r["status"] == kind) and word in r["path"].lower()]

    def fill(self, *_):
        rows = self.shown()
        t = self.table
        t.setRowCount(len(rows))
        colors = {PLANNED: QtGui.QColor("#888"), CONTEXT: None, AVAILABLE: None}
        for i, r in enumerate(rows):
            for j, v in enumerate((r["path"], r["status"], r["shortcut"])):
                it = QtWidgets.QTableWidgetItem(v)
                if colors[r["status"]] is not None:
                    it.setForeground(colors[r["status"]])
                t.setItem(i, j, it)
        t.resizeColumnToContents(0)
        t.resizeColumnToContents(1)
