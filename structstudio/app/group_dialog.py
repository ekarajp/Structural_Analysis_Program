"""Define > Group Definitions: the groups of the model in one list - make, rename, delete, see what is
in them, put the selection in or take it out.

Not modal: objects are picked in the model while it is open.  A group is only a name for a set of
objects - the analysis does not use it - so a change keeps the results and the lock (one undo step
each)."""
from __future__ import annotations

from typing import List, Optional

from PySide6 import QtCore, QtWidgets

from ..model import ModelError
from . import commands as C


class GroupsDialog(QtWidgets.QDialog):
    def __init__(self, doc, state, parent=None):
        super().__init__(parent)
        self.doc, self.state = doc, state
        self.setWindowTitle("Group Definitions")
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        lay = QtWidgets.QHBoxLayout(self)
        self.table = QtWidgets.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Group", "Joints", "Frames", "Shells"])
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.setTabKeyNavigation(False)
        self.table.verticalHeader().hide()
        head = self.table.horizontalHeader()
        head.setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        head.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        self.table.itemSelectionChanged.connect(self._sync)
        self.table.itemDoubleClicked.connect(lambda _it: self.select_objects())
        left = QtWidgets.QVBoxLayout()
        left.addWidget(self.table, 1)
        self.note = QtWidgets.QLabel()
        self.note.setWordWrap(True)
        self.note.setStyleSheet("color: gray")
        left.addWidget(self.note)
        lay.addLayout(left, 1)
        side = QtWidgets.QVBoxLayout()
        self.buttons = {}
        for key, text, tip, slot in (
                ("add", "Add...", "A new group with the objects selected now (or empty)", self.add),
                ("rename", "Rename...", "", self.rename),
                ("delete", "Delete", "The group only - its objects stay", self.delete),
                (None, None, None, None),
                ("select", "Select Objects", "Select the objects of the group in the model", self.select_objects),
                ("put", "Add Selection", "Put the selected objects in the group", self.add_selection),
                ("take", "Remove Selection", "Take the selected objects out of the group", self.remove_selection)):
            if key is None:
                side.addSpacing(12)
                continue
            b = QtWidgets.QPushButton(text)
            b.setAutoDefault(False)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, f=slot: self._run(f))
            side.addWidget(b)
            self.buttons[key] = b
        side.addStretch(1)
        close = QtWidgets.QPushButton("Close")
        close.setAutoDefault(False)
        close.clicked.connect(self.close)
        side.addWidget(close)
        lay.addLayout(side)
        self.resize(460, 340)
        doc.on_change(self._doc_changed, weak=True)
        state.selection_changed.connect(self._sync)
        self.fill()

    # ------------------------------------------------------------ what is shown
    def _doc_changed(self, _what: str):
        self.fill()

    def names(self) -> List[str]:
        return list(self.doc.model.groups)

    def current(self) -> Optional[str]:
        r = self.table.currentRow()
        it = self.table.item(r, 0) if r >= 0 else None
        return it.text() if it is not None and it.text() in self.doc.model.groups else None

    def fill(self, name: Optional[str] = None):
        name = name or self.current()
        m, t = self.doc.model, self.table
        t.blockSignals(True)
        t.setRowCount(len(m.groups))
        for r, g in enumerate(m.groups):
            f, a, p = C.objects_in_group(m, g)
            for c, v in enumerate((g, len(p), len(f), len(a))):
                it = QtWidgets.QTableWidgetItem(str(v))
                if c:
                    it.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                t.setItem(r, c, it)
        t.blockSignals(False)
        names = self.names()
        if names:
            t.selectRow(names.index(name) if name in names else 0)
        self._sync()

    def _sync(self):
        have, sel = self.current() is not None, sum(len(x) for x in self.state.selected())
        for key in ("rename", "delete", "select"):
            self.buttons[key].setEnabled(have)
        for key in ("put", "take"):
            self.buttons[key].setEnabled(have and sel > 0)
        self.note.setText(f"{sel} object(s) selected in the model" if sel else
                          "Select objects in the model to put them in a group")

    def _run(self, slot):
        try:
            slot()
        except ModelError as exc:
            if exc.code != "MODEL_LOCKED":
                QtWidgets.QMessageBox.warning(self, "Group Definitions", exc.message)

    # ------------------------------------------------------------ commands
    def _ask(self, title: str, text: str) -> Optional[str]:
        name, ok = QtWidgets.QInputDialog.getText(self, title, "Name:", text=text)
        return name.strip() if ok and name.strip() else None

    def add(self):
        n = 1
        while f"GROUP{n}" in self.doc.model.groups:
            n += 1
        name = self._ask("New Group", f"GROUP{n}")
        if name is None:
            return
        if name in self.doc.model.groups:
            raise ModelError("DUPLICATE_NAME", f"There is a group {name!r} already: Add Selection puts objects in it.")
        C.assign_to_group(self.doc, name, *self.state.selected())
        self.fill(name)

    def rename(self):
        old = self.current()
        new = self._ask("Rename Group", old) if old else None
        if new and new != old:
            C.rename_group(self.doc, old, new)
            self.fill(new)

    def delete(self):
        name = self.current()
        if name and QtWidgets.QMessageBox.question(
                self, "Delete Group", f"Delete the group {name!r}?  Its objects stay in the model.") \
                == QtWidgets.QMessageBox.Yes:
            C.delete_group(self.doc, name)
            self.fill()

    def select_objects(self):
        name = self.current()
        if name:
            self.state.set_selection(*C.objects_in_group(self.doc.model, name))

    def add_selection(self):
        name = self.current()
        if name:
            C.assign_to_group(self.doc, name, *self.state.selected())

    def remove_selection(self):
        name = self.current()
        if name:
            C.remove_from_group(self.doc, name, *self.state.selected())
