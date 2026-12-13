"""The form shown at start when a program that did not close left unsaved work (recovery.py)."""
from __future__ import annotations

from typing import List, Optional

from PySide6 import QtCore, QtWidgets

from . import recovery


class RecoveryDialog(QtWidgets.QDialog):
    """The recovery points found: when, which project, what is in each.  Open Copy opens the
    chosen one as an unsaved copy; Discard removes it; Later leaves all as they are."""

    def __init__(self, entries: List[dict], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Recover Unsaved Work")
        self.entries = list(entries)
        self.chosen: Optional[dict] = None
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(QtWidgets.QLabel("The program did not close normally. Unsaved work was kept:"))
        self.list = QtWidgets.QListWidget()
        self.list.setWordWrap(True)
        lay.addWidget(self.list, 1)
        note = QtWidgets.QLabel("Open Copy opens it as a new, unsaved model. Project files are not changed.")
        note.setWordWrap(True)
        note.setStyleSheet("color: gray")
        lay.addWidget(note)
        bb = QtWidgets.QDialogButtonBox()
        self.b_open = bb.addButton("Open Copy", QtWidgets.QDialogButtonBox.AcceptRole)
        self.b_discard = bb.addButton("Discard", QtWidgets.QDialogButtonBox.DestructiveRole)
        self.b_later = bb.addButton("Later", QtWidgets.QDialogButtonBox.RejectRole)
        self.b_open.clicked.connect(self._open)
        self.b_discard.clicked.connect(self._discard)
        self.b_later.clicked.connect(self.reject)
        lay.addWidget(bb)
        self.list.currentRowChanged.connect(self._sync)
        self.list.itemDoubleClicked.connect(lambda _i: self._open())
        self._fill()
        self.resize(560, 320)

    def _fill(self):
        self.list.clear()
        for e in self.entries:
            it = QtWidgets.QListWidgetItem(recovery.preview(e))
            if e.get("damaged"):
                it.setForeground(QtCore.Qt.gray)
            self.list.addItem(it)
        if self.entries:
            self.list.setCurrentRow(0)
        self._sync()

    def current(self) -> Optional[dict]:
        i = self.list.currentRow()
        return self.entries[i] if 0 <= i < len(self.entries) else None

    def _sync(self, *_):
        e = self.current()
        self.b_open.setEnabled(e is not None and not e.get("damaged"))
        self.b_discard.setEnabled(e is not None)

    def _open(self):
        e = self.current()
        if e is None or e.get("damaged"):
            return
        self.chosen = e
        self.accept()

    def _discard(self):
        e = self.current()
        if e is None:
            return
        B = QtWidgets.QMessageBox
        if B.question(self, "Discard", "Remove this recovery point? It cannot be brought back.",
                      B.Yes | B.No, B.No) != B.Yes:
            return
        if not recovery.discard(e):
            B.warning(self, "Discard", "The recovery point changed or could not be removed. Check the list again.")
            self.entries = recovery.found()
        else:
            self.entries.remove(e)
        self._fill()
        if not self.entries:
            self.reject()
