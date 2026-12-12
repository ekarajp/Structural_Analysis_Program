"""File > Import: the code page of a text file that does not say its encoding (I02)."""
from __future__ import annotations

from typing import List, Optional, Tuple

from PySide6 import QtCore, QtWidgets


class EncodingDialog(QtWidgets.QDialog):
    """The names of the file as each code page reads them; the one that reads them right is
    chosen.  The names go into the model as they are read here."""

    def __init__(self, file_name: str, guessed: str, choices: List[Tuple[str, str, List[str]]], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Text Encoding")
        self.choices = list(choices)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(QtWidgets.QLabel(f"{file_name} does not say its encoding. Choose the one that reads the names right:"))
        self.list = QtWidgets.QListWidget()
        self.list.setWordWrap(True)
        for enc, label, names in self.choices:
            sample = ", ".join(names) if names else "(no names beyond A-Z)"
            it = QtWidgets.QListWidgetItem(f"{label} ({enc})\n{sample}")
            it.setData(QtCore.Qt.UserRole, enc)
            self.list.addItem(it)
        row = next((i for i, c in enumerate(self.choices) if c[0] == guessed), 0)
        self.list.setCurrentRow(row)
        self.list.itemDoubleClicked.connect(lambda _i: self.accept())
        lay.addWidget(self.list, 1)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.resize(520, 360)

    def encoding(self) -> Optional[str]:
        it = self.list.currentItem()
        return it.data(QtCore.Qt.UserRole) if it is not None else None
