"""(24 Dec 2026, Codex P1-02) One line, red, over what is made of the results of a nonlinear case that did not come to its end: which
case, how far, why.  Hidden while every case shown is whole."""
from __future__ import annotations

from PySide6 import QtWidgets


def partial_words(results, names) -> str:
    """"PU: stopped early at 66.7 % of what was asked - ...": of the cases and combinations ``names`` (a name or several); "" for
    whole ones."""
    if results is None or not hasattr(results, "partial"):
        return ""
    out = {}
    for n in [names] if isinstance(names, str) else list(dict.fromkeys(names)):
        out.update(results.partial(n))
    return "; ".join(f"{c}: {t}" for c, t in sorted(out.items()))


class PartialNote(QtWidgets.QLabel):
    def __init__(self, parent=None, use: str = "The results are of the part reached"):
        super().__init__(parent)
        self.use = use
        self.setWordWrap(True)
        self.setStyleSheet("color: #c0392b; font-weight: 600")
        self.hide()

    def show_for(self, results, names) -> str:
        t = partial_words(results, names)
        self.setText(f"{t}. {self.use}." if t else "")
        self.setVisible(bool(t))
        return t
