"""Help > Structural Studio Help / Documentation: a window of its own (F1 opened the README.md of
the source in whatever program Windows has for .md files - often none, so nothing happened)."""
from __future__ import annotations

import os

from PySide6 import QtCore, QtGui, QtWidgets

GUIDE = """# Quick guide

1. **File > New Model** - units, materials, grids and stories, a starting structure.
2. **Define** - materials, frame / slab / wall sections, load patterns, cases, combinations.
3. **Draw** - beams, columns, floors, walls (also the buttons at the left). Points snap to grids and
   joints; type a length for an exact one. Esc ends.
4. **Assign** - select objects, choose what to assign, Apply. Pick more objects while the form is open.
5. **Load** - area, frame and joint loads, load panels. *Show Loads* draws them.
6. **Analyze > Check Model**, then **Run Analysis** (F5). The model is locked while it has results:
   *Unlock Model* (status bar) to edit it - the results are then dropped.
7. **Display** - deformed and mode shapes, reactions, force diagrams, shell stresses, tables.
8. **Design / Detailing** - rebar, interaction diagrams, slab and deck checks.

## Mouse

| | |
|---|---|
| Click / Ctrl + click | Select / add or remove |
| Drag left to right | Select what is inside the window |
| Drag right to left | Select what the window touches |
| Wheel | Zoom at the cursor (double-click: whole model) |
| Drag the wheel | Pan |
| Right-drag | Rotate a 3-D view, pan a plan or elevation |
| Right-click an object | Its information and properties |
| Right-click / Enter in a command | Finish the pick |
"""


def shortcuts_markdown(window=None) -> str:
    """The keys of the commands that work in this build."""
    from .menus import iter_commands
    acts = getattr(window, "menu_actions", {})
    rows = []
    for path, label, target, key in iter_commands():
        a = acts.get(target)
        if a is not None and (a.property("planned") or a.shortcut().isEmpty()):
            continue
        key = a.shortcut().toString() if a is not None else key
        if key:
            rows.append(f"| {key} | {label.replace('&', '').replace('...', '').split('  (')[0]} | "
                        f"{' > '.join(path).replace('&', '')} |")
    return "# Keyboard shortcuts\n\n| Key | Command | Menu |\n|---|---|---|\n" + "\n".join(rows) + "\n"


def topics(window=None):
    """(title, markdown text or path of a .md file) - only the files this copy has."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out = [("Quick guide", GUIDE), ("Keyboard shortcuts", shortcuts_markdown(window))]
    for title, *rel in (("Program manual", "README.md"), ("Nonlinear analysis", "docs", "NONLINEAR.md"),
                        ("Sign conventions", "docs", "CONVENTIONS.md"), ("What is built", "docs", "FEATURE-STATUS.md"),
                        ("Third-party parts", "docs", "THIRD-PARTY.md")):
        path = os.path.join(root, *rel)
        if os.path.isfile(path):
            out.append((title, path))
    return out


class HelpWindow(QtWidgets.QDialog):
    """The topics at the left, the page at the right."""

    def __init__(self, parent=None, topic: str = "Quick guide"):
        super().__init__(parent)
        self.setWindowTitle("Structural Studio Help")
        self.setWindowFlag(QtCore.Qt.WindowMaximizeButtonHint, True)
        lay = QtWidgets.QHBoxLayout(self)
        self.list = QtWidgets.QListWidget()
        self.list.setFixedWidth(180)
        self.page = QtWidgets.QTextBrowser()
        self.page.setOpenExternalLinks(True)
        lay.addWidget(self.list)
        lay.addWidget(self.page, 1)
        self.topics = topics(parent)
        self.list.addItems([t for t, _ in self.topics])
        self.list.currentRowChanged.connect(self._show)
        self.resize(900, 640)
        self.open_topic(topic)

    def open_topic(self, topic: str) -> None:
        names = [t for t, _ in self.topics]
        self.list.setCurrentRow(names.index(topic) if topic in names else 0)

    def _show(self, row: int) -> None:
        if row < 0:
            return
        text = self.topics[row][1]
        if os.path.isabs(text) and os.path.isfile(text):
            self.page.setSearchPaths([os.path.dirname(text)])
            with open(text, encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        self.page.document().setDefaultFont(self.font())
        self.page.setMarkdown(text)
        self._table_lines()
        self.page.moveCursor(QtGui.QTextCursor.Start)

    def _table_lines(self) -> None:
        """Tables with thin lines and room in the cells (Qt draws a markdown table without)."""
        frames = list(self.page.document().rootFrame().childFrames())
        for f in frames:
            if isinstance(f, QtGui.QTextTable):
                fmt = f.format()
                fmt.setCellPadding(4)
                fmt.setCellSpacing(0)
                fmt.setBorder(0.5)
                fmt.setBorderCollapse(True)
                f.setFormat(fmt)
