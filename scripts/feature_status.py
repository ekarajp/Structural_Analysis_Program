"""Writes docs/FEATURE-STATUS.md from the program's own menus (Help > Feature Status):

    python scripts/feature_status.py            (needs a display; on Linux: xvfb-run -a python ...)

Run it again after a command is added or a planned one is built: tests/unit compares the
counts in the file with the live menus."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main() -> int:
    from PySide6 import QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from structstudio.app import feature_status as fs
    from structstudio.app.document import Document
    from structstudio.app.mainwindow import MainWindow
    w = MainWindow(Document())
    app.processEvents()
    rows = fs.inventory(w.menuBar())
    s = fs.summary(rows)
    lines = ["# Feature status", "",
             "Written by `scripts/feature_status.py` from the menus of the program itself (an empty model "
             "open). The same list is in the program: Help > Feature Status.", "",
             f"Commands: {s['commands']} - available {s[fs.AVAILABLE]}, by context {s[fs.CONTEXT]}, "
             f"planned {s[fs.PLANNED]}", "",
             "- **Available**: works in this build.",
             "- **By context**: there, but off until there is something for it (counted with an empty "
             "model open: Undo and Redo).",
             "- **Planned**: not in this build; its menu entry ends with \"(planned)\".",
             "- **Experimental**: no command is classed so yet - that is the publisher's decision, not made here.",
             "", "## This build", ""]
    lines += [f"- {t}" for t in fs.limits()]
    for status in (fs.PLANNED, fs.CONTEXT, fs.AVAILABLE):
        part = [r for r in rows if r["status"] == status]
        lines += ["", f"## {status} ({len(part)})", ""]
        lines += [f"- {r['path']}" + (f"  `{r['shortcut']}`" if r["shortcut"] else "") for r in part]
    with open(os.path.join(ROOT, "docs", "FEATURE-STATUS.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"docs/FEATURE-STATUS.md: {s}")
    os._exit(0)


if __name__ == "__main__":
    main()
