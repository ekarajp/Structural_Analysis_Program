"""Files the program must not write over by another command than Save (the 60-item list of
2026-12-12, P-A / CW06): an export chosen onto the project that is open - or onto its backup -
would replace the model by a file of another kind, and the form's "replace?" is not a
question about that.
"""
from __future__ import annotations

import os
from typing import Iterable, List, Optional


def same_file(a: Optional[str], b: Optional[str]) -> bool:
    """The two paths name one file: also written in other letter case where the drive does
    not tell case apart, through a link, or by a short name."""
    if not a or not b:
        return False
    na, nb = (os.path.normcase(os.path.abspath(os.fspath(p))) for p in (a, b))
    if na == nb:
        return True
    try:
        return os.path.samefile(a, b)
    except OSError:
        pass
    # (one of them is not there yet: the same folder and the same name without case, on a
    # folder that does not tell case apart)
    da, db = os.path.dirname(na), os.path.dirname(nb)
    if os.path.basename(na).lower() != os.path.basename(nb).lower():
        return False
    try:
        if not os.path.samefile(da, db):
            return False
    except OSError:
        return False
    there = a if os.path.exists(a) else b if os.path.exists(b) else None
    if there is None:
        return False
    other = b if there is a else a
    return os.path.exists(other)  # (the other spelling finds it too: one file)


def open_projects() -> List[str]:
    """The project files open in the windows of this program."""
    try:
        from PySide6 import QtWidgets
    except ImportError:
        return []
    app = QtWidgets.QApplication.instance()
    out = []
    for w in (app.topLevelWidgets() if app is not None else []):
        path = getattr(getattr(w, "doc", None), "path", None)
        if path:
            out.append(path)
    return out


def export_refusal(path: str, projects: Optional[Iterable[str]] = None) -> Optional[str]:
    """Why an export must not be written to ``path`` (None: it may): the file is a project
    that is open here, or the backup of one."""
    for proj in (open_projects() if projects is None else projects):
        if same_file(path, proj):
            return (f"{os.path.basename(path)} is the project that is open. An export is not written over it. "
                    f"Choose another name, e.g. {suggest(proj)}.")
        if same_file(path, os.fspath(proj) + ".bak"):
            return (f"{os.path.basename(path)} is the backup of the project that is open. An export is not "
                    f"written over it. Choose another name, e.g. {suggest(proj)}.")
    return None


def suggest(project: Optional[str], ext: str = ".results.json") -> str:
    """A name for an export beside the project: ``tower.ssj.json`` -> ``tower.results.json``."""
    if not project:
        return "results" + ext[len(".results"):] if ext.startswith(".results") else "export" + ext
    base = os.path.basename(project)
    stem = base[:-len(".ssj.json")] if base.lower().endswith(".ssj.json") else os.path.splitext(base)[0]
    return stem + ext


def refuse(parent, path: str, title: str = "Export", *, sidecar: bool = False) -> bool:
    """True (and said) when ``path`` must not be written by an export."""
    projects = open_projects()
    why = export_refusal(path, projects)
    if not why and sidecar:
        from ..provenance import sidecar_path
        why = export_refusal(sidecar_path(path), projects)
    if why is None:
        return False
    from PySide6 import QtWidgets
    QtWidgets.QMessageBox.warning(parent, title, why)
    return True
