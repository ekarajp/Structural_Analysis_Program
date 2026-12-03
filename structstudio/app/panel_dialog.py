"""Loads on Panel form (CYPE 3D "Loads on panel" + "Distribution direction",
with the two-way option)."""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
from PySide6 import QtCore, QtWidgets

from ..model import Model
from ..model.objects import PanelLoad, PanelLoadCase

DISTRIBUTIONS = [("one_way", "One-way (strips parallel to the span direction, simply supported on each bar)"),
                 ("two_way", "Two-way (tributary areas: nearest bar, 45° split on four beams)"),
                 ("shells", "To shells (pressure on the area objects inside the panel)")]
DIRECTIONS = ["Gravity", "Normal", "X", "Y", "Z", "-X", "-Y", "GravityProjected"]
# spellings of the same directions (imports, older files, the engine): shown as the form's
# name, so OK on an untouched form keeps the direction (CIV-05: "3" read as Gravity)
_ALIASES = {"normal": "Normal", "local 3": "Normal", "local3": "Normal", "3": "Normal",
            "gravity": "Gravity", "grav": "Gravity", "-z": "Gravity", "x": "X", "y": "Y", "z": "Z",
            "-x": "-X", "-y": "-Y", "gravityprojected": "GravityProjected", "gravity projected": "GravityProjected"}


def canonical_direction(text: str) -> str:
    """The form's name of a panel load direction (an unknown spelling is kept as it is)."""
    t = str(text).strip()
    return _ALIASES.get(t.lower(), t)


def edge_direction(points: Sequence, k: int, perpendicular: bool = False) -> tuple:
    """Unit vector parallel (or perpendicular, in the panel plane) to edge k."""
    P = np.asarray(points, float)
    n = len(P)
    d = P[(k + 1) % n] - P[k]
    d = d / (np.linalg.norm(d) or 1.0)
    if perpendicular:
        from ..mesh.panel_loads import polygon_frame
        _, _, _, nrm = polygon_frame(P)
        d = np.cross(nrm, d)
        d = d / (np.linalg.norm(d) or 1.0)
    return tuple(float(v) for v in d)


class PanelLoadDialog(QtWidgets.QDialog):
    """Edit a PanelLoad (geometry fixed): distribution, span direction, receivers
    and the loads per pattern.  ``value()`` returns a new PanelLoad."""

    def __init__(self, model: Model, panel: PanelLoad, parent=None):
        super().__init__(parent)
        self.model = model
        self.panel = panel
        self.setWindowTitle(f"Loads on Panel - {panel.name}")
        self.resize(640, 520)
        lay = QtWidgets.QVBoxLayout(self)
        P = np.asarray(panel.points, float)
        zs = P[:, 2]
        self.horizontal = abs(zs.max() - zs.min()) < 1e-6
        info = QtWidgets.QLabel(f"{len(P)} corners, {'horizontal' if self.horizontal else 'inclined / vertical'} panel, "
                                f"Z from {zs.min():g} to {zs.max():g}")
        lay.addWidget(info)

        grp = QtWidgets.QGroupBox("Distribution")
        f = QtWidgets.QFormLayout(grp)
        self.dist = QtWidgets.QComboBox()
        for key, label in DISTRIBUTIONS:
            self.dist.addItem(label, key)
        self.dist.setCurrentIndex([k for k, _ in DISTRIBUTIONS].index(panel.distribution)
                                  if panel.distribution in dict(DISTRIBUTIONS) else 0)
        f.addRow("Load distribution", self.dist)
        self.edge = QtWidgets.QComboBox()
        n = len(P)
        for k in range(n):
            a, b = P[k], P[(k + 1) % n]
            self.edge.addItem(f"Edge {k + 1}: ({a[0]:g}, {a[1]:g}, {a[2]:g}) → ({b[0]:g}, {b[1]:g}, {b[2]:g})", k)
        self.edge_mode = QtWidgets.QComboBox()
        self.edge_mode.addItems(["Parallel to the selected edge", "Perpendicular to the selected edge"])
        # preselect the edge closest to the current span direction
        if panel.span_dir is not None:
            best, bmode = 0, 0
            score = -1
            for k in range(n):
                for mode in (0, 1):
                    d = edge_direction(P, k, mode == 1)
                    sc = abs(float(np.dot(d, panel.span_dir)))
                    if sc > score:
                        score, best, bmode = sc, k, mode
            self.edge.setCurrentIndex(best)
            self.edge_mode.setCurrentIndex(bmode)
        f.addRow("Span direction", self.edge)
        f.addRow("", self.edge_mode)
        self.receivers = QtWidgets.QLineEdit("" if panel.receivers is None else ", ".join(panel.receivers))
        self.receivers.setPlaceholderText("all frames inside the panel")
        self.receivers.setToolTip("Frames that may receive load from this panel (CYPE 'Assign'): names separated by "
                                  "commas; empty = every frame in the panel plane")
        f.addRow("Receiving frames", self.receivers)
        lay.addWidget(grp)
        self.dist.currentIndexChanged.connect(self._dist_changed)
        self._dist_changed()

        grp2 = QtWidgets.QGroupBox("Loads")
        v = QtWidgets.QVBoxLayout(grp2)
        self.table = QtWidgets.QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Load pattern", "Direction", "Uniform value", "Value at lower level",
                                              "Value at upper level"])
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        v.addWidget(self.table, 1)
        from ..display_units import DisplayUnits
        du = DisplayUnits.of(model)  # values in the display unit of area loads
        unit, self._k = du.label("area_load"), du.factor("area_load")
        v.addWidget(QtWidgets.QLabel(f"Values in {unit}.  Leave the lower / upper values empty for a uniform load; "
                                     f"fill both for a load varying with height (inclined / vertical panels)."))
        row = QtWidgets.QHBoxLayout()
        add = QtWidgets.QPushButton("Add")
        add.clicked.connect(lambda: self._add_row())
        cp = QtWidgets.QPushButton("Copy")
        cp.clicked.connect(self._copy_row)
        rm = QtWidgets.QPushButton("Delete")
        rm.clicked.connect(lambda: self.table.removeRow(self.table.currentRow()) if self.table.currentRow() >= 0 else None)
        row.addWidget(add)
        row.addWidget(cp)
        row.addWidget(rm)
        row.addStretch(1)
        v.addLayout(row)
        lay.addWidget(grp2, 1)
        self._orig = []
        for ld in panel.loads:
            self._add_row(ld)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def _dist_changed(self, *_):
        one = self.dist.currentData() == "one_way"
        self.edge.setEnabled(one)
        self.edge_mode.setEnabled(one)
        self.receivers.setEnabled(self.dist.currentData() != "shells")

    def _add_row(self, ld: Optional[PanelLoadCase] = None):
        r = self.table.rowCount()
        self.table.insertRow(r)
        pat = QtWidgets.QComboBox()
        pat.addItems(list(self.model.load_patterns))
        d = QtWidgets.QComboBox()
        d.addItems(DIRECTIONS)
        if ld is not None:
            if ld.pattern in self.model.load_patterns:
                pat.setCurrentText(ld.pattern)
            else:  # a pattern not defined (any more): kept and shown, not replaced by the first one
                pat.addItem(ld.pattern)
                pat.setCurrentText(ld.pattern)
            dname = canonical_direction(ld.direction)
            if dname not in DIRECTIONS:  # another direction the engine reads (XProjected ...): kept
                d.addItem(dname)
            d.setCurrentText(dname)
        else:
            # wind-like patterns act normal to the panel (CYPE default)
            d.setCurrentText("Gravity")
        self.table.setCellWidget(r, 0, pat)
        self.table.setCellWidget(r, 1, d)
        vals = ("", "", "")
        if ld is not None:
            k = getattr(self, "_k", 1.0)
            vals = (("" if ld.varying else f"{ld.value * k:.10g}"), (f"{ld.value_lower * k:.10g}" if ld.varying else ""),
                    (f"{ld.value_upper * k:.10g}" if ld.varying else ""))
        from ..app.numbers import format_number
        vals = tuple(format_number(float(t), ".10g") if t else "" for t in vals)
        for c, t in enumerate(vals):
            it = QtWidgets.QTableWidgetItem(t)
            if c > 0 and self.horizontal:
                it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
                it.setToolTip("Only for inclined or vertical panels")
            self.table.setItem(r, 2 + c, it)
        # a row that held a load (not a new empty one): removed only with Delete; the load as it
        # was, given back unchanged when its row is not edited (no round trip through the text)
        self.table.item(r, 2).setData(QtCore.Qt.UserRole, ld is not None)
        if ld is not None:
            self._orig.append((ld, vals, pat.currentText(), d.currentText()))
            self.table.item(r, 2).setData(QtCore.Qt.UserRole + 1, len(self._orig) - 1)

    def _copy_row(self):
        r = self.table.currentRow()
        if r < 0:
            return
        try:
            ld = self._row(r)
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Loads on Panel", str(exc))
            return
        if ld is not None:
            self._add_row(ld)

    def _row(self, r) -> Optional[PanelLoadCase]:
        """The load of row r; None for a new row left empty; ValueError (the cell to correct
        selected) for anything that cannot be read - never a load dropped silently."""
        from ..app.numbers import parse_number
        pat = self.table.cellWidget(r, 0).currentText()
        d = self.table.cellWidget(r, 1).currentText()
        texts = [((self.table.item(r, c).text() if self.table.item(r, c) else "").strip()) for c in (2, 3, 4)]
        was_load = bool(self.table.item(r, 2) and self.table.item(r, 2).data(QtCore.Qt.UserRole))
        k = self.table.item(r, 2).data(QtCore.Qt.UserRole + 1) if self.table.item(r, 2) else None
        orig = self._orig[k] if isinstance(k, int) and 0 <= k < len(self._orig) else None
        if orig is not None and tuple(texts) == tuple(orig[1]) and pat == orig[2] and d == orig[3]:
            import dataclasses
            return dataclasses.replace(orig[0])  # untouched: the load exactly as it was (its direction too)

        def fail(c, msg):
            self.table.setCurrentCell(r, c)
            raise ValueError(f"Row {r + 1}: {msg}")
        if not any(texts):
            if not was_load:
                return None  # a new row never filled in
            fail(2, "no value - type the load, or select the row and press Delete to remove it")
        if not pat:
            fail(0, "no load pattern")
        vals = []
        for c, t in zip((2, 3, 4), texts):
            if not t:
                vals.append(None)
                continue
            try:
                vals.append(parse_number(t) / getattr(self, "_k", 1.0))
            except ValueError:
                fail(c, f"{t!r} is not a number")
        u, lo, hi = vals
        if not self.horizontal and (lo is None) != (hi is None):
            fail(3 if lo is None else 4, "a load varying with height needs both the lower and the upper value")
        if lo is not None and hi is not None and not self.horizontal:
            return PanelLoadCase(pat, 0.5 * (lo + hi), d, True, lo, hi)
        if u is None:
            fail(2, "no uniform value")
        return PanelLoadCase(pat, u, d)

    def accept(self):
        try:
            for r in range(self.table.rowCount()):
                self._row(r)
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Loads on Panel", f"{exc}\n\nNothing was changed yet: correct the "
                                          "value (or press Cancel).")
            self.table.setFocus()
            return
        super().accept()

    def value(self) -> PanelLoad:
        p = self.panel
        dist = self.dist.currentData()
        span = p.span_dir
        if dist == "one_way":
            span = edge_direction(p.points, self.edge.currentData(), self.edge_mode.currentIndex() == 1)
        rec_text = self.receivers.text().strip()
        receivers = None if not rec_text else [t.strip() for t in rec_text.replace(";", ",").split(",") if t.strip()]
        loads: List[PanelLoadCase] = []
        for r in range(self.table.rowCount()):
            ld = self._row(r)
            if ld is not None:
                loads.append(ld)
        return PanelLoad(p.name, list(p.points), dist, span, loads, receivers, p.story, p.label, p.group,
                         getattr(p, "area", None))
