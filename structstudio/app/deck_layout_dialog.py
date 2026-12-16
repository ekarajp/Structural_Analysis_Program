"""Assign > Slab > Deck / Precast Layout (2026-12-16, owner's ask): for the deck / precast floors
selected, the direction their panels span (global X, global Y, an angle from X, or along a beam)
- the floor's local 1, which is also the way its load goes - and how the panels are arranged
across it (as its section says, full panels from the start / from the end, centred with equal
remainders, or the first joint at a distance)."""
from __future__ import annotations

import math
from typing import List

from PySide6 import QtWidgets

from ..display_units import DisplayUnits

LAYOUTS = (("", "As the section says"),
           ("start", "Full panels from the start, the remainder at the end"),
           ("end", "Full panels from the end, the remainder at the start"),
           ("center", "Centred: equal remainders at both edges"),
           ("manual", "Manual: the first joint at a distance"))


class DeckLayoutDialog(QtWidgets.QDialog):
    def __init__(self, doc, areas: List[str], beams: List[str], parent=None):
        super().__init__(parent)
        self.doc, self.areas = doc, list(areas)
        m = doc.model
        self.du = DisplayUnits.of(m)
        self.setWindowTitle("Deck / Precast Layout")
        f = QtWidgets.QFormLayout(self)
        f.addRow(QtWidgets.QLabel(f"{len(self.areas)} deck / precast floor(s) selected"))
        self.dir = QtWidgets.QComboBox()
        for k, t in (("keep", "Keep (local 1 as it is)"), ("x", "Along global X"), ("y", "Along global Y"),
                     ("angle", "At an angle from X"), ("beam", "Along a beam")):
            self.dir.addItem(t, k)
        f.addRow("Panels span", self.dir)
        self.angle = QtWidgets.QDoubleSpinBox()
        self.angle.setRange(-360.0, 360.0)
        self.angle.setDecimals(2)
        self.angle.setSuffix(" °")
        f.addRow("Angle from X", self.angle)
        self.beam = QtWidgets.QComboBox()
        all_beams = [n for n, fr in m.frames.items() if fr.type == "Beam"]
        for n in list(beams) + [b for b in all_beams if b not in beams]:
            self.beam.addItem(n)
        f.addRow("Beam", self.beam)
        self.layout_ = QtWidgets.QComboBox()
        for k, t in LAYOUTS:
            self.layout_.addItem(t, k)
        f.addRow("Panels", self.layout_)
        from .deck_dialog import LayoutSketch
        self.sketch = LayoutSketch()
        f.addRow(self.sketch)
        self.offset = QtWidgets.QDoubleSpinBox()
        self.offset.setRange(0.0, 1e6)
        self.offset.setDecimals(3)
        self.offset.setSuffix(" " + self.du.label("coordinates"))
        f.addRow("First joint from the start", self.offset)
        if beams:
            self.dir.setCurrentIndex(self.dir.findData("beam"))
        a0 = m.areas[self.areas[0]] if self.areas else None
        if a0 is not None and a0.deck_layout:
            self.layout_.setCurrentIndex(max(self.layout_.findData(a0.deck_layout), 0))
            self.offset.setValue(float(a0.deck_offset or 0.0) * self.du.factor("coordinates"))
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)
        self.form = f
        for w in (self.dir, self.layout_):
            w.currentIndexChanged.connect(self._show)
        self._show()

    def _show(self, *_):
        lay = self.layout_.currentData()
        self.sketch.setVisible(bool(lay))
        if lay:
            self.sketch.set_mode(lay)
        k = self.dir.currentData()
        for w, on in ((self.angle, k == "angle"), (self.beam, k == "beam"),
                      (self.offset, self.layout_.currentData() == "manual")):
            w.setVisible(on)
            lab = self.form.labelForField(w)
            if lab is not None:
                lab.setVisible(on)

    def direction(self):
        """The horizontal direction chosen (x, y, z), or None (kept)."""
        k = self.dir.currentData()
        if k == "x":
            return (1.0, 0.0, 0.0)
        if k == "y":
            return (0.0, 1.0, 0.0)
        if k == "angle":
            t = math.radians(self.angle.value())
            return (math.cos(t), math.sin(t), 0.0)
        if k == "beam":
            m = self.doc.model
            fr = m.frames.get(self.beam.currentText())
            if fr is None:
                return None
            a, b = m.points[fr.point_i], m.points[fr.point_j]
            v = (b.x - a.x, b.y - a.y, 0.0)
            n = math.hypot(v[0], v[1])
            return (v[0] / n, v[1] / n, 0.0) if n > 0 else None
        return None

    def accept(self):
        from ..design.deck_check import deck_angle
        from .commands import checked_edit
        u = self.direction()
        if self.dir.currentData() == "beam" and u is None:
            QtWidgets.QMessageBox.warning(self, "Deck / Precast Layout", "Choose a beam that is not vertical.")
            return
        lay = self.layout_.currentData() or None
        off = self.offset.value() / self.du.factor("coordinates") if lay == "manual" else 0.0
        areas = list(self.areas)

        def mutate(model):
            for an in areas:
                a = model.areas[an]
                if u is not None:
                    a.angle = deck_angle(model, an, u)
                a.deck_layout, a.deck_offset = lay, off
        try:
            checked_edit(self.doc, mutate)
        except Exception as exc:  # (a model error: told, nothing changed)
            QtWidgets.QMessageBox.warning(self, "Cannot apply",
                                          f"{getattr(exc, 'message', exc)}\n\nNothing was changed.")
            return
        super().accept()
