"""Design > Concrete Frame Design > View/Revise Preferences (2026-12-09): the project's rebar
cover - beams to the stirrups, columns to the ties.  Members not overridden in the Rebar
windows follow it."""
from __future__ import annotations

from PySide6 import QtWidgets

from ..display_units import DisplayUnits
from ..model.rebar_defaults import default_cover, follow_project_cover
from .reinforcement_dialogs import LengthBox


class ConcretePrefsDialog(QtWidgets.QDialog):
    def __init__(self, doc, parent=None):
        super().__init__(parent)
        self.doc, m = doc, doc.model
        self.setWindowTitle("Concrete Frame Design Preferences")
        du = DisplayUnits.of(m)
        k, u = du.factor("section_dim"), du.label("section_dim")
        lay = QtWidgets.QVBoxLayout(self)
        box = QtWidgets.QGroupBox("Rebar cover (clear)")
        form = QtWidgets.QFormLayout(box)
        self.beam = LengthBox(m, k, u, 0.015, 0.10, 0.005)
        self.beam.set_model_value(default_cover(m, "Beam"))
        self.column = LengthBox(m, k, u, 0.015, 0.10, 0.005)
        self.column.set_model_value(default_cover(m, "Column"))
        form.addRow("Beams (to stirrups)", self.beam)
        form.addRow("Columns (to ties)", self.column)
        lay.addWidget(box)
        note = QtWidgets.QLabel("Members not overridden follow these.")
        note.setEnabled(False)
        lay.addWidget(note)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def accept(self):
        beam, column = self.beam.model_value(), self.column.model_value()
        m = self.doc.model
        if abs(beam - default_cover(m, "Beam")) < 1e-12 and abs(column - default_cover(m, "Column")) < 1e-12:
            super().accept()
            return
        changed = []

        def change(model):
            p = model.design.concrete_frame
            p.beam_cover, p.column_cover = beam, column
            changed.extend(follow_project_cover(model))
        try:
            self.doc.edit_design(change, "design")
        except Exception as exc:  # (a locked reference, the analysis running ...)
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), str(exc))
            return
        if changed:
            self.doc.note(f"Rebar cover: {len(changed)} members updated", "info")
        super().accept()
