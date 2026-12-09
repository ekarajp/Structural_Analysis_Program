"""Design > Concrete Frame Design > View/Revise Preferences (2026-12-09): the project's rebar
cover - beams to the stirrups, columns to the ties (members not overridden in the Rebar windows
follow it) - and the seismic detailing switch: closer stirrups / ties at the members' ends at the
spacing ACI 318-19 allows for the frame chosen (model/seismic.py)."""
from __future__ import annotations

from PySide6 import QtWidgets

from ..display_units import DisplayUnits
from ..model.rebar_defaults import default_cover, follow_project_cover
from ..model.seismic import FRAMES, frame_kind, seismic_on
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
        sbox = QtWidgets.QGroupBox("Seismic detailing")
        sf = QtWidgets.QFormLayout(sbox)
        self.seismic = QtWidgets.QCheckBox("Closer stirrups / ties at member ends")
        self.seismic.setToolTip("Beams over 2h from each support, columns over lo at each end - at the spacing "
                                "ACI 318-19 allows for the frame")
        self.seismic.setChecked(seismic_on(m))
        self.frame = QtWidgets.QComboBox()
        for key, text in FRAMES:
            self.frame.addItem(text, key)
        self.frame.setCurrentIndex(max(0, self.frame.findData(frame_kind(m))))
        self.frame.setToolTip("Special: ACI 318-19 18.6.4, 18.7.5 · Intermediate: 18.4.2, 18.4.3")
        sf.addRow(self.seismic)
        sf.addRow("Frame", self.frame)
        self.seismic.toggled.connect(self.frame.setEnabled)
        self.frame.setEnabled(self.seismic.isChecked())
        lay.addWidget(sbox)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def accept(self):
        beam, column = self.beam.model_value(), self.column.model_value()
        on, frame = self.seismic.isChecked(), self.frame.currentData()
        m = self.doc.model
        if abs(beam - default_cover(m, "Beam")) < 1e-12 and abs(column - default_cover(m, "Column")) < 1e-12 \
                and on == seismic_on(m) and frame == frame_kind(m):
            super().accept()
            return
        changed = []

        def change(model):
            p = model.design.concrete_frame
            if abs(beam - default_cover(model, "Beam")) > 1e-12 or abs(column - default_cover(model, "Column")) > 1e-12:
                p.beam_cover, p.column_cover = beam, column
            p.seismic, p.seismic_frame = on, frame
            changed.extend(follow_project_cover(model))
        try:
            self.doc.edit_design(change, "design")
        except Exception as exc:  # (a locked reference, the analysis running ...)
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), str(exc))
            return
        if changed:
            self.doc.note(f"Rebar cover: {len(changed)} members updated", "info")
        super().accept()
