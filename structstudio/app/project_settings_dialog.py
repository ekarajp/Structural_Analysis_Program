"""Define > Project Settings (2026-12-10): the project's global settings on one window -

- Project: its information (Project Information... opens it);
- Standards: the codes the project is designed to (each says what in the program uses it);
- Materials: the materials a new section / new bars start from;
- Rebar: the covers members follow unless given their own, and the development / lap lengths
  and hooks by ACI 318-19 for the default materials (read only - worked out, not typed);
- Seismic: closer stirrups / ties at member ends, and the frame.

Design > Concrete Frame Design > View/Revise Preferences opens it on Rebar
(``ConcretePrefsDialog``)."""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from ..display_units import DisplayUnits
from ..model.project_settings import (CODES, DEFAULT_MATERIALS, ProjectSettings, default_material,
                                      detailing_rows, materials_of, settings)
from ..model.rebar_defaults import default_cover, follow_project_cover
from ..model.seismic import FRAMES, frame_kind, seismic_on
from .reinforcement_dialogs import LengthBox

PAGES = ("Project", "Standards", "Materials", "Rebar", "Seismic")
CODE_TITLES = {"concrete_code": "Concrete", "steel_code": "Steel", "seismic_code": "Seismic loads"}
DETAIL_COLS = ("Bar", "db", "ld", "ld top", "Lap B", "Lap top", "ldh", "Hook bend", "90° ext",
               "Tie bend", "135° ext")


def _grey(text: str) -> QtWidgets.QLabel:
    lab = QtWidgets.QLabel(text)
    lab.setEnabled(False)
    lab.setWordWrap(True)
    return lab


class ProjectSettingsDialog(QtWidgets.QDialog):
    def __init__(self, doc, parent=None, page: str = "Project"):
        super().__init__(parent)
        self.doc, m = doc, doc.model
        self.setWindowTitle("Project Settings")
        du = DisplayUnits.of(m)
        k, u = du.factor("section_dim"), du.label("section_dim")
        self._show = k / m.units.factor("length")  # m -> shown
        self._unit = u
        s = settings(m)

        lay = QtWidgets.QVBoxLayout(self)
        body = QtWidgets.QHBoxLayout()
        self.pages = QtWidgets.QListWidget()
        self.pages.addItems(list(PAGES))
        self.pages.setFixedWidth(110)
        self.stack = QtWidgets.QStackedWidget()
        body.addWidget(self.pages)
        body.addWidget(self.stack, 1)
        lay.addLayout(body, 1)

        # -- Project
        w = QtWidgets.QWidget()
        f = QtWidgets.QFormLayout(w)
        self.info_labels = {}
        for key, title in (("name", "Project"), ("number", "Number"), ("engineer", "Engineer"),
                           ("company", "Company")):
            self.info_labels[key] = QtWidgets.QLabel()
            f.addRow(title, self.info_labels[key])
        self.info_btn = QtWidgets.QPushButton("Project Information...")
        self.info_btn.clicked.connect(self._edit_info)
        f.addRow(self.info_btn)
        self._show_info()
        self.stack.addWidget(w)

        # -- Standards
        w = QtWidgets.QWidget()
        f = QtWidgets.QFormLayout(w)
        self.codes = {}
        for key, (options, used) in CODES.items():
            cb = QtWidgets.QComboBox()
            cb.addItems(options)
            cur = getattr(s, key)
            if cur and cur not in options:
                cb.addItem(cur)
            cb.setCurrentText(cur or options[0])
            self.codes[key] = cb
            f.addRow(CODE_TITLES[key], cb)
            f.addRow("", _grey(used[0].upper() + used[1:]))
        self.stack.addWidget(w)

        # -- Materials
        w = QtWidgets.QWidget()
        f = QtWidgets.QFormLayout(w)
        self.materials = {}
        for key, (title, _types) in DEFAULT_MATERIALS.items():
            cb = QtWidgets.QComboBox()
            names = materials_of(m, key)
            cb.addItems(names)
            cb.setEnabled(bool(names))
            if names:
                cb.setCurrentText(default_material(m, key))
            self.materials[key] = cb
            f.addRow(title, cb)
        f.addRow(_grey("New sections and bars start from these."))
        self.stack.addWidget(w)

        # -- Rebar
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        box = QtWidgets.QGroupBox("Cover")
        f = QtWidgets.QFormLayout(box)
        self.beam = LengthBox(m, k, u, 0.015, 0.10, 0.005)
        self.beam.set_model_value(default_cover(m, "Beam"))
        self.column = LengthBox(m, k, u, 0.015, 0.10, 0.005)
        self.column.set_model_value(default_cover(m, "Column"))
        self.slab = LengthBox(m, k, u, 0.015, 0.10, 0.005)
        self.slab.set_model_value(default_cover(m, "Slab"))
        f.addRow("Beams (to stirrups)", self.beam)
        f.addRow("Columns (to ties)", self.column)
        f.addRow("Slabs (to bar centre)", self.slab)
        f.addRow(_grey("Members not overridden follow these."))
        v.addWidget(box)
        box = QtWidgets.QGroupBox("Development, laps, hooks")
        bv = QtWidgets.QVBoxLayout(box)
        self.detail_basis = _grey("")
        bv.addWidget(self.detail_basis)
        self.detail = QtWidgets.QTableWidget(0, len(DETAIL_COLS))
        self.detail.setHorizontalHeaderLabels(list(DETAIL_COLS))
        self.detail.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.detail.verticalHeader().setVisible(False)
        self.detail.verticalHeader().setDefaultSectionSize(self.fontMetrics().height() + 6)
        self.detail.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        bv.addWidget(self.detail, 1)
        bv.addWidget(_grey("ACI 318-19: ld 25.4.2.3 · ldh 25.4.3.1 (ψr 1.6, ψo 1.25) · lap class B 25.5.2 · "
                           "hooks Tables 25.3.1, 25.3.2.  Each member uses its own concrete, bars and cover."))
        v.addWidget(box, 1)
        self.stack.addWidget(w)
        for key in ("concrete_frame", "rebar"):
            self.materials[key].currentTextChanged.connect(self._fill_detail)
        self._fill_detail()

        # -- Seismic
        w = QtWidgets.QWidget()
        f = QtWidgets.QFormLayout(w)
        self.seismic = QtWidgets.QCheckBox("Closer stirrups / ties at member ends")
        self.seismic.setToolTip("Beams over 2h from each support, columns over lo at each end - at the spacing "
                                "ACI 318-19 allows for the frame")
        self.seismic.setChecked(seismic_on(m))
        self.frame = QtWidgets.QComboBox()
        for key, text in FRAMES:
            self.frame.addItem(text, key)
        self.frame.setCurrentIndex(max(0, self.frame.findData(frame_kind(m))))
        self.frame.setToolTip("Special: ACI 318-19 18.6.4, 18.7.5 · Intermediate: 18.4.2, 18.4.3")
        f.addRow(self.seismic)
        f.addRow("Frame", self.frame)
        self.seismic.toggled.connect(self.frame.setEnabled)
        self.frame.setEnabled(self.seismic.isChecked())
        self.stack.addWidget(w)

        self.pages.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.open_page(page)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.resize(760, 470)

    # ------------------------------------------------------------------ pages
    def open_page(self, page: str):
        self.pages.setCurrentRow(PAGES.index(page) if page in PAGES else 0)

    def _show_info(self):
        info = self.doc.model.info
        for key, lab in self.info_labels.items():
            lab.setText(str(getattr(info, key, "") or "-"))

    def _edit_info(self):
        from .project_info import edit_project_info, info_dict
        v = edit_project_info(info_dict(self.doc.model.info), self)
        if not v:
            return
        try:
            self.doc.edit_design(lambda m: [setattr(m.info, key, val) for key, val in v.items()])
        except Exception as exc:  # (a locked reference, the analysis running ...)
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), str(exc))
            return
        self._show_info()

    def _fill_detail(self, *_a):
        m = self.doc.model
        conc = self.materials["concrete_frame"].currentText() or None
        bar = self.materials["rebar"].currentText() or None
        rows = detailing_rows(m, conc, bar)
        k = self._show
        dec = 0 if k >= 1000 else 1 if k >= 100 else 3
        if rows and rows[0]["fc"] > 0 and rows[0]["fy"] > 0:
            self.detail_basis.setText(f"{conc} (f'c {rows[0]['fc']:.0f} MPa) · {bar} (fy {rows[0]['fy']:.0f} MPa) · "
                                      f"lengths in {self._unit}")
        else:
            self.detail_basis.setText("f'c or fy not given - lengths not worked out")
        self.detail.setRowCount(len(rows))
        for i, r in enumerate(rows):
            vals = (r["db"], r["ld"], r["ld_top"], r["lap"], r["lap_top"], r["ldh"], r["hook"]["bend"],
                    r["hook"]["ext90"], r["tie"]["bend"], r["tie"]["ext135"])
            cells = [r["size"]] + [f"{x * k:.{dec}f}" if x > 0 else "-" for x in vals]
            for j, text in enumerate(cells):
                it = QtWidgets.QTableWidgetItem(text)
                if j:
                    it.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                self.detail.setItem(i, j, it)

    # ------------------------------------------------------------------ keep
    def _settings(self) -> ProjectSettings:
        out = ProjectSettings(**{key: cb.currentText() for key, cb in self.codes.items()})
        for key, cb in self.materials.items():
            setattr(out, key, cb.currentText() if cb.isEnabled() else "")
        return out

    def accept(self):
        m = self.doc.model
        new = self._settings()
        covers = {kind: box.model_value() for kind, box in
                  (("Beam", self.beam), ("Column", self.column), ("Slab", self.slab))}
        on, frame = self.seismic.isChecked(), self.frame.currentData()
        same_cover = all(abs(v - default_cover(m, kind)) < 1e-12 for kind, v in covers.items())
        old = settings(m)
        same_set = all(getattr(new, key) == getattr(old, key) for key in CODES) and \
            all(getattr(new, key) == default_material(m, key) for key in DEFAULT_MATERIALS)
        if same_cover and same_set and on == seismic_on(m) and frame == frame_kind(m):
            super().accept()
            return
        changed = []

        def change(model):
            p = model.design.concrete_frame
            if not same_cover:
                p.beam_cover, p.column_cover, p.slab_cover = covers["Beam"], covers["Column"], covers["Slab"]
            p.seismic, p.seismic_frame = on, frame
            model.design.project = new
            changed.extend(follow_project_cover(model))
        try:
            self.doc.edit_design(change, "design")
        except Exception as exc:  # (a locked reference, the analysis running ...)
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), str(exc))
            return
        if changed:
            self.doc.note(f"Rebar cover: {len(changed)} members updated", "info")
        super().accept()
