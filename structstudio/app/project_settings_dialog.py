"""Define > Project Settings (2026-12-10): the project's global settings on one window -

- Project: its information (Project Information... opens it);
- Units: the project's default units, in detail as Options > Display Units (the units button
  in the lower right switches back to them);
- Standards: the codes the project is designed to (each says what in the program uses it);
- Materials: the materials a new section / new bars start from;
- Rebar: the covers members follow unless given their own, and the development / lap lengths
  and hooks for the default materials by the standard chosen (ACI 318-19 or 318-14) - a value
  typed over is the bar size's own (by hand, for every member), a picture shows what each
  value measures;
- Seismic: closer stirrups / ties at member ends, and the frame.

Design > Concrete Frame Design > View/Revise Preferences opens it on Rebar
(``ConcretePrefsDialog``)."""
from __future__ import annotations

import math

from PySide6 import QtCore, QtGui, QtWidgets

from ..display_units import DisplayUnits
from ..model.project_settings import (CODES, DEFAULT_MATERIALS, DETAIL_CODES, DETAIL_KEYS, LOCAL_LAW_NOTES,
                                      LOCAL_LAWS, ProjectSettings, law_details, local_law_provisions,
                                      default_material, detailing_code, detailing_rows, materials_of,
                                      own_lengths, project_units, settings)
from ..model.reinforcement import LAP_MAX_DB
from ..model.rebar_defaults import default_cover, follow_project_cover
from ..model.seismic import FRAMES, frame_kind, seismic_on
from .fit import install, scroll_page
from .reinforcement_dialogs import LengthBox

PAGES = ("Project", "Units", "Standards", "Materials", "Rebar", "Seismic")
CODE_TITLES = {"concrete_code": "Concrete", "steel_code": "Steel", "cold_formed_code": "Cold-formed steel",
               "wind_code": "Wind loads", "seismic_code": "Seismic loads"}
DETAIL_COLS = ("Bar", "db") + tuple(t for _k, t in DETAIL_KEYS)
OWN_COLOR = QtGui.QColor(0, 90, 200)
_HOOK_FIELDS = {"hook_bend": "hook_status", "ext90": "hook_status", "tie_bend": "tie_status",
                "ext135": "tie_status"}


def _grey(text: str) -> QtWidgets.QLabel:
    lab = QtWidgets.QLabel(text)
    lab.setEnabled(False)
    lab.setWordWrap(True)
    return lab


class ProjectSettingsDialog(QtWidgets.QDialog):
    def __init__(self, doc, parent=None, page: str = "Project", apply_units=None, define_materials=None):
        super().__init__(parent)
        self.doc, m = doc, doc.model
        # (switching the model's units: the main window's, which also logs; else the document's)
        self._apply_units = apply_units or (lambda u, d: doc.change_units(u, d))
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
        self.stack.addWidget(scroll_page(w))  # (a small screen: the page scrolls, OK / Cancel stay)

        # -- Units (the project's default)
        from .units_ui import UnitsEditor
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        pu = project_units(m)
        self._units_set = pu is not None
        u0, d0 = pu if pu else (m.units, dict(m.display_units or {}))
        self.units = UnitsEditor(u0, d0, w, original=m.units)
        v.addWidget(self.units, 1)
        row = QtWidgets.QHBoxLayout()
        self.units_now = QtWidgets.QCheckBox("Switch the model to these now")
        # (a model working in other units than the project's default stays in them when OK is
        # pressed for something else: switched when the units here are changed, or this ticked)
        self.units_now.setChecked(u0 == m.units and d0 == dict(m.display_units or {}))
        self.units.changed.connect(lambda: self.units_now.setChecked(True))
        use = QtWidgets.QPushButton("Use current")
        use.setAutoDefault(False)
        use.clicked.connect(lambda: self.units.set_units(m.units, dict(m.display_units or {})))
        row.addWidget(self.units_now)
        row.addStretch(1)
        row.addWidget(use)
        v.addLayout(row)
        v.addWidget(_grey("The units button (lower right) switches back to these."))
        self.stack.addWidget(scroll_page(w))  # (a small screen: the page scrolls, OK / Cancel stay)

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
        law = QtWidgets.QGroupBox("Local regulations (optional)")
        lv = QtWidgets.QVBoxLayout(law)
        row = QtWidgets.QHBoxLayout()
        self.local_laws = [dict(d, provisions=[list(r) for r in d.get("provisions", [])])
                           for d in (getattr(s, "local_laws", None) or [])]
        row.addWidget(QtWidgets.QLabel("Also meet (tick any):"))
        row.addStretch(1)
        self.law_view = QtWidgets.QPushButton("Values...")
        self.law_view.setToolTip("What each provision sets (double-click a row)")
        self.law_view.clicked.connect(lambda: self._view_law(self.law_table.currentRow()))
        self.law_add, self.law_edit, self.law_remove = (QtWidgets.QPushButton(t) for t in ("Add...", "Edit...", "Remove"))
        for b in (self.law_view, self.law_add, self.law_edit, self.law_remove):
            b.setAutoDefault(False)
            row.addWidget(b)
        self.law_add.clicked.connect(lambda: self._edit_law(None))
        self.law_edit.clicked.connect(lambda: self._edit_law(self._law_name()))
        self.law_remove.clicked.connect(self._remove_law)
        lv.addLayout(row)
        laws = QtWidgets.QHBoxLayout()
        self.law_list = QtWidgets.QListWidget()
        self.law_list.setFixedWidth(170)
        laws.addWidget(self.law_list)
        self.law_table = QtWidgets.QTableWidget(0, 3)
        self.law_table.setHorizontalHeaderLabels(["Clause", "Sets", "Used"])
        self.law_table.verticalHeader().setVisible(False)
        self.law_table.verticalHeader().setDefaultSectionSize(self.fontMetrics().height() + 6)
        self.law_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.law_table.setTabKeyNavigation(False)  # (read only: Tab goes on to the next field, the arrows move in it)
        self.law_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.law_table.horizontalHeader().setStretchLastSection(True)
        self.law_table.setFixedHeight(self.law_table.horizontalHeader().sizeHint().height()
                                      + 5 * (self.fontMetrics().height() + 6) + 4)
        laws.addWidget(self.law_table, 1)
        lv.addLayout(laws)
        self.law_note = _grey("")
        lv.addWidget(self.law_note)
        self._fill_laws(list(getattr(s, "also_meet", None) or []))
        self.law_list.currentRowChanged.connect(lambda *_a: self._show_law())
        self.law_list.itemDoubleClicked.connect(lambda *_a: self._view_law(0))
        self.law_table.cellDoubleClicked.connect(lambda r, _c: self._view_law(r))
        f.addRow(law)
        self.stack.addWidget(scroll_page(w))  # (a small screen: the page scrolls, OK / Cancel stay)

        # -- Materials (the form, and beside it the way to Define > Material Properties)
        w = QtWidgets.QWidget()
        mh = QtWidgets.QHBoxLayout(w)
        f = QtWidgets.QFormLayout()
        mh.addLayout(f, 1)
        side = QtWidgets.QVBoxLayout()
        mh.addLayout(side)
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
        self.define_mats = QtWidgets.QPushButton("Define Materials...")
        self.define_mats.setAutoDefault(False)
        self.define_mats.setEnabled(define_materials is not None)
        self.define_mats.clicked.connect(self._define_materials)
        self._define_cb = define_materials
        side.addWidget(self.define_mats)
        side.addStretch(1)
        self.stack.addWidget(scroll_page(w))  # (a small screen: the page scrolls, OK / Cancel stay)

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
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("By"))
        self.detail_code = QtWidgets.QComboBox()
        self.detail_code.addItems(list(DETAIL_CODES))
        self.detail_code.setCurrentText(detailing_code(m))
        top.addWidget(self.detail_code)
        self.detail_basis = _grey("")
        top.addWidget(self.detail_basis, 1)
        self.reset_own = QtWidgets.QPushButton("Reset all")
        self.reset_own.setAutoDefault(False)
        self.reset_own.setToolTip("Restore default values for all sizes. Clear a single cell to reset only that value.")
        self.reset_own.clicked.connect(self._reset_own)
        top.addWidget(self.reset_own)
        self.show_pic = QtWidgets.QCheckBox("Picture")
        self.show_pic.setChecked(True)
        top.addWidget(self.show_pic)
        bv.addLayout(top)
        self.hook_note = QtWidgets.QLabel()
        self.hook_note.setTextFormat(QtCore.Qt.PlainText)
        self.hook_note.setWordWrap(True)
        self.hook_note.setAccessibleName("Hook size and review")
        bv.addWidget(self.hook_note)
        mid = QtWidgets.QHBoxLayout()
        self.detail = QtWidgets.QTableWidget(0, len(DETAIL_COLS))
        self.detail.setHorizontalHeaderLabels(list(DETAIL_COLS))
        self.detail.verticalHeader().setVisible(False)
        self.detail.verticalHeader().setDefaultSectionSize(self.fontMetrics().height() + 6)
        self.detail.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.detail.setEditTriggers(QtWidgets.QAbstractItemView.DoubleClicked |
                                    QtWidgets.QAbstractItemView.EditKeyPressed |
                                    QtWidgets.QAbstractItemView.AnyKeyPressed)
        mid.addWidget(self.detail, 1)
        from .detail_pictures import DetailPicture
        self.picture = DetailPicture()
        mid.addWidget(self.picture)
        self.show_pic.toggled.connect(self.picture.setVisible)
        bv.addLayout(mid, 1)
        self.detail_note = _grey("")
        bv.addWidget(self.detail_note)
        self.detail_error = QtWidgets.QLabel("")  # (what was typed and is not a length: said, P04)
        self.detail_error.setTextFormat(QtCore.Qt.PlainText)
        self.detail_error.setStyleSheet("color: #c0392b")
        self.detail_error.setWordWrap(True)
        self.detail_error.hide()
        bv.addWidget(self.detail_error)
        # a lap typed by hand for a bar that may not be lapped: said here, before OK (P-I)
        self.lap_warn = QtWidgets.QLabel("")
        self.lap_warn.setTextFormat(QtCore.Qt.PlainText)
        self.lap_warn.setStyleSheet("color: #c0392b")
        self.lap_warn.setWordWrap(True)
        self.lap_warn.hide()
        bv.addWidget(self.lap_warn)
        v.addWidget(box, 1)
        self.stack.addWidget(scroll_page(w))  # (a small screen: the page scrolls, OK / Cancel stay)
        self.own = {k: dict(vv) for k, vv in own_lengths(m).items()}
        self._rows = []
        self.detail_code.currentTextChanged.connect(self._fill_detail)
        for key in ("concrete_frame", "rebar"):
            self.materials[key].currentTextChanged.connect(self._fill_detail)
        self.detail.itemChanged.connect(self._typed)
        self.detail.currentCellChanged.connect(lambda r, c, *_a: self._picture(r, c))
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
        self.stack.addWidget(scroll_page(w))  # (a small screen: the page scrolls, OK / Cancel stay)

        self.pages.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.open_page(page)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.resize(1000, 560)
        install(self, grow=False)  # (never larger than the screen it is on - U07, 2026-12-12)

    # ------------------------------------------------------------------ pages
    def open_page(self, page: str):
        self.pages.setCurrentRow(PAGES.index(page) if page in PAGES else 0)

    # ------------------------------------------------------------------ local regulations
    def _law_name(self) -> str:
        """The regulation picked in the list (its provisions shown), "" none."""
        it = self.law_list.currentItem()
        return it.text() if it is not None else ""

    def also_meet(self) -> list:
        return [self.law_list.item(i).text() for i in range(self.law_list.count())
                if self.law_list.item(i).checkState() == QtCore.Qt.Checked]

    def _fill_laws(self, ticked: list, current: str = ""):
        names = list(LOCAL_LAWS) + [d["name"] for d in self.local_laws if d["name"] not in LOCAL_LAWS]
        self.law_list.blockSignals(True)
        self.law_list.clear()
        for n in names:
            it = QtWidgets.QListWidgetItem(n)
            it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.Checked if n in ticked else QtCore.Qt.Unchecked)
            self.law_list.addItem(it)
        pick = current if current in names else next((n for n in ticked if n in names), names[0] if names else "")
        if pick:
            self.law_list.setCurrentRow(names.index(pick))
        self.law_list.blockSignals(False)
        self._show_law()

    def _show_law(self):
        name = self._law_name()
        rows = local_law_provisions(self.doc.model, name, self.local_laws) if name else []
        self.law_table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            for j, text in enumerate(r):
                self.law_table.setItem(i, j, QtWidgets.QTableWidgetItem(str(text)))
        own = bool(name) and name not in LOCAL_LAWS
        self.law_view.setEnabled(bool(rows))
        self.law_edit.setEnabled(own)
        self.law_remove.setEnabled(own)
        if own:
            self.law_note.setText("Your own: kept for the record - the program reads no values from it yet.")
        else:
            self.law_note.setText(f"Ticked: the strictest governs; where all are silent, the standard.  None of "
                                  f"these sets a value the program uses yet.  {LOCAL_LAW_NOTES.get(name, '')}")

    def _view_law(self, row: int = 0):
        """The values the regulation picked sets, provision by provision (``row`` shown first)."""
        name = self._law_name()
        details = law_details(self.doc.model, name, self.local_laws) if name else []
        if details:
            LawValuesDialog(name, details, max(0, row), LOCAL_LAW_NOTES.get(name, ""), self).exec()

    def _edit_law(self, name):
        d = next((x for x in self.local_laws if x["name"] == name), None) if name else None
        taken = set(LOCAL_LAWS) | {x["name"] for x in self.local_laws if x is not d}
        dlg = LocalLawDialog(d, taken, self)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        new = dlg.result_law()
        ticked = self.also_meet()
        if d is None:
            self.local_laws.append(new)
            ticked.append(new["name"])  # (a new one: taken)
        else:
            self.local_laws[self.local_laws.index(d)] = new
            ticked = [new["name"] if n == d["name"] else n for n in ticked]
        self._fill_laws(ticked, new["name"])

    def _remove_law(self):
        name = self._law_name()
        self.local_laws = [x for x in self.local_laws if x["name"] != name]
        self._fill_laws([n for n in self.also_meet() if n != name])

    def _define_materials(self):
        """Define > Material Properties from here; then the lists show the materials as they are now."""
        keep = {key: cb.currentText() for key, cb in self.materials.items()}
        self._define_cb()
        m = self.doc.model
        for key, cb in self.materials.items():
            names = materials_of(m, key)
            cb.blockSignals(True)
            cb.clear()
            cb.addItems(names)
            cb.setEnabled(bool(names))
            if names:
                cb.setCurrentText(keep[key] if keep[key] in names else default_material(m, key))
            cb.blockSignals(False)
        self._fill_detail()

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
            with self.doc.named("Project Information"):
                self.doc.edit_design(lambda m: [setattr(m.info, key, val) for key, val in v.items()])
        except Exception as exc:  # (a locked reference, the analysis running ...)
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), str(exc))
            return
        self._show_info()

    def _fill_detail(self, *_a):
        m = self.doc.model
        conc = self.materials["concrete_frame"].currentText() or None
        bar = self.materials["rebar"].currentText() or None
        code = self.detail_code.currentText()
        self._rows = rows = detailing_rows(m, conc, bar, code, self.own)
        k = self._show
        dec = 0 if k >= 1000 else 1 if k >= 100 else 3
        from .numbers import format_number
        self._fmt = lambda x: format_number(x * k, f".{dec}f") if x and x > 0 else "-"
        self._fmt_own = lambda x: format_number(x * k, ".12g") if x and x > 0 else "-"
        if rows and rows[0]["fc"] > 0 and rows[0]["fy"] > 0:
            self.detail_basis.setText(f"{conc} (f'c {rows[0]['fc']:.0f} MPa) · {bar} (fy {rows[0]['fy']:.0f} MPa) · "
                                      f"{self._unit}")
        else:
            self.detail_basis.setText("f'c or fy not given")
        clause = ("ld 25.4.2.2 · ldh 25.4.3.1 (factors 1.0)" if code == "ACI 318-14"
                  else "ld 25.4.2.3 · ldh 25.4.3.1 (ψr 1.6, ψo 1.25)")
        self.detail_note.setText(f"{code}: {clause} · lap B 25.5.2.  "
                                 "Review flagged hooks before use. Double-click to enter a checked dimension "
                                 "for all members. Blue bold = by hand. Clear to restore the default.")
        self.detail.blockSignals(True)
        self.detail.setRowCount(len(rows))
        # Keep the actual diameter and hook dimensions visible. Whole mm hid
        # the difference between e.g. 25.500 and 25.501 mm (DS02).
        for i, r in enumerate(rows):
            cells = [r["size"], self._fmt_own(r["db"])]
            for key, _ in DETAIL_KEYS:
                fmt = self._fmt_own if key in r["own"] or key in _HOOK_FIELDS else self._fmt
                cells.append(fmt(r[key]))
            for j, text in enumerate(cells):
                # Keep indexes and the active editor intact. A queued rebuild that
                # reselected the previous cell moved the next keystroke back onto it.
                it = self.detail.item(i, j)
                if it is None:
                    it = QtWidgets.QTableWidgetItem()
                    self.detail.setItem(i, j, it)
                it.setText(text)
                if j < 2:
                    it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
                else:
                    it.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                    key = DETAIL_KEYS[j - 2][0]
                    if key in r["own"]:
                        # Keep manual values legible in the Windows dark palette.
                        it.setForeground(QtGui.QColor("#79bfff") if self.palette().base().color().lightness() < 128
                                         else OWN_COLOR)
                        f = it.font()
                        f.setBold(True)
                        it.setFont(f)
                        it.setToolTip(f"By hand · {code}: {self._fmt(r['code'][key])}")
                    else:
                        it.setForeground(QtGui.QBrush())
                        it.setFont(self.detail.font())
                        it.setToolTip(code)
                    if key in _HOOK_FIELDS:
                        status = r[_HOOK_FIELDS[key]]
                        label = self._hook_label(r, key)
                        it.setToolTip(label)
                        it.setData(QtCore.Qt.AccessibleDescriptionRole, label)
                        # One marker per affected hook, plus any short extension.
                        mark = (key.endswith("_bend") and status["review"]
                                or key in status["below"] or key in status["below_estimate"])
                        it.setIcon(self.style().standardIcon(QtWidgets.QStyle.SP_MessageBoxWarning)
                                   if mark else QtGui.QIcon())
                    elif key in ("lap", "lap_top"):
                        alert = self._lap_alert(r)
                        it.setIcon(self.style().standardIcon(QtWidgets.QStyle.SP_MessageBoxWarning)
                                   if alert else QtGui.QIcon())
                        if alert:
                            it.setToolTip(it.toolTip() + "\n" + alert)
                        it.setData(QtCore.Qt.AccessibleDescriptionRole, it.toolTip())
        count = sum(map(len, self.own.values()))
        self.reset_own.setText(f"Reset all ({count})")
        self.reset_own.setEnabled(bool(count))
        barred = [r["size"] for r in rows if r["db"] > LAP_MAX_DB + 1e-9 and ({"lap", "lap_top"} & set(r["own"]))]
        self.lap_warn.setText("Lap by hand: " + ", ".join(barred) + " - no lap above No. 36 "
                              "(ACI 318-19 25.5.1.1). Use a mechanical or welded splice." if barred else "")
        self.lap_warn.setVisible(bool(barred))
        self.detail_error.hide()
        if barred:
            self.detail_error.setText("Manual tension lap applied despite the restriction. Review these splices before use.")
            self.detail_error.show()
        elif any("ld" in r["own"] and {"ld_top", "lap", "lap_top"}.intersection(r["own"]) for r in rows):
            self.detail_error.setText("Manual lengths are independent. Changing ld does not update other manual values.")
            self.detail_error.show()
        self.detail.blockSignals(False)
        self._picture(max(0, self.detail.currentRow()), max(2, self.detail.currentColumn()))

    @staticmethod
    def _lap_alert(row):
        if row["db"] > LAP_MAX_DB + 1e-9:
            return "No lap above No. 36 (ACI 318-19 25.5.1.1). Review any manual tension lap."
        return ""

    def _hook_label(self, row, key):
        """The same size and source in the visible message and cell's tooltip."""
        group = _HOOK_FIELDS.get(key, "hook_status")
        tie = group == "tie_status"
        status = row[group]
        bend = "tie_bend" if tie else "hook_bend"
        db = row["db"]
        geometry = "Tie" if tie else "Hook"
        parts = [f"{row['size']} ({db * 1000:.12g} mm)"]
        if status["number"] is not None:
            parts.append(f"ACI 318M-19 No. {status['number']}")
        if key in ("lap", "lap_top") and self._lap_alert(row):
            parts.append(self._lap_alert(row))
        if status["note"]:
            parts.append(status["note"].rstrip("."))
        if bend not in status["manual"] and db > 0:
            assumed = status["number"] is None or (tie and status["number"] > 25)
            source = "by diameter only" if assumed else "Table 25.3.2" if tie else "Table 25.3.1"
            parts.append(f"{geometry} bend {row[bend] / db:g}db ({source})")
        if status["manual"]:
            parts.append("Set by hand: " + ", ".join(dict(DETAIL_KEYS)[k] for k in status["manual"]))
            if status["below"]:
                parts.extend(f"{dict(DETAIL_KEYS)[k]} minimum {self._fmt_own(row['code'][k])} {self._unit}"
                             for k in status["below"])
            parts.extend(f"{dict(DETAIL_KEYS)[k]} estimate {self._fmt_own(row['code'][k])} {self._unit}"
                         for k in status["below_estimate"])
        return " · ".join(parts)

    def _picture(self, row: int, col: int):
        if not self._rows or row < 0 or row >= len(self._rows):
            self.hook_note.clear()
            return
        r = self._rows[row]
        key = DETAIL_KEYS[max(0, col - 2)][0] if col >= 2 else "ld"
        values = {k: self.detail.item(row, j).text() for j, (k, _) in enumerate(DETAIL_KEYS, start=2)}
        status = r[_HOOK_FIELDS.get(key, "hook_status")]
        self.hook_note.setText(self._hook_label(r, key))
        self.picture.show_value(key, r["size"], values, r["own"], review=status["review"])

    def _typed(self, item: QtWidgets.QTableWidgetItem):
        """A value typed over the code's: the bar size's own (m); empty, "-" or 0: restore the default."""
        row, col = item.row(), item.column()
        if col < 2 or row >= len(self._rows):
            return
        size, key = self._rows[row]["size"], DETAIL_KEYS[col - 2][0]
        raw = item.text().strip()
        from .numbers import parse_number
        import re
        # Only an explicit clear command or a written zero clears a manual value.
        # In particular "+" and "." are incomplete input, and underflow is not zero.
        zero = raw in ("", "-") or re.fullmatch(r"[+-]?(?:0+(?:[.,]0*)?|[.,]0+)", raw) is not None
        try:
            v = 0.0 if zero else parse_number(raw) / self._show
        except ValueError:
            v = None
        if v is not None and (not math.isfinite(v) or v < 0):  # (inf, 1e309, NaN: not lengths)
            v = None
        if v is not None and not zero and v < 1e-6:
            # a number that is not written as zero and is nothing (1e-400, 1e-30): a slip of the
            # hand - not "empty", which would throw away the length given before (P04)
            v = None
        if v is None:  # (not a length: back as it was - a length given before is kept - and said)
            title = DETAIL_KEYS[col - 2][1] if len(DETAIL_KEYS[col - 2]) > 1 else key
            self._fill_detail()
            self.detail_error.setText(f"{size}, {title}: {raw!r} is not a length - the value was kept. "
                                      "Type a number > 0, or leave it empty for the default.")
            self.detail_error.show()
            return
        self.detail_error.hide()
        mine = self.own.setdefault(size, {})
        # A manual hook dimension stays explicit even if it happens to
        # match the estimate. Clearing the cell restores automatic sizing.
        if v > 0 and (key in _HOOK_FIELDS or abs(v - self._rows[row]["code"][key]) > 1e-9):
            mine[key] = v
        else:
            mine.pop(key, None)
        if not mine:
            self.own.pop(size, None)
        self._fill_detail()
        if re.fullmatch(r"[+-]?[1-9]\d{0,2}[,.]\d{3}", raw) and self.detail_error.isHidden():
            from .numbers import decimal_sign
            self.detail_error.setText(f"{size}: {raw} read as {self._fmt_own(v)} {self._unit} "
                                      f"(decimal sign {decimal_sign()}). Check the length before OK.")
            self.detail_error.show()

    def _reset_own(self):
        count = sum(map(len, self.own.values()))
        if count > 1:
            names = ", ".join(list(self.own)[:6]) + ("…" if len(self.own) > 6 else "")
            answer = QtWidgets.QMessageBox.question(
                self, "Reset all manual lengths?",
                f"Replace {count} values with defaults for {names}?\n"
                "To reset just one value, clear that cell instead.",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No)
            if answer != QtWidgets.QMessageBox.Yes:
                return
        self.own = {}
        self._fill_detail()

    # ------------------------------------------------------------------ keep
    def _settings(self) -> ProjectSettings:
        m = self.doc.model
        out = ProjectSettings(**{key: cb.currentText() for key, cb in self.codes.items()})
        for key, cb in self.materials.items():
            setattr(out, key, cb.currentText() if cb.isEnabled() else "")
        out.also_meet = self.also_meet()
        out.local_laws = [dict(d, provisions=[list(r) for r in d["provisions"]]) for d in self.local_laws]
        out.detailing_code = self.detail_code.currentText()
        out.detailing_own = {k: dict(v) for k, v in self.own.items() if v}
        u, d = self.units.units(), self.units.display()
        # (no default yet and the units left as the model's: still none - nothing chosen)
        if self._units_set or u != m.units or d != dict(m.display_units or {}):
            out.units, out.display_units = u.text, d
        return out

    def accept(self):
        m = self.doc.model
        new = self._settings()
        covers = {kind: box.model_value() for kind, box in
                  (("Beam", self.beam), ("Column", self.column), ("Slab", self.slab))}
        on, frame = self.seismic.isChecked(), self.frame.currentData()
        same_cover = all(abs(v - default_cover(m, kind)) < 1e-12 for kind, v in covers.items())
        bad = self.units.problem()
        if bad:
            self.open_page("Units")
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), bad)
            return
        old = settings(m)
        same_set = all(getattr(new, key) == getattr(old, key) for key in CODES) and \
            all(getattr(new, key) == default_material(m, key) for key in DEFAULT_MATERIALS) and \
            new.detailing_code == detailing_code(m) and new.detailing_own == own_lengths(m) and \
            new.units == old.units and new.display_units == dict(old.display_units or {}) and \
            new.also_meet == list(getattr(old, "also_meet", None) or []) and \
            new.local_laws == list(getattr(old, "local_laws", None) or [])
        u, d = self.units.units(), self.units.display()
        switch = self.units_now.isChecked() and (u != m.units or d != dict(m.display_units or {}))
        if same_cover and same_set and on == seismic_on(m) and frame == frame_kind(m) and not switch:
            super().accept()
            return
        changed, conflicts = [], []
        previous = {kind: default_cover(m, kind) for kind in ("Beam", "Column")}

        def change(model):
            p = model.design.concrete_frame
            if not same_cover:
                p.beam_cover, p.column_cover, p.slab_cover = covers["Beam"], covers["Column"], covers["Slab"]
            p.seismic, p.seismic_frame = on, frame
            model.design.project = new
            changed.extend(follow_project_cover(model, previous=previous, conflicts=conflicts))
        try:
            with self.doc.named("Project Settings"):
                self.doc.edit_design(change, "design")
        except Exception as exc:  # (a locked reference, the analysis running ...)
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), str(exc))
            return
        if changed:
            self.doc.note(f"Rebar cover: {len(changed)} members updated", "info")
        if conflicts:
            self.doc.note("Stored cover differs from project, preserved for review in Rebar: "
                          + ", ".join(conflicts[:10]), "warning")
        if switch:  # (a step of its own: every value converted, results kept)
            try:
                self._apply_units(u, d)
            except Exception as exc:
                QtWidgets.QMessageBox.warning(self, self.windowTitle(), str(exc))
        super().accept()


class LocalLawDialog(QtWidgets.QDialog):
    """A regulation of the user's own: its name and its provisions (clause, what it sets, note)."""

    def __init__(self, law=None, taken=(), parent=None):
        super().__init__(parent)
        self.setWindowTitle("Local Regulation")
        self.taken = set(taken)
        lay = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()
        self.name = QtWidgets.QLineEdit((law or {}).get("name", ""))
        form.addRow("Name", self.name)
        lay.addLayout(form)
        rows = (law or {}).get("provisions", []) or [["", "", "", ""]]
        self.table = QtWidgets.QTableWidget(len(rows), 4)
        self.table.setHorizontalHeaderLabels(["Clause", "Sets", "Note", "Values"])
        self.table.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(3, QtWidgets.QHeaderView.Stretch)
        for i, r in enumerate(rows):
            for j, text in enumerate((list(r) + ["", "", "", ""])[:4]):
                it = QtWidgets.QTableWidgetItem(str(text).replace("\n", "; "))
                self.table.setItem(i, j, it)
        self.table.horizontalHeaderItem(3).setToolTip("item = value; item = value ...")
        lay.addWidget(self.table, 1)
        btns = QtWidgets.QHBoxLayout()
        add, delete = QtWidgets.QPushButton("Add Row"), QtWidgets.QPushButton("Delete Row")
        for b in (add, delete):
            b.setAutoDefault(False)
            btns.addWidget(b)
        btns.addStretch(1)
        add.clicked.connect(lambda: self.table.insertRow(self.table.rowCount()))
        delete.clicked.connect(lambda: self.table.removeRow(max(0, self.table.currentRow()))
                               if self.table.rowCount() else None)
        lay.addLayout(btns)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.resize(760, 380)

    def result_law(self) -> dict:
        rows = []
        for i in range(self.table.rowCount()):
            r = [(self.table.item(i, j).text().strip() if self.table.item(i, j) else "") for j in range(4)]
            r[3] = "\n".join(x.strip() for x in r[3].split(";") if x.strip())  # (one value per line)
            if any(r):
                rows.append(r)
        return {"name": self.name.text().strip(), "provisions": rows}

    def accept(self):
        name = self.name.text().strip()
        if not name or name in self.taken:
            QtWidgets.QMessageBox.warning(self, self.windowTitle(),
                                          "Give it a name not used yet." if name else "Give it a name.")
            return
        super().accept()


class LawValuesDialog(QtWidgets.QDialog):
    """The values a regulation sets: each provision with its items, values and notes, as the
    regulation writes them (read only)."""

    def __init__(self, name: str, details: list, row: int = 0, note: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"{name} - Values")
        lay = QtWidgets.QVBoxLayout(self)
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderLabels(["Provision / item", "Value", "Note"])
        self.tree.setAlternatingRowColors(True)
        pick = None
        for i, (clause, what, used, values) in enumerate(details):
            top = QtWidgets.QTreeWidgetItem([f"{clause} - {what}", "", used])
            f = top.font(0)
            f.setBold(True)
            top.setFont(0, f)
            for item, value, n in values:
                top.addChild(QtWidgets.QTreeWidgetItem([item, value, n]))
            if not values:
                top.addChild(QtWidgets.QTreeWidgetItem(["(no values here)", "", ""]))
            self.tree.addTopLevelItem(top)
            if i == row:
                pick = top
        self.tree.expandAll()
        for c in range(3):
            self.tree.resizeColumnToContents(c)
        if pick is not None:
            self.tree.setCurrentItem(pick)
            self.tree.scrollToItem(pick, QtWidgets.QAbstractItemView.PositionAtTop)
        lay.addWidget(self.tree, 1)
        if note:
            lay.addWidget(_grey(note))
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.resize(820, 560)
