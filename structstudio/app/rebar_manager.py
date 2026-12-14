"""Define > Reinforcing Bar Sizes: the bar sizes of the project.

The list is the project's (saved in the model, edited in place: name,
diameter, area).  Catalog... adds sizes from the built-in standards
(TIS 20 / TIS 24, ASTM A615, JIS G3112, EN 10080); Import... reads a CSV
file (name, diameter in mm, optionally area in mm2 and standard); Export...
writes the list in the same format.
"""
from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional

from PySide6 import QtCore, QtGui, QtWidgets

from ..display_units import DisplayUnits
from ..model.properties import RebarSize

COLS = ("Name", "Standard", "Diameter", "Area", "Mass")


def _fmt(v: float, digits: int = 4) -> str:
    """A number of the table as the table reads it back when it is edited: the decimal sign of
    Options > Number Format (CD04, 2026-12-12: shown 1.409 with a decimal comma chosen, the
    last digit changed and read as 1408 in - a bar of 35 763 mm)."""
    from .numbers import format_number
    return format_number(v, f".{digits}g")


def _mass_kg_m(size: RebarSize, units) -> float:
    from ..model.properties import rebar_mass
    return rebar_mass(size, units)[0]


def _mass_text(size: RebarSize, units) -> str:
    """The mass cell: the nominal mass of the size, or the one worked out from its area with
    a * (the note under the table says what the * is)."""
    from ..model.properties import rebar_mass
    mass, nominal = rebar_mass(size, units)
    if nominal:
        from .numbers import format_number
        return format_number(mass, "")
    return _fmt(mass, 3) + " *"


class RebarSizesDialog(QtWidgets.QDialog):
    def __init__(self, doc, parent=None):
        super().__init__(parent)
        self.doc = doc
        self.model = doc.model
        self.du = DisplayUnits.of(self.model)
        self.sizes: Dict[str, RebarSize] = copy.deepcopy(self.model.rebar_sizes)
        self.renames: Dict[str, str] = {}  # first name -> name now (the rebar sets follow on OK)
        # Only the rows that existed at opening have an origin. Importing a new DB20
        # after moving DB20 to Core20 must never redirect the old DB20's references.
        self._origin = {name: name for name in self.sizes}
        self._invalid = {}  # (row, col) -> (typed text, reason)
        self.setWindowTitle("Reinforcing Bar Sizes")
        self.resize(640, 460)
        lay = QtWidgets.QHBoxLayout(self)
        left = QtWidgets.QVBoxLayout()
        self.table = QtWidgets.QTableWidget(0, len(COLS))
        dl, al = self.du.label("section_dim"), self.du.label("section_area")
        self.table.setHorizontalHeaderLabels(["Name", "Standard", f"Diameter [{dl}]", f"Area [{al}]", "Mass [kg/m]"])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.itemChanged.connect(self._edited)
        left.addWidget(self.table, 1)
        self.mass_note = QtWidgets.QLabel("* mass = area × 7850 kg/m³ (no nominal mass)")
        self.mass_note.setStyleSheet("color: #666")
        left.addWidget(self.mass_note)
        self.error = QtWidgets.QLabel("")
        self.error.setTextFormat(QtCore.Qt.PlainText)
        self.error.setStyleSheet("color: #c0392b")
        self.error.setWordWrap(True)
        left.addWidget(self.error)
        lay.addLayout(left, 1)
        side = QtWidgets.QVBoxLayout()
        self.btn_catalog = QtWidgets.QPushButton("Catalog...")
        self.btn_catalog.setToolTip("Add sizes from the standards: TIS 20 / 24, ASTM A615 (SI or inch-pound), JIS G3112, EN 10080")
        self.btn_add = QtWidgets.QPushButton("Add Size")
        self.btn_add.setToolTip("A size of your own (type its name and diameter; area = pi d^2 / 4)")
        self.btn_delete = QtWidgets.QPushButton("Delete")
        self.btn_import = QtWidgets.QPushButton("Import...")
        self.btn_import.setToolTip("CSV: name, diameter (mm) [, area (mm2), mass (kg/m), standard]")
        self.btn_export = QtWidgets.QPushButton("Export...")
        for b, f in ((self.btn_catalog, self.catalog), (self.btn_add, self.add), (self.btn_delete, self.delete),
                     (self.btn_import, self.import_file), (self.btn_export, self.export_file)):
            b.clicked.connect(f)
            side.addWidget(b)
        self.btn_nominal = QtWidgets.QPushButton("Review catalog…")
        self.btn_nominal.setToolTip("Compare a selected size with its original catalog entry")
        self.btn_nominal.clicked.connect(self._review_catalog)
        self.table.itemSelectionChanged.connect(self._review_button)
        side.addWidget(self.btn_nominal)
        side.addStretch(1)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        self.ok_button = bb.button(QtWidgets.QDialogButtonBox.Ok)
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        side.addWidget(bb)
        lay.addLayout(side)
        from ..catalog import rebar_catalog
        self._catalog = {(e.standard, e.name): e for rows in rebar_catalog().values() for e in rows}
        self.refresh()

    # -- table
    def refresh(self, select: Optional[List[str]] = None):
        t = self.table
        t.blockSignals(True)
        t.setRowCount(len(self.sizes))
        for i, s in enumerate(self.sizes.values()):
            differences = self._catalog_fields(s.name)
            vals = (s.name, s.standard or "(user)", _fmt(s.diameter * self.du.factor("section_dim")),
                    _fmt(s.area * self.du.factor("section_area"), 6), _mass_text(s, self.model.units))
            for j, v in enumerate(vals):
                it = t.item(i, j)
                if it is None:
                    it = QtWidgets.QTableWidgetItem()
                    t.setItem(i, j, it)
                bad = self._invalid.get((i, j))
                it.setText(bad[0] if bad else v)
                hint = v
                if j == 2:
                    hint = _fmt(s.diameter * self.du.factor("section_dim"), 15)
                elif j == 3:
                    hint = _fmt(s.area * self.du.factor("section_area"), 15)
                if j >= 2:
                    warning = differences.get(j)
                    it.setIcon(self.style().standardIcon(QtWidgets.QStyle.SP_MessageBoxWarning)
                               if warning else QtGui.QIcon())
                    if warning:
                        hint += f" · Catalog {warning}. Select to review."
                it.setToolTip(bad[1] if bad else hint)
                it.setForeground(QtGui.QBrush(QtGui.QColor("#c0392b")) if bad else QtGui.QBrush())
                it.setData(QtCore.Qt.UserRole, s.name)
                if j in (1, 4):
                    it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
                if j >= 2:
                    it.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        t.resizeColumnsToContents()
        t.blockSignals(False)
        if select:
            t.clearSelection()
            for i in range(t.rowCount()):
                if t.item(i, 0).data(QtCore.Qt.UserRole) in select:
                    t.selectRow(i)
        for button in (self.btn_import, self.btn_catalog, self.btn_add, self.ok_button):
            button.setEnabled(not self._invalid)
        self.btn_delete.setEnabled(bool(self.sizes) and not self._invalid)
        self.btn_export.setEnabled(bool(self.sizes) and not self._invalid)
        self._review_button()
        if self._invalid:
            self.error.setText(next(iter(self._invalid.values()))[1] + " · Correct the red cells before continuing.")
        self.mass_note.setVisible(any(" *" in (t.item(i, 4).text() if t.item(i, 4) else "") for i in range(t.rowCount())))

    def _edited(self, item):
        old = item.data(QtCore.Qt.UserRole)
        s = self.sizes.get(old)
        if s is None:
            return
        txt = item.text().strip()
        key = item.row(), item.column()
        self._invalid.pop(key, None)
        self.error.setText("")
        try:
            if item.column() == 0:
                if not txt:
                    raise ValueError("a size needs a name")
                if txt != old and txt in self.sizes:
                    raise ValueError(f"{txt!r} already exists")
                s.name = txt
                self.sizes = {(txt if k == old else k): v for k, v in self.sizes.items()}
                if old in self._origin:
                    self._origin[txt] = self._origin.pop(old)
                    self.renames = {origin: now for now, origin in self._origin.items() if now != origin}
            elif item.column() == 2:
                d = _positive(txt, "diameter") / self.du.factor("section_dim")
                if not (math.isfinite(d) and d > 0):
                    raise ValueError("diameter must be a finite number > 0")
                area = math.pi * d * d / 4.0
                if not (math.isfinite(area * self.du.factor("section_area")) and area > 0):
                    raise ValueError("diameter must give a finite, positive area")
                # A valid new diameter recomputes this row's area, replacing even
                # uncommitted area text. Keep other cells' validation intact.
                self._invalid.pop((item.row(), 3), None)
                s.diameter, s.area = d, area
                s.standard = ""
                s.mass = None  # (no longer the size of the standard: its mass is worked out)
            elif item.column() == 3:
                a = _positive(txt, "area") / self.du.factor("section_area")
                if not (math.isfinite(a) and a > 0):
                    raise ValueError("area must be a finite number > 0")
                s.area = a
                s.standard = ""
                s.mass = None
        except ValueError as exc:
            self._invalid[key] = (txt, str(exc))
        self.refresh(select=[s.name])

    def selected(self) -> List[str]:
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return [self.table.item(r, 0).data(QtCore.Qt.UserRole) for r in rows]

    def _catalog_fields(self, name):
        """Differences indexed by the field that would change after consent."""
        size = self.sizes.get(name)
        if not size or self._origin.get(name, name) != name:
            return {}
        entry = self._catalog.get((size.standard, name))
        if entry is None:
            return {}
        nominal = entry.rebar_size(self.model.units)
        fields = {}
        if not math.isclose(size.diameter, nominal.diameter, rel_tol=1e-12):
            fields[2] = f"diameter {_fmt(entry.diameter, 12)} mm"
        if not math.isclose(size.area, nominal.area, rel_tol=1e-9):
            fields[3] = f"area {_fmt(entry.area, 12)} mm²"
        # Nominal kg/m is independent of the project's units. An estimate
        # derived from area is not interchangeable with a published mass.
        if size.mass != nominal.mass:
            fields[4] = f"mass {_mass_text(nominal, self.model.units)} kg/m"
        return fields

    def _catalog_difference(self, name):
        if not self._catalog_fields(name):
            return None
        entry = self._catalog[(self.sizes[name].standard, name)]
        return entry, entry.rebar_size(self.model.units)

    def _review_button(self):
        selected = self.selected() if not self._invalid else []
        self.btn_nominal.setEnabled(len(selected) == 1 and bool(self._catalog_difference(selected[0])))

    def _review_catalog(self):
        if self._invalid or len(self.selected()) != 1:
            return
        name, = self.selected()
        pair = self._catalog_difference(name)
        if not pair:
            return
        from ..model.reinforcement import rebar_size_users
        entry, nominal = pair
        users = rebar_size_users(self.model.design, self.model.frames).get(self._origin.get(name), ())
        affected = ", ".join(sorted(users)[:6]) if users else "No recorded assignments"
        if len(users) > 6:
            affected += f" (+{len(users) - 6})"
        before = self.sizes[name]
        mm = self.model.units.factor("length") * 1000
        text = (f"{name} · {entry.standard}\n"
                f"Diameter [mm]   {_fmt(before.diameter * mm, 12)} → {_fmt(entry.diameter, 12)}\n"
                f"Area [mm²]   {_fmt(before.area * mm * mm, 12)} → {_fmt(entry.area, 12)}\n"
                f"Mass [kg/m]   {_mass_text(before, self.model.units)} → {_mass_text(nominal, self.model.units)}\n"
                f"Used by: {affected}\n\n"
                "Use this catalog entry for all references to this size after OK? "
                "Manual dimensions are retained. Check fit, bends and splice lengths again.")
        answer = QtWidgets.QMessageBox.question(
            self, "Review catalog size", text, QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No)
        if answer == QtWidgets.QMessageBox.Yes:
            # Only the catalog fields shown in the confirmation are replaced.
            nominal.notes = before.notes
            self.sizes[name] = nominal
            self.error.clear()
            self.refresh(select=[name])

    # -- actions
    def add(self):
        if self._invalid:
            return
        self.error.clear()
        k = 1
        while f"Bar{k}" in self.sizes:
            k += 1
        name = f"Bar{k}"
        d = 0.012 / self.model.units.factor("length")
        self.sizes[name] = RebarSize(name=name, diameter=d, area=math.pi * d * d / 4.0)
        self.refresh(select=[name])
        row = list(self.sizes).index(name)
        self.table.editItem(self.table.item(row, 0))

    def delete(self):
        if self._invalid:
            return
        from ..model.reinforcement import rebar_size_users
        users = rebar_size_users(self.model.design, self.model.frames)
        names = self.selected()
        for name in names:
            used = users.get(self._origin.get(name))
            if used:
                sample = ", ".join(sorted(used)[:5])
                extra = f" and {len(used) - 5} more" if len(used) > 5 else ""
                self.error.setText(f"{name} is in use by {sample}{extra}. Reassign it first. Nothing was deleted.")
                return
        self.error.clear()
        for name in names:
            self.sizes.pop(name)
            self.renames.pop(self._origin.pop(name, None), None)
        self.refresh()

    def add_entries(self, entries) -> List[str]:
        """Stage the entire selection. Never replace an existing size on name collision."""
        from dataclasses import replace
        if self._invalid:
            return []
        sizes = dict(self.sizes)
        added, conflicts = [], []
        for e in entries:
            s = e.rebar_size(self.model.units)
            values = (s.diameter, s.area, _mass_kg_m(s, self.model.units),
                      s.area * self.du.factor("section_area"), s.diameter * self.du.factor("section_dim"))
            if not all(math.isfinite(x) and x > 0 for x in values):
                self.error.setText(f"{s.name}: invalid after unit conversion. Nothing was imported.")
                return []
            name = s.name
            suffix = next(iter(s.standard.split()), "import")
            count = 0
            while s.name in sizes and sizes[s.name] != s:
                count += 1
                s = replace(s, name=f"{name} ({suffix}{' ' + str(count) if count > 1 else ''})")
            if s.name in sizes:
                continue  # identical entry, including nominal mass and source
            if name != s.name:
                conflicts.append(f"{name} → {s.name}")
            sizes[s.name] = s
            added.append(s.name)
        self.sizes = sizes
        self.error.setText("Existing sizes kept. Added separately: " + ", ".join(conflicts[:4]) +
                           (f" and {len(conflicts)-4} more" if len(conflicts) > 4 else "")
                           if conflicts else "" if added else "No new sizes. Existing entries were kept.")
        self.refresh(select=added)
        return added

    def catalog(self):
        d = RebarCatalogDialog(set(self.sizes), self)
        if d.exec() == QtWidgets.QDialog.Accepted and d.chosen:
            self.add_entries(d.chosen)

    def import_file(self):
        import os
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Import rebar sizes", "", "CSV (*.csv)")
        if not path:
            return
        from ..catalog import read_rebar
        try:
            with open(path, encoding="utf-8-sig") as fh:
                entries = read_rebar(fh.read(), default_standard=os.path.splitext(os.path.basename(path))[0])
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Import rebar sizes", f"{os.path.basename(path)}:\n{exc}")
            return
        self.add_entries(entries)

    def export_file(self):
        if self._invalid:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export rebar sizes", "rebar_sizes.csv", "CSV (*.csv)")
        if not path:
            return
        from . import file_guard
        if file_guard.refuse(self, path, "Export", sidecar=True):  # (never over the open project)
            return
        from ..catalog import rebar_csv
        from ..provenance import atomic_export, provenance, write_sidecar
        try:
            with atomic_export(path, csv_metadata=True) as temp:
                with open(temp, "w", encoding="utf-8", newline="") as fh:
                    fh.write(rebar_csv(list(self.sizes.values()), self.model.units))
                write_sidecar(temp, provenance(self.model, table="Rebar sizes"))
        except (OSError, ValueError) as exc:
            QtWidgets.QMessageBox.warning(self, "Export rebar sizes", str(exc))

    def _ok(self):
        if self._invalid:
            self.table.setCurrentCell(*next(iter(self._invalid)))
            return
        sizes = copy.deepcopy(self.sizes)
        renames = {o: n for o, n in self.renames.items() if o != n and o in self.model.rebar_sizes}
        if sizes != self.model.rebar_sizes or renames:
            def change(m):
                from ..model.reinforcement import rename_rebar_sizes
                m.rebar_sizes = sizes
                # (renamed only: the sets keep their bars - all the names at once, each
                # reference by the name it had: DB20 > TEMP, DB16 > DB20, TEMP > DB16 is a
                # swap, not "everything DB20", CD03)
                rename_rebar_sizes(m.design, renames, m.frames)
            with self.doc.named("Rebar Sizes"):
                self.doc.edit(change)
        self.accept()


def _positive(txt: str, what: str) -> float:
    """A number typed - read by Options > Number Format (a decimal comma or point, thousands
    grouped as the forms read them): finite and > 0, else ValueError naming an example."""
    from .numbers import decimal_sign, parse_number
    import re
    t = str(txt).strip()
    m = re.fullmatch(r"[+-]?(\d{1,3})([.,])(\d{3})", t)
    if m and m.group(2) != decimal_sign():
        # one sign and three digits after it: thousands as the forms read it, a decimal as it
        # may have been meant (1.408 in with a decimal comma is 1408 in) - asked, not guessed
        raise ValueError(f"{what}: {t!r} can be read two ways - type {m.group(1)}{m.group(3)} or "
                         f"{m.group(1)}{decimal_sign()}{m.group(3)}")
    try:
        v = parse_number(txt)
    except ValueError:
        ex = "16,5" if decimal_sign() == "," else "16.5"
        raise ValueError(f"{what}: {txt!r} is not a number (e.g. {ex})") from None
    if not math.isfinite(v) or v <= 0:
        raise ValueError(f"{what} must be a finite number > 0 (not {txt!r})")
    return v


class RebarCatalogDialog(QtWidgets.QDialog):
    """Pick bar sizes of a standard: tick the sizes, Add to project."""

    def __init__(self, existing=(), parent=None):
        super().__init__(parent)
        from ..catalog import rebar_catalog
        self.cat = rebar_catalog()
        self.existing = set(existing)
        self.chosen = []
        self.setWindowTitle("Rebar Catalog")
        self.resize(420, 480)
        lay = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()
        self.standard = QtWidgets.QComboBox()
        self.standard.addItems(list(self.cat))
        form.addRow("Standard", self.standard)
        lay.addLayout(form)
        self.list = QtWidgets.QListWidget()
        lay.addWidget(self.list, 1)
        row = QtWidgets.QHBoxLayout()
        allb = QtWidgets.QPushButton("Select all")
        allb.clicked.connect(lambda: self._tick_all(True))
        noneb = QtWidgets.QPushButton("Clear")
        noneb.clicked.connect(lambda: self._tick_all(False))
        row.addWidget(allb)
        row.addWidget(noneb)
        row.addStretch(1)
        lay.addLayout(row)
        note = QtWidgets.QLabel("Nominal diameter, area and mass per metre as given in the standard.")
        note.setStyleSheet("color: gray")
        note.setWordWrap(True)
        lay.addWidget(note)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.button(QtWidgets.QDialogButtonBox.Ok).setText("Add to project")
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.standard.currentTextChanged.connect(self._fill)
        self._fill()

    def _fill(self, *_):
        self.list.clear()
        for e in self.cat.get(self.standard.currentText(), []):
            mass = "" if e.mass is None else f",  {e.mass:g} kg/m"
            it = QtWidgets.QListWidgetItem(f"{e.name}   Ø {e.diameter:g} mm,  {e.area:g} mm²{mass}")
            it.setData(QtCore.Qt.UserRole, e.name)
            it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.Checked if e.name in self.existing else QtCore.Qt.Unchecked)
            self.list.addItem(it)

    def _tick_all(self, on: bool):
        for i in range(self.list.count()):
            self.list.item(i).setCheckState(QtCore.Qt.Checked if on else QtCore.Qt.Unchecked)

    def _ok(self):
        names = {self.list.item(i).data(QtCore.Qt.UserRole) for i in range(self.list.count())
                 if self.list.item(i).checkState() == QtCore.Qt.Checked}
        self.chosen = [e for e in self.cat.get(self.standard.currentText(), []) if e.name in names]
        self.accept()
