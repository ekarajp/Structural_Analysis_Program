"""Define / Assign dialogs for the desktop app."""
from __future__ import annotations

import copy as _copy
import dataclasses
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from PySide6 import QtCore, QtGui, QtWidgets

from .numbers import format_number, parse_number

from ..model import FIXED, FrameSection, Model, ModelError, PINNED, ShellSection
from ..model.loads import LinearStaticCase, LoadCombination, LoadPattern, ModalCase
from ..model.objects import GridLine, Story
from .document import Document
from .fit import FitsScreen
from .panels import _parse
from .templates import new_building

FREE6 = (False, False, False, False, False, False)


# ------------------------------------------------------------ generic form
class DataclassForm(QtWidgets.QWidget):
    """Editable form for a dataclass instance (simple fields only)."""

    def __init__(self, obj=None, skip: Sequence[str] = (), parent=None, model: Optional[Model] = None,
                 tables: Optional[dict] = None):
        super().__init__(parent)
        self.form = QtWidgets.QFormLayout(self)
        self.form.setFormAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)  # (rows packed at the top)
        self.editors: Dict[str, QtWidgets.QWidget] = {}
        self.obj = None
        self.skip = set(skip)
        # the model (and the definition tables being edited) for the name / scale tables
        self.model, self.tables = model, (tables or {})
        if obj is not None:
            self.set_object(obj)

    def set_object(self, obj):
        from .panels import PropertyPanel
        while self.form.rowCount():
            self.form.removeRow(0)
        self.editors.clear()
        self.obj = obj
        from .panels import field_unit, scaled
        self.scales = {}
        from .panels import ShowIf, field_editor, field_label
        from .symbols import rich
        self.labels = {}
        # the colour and the notes (a tall box) close the form, whatever their place in the class
        fields = sorted(dataclasses.fields(obj), key=lambda f: 2 if (f.metadata.get("multiline") or f.name == "notes")
                        else 1 if f.metadata.get("color") else 0)
        for f in fields:
            if f.name in self.skip:
                continue
            value = getattr(obj, f.name)
            k, unit = field_unit(obj, f)  # shown in the display units (Options > Display Units)
            editor = field_editor(obj, f, value, k, self.model, self.tables)
            if editor is None or isinstance(editor, QtWidgets.QLabel):
                continue
            self.editors[f.name] = editor
            self.scales[f.name] = (k, editor.text() if isinstance(editor, QtWidgets.QLineEdit) else None)
            self.labels[f.name] = field_label(f, None)
            auto = f.metadata.get("auto")
            if auto and isinstance(editor, QtWidgets.QLineEdit):
                editor.setPlaceholderText(f"auto: {auto}")  # (blank = that value)
            lab = QtWidgets.QLabel(rich(field_label(f, unit)))
            lab.setTextFormat(QtCore.Qt.RichText)
            self.form.addRow(lab, editor)
        self.form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows if any(getattr(e, "wide", False) for e in self.editors.values())
                                   else QtWidgets.QFormLayout.DontWrapRows)
        self.show_if = ShowIf(self.form, obj, self.editors)
        self._type_defaults_hook(obj)
        self._auto_values_hook(obj)
        self._control_unit_hook(obj)

    def _control_unit_hook(self, obj):
        """(24 Dec 2026, Codex X2) A nonlinear static case: the target's unit follows the control direction - a length for UX, UY,
        UZ, radians for RX, RY, RZ.  The number typed stays: it is of the direction now chosen."""
        dof, target = self.editors.get("monitored_dof"), self.editors.get("target_displacement")
        if not hasattr(obj, "field_quantity") or dof is None or target is None:
            return
        from .panels import field_label, field_unit
        from .symbols import rich
        f = next(x for x in dataclasses.fields(obj) if x.name == "target_displacement")

        def changed(*_):
            probe = dataclasses.replace(obj, monitored_dof=dof.currentText())
            k, unit = field_unit(probe, f)
            if k != self.scales["target_displacement"][0]:
                self.scales["target_displacement"] = (k, None)  # (read again, by its new unit)
            lab = self.form.labelForField(target)
            if lab is not None:
                lab.setText(rich(field_label(f, unit)))
        dof.currentIndexChanged.connect(changed)

    def _auto_values_hook(self, obj):
        """The value a blank "auto" field takes, shown in it (grey): G = E / 2(1 + nu) and
        the mass per volume of a material as E, nu and the unit weight are typed; the 30 mm
        rebar cover of a slab section in the units shown."""
        from ..model.properties import Material, ShellSection
        from .numbers import format_number, parse_number
        ed = self.editors

        def six(v):  # six significant digits, written out (10416700, not 1.04167e+07)
            return format_number(float(f"{v:.6g}"), ".12g")

        def num(name):
            try:
                t = ed[name].text().strip()
                return parse_number(t) if t else None
            except (ValueError, KeyError, AttributeError):
                return None
        if isinstance(obj, Material):
            def refresh(*_):
                E, nu, w = num("E"), num("nu"), num("weight_density")
                if isinstance(ed.get("G"), QtWidgets.QLineEdit):
                    ok = E is not None and nu is not None and nu > -1.0
                    ed["G"].setPlaceholderText("auto: E / 2(1 + \u03bd)" + (f" = {six(E / (2 * (1 + nu)))}"
                                                                           if ok else ""))
                if isinstance(ed.get("mass_density"), QtWidgets.QLineEdit) and self.model is not None:
                    kw, km = self.scales["weight_density"][0], self.scales["mass_density"][0]
                    g = 9.80665 / self.model.units.factor("length")  # standard gravity in model units
                    ed["mass_density"].setPlaceholderText(
                        "auto: unit weight / g" + (f" = {six(w / kw / g * km)}" if w is not None else ""))
            for n in ("E", "nu", "weight_density"):
                if isinstance(ed.get(n), QtWidgets.QLineEdit):
                    ed[n].textChanged.connect(refresh)
            refresh()
        elif isinstance(obj, ShellSection) and self.model is not None \
                and isinstance(ed.get("rebar_cover"), QtWidgets.QLineEdit):
            k = self.scales["rebar_cover"][0]
            ed["rebar_cover"].setPlaceholderText(
                f"auto: {six(0.030 / self.model.units.factor('length') * k)} (30 mm)")

    def _type_defaults_hook(self, obj):
        """A material: changing its type fills the typical values of the new type into the
        fields that are blank or still hold the old type's typical value (E, nu, unit weight,
        alpha, f'c / fy / fu) - what the user typed is kept."""
        from ..model.properties import Material, material_defaults
        ed = self.editors.get("type")
        if not isinstance(obj, Material) or not isinstance(ed, QtWidgets.QComboBox) or self.model is None:
            return
        self._mat_type = obj.type

        def shown_defaults(t):  # (in the units shown; round ksc values in a kgf / tonf model)
            d = material_defaults(t, self.model.units)
            return {n: (v if v is None else v * self.scales.get(n, (1.0, None))[0]) for n, v in d.items()}

        def changed(*_):
            new = ed.currentData() if ed.currentData() is not None else ed.currentText()
            old_d, new_d = shown_defaults(self._mat_type), shown_defaults(new)
            self._mat_type = new
            if not new_d:
                return
            from .numbers import format_number, parse_number
            for name, v in new_d.items():
                le = self.editors.get(name)
                if not isinstance(le, QtWidgets.QLineEdit):
                    continue
                text = le.text().strip()
                try:
                    cur = parse_number(text) if text else None
                except ValueError:
                    continue  # (something being typed: left alone)
                was = old_d.get(name)
                same_as_old = cur is None or (was is not None and abs(cur - was) <= 1e-6 * max(1.0, abs(was)))
                if same_as_old:
                    le.setText("" if v is None else format_number(v, ".12g"))
        ed.currentIndexChanged.connect(changed)

    def values(self) -> dict:
        from .panels import scaled
        out = {}
        si = getattr(self, "show_if", None)
        for name, ed in self.editors.items():
            old = getattr(self.obj, name)
            if si is not None and not si.shown(name):  # a hidden row: its value is not this type's
                out[name] = si.hidden_value.get(name, old)
                continue
            k, shown = self.scales.get(name, (1.0, None))
            if shown is not None and isinstance(ed, QtWidgets.QLineEdit) and ed.text() == shown:
                out[name] = old  # untouched
                continue
            try:
                out[name] = scaled(_parse(ed, scaled(old, k)), 1.0 / k)
            except ValueError as exc:
                from .panels import ScaleTable
                if not isinstance(ed, ScaleTable):  # (a table focuses its own cell)
                    ed.setFocus()
                    if isinstance(ed, QtWidgets.QLineEdit):
                        ed.selectAll()
                raise ValueError(f"{getattr(self, 'labels', {}).get(name, name)}: {exc}") from None
        return out

    def apply(self, obj=None):
        obj = obj or self.obj
        for k, v in self.values().items():
            setattr(obj, k, v)
        if obj is self.obj:
            # the text now in a box is that of the value just stored: "untouched" from here on
            # (a value refused at OK - E = 0 - then typed back as it was used to be taken as
            # untouched, and the refused value kept)
            for name, ed in self.editors.items():
                if isinstance(ed, QtWidgets.QLineEdit) and name in self.scales:
                    self.scales[name] = (self.scales[name][0], ed.text())
        return obj


# ------------------------------------------------------------ define dialog
class DefineDialog(FitsScreen, QtWidgets.QDialog):
    """List + form editor for one of the model's definition tables
    (materials, sections, load patterns, cases, combinations ...)."""

    def __init__(self, doc: Document, attr: str, title: str, factory: Callable[[str, Model], object],
                 skip: Sequence[str] = ("name",), parent=None, only: Optional[type] = None):
        """``only``: the definitions of this class alone (Modal Cases: the modal ones of the load
        cases); the others are kept as they are."""
        super().__init__(parent)
        self.doc, self.attr, self.factory, self.only = doc, attr, factory, only
        self.setWindowTitle(title)
        self.resize(820, 560)
        # (2026-12-16, owner's ask) Slab / Wall Sections leave the deck / precast sections out - they have
        # their own window (Define > Deck / Precast Sections) - and kept as they are
        self.hidden: Dict[str, object] = {}
        if attr == "shell_sections":
            self.hidden = {k: v for k, v in doc.model.shell_sections.items()
                           if getattr(v, "deck", None) is not None or getattr(v, "type", "") == "Deck"}
        if only is not None:
            self.hidden.update({k: v for k, v in getattr(doc.model, attr).items() if not isinstance(v, only)})
        # (copies of their own, lists and all: Cancel leaves the model as it was)
        self.table: Dict[str, object] = {k: _copy.deepcopy(v) for k, v in getattr(doc.model, attr).items()
                                         if k not in self.hidden}
        self.deleted: set = set()
        # the name each definition of the model has here now -> its name in the model (Rename)
        self.origin: Dict[str, str] = {k: k for k in self.table}
        self.renamed: List[Tuple[str, str]] = []  # (old, new) - what OK renamed in the model
        lay = QtWidgets.QHBoxLayout(self)
        left = QtWidgets.QVBoxLayout()
        self.list = QtWidgets.QListWidget()
        self.list.addItems(list(self.table))
        self.list.currentTextChanged.connect(self._show)
        left.addWidget(self.list, 1)
        btns = QtWidgets.QHBoxLayout()
        for text, slot in (("Add", self.add), ("Copy", self.copy), ("Rename", self._rename_clicked),
                           ("Delete", self._delete_clicked)):
            b = QtWidgets.QPushButton(text)
            b.setMinimumWidth(56)
            b.clicked.connect(slot)
            btns.addWidget(b)
        left.addLayout(btns)
        lay.addLayout(left, 1)
        self.list.itemDoubleClicked.connect(lambda _it: self._rename_clicked())
        self.list.setToolTip("Double-click: rename")
        right = QtWidgets.QVBoxLayout()
        # (the names of this dialog's own table, as edited, are offered: a combination of
        # combinations defined in the same session)
        self.form = DataclassForm(skip=skip, model=doc.model, tables={attr: self.table})
        self.kind_label = None
        if attr == "load_cases" and only is None:  # (what kind of case the form is of)
            self.kind_label = QtWidgets.QLabel("")
            self.kind_label.setStyleSheet("font-weight: 600")
            right.addWidget(self.kind_label)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.form)
        right.addWidget(scroll, 1)
        # materials: their nonlinear laws (edited here, saved with the materials on OK)
        self.nl_table = None
        if attr == "materials":
            self.nl_table = {k: dataclasses.replace(v, params=dict(v.params), inputs=dict(v.inputs))
                             for k, v in getattr(doc.model, "nonlinear_materials", {}).items()}
            # the curves this dialog may remove when no material uses them any more: those the
            # materials had, and those made here (never one only a fiber section names)
            self._nl_owned = {m.nonlinear for m in self.table.values() if getattr(m, "nonlinear", None)}
            row = QtWidgets.QHBoxLayout()
            self.nl_button = QtWidgets.QPushButton("Nonlinear Properties...")
            self.nl_button.setToolTip("The stress-strain curve of this material for the nonlinear analyses, "
                                      "with its graph")
            self.nl_button.clicked.connect(self.edit_nonlinear)
            self.nl_state = QtWidgets.QLabel("")
            row.addWidget(self.nl_button)
            row.addWidget(self.nl_state, 1)
            right.addLayout(row)
        # (2026-12-15) slab / wall sections: their property modifiers
        self.mod_button = None
        if attr == "shell_sections":
            row = QtWidgets.QHBoxLayout()
            self.mod_button = QtWidgets.QPushButton("Property Modifiers...")
            self.mod_button.setToolTip("Multipliers on the section's stiffness, mass and weight")
            self.mod_button.clicked.connect(self.edit_shell_modifiers)
            self.mod_state = QtWidgets.QLabel("")
            row.addWidget(self.mod_button)
            row.addWidget(self.mod_state, 1)
            right.addLayout(row)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        right.addWidget(bb)
        lay.addLayout(right, 2)
        self._current: Optional[str] = None
        if self.table:
            self.list.setCurrentRow(0)

    def _commit_form(self) -> bool:
        """The form into the definition; False (with the reason shown, the form kept as typed
        and the field to correct focused) when a value cannot be read."""
        if self._current and self._current in self.table and self.form.obj is not None:
            try:
                self.form.apply(self.table[self._current])
            except ValueError as exc:
                QtWidgets.QMessageBox.warning(self, "Invalid value", f"{self._current}: {exc}\n\n"
                                              "Correct it (or press Cancel: nothing is changed).")
                return False
            self._reconcile_nl()
        return True

    def _show(self, name: str):
        if self._current and name != self._current and not self._commit_form():
            # stay on the definition with the error (its text kept)
            self.list.blockSignals(True)
            items = self.list.findItems(self._current, QtCore.Qt.MatchExactly)
            if items:
                self.list.setCurrentItem(items[0])
            self.list.blockSignals(False)
            return
        self._current = name or None
        if name and name in self.table:
            self.form.set_object(self.table[name])
            self._after_form()
        self._nl_state_text()
        self._mod_state_text()

    def _after_form(self):
        """What the form of a definition needs once its fields are made."""
        if self.kind_label is not None:
            self.kind_label.setText(f"{self._current}: {case_kind_text(self.table[self._current])}")
        if self.attr == "shell_sections":  # (Deck: its own window)
            cb = self.form.editors.get("type")
            if isinstance(cb, QtWidgets.QComboBox) and cb.findText("Deck") >= 0:
                cb.removeItem(cb.findText("Deck"))
        if self.nl_table is not None:  # the curve named beside the button follows the form
            for n in ("type", "fc", "fy", "fu", "E"):
                ed = self.form.editors.get(n)
                if isinstance(ed, QtWidgets.QComboBox):
                    ed.currentIndexChanged.connect(lambda *_: self._nl_state_text())
                elif isinstance(ed, QtWidgets.QLineEdit):
                    ed.editingFinished.connect(self._nl_state_text)

    def _mod_state_text(self):
        if self.mod_button is None:
            return
        from .section_manager import shell_modifiers_text
        obj = self.table.get(self._current) if self._current else None
        self.mod_button.setEnabled(obj is not None)
        self.mod_state.setText(shell_modifiers_text(getattr(obj, "modifiers", None)) if obj is not None else "")

    def edit_shell_modifiers(self):
        """(2026-12-15) Property Modifiers of the slab / wall section shown."""
        from .section_manager import edit_shell_modifiers
        if not self._current or self._current not in self.table or not self._commit_form():
            return
        sec = self.table[self._current]
        new = edit_shell_modifiers(self, sec.modifiers)
        if new is not None:
            sec.modifiers = new  # (a new object: the model's own is not touched before OK)
            self._mod_state_text()

    def _new_name(self, base: str) -> str:
        n = 1
        while f"{base}{n}" in self.table or f"{base}{n}" in getattr(self, "hidden", {}):
            n += 1
        return f"{base}{n}"

    def _ask_new(self):
        """(name, kind) of a definition to add - kind: the type of a new material; None: cancelled."""
        if self.attr == "load_cases" and self.only is None:
            return self._ask_new_case()
        if self.attr != "materials":
            base = "D" if self.attr == "diaphragms" else "Modal" if self.only is ModalCase else "New"
            name, ok = QtWidgets.QInputDialog.getText(self, "New", "Name:", text=self._new_name(base))
            return (name.strip(), None) if ok else None
        from ..model.properties import MATERIAL_TYPES_OFFERED
        d = QtWidgets.QDialog(self)
        d.setWindowTitle("New Material")
        f = QtWidgets.QFormLayout(d)
        name = QtWidgets.QLineEdit(self._new_name("Mat"))
        kind = QtWidgets.QComboBox()
        kind.addItems(list(MATERIAL_TYPES_OFFERED))
        f.addRow("Name", name)
        f.addRow("Material type", kind)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(d.accept)
        bb.rejected.connect(d.reject)
        f.addRow(bb)
        name.selectAll()
        if d.exec() != QtWidgets.QDialog.Accepted:
            return None
        return name.text().strip(), kind.currentText()

    def _ask_new_case(self):
        """(21 Dec 2026, QA H03: a pushover made from the menus alone) the name and kind of a new
        load case."""
        d = QtWidgets.QDialog(self)
        d.setWindowTitle("New Load Case")
        f = QtWidgets.QFormLayout(d)
        name = QtWidgets.QLineEdit(self._new_name("Case"))
        kind = QtWidgets.QComboBox()
        kind.addItems(list(CASE_KINDS))
        f.addRow("Name", name)
        f.addRow("Type", kind)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(d.accept)
        bb.rejected.connect(d.reject)
        f.addRow(bb)
        name.selectAll()
        if d.exec() != QtWidgets.QDialog.Accepted:
            return None
        return name.text().strip(), kind.currentText()

    def add(self):
        got = self._ask_new()
        if got is not None:
            self.add_named(*got)

    def add_named(self, name: str, kind: Optional[str] = None) -> bool:
        """A new definition ``name`` (a material: of type ``kind``, with the typical values of
        the type); False, with the reason shown, for no name or a name already there."""
        if not self._commit_form():
            return False
        if not name:
            QtWidgets.QMessageBox.warning(self, "New", "Type a name.")
            return False
        if name in self.table or name in getattr(self, "hidden", {}):
            QtWidgets.QMessageBox.warning(self, "New", f"{name!r} is already defined: choose another name.")
            return False
        try:
            if self.attr == "load_cases" and kind:  # (the cases as edited here: a modal case just added)
                self.table[name] = self.factory(name, self.doc.model, kind, self.table)
            else:
                self.table[name] = self.factory(name, self.doc.model, kind) if kind else self.factory(name, self.doc.model)
        except ModelError as exc:
            QtWidgets.QMessageBox.warning(self, "Cannot add", exc.message)
            return False
        self.list.addItem(name)
        self.list.setCurrentRow(self.list.count() - 1)
        return True

    def copy(self):
        if not self._current or not self._commit_form():
            return
        name = self._new_name(self._current + "-")
        obj = _copy.deepcopy(self.table[self._current])  # (its lists its own: modal loads, items)
        if hasattr(obj, "name"):
            obj.name = name
        self.table[name] = obj
        self._reconcile_nl()  # (a material: the copy gets its own copy of the curve)
        self.list.addItem(name)
        self.list.setCurrentRow(self.list.count() - 1)

    def _rename_clicked(self):
        if not self._current:
            return
        name, ok = QtWidgets.QInputDialog.getText(self, "Rename", "Name:", text=self._current)
        if ok:
            self.rename_to(name)

    def rename_to(self, new: str) -> bool:
        """The definition shown gets the name ``new``, and everything that uses it - in the model
        when OK is pressed; False, with the reason shown, for a name that cannot be used."""
        from ..model.rename import retarget
        new, old = str(new).strip(), self._current
        if not old or new == old:
            return False
        if not self._commit_form():
            return False
        other = {"load_cases": "load_combinations", "load_combinations": "load_cases"}.get(self.attr)
        why = ("Type a name." if not new else
               f"{new!r} is already defined: choose another name." if new in self.table or new in self.hidden else
               f"{new!r} was deleted here: press OK first, then use its name again." if new in self.deleted else
               f"{new!r} is the name of a load {'combination' if self.attr == 'load_cases' else 'case'}: "
               "results are asked for by name." if other and new in getattr(self.doc.model, other) else "")
        if why:
            QtWidgets.QMessageBox.warning(self, "Rename", why)
            return False
        obj = self.table[old]
        obj.name = new
        items = [(new if k == old else k, v) for k, v in self.table.items()]
        self.table.clear()
        self.table.update(items)
        if self.attr in ("load_cases", "load_combinations"):  # (cases name cases, combinations combinations)
            retarget(self.table.values(), self.attr, old, new)
        if old in self.origin:
            self.origin[new] = self.origin.pop(old)
        self._current = new
        self.list.blockSignals(True)
        self.list.currentItem().setText(new)
        self.list.blockSignals(False)
        self.form.set_object(obj)
        self._after_form()
        return True

    def _delete_clicked(self):
        if not self._current:
            return
        if QtWidgets.QMessageBox.question(self, "Delete", f"Delete {self._current!r}?") == QtWidgets.QMessageBox.Yes:
            self.delete()

    def delete(self):
        if not self._current:
            return
        name = self._current
        self.table.pop(name, None)
        if name in self.origin:
            self.deleted.add(self.origin.pop(name))
        self._current = None
        self.list.takeItem(self.list.currentRow())
        self._reconcile_nl()

    # ---- materials: their stress-strain curves ----------------------------------------
    def _free_law_name(self, base: str) -> str:
        """A name for a new curve: that of the material, unless a curve of that name is
        there already (one made for a fiber section: never written over)."""
        if base not in self.nl_table:
            return base
        k = 2
        while f"{base} ({k})" in self.nl_table:
            k += 1
        return f"{base} ({k})"

    def _reconcile_nl(self) -> None:
        """The stored curves made to agree with the materials as they are now:

        * two materials naming one curve (a copy): the second gets its own copy;
        * a curve the type of the material no longer offers (concrete -> steel): back to
          the default curve of the new type;
        * a curve with a recipe is made again from the material's present f'c / fy / fu / E
          (kept as it is while the material lacks a value it needs);
        * a curve that is the default one is not stored;
        * a curve of this dialog that no material uses any more is removed (never one a
          fiber section names)."""
        if self.nl_table is None:
            return
        from .nonlinear_material_dialog import CURVES, curves_for, is_default, regenerate
        model = self.doc.model
        linked = set()
        for mat in self.table.values():
            name = getattr(mat, "nonlinear", None)
            if not name:
                continue
            law = self.nl_table.get(name)
            if law is None:  # (a link to nothing: the default curve)
                mat.nonlinear = None
                continue
            if name in linked:
                new = self._free_law_name(mat.name)
                law = dataclasses.replace(law, name=new, params=dict(law.params), inputs=dict(law.inputs))
                self.nl_table[new] = law
                self._nl_owned.add(new)
                mat.nonlinear = name = new
            if law.curve in CURVES:
                if law.curve not in curves_for(mat.type):
                    mat.nonlinear = None
                    continue
                try:
                    law = regenerate(law, mat, model)
                except ValueError:
                    linked.add(name)  # (the material lacks a value now: kept, said beside the button)
                    continue
                if is_default(law, mat, model):
                    mat.nonlinear = None
                    continue
                self.nl_table[name] = law
            linked.add(name)
        used = {m for fs in getattr(model, "fiber_sections", {}).values()
                for m in (fs.core_material, fs.cover_material, fs.steel_material) if m}
        used |= {f[3] for h in getattr(model, "hinge_properties", {}).values() for f in h.fibers}
        for name in list(self.nl_table):
            if name in self._nl_owned and name not in linked and name not in used:
                del self.nl_table[name]

    def _form_material(self):
        """The material shown, with what is typed in the form now (where it can be read)."""
        mat = self.table.get(self._current or "")
        if mat is None:
            return None
        tmp = dataclasses.replace(mat)
        from .numbers import parse_number
        ed = self.form.editors
        t = ed.get("type")
        if isinstance(t, QtWidgets.QComboBox):
            tmp.type = t.currentData() if t.currentData() is not None else t.currentText()
        for n in ("fc", "fy", "fu", "E"):
            e = ed.get(n)
            if isinstance(e, QtWidgets.QLineEdit) and self.form.show_if.shown(n):
                try:
                    txt = e.text().strip()
                    setattr(tmp, n, parse_number(txt) / self.form.scales[n][0] if txt else None)
                except ValueError:
                    pass
            elif n != "E" and not self.form.show_if.shown(n):
                setattr(tmp, n, None)
        return tmp

    def _nl_state_text(self):
        if self.nl_table is None or not hasattr(self, "nl_state"):
            return
        mat = self._form_material()
        if mat is None:
            self.nl_state.setText("")
            return
        from .nonlinear_material_dialog import CURVES, curves_for, default_nonlinear, law_title, regenerate
        law = self.nl_table.get(mat.nonlinear) if mat.nonlinear else None
        if law is not None and law.curve in CURVES and law.curve not in curves_for(mat.type):
            law = None  # (the type was changed: the default curve of the new type)
        try:
            if law is None:
                self.nl_state.setText(f"{law_title(default_nonlinear(mat, self.doc.model))} (default)")
            else:
                self.nl_state.setText(law_title(regenerate(law, mat, self.doc.model)))
        except ValueError as exc:
            self.nl_state.setText(f"No curve yet: {exc}")

    def edit_nonlinear(self):
        """The stress-strain curve of the material shown (its own dialog, with the graph)."""
        if not self._commit_form() or not self._current or self._current not in self.table:
            return
        from .nonlinear_material_dialog import NonlinearMaterialDialog
        mat = self.table[self._current]
        cur = self.nl_table.get(mat.nonlinear) if mat.nonlinear else None
        d = NonlinearMaterialDialog(mat, self.doc.model, cur, self, name=self._free_law_name(mat.name))
        if d.exec() != QtWidgets.QDialog.Accepted:
            return
        self.set_law(mat, d.result)

    def set_law(self, mat, law) -> None:
        """``law`` (None: the default curve) as the curve of ``mat``."""
        if law is None:
            mat.nonlinear = None
        else:
            self.nl_table[law.name] = law
            self._nl_owned.add(law.name)
            mat.nonlinear = law.name
        self._reconcile_nl()
        self._nl_state_text()

    def _same_as_model(self) -> bool:
        if self.nl_table is not None:
            nl = getattr(self.doc.model, "nonlinear_materials", {})
            if list(nl) != list(self.nl_table) or any(_plain(nl[k]) != _plain(self.nl_table[k]) for k in nl):
                return False
        cur = {k: v for k, v in getattr(self.doc.model, self.attr).items() if k not in self.hidden}
        if list(cur) != list(self.table):
            return False
        try:
            return all(_plain(cur[k]) == _plain(self.table[k]) for k in cur)
        except Exception:
            return False

    def accept(self):
        if not self._commit_form():
            return
        table, attr = self.table, self.attr
        if attr == "materials":  # (not a model error - an older file may hold it - but not typed here)
            for name, m in table.items():
                if m.fy and m.fu and m.fu < m.fy:
                    QtWidgets.QMessageBox.warning(
                        self, "Invalid value", f"{name}: the tensile strength fu is smaller than the yield "
                        f"strength fy.\n\nCorrect it (or press Cancel: nothing is changed).")
                    return
        if self._same_as_model():
            # looked at, nothing changed: the model, its lock and its results stay as they are
            # (OK used to round the factors shown - 1.23456789012345 became 1.23456789 - and
            # asked to unlock; recheck UI-01 / UI-02)
            super().accept()
            return

        nl = self.nl_table
        hidden = list(self.hidden)
        renamed = [(was, now) for now, was in self.origin.items() if was != now]

        def mutate(model: Model):
            if renamed:  # (by way of names of their own: A and B may have changed places)
                from ..model.rename import rename_many
                rename_many(model, attr, [(was, f"\x00{k}") for k, (was, _now) in enumerate(renamed)])
                rename_many(model, attr, [(f"\x00{k}", now) for k, (_was, now) in enumerate(renamed)])
            target = getattr(model, attr)
            keep = {k: target[k] for k in hidden if k in target}  # (deck sections: as they are)
            # (each at its place: the cases left out here do not go to the end of the list)
            order = [k for k in target if k in keep or k in table] + [k for k in table if k not in target]
            target.clear()
            target.update({k: keep[k] if k in keep else table[k] for k in order})
            if nl is not None:
                model.nonlinear_materials.clear()
                model.nonlinear_materials.update(nl)

        # a value that breaks the model (E = 0, no thickness, a deleted definition that is
        # still used ...) is refused here, with the reason - not found at the analysis
        from .commands import checked_edit
        try:
            checked_edit(self.doc, mutate)
        except ModelError as exc:
            QtWidgets.QMessageBox.warning(self, "Cannot apply", f"{exc.message}\n\nNothing was changed.")
            return
        self.renamed = renamed
        super().accept()


def _plain(obj):
    """A definition as plain data (for "was anything changed?")."""
    import dataclasses
    import json

    import numpy as np
    d = dataclasses.asdict(obj) if dataclasses.is_dataclass(obj) else obj
    return json.dumps(d, sort_keys=True, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else repr(o))


# ----------------------------------------------------- factories for defines
def _in_model_units(obj, model: Model):
    """A default defined in kN-m, converted to the model's units (every quantity by its
    own dimension: E as a stress, the unit weight as a weight per volume ...)."""
    from ..model.base import convert_dataclass
    from ..units import UnitSystem
    return convert_dataclass(obj, UnitSystem("kN", "m", model.units.temperature), model.units)


def material_factory(name: str, model: Model, mtype: str = "Concrete"):
    """A new material of type ``mtype`` with the typical values of the type in the model's
    units (concrete 28 MPa / 280 ksc with its f'c, E, unit weight and thermal coefficient;
    SS400; SD40; strand 1860) - Other: an elastic material to fill in."""
    from ..model.properties import Material, material_defaults
    d = material_defaults(mtype, model.units)
    if not d:
        d = {k: v for k, v in material_defaults("Concrete", model.units).items() if k in ("E", "nu", "weight_density")}
    return Material(name=name, type=mtype, **d)


def shell_section_factory(name: str, model: Model):
    from ..model.project_settings import default_material
    mat = default_material(model, "concrete_slab") or next(iter(model.materials), None)
    if mat is None:
        raise ModelError("NO_MATERIAL", "Define a material first")
    # a new floor section: a thin shell (it carries load by bending; Membrane for a floor whose
    # loads go to the beams)
    return _in_model_units(ShellSection(name, mat, type="Slab", model_type="ShellThin", thickness=0.15), model)  # 150 mm


def diaphragm_factory(name: str, model: Model):
    from ..model.objects import Diaphragm
    return Diaphragm(name)


def load_pattern_factory(name: str, model: Model):
    return LoadPattern(name, "Other", 0.0)


CASE_TITLES = {"LinearStatic": "Linear Static", "Modal": "Modal", "PDelta": "P-Delta", "Buckling": "Linear Buckling",
               "ResponseSpectrum": "Response Spectrum", "NonlinearStatic": "Nonlinear Static"}


def case_kind_text(case) -> str:
    """The kind of a load case in words (the head of its form)."""
    kind = getattr(case, "type", "")
    if kind == "TimeHistory":
        how = {"DirectIntegration": "direct integration", "Modal": "modal", "FNA": "FNA"}.get(case.method, case.method)
        return f"Time History ({how})"
    return CASE_TITLES.get(kind, kind)


CASE_KINDS = ("Linear Static", "Modal", "Nonlinear Static (gravity)", "Nonlinear Static (pushover)",
              "Time History (direct integration)", "Time History (FNA)",  # (23 Dec 2026: these two)
              "P-Delta")  # (the case "Stiffness of P-Delta case" asks for: none could be made here)


def static_case_factory(name: str, model: Model, kind: Optional[str] = None, tables: Optional[dict] = None):
    """A new load case of ``kind`` (CASE_KINDS; linear static by default).  A pushover starts
    from the model: mode 0 of its first modal case, from its nonlinear gravity case, pushing
    the joint DPT 1303-57 5.3.3.2.3 suggests in X to 4 % of its height (all shown and editable
    in the form)."""
    from ..model.nonlinear import NonlinearStaticCase
    cases = dict(tables or {}) or dict(model.load_cases)
    if kind == "Modal":
        return ModalCase(name, max_modes=12)
    if kind == "P-Delta":  # the gravity loads at 1.0 (ASCE 7 12.8.7: no load factor above 1.0) - to edit
        from ..model.loads import PDeltaCase
        kinds = ("Dead", "SuperDead", "Live", "ReducibleLive")
        loads = {p: 1.0 for p, lp in model.load_patterns.items() if lp.type in kinds}
        return PDeltaCase(name, loads or {p: 1.0 for p in list(model.load_patterns)[:1]})
    if kind == "Nonlinear Static (gravity)":
        from ..design.hinges_dpt1303 import gravity_case_loads
        loads = gravity_case_loads(model) or {p: 1.0 for p in list(model.load_patterns)[:1]}
        return NonlinearStaticCase(name, loads, control="Load", n_steps=10)
    if kind == "Nonlinear Static (pushover)":
        from ..design.hinges_dpt1303 import control_point
        modal = next((n for n, c in cases.items() if isinstance(c, ModalCase)), None)
        grav = next((n for n, c in cases.items() if isinstance(c, NonlinearStaticCase)
                     and not str(c.control).lower().startswith("disp")), None)
        cp = control_point(model)
        H = 0.0
        if cp is not None:
            zs = [model.points[p].z for f in model.frames.values() for p in (f.point_i, f.point_j) if p in model.points]
            H = model.points[cp].z - min(zs)
        return NonlinearStaticCase(name, {}, mode_loads=[(modal, 0, 1.0)] if modal else [], initial_case=grav,
                                   control="Displacement", monitored_point=cp, monitored_dof="UX",
                                   target_displacement=0.04 * H, n_steps=60)
    if kind and kind.startswith("Time History"):
        from ..model.loads import TimeHistoryFunction
        from ..model.nonlinear import TimeHistoryCase, TimeHistoryLoad
        modal = next((n for n, c in cases.items() if isinstance(c, ModalCase)), None)
        grav = next((n for n, c in cases.items() if isinstance(c, NonlinearStaticCase)
                     and not str(c.control).lower().startswith("disp")), None)
        fn = next((f for f in model.functions.values() if isinstance(f, TimeHistoryFunction) and len(f.times) > 1), None)
        case = TimeHistoryCase(name, method="FNA" if "FNA" in kind else "DirectIntegration", modal_case=modal, initial_case=grav)
        if fn is not None:  # (a record in g along X, at its own time step)
            case.loads = [TimeHistoryLoad("Acceleration", "UX", fn.name, 9.80665 / model.units.factor("acceleration"))]
            case.dt = float(f"{min(b - a for a, b in zip(fn.times, fn.times[1:]) if b > a):.10g}")
            case.n_steps = max(int(round((fn.times[-1] - fn.times[0]) / case.dt)), 1)
        return case
    pat = next(iter(model.load_patterns), None)
    return LinearStaticCase(name, {pat: 1.0} if pat else {})


def modal_case_factory(name: str, model: Model):
    return ModalCase(name, max_modes=12)


def combo_factory(name: str, model: Model):
    c = LoadCombination(name)
    for case in list(model.load_cases)[:1]:
        c.add(case, 1.0)
    return c


# ------------------------------------------------------------- new model
class NewModelDialog(QtWidgets.QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("New Model")
        f = QtWidgets.QFormLayout(self)
        from ..units import PRESETS
        self.units = QtWidgets.QComboBox()  # the consistent unit sets of the units button
        self.units.addItems([" ".join(p) for p in PRESETS])
        self.units.setCurrentText("kN m C")
        self.units.setToolTip("Force, length, temperature - can be changed any time (units button, lower right)")
        self.xs = QtWidgets.QLineEdit("6, 6, 6")
        self.ys = QtWidgets.QLineEdit("5, 5")
        self.hs = QtWidgets.QLineEdit("3.5, 3.5, 3.5")
        self.kind = QtWidgets.QComboBox()
        self.kind.addItems(["Grid only", "Frame + slabs (fixed base)"])
        self.props = QtWidgets.QCheckBox("Add default concrete properties and load cases")
        self.props.setChecked(True)
        self.grid_mode = GridModeSwitch()
        f.addRow("Units", self.units)
        f.addRow("X bay widths", self.xs)
        f.addRow("Y bay widths", self.ys)
        f.addRow("Grid system", self.grid_mode)
        f.addRow("Story / level heights (bottom up)", self.hs)
        f.addRow("Template", self.kind)
        f.addRow(self.props)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    @staticmethod
    def _floats(text: str) -> List[float]:
        return [float(t) for t in text.replace(";", ",").split(",") if t.strip()]

    def build(self) -> Model:
        return new_building(units=self.units.currentText(), x_spacings=self._floats(self.xs.text()),
                            y_spacings=self._floats(self.ys.text()), story_heights=self._floats(self.hs.text()),
                            properties=self.props.isChecked(), grid_only=self.kind.currentIndex() == 0,
                            grid_mode=self.grid_mode.mode())


# ------------------------------------------------------ grids and stories
GRID_MODE_LABELS = {"story": "X · Y · Story", "xyz": "X · Y · Z"}


def apply_grid_mode(doc: Document, mode: str) -> bool:
    """Switch the document's grid system (undoable).  Returns True when it changed."""
    if doc.model.grid_mode == mode:
        return False
    doc.edit(lambda m: m.set_grid_mode(mode))
    return True


class GridModeSwitch(QtWidgets.QTabBar):
    """Two-tab switch between the X-Y-Story and X-Y-Z grid systems."""

    mode_changed = QtCore.Signal(str)
    MODES = ("story", "xyz")

    def __init__(self, parent=None):
        super().__init__(parent)
        for mode in self.MODES:
            self.addTab(GRID_MODE_LABELS[mode])
        self.setToolTip("Grid system: X, Y grid lines + stories, or X, Y, Z grid lines")
        self.setDrawBase(False)
        self.setExpanding(False)
        self.currentChanged.connect(lambda i: self.mode_changed.emit(self.MODES[i]))

    def set_mode(self, mode: str):
        self.blockSignals(True)
        self.setCurrentIndex(self.MODES.index(mode if mode in self.MODES else "story"))
        self.blockSignals(False)

    def mode(self) -> str:
        return self.MODES[self.currentIndex()]


class GridStoriesDialog(QtWidgets.QDialog):
    """Edit Grid Lines: X / Y grid tabs plus a Story tab (X-Y-Story mode) or a Z grid
    tab (X-Y-Z mode).  The switch at the top changes the grid system."""

    def __init__(self, doc: Document, parent=None, system: Optional[str] = None, add: Optional[str] = None,
                 copy_of: Optional[str] = None, show_levels: bool = False, tower: Optional[str] = None,
                 line: Optional[str] = None):
        """``system``: the grid system shown first; ``add``: start with a new system of
        that type ("Cartesian" / "Cylindrical"); ``copy_of``: start with a copy of that
        system; ``show_levels``: open on the Story / Z Grid tab; ``tower`` (several
        towers): the tower whose grid systems and stories are edited (the others stay)."""
        super().__init__(parent)
        self.doc = doc
        m = doc.model
        self.tower = m._tower(tower if tower is not None else (system and m.tower_of_system(system))) \
            if m.multi_tower else None
        self.setWindowTitle("Grid Systems and Levels" if self.tower is None
                            else f"Tower {self.tower} - Grid Systems and Stories")
        self.resize(620, 520)
        lay = QtWidgets.QVBoxLayout(self)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Levels"))
        self.switch = GridModeSwitch()
        self.switch.set_mode(m.grid_mode)
        self.switch.mode_changed.connect(self._mode_changed)
        if self.tower is not None:
            self.switch.setToolTip("Stories or Z grid lines - for every tower (each keeps its own levels)")
        top.addWidget(self.switch)
        top.addStretch(1)
        lay.addLayout(top)
        # grid systems (ETABS: several Cartesian and cylindrical systems): the X / Y tabs
        # show the lines of the system chosen here
        self._systems = self._systems_from(m, self.tower)
        self._extras = {(g.system, g.direction, g.name): g for g in m.grid_lines}
        srow = QtWidgets.QHBoxLayout()
        srow.addWidget(QtWidgets.QLabel("Grid system"))
        self.system_box = QtWidgets.QComboBox()
        self.system_box.setMinimumWidth(110)
        srow.addWidget(self.system_box)
        self.type_label = QtWidgets.QLabel()
        srow.addWidget(self.type_label)
        for text, fn in (("Add Cartesian", lambda: self._add_system("Cartesian")),
                         ("Add Cylindrical", lambda: self._add_system("Cylindrical")),
                         ("Rename...", self._rename_system), ("Delete", self._delete_system)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(lambda _=False, fn=fn: fn())
            srow.addWidget(b)
        srow.addStretch(1)
        lay.addLayout(srow)
        orow = QtWidgets.QHBoxLayout()
        u = m.units.label("length") if hasattr(m.units, "label") else ""
        self.ox, self.oy, self.rot = QtWidgets.QLineEdit(), QtWidgets.QLineEdit(), QtWidgets.QLineEdit()
        for lab, w in ((f"Origin X [{u}]", self.ox), (f"Origin Y [{u}]", self.oy), ("Rotation [deg]", self.rot)):
            orow.addWidget(QtWidgets.QLabel(lab))
            w.setMaximumWidth(90)
            orow.addWidget(w)
        orow.addStretch(1)
        lay.addLayout(orow)
        # one page: the X and Y lines and the levels side by side, the General lines under
        # them, the plan of the system (with its spacings) on the right - live
        self.x_table = self._table(["Name", "X", "Spacing"], [])
        self.y_table = self._table(["Name", "Y", "Spacing"], [])
        self.g_table = self._table(["Name", "X1", "Y1", "X2", "Y2"], [])
        for t in (self.x_table, self.y_table):
            t.horizontalHeaderItem(2).setToolTip("Distance to the next line: changing it moves every line after it")
            t.itemChanged.connect(lambda it, t=t: self._lines_edited(t, it))
        self.g_table.itemChanged.connect(lambda _it: self._refresh_preview())
        self._current = None
        for name in self._systems:
            self.system_box.addItem(name)
        stories = m.stories_of(self.tower) if self.tower is not None else m.stories_bottom_up()
        # Story table: name, height (bottom-up; the first row is the base level with its elevation)
        rows = [(s.name, s.elevation if k == 0 else s.elevation - stories[k - 1].elevation)
                for k, s in enumerate(stories)]
        self.story_table = self._table(["Story", "Height"], rows)
        self.story_table.horizontalHeaderItem(0).setToolTip("Bottom up: the first row is the base")
        self.story_table.horizontalHeaderItem(1).setToolTip("Story height; the first row (base): its elevation")
        zl = [(g.name, g.ordinate) for g in m.z_grid_lines(self.tower)] if m.grid_mode == "xyz" else []
        self.z_table = self._table(["Name", "Z"], zl or [(s.name, s.elevation) for s in stories])
        self.box_a = self._box("X Grid", self.x_table, ("", 0.0))
        self.box_b = self._box("Y Grid", self.y_table, ("", 0.0))
        self.story_page = self._with_buttons(self.story_table, ("", 3.0))
        # X-Y-Story: the objects go with their stories (default; Edit > Keep Objects on Their
        # Stories turns it off for good, this box for this change)
        self.carry_box = QtWidgets.QCheckBox("Objects move with their stories")
        self.carry_box.setChecked(bool(getattr(doc, "stories_carry", True)))
        self.carry_box.setToolTip("On: a new story height or elevation moves the floors, beams, columns and "
                                  "loads of that story (and those above) with it.  Off: only the levels change")
        self.story_page.layout().addWidget(self.carry_box)
        self.z_page = self._with_buttons(self.z_table, ("", 0.0))
        self.levels = QtWidgets.QStackedWidget()
        self.levels.addWidget(self.story_page)
        self.levels.addWidget(self.z_page)
        self.box_levels = QtWidgets.QGroupBox("Story")
        QtWidgets.QVBoxLayout(self.box_levels).addWidget(self.levels)
        self.box_g = self._box("General lines (any angle: two points in the system's axes)", self.g_table,
                               ("", 0.0, 0.0, 1.0, 0.0))
        self.g_page = self.box_g
        self.box_g.setMaximumHeight(150)
        for t in (self.x_table, self.y_table, self.g_table, self.story_table, self.z_table):
            hh = t.horizontalHeader()
            hh.setStretchLastSection(False)
            hh.setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
            hh.setMinimumSectionSize(36)
            t.verticalHeader().setDefaultSectionSize(22)
            t.verticalHeader().setMinimumWidth(18)
        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        cols = QtWidgets.QHBoxLayout()
        for b in (self.box_a, self.box_b, self.box_levels):
            cols.addWidget(b, 1)
        lv.addLayout(cols, 1)
        lv.addWidget(self.box_g)
        from .grid_manager import GridPreview
        self.preview = GridPreview(self)
        self.preview.setMinimumSize(300, 300)
        pbox = QtWidgets.QGroupBox("Plan")
        pv = QtWidgets.QVBoxLayout(pbox)
        pv.addWidget(self.preview, 1)
        self.dims_box = QtWidgets.QCheckBox("Dimensions")
        self.dims_box.setChecked(True)
        self.dims_box.toggled.connect(self._refresh_preview)
        pv.addWidget(self.dims_box)
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        split.addWidget(left)
        split.addWidget(pbox)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        lay.addWidget(split, 1)
        self.resize(1180, 580)
        for w in (self.ox, self.oy, self.rot):
            w.editingFinished.connect(self._refresh_preview)
        self._show_level_tab(m.grid_mode)
        self.system_box.currentTextChanged.connect(self._switch_system)
        self._switch_system(self.system_box.currentText())
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        if system and system in self._systems:
            self.system_box.setCurrentText(system)
        if copy_of and copy_of in self._systems:
            self._copy_system(copy_of)
        elif add in ("Cartesian", "Cylindrical"):
            self._add_system(add)
        if show_levels:
            self.focus_levels()
        if line and system and system in self._systems:
            self.select_line(line)

    def _box(self, title: str, table, blank) -> QtWidgets.QGroupBox:
        box = QtWidgets.QGroupBox(title)
        QtWidgets.QVBoxLayout(box).addWidget(self._with_buttons(table, blank))
        return box

    def level_table(self) -> QtWidgets.QTableWidget:
        """The levels shown: the story table (X-Y-Story) or the Z lines (X-Y-Z)."""
        return self.z_table if self.levels.currentWidget() is self.z_page else self.story_table

    def focus_levels(self):
        self.on_levels = True  # (opened on the levels: Stories box / Modify Stories)
        t = self.level_table()
        t.setFocus()
        if t.rowCount():
            t.setCurrentCell(0, 0)

    def select_line(self, name: str) -> bool:
        """Show the grid line ``name`` of the current system: its row selected."""
        for t in (self.x_table, self.y_table, self.g_table):
            for r in range(t.rowCount()):
                it = t.item(r, 0)
                if it is not None and it.text().strip() == name:
                    t.setFocus()
                    t.setCurrentCell(r, 1)
                    t.selectRow(r)
                    t.scrollToItem(it)
                    return True
        return False

    # ------------------------------------------------- spacings, the live plan
    def _lines_edited(self, table, item):
        """A changed spacing moves every line after it (ETABS spacing input); a changed
        ordinate updates the spacings.  The plan follows."""
        if getattr(self, "_filling", False):
            return
        if item is not None and item.column() == 2:
            r = item.row()
            try:
                new = parse_number(item.text())
                o0 = parse_number(table.item(r, 1).text())
                o1 = parse_number(table.item(r + 1, 1).text()) if r + 1 < table.rowCount() else None
            except (ValueError, AttributeError):
                new, o1 = None, None
            if new is not None and o1 is not None:
                delta = (o0 + new) - o1
                self._filling = True
                try:
                    for k in range(r + 1, table.rowCount()):
                        it = table.item(k, 1)
                        try:
                            it.setText(format_number(parse_number(it.text()) + delta))
                        except (ValueError, AttributeError):
                            pass
                finally:
                    self._filling = False
        self._spacings(table)
        self._refresh_preview()

    def _spacings(self, table):
        self._filling = True
        try:
            for r in range(table.rowCount()):
                try:
                    a = parse_number(table.item(r, 1).text())
                    b = parse_number(table.item(r + 1, 1).text()) if r + 1 < table.rowCount() else None
                    text = "" if b is None else format_number(b - a)
                except (ValueError, AttributeError):
                    text = ""
                it = table.item(r, 2)
                if it is None:
                    it = QtWidgets.QTableWidgetItem()
                    table.setItem(r, 2, it)
                it.setText(text)
                it.setForeground(QtGui.QBrush(QtGui.QColor(110, 110, 110)))
        finally:
            self._filling = False

    def _refresh_preview(self, *_):
        """The plan of the system as the tables have it now (the others faintly)."""
        prev = getattr(self, "preview", None)
        if prev is None or self._current is None:
            return
        from types import SimpleNamespace
        from ..model.objects import GridSystem
        try:
            self._save_system()
        except ValueError:
            return
        systems, lines = {}, []
        for sname, d in self._systems.items():
            gs = GridSystem(name=sname, type=d["type"], origin=tuple(d["origin"]), rotation=float(d["rotation"]))
            systems[sname] = gs
            da, db = ("T", "R") if d["type"] == "Cylindrical" else ("X", "Y")
            for dirn, rows in ((da, d["a"]), (db, d["b"])):
                for n, o in rows:
                    if dirn != "R" or o > 0:
                        lines.append(GridLine(system=sname, name=n, direction=dirn, ordinate=o))
            for n, x1, y1, x2, y2 in (d.get("g", []) if d["type"] == "Cartesian" else []):
                lines.append(GridLine(system=sname, name=n, direction="General", start=(x1, y1), end=(x2, y2)))
        model = SimpleNamespace(grid_systems=systems, grid_lines=lines, units=self.doc.model.units)
        prev.dims = self.dims_box.isChecked()
        prev.set_system(model, self._current)

    # ------------------------------------------------------------ grid systems
    @staticmethod
    def _systems_from(m, tower: Optional[str] = None) -> dict:
        """name -> {type, origin, rotation, a: rows of X / radial lines, b: rows of Y / circles}
        (several towers: the systems of ``tower``)."""
        out = {}
        mine = set(m.grid_systems_of(tower)) if tower is not None else None
        for name, gs in m.grid_systems.items():
            if mine is not None and name not in mine:
                continue
            out[name] = {"type": gs.type if gs.type in ("Cartesian", "Cylindrical") else "Cartesian",
                         "origin": tuple(gs.origin or (0.0, 0.0)), "rotation": float(gs.rotation or 0.0),
                         "a": [], "b": []}
        for g in m.grid_lines:
            if g.direction not in ("X", "Y", "R", "T"):
                continue
            if mine is not None and g.system not in mine:
                continue
            sysd = out.setdefault(g.system or "G1", {"type": "Cylindrical" if g.direction in ("R", "T") else "Cartesian",
                                                     "origin": (0.0, 0.0), "rotation": 0.0, "a": [], "b": []})
            # Cartesian: a = X lines, b = Y lines; cylindrical: a = radial lines (T, angle),
            # b = circles (R, radius) - the ETABS directions
            sysd["a" if g.direction in ("X", "T") else "b"].append((g.name, g.ordinate))
        for g in m.grid_lines:  # General lines (two points, in the system's axes)
            if g.direction != "General" or not g.start or not g.end:
                continue
            if mine is not None and g.system not in mine:
                continue
            sysd = out.get(g.system or "G1")
            if sysd is not None:
                sysd.setdefault("g", []).append((g.name, float(g.start[0]), float(g.start[1]),
                                                 float(g.end[0]), float(g.end[1])))
        if not out:
            name = "G1" if tower is None else f"{tower}-G1"
            k = 2
            while name in m.grid_systems:
                name, k = f"{tower}-G{k}", k + 1
            out[name] = {"type": "Cartesian", "origin": (0.0, 0.0), "rotation": 0.0, "a": [], "b": []}
        return out

    def _tab_titles(self, kind: str):
        return ("Radial lines", "Circles") if kind == "Cylindrical" else ("X Grid", "Y Grid")

    def _save_system(self):
        name = self._current
        if name is None or name not in self._systems:
            return
        d = self._systems[name]
        d["a"], d["b"] = self._rows(self.x_table), self._rows(self.y_table)
        if d["type"] == "Cartesian":
            d["g"] = self._grows(self.g_table)
        d["origin"] = (parse_number(self.ox.text() or "0"), parse_number(self.oy.text() or "0"))
        d["rotation"] = parse_number(self.rot.text() or "0")

    def _switch_system(self, name: str):
        if not name or name not in self._systems:
            return
        if self._current is not None and self._current != name:
            try:
                self._save_system()
            except ValueError as exc:
                QtWidgets.QMessageBox.warning(self, "Invalid value", str(exc))
                self.system_box.blockSignals(True)
                self.system_box.setCurrentText(self._current)
                self.system_box.blockSignals(False)
                return
        d = self._systems[name]
        self._current = name
        kind = d["type"]
        ta, tb = self._tab_titles(kind)
        self.box_a.setTitle(ta)
        self.box_b.setTitle(tb)
        self.x_table.setHorizontalHeaderLabels(["Name", "Angle [deg]" if kind == "Cylindrical" else "X", "Spacing"])
        self.y_table.setHorizontalHeaderLabels(["Name", "Radius" if kind == "Cylindrical" else "Y", "Spacing"])
        self._filling = True
        try:
            for t, rows in ((self.x_table, d["a"]), (self.y_table, d["b"]), (self.g_table, d.get("g", []))):
                t.setRowCount(0)
                for row in rows:
                    self._add_row(t, row)
        finally:
            self._filling = False
        self._spacings(self.x_table)
        self._spacings(self.y_table)
        self.box_g.setEnabled(kind == "Cartesian")
        self._refresh_preview()
        self.type_label.setText(kind)
        self.ox.setText(format_number(d['origin'][0]))
        self.oy.setText(format_number(d['origin'][1]))
        self.rot.setText(format_number(d['rotation']))

    def _new_name(self, base: str) -> str:
        k = 1
        taken = set(self._systems) | set(self.doc.model.grid_systems)  # (the other towers' too)
        while f"{base}{k}" in taken:
            k += 1
        return f"{base}{k}"

    def _add_system(self, kind: str):
        try:
            self._save_system()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid value", str(exc))
            return
        name = self._new_name("G" if kind == "Cartesian" else "C")
        if kind == "Cylindrical":
            rows_a = [(f"{name}-R{k + 1}", float(a)) for k, a in enumerate(range(0, 360, 45))]
            rows_b = [(f"{name}-T{k + 1}", float(r)) for k, r in enumerate((5.0, 10.0))]
        else:
            rows_a = [(f"{name}-{k + 1}", float(x)) for k, x in enumerate((0, 6, 12))]
            rows_b = [(f"{name}-{chr(65 + k)}", float(y)) for k, y in enumerate((0, 6))]
        self._systems[name] = {"type": kind, "origin": (0.0, 0.0), "rotation": 0.0, "a": rows_a, "b": rows_b}
        self.system_box.addItem(name)
        self.system_box.setCurrentText(name)

    def _copy_system(self, src: str):
        """A new system with the lines, origin and rotation of ``src`` (named src_copy)."""
        try:
            self._save_system()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid value", str(exc))
            return
        name, k = f"{src}_copy", 2
        while name in self._systems or name in self.doc.model.grid_systems:
            name, k = f"{src}_copy{k}", k + 1
        self._systems[name] = _copy.deepcopy(self._systems[src])
        import dataclasses as _dc
        for (s_, d_, n_), g in list(self._extras.items()):
            if s_ == src:  # bubble / visibility settings and general lines come along
                self._extras[(name, d_, n_)] = _dc.replace(g, system=name)
        self.system_box.addItem(name)
        self.system_box.setCurrentText(name)

    def _rename_system(self):
        old = self._current
        if old is None:
            return
        new, ok = QtWidgets.QInputDialog.getText(self, "Rename grid system", "Name", text=old)
        new = (new or "").strip()
        if not ok or not new or new == old:
            return
        if new in self._systems or (new in self.doc.model.grid_systems and new not in self._systems):
            QtWidgets.QMessageBox.warning(self, "Grid systems", f"A grid system {new!r} exists already")
            return
        self._save_system()
        self._systems = {(new if k == old else k): v for k, v in self._systems.items()}
        self._extras = {((new if s == old else s), d, n): g for (s, d, n), g in self._extras.items()}
        i = self.system_box.findText(old)
        self._current = new
        self.system_box.blockSignals(True)
        self.system_box.setItemText(i, new)
        self.system_box.blockSignals(False)

    def _delete_system(self):
        if len(self._systems) <= 1 or self._current is None:
            QtWidgets.QMessageBox.information(self, "Grid systems", "The model keeps at least one grid system")
            return
        name = self._current
        del self._systems[name]
        self._current = None
        i = self.system_box.findText(name)
        self.system_box.removeItem(i)
        self._switch_system(self.system_box.currentText())

    # ------------------------------------------------------------ widgets
    @staticmethod
    def _table(headers, rows) -> QtWidgets.QTableWidget:
        t = QtWidgets.QTableWidget(0, len(headers))
        t.setHorizontalHeaderLabels(headers)
        t.horizontalHeader().setStretchLastSection(True)
        for row in rows:
            GridStoriesDialog._add_row(t, row)
        return t

    @staticmethod
    def _add_row(table: QtWidgets.QTableWidget, values):
        r = table.rowCount()
        table.insertRow(r)
        for c, v in enumerate(values):
            # (as the cells are read back: the decimal sign of Options > Number Format)
            table.setItem(r, c, QtWidgets.QTableWidgetItem(format_number(v) if isinstance(v, float) else str(v)))

    def _with_buttons(self, table, blank) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.addWidget(table, 1)
        row = QtWidgets.QHBoxLayout()
        add = QtWidgets.QPushButton("Add")
        add.clicked.connect(lambda _=False: self._add_row(table, blank))
        rm = QtWidgets.QPushButton("Remove")
        rm.clicked.connect(lambda _=False: table.removeRow(table.currentRow()))
        row.addWidget(add)
        row.addWidget(rm)
        row.addStretch(1)
        v.addLayout(row)
        return w

    def _show_level_tab(self, mode: str):
        page, title = (self.z_page, "Z Grid") if mode == "xyz" else (self.story_page, "Story")
        self.levels.setCurrentWidget(page)
        self.box_levels.setTitle(title)

    def _mode_changed(self, mode: str):
        # carry the levels across so switching tabs inside the dialog loses nothing
        try:
            levels = self._levels_from(self.story_table if mode == "xyz" else self.z_table,
                                       "story" if mode == "xyz" else "xyz")
        except ValueError:
            levels = None
        if levels:
            target = self.z_table if mode == "xyz" else self.story_table
            target.setRowCount(0)
            if mode == "xyz":
                for name, z in levels:
                    self._add_row(target, (name, z))
            else:
                prev = None
                for name, z in levels:
                    self._add_row(target, (name, z if prev is None else z - prev))
                    prev = z
        self._show_level_tab(mode)
        self.focus_levels()

    # ------------------------------------------------------------- values
    @staticmethod
    def _rows(table):
        out = []
        for r in range(table.rowCount()):
            a, b = table.item(r, 0), table.item(r, 1)
            name = a.text().strip() if a else ""
            if not name:
                continue
            out.append((name, parse_number(b.text()) if b and b.text().strip() else 0.0))
        return out

    @staticmethod
    def _grows(table):
        """General lines: (name, x1, y1, x2, y2) rows; a line needs two different points."""
        out = []
        for r in range(table.rowCount()):
            it = table.item(r, 0)
            name = it.text().strip() if it else ""
            if not name:
                continue
            v = []
            for c in range(1, 5):
                cell = table.item(r, c)
                v.append(parse_number(cell.text()) if cell and cell.text().strip() else 0.0)
            if abs(v[0] - v[2]) + abs(v[1] - v[3]) <= 0:
                raise ValueError(f"General line {name}: its two points are the same")
            out.append((name, *v))
        return out

    def _levels_from(self, table, mode) -> list:
        rows = self._rows(table)
        if mode == "xyz":
            return sorted(rows, key=lambda t: t[1])
        levels, z = [], 0.0
        for k, (name, h) in enumerate(rows):
            z = h if k == 0 else z + h
            levels.append((name, z))
        return levels

    def accept(self):
        mode = self.switch.mode()
        try:
            self._save_system()
            systems = {k: dict(v) for k, v in self._systems.items()}
            levels = self._levels_from(self.z_table if mode == "xyz" else self.story_table, mode)
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid value", str(exc))
            return
        if not levels:
            QtWidgets.QMessageBox.warning(self, "Levels", "Define at least one level")
            return
        names = [n for n, _ in levels]
        if len(set(names)) != len(names):
            QtWidgets.QMessageBox.warning(self, "Levels", "Level names must be unique")
            return

        for sname, d in systems.items():
            if d["type"] == "Cylindrical" and any(r <= 0 for _, r in d["b"]):
                QtWidgets.QMessageBox.warning(self, "Grid systems", f"{sname}: circle radii must be greater than zero")
                return
        extras = self._extras
        tower = self.tower
        if tower is not None:
            m0 = self.doc.model
            mine = {st.name for st in m0.stories_of(tower)}
            clash = [n for n in names if n in m0.stories and n not in mine]
            if clash:
                QtWidgets.QMessageBox.warning(self, "Levels", f"Story name {clash[0]!r} is used by tower "
                                              f"{m0.tower_of_story(clash[0])} - story names are unique in the model")
                return
            clash = [n for n in systems if n in m0.grid_systems and m0.tower_of_system(n) != tower]
            if clash:
                QtWidgets.QMessageBox.warning(self, "Grid systems", f"Grid system {clash[0]!r} belongs to tower "
                                              f"{m0.tower_of_system(clash[0])}")
                return

        glue = bool(getattr(self.doc, "glue_grids", False))
        self.glued = 0
        self.carried = 0
        m0 = self.doc.model
        old_levels = [(s.name, s.elevation) for s in
                      (m0.stories_of(tower) if tower is not None else m0.stories_bottom_up())]
        # stories: the objects move with them (no question - a story is a level the objects
        # are on); Z lines: only with Move Objects with Grid Lines, what is on a moved line
        carry = self.carry_box.isChecked() if mode == "story" else glue
        drop = []
        if mode == "story" and carry:
            # a deleted story takes what is on it (ETABS); the story above reaches down
            _pairs, gone = m0.pair_levels(old_levels, levels)
            if gone:
                objs = m0.objects_on_levels(gone)
                n = len(objs["frames"]) + len(objs["areas"])
                many = len(gone) > 1
                if n and QtWidgets.QMessageBox.question(
                        self, "Delete stories",
                        f"Stor{'ies' if many else 'y'} {', '.join(gone)}: {n} frame(s) / shell(s) on "
                        f"{'them' if many else 'it'} are deleted with {'them' if many else 'it'}; the story "
                        f"above comes down onto the story under {'them' if many else 'it'}.",
                        QtWidgets.QMessageBox.Ok | QtWidgets.QMessageBox.Cancel,
                        QtWidgets.QMessageBox.Ok) != QtWidgets.QMessageBox.Ok:
                    return
                drop = list(gone)
        self.dropped_strips = 0

        def mutate(model: Model):
            import dataclasses as _dc
            from ..model.objects import GridSystem
            from .grid_tools import glue_moves
            old = model.grid_systems
            # Move Objects with Grid Lines: the joints on an X / Y line whose ordinate changed
            # (its system not moved or turned) move with it - found before anything changes
            moves = []
            for sname, d in (systems.items() if glue else ()):
                gs0 = old.get(sname)
                if gs0 is None or d["type"] != "Cartesian" or gs0.type == "Cylindrical" or \
                        tuple(gs0.origin or (0.0, 0.0)) != tuple(d["origin"]) or \
                        float(gs0.rotation or 0.0) != float(d["rotation"]):
                    continue
                for dirn, rows in (("X", d["a"]), ("Y", d["b"])):
                    for n, o in rows:
                        prev = extras.get((sname, dirn, n))
                        if prev is not None and prev.ordinate != o:
                            moves.append((sname, dirn, prev.ordinate, o))
            shifted = glue_moves(model, moves) if moves else {}
            if drop:
                model.delete_on_levels(drop)
            if carry:
                snapped = []
                self.carried = model.carry_levels(old_levels, levels, tower, on_levels_only=(mode == "xyz"),
                                                  snapped=snapped)
                if snapped:
                    from .modify import _merge_points
                    _merge_points(model, snapped, max(model.options.merge_tolerance, 1e-6))
            # several towers: the other towers' systems and lines stay as they are
            edited = set(model.grid_systems_of(tower)) if tower is not None else set(old)
            model.grid_systems = {n: gs for n, gs in old.items() if n not in edited}
            # (the other towers' lines - their Z lines too - stay; this tower's Z lines are
            # made again from its levels below)
            lines = [g for g in model.grid_lines if g.system not in edited] if tower is not None else []
            for sname, d in systems.items():
                gs0 = old.get(sname)
                gs = _dc.replace(gs0, name=sname) if gs0 is not None else GridSystem(name=sname)
                gs.type, gs.origin, gs.rotation = d["type"], tuple(d["origin"]), float(d["rotation"])
                gs.tower = tower if tower is not None else gs.tower
                model.grid_systems[sname] = gs
                da, db = ("T", "R") if d["type"] == "Cylindrical" else ("X", "Y")
                for dirn, rows in ((da, d["a"]), (db, d["b"])):
                    for n, o in rows:
                        prev = extras.get((sname, dirn, n))
                        gl = _dc.replace(prev, ordinate=o) if prev is not None else \
                            GridLine(system=sname, name=n, direction=dirn, ordinate=o)
                        lines.append(gl)
                # General lines (the General tab)
                for n, x1, y1, x2, y2 in (d.get("g", []) if d["type"] == "Cartesian" else []):
                    prev = extras.get((sname, "General", n))
                    lines.append(_dc.replace(prev, start=(x1, y1), end=(x2, y2)) if prev is not None else
                                 GridLine(system=sname, name=n, direction="General", start=(x1, y1),
                                          end=(x2, y2)))
            model.grid_lines = lines
            for pn, (dx, dy) in shifted.items():
                model.points[pn].x += dx
                model.points[pn].y += dy
            self.glued = len(shifted)
            if tower is not None:
                if mode == "xyz" and model.grid_mode == "xyz":
                    model.set_z_grid(levels, tower)
                elif mode == "xyz":  # every tower to Z grids: this tower's levels first
                    model.set_tower_stories(tower, levels)
                    model.set_grid_mode("xyz")
                else:
                    model.set_grid_mode("story")  # (the other towers' Z lines -> their stories)
                    model.set_tower_stories(tower, levels)
            elif mode == "xyz":
                model.options.grid_mode = "xyz"
                model.set_z_grid(levels)
            else:
                model.options.grid_mode = "story"
                model._stories_from_levels(levels)
            # design strips lie on a story: one left between levels (its story gone or
            # moved away) is deleted
            lost = [n for n, ds in model.design_strips.items() if model.strip_story(ds) is None]
            for n in lost:
                del model.design_strips[n]
            self.dropped_strips = len(lost)

        self.doc.edit(mutate)
        if self.carried or self.glued or self.dropped_strips:
            w = self.parent()
            while w is not None and not isinstance(w, QtWidgets.QMainWindow):
                w = w.parent()
            msg = []
            if self.carried or self.glued:
                msg.append(f"{self.carried + self.glued} joint(s) moved with the "
                           f"{'stories' if mode == 'story' and self.carried else 'grid lines'}")
            if self.dropped_strips:
                msg.append(f"{self.dropped_strips} design strip(s) no longer on a story were deleted")
            if w is not None:
                w.statusBar().showMessage("; ".join(msg), 8000)
        super().accept()


class RestraintDialog(QtWidgets.QDialog):
    def __init__(self, current=FREE6, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Assign Joint Restraints")
        lay = QtWidgets.QVBoxLayout(self)
        self.boxes = []
        grid = QtWidgets.QGridLayout()
        for k, lab in enumerate(("UX", "UY", "UZ", "RX", "RY", "RZ")):
            cb = QtWidgets.QCheckBox(lab)
            cb.setChecked(bool(current[k]))
            self.boxes.append(cb)
            grid.addWidget(cb, k // 3, k % 3)
        lay.addLayout(grid)
        quick = QtWidgets.QHBoxLayout()
        for text, val in (("Fixed", FIXED), ("Pinned", PINNED), ("Free", FREE6)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(lambda _=False, v=val: [cb.setChecked(x) for cb, x in zip(self.boxes, v)])
            quick.addWidget(b)
        lay.addLayout(quick)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def value(self):
        return tuple(cb.isChecked() for cb in self.boxes)


class LoadDialog(QtWidgets.QDialog):
    """Point / frame / area load assignment."""

    def __init__(self, model: Model, kind: str, parent=None):
        super().__init__(parent)
        self.kind = kind
        self.setWindowTitle({"point": "Assign Joint Loads", "frame": "Assign Frame Distributed Loads",
                             "area": "Assign Uniform Area Loads"}[kind])
        f = QtWidgets.QFormLayout(self)
        self.pattern = QtWidgets.QComboBox()
        self.pattern.addItems(list(model.load_patterns))
        f.addRow("Load pattern", self.pattern)
        self.fields: Dict[str, QtWidgets.QLineEdit] = {}
        if kind == "point":
            for lab in ("FX", "FY", "FZ", "MX", "MY", "MZ"):
                self.fields[lab] = QtWidgets.QLineEdit("0")
                f.addRow(lab, self.fields[lab])
        else:
            self.fields["value"] = QtWidgets.QLineEdit("0")
            f.addRow("Value (per length)" if kind == "frame" else "Value (per area)", self.fields["value"])
            self.direction = QtWidgets.QComboBox()
            self.direction.addItems(["Gravity", "X", "Y", "Z"] + (["Local 2", "Local 3"] if kind == "frame" else []))
            f.addRow("Direction", self.direction)
            if kind == "frame":
                self.fields["value_b"] = QtWidgets.QLineEdit("")
                f.addRow("Value at end (trapezoid, optional)", self.fields["value_b"])
            if kind == "area":  # an area load is a load panel made from the area
                self.distribution = QtWidgets.QComboBox()
                self.distribution.addItem("On the area (shells)", "shells")
                self.distribution.addItem("One-way to the frames around it", "one_way")
                self.distribution.addItem("Two-way to the frames around it", "two_way")
                f.addRow("Distribution", self.distribution)
                self.span = QtWidgets.QComboBox()
                self.span.addItems(["X", "Y"])
                f.addRow("One-way span direction", self.span)
        self.replace = QtWidgets.QCheckBox("Replace existing loads in this pattern")
        self.replace.setChecked(True)
        f.addRow(self.replace)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def apply(self, doc: Document, frames=(), areas=(), points=()):
        pat = self.pattern.currentText()
        if not pat:
            raise ModelError("NO_PATTERN", "Define a load pattern first")
        vals = {k: (parse_number(e.text()) if e.text().strip() else None) for k, e in self.fields.items()}
        replace = self.replace.isChecked()
        kind = self.kind
        direction = getattr(self, "direction", None)
        direction = direction.currentText() if direction else "Gravity"

        def mutate(model: Model):
            if kind == "point":
                for n in points:
                    p = model.points[n]
                    if replace:
                        p.loads = [ld for ld in p.loads if ld.pattern != pat]
                    model.add_point_load(n, pat, (vals["FX"] or 0, vals["FY"] or 0, vals["FZ"] or 0),
                                         (vals["MX"] or 0, vals["MY"] or 0, vals["MZ"] or 0))
            elif kind == "frame":
                for n in frames:
                    fr = model.frames[n]
                    if replace:
                        fr.loads = [ld for ld in fr.loads if ld.pattern != pat]
                    model.add_frame_distributed_load(n, pat, vals["value"] or 0.0, vals.get("value_b"),
                                                     direction=direction)
            else:
                from ..model.objects import PanelLoadCase
                dist = self.distribution.currentData()
                span = (1.0, 0.0, 0.0) if self.span.currentText() == "X" else (0.0, 1.0, 0.0)
                for n in areas:
                    a = model.areas[n]
                    if replace:  # this pattern leaves the area's panels
                        a.loads = [ld for ld in a.loads if ld.pattern != pat]
                        for p in [p for p in model.panel_loads.values() if p.area == n]:
                            p.loads = [c for c in p.loads if c.pattern != pat]
                            if not p.loads:
                                del model.panel_loads[p.name]
                    if dist == "shells":
                        model.add_area_load(n, pat, vals["value"] or 0.0, direction=direction)
                    else:
                        model.add_area_panel(n, [PanelLoadCase(pat, vals["value"] or 0.0, direction)],
                                             distribution=dist, span_dir=span if dist == "one_way" else None)

        doc.edit(mutate)


class ChoiceDialog(QtWidgets.QDialog):
    def __init__(self, title: str, label: str, options: Sequence[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        f = QtWidgets.QFormLayout(self)
        self.box = QtWidgets.QComboBox()
        self.box.addItems(list(options))
        f.addRow(label, self.box)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def value(self) -> str:
        return self.box.currentText()


class VectorDialog(QtWidgets.QDialog):
    """A few numeric fields (dX, dY, dZ ...)."""

    def __init__(self, title: str, labels: Sequence[str], defaults: Optional[Sequence[float]] = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        f = QtWidgets.QFormLayout(self)
        self.edits = []
        defaults = defaults or [0.0] * len(labels)
        for lab, val in zip(labels, defaults):
            e = QtWidgets.QLineEdit(format_number(val))
            self.edits.append(e)
            f.addRow(lab, e)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def values(self) -> List[float]:
        return [parse_number(e.text() or "0") for e in self.edits]


class MultiChoiceDialog(QtWidgets.QDialog):
    def __init__(self, title: str, options: Sequence[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        lay = QtWidgets.QVBoxLayout(self)
        self.list = QtWidgets.QListWidget()
        self.list.setSelectionMode(QtWidgets.QAbstractItemView.MultiSelection)
        self.list.addItems(list(options))
        lay.addWidget(self.list)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def values(self) -> List[str]:
        return [i.text() for i in self.list.selectedItems()]


class MassSourceDialog(QtWidgets.QDialog):
    """Define > Mass Source: what the mass of the dynamic cases is made of.  The load patterns
    that give mass are chosen from the model's patterns in a table, each with its multiplier
    (it was one line of text, "name=multiplier, ..." - 13 Dec 2026)."""

    def __init__(self, model, source, parent=None):
        super().__init__(parent)
        from .panels import ScaleTable
        self.setWindowTitle(f"Mass Source {source.name}")
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(QtWidgets.QLabel("<b>Mass source</b>"))
        self.element = QtWidgets.QCheckBox("Element self mass")
        self.added = QtWidgets.QCheckBox("Additional mass")
        self.element.setChecked(bool(source.include_element_mass))
        self.added.setChecked(bool(source.include_added_mass))
        lay.addWidget(self.element)
        lay.addWidget(self.added)
        lay.addWidget(QtWidgets.QLabel("Load patterns (their gravity loads as mass):"))
        self.patterns = ScaleTable(list(source.load_patterns.items()), list(model.load_patterns))
        self.patterns.table.setHorizontalHeaderLabels(["Load pattern", "Multiplier"])
        self.patterns.table.setMinimumHeight(80)
        self.patterns.table.setMaximumHeight(150)
        lay.addWidget(self.patterns)
        lay.addWidget(QtWidgets.QLabel("<b>Mass options</b>"))
        self.lateral = QtWidgets.QCheckBox("Include lateral mass")
        self.vertical = QtWidgets.QCheckBox("Include vertical mass")
        self.lump = QtWidgets.QCheckBox("Lump lateral mass at story levels")
        for cb, on in ((self.lateral, source.include_lateral), (self.vertical, source.include_vertical),
                       (self.lump, source.lump_at_stories)):
            cb.setChecked(bool(on))
            lay.addWidget(cb)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        from .fit import install
        install(self, grow=False)

    def values(self) -> dict:
        """ValueError (its cell shown) for a pattern that is not defined, given twice, or a
        multiplier that is not a number."""
        return {"element": self.element.isChecked(), "added": self.added.isChecked(),
                "patterns": {n: float(v) for n, v in self.patterns.pairs()},
                "lateral": self.lateral.isChecked(), "vertical": self.vertical.isChecked(),
                "lump": self.lump.isChecked()}

    def accept(self):
        try:
            self.values()
        except ValueError as exc:  # (the form stays open on the cell: nothing lost)
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), str(exc))
            return
        super().accept()
