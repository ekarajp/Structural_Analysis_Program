"""Small generic forms used by the ETABS-style menu commands.

``FormDialog(title, fields)`` builds a dialog from field specs::

    ("angle", "Rotation angle (deg)", 0.0)                 # float
    ("n", "Number", 2, {"min": 1, "max": 100})             # int spin box
    ("pin", "Pinned", False)                               # check box
    ("dir", "Direction", "X", {"choices": ["X", "Y"]})     # combo box
    ("size", "Max size", None, {"optional": True})          # float or blank = None
    ("name", "Label", "P1")                                # text
    ("st", "Stories", ["S2"], {"checks": ["S2", "S3"]})     # names to tick (a list)
    ("st", "Stories", [], {"checks": ["S2"], "labels": {"S2": "S2 (T1)"}})  # shown text per name

``values()`` returns {key: value} (VARIES for a field left alone that the picked objects
differ in, see :meth:`FormDialog.set_varies`).  Groups of fields can be separated with
``("-", "Group title")``.  Fields with ``{"row": "Torsion (T)", "col": "Start"}`` one after the
other make one table (a row / a column for each name).

A float field with ``{"item": "line_load"}`` (a display item of
:mod:`structstudio.display_units`) is shown and typed in that item's display
unit (its label gets ``[kgf/m]``) and returned in the model's units.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence

from PySide6 import QtCore, QtWidgets

# the display units of the open model (set by the main window when the model changes)
DISPLAY = {"units": None}


def QtGui_text(rich: str) -> str:
    """A label's text without markup (for messages)."""
    return re.sub(r"<[^>]+>", "", rich).strip()


def display_units():
    return DISPLAY.get("units")


def spin_text(locale: QtCore.QLocale, value: float, places: int) -> str:
    """Match the digits in results and drawings, keeping the input locale's decimal separator."""
    loc = QtCore.QLocale(locale)
    loc.setNumberOptions(loc.numberOptions() | QtCore.QLocale.OmitGroupSeparator)
    text = loc.toString(float(value), "f", places)
    if text.isascii():
        return text
    return "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in text)


class _Varies:
    """The value of a form field nobody touched while the picked objects differ in it (see
    :meth:`FormDialog.set_varies`): each object keeps its own."""

    def __repr__(self):
        return "(varies)"


VARIES = _Varies()
VARIES_TEXT = "varies"


class UnitSpin(QtWidgets.QDoubleSpinBox):
    """A number box that shows a value with the decimals of its unit (Options > Display
    Units: m 2, mm 0, kN 2 ...) and more only when the value needs them (0.075): what is
    typed is kept, never rounded to the decimals shown.  (The boxes of the load tools showed
    four decimals whatever the unit - "0.0000" - and the strips form "0.300 m".)"""

    TYPED = 6  # decimals that can be typed

    def __init__(self, places: int = 2, parent=None):
        super().__init__(parent)
        self.places = max(0, int(places))
        self.setDecimals(max(self.TYPED, self.places))

    def textFromValue(self, v: float) -> str:
        n = self.places
        while n < self.decimals() and abs(round(v, n) - v) > 1e-9 * max(1.0, abs(v)):
            n += 1
        return spin_text(self.locale(), v, n)


class FormDialog(QtWidgets.QDialog):
    size_changed = QtCore.Signal()  # (what it says of a choice became longer or shorter)

    def __init__(self, title: str, fields: Sequence[tuple], parent=None, note: Optional[str] = None,
                 apply_button: bool = False):
        super().__init__(parent)
        self.setWindowTitle(title)
        self._widgets: Dict[str, QtWidgets.QWidget] = {}
        self._kinds: Dict[str, str] = {}
        self._factors: Dict[str, float] = {}  # model value x factor = shown value
        self._varies: Dict[str, Any] = {}  # fields the picked objects differ in, not touched yet
        lay = QtWidgets.QVBoxLayout(self)
        if note:
            lab = QtWidgets.QLabel(note)
            lab.setWordWrap(True)
            lay.addWidget(lab)
        form = QtWidgets.QFormLayout()
        lay.addLayout(form)
        grid = None  # the table the fields with "row" / "col" go in
        for spec in fields:
            key, label = spec[0], spec[1]
            if key == "-" or not (len(spec) > 3 and "row" in spec[3]):
                grid = None
            if key == "-":
                box = QtWidgets.QLabel(f"<b>{label}</b>")
                form.addRow(box)
                continue
            default = spec[2] if len(spec) > 2 else None
            opts: Dict[str, Any] = spec[3] if len(spec) > 3 else {}
            du = display_units()
            if opts.get("item") and du is not None:
                k = du.factor(opts["item"])
                self._factors[key] = k
                if isinstance(default, (int, float)) and not isinstance(default, bool):
                    default = float(default) * k
                    opts = dict(opts, float=True)
                label = f"{label} [{du.label(opts['item'])}]"
            w, kind = self._editor(default, opts)
            self._widgets[key] = w
            self._kinds[key] = kind
            from .symbols import pretty, rich
            if "row" in opts:
                if grid is None:
                    grid = QtWidgets.QGridLayout()
                    grid.setHorizontalSpacing(12)
                    grid.rows, grid.cols = [], []
                    form.addRow(grid)
                for name, names in ((opts["row"], grid.rows), (opts["col"], grid.cols)):
                    if name not in names:
                        names.append(name)
                        lab = QtWidgets.QLabel(rich(name))
                        lab.setTextFormat(QtCore.Qt.RichText)
                        at = (len(names), 0) if names is grid.rows else (0, len(names))
                        grid.addWidget(lab, *at, QtCore.Qt.AlignLeft if at[1] == 0 else QtCore.Qt.AlignHCenter)
                w.setToolTip(label)
                w.setAccessibleName(label)
                if kind == "bool":
                    grid.addWidget(w, grid.rows.index(opts["row"]) + 1, grid.cols.index(opts["col"]) + 1,
                                   QtCore.Qt.AlignHCenter)
                else:
                    w.setMinimumWidth(70)
                    grid.addWidget(w, grid.rows.index(opts["row"]) + 1, grid.cols.index(opts["col"]) + 1)
                continue
            if kind == "bool":
                w.setText(pretty(label))
                form.addRow(w)
            else:
                lab = QtWidgets.QLabel(rich(label))  # m², f′c, I33 with subscripts, φ ...
                lab.setTextFormat(QtCore.Qt.RichText)
                if opts.get("button"):  # (text, function of the field): beside it, e.g. to define what it lists
                    text, slot = opts["button"]
                    b = QtWidgets.QPushButton(text)
                    b.setAutoDefault(False)
                    b.clicked.connect(lambda _=False, ww=w, fn=slot: fn(ww))
                    line = QtWidgets.QHBoxLayout()
                    line.addWidget(w, 1)
                    line.addWidget(b)
                    form.addRow(lab, line)
                    if opts.get("says"):  # (function of the choice: what it is, under the field)
                        what = QtWidgets.QLabel("")
                        what.setWordWrap(True)
                        what.setTextFormat(QtCore.Qt.RichText)  # (read only, in the window's own text colour)
                        what.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
                        what.setObjectName(f"says_{key}")
                        w.currentTextChanged.connect(lambda t, lb=what, fn=opts["says"]: (lb.setText(fn(t)), self.size_changed.emit()))
                        what.setText(opts["says"](w.currentText()))
                        form.addRow("", what)
                else:
                    form.addRow(lab, w)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    @staticmethod
    def _editor(default, opts):
        if "checks" in opts:  # a list of names to tick (value: the ticked names)
            w = QtWidgets.QWidget()
            v = QtWidgets.QVBoxLayout(w)
            v.setContentsMargins(0, 0, 0, 0)
            lst = QtWidgets.QListWidget()
            on = set(default or ())
            labels = opts.get("labels") or {}
            for name in opts["checks"]:
                it = QtWidgets.QListWidgetItem(str(labels.get(name, name)))
                it.setData(QtCore.Qt.UserRole, name)  # the value (the text may carry more)
                it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
                it.setCheckState(QtCore.Qt.Checked if name in on else QtCore.Qt.Unchecked)
                lst.addItem(it)
            lst.setMinimumHeight(min(260, 22 * max(len(opts["checks"]), 3) + 8))
            v.addWidget(lst)
            row = QtWidgets.QHBoxLayout()
            for text, state in (("All", QtCore.Qt.Checked), ("None", QtCore.Qt.Unchecked)):
                b = QtWidgets.QPushButton(text)
                b.clicked.connect(lambda _=False, st=state: [lst.item(i).setCheckState(st)
                                                             for i in range(lst.count())])
                row.addWidget(b)
            row.addStretch(1)
            v.addLayout(row)
            w.list = lst
            return w, "checks"
        if "choices" in opts:
            w = QtWidgets.QComboBox()
            w.addItems([str(c) for c in opts["choices"]])
            if default is not None and str(default) in [str(c) for c in opts["choices"]]:
                w.setCurrentText(str(default))
            return w, "choice"
        if isinstance(default, bool):
            w = QtWidgets.QCheckBox()
            w.setChecked(default)
            return w, "bool"
        if isinstance(default, int) and not opts.get("float"):
            w = QtWidgets.QSpinBox()
            w.setRange(int(opts.get("min", -10 ** 6)), int(opts.get("max", 10 ** 6)))
            w.setValue(default)
            return w, "int"
        if isinstance(default, float) or opts.get("optional") or opts.get("float"):
            from .numbers import format_number
            w = QtWidgets.QLineEdit("" if default is None else format_number(float(default), ".10g"))
            if opts.get("optional"):
                w.setPlaceholderText("(none)")
            return w, "float?" if opts.get("optional") else "float"
        w = QtWidgets.QLineEdit("" if default is None else str(default))
        return w, "text"

    @staticmethod
    def _check_name(it) -> str:
        v = it.data(QtCore.Qt.UserRole)
        return it.text() if v is None else v

    # ---- several objects with different values
    def set_varies(self, keys) -> None:
        """The fields ``keys`` stand for objects with different values: shown empty /
        half-ticked with "varies", and given by :meth:`values` as VARIES until touched."""
        for key in keys:
            w, kind = self._widgets.get(key), self._kinds.get(key)
            if w is None or kind == "checks" or key in self._varies:
                continue
            if kind == "bool":
                text = w.text()
                w.setTristate(True)
                w.setCheckState(QtCore.Qt.PartiallyChecked)
                w.setText(f"{text}  ({VARIES_TEXT})")
                self._varies[key] = text
                w.clicked.connect(lambda _=False, k=key: self._touch(k))
            elif kind == "choice":
                w.insertItem(0, f"({VARIES_TEXT})")
                w.setCurrentIndex(0)
                self._varies[key] = True
                w.activated.connect(lambda i, k=key: self._touch(k) if i > 0 else None)
            elif kind == "int":
                self._varies[key] = w.minimum()
                w.setMinimum(w.minimum() - 1)
                w.setSpecialValueText(VARIES_TEXT)
                w.setValue(w.minimum())
                w.valueChanged.connect(lambda v, k=key: self._touch(k) if v > self._widgets[k].minimum() else None)
            else:
                self._varies[key] = w.placeholderText()
                w.clear()
                w.setPlaceholderText(VARIES_TEXT)
                w.textEdited.connect(lambda _t, k=key: self._touch(k))

    def _touch(self, key: str) -> None:
        """The user gave the field ``key`` a value: it is for every picked object now."""
        if key not in self._varies:
            return
        was = self._varies.pop(key)
        w, kind = self._widgets[key], self._kinds[key]
        if kind == "bool":
            w.setText(was)
            w.setTristate(False)
        elif kind == "choice":
            w.removeItem(0)
        elif kind == "int":
            w.setSpecialValueText("")
            w.setMinimum(was)
        else:
            w.setPlaceholderText(was)

    def values(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for key, w in self._widgets.items():
            kind = self._kinds[key]
            if key in self._varies:
                out[key] = VARIES
                continue
            if kind == "bool":
                out[key] = w.isChecked()
            elif kind == "checks":
                out[key] = [self._check_name(w.list.item(i)) for i in range(w.list.count())
                            if w.list.item(i).checkState() == QtCore.Qt.Checked]
            elif kind == "int":
                out[key] = w.value()
            elif kind == "choice":
                out[key] = w.currentText()
            elif kind in ("float", "float?"):
                t = w.text().strip()
                if not t:
                    out[key] = None if kind == "float?" else 0.0
                else:
                    from .numbers import parse_number
                    try:
                        out[key] = parse_number(t) / self._factors.get(key, 1.0)
                    except ValueError:
                        raise ValueError(f"{self._label_of(key)}: {t!r} is not a number") from None
            else:
                out[key] = w.text()
        return out

    def _label_of(self, key: str) -> str:
        w = self._widgets.get(key)
        lay = self.findChild(QtWidgets.QFormLayout)
        if w is not None and lay is not None:
            lab = lay.labelForField(w)
            if isinstance(lab, QtWidgets.QLabel):
                return QtGui_text(lab.text())
        return key

    def bad_field(self) -> Optional[str]:
        """The key of the first number field that cannot be read (None: all fine)."""
        from .numbers import parse_number
        for key, w in self._widgets.items():
            if self._kinds[key] in ("float", "float?"):
                t = w.text().strip()
                if t:
                    try:
                        parse_number(t)
                    except ValueError:
                        return key
        return None

    def accept(self):
        # a number that cannot be read keeps the form open on its field (nothing lost)
        key = self.bad_field()
        if key is not None:
            w = self._widgets[key]
            QtWidgets.QMessageBox.warning(self, self.windowTitle() or "Invalid number",
                                          f"{self._label_of(key)}: {w.text().strip()!r} is not a number.\n"
                                          "Correct it (or press Cancel).")
            w.setFocus()
            w.selectAll()
            return
        super().accept()

    def set_value(self, key: str, value):
        self._touch(key)
        w, kind = self._widgets[key], self._kinds[key]
        if kind == "bool":
            w.setChecked(bool(value))
        elif kind == "checks":
            on = set(value or ())
            for i in range(w.list.count()):
                it = w.list.item(i)
                it.setCheckState(QtCore.Qt.Checked if self._check_name(it) in on else QtCore.Qt.Unchecked)
        elif kind == "int":
            w.setValue(int(value))
        elif kind == "choice":
            w.setCurrentText(str(value))
        else:
            if isinstance(value, float):
                value = value * self._factors.get(key, 1.0)
            from .numbers import format_number
            w.setText("" if value is None else (format_number(value) if isinstance(value, float) else str(value)))


def ask(parent, title: str, fields: Sequence[tuple], note: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Show a :class:`FormDialog`; the values, or None when cancelled."""
    d = FormDialog(title, fields, parent, note)
    if d.exec() != QtWidgets.QDialog.Accepted:
        return None
    try:
        return d.values()
    except ValueError as exc:
        QtWidgets.QMessageBox.warning(parent, title, f"Invalid number: {exc}")
        return None


class TabbedFormDialog(QtWidgets.QDialog):
    """Several :class:`FormDialog`-style pages in tabs (e.g. Edit > Replicate)."""

    def __init__(self, title: str, pages: Sequence[tuple], parent=None, extra: Sequence[tuple] = (),
                 validate=None):
        """``validate(key, values) -> message or None``: OK with a message keeps the form
        open (the message shown; an empty message: open without one)."""
        super().__init__(parent)
        self.validate = validate
        self.setWindowTitle(title)
        lay = QtWidgets.QVBoxLayout(self)
        self.tabs = QtWidgets.QTabWidget()
        self.pages: List[FormDialog] = []
        self.keys: List[str] = []
        for key, label, fields in pages:
            page = FormDialog(label, fields, self)
            page.layout().itemAt(page.layout().count() - 1).widget().hide()  # its own OK / Cancel
            page.setWindowFlags(QtCore.Qt.Widget)
            self.tabs.addTab(page, label)
            self.pages.append(page)
            self.keys.append(key)
        lay.addWidget(self.tabs)
        self.extra = FormDialog("", extra, self) if extra else None
        if self.extra is not None:
            self.extra.layout().itemAt(self.extra.layout().count() - 1).widget().hide()
            self.extra.setWindowFlags(QtCore.Qt.Widget)
            lay.addWidget(self.extra)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def accept(self):
        if self.validate is not None:
            try:
                kind, vals = self.result_values()
                why = self.validate(kind, vals)
            except ValueError as exc:
                why = f"Invalid number: {exc}"
            if why is not None:
                if why:
                    QtWidgets.QMessageBox.information(self, self.windowTitle(), why)
                return
        super().accept()

    def result_values(self):
        i = self.tabs.currentIndex()
        vals = self.pages[i].values()
        if self.extra is not None:
            vals.update(self.extra.values())
        return self.keys[i], vals
