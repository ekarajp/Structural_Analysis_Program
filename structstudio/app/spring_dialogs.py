"""Define > Spring Properties: point, line and area springs, soil profiles, and the links a spring may use.

One list window for every kind (:class:`SpringListDialog`).  A window works on a :class:`Draft` - copies of the
definitions; its OK hands the draft to the window it was opened from, or - the first one - puts it in the model in one
undo step.  Cancel leaves what was there, at every level.  The objects keep their property when it is renamed.
"""
from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from ..model import ModelError
from ..model import springs as SM
from ..model.nonlinear import LinkDOF, LinkProperty
from .fit import FitsScreen
from .numbers import get_number, parse_number, set_number

TABLES = {"point": "point_spring_properties", "frame": "line_spring_properties", "area": "area_spring_properties",
          "link": "link_properties", "soil": "soil_profiles"}
TITLES = {"point": "Point Springs", "frame": "Line Springs", "area": "Area Springs", "link": "Link Properties",
          "soil": "Soil Profiles"}
ONE = {"point": "Point Spring", "frame": "Line Spring", "area": "Area Spring", "link": "Link Property", "soil": "Soil Profile"}
NOUNS = {"point": "Property", "frame": "Property", "area": "Property", "link": "Property", "soil": "Soil Profile"}
PREFIX = {"point": "PS", "frame": "LS", "area": "AS", "link": "LK", "soil": "SP"}
WHERE = {"point": "Assign > Joint > Springs", "frame": "Assign > Frame > Line Springs",
         "area": "Assign > Slab / Wall > Area Springs"}
PALETTE = ("#2ca02c", "#d9a400", "#7f7f7f", "#1f77b4", "#d62728", "#9467bd", "#17a2b8", "#e377c2")
SOIL_COLORS = ("#c9a26b", "#a9b18f", "#8f7a66", "#d8c79a", "#9aa7b0", "#b5876b", "#7e8c6a", "#cbb8a0")
DIRECTIONS = ("U1", "U2", "U3", "R1", "R2", "R3")
DIRECTION_WORDS = ("U1 along axis 1", "U2 along axis 2", "U3 along axis 3", "R1 about axis 1", "R2 about axis 2",
                   "R3 about axis 3")
TYPE_WORDS = (("Linear", "Linear"), ("Fixed", "Fixed"), ("Gap", "Gap (compression only)"), ("Hook", "Hook (tension only)"),
              ("MultiLinearElastic", "Multilinear elastic"), ("MultiLinear", "Multilinear plastic"), ("Wen", "Plastic (Wen)"),
              ("ElasticPP", "Elastic-plastic"), ("Damper", "Damper"))
ERROR, WARN = "#c0392b", "#a66a00"


def color_of(prop) -> str:
    return getattr(prop, "color", None) or PALETTE[0]


# ------------------------------------------------------------------ the definitions being edited
class Draft:
    """Copies of the spring definitions and the names they have in the model."""

    def __init__(self, model):
        self.model = model
        self.units = model.units
        self.tables: Dict[str, Dict[str, object]] = {k: copy.deepcopy(getattr(model, t)) for k, t in TABLES.items()}
        self.origin: Dict[str, Dict[str, str]] = {k: {n: n for n in t} for k, t in self.tables.items()}

    def copy(self) -> "Draft":
        d = Draft.__new__(Draft)
        d.model, d.units = self.model, self.units
        d.tables, d.origin = copy.deepcopy(self.tables), copy.deepcopy(self.origin)
        return d

    def take(self, other: "Draft") -> None:
        """What another window made of a copy of this draft - in place: windows open on this one see it."""
        for k in self.tables:
            self.tables[k].clear()
            self.tables[k].update(other.tables[k])
            self.origin[k].clear()
            self.origin[k].update(other.origin[k])

    def new_name(self, kind: str) -> str:
        n = 1
        while f"{PREFIX[kind]}{n}" in self.tables[kind]:
            n += 1
        return f"{PREFIX[kind]}{n}"

    def rename(self, kind: str, old: str, new: str) -> None:
        t = self.tables[kind]
        if new == old or new in t:
            return
        items = [(new if k == old else k, v) for k, v in t.items()]
        t.clear()
        t.update(items)
        t[new].name = new
        if old in self.origin[kind]:
            self.origin[kind][new] = self.origin[kind].pop(old)
        if kind == "link":
            for p in self.tables["point"].values():
                for r in p.links:
                    r.link = new if r.link == old else r.link
            for k in ("frame", "area"):
                for p in self.tables[k].values():
                    p.link = new if p.link == old else p.link

    def users(self, kind: str, name: str) -> List[str]:
        """What uses a definition: objects of the model, spring properties of the draft."""
        was = self.origin[kind].get(name)
        if kind in ("point", "frame", "area"):
            return SM.users_of(self.model, kind, was) if was else []
        if kind != "link":
            return []
        out = [f"{p.name} (point)" for p in self.tables["point"].values() if any(r.link == name for r in p.links)]
        for k, word in (("frame", "line"), ("area", "area")):
            out += [f"{p.name} ({word})" for p in self.tables[k].values() if p.link == name]
        return out + [f"link {lk.name}" for lk in self.model.links.values() if was and lk.property == was]

    def commit(self, doc) -> bool:
        """Into the model, one undo step; False when nothing was changed."""
        from ..model.base import to_dict
        from ..model.rename import rename_many
        from .commands import checked_edit
        m = doc.model
        same = all(to_dict(getattr(m, TABLES[k])) == to_dict(t) and list(getattr(m, TABLES[k])) == list(t)
                   for k, t in self.tables.items())
        if same:
            return False
        tables, origin = self.tables, self.origin

        def mutate(model):
            for k, table in TABLES.items():
                pairs = [(was, now) for now, was in origin[k].items() if was != now]
                rename_many(model, table, [(was, f"\x00{i}") for i, (was, _n) in enumerate(pairs)])
                rename_many(model, table, [(f"\x00{i}", now) for i, (_w, now) in enumerate(pairs)])
            for k, table in TABLES.items():
                target = getattr(model, table)
                target.clear()
                target.update(copy.deepcopy(tables[k]))
        checked_edit(doc, mutate, "spring properties")
        return True


# ------------------------------------------------------------------ small parts
class Num(QtWidgets.QLineEdit):
    """A number with its unit beside it: red while it cannot be read; ``value()`` tells which field is wrong."""

    def __init__(self, value: Optional[float], what: str, optional: bool = False, width: int = 96):
        super().__init__()
        self.what, self.optional = what, optional
        self.setMinimumWidth(width)
        self.setAlignment(QtCore.Qt.AlignRight)
        self.setAccessibleName(what)
        self.set(value)
        self.textChanged.connect(self._mark)

    def set(self, value: Optional[float]) -> None:
        if value is None:
            self.clear()
        else:
            set_number(self, float(value), ".8g")

    def _mark(self, *_):
        self.setStyleSheet("" if self.ok() else f"border: 1px solid {ERROR};")

    def ok(self) -> bool:
        try:
            self.value()
            return True
        except ValueError:
            return False

    def value(self) -> Optional[float]:
        if not self.text().strip():
            if self.optional:
                return None
            raise ValueError(f"{self.what}: type a number")
        try:
            return get_number(self)
        except ValueError:
            raise ValueError(f"{self.what}: {self.text().strip()!r} is not a number") from None


class ColorButton(QtWidgets.QPushButton):
    changed = QtCore.Signal()

    def __init__(self, color: str):
        super().__init__()
        self.setFixedWidth(64)
        self.setToolTip("Colour on screen")
        self.setAccessibleName("Colour")
        self.clicked.connect(self._pick)
        self.set(color)

    def set(self, color: str):
        self.color = color
        self.setStyleSheet(f"background-color: {color}; border: 1px solid #666; min-height: 18px;")

    def _pick(self):
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(self.color), self, "Colour")
        if c.isValid():
            self.set(c.name())
            self.changed.emit()


def _button(text: str, slot, tip: str = "") -> QtWidgets.QPushButton:
    b = QtWidgets.QPushButton(text)
    b.setAutoDefault(False)
    b.clicked.connect(lambda *_: slot())
    if tip:
        b.setToolTip(tip)
    return b


def _ok_cancel(dlg, orientation=QtCore.Qt.Horizontal) -> QtWidgets.QDialogButtonBox:
    bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel, orientation)
    bb.accepted.connect(dlg.accept)
    bb.rejected.connect(dlg.reject)
    for b in bb.buttons():
        b.setAutoDefault(False)
        b.setDefault(False)
    return bb


def _unit(units, kind: str) -> str:
    F, L = units.force, units.length
    return {"kt": f"{F}/{L}", "kr": f"{F}·{L}/rad", "line": f"{F}/{L}/{L}", "line_r": f"{F}/rad", "area": f"{F}/{L}/{L}²",
            "ct": f"{F}·s/{L}", "cr": f"{F}·{L}·s/rad"}[kind]


class AxesPicture(QtWidgets.QWidget):
    """The spring's axes on what it supports, and which way a one-way spring holds.  ``kind`` point / frame / area;
    ``axes`` rows 1 2 3 in global; ``ways`` {axis 0..2: -1 compression only, +1 tension only}."""

    AXIS = ("#d62728", "#2ca02c", "#1f77b4")

    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind
        self.axes = np.eye(3) if kind != "frame" else np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])
        self.ways: Dict[int, int] = {}
        self.setMinimumSize(210, 190)
        self.setAccessibleName("Axes")

    def show_axes(self, axes, ways=None):
        self.axes, self.ways = np.asarray(axes, float), dict(ways or {})
        self.setToolTip("  ".join(f"{i + 1}: {'holds towards -' if s < 0 else 'holds towards +'}{i + 1} only"
                                  for i, s in sorted(self.ways.items())))
        self.update()

    def _at(self, v) -> QtCore.QPointF:
        x, y, z = (float(c) for c in v)
        s = 0.30 * min(self.width(), self.height())
        c = QtCore.QPointF(self.width() * 0.46, self.height() * 0.56)
        return c + QtCore.QPointF(s * (0.86 * x + 0.60 * y), s * (0.38 * x - 0.42 * y - 1.0 * z))

    def _arrow(self, p, a, b, color, label="", dashed=False, width=2.2):
        A, B = self._at(a), self._at(b)
        pen = QtGui.QPen(QtGui.QColor(color), width)
        if dashed:
            pen.setStyle(QtCore.Qt.DashLine)
        p.setPen(pen)
        p.drawLine(A, B)
        d = B - A
        n = math.hypot(d.x(), d.y())
        if n > 1:
            u = d / n
            w = QtCore.QPointF(-u.y(), u.x())
            p.setPen(QtGui.QPen(QtGui.QColor(color), 1))
            p.setBrush(QtGui.QColor(color))
            p.drawPolygon(QtGui.QPolygonF([B, B - u * 9 + w * 4, B - u * 9 - w * 4]))
            if label:
                p.drawText(QtCore.QRectF(B.x() + u.x() * 11 - 40, B.y() + u.y() * 11 - 9, 80, 18), QtCore.Qt.AlignCenter,
                           label)

    def paintEvent(self, _ev):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        pal = self.palette()
        text, base = pal.color(QtGui.QPalette.Text), pal.color(QtGui.QPalette.Base)
        p.fillRect(self.rect(), base)
        grey = QtGui.QColor(text)
        grey.setAlpha(110)
        if self.kind == "area":
            q = QtGui.QPolygonF([self._at(v) for v in ((-0.9, -0.7, 0), (0.9, -0.7, 0), (0.9, 0.7, 0), (-0.9, 0.7, 0))])
            fill = QtGui.QColor(text)
            fill.setAlpha(28)
            p.setBrush(fill)
            p.setPen(QtGui.QPen(grey, 1.2))
            p.drawPolygon(q)
        elif self.kind == "frame":
            p.setPen(QtGui.QPen(grey, 7, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
            p.drawLine(self._at((-1.15, 0, 0)), self._at((1.15, 0, 0)))
        else:  # the global axes, faint, behind the link's
            for k, n in enumerate("XYZ"):
                e = np.zeros(3)
                e[k] = 1.45
                self._arrow(p, np.zeros(3), e, grey.name(QtGui.QColor.HexArgb), n, width=1.2)
        for k in range(3):
            self._arrow(p, np.zeros(3), self.axes[k] * 1.05, self.AXIS[k], str(k + 1))
        for k, sign in self.ways.items():  # the side that bears: a heavy arrow into it and the ground
            e = self.axes[k] * sign
            self._arrow(p, e * 0.25, e * 0.95, self.AXIS[k], width=4.5)
            side = self.axes[(k + 1) % 3]
            a, b = self._at(e * 1.05 - side * 0.5), self._at(e * 1.05 + side * 0.5)
            p.setPen(QtGui.QPen(text, 2))
            p.drawLine(a, b)
            d = self._at(e) - self._at(np.zeros(3))
            n = math.hypot(d.x(), d.y()) or 1.0
            for t in np.linspace(0.05, 0.95, 7):
                s = a + (b - a) * float(t)
                p.drawLine(s, s + d / n * 7 + (b - a) / (math.hypot((b - a).x(), (b - a).y()) or 1.0) * -5)
        p.end()


class _Form(FitsScreen, QtWidgets.QDialog):
    """A property's window: name, colour, notes; its own fields; what is wrong with it, as it is typed."""

    GROWS = False  # (a table in it takes the height there is)

    def __init__(self, parent, kind: str, draft: Draft, prop, title: str, taken: Sequence[str]):
        super().__init__(parent)
        self.kind, self.draft, self.prop = kind, draft, copy.deepcopy(prop)
        self.taken = set(taken)
        self.setWindowTitle(title)
        self.lay = QtWidgets.QVBoxLayout(self)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Name"))
        self.name = QtWidgets.QLineEdit(prop.name)
        self.name.setAccessibleName("Name")
        top.addWidget(self.name, 1)
        self.color = None
        if hasattr(prop, "color"):
            self.color = ColorButton(color_of(prop))
            top.addWidget(self.color)
        self.notes = prop.notes
        self.notes_btn = _button("Notes...", self.edit_notes)
        top.addWidget(self.notes_btn)
        self.lay.addLayout(top)
        self.message = QtWidgets.QLabel("")
        self.message.setWordWrap(True)
        self.message.setTextFormat(QtCore.Qt.RichText)
        self.build()
        if not self.GROWS:
            self.lay.addStretch(1)
        self.lay.addWidget(self.message)
        self.lay.addWidget(_ok_cancel(self))
        self.name.textChanged.connect(lambda *_: self.check())
        self.check()

    def edit_notes(self):
        text, ok = QtWidgets.QInputDialog.getMultiLineText(self, "Notes", self.name.text(), self.notes)
        if ok:
            self.notes = text

    # to be given: build(), read(prop) - the fields into it (ValueError: which cannot be read), problems(prop)
    def problems(self, prop) -> List[Tuple[str, str]]:
        return SM.property_problems(self.kind, prop, self.draft.tables["link"])

    def result_property(self):
        p = copy.deepcopy(self.prop)
        name = self.name.text().strip()
        if not name:
            raise ValueError("Type a name")
        if name in self.taken or name.lower() in ("none", "(varies)"):
            raise ValueError(f"The name {name} is used: choose another")
        p.name = name
        if self.color is not None:
            p.color = self.color.color
        p.notes = self.notes
        self.read(p)
        return p

    def check(self, *_) -> List[Tuple[str, str]]:
        try:
            p = self.result_property()
            found = self.problems(p)
            self.shown(p)
        except ValueError as exc:
            found = [("error", str(exc))]
        self.message.setText("<br>".join(
            f"<span style='color:{ERROR if s == 'error' else WARN if s == 'warning' else 'gray'}'>"
            f"{t[:1].upper() + t[1:]}</span>".replace("&", "&amp;") for s, t in found))
        self.message.setVisible(bool(found))
        return found

    def shown(self, prop):
        """What the window shows of the values (a picture)."""

    def accept(self):
        found = self.check()
        if any(s == "error" for s, _t in found):
            QtWidgets.QApplication.beep()
            return
        twice = [t for s, t in found if s == "warning" and "times" in t]
        if twice and QtWidgets.QMessageBox.question(
                self, "Same link twice", "\n".join(t[:1].upper() + t[1:] for t in twice) + "\n\nKeep them all?") \
                != QtWidgets.QMessageBox.Yes:
            return
        self.prop = self.result_property()
        super().accept()

    # the link registry from a property's window
    def manage_links(self, combo=None):
        """Link Properties...: define them; the one marked there is not taken unless asked (Use)."""
        d = SpringListDialog(None, "link", self, draft=self.draft, select=combo.currentData() if combo is not None else None,
                             use=combo is not None)
        if d.exec() == QtWidgets.QDialog.Accepted:
            self.refill_links()
            if combo is not None and d.used:
                combo.setCurrentIndex(max(0, combo.findData(d.used)))
        self.check()

    def refill_links(self):
        for c in self.findChildren(QtWidgets.QComboBox, "links"):
            cur = c.currentData()
            c.blockSignals(True)
            fill_links(c, self.draft, cur)
            c.blockSignals(False)


def fill_links(combo: QtWidgets.QComboBox, draft: Draft, current: Optional[str]) -> None:
    combo.clear()
    combo.addItem("(choose)" if draft.tables["link"] else "(none defined)", "")
    for n in draft.tables["link"]:
        combo.addItem(n, n)
    if current and current not in draft.tables["link"]:
        combo.addItem(f"{current} (missing)", current)
    combo.setCurrentIndex(max(0, combo.findData(current or "")))


def link_combo(form: _Form, current: Optional[str]) -> QtWidgets.QComboBox:
    c = QtWidgets.QComboBox()
    c.setObjectName("links")
    c.setAccessibleName("Link property")
    fill_links(c, form.draft, current)
    c.currentIndexChanged.connect(form.check)
    return c


class PointSpringForm(_Form):
    GROWS = True

    def build(self):
        U, p = self.draft.units, self.prop
        row = QtWidgets.QHBoxLayout()
        g = QtWidgets.QGroupBox("Stiffness - global axes")
        gl = QtWidgets.QGridLayout(g)
        self.k: List[Num] = []
        for i, ax in enumerate("XYZ"):
            for j, (vals, word, unit) in enumerate(((p.stiffness, f"Along {ax}", _unit(U, "kt")),
                                                    (p.rotational, f"About {ax}", _unit(U, "kr")))):
                n = Num(vals[i], word)
                n.textChanged.connect(self.check)
                gl.addWidget(QtWidgets.QLabel(word), i, 3 * j)
                gl.addWidget(n, i, 3 * j + 1)
                gl.addWidget(QtWidgets.QLabel(unit), i, 3 * j + 2)
                self.k.append(n)
        row.addWidget(g, 1)
        self.picture = AxesPicture("point")
        row.addWidget(self.picture)
        self.lay.addLayout(row)
        b = QtWidgets.QGroupBox("Links to the ground at the joint")
        bl = QtWidgets.QHBoxLayout(b)
        self.table = QtWidgets.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Link property", "Axis 1 along", "Axis 2 angle (deg)"])
        self.table.horizontalHeaderItem(2).setToolTip("Turns axis 2 about +1, right-hand rule. At 0: axis 2 points up; with "
                                                      "a vertical axis 1, along +X")
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.table.verticalHeader().setDefaultSectionSize(28)
        self.table.setMinimumHeight(130)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.itemSelectionChanged.connect(self._axes)
        bl.addWidget(self.table, 1)
        col = QtWidgets.QVBoxLayout()
        self.add_btn = _button("Add", lambda: self.add_row())
        self.del_btn = _button("Delete", self.delete_row)
        col.addWidget(self.add_btn)
        col.addWidget(self.del_btn)
        col.addStretch(1)
        col.addWidget(_button("Link Properties...", self.manage_links))
        bl.addLayout(col)
        self.lay.addWidget(b, 1)
        for r in p.links:
            self.add_row(r)

    def add_row(self, link: Optional[SM.SpringLink] = None):
        names = list(self.draft.tables["link"])
        link = link or SM.SpringLink(names[0] if len(names) == 1 else "", "+Z", 0.0)
        r = self.table.rowCount()
        self.table.insertRow(r)
        self.table.setCellWidget(r, 0, link_combo(self, link.link))
        ax = QtWidgets.QComboBox()
        ax.addItems(list(SM.AXIAL_DIRECTIONS))
        ax.setCurrentText(link.axis)
        ax.setAccessibleName("Axis 1 along")
        ax.currentIndexChanged.connect(self.check)
        self.table.setCellWidget(r, 1, ax)
        n = Num(link.angle, "Axis 2 angle", width=60)
        n.textChanged.connect(self.check)
        self.table.setCellWidget(r, 2, n)
        self.table.selectRow(r)
        self.check()

    def delete_row(self):
        r = self.table.currentRow()
        if r >= 0:
            self.table.removeRow(r)
            self.check()

    def rows(self) -> List[SM.SpringLink]:
        t = self.table
        return [SM.SpringLink(t.cellWidget(r, 0).currentData() or "", t.cellWidget(r, 1).currentText(),
                              t.cellWidget(r, 2).value()) for r in range(t.rowCount())]

    def read(self, p):
        v = [n.value() for n in self.k]
        p.stiffness, p.rotational = tuple(v[0::2]), tuple(v[1::2])
        p.links = self.rows()

    def _axes(self):
        from ..mesh.supports import link_axes
        r = self.table.currentRow()
        try:
            rows = self.rows()
            lk = rows[r] if 0 <= r < len(rows) else None
        except ValueError:
            return
        if lk is None:
            self.picture.show_axes(np.eye(3) * 0.0)
            return
        prop = self.draft.tables["link"].get(lk.link)
        ways = {DIRECTIONS.index(d.dof): -1 if d.type == "Gap" else 1 for d in (prop.dofs if prop else ())
                if d.type in ("Gap", "Hook") and d.dof.startswith("U")}
        self.picture.show_axes(link_axes(lk.axis, lk.angle), ways)

    def shown(self, p):
        self.del_btn.setEnabled(self.table.rowCount() > 0)
        self._axes()


class _DistributedForm(_Form):
    """Line and area springs: a stiffness per length / area with its one-way options, or a link property."""

    AXES: Tuple[Tuple[int, str], ...] = ()

    def build(self):
        U, p = self.draft.units, self.prop
        line = self.kind == "frame"
        self.by_values = QtWidgets.QRadioButton("Stiffness")
        self.by_link = QtWidgets.QRadioButton("Link property")
        (self.by_link if p.link is not None else self.by_values).setChecked(True)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.by_values)
        row.addWidget(self.by_link)
        row.addStretch(1)
        self.lay.addLayout(row)
        mid = QtWidgets.QHBoxLayout()
        left = QtWidgets.QVBoxLayout()
        self.values_box = QtWidgets.QGroupBox("Per unit length - local axes of the frame" if line
                                              else "Per unit area - local axes of the shell")
        gl = QtWidgets.QGridLayout(self.values_box)
        unit = _unit(U, "line" if line else "area")
        self.k: List[Num] = []
        self.ways: Dict[int, QtWidgets.QComboBox] = {}
        for i in range(3):
            n = Num(p.stiffness[i], f"Local {i + 1}")
            n.textChanged.connect(self.check)
            self.k.append(n)
            gl.addWidget(QtWidgets.QLabel(f"Local {i + 1}"), i, 0)
            gl.addWidget(n, i, 1)
            gl.addWidget(QtWidgets.QLabel(unit), i, 2)
            opt = getattr(p, f"nonlinear{i + 1}", None)
            if opt is not None:
                c = QtWidgets.QComboBox()
                for key in SM.ONE_WAY:
                    c.addItem(SM.ONE_WAY_TEXT[key], key)
                c.setCurrentIndex(max(0, c.findData(opt)))
                c.setAccessibleName(f"Local {i + 1} acts")
                c.setToolTip(f"Compression: the object moves towards -{i + 1}, tension: towards +{i + 1}")
                c.currentIndexChanged.connect(self.check)
                self.ways[i] = c
                gl.addWidget(c, i, 3)
        self.rot = None
        if line:
            self.rot = Num(p.rotational, "About local 1")
            self.rot.textChanged.connect(self.check)
            gl.addWidget(QtWidgets.QLabel("About local 1"), 3, 0)
            gl.addWidget(self.rot, 3, 1)
            gl.addWidget(QtWidgets.QLabel(_unit(U, "line_r")), 3, 2)
        left.addWidget(self.values_box)
        self.link_box = QtWidgets.QGroupBox("Link property - axes of the " + ("frame" if line else "shell"))
        ll = QtWidgets.QVBoxLayout(self.link_box)
        r2 = QtWidgets.QHBoxLayout()
        self.link = link_combo(self, p.link)
        r2.addWidget(self.link, 1)
        r2.addWidget(_button("Link Properties...", lambda: self.manage_links(self.link)))
        ll.addLayout(r2)
        self.link_note = QtWidgets.QLabel("")
        self.link_note.setWordWrap(True)
        ll.addWidget(self.link_note)
        left.addWidget(self.link_box)
        self.says = QtWidgets.QLabel("")
        self.says.setWordWrap(True)
        left.addWidget(self.says)
        left.addStretch(1)
        mid.addLayout(left, 1)
        self.picture = AxesPicture(self.kind)
        self.picture.setFixedHeight(220)
        mid.addWidget(self.picture, 0, QtCore.Qt.AlignTop)
        self.lay.addLayout(mid)
        self.by_link.toggled.connect(lambda *_: self.check())

    def read(self, p):
        if self.by_link.isChecked():
            p.link = self.link.currentData() or ""
        else:
            p.link = None
            p.stiffness = tuple(n.value() for n in self.k)
            if self.rot is not None:
                p.rotational = self.rot.value()
            for i, c in self.ways.items():
                setattr(p, f"nonlinear{i + 1}", c.currentData())

    def check(self, *_):
        on = self.by_link.isChecked()
        self.values_box.setVisible(not on)
        self.link_box.setVisible(on)
        return super().check()

    def shown(self, p):
        U = self.draft.units
        ways, said = {}, []
        lk = self.draft.tables["link"].get(p.link) if p.link is not None else None
        if p.link is None:
            for i in self.ways:
                opt = getattr(p, f"nonlinear{i + 1}")
                if opt != "None":
                    ways[i] = -1 if opt == "Compression Only" else 1
        elif lk is not None:
            ways = {DIRECTIONS.index(d.dof): -1 if d.type == "Gap" else 1 for d in lk.dofs
                    if d.type in ("Gap", "Hook") and d.dof.startswith("U")}
            ref = lk.ref_length if self.kind == "frame" else lk.ref_area
            unit = U.length if self.kind == "frame" else U.length + "²"
            self.link_note.setText(f"{lk.name} is given for {ref:g} {unit}: each joint takes its share."
                                   f"<br>Active: {', '.join(d.dof for d in lk.dofs) or 'none'}")
        if lk is None:
            self.link_note.setText("")
        for i, s in sorted(ways.items()):
            a, b = ("-", "+") if s < 0 else ("+", "-")
            said.append(f"Local {i + 1}: holds a movement towards {a}{i + 1}, opens towards {b}{i + 1}")
        if ways:
            said.append("One way in nonlinear cases; linear cases take it both ways.")
        self.says.setText("<br>".join(said))
        self.says.setVisible(bool(said))
        self.picture.show_axes(self.picture.axes, ways)


class LineSpringForm(_DistributedForm):
    pass


class AreaSpringForm(_DistributedForm):
    pass


# ------------------------------------------------------------------ link properties
class MatrixDialog(FitsScreen, QtWidgets.QDialog):
    """The coupled stiffness / damping: the upper triangle is typed, the lower follows; only active linear directions."""

    def __init__(self, parent, M, active: Sequence[int], units, damping: bool):
        super().__init__(parent)
        self.setWindowTitle("Coupled Damping" if damping else "Coupled Stiffness")
        self.active = list(active)
        lay = QtWidgets.QVBoxLayout(self)
        g = QtWidgets.QGridLayout()
        lay.addLayout(g)
        t = "·s" if damping else ""
        F, L = units.force, units.length
        self.cells: Dict[Tuple[int, int], Num] = {}
        for i, d in enumerate(DIRECTIONS):
            for lab, at in ((QtWidgets.QLabel(d), (0, i + 1)), (QtWidgets.QLabel(d), (i + 1, 0))):
                lab.setAlignment(QtCore.Qt.AlignCenter)
                g.addWidget(lab, *at)
            for j in range(6):
                n = Num(M[i][j], f"{d} {DIRECTIONS[j]}", width=84)
                n.setEnabled(i in self.active and j in self.active and i <= j)
                n.setToolTip({0: f"{F}{t}/{L}", 1: f"{F}{t}", 2: f"{F}·{L}{t}/rad"}[(i > 2) + (j > 2)])
                g.addWidget(n, i + 1, j + 1)
                self.cells[(i, j)] = n
        for (i, j), n in self.cells.items():
            if i < j:
                n.textChanged.connect(lambda _t, a=i, b=j: self.cells[(b, a)].setText(self.cells[(a, b)].text()))
        lay.addWidget(QtWidgets.QLabel(f"U-U {F}{t}/{L}   U-R {F}{t}   R-R {F}·{L}{t}/rad"))
        lay.addStretch(1)
        self.message = QtWidgets.QLabel("")
        self.message.setStyleSheet(f"color: {ERROR}")
        lay.addWidget(self.message)
        lay.addWidget(_ok_cancel(self))
        self.matrix = [list(r) for r in M]

    def accept(self):
        try:
            M = [[0.0] * 6 for _ in range(6)]
            for i in self.active:
                for j in self.active:
                    if i <= j:
                        M[i][j] = M[j][i] = self.cells[(i, j)].value()
        except ValueError as exc:
            self.message.setText(str(exc))
            return
        self.matrix = M
        super().accept()


class CurveDialog(FitsScreen, QtWidgets.QDialog):
    """Force - deformation points of a multilinear direction."""

    def __init__(self, parent, dof: LinkDOF, units):
        super().__init__(parent)
        self.both = dof.type == "MultiLinearElastic"
        rot = dof.dof.startswith("R")
        self.setWindowTitle(f"{dof.dof} Curve")
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(QtWidgets.QLabel("From the - to the + side, through 0" if self.both else
                                       "The + side from 0; the - side is the same"))
        self.table = QtWidgets.QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels([f"{'Rotation' if rot else 'Deformation'} ({'rad' if rot else units.length})",
                                              f"{'Moment' if rot else 'Force'} ({units.force}{'·' + units.length if rot else ''})"])
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        lay.addWidget(self.table)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(_button("Add", lambda: self._add(0.0, 0.0)))
        row.addWidget(_button("Delete", lambda: self.table.removeRow(self.table.currentRow())))
        row.addStretch(1)
        lay.addLayout(row)
        self.message = QtWidgets.QLabel("")
        self.message.setStyleSheet(f"color: {ERROR}")
        lay.addWidget(self.message)
        lay.addWidget(_ok_cancel(self))
        start = dof.points or ([(-0.01, -1.0), (0.0, 0.0), (0.01, 1.0)] if self.both else [(0.01, 1.0), (0.05, 1.2)])
        for d, f in start:
            self._add(d, f)
        self.points: List[Tuple[float, float]] = []

    def _add(self, d, f):
        r = self.table.rowCount()
        self.table.insertRow(r)
        self.table.setCellWidget(r, 0, Num(d, f"Point {r + 1}"))
        self.table.setCellWidget(r, 1, Num(f, f"Point {r + 1}"))

    def accept(self):
        try:
            pts = [(self.table.cellWidget(r, 0).value(), self.table.cellWidget(r, 1).value())
                   for r in range(self.table.rowCount())]
            if any(b[0] <= a[0] for a, b in zip(pts, pts[1:])):
                raise ValueError("The deformations must increase down the table")
        except ValueError as exc:
            self.message.setText(str(exc))
            return
        self.points = pts
        super().accept()


class LinkForm(_Form):
    def build(self):
        U, p = self.draft.units, self.prop
        self.dofs: Dict[int, LinkDOF] = {DIRECTIONS.index(str(d.dof).upper()): copy.deepcopy(d) for d in p.dofs}
        self.k_matrix, self.c_matrix = copy.deepcopy(p.k_matrix), copy.deepcopy(p.c_matrix)
        g = QtWidgets.QGroupBox("Directions - axes of the link")
        gl = QtWidgets.QGridLayout(g)
        for c, h in enumerate(("Active", "Type", "Stiffness", "", "Damping", "", "")):
            gl.addWidget(QtWidgets.QLabel(h), 0, c)
        self.on, self.type, self.kn, self.cn, self.more = [], [], [], [], []
        for i, words in enumerate(DIRECTION_WORDS):
            d = self.dofs.get(i)
            on = QtWidgets.QCheckBox(words)
            on.setChecked(d is not None)
            t = QtWidgets.QComboBox()
            for key, text in TYPE_WORDS:
                t.addItem(text, key)
            t.setCurrentIndex(max(0, t.findData(d.type if d else "Linear")))
            t.setAccessibleName(f"{DIRECTIONS[i]} type")
            k = Num(d.k if d else 0.0, f"{DIRECTIONS[i]} stiffness")
            c = Num(d.c if d else 0.0, f"{DIRECTIONS[i]} damping")
            more = _button("Values...", lambda n=i: self.edit_values(n))
            gl.addWidget(on, i + 1, 0)
            gl.addWidget(t, i + 1, 1)
            gl.addWidget(k, i + 1, 2)
            gl.addWidget(QtWidgets.QLabel(_unit(U, "kr" if i > 2 else "kt")), i + 1, 3)
            gl.addWidget(c, i + 1, 4)
            gl.addWidget(QtWidgets.QLabel(_unit(U, "cr" if i > 2 else "ct")), i + 1, 5)
            gl.addWidget(more, i + 1, 6)
            for w, sig in ((on, on.toggled), (t, t.currentIndexChanged), (k, k.textChanged), (c, c.textChanged)):
                sig.connect(self.check)
            self.on.append(on), self.type.append(t), self.kn.append(k), self.cn.append(c), self.more.append(more)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(_button("Fix All", self.fix_all))
        row.addWidget(_button("Clear All", self.clear_all))
        self.coupled = {}
        for key, text in (("k_matrix", "Coupled stiffness"), ("c_matrix", "Coupled damping")):
            box = QtWidgets.QCheckBox(text)
            box.setChecked(getattr(self, key) is not None)
            box.toggled.connect(lambda on_, k=key: self.set_coupled(k, on_))
            b = _button("Matrix...", lambda k=key: self.edit_matrix(k))
            row.addSpacing(12)
            row.addWidget(box)
            row.addWidget(b)
            self.coupled[key] = (box, b)
        row.addStretch(1)
        gl.addLayout(row, 7, 0, 1, 7)
        self.lay.addWidget(g)
        f = QtWidgets.QGridLayout()
        self.mass = Num(p.mass, "Mass")
        self.weight = Num(p.weight, "Weight")
        self.ref_length = Num(p.ref_length, "Reference length")
        self.ref_area = Num(p.ref_area, "Reference area")
        mu = U.shown("mass")
        for i, (text, w, unit, tip) in enumerate((
                ("Mass", self.mass, mu, ""), ("Weight", self.weight, U.force, ""),
                ("On a line: values for", self.ref_length, U.length, "On a line spring each joint takes the values times its "
                                                                     "length / this one"),
                ("On an area: values for", self.ref_area, U.length + "²", "On an area spring each joint takes the values times "
                                                                          "its area / this one"))):
            lab = QtWidgets.QLabel(text)
            lab.setToolTip(tip)
            w.setToolTip(tip)
            w.textChanged.connect(self.check)
            f.addWidget(lab, i // 2, 4 * (i % 2))
            f.addWidget(w, i // 2, 4 * (i % 2) + 1)
            f.addWidget(QtWidgets.QLabel(unit), i // 2, 4 * (i % 2) + 2)
        self.lay.addLayout(f)

    # ---- the rows
    def dof(self, i: int) -> LinkDOF:
        d = self.dofs.setdefault(i, LinkDOF(DIRECTIONS[i]))
        d.dof, d.type = DIRECTIONS[i], self.type[i].currentData()
        return d

    def linear_on(self) -> List[int]:
        return [i for i in range(6) if self.on[i].isChecked() and self.type[i].currentData() == "Linear"]

    def fix_all(self):
        for i in range(6):
            self.on[i].setChecked(True)
            self.type[i].setCurrentIndex(self.type[i].findData("Fixed"))

    def clear_all(self):
        for i in range(6):
            self.on[i].setChecked(False)

    def set_coupled(self, key: str, on: bool):
        src = self.kn if key == "k_matrix" else self.cn
        if on and getattr(self, key) is None:
            M = [[0.0] * 6 for _ in range(6)]
            for i in self.linear_on():
                M[i][i] = src[i].value() if src[i].ok() else 0.0
            setattr(self, key, M)
        elif not on:
            M = getattr(self, key)
            if M is not None:
                for i in self.linear_on():
                    src[i].set(M[i][i])
            setattr(self, key, None)
        self.check()

    def edit_matrix(self, key: str):
        d = MatrixDialog(self, getattr(self, key), self.linear_on(), self.draft.units, key == "c_matrix")
        if d.exec() == QtWidgets.QDialog.Accepted:
            setattr(self, key, d.matrix)
            self.check()

    def edit_values(self, i: int):
        from .forms import ask
        d, U = self.dof(i), self.draft.units
        rot = i > 2
        ud, uf = ("rad", f"{U.force}·{U.length}") if rot else (U.length, U.force)
        uk = _unit(U, "kr" if rot else "kt")
        if d.type in ("MultiLinear", "MultiLinearElastic"):
            dlg = CurveDialog(self, d, U)
            if dlg.exec() == QtWidgets.QDialog.Accepted:
                d.points = dlg.points
                self.check()
            if d.type == "MultiLinearElastic":
                return
            v = ask(self, f"{d.dof} Values", [("h", "Hysteresis", d.hysteresis if d.hysteresis in ("Kinematic", "Takeda")
                                               else "Kinematic", {"choices": ["Kinematic", "Takeda"]})])
            if v:
                d.hysteresis = v["h"]
            return
        fields = {"Gap": [("open", f"Opening to close [{ud}]", float(d.open))],
                  "Hook": [("open", f"Opening before it holds [{ud}]", float(d.open))],
                  "Wen": [("yield_force", f"Yield force [{uf}]", float(d.yield_force)),
                          ("post_yield_ratio", "Post-yield stiffness ratio", float(d.post_yield_ratio)),
                          ("exponent", "Yielding exponent", float(d.exponent if d.exponent != 1.0 else 2.0))],
                  "ElasticPP": [("yield_force", f"Yield force [{uf}]", float(d.yield_force))],
                  "Damper": [("exponent", "Velocity exponent", float(d.exponent))]}[d.type]
        fields.append(("k_linear", f"Stiffness in linear cases [{uk}] (blank: automatic)", d.k_linear, {"optional": True}))
        v = ask(self, f"{d.dof} Values", fields)
        if v:
            for key, x in v.items():
                setattr(d, key, x)
            self.check()

    def read(self, p):
        out = []
        for i in range(6):
            t = self.type[i].currentData()
            d = self.dof(i)
            if not self.on[i].isChecked():
                continue
            use_k, use_c = self._uses(t)
            if use_k and not (t == "Linear" and self.k_matrix is not None):
                d.k = self.kn[i].value()
            if use_c and not (t == "Linear" and self.c_matrix is not None):
                d.c = self.cn[i].value()
            out.append(copy.deepcopy(d))
        lin = self.linear_on()
        for key in ("k_matrix", "c_matrix"):
            M = getattr(self, key)
            setattr(p, key, None if M is None else [[M[i][j] if i in lin and j in lin else 0.0 for j in range(6)]
                                                    for i in range(6)])
        p.dofs = out
        p.mass, p.weight = self.mass.value(), self.weight.value()
        p.ref_length, p.ref_area = self.ref_length.value(), self.ref_area.value()

    @staticmethod
    def _uses(t: str) -> Tuple[bool, bool]:
        return t in ("Linear", "Gap", "Hook", "Wen", "ElasticPP", "Damper"), t in ("Linear", "Wen", "Damper")

    def problems(self, p):
        return SM.link_problems(p)

    def check(self, *_):
        for i in range(6):
            on, t = self.on[i].isChecked(), self.type[i].currentData()
            use_k, use_c = self._uses(t)
            self.type[i].setEnabled(on)
            self.kn[i].setEnabled(on and use_k and not (t == "Linear" and self.k_matrix is not None))
            self.cn[i].setEnabled(on and use_c and not (t == "Linear" and self.c_matrix is not None))
            self.more[i].setEnabled(on and t not in ("Linear", "Fixed"))
        for key, (box, b) in self.coupled.items():
            b.setEnabled(box.isChecked())
        return super().check()


# ------------------------------------------------------------------ soil
class SoilPicture(QtWidgets.QWidget):
    """The layers to scale, the one marked in the table outlined."""

    def __init__(self):
        super().__init__()
        self.layers: List[SM.SoilLayer] = []
        self.current, self.unit = -1, ""
        self.setMinimumSize(170, 220)
        self.setAccessibleName("Soil section")

    def show_layers(self, layers, current, unit):
        self.layers, self.current, self.unit = list(layers), current, unit
        self.update()

    def paintEvent(self, _ev):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        pal = self.palette()
        p.fillRect(self.rect(), pal.color(QtGui.QPalette.Base))
        text = pal.color(QtGui.QPalette.Text)
        good = [a for a in self.layers if math.isfinite(a.top)]
        tops = [a.top for a in good]
        if not good or any(b >= a for a, b in zip(tops, tops[1:])):
            p.setPen(text)
            p.drawText(self.rect(), QtCore.Qt.AlignCenter | QtCore.Qt.TextWordWrap,
                       "No layers" if not good else "Tops must go down")
            p.end()
            return
        depth = tops[0] - tops[-1]
        last = depth / max(len(good) - 1, 1) if depth > 0 else 1.0
        total = depth + last
        y0, h = 14.0, self.height() - 26.0
        w = self.width() - 76.0
        for k, a in enumerate(good):
            ya = y0 + h * (tops[0] - a.top) / total
            yb = y0 + h * ((tops[0] - good[k + 1].top) / total if k + 1 < len(good) else 1.0)
            r = QtCore.QRectF(8, ya, w, yb - ya)
            c = QtGui.QColor(a.color or SOIL_COLORS[k % len(SOIL_COLORS)])
            p.setPen(QtGui.QPen(text, 0.8))
            p.setBrush(c)
            p.drawRect(r)
            p.setPen(QtGui.QColor("#000000" if c.lightness() > 120 else "#ffffff"))
            p.drawText(r, QtCore.Qt.AlignCenter, a.name)
            p.setPen(text)
            p.drawText(QtCore.QPointF(w + 12, ya + 5), f"{a.top:g} {self.unit}")
        if 0 <= self.current < len(good):
            a = self.current
            ya = y0 + h * (tops[0] - good[a].top) / total
            yb = y0 + h * ((tops[0] - good[a + 1].top) / total if a + 1 < len(good) else 1.0)
            p.setPen(QtGui.QPen(QtGui.QColor("#d62728"), 2.5))
            p.setBrush(QtCore.Qt.NoBrush)
            p.drawRect(QtCore.QRectF(8, ya, w, yb - ya))
        p.end()


class SoilForm(_Form):
    GROWS = True

    COLUMNS = (("name", "Layer", None), ("top", "Top elevation", "length"), (None, "Thickness", "length"),
               ("unit_weight", "Unit weight", "weight_per_volume"), ("shear_modulus", "Shear modulus G", "stress"),
               ("poisson", "Poisson's ratio", None), ("cohesion", "Cohesion", "stress"),
               ("friction_angle", "Friction angle", "deg"), ("shear_wave_velocity", "Shear wave velocity Vs", "velocity"),
               ("color", "Colour", None))

    def build(self):
        U = self.draft.units
        self._filling = False
        self.layers: List[SM.SoilLayer] = copy.deepcopy(self.prop.layers)
        self.bad: Dict[Tuple[int, int], str] = {}
        row = QtWidgets.QHBoxLayout()
        self.picture = SoilPicture()
        row.addWidget(self.picture)
        right = QtWidgets.QVBoxLayout()
        self.table = QtWidgets.QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels([h + (f"\n({'deg' if q == 'deg' else U.shown(q)})" if q else "")
                                              for _a, h, q in self.COLUMNS])
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.verticalHeader().setVisible(False)
        self.table.setMinimumSize(820, 180)
        self.table.itemChanged.connect(self._typed)
        self.table.itemSelectionChanged.connect(self._picture)
        self.table.cellDoubleClicked.connect(self._color)
        right.addWidget(self.table, 1)
        r2 = QtWidgets.QHBoxLayout()
        self.del_btn = _button("Delete Layer", self.delete_layer)
        r2.addWidget(_button("Add Layer", self.add_layer, "Under the last one"))
        r2.addWidget(self.del_btn)
        self.g_btn = _button("G from Vs", lambda: self.fill_from("shear_modulus"), "G = (unit weight / g) Vs², the layer marked")
        self.v_btn = _button("Vs from G", lambda: self.fill_from("shear_wave_velocity"), "Vs = √(G g / unit weight), the layer "
                                                                                       "marked")
        r2.addWidget(self.g_btn)
        r2.addWidget(self.v_btn)
        r2.addStretch(1)
        right.addLayout(r2)
        row.addLayout(right, 1)
        self.lay.addLayout(row, 1)
        f = QtWidgets.QFormLayout()
        self.g_red = Num(self.prop.g_reduction, "Shear modulus reduction factor")
        self.damp = Num(self.prop.damping_ratio, "Soil damping ratio")
        f.addRow("Shear modulus reduction factor (large strain)", self.g_red)
        f.addRow("Soil hysteretic damping ratio (0.05 = 5 %)", self.damp)
        for n in (self.g_red, self.damp):
            n.textChanged.connect(self.check)
        self.lay.addLayout(f)
        note = QtWidgets.QLabel("Data of the site: no spring stiffness is worked out from it.")
        note.setStyleSheet("color: gray")
        self.lay.addWidget(note)
        self._fill(0)

    def _fill(self, select: int):
        from .numbers import format_number
        self._filling = True
        t = self.table
        t.setRowCount(len(self.layers))
        for r, a in enumerate(self.layers):
            for c, (attr, _h, _q) in enumerate(self.COLUMNS):
                if attr is None:
                    v = a.top - self.layers[r + 1].top if r + 1 < len(self.layers) else None
                    it = QtWidgets.QTableWidgetItem("-" if v is None else format_number(v, ".6g"))
                    it.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
                elif attr == "color":
                    it = QtWidgets.QTableWidgetItem("")
                    it.setBackground(QtGui.QColor(a.color or SOIL_COLORS[r % len(SOIL_COLORS)]))
                    it.setFlags(QtCore.Qt.ItemIsEnabled)
                    it.setToolTip("Double-click: change")
                else:
                    v = getattr(a, attr)
                    it = QtWidgets.QTableWidgetItem(v if attr == "name" else "" if v is None else format_number(v, ".8g"))
                t.setItem(r, c, it)
        t.resizeColumnsToContents()
        self._filling = False
        self.bad = {}
        if self.layers:
            t.selectRow(min(select, len(self.layers) - 1))
        self._picture()

    def _typed(self, it):
        if self._filling:
            return
        r, c = it.row(), it.column()
        attr, head, _q = self.COLUMNS[c]
        a, text = self.layers[r], it.text().strip()
        self.bad.pop((r, c), None)
        try:
            if attr == "name":
                a.name = text
            elif attr is not None and attr != "color":
                if not text and attr != "top":
                    setattr(a, attr, None)
                else:
                    setattr(a, attr, parse_number(text))
        except ValueError:
            self.bad[(r, c)] = f"{a.name}, {head}: {text!r} is not a number"
            it.setForeground(QtGui.QColor(ERROR))
            self.check()
            return
        if not self.bad:
            QtCore.QTimer.singleShot(0, lambda: self._fill(r) if not self.bad else None)
        self.check()

    def _color(self, r: int, c: int):
        if self.COLUMNS[c][0] == "color":
            a = self.layers[r]
            q = QtWidgets.QColorDialog.getColor(QtGui.QColor(a.color or SOIL_COLORS[r % len(SOIL_COLORS)]), self, "Colour")
            if q.isValid():
                a.color = q.name()
                self._fill(r)

    def add_layer(self):
        """Under the last layer, as thick as the one above it; its values are left to be given."""
        U = self.draft.units
        step = SM_metre(U, 1.0)
        n = len(self.layers)
        top = 0.0 if not n else self.layers[-1].top - (self.layers[-2].top - self.layers[-1].top if n > 1 else step)
        names = {a.name for a in self.layers}
        k = n + 1
        while f"Layer{k}" in names:
            k += 1
        self.layers.append(SM.SoilLayer(f"Layer{k}", top, color=SOIL_COLORS[n % len(SOIL_COLORS)]))
        self._fill(n)
        self.check()

    def delete_layer(self):
        r = self.table.currentRow()
        if 0 <= r < len(self.layers):
            del self.layers[r]
            self._fill(r)
            self.check()

    def fill_from(self, attr: str):
        r = self.table.currentRow()
        if not 0 <= r < len(self.layers):
            return
        fn = SM.shear_modulus_from_velocity if attr == "shear_modulus" else SM.velocity_from_shear_modulus
        v = fn(self.layers[r], self.draft.units)
        if v is None:
            QtWidgets.QMessageBox.information(self, "Soil Profile", "Give the layer's unit weight and " +
                                              ("Vs" if attr == "shear_modulus" else "G") + " first.")
            return
        setattr(self.layers[r], attr, v)
        self._fill(r)
        self.check()

    def _picture(self):
        self.picture.show_layers(self.layers, self.table.currentRow(), self.draft.units.length)

    def read(self, p):
        if self.bad:
            raise ValueError(next(iter(self.bad.values())))
        p.layers = copy.deepcopy(self.layers)
        p.g_reduction, p.damping_ratio = self.g_red.value(), self.damp.value()

    def problems(self, p):
        return SM.soil_problems(p, self.draft.units)

    def shown(self, p):
        self.del_btn.setEnabled(bool(self.layers))
        self.g_btn.setEnabled(bool(self.layers))
        self.v_btn.setEnabled(bool(self.layers))
        self._picture()


def SM_metre(units, metres: float) -> float:
    """``metres`` in the model's length unit, a round number of it (1 m; 3 ft)."""
    v = metres / units.factor("length")
    return float(round(v)) if v >= 1 else v


FORMS = {"point": PointSpringForm, "frame": LineSpringForm, "area": AreaSpringForm, "link": LinkForm, "soil": SoilForm}


def new_property(kind: str, name: str, k: int = 0):
    """A new definition: every value 0 / not given - no stiffness is suggested."""
    color = PALETTE[k % len(PALETTE)]
    if kind == "link":
        return LinkProperty(name, [LinkDOF("U1")], color=color)
    if kind == "soil":
        return SM.SoilProfile(name)
    return {"point": SM.PointSpringProperty, "frame": SM.LineSpringProperty, "area": SM.AreaSpringProperty}[kind](
        name, color=color)


def summary(kind: str, p, units) -> str:
    """One line of what a definition is."""
    if kind == "soil":
        return f"{len(p.layers)} layer(s)"
    if kind == "link":
        words = dict(TYPE_WORDS)
        return ", ".join(f"{d.dof} {words.get(d.type, d.type).split(' (')[0].lower()}" for d in p.dofs) or "no direction active"
    if kind != "point" and p.link is not None:
        return f"link {p.link or '-'}"
    unit = _unit(units, {"point": "kt", "frame": "line", "area": "area"}[kind])
    labels = "XYZ" if kind == "point" else "123"
    parts = []
    for i, v in enumerate(p.stiffness):
        if v:
            opt = getattr(p, f"nonlinear{i + 1}", "None")
            parts.append(f"K{labels[i]} {v:.6g}" + (f" ({opt.split()[0].lower()} only)" if opt != "None" else ""))
    text = ", ".join(parts) + (f" {unit}" if parts else "")
    if kind == "point":
        text += "".join(f"{', ' if text else ''}KR{labels[i]} {v:.6g} {_unit(units, 'kr')}" for i, v in enumerate(p.rotational) if v)
        if p.links:
            text += (", " if text else "") + "links " + ", ".join(f"{r.link} {r.axis}" for r in p.links)
    elif kind == "frame" and p.rotational:
        text += f"{', ' if text else ''}KR1 {p.rotational:.6g} {_unit(units, 'line_r')}"
    return text or "no stiffness"


class SpringListDialog(FitsScreen, QtWidgets.QDialog):
    """Define > Spring Properties > ...: the list of one kind, Add / Copy / Modify / Delete.  ``draft``: opened from another
    of these windows - OK hands the changes to it; without one, OK puts them in the model.  ``use``: with a Use button (the
    property marked is taken by the field it was opened from: ``used``)."""

    def __init__(self, doc, kind: str, parent=None, draft: Optional[Draft] = None, select: Optional[str] = None,
                 use: bool = False):
        super().__init__(parent)
        self.doc, self.kind, self.outer = doc, kind, draft
        self.draft = draft.copy() if draft is not None else Draft(doc.model)
        self.used: Optional[str] = None
        noun = NOUNS[kind]
        self.setWindowTitle(TITLES[kind])
        self.resize(720, 380)
        lay = QtWidgets.QHBoxLayout(self)
        left = QtWidgets.QVBoxLayout()
        self.table = QtWidgets.QTableWidget(0, 4 if kind != "soil" else 3)
        self.table.setHorizontalHeaderLabels(["", "Name", "Values", "Used by"][:self.table.columnCount()])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.cellDoubleClicked.connect(lambda *_: self.modify())
        self.table.itemSelectionChanged.connect(self._enable)
        left.addWidget(self.table, 1)
        self.note = QtWidgets.QLabel(f"Give them to objects with {WHERE[kind]}" if kind in WHERE else "")
        self.note.setStyleSheet("color: gray")
        self.note.setWordWrap(True)
        self.note.setVisible(bool(self.note.text()))
        left.addWidget(self.note)
        lay.addLayout(left, 1)
        col = QtWidgets.QVBoxLayout()
        self.buttons = {"add": _button(f"Add New {noun}...", self.add), "copy": _button(f"Add Copy of {noun}...", self.copy),
                        "modify": _button(f"Modify/Show {noun}...", self.modify), "delete": _button(f"Delete {noun}", self.delete)}
        for b in self.buttons.values():
            col.addWidget(b)
        if kind in WHERE:
            col.addSpacing(10)
            col.addWidget(_button("Link Properties...", self.links))
        col.addStretch(1)
        self.use_btn = None
        if use:
            self.use_btn = _button("OK, Use It", self.use, "Close, and take the property marked")
            col.addWidget(self.use_btn)
        col.addWidget(_ok_cancel(self, QtCore.Qt.Vertical))
        lay.addLayout(col)
        self._fill(select)

    def _fill(self, keep: Optional[str] = None):
        t, items = self.table, self.draft.tables[self.kind]
        t.setRowCount(len(items))
        for r, (n, p) in enumerate(items.items()):
            sw = QtWidgets.QTableWidgetItem("")
            c = p.layers[0].color if self.kind == "soil" and p.layers else color_of(p) if self.kind != "soil" else None
            if c:
                sw.setBackground(QtGui.QColor(c))
            sw.setFlags(QtCore.Qt.ItemIsEnabled)  # (its colour is seen in the row marked too)
            used = self.draft.users(self.kind, n)
            text = summary(self.kind, p, self.draft.units)
            cells = [sw, QtWidgets.QTableWidgetItem(n), QtWidgets.QTableWidgetItem(text),
                     QtWidgets.QTableWidgetItem(str(len(used)) if used else "-")]
            bad = [w for s, w in self.problems(p) if s == "error"]
            if bad:
                cells[2].setForeground(QtGui.QColor(ERROR))
                cells[2].setToolTip("\n".join(bad))
            elif p.notes:
                cells[2].setToolTip(p.notes)
            if used:
                cells[3].setToolTip(", ".join(used[:20]) + (" ..." if len(used) > 20 else ""))
            for k, it in enumerate(cells[:t.columnCount()]):
                t.setItem(r, k, it)
        t.setColumnWidth(0, 24)
        t.resizeColumnToContents(1)
        t.horizontalHeader().setSectionResizeMode(2, QtWidgets.QHeaderView.Stretch)
        names = list(items)
        if names:
            t.selectRow(names.index(keep) if keep in names else 0)
        self._enable()

    def problems(self, p):
        if self.kind == "link":
            return SM.link_problems(p)
        if self.kind == "soil":
            return SM.soil_problems(p, self.draft.units)
        return SM.property_problems(self.kind, p, self.draft.tables["link"])

    def _enable(self):
        on = self.current() is not None
        for k in ("copy", "modify", "delete"):
            self.buttons[k].setEnabled(on)
        if self.use_btn is not None:
            self.use_btn.setEnabled(on)

    def current(self) -> Optional[str]:
        r = self.table.currentRow()
        it = self.table.item(r, 1) if r >= 0 else None
        return it.text() if it is not None else None

    def _form(self, prop, title: str, taken) -> Optional[object]:
        """The property's window on a copy of the draft (links may be defined from it): its property, or None."""
        inner = self.draft.copy()
        d = FORMS[self.kind](self, self.kind, inner, prop, title, taken)
        if d.exec() != QtWidgets.QDialog.Accepted:
            return None
        self.draft.take(inner)
        return d.prop

    def add(self):
        t = self.draft.tables[self.kind]
        p = self._form(new_property(self.kind, self.draft.new_name(self.kind), len(t)), f"New {ONE[self.kind]}", list(t))
        if p is not None:
            t[p.name] = p
            self._fill(p.name)

    def copy(self):
        cur, t = self.current(), self.draft.tables[self.kind]
        if cur is None:
            return
        q = copy.deepcopy(t[cur])
        q.name = self.draft.new_name(self.kind)
        p = self._form(q, f"Copy of {cur}", list(t))
        if p is not None:
            t[p.name] = p
            self._fill(p.name)

    def modify(self):
        cur, t = self.current(), self.draft.tables[self.kind]
        if cur is None:
            return
        p = self._form(t[cur], ONE[self.kind], [n for n in t if n != cur])
        if p is not None:
            t = self.draft.tables[self.kind]
            name = p.name
            p.name = cur
            t[cur] = p
            self.draft.rename(self.kind, cur, name)
            self._fill(name)

    def delete(self):
        cur = self.current()
        if cur is None:
            return
        used = self.draft.users(self.kind, cur)
        if used:
            where = f"\n\nTake it off them first ({WHERE[self.kind]}: None)." if self.kind in WHERE else ""
            QtWidgets.QMessageBox.information(self, TITLES[self.kind], f"{cur} is used by {', '.join(used[:8])}"
                                              f"{' ...' if len(used) > 8 else ''}.{where}")
            return
        r = self.table.currentRow()
        del self.draft.tables[self.kind][cur]
        self.draft.origin[self.kind].pop(cur, None)
        names = list(self.draft.tables[self.kind])
        self._fill(names[min(r, len(names) - 1)] if names else None)

    def links(self):
        if SpringListDialog(None, "link", self, draft=self.draft).exec() == QtWidgets.QDialog.Accepted:
            self._fill(self.current())

    def use(self):
        self.used = self.current()
        self.accept()

    def accept(self):
        if self.outer is not None:
            self.outer.take(self.draft)
        else:
            try:
                self.draft.commit(self.doc)
            except ModelError as exc:
                if getattr(exc, "code", "") not in ("MODEL_LOCKED", "ANALYSIS_RUNNING"):
                    QtWidgets.QMessageBox.warning(self, "Cannot apply", f"{exc.message}\n\nNothing was changed.")
                return
        super().accept()


__all__ = ["Draft", "SpringListDialog", "FORMS", "AxesPicture", "new_property", "summary", "color_of", "TABLES"]
