"""(25 Dec 2026, owner: what is not the standard's any more is to be seen, and one press puts it back) In the windows of a hinge
property: the fields that are not what its standard gives stand out, each with a button back, one for all; and what the standard
gives, worked out on the model's members, is shown in the cells left to it."""
from __future__ import annotations

import copy
import dataclasses
import math
import time
import types
from typing import Callable, Dict, List, Optional

from PySide6 import QtCore, QtGui, QtWidgets

from ..design import hinges_dpt1303 as HD

CHANGED_BG, CHANGED_FG = QtGui.QColor(255, 226, 170), QtGui.QColor(84, 46, 0)
BACK = "\u21ba"
KEYS = ("hard", "C", "c", "E", "io", "ls", "cp")


# ---------------------------------------------------------------------- what the standard gives
def members_for(p, model, material: str = "", most: int = 500) -> List[str]:
    """The frames a property's values can be worked out on: the hinge's own, else those of its material and use."""
    from ..design.hinge_limits import members_of
    return members_of(p, model, material)[0][:most]


def without_set(p):
    """``p`` with the standard's own values (its inputs kept: they choose the row)."""
    q = copy.copy(p)
    q.table = {k: v for k, v in (p.table or {}).items() if k != "set"}
    q.par = {k: v for k, v in (p.par or {}).items() if k != "set"}
    return q


SMALL = 60  # (frames + 5 x areas) the gravity analysis for each member's P is done at once in a model no larger; in others asked for


def _kept(doc):
    """Where the forces of each member are kept until the model changes, as on an analysis model."""
    key, was = (id(doc.model), getattr(doc, "revision", 0)), getattr(doc, "_standard_kept", None)
    if was is None or was[0] != key:
        was = doc._standard_kept = (key, types.SimpleNamespace())
    return was[1]


def _needs_analysis(m, p, names, material) -> bool:
    """Whether the values of ``names`` follow from a force of the gravity (or another) analysis."""
    x = ((p.par if p.dof.upper() in ("PARS", "PARC") else p.table) or {}).get("inputs") or {}
    if any(isinstance(v, str) and v.startswith("case:") for v in x.values()):
        return True
    if (p.table or {}).get("standard", "").startswith("EN"):
        return False
    # (a concrete beam: the gravity shear in V; the others: P)
    return any(("V" if material == "concrete" and m.frames[n].type == "Beam" else "P") not in x for n in names)


def standard_values(doc, p, material: str = "", budget: float = 0.6, ask: bool = False) -> dict:
    """What the standard gives ``p`` on the model's members: {"pos" / "neg": {key: (smallest, largest)}, "on": members worked out,
    "of": members it suits, "ask": they need an analysis that takes a while: not done until ``ask``}.  Beams first where it
    suits both; no more members than ``budget`` seconds take."""
    from ..design.hinge_limits import _gravity, member_curve, members_of, property_material, property_use
    m = doc.model
    material = material or property_material(p, m)
    names, left = members_of(p, m, material)
    q, on = without_set(p), 0
    use = property_use(p) or (m.frames[names[0]].type if names else "")
    kind = " ".join(x for x in (material, use.lower() or "member") if x)  # ("steel column")
    out = {"pos": {}, "neg": {}, "who": {"pos": {}, "neg": {}}, "rows": [], "left": left, "kind": kind,
           "assigned": any(h.property == p.name for f in m.frames.values() for h in f.hinges or ())}
    dof = q.dof.upper()
    axes = (dof,) if dof in ("M2", "M3") else (dof[-2:],) if dof in ("P-M2", "P-M3") else ("M2", "M3")
    am = _kept(doc)
    if names and _needs_analysis(m, p, names, material):
        g = getattr(am, "_gravity_QG", None) or getattr(getattr(getattr(doc, "results", None), "am", None), "_gravity_QG", None)
        if g is None or (g[0] and any(n not in g[1] for n in names)):
            if not ask and len(m.frames) + 5 * len(m.areas) > SMALL:
                return dict(out, on=0, of=len(names), ask=True)
            try:
                g = _gravity(m, names[0], names)
            except Exception as exc:  # noqa: BLE001 (a model that cannot be analysed yet)
                return dict(out, on=0, of=len(names), ask=False, left=left + [(n, f"no gravity P: {exc}") for n in names])
        am._gravity_QG = g
    t0 = time.perf_counter()
    for n in names:
        if on and time.perf_counter() - t0 > budget:
            break
        done, why, mine = False, "", {"pos": {}, "neg": {}}
        for ax, end in [(a, e) for a in axes for e in (("I", "J") if material == "concrete" and m.frames[n].type == "Beam" else "I")]:
            try:
                d = member_curve(m, am, n, q, ax, end)
            except Exception as exc:  # noqa: BLE001 (what the member lacks: no bars, no table for it)
                why = str(exc)
                continue
            done = True
            for side in ("pos", "neg"):
                v, my = d[side]["points"], d[side]["My"] or 1.0
                got = (v[1][1] / my, v[1][0], v[2][1] / my, v[3][0], *d[side]["acceptance"])
                for k, x in zip(KEYS, got):
                    if math.isfinite(x):
                        a, b = mine[side].get(k, (x, x))
                        mine[side][k] = (min(a, x), max(b, x))
        if not done:
            left.append((n, why.removeprefix(f"{n}: ")))
            continue
        on += 1
        out["rows"].append((n, mine))
        for side in ("pos", "neg"):
            for k, (a, b) in mine[side].items():
                lo, hi = out[side].get(k, (a, b))
                wl, wh = out["who"][side].get(k, (n, n))
                out["who"][side][k] = (n if a < lo else wl, n if b > hi else wh)
                out[side][k] = (min(a, lo), max(b, hi))
    return dict(out, on=on, of=len(names), ask=False)


def range_words(r, fmt=lambda x: f"{x:.3g}") -> str:
    """"0.025" of members alike, "0.018 - 0.025" of others."""
    if r is None:
        return ""
    a, b = fmt(r[0]), fmt(r[1])
    return a if a == b else f"{a} \u2013 {b}"


def members_words(v: dict) -> str:
    """Whose values the grey ones are."""
    n, of, kind = v["on"], v["of"], v["kind"]
    if n == 1 and of == 1:
        return f"Grey: {kind} {v['rows'][0][0]}"
    if n:
        return f"Grey: {n if n == of else f'{n} of {of}'} {kind}s"
    if of:
        return f"Grey: none, {of} {kind}{'s' if of > 1 else ''} lack{'' if of > 1 else 's'} data"
    return f"Grey: it is on no {kind.split()[0]} member" if v["assigned"] else f"Grey: no {kind} in this model"


class MembersDialog(QtWidgets.QDialog):
    """The members a property's standard values are worked out on, each with its own values, and those excluded with the reason."""

    HEAD = ("Frame", "Section", "Side", "C / B", "C", "D / B", "E", "IO", "LS", "CP", "Excluded: why")

    def __init__(self, doc, p, material: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Members of {p.name}")
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            v = standard_values(doc, p, material, budget=1e9, ask=True)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        m = doc.model
        self.data = []
        for n, d in v["rows"]:
            two = any(abs(a - b) > 1e-9 * max(abs(a), 1e-9) for k in KEYS for a, b in zip(d["pos"].get(k, ()), d["neg"].get(k, ())))
            for side, s in (("pos", "+"), ("neg", "-")) if two else (("pos", "+/-"),):
                self.data.append([n, m.frames[n].section, s] + [range_words(d[side].get(k), lambda x: f"{x:.6g}") for k in KEYS] + [""])
        self.data += [[n, m.frames[n].section, ""] + [""] * len(KEYS) + [why] for n, why in v["left"]]
        # (25 Dec 2026, Codex P2-01) what is used first; what is not, with why, when asked for - and never looking as if it were used
        used, out = len(v["rows"]), len(v["left"])
        lay = QtWidgets.QVBoxLayout(self)
        self.said = QtWidgets.QLabel(f"{used} used, {out} excluded")
        self.others = QtWidgets.QCheckBox(f"Show excluded members ({out})", self)
        self.others.setVisible(out > 0)
        self.others.toggled.connect(self._show_others)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(self.said)
        top.addStretch(1)
        top.addWidget(self.others)
        lay.addLayout(top)
        self.tab = QtWidgets.QTableWidget(len(self.data), len(self.HEAD))
        self.tab.setHorizontalHeaderLabels(self.HEAD)
        self.tab.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.tab.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.tab.verticalHeader().hide()
        grey = self.palette().color(QtGui.QPalette.Disabled, QtGui.QPalette.Text)
        for r, row in enumerate(self.data):
            for c, x in enumerate(row):
                it = QtWidgets.QTableWidgetItem(x)
                if row[-1]:
                    it.setForeground(grey)
                self.tab.setItem(r, c, it)
        self.tab.resizeColumnsToContents()
        lay.addWidget(self.tab)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        self.export = bb.addButton("Export...", QtWidgets.QDialogButtonBox.ActionRole)
        self.export.setAutoDefault(False)
        self.export.setToolTip("All of them, the excluded with why")
        self.export.clicked.connect(self.save)
        self.pick = bb.addButton("Select in Model", QtWidgets.QDialogButtonBox.ActionRole)
        self.pick.setAutoDefault(False)
        self.pick.setToolTip("The members of the rows picked, selected in the model windows")
        self.pick.clicked.connect(self.select)
        self.pick.setVisible(self._state() is not None)
        self.tab.itemSelectionChanged.connect(lambda: self.pick.setEnabled(bool(self.picked())))
        self.pick.setEnabled(False)
        lay.addWidget(bb)
        self.resize(min(self.tab.horizontalHeader().length() + 60, 980), min(150 + 26 * len(self.data), 520))
        self._show_others(False)

    def _show_others(self, on: bool):
        for r, row in enumerate(self.data):
            self.tab.setRowHidden(r, bool(row[-1]) and not on)
        self.tab.setColumnHidden(len(self.HEAD) - 1, not on)

    def picked(self) -> List[str]:
        """The members of the rows picked, those seen."""
        return list(dict.fromkeys(self.data[i.row()][0] for i in self.tab.selectionModel().selectedRows() if not self.tab.isRowHidden(i.row())))

    def _state(self):
        """What the model windows share, of the main window this was opened from; None on its own."""
        w = self.parentWidget()
        while w is not None:
            if hasattr(w, "state") and hasattr(w.state, "selection_changed"):
                return w.state
            w = w.parentWidget()
        return None

    def select(self):
        st, names = self._state(), self.picked()
        if st is not None and names:
            st.set_selection(names)

    def save(self):
        path, _f = QtWidgets.QFileDialog.getSaveFileName(self, self.windowTitle(), "", "CSV (*.csv)")
        if path:
            self.write(path)

    def write(self, path: str):
        import csv
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerows([self.HEAD, *self.data])


# ---------------------------------------------------------------------- the property as its standard has it
def standard_property(p, model, material: str = ""):
    """``p`` as New Hinge Property makes it by its standard, member and type; None for one with no standard (User Defined)."""
    from ..design.hinge_limits import recommended_kinds
    from .hinge_dialogs import default_hinge
    if p.is_pmm or p.generated:
        return None
    dof, std = p.dof.upper(), (p.table or {}).get("standard", "")
    steel, info = material == "steel", p.source_info or {}
    if dof in ("PARS", "PARC"):
        how = (p.par or {}).get("limits") or "typed"
        if how == "typed":
            return None
        q = recommended_kinds()[("Column", True, False)][0] if dof == "PARS" else default_hinge(p.name, "asce4117", "PARC", model.units)
        q = dataclasses.replace(copy.deepcopy(q), name=p.name)
        q.par = dict(q.par or {}, limits=how)
        return q
    if std in HD.MEMBER_STANDARDS:
        if dof == "M3" and not p.pm_interaction:
            q = recommended_kinds()[("Beam", steel, False)][0]
        elif dof == "IPMM" and not steel:
            q = recommended_kinds()[("Column", False, False)][0]
        else:
            q = default_hinge(p.name, "aisc342" if steel else "asce4117", dof, model.units)
        q = copy.deepcopy(q)
        q.table = dict(q.table or {}, standard=std)
    elif std.startswith("EN") or std == HD.SOURCE:
        q = default_hinge(p.name, "en" if std.startswith("EN") else "dpt", dof if dof in ("M2", "M3") else "M3", model.units)
        q.table = dict(p.table) if std == HD.SOURCE else {k: v for k, v in p.table.items() if k not in ("set", "inputs", "lv_ratio")}
        if std != HD.SOURCE:
            q.table["lv_ratio"] = default_hinge(p.name, "en", "M3").table["lv_ratio"]
        if std == HD.SOURCE:  # (its row picked: the row's values)
            vals, _row = HD.table_values(q.table)
            q.points, q.acceptance = HD.table_points(vals), tuple(vals[3:6])
    elif not std and info.get("defaults_kind") in ("concrete", "steel", "dpt", "asce4117", "aisc342") and "typed" not in str(info.get("defaults")):
        q = default_hinge(p.name, info["defaults_kind"], dof, model.units)
        if (q.table or {}).get("standard"):  # (each member's values then; typed over: a curve of one's own)
            return None
    else:
        return None
    q.name, q.pm_interaction = p.name, p.pm_interaction
    return q


# ---------------------------------------------------------------------- the fields that are not the standard's
def paint(w: QtWidgets.QWidget, on: bool) -> None:
    """A field changed from the standard: its own colours; back to the theme's when it is the standard's again."""
    if bool(w.property("changed")) == on:
        return
    w.setProperty("changed", on)
    name = "QComboBox" if isinstance(w, QtWidgets.QComboBox) else "QAbstractSpinBox" if isinstance(w, QtWidgets.QAbstractSpinBox) else \
        "QLineEdit" if isinstance(w, QtWidgets.QLineEdit) else ""
    bg, fg = CHANGED_BG.name(), CHANGED_FG.name()
    w.setStyleSheet("" if not on else f"{name} {{ background-color: {bg}; color: {fg}; font-weight: 600; }}" if name else
                    f"background-color: {bg}; color: {fg};")


class _Back(QtWidgets.QToolButton):
    """The button back, inside its field at the right."""

    def __init__(self, field: QtWidgets.QWidget, act: Callable):
        super().__init__(field)
        self.field = field
        self.setText(BACK)
        self.setAutoRaise(True)
        self.setCursor(QtCore.Qt.ArrowCursor)
        self.setFocusPolicy(QtCore.Qt.NoFocus)
        self.setStyleSheet(f"QToolButton {{ border: none; background: transparent; color: {CHANGED_FG.name()}; font-weight: 700; }}")
        self.clicked.connect(act)
        field.installEventFilter(self)
        self.hide()

    def place(self):
        f = self.field
        arrows = 22 if isinstance(f, QtWidgets.QComboBox) else 18 if isinstance(f, QtWidgets.QAbstractSpinBox) and \
            f.buttonSymbols() != QtWidgets.QAbstractSpinBox.NoButtons else 2
        self.setGeometry(f.width() - arrows - 18, 1, 18, max(f.height() - 2, 8))
        self.raise_()

    def eventFilter(self, obj, ev):  # noqa: N802 (Qt)
        if ev.type() in (QtCore.QEvent.Resize, QtCore.QEvent.Show):
            self.place()
        return False


def room_for_mark(w: QtWidgets.QWidget) -> None:
    """(25 Dec 2026, Codex P2-01) A field as wide from the start as it is when changed - its bold text and the way back: the window
    does not grow when a value is changed."""
    from .hinge_dialogs import _Input
    for part in ([w.how] + ([w.edit] if w.edit is not None else []) if isinstance(w, _Input) else [w]):
        if isinstance(part, (QtWidgets.QCheckBox, QtWidgets.QRadioButton)) or part.minimumWidth() >= part.maximumWidth():
            continue
        if isinstance(part, QtWidgets.QAbstractSpinBox) and part.maximumWidth() < 72:
            part.setMaximumWidth(72)
        f = QtGui.QFont(part.font())
        f.setWeight(QtGui.QFont.DemiBold)
        plain, bold = part.fontMetrics(), QtGui.QFontMetrics(f)
        texts = [part.itemText(i) for i in range(part.count())] if isinstance(part, QtWidgets.QComboBox) else ["0" * 8]
        more = max((bold.horizontalAdvance(x) - plain.horizontalAdvance(x) for x in texts), default=0) + 2
        part.ensurePolished()
        need = max(part.minimumSizeHint().width() + more, 72 if isinstance(part, QtWidgets.QAbstractSpinBox) else 0, part.minimumWidth())
        part.setMinimumWidth(min(need, part.maximumWidth()))


def mark(w: QtWidgets.QWidget, on: bool, act: Callable, tip: str = "") -> None:
    """``w`` (a field or an _Input) marked as changed, with its button back - or as it was."""
    from .hinge_dialogs import _Input
    for part in ([w.how] + ([w.edit] if w.edit is not None else []) if isinstance(w, _Input) else [w]):
        paint(part, on)
    if isinstance(w, (QtWidgets.QCheckBox, QtWidgets.QRadioButton)):  # (one press puts it back anyway)
        return
    b = getattr(w, "_back", None)
    if b is None:
        if not on:
            return
        b = w._back = _Back(w.how if isinstance(w, _Input) else w, act)
    if on:
        b.setToolTip(tip)
        b.place()
    b.setVisible(on)


def _value(w):
    """What a field holds, to compare; None for one that shows the program's own number."""
    from .hinge_dialogs import _Input
    if isinstance(w, _Input):
        return ("input", w.value())
    if isinstance(w, QtWidgets.QComboBox):
        d = w.currentData()
        return ("combo", w.currentText() if d is None else d)
    if isinstance(w, QtWidgets.QAbstractSpinBox):
        return ("spin", None if getattr(w, "_own", False) else round(float(w.value()), 9))
    return ("on", w.isChecked())


KINDS = (QtWidgets.QComboBox, QtWidgets.QAbstractSpinBox, QtWidgets.QCheckBox, QtWidgets.QRadioButton)


def fields_of(dlg, skip=()) -> Dict[str, QtWidgets.QWidget]:
    """{its place in the window's own attributes: field} - alike in two windows of one kind."""
    from .hinge_dialogs import _Input
    out = {}

    def add(path, v, deep):
        if path in skip:
            return
        if isinstance(v, (_Input,) + KINDS):
            out[path] = v
        elif deep and isinstance(v, dict):
            for k, x in v.items():
                add(f"{path}[{k}]", x, isinstance(x, dict))
        elif deep and isinstance(v, (list, tuple)):
            for k, x in enumerate(v):
                add(f"{path}[{k}]", x, False)
    for name, v in vars(dlg).items():
        if name not in skip and not name.startswith("_"):
            add(name, v, True)
    sh = getattr(dlg, "shape", None)
    if sh is not None:
        add("shape.f", sh.f, True)
        for use, box in sh._in.items():
            for k, x in box.items():
                add(f"shape.in[{use}][{k}]", x, False)
        for k, (_a, b) in enumerate(sh._twins):
            add(f"shape.twin[{k}]", b, False)
        add("shape.sym", sh.sym, True)
    return out


class PointCells(QtWidgets.QStyledItemDelegate):
    """A table of points as numbers, from a standard's row (ATC-40, FEMA 273, DPT 1303-57): the cells changed stand out, each with
    a way back.  ``std``: {(point, column): text}, a point's name being in the first column or in the header at the left."""

    def __init__(self, tab):
        super().__init__(tab)
        self.tab, self.std = tab, {}
        self.first = tab.columnCount() == 3  # (names in the first column)

    def name(self, row: int) -> str:
        it = self.tab.item(row, 0) if self.first else self.tab.verticalHeaderItem(row)
        return it.text() if it is not None else ""

    def texts(self) -> Dict[tuple, str]:
        t = self.tab
        return {(self.name(r), c): t.item(r, c).text() for r in range(t.rowCount()) for c in range(self.first, t.columnCount())
                if t.item(r, c) is not None}

    def standard(self, index) -> Optional[str]:
        return self.std.get((self.name(index.row()), index.column()))

    def own(self, index) -> bool:
        s = self.standard(index)
        return s is not None and bool(index.flags() & QtCore.Qt.ItemIsEditable) and str(index.data() or "") != s

    def any(self) -> bool:
        t = self.tab
        return not t.isHidden() and any(self.own(t.model().index(r, c)) for r in range(t.rowCount())
                                        for c in range(t.columnCount()))

    def all_back(self):
        for r in range(self.tab.rowCount()):
            for c in range(self.tab.columnCount()):
                i = self.tab.model().index(r, c)
                if self.own(i):
                    self.tab.model().setData(i, self.standard(i))

    def initStyleOption(self, option, index):  # noqa: N802 (Qt)
        super().initStyleOption(option, index)
        if self.own(index):
            changed_look(option)

    def paint(self, painter, option, index):
        super().paint(painter, option, index)
        if self.own(index):
            draw_back(painter, option.rect, str(index.data() or ""), self.standard(index))

    def editorEvent(self, ev, model, option, index):  # noqa: N802 (Qt)
        if self.own(index) and pressed_back(ev, option.rect):
            if ev.type() == QtCore.QEvent.MouseButtonRelease:
                model.setData(index, self.standard(index))
            return True
        return super().editorEvent(ev, model, option, index)


# ---------------------------------------------------------------------- a changed cell
BACK_W = 18


def changed_look(option) -> None:
    option.backgroundBrush = QtGui.QBrush(CHANGED_BG)
    for role, c in ((QtGui.QPalette.Text, CHANGED_FG), (QtGui.QPalette.HighlightedText, CHANGED_FG),
                    (QtGui.QPalette.Highlight, CHANGED_BG)):
        option.palette.setColor(role, c)
    option.font.setBold(True)


def draw_back(painter, rect, text: str = "", standard: str = "") -> None:
    """The way back at the right of a cell; before it the ``standard``'s value, where there is room beside ``text``."""
    painter.save()
    if standard:
        fm = painter.fontMetrics()
        side = rect.adjusted(int(1.2 * fm.horizontalAdvance(text)) + 10, 0, -BACK_W, 0)
        if fm.horizontalAdvance(f"({standard})") <= side.width():
            painter.setPen(QtGui.QColor(120, 90, 50))
            painter.drawText(side, QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter, f"({standard})")
    painter.setPen(CHANGED_FG)
    painter.drawText(rect.adjusted(rect.width() - BACK_W, 0, 0, 0), QtCore.Qt.AlignCenter, BACK)
    painter.restore()


def pressed_back(ev, rect) -> bool:
    return ev.type() in (QtCore.QEvent.MouseButtonPress, QtCore.QEvent.MouseButtonRelease) and \
        ev.position().x() >= rect.right() - BACK_W


def _grid_of(lay, w):
    """The grid layout, within ``lay``, that holds ``w``."""
    for i in range(lay.count() if lay is not None else 0):
        it = lay.itemAt(i)
        if it.widget() is w:
            return lay if isinstance(lay, QtWidgets.QGridLayout) else None
        got = _grid_of(it.layout(), w) if it.layout() is not None else None
        if got is not None:
            return got
    return None


def label_of(w: QtWidgets.QWidget) -> str:
    """The words a field has in its window: the label at its left (and the head of its column), its own text, or its box's title."""
    if isinstance(w, QtWidgets.QAbstractButton):
        return w.text().replace("\n", " ")
    box = w.parentWidget()
    g = _grid_of(box.layout(), w) if box is not None else None
    if g is not None:
        r, c, *_n = g.getItemPosition(g.indexOf(w))

        def text(r_, c_):
            it = g.itemAtPosition(r_, c_)
            x = it.widget() if it is not None else None
            return x.text().replace("\n", " ") if isinstance(x, (QtWidgets.QLabel, QtWidgets.QCheckBox)) and not x.isHidden() else ""
        left = next((t for k in range(c - 1, -1, -1) for t in [text(r, k)] if t), "")
        head = text(0, c) if r else ""
        if left:
            return f"{left}, {head.lower()}" if head in ("Positive", "Negative") else left
        if head:
            return head
    lay = box.layout() if box is not None else None
    while lay is not None:  # (a row of a box layout: the label before it)
        for i in range(lay.count()):
            sub = lay.itemAt(i).layout() or lay
            for k in range(1, sub.count()):
                a = sub.itemAt(k - 1).widget()
                if sub.itemAt(k).widget() is w and isinstance(a, QtWidgets.QLabel):
                    return a.text()
        break
    return box.title() if isinstance(box, QtWidgets.QGroupBox) else w.toolTip()


class ChangesDialog(QtWidgets.QDialog):
    """(25 Dec 2026, Codex 5.3) What is not the standard's in a property: its value there, the one given, and for whom."""

    HEAD = ("Item", "Standard", "User Defined", "Standard from")

    def __init__(self, name: str, rows, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Changes of {name}")
        self.name, self.data = name, [list(r) for r in rows]
        lay = QtWidgets.QVBoxLayout(self)
        t = self.tab = QtWidgets.QTableWidget(len(self.data), len(self.HEAD))
        t.setHorizontalHeaderLabels(self.HEAD)
        t.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        t.verticalHeader().hide()
        for r, row in enumerate(self.data):
            for c, x in enumerate(row):
                it = QtWidgets.QTableWidgetItem(str(x))
                it.setToolTip(str(x))
                t.setItem(r, c, it)
        t.resizeColumnsToContents()
        lay.addWidget(t)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        self.export = bb.addButton("Export...", QtWidgets.QDialogButtonBox.ActionRole)
        self.export.setAutoDefault(False)
        self.export.clicked.connect(self.save)
        lay.addWidget(bb)
        self.resize(min(t.horizontalHeader().length() + 60, 900), min(130 + 26 * len(self.data), 520))

    def save(self):
        path, _f = QtWidgets.QFileDialog.getSaveFileName(self, self.windowTitle(), "", "CSV (*.csv)")
        if path:
            self.write(path)

    def write(self, path: str):
        import csv
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerows([("Property", *self.HEAD), *([self.name, *r] for r in self.data)])


class StandardMarks(QtCore.QObject):
    """Follows a property window: its ``on(doc, q)`` makes another of its kind on a property ``q`` (not shown), its ``_now()`` gives
    the property as the window stands.  It keeps no reference to the window: a window held by its own helper would not be
    released when closed (dialog_release)."""

    SKIP = {"show_acc", "advanced", "checked", "source", "dof", "rot", "pick", "kind", "w[limits]", "w[pg]"}
    making = False  # (a window made only to read the standard's values has no marks of its own)

    def __init__(self, dlg):
        super().__init__(dlg)
        self._asked = False
        self._std, self._radio, self._pts, self._ends, self._key, self._said = {}, set(), {}, "", 0, 0
        self.button = QtWidgets.QPushButton("Back to Standard", dlg)  # (its window known before it is shown: never one of its own)
        self.button.setAutoDefault(False)
        self.button.setToolTip("Every value back to the standard's; what it does not give, to the program's default")
        self.button.clicked.connect(self.all_back)
        self.list_btn = QtWidgets.QPushButton("Changes...", dlg)
        self.list_btn.setAutoDefault(False)
        self.list_btn.setToolTip("What is not the standard's, beside the standard's; to export")
        self.list_btn.clicked.connect(self.show_changes)
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(0)
        self._timer.timeout.connect(self.refresh)
        self.fields = fields_of(dlg, self.SKIP)
        for w in self.fields.values():
            room_for_mark(w)
            for sig in ("changed", "currentIndexChanged", "valueChanged", "toggled"):
                s = getattr(w, sig, None)
                if s is not None and hasattr(s, "connect"):
                    s.connect(self.later)
                    break
        if getattr(dlg, "shape", None) is not None:
            dlg.shape._show()  # (its boxes' room, with that of their fields)
        for name in ("source", "rot"):
            if getattr(dlg, name, None) is not None:
                getattr(dlg, name).currentIndexChanged.connect(self.later)
        if "limits" in getattr(dlg, "w", {}):
            dlg.w["limits"].currentIndexChanged.connect(self.later)
        if getattr(dlg, "shape", None) is not None:
            dlg.shape.changed.connect(self.later)
            dlg.shape.ask.clicked.connect(self.show_values)
            dlg.shape.whose.clicked.connect(self.show_members)
        self.cells = self._point_cells(dlg)
        if self.cells is not None:
            self.cells.tab.setItemDelegate(self.cells)
            self.cells.tab.itemChanged.connect(self.later)
        self.refresh()

    @property
    def dlg(self):
        return self.parent()

    def later(self, *_):
        self._timer.start()

    @staticmethod
    def _point_cells(d) -> Optional[PointCells]:
        """The window's table of points typed as numbers."""
        t = getattr(d, "pts", None) or getattr(d, "tab", None)
        return PointCells(t) if isinstance(t, QtWidgets.QTableWidget) else None

    def _standard_now(self, p) -> dict:
        """The fields' values by the standard, read from a window made on it (kept while the standard is the same)."""
        try:
            q = None if p is None else standard_property(p, self.dlg.doc.model, getattr(self.dlg, "material", ""))
        except ValueError:  # (a row that cannot be: said by the window itself)
            q = None
        key = None if q is None else repr(q)
        if key == self._key:
            return self._std
        self._key, self._std, self._radio, self._pts, self._ends = key, {}, set(), {}, ""
        if q is not None:
            self._ends = (q.table or {}).get("ends", "") or (q.par or {}).get("ends", "")
            StandardMarks.making = True
            try:
                d = type(self.dlg).on(self.dlg.doc, q)
            finally:
                StandardMarks.making = False
            got = fields_of(d, self.SKIP)
            self._std = {k: _value(w) for k, w in got.items()}
            self._radio = {k for k, w in got.items() if isinstance(w, QtWidgets.QRadioButton) and w.isChecked()}
            cells = self._point_cells(d)
            self._pts = cells.texts() if cells is not None and not HD.member_based(q.table) else {}
            d.deleteLater()
        return self._std

    def changed(self) -> List[str]:
        """The places of the fields, seen, that are not the standard's."""
        from .hinge_dialogs import _Input
        std, out = self._standard_now(self.dlg._now()), []
        for k, w in self.fields.items():
            if k not in std or not w.isVisibleTo(self.dlg) or not w.isEnabled():
                continue
            v = _value(w)
            if v == std[k] or (v[1] is None or std[k][1] is None) and not isinstance(w, _Input):
                continue
            if isinstance(w, QtWidgets.QRadioButton) and not w.isChecked():
                continue  # (the one picked is marked, not the one left)
            out.append(k)
        return out

    def _shape(self):
        sh = getattr(self.dlg, "shape", None)
        return sh if sh is not None and sh.isVisibleTo(self.dlg) else None

    def _cells_changed(self) -> bool:
        sh = self._shape()
        if sh is not None and sh.typed_cells():
            return True
        return self.cells is not None and self.cells.any()

    def refresh(self):
        now = set(self.changed())
        for k, w in self.fields.items():
            mark(w, k in now, lambda _=False, k=k: self.back(k), f"Back to {self._words(k, w)}" if k in now else "")
        if self.cells is not None:
            self.cells.std = self._pts
            self.cells.tab.viewport().update()
        sh = self._shape()
        if sh is not None:
            self._values(sh)
        self.button.setVisible(bool(self._std))
        self.button.setEnabled(bool(now) or self._cells_changed())
        self.list_btn.setVisible(bool(self._std))
        self.list_btn.setEnabled(self.button.isEnabled())

    def _words(self, k, w) -> str:
        from .hinge_dialogs import _Input
        kind, x = self._std[k]
        if kind == "combo":
            i = w.findData(x)
            return w.itemText(i) if i >= 0 else str(x)
        if isinstance(w, _Input):
            i = w.how.findData(x) if x is not None else 0
            return w.how.itemText(max(i, 0))
        return f"{x:g}" if kind == "spin" else "on" if x else "off"

    def changes(self) -> List[tuple]:
        """[(item, the standard's value, the one given, where the standard's is from)] of all that is marked."""
        from ..design.hinge_limits import property_material
        from .hinge_dialogs import member_words
        self.refresh()
        p, out = self.dlg._now(), []
        std = ((p.table or {}).get("standard") if p is not None else "") or ""
        if p is not None and p.dof.upper() in ("PARS", "PARC"):
            std = {"table": HD.MEMBER_TABLE, "section": HD.MEMBER_SECTION}.get((p.par or {}).get("limits"), "")
        kind = ((p.source_info or {}).get("defaults_kind") if p is not None else "") or ""
        src = member_words(std, getattr(self.dlg, "material", "") or property_material(p, self.dlg.doc.model)) if std else {
            "concrete": "ATC-40", "steel": "FEMA 273", "dpt": HD.SOURCE, "asce4117": "ASCE 41-17", "aisc342": "AISC 342-22"}.get(kind, "")
        for k in self.changed():
            w = self.fields[k]
            kind, x = _value(w)
            now = (w.how.currentText() if x is None or isinstance(x, str) else f"{x * w.factor:.6g}") if kind == "input" else \
                w.currentText() if kind == "combo" else f"{x:.6g}" if kind == "spin" and x is not None else ("on" if x else "off")
            if isinstance(w, QtWidgets.QRadioButton):  # (one of its group: the standard's is another of them)
                o = next((self.fields[o] for o in self._radio if self.fields[o].parent() is w.parent()), None)
                out.append((w.parentWidget().title() if isinstance(w.parentWidget(), QtWidgets.QGroupBox) else "Choice",
                            o.text() if o is not None else "", w.text(), "program default"))
                continue
            # (what no standard gives - the loops, the residual after E, the kind of curve - is the program's own)
            of_std = k.startswith(("acc", "shape.", "t_", "yfac", "lb", "lc")) and k != "shape.sym"
            out.append((label_of(w), self._words(k, w), now, src if of_std else "program default"))
        sh = self._shape()
        if sh is not None:
            whose = sh.of.text().removeprefix("Grey: ")
            for (r, c), key in sh.CELLS.items():
                for side in (0, 1):
                    col = 1 + 2 * side + c
                    it = sh.tab.item(r, col)
                    if not sh.tab.isColumnHidden(col) and it.text():
                        out.append((f"{sh.tab.item(r, 0).text()}, {sh.tab.horizontalHeaderItem(col).text()}", sh._std_words(r, col),
                                    it.text(), f"{src}: {whose}" if whose else src))
        if self.cells is not None and self.cells.tab.isVisibleTo(self.dlg):
            t = self.cells.tab
            for r in range(t.rowCount()):
                for c in range(t.columnCount()):
                    i = t.model().index(r, c)
                    if self.cells.own(i):
                        out.append((f"{self.cells.name(r)}, {t.horizontalHeaderItem(c).text()}", self.cells.standard(i), str(i.data()), src))
        return out

    def show_changes(self):
        p = self.dlg._now()
        ChangesDialog(p.name if p is not None else "", self.changes(), self.dlg).exec()

    def show_values(self):
        """The analysis the standard's values need, asked for."""
        self._asked, self._said = True, 0
        self.refresh()

    def show_members(self):
        p = self.dlg._now()
        if p is not None:
            MembersDialog(self.dlg.doc, p, getattr(self.dlg, "material", ""), self.dlg).exec()

    def _values(self, shape):
        """The standard's numbers in the cells left to it: worked out again when what they follow from has changed."""
        p = self.dlg._now()
        key = None if p is None else repr(without_set(p))
        if key == self._said:
            return
        self._said = key
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            v = None if p is None else standard_values(self.dlg.doc, p, getattr(self.dlg, "material", ""), ask=self._asked)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        shape.standard(v)

    def back(self, k: str):
        """One field back to the standard's."""
        w, (kind, x) = self.fields[k], self._std[k]
        from .hinge_dialogs import _Input
        if self._ends and k in ("t_lv", "lc") and hasattr(self.dlg, "free_ends_back"):
            self.dlg.free_ends_back(self._ends, x)  # (LC the standard's: a free end told by itself again)
        if isinstance(w, _Input):
            w.set(x, None, w.factor)
            w.changed.emit()
        elif kind == "combo":
            i = w.findData(x)
            w.setCurrentIndex(i if i >= 0 else w.findText(str(x)))
        elif kind == "spin":
            if x is not None:
                w.setValue(x)
        elif not isinstance(w, QtWidgets.QRadioButton):
            w.setChecked(bool(x))
        else:  # (the one of its group that the standard has)
            for o in self._radio:
                if self.fields[o].parent() is w.parent():
                    self.fields[o].setChecked(True)
        self.later()

    def all_back(self):
        """Every field and cell: what picks others first, then the numbers; again for those that come into use by it."""
        self.refresh()  # (the standard as the window stands now)
        sh = self._shape()
        if sh is not None:
            sh.clear()
        for _ in range(3):
            now = self.changed()
            if not now:
                break
            for k in sorted(now, key=lambda k: isinstance(self.fields[k], QtWidgets.QAbstractSpinBox)):
                self.back(k)
        if self.cells is not None:
            pick = getattr(self.dlg, "pick", None)  # (the curves of an interacting hinge, one shown at a time)
            for k in range(pick.count() if pick is not None else 1):
                if pick is not None:
                    pick.setCurrentIndex(k)
                self.cells.all_back()
                for f in self.changed():
                    self.back(f)
        self.refresh()
