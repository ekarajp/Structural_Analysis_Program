"""Dock panels: model tree, property editor, results tables, log."""
from __future__ import annotations

import dataclasses

import numpy as np
from typing import Any, Callable, Dict, List, Optional

from PySide6 import QtCore, QtGui, QtWidgets

from ..model import Model
from .document import Document

_OBJECT_LIMIT = 3000  # items listed per group (very large models stay responsive)

_FRAME_GROUPS = (("Columns", "Column"), ("Beams", "Beam"), ("Braces", "Brace"), ("Null frames", "Null"), ("Rigid links", "Rigid"))
_SHELL_GROUPS = (("Floors", "Floor"), ("Walls", "Wall"), ("Ramps", "Ramp"), ("Openings", "Opening"))


class ModelTree(QtWidgets.QTreeWidget):
    """ETABS-style Model Explorer: Structure Layout (stories, grids), Structural
    Objects (joints, frames by type, shells by type, load panels - each by story),
    Groups, Properties and Loads.

    Click an object: it is selected and located (status bar: story, grid, size;
    the plan windows go to its story, it flashes).  Double-click: zoom to it.
    Right-click an object: Show information and properties / Edit section /
    Show only this object (in the active window).
    Click a group / story heading of objects: select all of them.  Click a story
    under Structure Layout: the active plan window shows it.  Type in the box
    above the tree to find objects by name or section."""

    item_selected = QtCore.Signal(str, str)  # collection attr, object name (any model item)
    object_activated = QtCore.Signal(str, str)  # double-click on an object: zoom to it
    set_clicked = QtCore.Signal(object)  # {"frames": [...], "areas": [...], "points": [...]}
    story_clicked = QtCore.Signal(str)
    object_action = QtCore.Signal(str, str, str)  # right-click menu: action, collection attr, name

    #: right-click > what (menu text, action key); the same choices as right-click on the drawing
    #: (clicking the object in the tree already selects it, so there is no Select here)
    OBJECT_ACTIONS = (("Show Information and Properties...", "info"),
                      ("Assign section...", "assign_section"),  # (used more often than Edit section)
                      ("Edit section...", "section"),
                      ("Show only this object (active window)", "only"))

    def __init__(self, document: Document, parent=None):
        super().__init__(parent)
        self.doc = document
        self.setHeaderHidden(True)
        self.setUniformRowHeights(True)
        self.itemClicked.connect(self._clicked)
        self.itemDoubleClicked.connect(self._double_clicked)
        self.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._context_menu)
        self.doc.on_change(lambda what: self.refresh() if what in ("model", "groups") else None)
        self._filter = ""
        # the objects of a story are listed when its heading is opened (a tall building has
        # tens of thousands: making an item for each took most of a second after every
        # command that adds or deletes an object) - {heading key: (collection, names)}
        self._pending: Dict[str, tuple] = {}
        self.itemExpanded.connect(self._fill)
        self.refresh()

    # ------------------------------------------------------------ building
    @staticmethod
    def _key(item) -> str:
        path = item.data(0, QtCore.Qt.UserRole + 2)  # kept by _node (a tall building has tens of
        if path:                                     # thousands of items: no walk up for each)
            return path
        parts = []
        while item is not None:
            parts.append(item.data(0, QtCore.Qt.UserRole + 1) or item.text(0))
            item = item.parent()
        return "/".join(reversed(parts))

    def _expanded_keys(self) -> set:
        out = set()
        it = QtWidgets.QTreeWidgetItemIterator(self)
        while it.value():
            if it.value().isExpanded():
                out.add(self._key(it.value()))
            it += 1
        return out

    def _node(self, parent, title: str, count: Optional[int] = None, data=None, key: Optional[str] = None,
              tip: Optional[str] = None):
        item = QtWidgets.QTreeWidgetItem([title if count is None else f"{title} ({count})"])
        item.setData(0, QtCore.Qt.UserRole, data)
        item.setData(0, QtCore.Qt.UserRole + 1, key or title)
        own = key or title or item.text(0)
        item.setData(0, QtCore.Qt.UserRole + 2, own if parent is None else f"{self._key(parent)}/{own}")
        if tip:
            item.setToolTip(0, tip)
        if parent is None:
            self.addTopLevelItem(item)
        else:
            parent.addChild(item)
        return item

    def _signature(self) -> int:
        """Everything the tree shows (names, types, sections, stories, groups ...): a command
        that changes none of it - moving a joint, a load, a release - leaves the tree as it is."""
        m = self.doc.model
        towers = ()
        if m.multi_tower:
            towers = (tuple(m.tower_names()), tuple(tuple(s.name for s in m.stories_of(t)) for t in m.tower_names()),
                      tuple(m.tower_of_system(k) for k in m.grid_systems))
        return hash((
            m.info.name, m.units.force, m.units.length, m.units.shown("length"), m.grid_mode, towers,
            tuple((s.name, s.elevation) for s in m.stories_bottom_up()),
            tuple((g.system, g.name, g.direction, g.ordinate) for g in m.grid_lines),
            tuple((k, getattr(gs, "type", None)) for k, gs in m.grid_systems.items()),
            tuple((n, getattr(p, "story", None)) for n, p in m.points.items()),
            tuple((n, f.type, f.section, getattr(f, "story", None)) for n, f in m.frames.items()),
            tuple((n, a.type, a.section, getattr(a, "story", None)) for n, a in m.areas.items()),
            tuple((n, getattr(q, "story", None)) for n, q in m.panel_loads.items()),
            tuple((g.name, tuple(g.points), tuple(g.frames), tuple(g.areas)) for g in m.groups.values()),
            tuple(tuple(getattr(m, attr)) for attr in ("materials", "frame_sections", "shell_sections", "diaphragms",
                                                        "functions", "load_patterns", "load_cases",
                                                        "load_combinations")),
            self._filter))

    def _story_order(self) -> List[str]:
        m = self.doc.model
        return [s.name for s in reversed(m.stories_bottom_up())]

    def _leaf_text(self, attr: str, name: str) -> str:
        obj = getattr(self.doc.model, attr).get(name)
        if attr == "frames" and obj is not None:
            return f"{name}    {obj.section}"
        if attr == "areas" and obj is not None:
            return f"{name}    {obj.section or ''}".rstrip()
        return name

    def _by_story(self, parent, attr: str, names: List[str], text=None, opened=()) -> None:
        """Objects under per-story sub-headings (top story first), like ETABS.  The
        objects themselves are listed when the heading is opened (:meth:`_fill`); a
        heading that was open (``opened``: the keys) is listed right away."""
        m = self.doc.model
        table = getattr(m, attr)
        groups: Dict[str, List[str]] = {}
        for n in names:
            groups.setdefault(getattr(table[n], "story", None) or "(no story)", []).append(n)
        order = [s for s in self._story_order() if s in groups] + [s for s in groups if s not in m.stories]
        for st in order:
            members = groups[st]
            sn = self._node(parent, st, len(members), data=("set", {attr: list(members)}), key=st)
            sn.setChildIndicatorPolicy(QtWidgets.QTreeWidgetItem.ShowIndicator)
            self._pending[self._key(sn)] = (attr, members)
            if self._filter or self._key(sn) in opened:
                self._fill(sn)

    def _fill(self, item) -> None:
        """List the objects of a story heading (once: when it is opened, searched or
        an object under it is asked for)."""
        entry = self._pending.pop(self._key(item), None) if self._pending else None
        if entry is None:
            return
        attr, members = entry
        for n in members[:_OBJECT_LIMIT]:
            self._node(item, self._leaf_text(attr, n), data=(attr, n), key=n)
        if len(members) > _OBJECT_LIMIT:
            self._node(item, f"... {len(members) - _OBJECT_LIMIT} more (use Select / tables)")
        item.setChildIndicatorPolicy(QtWidgets.QTreeWidgetItem.DontShowIndicatorWhenChildless)

    def _fill_all(self, attr: Optional[str] = None, name: Optional[str] = None) -> None:
        """List every story heading not listed yet (the find box searches the objects), or
        only the one that holds object ``name`` of collection ``attr``."""
        if not self._pending:
            return
        want = {k for k, (a, members) in self._pending.items()
                if attr is None or (a == attr and name in members)}
        if not want:
            return
        it = QtWidgets.QTreeWidgetItemIterator(self)
        todo = []
        while it.value():
            if self._key(it.value()) in want:
                todo.append(it.value())
            it += 1
        for item in todo:
            self._fill(item)

    def refresh(self):
        try:
            sig = (id(self.doc), self._signature())
        except Exception:
            sig = None
        if sig is not None and sig == getattr(self, "_shown_signature", None) and self.topLevelItemCount():
            return  # nothing the tree shows has changed
        self._shown_signature = sig
        expanded = self._expanded_keys() if self.topLevelItemCount() else None
        opened = expanded or ()
        self.setUpdatesEnabled(False)
        self.clear()
        self._pending = {}
        m = self.doc.model
        root = self._node(None, f"{m.info.name}  [{m.units.force}-{m.units.length}]", data=("model", ""), key="model")
        # --- Structure Layout
        lay = self._node(None, "Structure Layout", key="layout")
        u = m.units.shown("length")
        title = "Levels (Z grid)" if m.grid_mode == "xyz" else "Stories"
        sto = self._node(lay, title, len(m.stories), data=("stories", ""), key="stories")
        towers = m.tower_names() if m.multi_tower else [None]
        for t in towers:  # several towers: the stories under each tower
            parent = sto if t is None else self._node(sto, f"Tower {t}", len(m.stories_of(t)), key=f"tower:{t}")
            for s in reversed(m.stories_of(t) if t is not None else m.stories_bottom_up()):
                self._node(parent, f"{s.name}   (z = {s.elevation:g} {u})", data=("story", s.name), key=s.name,
                           tip="Click: show this story in the active plan window")
        grids = [g for g in m.grid_lines if g.direction in ("X", "Y", "R", "T", "General")]
        gn = self._node(lay, "Grid Lines", len(grids), key="grids")
        systems = {}
        for g in grids:
            systems.setdefault(g.system or "G1", []).append(g)
        for sysname, lines in systems.items():
            gs = m.grid_systems.get(sysname)
            parent = gn
            if len(systems) > 1:
                kind = gs.type if gs is not None else "Cartesian"
                tw = f", tower {m.tower_of_system(sysname)}" if m.multi_tower else ""
                parent = self._node(gn, f"{sysname}   ({kind}{tw})", len(lines), key=f"gs:{sysname}")
            for g in lines:
                what = {"T": f"θ = {g.ordinate:g}°", "R": f"R = {g.ordinate:g} {u}"}.get(
                    g.direction, f"{g.direction} = {g.ordinate:g} {u}")
                self._node(parent, f"{g.name}   ({what})", key=f"{sysname}:{g.direction}{g.name}")
        # --- Structural Objects
        obj = self._node(None, "Structural Objects", key="objects")
        pts = self._node(obj, "Joints", len(m.points), data=("set", {"points": list(m.points)}), key="joints")
        self._by_story(pts, "points", list(m.points), opened=opened)
        fr = self._node(obj, "Frames", len(m.frames), data=("set", {"frames": list(m.frames)}), key="frames")
        for title, t in _FRAME_GROUPS:
            names = [n for n, f in m.frames.items() if f.type == t]
            if names:
                g = self._node(fr, title, len(names), data=("set", {"frames": names}), key=title)
                self._by_story(g, "frames", names, opened=opened)
        sh = self._node(obj, "Shells", len(m.areas), data=("set", {"areas": list(m.areas)}), key="shells")
        for title, t in _SHELL_GROUPS:
            names = [n for n, a in m.areas.items() if a.type == t]
            if names:
                g = self._node(sh, title, len(names), data=("set", {"areas": names}), key=title)
                self._by_story(g, "areas", names, opened=opened)
        if m.panel_loads:
            pl = self._node(obj, "Load panels", len(m.panel_loads), key="panels")
            self._by_story(pl, "panel_loads", list(m.panel_loads), opened=opened)
        # --- Groups
        if m.groups:
            gr = self._node(None, "Groups", len(m.groups), key="groups")
            for g in m.groups.values():
                self._node(gr, g.name, len(g.points) + len(g.frames) + len(g.areas),
                           data=("set", {"points": list(g.points), "frames": list(g.frames), "areas": list(g.areas)}),
                           key=g.name)
        # --- Properties / Loads (definitions: click to edit in the property panel)
        for head, cols in (("Properties", (("Materials", "materials"), ("Frame Sections", "frame_sections"),
                                            ("Shell Sections", "shell_sections"), ("Diaphragms", "diaphragms"),
                                            ("Functions", "functions"))),
                           ("Loads", (("Load Patterns", "load_patterns"), ("Load Cases", "load_cases"),
                                      ("Load Combinations", "load_combinations")))):
            h = self._node(None, head, key=head)
            for title, attr in cols:
                table = getattr(m, attr)
                c = self._node(h, title, len(table), data=(attr, ""), key=attr)
                for name in list(table)[:_OBJECT_LIMIT]:
                    self._node(c, name, data=(attr, name), key=name)
        # expansion: as before, or the ETABS default (headings open, object lists closed)
        it = QtWidgets.QTreeWidgetItemIterator(self)
        while it.value():
            item = it.value()
            if expanded is not None:
                item.setExpanded(self._key(item) in expanded)
            else:
                k = self._key(item)
                item.setExpanded(item.parent() is None or k in ("objects/frames", "objects/shells", "layout/stories"))
            it += 1
        self.setUpdatesEnabled(True)
        if self._filter:
            self.set_filter(self._filter)

    # ------------------------------------------------------------- filter
    def set_filter(self, text: str):
        """Show only the objects whose text contains ``text`` (and their headings)."""
        self._filter = text.strip().lower()
        if self._filter:
            self._fill_all()  # (the objects are searched: every story lists its own)

        def walk(item) -> bool:
            own = not self._filter or self._filter in item.text(0).lower()
            kids = [walk(item.child(i)) for i in range(item.childCount())]
            show = own or any(kids)
            item.setHidden(not show)
            if self._filter and any(kids):
                item.setExpanded(True)
            return show
        for i in range(self.topLevelItemCount()):
            walk(self.topLevelItem(i))

    # ------------------------------------------------------------- clicks
    def _clicked(self, item, col):
        data = item.data(0, QtCore.Qt.UserRole)
        if not data:
            return
        kind, value = data
        if kind == "set":
            self.set_clicked.emit(value)
        elif kind == "story":
            self.story_clicked.emit(value)
        elif value:
            self.item_selected.emit(kind, value)

    def _double_clicked(self, item, col):
        data = item.data(0, QtCore.Qt.UserRole)
        if data and data[0] in ("points", "frames", "areas", "panel_loads") and data[1]:
            self.object_activated.emit(data[0], data[1])

    def object_actions(self, attr: str, name: str) -> List[tuple]:
        """The right-click choices for one object: (menu text, action key, enabled)."""
        m = self.doc.model
        has_section = bool(getattr(getattr(m, attr, {}).get(name), "section", None)) and attr in ("frames", "areas")
        out = []
        for text, key in self.OBJECT_ACTIONS:
            if key in ("section", "assign_section") and attr not in ("frames", "areas"):
                continue  # joints and load panels have no section
            if key == "only" and attr == "panel_loads":
                continue  # a load panel is not something a window can isolate
            out.append((text, key, has_section if key == "section" else True))
        return out

    def object_menu(self, attr: str, name: str):
        """The right-click menu of one object and its actions ({QAction: key})."""
        menu = QtWidgets.QMenu(self)
        what = {"points": "Joint", "frames": "Frame", "areas": "Shell", "panel_loads": "Load panel"}[attr]
        menu.addAction(f"{what} {name}").setEnabled(False)
        menu.addSeparator()
        actions = {}
        for text, key, enabled in self.object_actions(attr, name):
            a = menu.addAction(text)
            a.setEnabled(enabled)
            actions[a] = key
        return menu, actions

    def _context_menu(self, pos):
        item = self.itemAt(pos)
        data = item.data(0, QtCore.Qt.UserRole) if item is not None else None
        if not data or data[0] not in ("points", "frames", "areas", "panel_loads") or not data[1]:
            return
        attr, name = data
        menu, actions = self.object_menu(attr, name)
        chosen = menu.exec(self.viewport().mapToGlobal(pos))
        if chosen in actions:
            self.object_action.emit(actions[chosen], attr, name)

    def find_item(self, attr: str, name: str):
        self._fill_all(attr, name)  # (its story lists its objects now, if it had not yet)
        it = QtWidgets.QTreeWidgetItemIterator(self)
        while it.value():
            if it.value().data(0, QtCore.Qt.UserRole) == (attr, name):
                return it.value()
            it += 1
        return None


class ModelExplorer(QtWidgets.QWidget):
    """The Model Explorer dock: a find box above the :class:`ModelTree`."""

    def __init__(self, document: Document, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        self.find = QtWidgets.QLineEdit()
        self.find.setPlaceholderText("Find object (name or section)...")
        self.find.setClearButtonEnabled(True)
        lay.addWidget(self.find)
        self.tree = ModelTree(document)
        lay.addWidget(self.tree, 1)
        self.find.textChanged.connect(self.tree.set_filter)

    def __getattr__(self, name):  # behave like the tree (topLevelItem, signals, ...)
        if name == "tree":
            raise AttributeError(name)
        return getattr(self.tree, name)


class ScaleTable(QtWidgets.QWidget):
    """Name / scale factor rows (the patterns of a load case, the cases and combinations of
    a combination): one row per item, Add / Delete, every row checked on OK - a name that is
    not defined, twice, or a factor that cannot be read is refused with its cell shown."""

    def __init__(self, pairs, choices=None, combos=(), parent=None):
        super().__init__(parent)
        from .numbers import format_number
        self.choices = None if choices is None else list(choices)
        self.combos = set(combos)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.table = QtWidgets.QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Name", "Scale factor"])
        from .fit import WholeHeaders
        self.heads = WholeHeaders(self.table)
        self.table.verticalHeader().setVisible(False)
        self.table.setMinimumHeight(120)
        lay.addWidget(self.table)
        row = QtWidgets.QHBoxLayout()
        add = QtWidgets.QPushButton("Add")
        add.clicked.connect(lambda: self.add_row())
        rm = QtWidgets.QPushButton("Delete")
        rm.clicked.connect(self.delete_row)
        row.addWidget(add)
        row.addWidget(rm)
        row.addStretch(1)
        lay.addLayout(row)
        for item in pairs:
            name, sc = item[0], item[1]
            r = self.add_row(name, format_number(float(sc), ".10g"))
            # the row as shown: given back exactly when it is not edited (its full-precision
            # factor, and whether the name is a load case or a combination - recheck UI-01 /
            # UI-02 / DF02)
            self.table.item(r, 1).setData(QtCore.Qt.UserRole,
                                          (name, self.table.item(r, 1).text(), sc,
                                           item[2] if len(item) > 2 else None))

    def add_row(self, name: str = "", scale: str = "1"):
        r = self.table.rowCount()
        self.table.insertRow(r)
        cb = QtWidgets.QComboBox()
        cb.setEditable(True)
        if self.choices:
            cb.addItems(self.choices)
        cb.setCurrentText(name or (self.choices[0] if self.choices else ""))
        self.table.setCellWidget(r, 0, cb)
        self.table.setItem(r, 1, QtWidgets.QTableWidgetItem(scale))
        return r

    def delete_row(self):
        r = self.table.currentRow()
        if r >= 0:
            self.table.removeRow(r)

    def _fail(self, r: int, c: int, msg: str):
        self.table.setCurrentCell(r, c)
        w = self.table.cellWidget(r, c)
        (w or self.table).setFocus()
        raise ValueError(msg)

    def pairs(self):
        return [(n, v) for n, v, _ in self.rows()]

    def rows(self):
        """[(name, factor, combination?)]: combination? as it was for a row not edited
        (None: decided by the name)."""
        from .numbers import parse_number
        out, seen = [], set()
        for r in range(self.table.rowCount()):
            name = self.table.cellWidget(r, 0).currentText().strip()
            it = self.table.item(r, 1)
            t = (it.text() if it else "").strip()
            orig = it.data(QtCore.Qt.UserRole) if it is not None else None
            if not name:
                self._fail(r, 0, f"Row {r + 1}: no name - choose one, or delete the row")
            if self.choices is not None and name not in self.choices:
                self._fail(r, 0, f"Row {r + 1}: {name!r} is not defined")
            if name in seen:
                self._fail(r, 0, f"Row {r + 1}: {name!r} is listed twice - give it one row")
            if orig and orig[0] == name and orig[1].strip() == t:
                seen.add(name)
                out.append((name, orig[2], orig[3]))  # untouched: exactly as it was
                continue
            try:
                v = parse_number(t)
            except ValueError as exc:
                self._fail(r, 1, f"Row {r + 1} ({name}): scale factor {t!r} is not a number ({exc})")
            seen.add(name)
            out.append((name, v, orig[3] if orig and orig[0] == name else None))
        return out

    def text(self) -> str:  # (a value for "untouched" checks: never equal to a line edit's)
        return ""


class ModeLoadTable(QtWidgets.QWidget):
    """The modal loads of a nonlinear static case (21 Dec 2026, QA H03: Define > Load Cases did
    not show them): one row per (modal case, mode, scale factor) - the push's force pattern M phi
    of that mode.  Add / Delete; every row checked on OK (a modal case that is not defined or not
    modal, a mode beyond the case's modes, a factor that cannot be read)."""

    NOTE = ("Mode 0: the fundamental mode in the control direction (Monitored DOF) - the one of the "
            "largest mass ratio in it, pushing it the positive way (DPT 1303-57 5.3.3.2.4). Mode n: that "
            "mode, with the sign the eigen solution gives it. The load is M \u03c6 in all directions.")

    def __init__(self, rows, modal_cases, max_modes=None, parent=None):
        super().__init__(parent)
        from .numbers import format_number
        self.modal_cases = list(modal_cases)
        self.max_modes = dict(max_modes or {})
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.table = QtWidgets.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Modal case", "Mode", "Scale factor"])
        from .fit import WholeHeaders
        WholeHeaders(self.table)
        self.table.verticalHeader().setVisible(False)
        self.table.setMinimumHeight(64)
        self.table.setMaximumHeight(120)
        lay.addWidget(self.table)
        row = QtWidgets.QHBoxLayout()
        add = QtWidgets.QPushButton("Add")
        add.setAutoDefault(False)
        add.clicked.connect(lambda: self.add_row())
        rm = QtWidgets.QPushButton("Delete")
        rm.setAutoDefault(False)
        rm.clicked.connect(self.delete_row)
        row.addWidget(add)
        row.addWidget(rm)
        row.addStretch(1)
        lay.addLayout(row)
        self.note = QtWidgets.QLabel(self.NOTE)
        self.note.setWordWrap(True)
        f = self.note.font()
        f.setPointSizeF(max(7.0, f.pointSizeF() - 1))
        self.note.setFont(f)
        lay.addWidget(self.note)
        for r in rows or []:
            k = self.add_row(str(r[0]), int(r[1]), format_number(float(r[2]), ".10g"))
            it = self.table.item(k, 2)
            it.setData(QtCore.Qt.UserRole, (it.text(), float(r[2])))  # (untouched: its full precision)

    def add_row(self, case: str = "", mode: int = 0, scale: str = "1"):
        r = self.table.rowCount()
        self.table.insertRow(r)
        cb = QtWidgets.QComboBox()
        cb.addItems(self.modal_cases)
        if case and case not in self.modal_cases:
            cb.addItem(case)  # (shown as it is, refused on OK)
        cb.setCurrentText(case or (self.modal_cases[0] if self.modal_cases else ""))
        self.table.setCellWidget(r, 0, cb)
        sp = QtWidgets.QSpinBox()
        sp.setRange(0, 100000)
        sp.setSpecialValueText("0 (fundamental)")
        sp.setValue(int(mode))
        self.table.setCellWidget(r, 1, sp)
        self.table.setItem(r, 2, QtWidgets.QTableWidgetItem(scale))
        return r

    def delete_row(self):
        r = self.table.currentRow()
        if r >= 0:
            self.table.removeRow(r)

    def _fail(self, r: int, c: int, msg: str):
        self.table.setCurrentCell(r, c)
        w = self.table.cellWidget(r, c)
        (w or self.table).setFocus()
        raise ValueError(msg)

    def rows(self):
        from .numbers import parse_number
        out = []
        for r in range(self.table.rowCount()):
            case = self.table.cellWidget(r, 0).currentText().strip()
            mode = int(self.table.cellWidget(r, 1).value())
            it = self.table.item(r, 2)
            t = (it.text() if it else "").strip()
            if not case:
                self._fail(r, 0, f"Modal load {r + 1}: no modal case - define one (Define > Load Cases, Add, "
                                 "Modal) or delete the row")
            if case not in self.modal_cases:
                self._fail(r, 0, f"Modal load {r + 1}: {case!r} is not a modal case")
            mx = self.max_modes.get(case)
            if mx and mode > mx:
                self._fail(r, 1, f"Modal load {r + 1}: mode {mode}, but {case!r} finds at most {mx} modes")
            orig = it.data(QtCore.Qt.UserRole) if it is not None else None
            try:
                v = orig[1] if orig and orig[0].strip() == t else parse_number(t)
            except ValueError as exc:
                self._fail(r, 2, f"Modal load {r + 1}: scale factor {t!r} is not a number ({exc})")
            if v == 0:
                self._fail(r, 2, f"Modal load {r + 1}: the scale factor is 0 - give one, or delete the row")
            out.append((case, mode, float(v)))
        return out

    def text(self) -> str:
        return ""


class PairEdit(QtWidgets.QLineEdit):
    """Two numbers "a, b", or nothing."""

    def value(self):
        from .numbers import parse_number
        t = [p.strip() for p in self.text().replace(";", ",").split(",") if p.strip()]
        if not t:
            return None
        if len(t) != 2:
            raise ValueError("give two numbers, a comma between them, or leave it empty")
        return parse_number(t[0]), parse_number(t[1])


class TimeLoadTable(QtWidgets.QWidget):
    """(23 Dec 2026) The loads of a time history: ground accelerations by direction and load patterns, each by a time
    function.  Every row checked on OK."""

    DIRS = ("U1", "U2", "U3", "UX", "UY", "UZ")

    def __init__(self, rows, patterns, functions, unit: str = "", parent=None):
        super().__init__(parent)
        from .numbers import format_number
        self.patterns, self.functions = list(patterns), list(functions)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        t = self.table = QtWidgets.QTableWidget(0, 5)
        t.setHorizontalHeaderLabels(["Type", "Name", "Function", f"Scale [{unit}]" if unit else "Scale", "Angle [deg]"])
        from .fit import WholeHeaders
        self.heads = WholeHeaders(t)
        t.verticalHeader().setVisible(False)
        t.setMinimumHeight(90)
        t.setMaximumHeight(150)
        t.setToolTip("Acceleration: a function in g takes the scale g (9.807 m/s2). Load: a plain multiplier.")
        lay.addWidget(t)
        row = QtWidgets.QHBoxLayout()
        for text, slot in (("Add", lambda: self.add_row()), ("Delete", self.delete_row)):
            b = QtWidgets.QPushButton(text)
            b.setAutoDefault(False)
            b.clicked.connect(slot)
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        self.g = 1.0
        for ld in rows or []:
            r = self.add_row(ld.type, ld.name, ld.function, format_number(float(ld.scale), ".10g"),
                             format_number(float(ld.angle), ".10g"))
            for c, v in ((3, ld.scale), (4, ld.angle)):
                self.table.item(r, c).setData(QtCore.Qt.UserRole, (self.table.item(r, c).text(), float(v)))

    def add_row(self, kind: str = "Acceleration", name: str = "", function: str = "", scale: Optional[str] = None,
                angle: str = "0"):
        from .numbers import format_number
        r = self.table.rowCount()
        self.table.insertRow(r)
        k = QtWidgets.QComboBox()
        k.addItems(["Acceleration", "Load"])
        k.setCurrentIndex(0 if kind.lower().startswith("acc") else 1)
        n, f = QtWidgets.QComboBox(), QtWidgets.QComboBox()
        f.addItems(self.functions)
        if function and function not in self.functions:
            f.addItem(function)  # (shown as it is, refused on OK)
        f.setCurrentText(function or (self.functions[0] if self.functions else ""))

        def names(*_):
            n.clear()
            n.addItems(self.DIRS if k.currentIndex() == 0 else self.patterns)
        names()
        if name and n.findText(name) < 0:
            n.addItem(name)
        if name:
            n.setCurrentText(name)
        k.currentIndexChanged.connect(names)
        for c, w in enumerate((k, n, f)):
            self.table.setCellWidget(r, c, w)
        if scale is None:
            scale = format_number(self.g, ".6g") if k.currentIndex() == 0 else "1"
        self.table.setItem(r, 3, QtWidgets.QTableWidgetItem(scale))
        self.table.setItem(r, 4, QtWidgets.QTableWidgetItem(angle))
        return r

    def delete_row(self):
        r = self.table.currentRow()
        if r >= 0:
            self.table.removeRow(r)

    def _fail(self, r: int, c: int, msg: str):
        self.table.setCurrentCell(r, c)
        (self.table.cellWidget(r, c) or self.table).setFocus()
        raise ValueError(msg)

    def rows(self):
        from ..model.nonlinear import TimeHistoryLoad
        from .numbers import parse_number
        out = []
        for r in range(self.table.rowCount()):
            k, n, f = (self.table.cellWidget(r, c).currentText().strip() for c in range(3))
            if n not in (self.DIRS if k == "Acceleration" else self.patterns):
                self._fail(r, 1, f"Load {r + 1}: {n!r} is not a {'direction' if k == 'Acceleration' else 'load pattern'}")
            if f not in self.functions:
                self._fail(r, 2, f"Load {r + 1}: " + (f"the function {f!r} is not defined" if f else
                                                      "no function - Define > Functions > Time History"))
            num = []
            for c in (3, 4):
                it = self.table.item(r, c)
                t = (it.text() if it else "").strip()
                orig = it.data(QtCore.Qt.UserRole) if it is not None else None
                try:
                    num.append(orig[1] if orig and orig[0].strip() == t else float(parse_number(t)))
                except ValueError as exc:
                    self._fail(r, c, f"Load {r + 1}: {t!r} is not a number ({exc})")
            out.append(TimeHistoryLoad(k, n, f, num[0], num[1]))
        return out

    def text(self) -> str:
        return ""


def make_time_load_editor(model, value, tables=None) -> TimeLoadTable:
    from ..model.loads import TimeHistoryFunction
    fns = (tables or {}).get("functions") or model.functions
    pats = (tables or {}).get("load_patterns") or model.load_patterns
    t = TimeLoadTable(value, list(pats), [n for n, f in fns.items() if isinstance(f, TimeHistoryFunction)],
                      f"{model.units.length}/s2")
    t.g = 9.80665 / model.units.factor("acceleration")
    t.heads.ask_room(440)
    t.wide = True  # (its form puts it below its label where both do not fit side by side)
    return t


def make_mode_load_editor(model, obj, value, tables=None) -> ModeLoadTable:
    from ..model.loads import ModalCase
    table = (tables or {}).get("load_cases") or getattr(model, "load_cases", {}) or {}
    modal = {n: c for n, c in table.items() if isinstance(c, ModalCase)}
    return ModeLoadTable(list(value or []), list(modal), {n: int(getattr(c, "max_modes", 0) or 0)
                                                          for n, c in modal.items()})


def scale_choices(model, obj, field_name: str, extra_tables=None):
    """(names offered, combination names) for a name / scale field, or None (free names)."""
    from ..model.loads import LoadCombination
    tables = extra_tables or {}
    if isinstance(obj, LoadCombination) and field_name == "items":
        cases = list(model.load_cases) if "load_cases" not in tables else list(tables["load_cases"])
        combos = list(model.load_combinations) if "load_combinations" not in tables else list(tables["load_combinations"])
        # (not itself, and no combination that already holds it: a ring has no results)
        from ..model.loads import combination_holds
        held = model.load_combinations if "load_combinations" not in tables else tables["load_combinations"]
        combos = [c for c in combos if c != obj.name
                  and not (isinstance(held, dict) and combination_holds(held, c, obj.name))]
        return cases + combos, combos
    if field_name in ("loads",):
        pats = list(model.load_patterns) if "load_patterns" not in tables else list(tables["load_patterns"])
        return pats, ()
    if field_name == "acceleration_loads":
        return ["UX", "UY", "UZ"], ()  # (the three directions: chosen, not typed)
    return None


def is_scale_field(obj, field_name: str, value) -> bool:
    from ..model.loads import ComboItem, LoadCombination
    if isinstance(obj, LoadCombination) and field_name == "items":
        return True
    return (isinstance(value, dict) and value and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                                       for v in value.values())) or \
        (isinstance(value, dict) and not value and field_name in ("loads", "acceleration_loads")) or \
        (isinstance(value, list) and value and all(isinstance(v, ComboItem) for v in value))


def make_scale_editor(model, obj, field_name: str, value, extra_tables=None) -> ScaleTable:
    from ..model.loads import ComboItem
    ch = scale_choices(model, obj, field_name, extra_tables) if model is not None else None
    choices, combos = (ch if ch is not None else (None, ()))
    if isinstance(value, dict):
        pairs = list(value.items())
    else:
        pairs = [(i.name, i.scale, bool(i.is_combo)) for i in value if isinstance(i, ComboItem)]
    t = ScaleTable(pairs, choices, combos)
    if field_name == "acceleration_loads":  # (three directions at most: a short table)
        t.table.setHorizontalHeaderLabels(["Direction", "Factor of g"])
        t.table.setMinimumHeight(64)
        t.table.setMaximumHeight(104)
    return t


class PropertyPanel(QtWidgets.QWidget):
    """Generic editor for one dataclass object of the model."""

    def __init__(self, document: Document, parent=None):
        super().__init__(parent)
        self.doc = document
        self.attr: Optional[str] = None
        self.name: Optional[str] = None
        layout = QtWidgets.QVBoxLayout(self)
        self.title = QtWidgets.QLabel("Select an object")
        self.title.setStyleSheet("font-weight: bold")
        layout.addWidget(self.title)
        self.form_host = QtWidgets.QScrollArea()
        self.form_host.setWidgetResizable(True)
        layout.addWidget(self.form_host, 1)
        self.apply_btn = QtWidgets.QPushButton("Apply")
        self.apply_btn.clicked.connect(self.apply)
        layout.addWidget(self.apply_btn)
        self._editors: Dict[str, QtWidgets.QWidget] = {}
        self._obj = None
        self.apply_btn.setEnabled(False)
        self.doc.on_change(self._on_doc_change)

    def _on_doc_change(self, what: str):
        if what != "model" or self.attr is None:
            return
        table = getattr(self.doc.model, self.attr, {})
        if self.name in table:
            self.show_object(self.attr, self.name)
        else:
            self.clear()

    def clear(self, text: str = "Select an object"):
        """Nothing selected: empty form, Apply disabled."""
        self.attr = self.name = None
        self._obj = None
        self._editors.clear()
        self.title.setText(text)
        self.form_host.setWidget(QtWidgets.QWidget())
        self.apply_btn.setEnabled(False)

    def show_object(self, attr: str, name: str):
        self.attr, self.name = attr, name
        table = getattr(self.doc.model, attr)
        obj = table.get(name)
        self._obj = obj
        self.apply_btn.setEnabled(obj is not None)
        self.title.setText(f"{attr}: {name}")
        w = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(w)
        self._editors.clear()
        if obj is None:
            self.form_host.setWidget(w)
            return
        self._scales = {}
        from .symbols import rich
        for f in dataclasses.fields(obj):
            value = getattr(obj, f.name)
            k, unit = field_unit(obj, f)
            editor = field_editor(obj, f, value, k, self.doc.model)
            if editor is None:
                continue
            self._editors[f.name] = editor
            self._scales[f.name] = (k, editor.text() if isinstance(editor, QtWidgets.QLineEdit) else None)
            lab = QtWidgets.QLabel(rich(field_label(f, unit)))
            lab.setTextFormat(QtCore.Qt.RichText)
            form.addRow(lab, editor)
        self._show_if = ShowIf(form, obj, self._editors)
        self.form_host.setWidget(w)

    def _make_editor(self, value) -> Optional[QtWidgets.QWidget]:
        if isinstance(value, bool):
            cb = QtWidgets.QCheckBox()
            cb.setChecked(value)
            return cb
        from .numbers import decimal_sign, format_number
        if isinstance(value, (int, float)) or value is None:
            e = QtWidgets.QLineEdit("" if value is None else (format_number(value, ".12g") if isinstance(value, float)
                                                              else repr(value)))
            return e
        if isinstance(value, str):
            return QtWidgets.QLineEdit(value)
        sep = "; " if decimal_sign() == "," else ", "  # (a decimal comma: items apart with ';')
        if isinstance(value, (tuple, list)) and all(isinstance(v, (int, float, bool)) or v is None for v in value):
            return QtWidgets.QLineEdit(sep.join("" if v is None else (str(v) if isinstance(v, bool) or isinstance(v, int)
                                                                      else format_number(v, ".12g")) for v in value))
        if isinstance(value, dict) and all(isinstance(v, (int, float)) for v in value.values()):
            return QtWidgets.QLineEdit(sep.join(f"{k}={format_number(v, '.12g')}" for k, v in value.items()))
        if dataclasses.is_dataclass(value):
            lbl = QtWidgets.QLabel(", ".join(f"{f.name}={getattr(value, f.name)}" for f in dataclasses.fields(value)))
            lbl.setWordWrap(True)
            return lbl
        if isinstance(value, list):
            lbl = QtWidgets.QLabel(f"{len(value)} item(s)")
            return lbl
        return None

    def apply(self):
        if self._obj is None:
            return
        obj = self._obj
        changes = {}
        for f in dataclasses.fields(obj):
            ed = self._editors.get(f.name)
            if ed is None or isinstance(ed, QtWidgets.QLabel):
                continue
            old = getattr(obj, f.name)
            k, shown = getattr(self, "_scales", {}).get(f.name, (1.0, None))
            if shown is not None and isinstance(ed, QtWidgets.QLineEdit) and ed.text() == shown:
                continue  # untouched (no round trip through the display unit)
            try:
                new = scaled(_parse(ed, scaled(old, k)), 1.0 / k)
            except ValueError as exc:
                QtWidgets.QMessageBox.warning(self, "Invalid value", f"{f.name}: {exc}")
                return
            if new != old:
                changes[f.name] = new
        if not changes:
            return

        def mutate(model: Model):
            target = getattr(model, self.attr)[self.name]
            for k, v in changes.items():
                setattr(target, k, v)

        self.doc.edit(mutate)
        self.show_object(self.attr, self.name)


def field_unit(obj, f):
    """(factor model -> shown, unit label or None) of a tagged dataclass field in
    the display units of the open model (Options > Display Units)."""
    from ..display_units import item_of
    from .forms import display_units
    q = f.metadata.get("quantity")
    du = display_units()
    if not q or du is None:
        return 1.0, None
    own = getattr(obj, "field_quantity", None)
    if callable(own) and own(f.name) == "angle":
        return 1.0, "rad"
    item = item_of(q, type(obj).__name__, f.name)
    return du.factor(item, q), du.label(item, q)


def scaled(value, k: float):
    """A field value (number, numeric tuple / list / dict) times ``k``."""
    if k == 1.0 or value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value * k
    if isinstance(value, (tuple, list)) and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                                or v is None for v in value):
        return type(value)(None if v is None else v * k for v in value)
    if isinstance(value, dict) and all(isinstance(v, (int, float)) for v in value.values()):
        return {kk: v * k for kk, v in value.items()}
    return value


def auto_color_of(obj, model, tables=None) -> Optional[str]:
    """The colour the program gives a material / section with no colour of its own (as the
    drawing does: by name and its place in the table), as #rrggbb."""
    try:
        from .theme import auto_color
        try:
            from .scene import DISPLAY as _SD  # (the theme the drawing uses)
            theme = _SD.get("theme") or "light"
        except Exception:  # noqa: BLE001
            theme = "light"
        name = getattr(obj, "name", "")
        cls = type(obj).__name__
        tables = tables or {}
        idx = None
        if model is not None:
            if cls == "Material":
                names = list(tables.get("materials") or model.materials)
                idx = names.index(name) if name in names else len(names)
            elif cls == "ShellSection":
                names = list(tables.get("shell_sections") or model.shell_sections)
                idx = (names.index(name) if name in names else len(names)) + len(model.frame_sections)
            elif cls in ("FrameSection",):
                names = list(tables.get("frame_sections") or model.frame_sections)
                idx = names.index(name) if name in names else len(names)
        rgb = auto_color(name, theme, idx)
        return "#%02x%02x%02x" % tuple(int(round(max(0.0, min(1.0, c)) * 255)) for c in rgb[:3])
    except Exception:  # noqa: BLE001
        return None


class ColorEditor(QtWidgets.QWidget):
    """A colour picked from the colour dialog (a swatch button) or "Automatic" (None: the
    program's own colour for the name, shown on the button) - nothing to type."""

    def __init__(self, value: Optional[str] = None, auto: Optional[str] = None, parent=None):
        super().__init__(parent)
        self.auto_color = auto
        self.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Maximum)  # (not stretched)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(2)
        lay = QtWidgets.QHBoxLayout()
        outer.addLayout(lay)
        self.button = QtWidgets.QPushButton()
        self.button.setToolTip("Choose a colour")
        self.button.clicked.connect(self._pick)
        self.auto = QtWidgets.QPushButton("Reset")
        self.auto.setToolTip("Back to the automatic colour of the program")
        self.auto.clicked.connect(lambda: self.set_value(None))
        lay.addWidget(self.button, 1)
        lay.addWidget(self.auto)
        # the drawing uses these colours only when it colours by section / material
        hint = "Used when the objects are coloured by section or material (Window > Graphics > Graphics " \
               "Colors > Display Colors > Color objects by)"
        self.button.setToolTip("Choose a colour. " + hint)
        self.hint = QtWidgets.QLabel("")
        try:
            from .scene import DISPLAY as _SD
            if _SD.get("color_by", "object") == "object":  # (said under the buttons, small)
                self.hint.setText("Not shown now: the objects are coloured by object type (Window > Graphics > Graphics Colors)")
                self.hint.setToolTip(hint)
                self.hint.setWordWrap(True)
                f = self.hint.font()
                f.setPointSizeF(max(7.0, f.pointSizeF() - 1))
                self.hint.setFont(f)
                outer.addWidget(self.hint)
        except Exception:  # noqa: BLE001
            pass
        self._value: Optional[str] = None
        self.set_value(value)

    def value(self) -> Optional[str]:
        return self._value

    def set_value(self, value: Optional[str]) -> None:
        from PySide6 import QtGui
        c = QtGui.QColor(value) if value else QtGui.QColor()
        self._value = c.name() if (value and c.isValid()) else None
        shown = self._value or self.auto_color
        if shown:
            cc = QtGui.QColor(shown)
            fg = "#000000" if cc.lightness() > 140 else "#ffffff"
            self.button.setText(self._value if self._value else f"Automatic ({shown})")
            self.button.setStyleSheet(f"background-color: {shown}; color: {fg};")
        else:
            self.button.setText("Automatic (choose...)")
            self.button.setStyleSheet("")
        self.auto.setEnabled(self._value is not None)

    def _pick(self) -> None:
        from PySide6 import QtGui
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(self._value or self.auto_color or "#8fb3d9"), self,
                                            "Display colour")
        if c.isValid():
            self.set_value(c.name())


class NotesEdit(QtWidgets.QPlainTextEdit):
    """A box of a few lines for notes: about four lines high, taller when the form has room
    (the plain text box asks for ten lines, and a form of many rows then scrolls)."""

    def __init__(self, text: str = "", parent=None):
        super().__init__(text, parent)
        self.setMinimumHeight(60)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

    def sizeHint(self):
        return QtCore.QSize(220, 84)


def field_label(f, unit: Optional[str]) -> str:
    """The text of a form row: the field's own label (metadata) or its name in words, and the unit."""
    text = f.metadata.get("label")
    if not text:
        text = f.name if len(f.name) <= 3 else f.name.replace("_", " ").capitalize()
    return f"{text} [{unit}]" if unit else text


NO_CHOICE = "\x00none"  # the data of "(none)" in a list of names that may be left unset


def field_editor(obj, f, value, k: float, model=None, tables=None):
    """The editor of one dataclass field: a colour picker (``color``), a list of the allowed
    values (``choices`` / ``offer``), a list of the model's names (``choices_from``, e.g. the
    materials), the scale table, else a line edit / check box."""
    if f.metadata.get("form") is False:
        return None  # (edited elsewhere: e.g. a material's nonlinear law, its own dialog)
    if f.metadata.get("color"):
        return ColorEditor(value if isinstance(value, str) else None, auto_color_of(obj, model, tables))
    if f.metadata.get("multiline") or (f.name == "notes" and isinstance(value, str)):
        e = NotesEdit(value or "")
        e.setTabChangesFocus(True)
        return e
    if model is not None and f.name == "mode_loads" and isinstance(value, (list, tuple)):
        return make_mode_load_editor(model, obj, value, tables)
    if model is not None and f.name == "loads" and type(obj).__name__ == "TimeHistoryCase":
        return make_time_load_editor(model, value, tables)
    if f.metadata.get("pair"):
        e = PairEdit("" if value is None else ", ".join(f"{float(v):.10g}" for v in value))
        return e
    if model is not None and is_scale_field(obj, f.name, value):
        return make_scale_editor(model, obj, f.name, value, tables)
    if f.metadata.get("choices") and isinstance(value, str):
        offer = list(f.metadata.get("offer") or f.metadata["choices"])
        if value in f.metadata["choices"] and value not in offer:
            offer.append(value)  # (a supported type no longer offered, from an older file: kept as is)
        return choice_editor(value, offer)
    src = f.metadata.get("choices_from")
    optional = bool(f.metadata.get("optional"))
    if src and model is not None and (isinstance(value, str) or (value is None and optional)):
        table = (tables or {}).get(src) or getattr(model, src, {}) or {}
        kinds = f.metadata.get("choices_types")
        names = [n for n, d in table.items() if (not kinds or getattr(d, "type", None) in kinds or n == value)
                 and n != getattr(obj, "name", None)]
        if optional:  # (a name of the model or none: chosen from a list, not typed - 13 Dec 2026)
            cb = QtWidgets.QComboBox()
            cb.addItem("(none)", NO_CHOICE)
            for n in names:
                cb.addItem(n, n)
            if value and value not in names:
                cb.addItem(f"{value} (not defined)", value)
            cb.setCurrentIndex(max(0, cb.findData(value)) if value else 0)
            return cb
        if names:
            return choice_editor(value, names, missing="not defined")
    return PropertyPanel._make_editor(None, scaled(value, k))


class ShowIf:
    """The rows of a form shown only for some values of other fields (``show_if``:
    (field, values), or several) - e.g. f'c for concrete, fy / fu for steel, rebar and tendons, the
    one-way option for membranes.  A hidden field keeps its value (or ``hidden_value``)."""

    def __init__(self, form: QtWidgets.QFormLayout, obj, editors: dict):
        self.form, self.editors = form, editors
        # a rule: (field, values), or several of them (all must hold)
        self.rules = {f.name: ([f.metadata["show_if"]] if isinstance(f.metadata["show_if"][0], str)
                               else list(f.metadata["show_if"]))
                      for f in dataclasses.fields(obj) if f.metadata.get("show_if") and f.name in editors}
        self.hidden_value = {f.name: f.metadata["hidden_value"] for f in dataclasses.fields(obj)
                             if "hidden_value" in f.metadata}
        for src in {c[0] for r in self.rules.values() for c in r}:
            ed = editors.get(src)
            if isinstance(ed, QtWidgets.QComboBox):
                ed.currentIndexChanged.connect(lambda *_: self.sync())
            elif isinstance(ed, QtWidgets.QCheckBox):
                ed.toggled.connect(lambda *_: self.sync())
        self.sync()

    def current(self, name):
        ed = self.editors.get(name)
        if isinstance(ed, QtWidgets.QCheckBox):
            return ed.isChecked()
        if isinstance(ed, QtWidgets.QComboBox):
            d = ed.currentData()
            return d if d is not None else ed.currentText()
        return None

    def shown(self, name) -> bool:
        if name not in self.rules:
            return True
        return all(self.shown(src) and self.current(src) in values for src, values in self.rules[name])

    def sync(self) -> None:
        for name in self.rules:
            self.form.setRowVisible(self.editors[name], self.shown(name))


def choice_editor(value: str, choices, missing: str = "not supported") -> QtWidgets.QComboBox:
    """A list of the supported values; a value read from a file that is not one of them
    is shown (marked) so it can be seen and replaced, and is refused when kept."""
    cb = QtWidgets.QComboBox()
    cb.addItems(list(choices))
    if value not in choices:
        cb.addItem(f"{value} ({missing})", value)
    cb.setCurrentIndex(list(choices).index(value) if value in choices else cb.count() - 1)
    return cb


def _parse(editor, old):
    from .numbers import parse_number
    if isinstance(editor, ColorEditor):
        return editor.value()
    if isinstance(editor, QtWidgets.QPlainTextEdit):
        return editor.toPlainText()
    if isinstance(editor, QtWidgets.QCheckBox):
        return editor.isChecked()
    if isinstance(editor, QtWidgets.QComboBox):
        data = editor.currentData()
        if data == NO_CHOICE:
            return None
        return data if data is not None else editor.currentText()  # (kept as read: Check Model names it)
    if isinstance(editor, PairEdit):
        return editor.value()
    if isinstance(editor, TimeLoadTable):
        rows = editor.rows()
        return old if old is not None and list(old) == rows else rows
    if isinstance(editor, ModeLoadTable):
        rows = [tuple(r) for r in editor.rows()]
        try:  # (as it was: kept as it was - OK on a case only looked at changes nothing)
            if old is not None and [(str(a), int(b), float(c)) for a, b, c in old] == rows:
                return old
        except (TypeError, ValueError):
            pass
        return rows
    if isinstance(editor, ScaleTable):
        rows = editor.rows()
        if isinstance(old, dict):
            return {n: v for n, v, _ in rows}
        from ..model.loads import ComboItem
        return [ComboItem(n, v, (n in editor.combos) if c is None else c) for n, v, c in rows]
    text = editor.text().strip()
    if isinstance(old, bool):
        return text.lower() in ("1", "true", "yes")
    if old is None or isinstance(old, (int, float)):
        if text == "":
            return None
        v = parse_number(text)
        return int(v) if isinstance(old, int) and v == int(v) else v
    if isinstance(old, str):
        return text
    if isinstance(old, (tuple, list)):
        parts = [p.strip() for p in text.split(";" if ";" in text else ",")] if text else []
        if old and isinstance(old[0], bool):
            vals = [p.lower() in ("1", "true", "yes") for p in parts]
        else:
            vals = [None if p == "" else parse_number(p) for p in parts]
        return type(old)(vals)
    if isinstance(old, dict):  # name=value pairs: every part must be one (nothing dropped)
        out = {}
        for part in [p for p in text.split(";" if ";" in text else ",")]:
            if not part.strip():
                continue
            if "=" not in part:
                raise ValueError(f"{part.strip()!r}: write name=value")
            k, v = part.split("=", 1)
            k = k.strip()
            if k in out:
                raise ValueError(f"{k!r} is given twice")
            out[k] = parse_number(v)
        return out
    raise ValueError("unsupported field")


class ResultsPanel(QtWidgets.QWidget):
    """Tables of results for the selected case / frame."""

    # the tables of structstudio.results.Results.TABLES (their rows: Results.table)
    TABLES = ["Joint displacements", "Joint reactions", "Frame forces (selected frame)", "Shell forces",
              "Modal periods", "Modal mass ratios", "Story drifts", "Story shears", "Base reactions",
              "Spring forces", "Spring totals"]

    def __init__(self, document: Document, parent=None):
        super().__init__(parent)
        self.doc = document
        self.selected_frame: Optional[str] = None
        layout = QtWidgets.QVBoxLayout(self)
        top = QtWidgets.QHBoxLayout()
        self.case_box = QtWidgets.QComboBox()
        self.table_box = QtWidgets.QComboBox()
        self.table_box.addItems(self.TABLES)
        top.addWidget(QtWidgets.QLabel("Case"))
        top.addWidget(self.case_box, 1)
        top.addWidget(QtWidgets.QLabel("Table"))
        top.addWidget(self.table_box, 1)
        self.export_btn = QtWidgets.QPushButton("Export...")
        self.export_btn.clicked.connect(self.export_table)
        top.addWidget(self.export_btn)
        layout.addLayout(top)
        from .partial_note import PartialNote
        self.partial_note = PartialNote(self)
        layout.addWidget(self.partial_note)
        self._rows: List[dict] = []
        # a view on the rows (cell text made when a cell is drawn): a shell-forces
        # table of a large model has hundreds of thousands of rows
        self.table = QtWidgets.QTableView()
        self.model_rows = _RowsModel(self)
        self.table.setModel(self.model_rows)
        self.table.verticalHeader().setDefaultSectionSize(20)
        self._make_spring_bar(layout)
        layout.addWidget(self.table, 1)
        self.table.selectionModel().currentRowChanged.connect(lambda now, _was: self._row_marked(now.row()))
        self._dirty = False
        self.case_box.currentTextChanged.connect(lambda _: self.refresh())
        self.table_box.currentTextChanged.connect(lambda _: self.refresh())
        self.doc.on_change(self._on_change)

    def _on_change(self, what):
        if what in ("results", "model"):
            self.case_box.blockSignals(True)
            current = self.case_box.currentText()
            self.case_box.clear()
            if self.doc.results is not None:
                self.case_box.addItems(list(self.doc.results.cases) + list(self.doc.model.load_combinations))
                if current:
                    self.case_box.setCurrentText(current)
            self.case_box.blockSignals(False)
            self.refresh()

    def set_frame(self, name: str):
        if name == self.selected_frame:
            return  # the same frame again (Model Explorer and the selection both say so)
        self.selected_frame = name
        if self.table_box.currentText().startswith("Frame forces"):
            self.refresh()

    def showEvent(self, event):
        super().showEvent(event)
        if self._dirty:
            self.refresh()

    def refresh(self):
        # Hidden panels defer reloading, never invalidation. Export must not
        # read a stale table after an edit or a switch to another project.
        self.model_rows.set_rows([])
        self._rows = []
        self.export_btn.setEnabled(False)
        if not self.isVisible():
            self._dirty = True
            return
        self._dirty = False
        self._all_rows = []
        res = self.doc.results
        case = self.case_box.currentText()
        self.partial_note.show_for(res, case or ())
        self.spring_bar.setVisible(res is not None and bool(case) and self.table_box.currentText() in self.SPRING_TABLES)
        if res is None or not case:
            return
        kind = self.table_box.currentText()
        try:
            if kind == "Shell forces":
                # rows as arrays: cell text (in the display units) made when a cell is drawn
                self.model_rows.places = table_places(self.doc.model, kind)
                table = UnitsTable.of(self.doc.model, kind, res.table(kind, case))
                self._rows = table
                if len(table):
                    self.export_btn.setEnabled(True)
                    self.model_rows.set_rows(table)
                    self._fit_columns()
                return
            # (the rows of every table come from the results: one place makes them)
            rows = res.table(kind, case, frame=self.selected_frame)
        except Exception as exc:
            rows = [{"error": str(exc)}]
        rows = table_in_display_units(self.doc.model, kind, rows)
        if kind in self.SPRING_TABLES:
            self._all_rows = rows
            rows = self._spring_rows(rows)
            self._say_springs(res, case)
        self._rows = rows
        if not rows:
            return
        self.export_btn.setEnabled(True)
        self.model_rows.places = table_places(self.doc.model, kind)
        self.model_rows.set_rows(rows)
        self._fit_columns()

    # ---- springs: which rows, all of them together, the object of a row (24 Dec 2026, P2-04)
    SPRING_TABLES = ("Spring forces", "Spring totals")
    STATES = (("All states", None), ("Open", "open"), ("In contact", "in contact"), ("Wrong way (linear)", "linear case"))
    object_marked = QtCore.Signal(str, str, str)  # (Point / Line / Area ..., object, joint) of the row clicked

    def _make_spring_bar(self, layout):
        self.spring_bar = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(self.spring_bar)
        v.setContentsMargins(0, 0, 0, 0)
        row = QtWidgets.QHBoxLayout()
        self.prop_box, self.state_box = QtWidgets.QComboBox(), QtWidgets.QComboBox()
        self.prop_box.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.prop_box.setMinimumContentsLength(12)
        self.prop_box.setAccessibleName("Property filter")
        self.state_box.setAccessibleName("State filter")
        for text, key in self.STATES:
            self.state_box.addItem(text, key)
        self.shown_rows = QtWidgets.QLabel("")
        for w in (QtWidgets.QLabel("Property"), self.prop_box, QtWidgets.QLabel("State"), self.state_box, self.shown_rows):
            row.addWidget(w)
        row.addStretch(1)
        v.addLayout(row)
        self.spring_text = QtWidgets.QLabel("")
        self.spring_text.setWordWrap(True)
        self.spring_text.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        v.addWidget(self.spring_text)
        self.filtered_text = QtWidgets.QLabel("")  # (25 Dec 2026: beside the totals of all, never instead of them)
        self.filtered_text.setWordWrap(True)
        self.filtered_text.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.filtered_text.setVisible(False)
        v.addWidget(self.filtered_text)
        layout.addWidget(self.spring_bar)
        self.spring_bar.setVisible(False)
        self._all_rows, self._kept, self._marking = [], [], False
        self.prop_box.currentIndexChanged.connect(lambda _=0: self._filter_again())
        self.state_box.currentIndexChanged.connect(lambda _=0: self._filter_again())

    def _spring_rows(self, rows):
        """The rows the two filters leave.  Spring totals has the open joints counted, no state of its own."""
        if not rows or "error" in rows[0]:
            return rows
        names = list(dict.fromkeys(n for r in rows for n in str(r["Property"]).split(", ")))
        want = self.prop_box.currentData() if self.prop_box.currentIndex() > 0 else None
        self.prop_box.blockSignals(True)
        self.prop_box.clear()
        self.prop_box.addItem("All", None)
        for n in names:
            self.prop_box.addItem(n, n)
        self.prop_box.setCurrentIndex(max(0, self.prop_box.findData(want)) if want else 0)
        self.prop_box.blockSignals(False)
        want = self.prop_box.currentData()
        states = "State" in rows[0]
        self.state_box.setEnabled(states)
        state = self.state_box.currentData() if states else None
        self._kept = [i for i, r in enumerate(rows) if (want is None or want in str(r["Property"]).split(", "))
                      and (state is None or state in str(r["State"]).lower())]
        self.shown_rows.setText(f"{len(self._kept)} of {len(rows)} rows")
        self._say_filtered()
        return [rows[i] for i in self._kept]

    def _totals_words(self, total) -> str:
        """[FX ... MZ] (model units) as said under the filters."""
        from ..display_units import DisplayUnits
        from .scene import fmt_value
        du = DisplayUnits.of(self.doc.model)
        kf, km = du.factor("force"), du.factor("moment")
        top = max(abs(v) for v in total) or 1.0
        v = [0.0 if abs(x) < 1e-9 * top else x for x in total]
        return ", ".join(f"{n} {fmt_value(x * kf)}" for n, x in zip(("FX", "FY", "FZ"), v)) + f" {du.label('force')};  " + \
            ", ".join(f"{n} {fmt_value(x * km)}" for n, x in zip(("MX", "MY", "MZ"), v[3:])) + \
            f" {du.label('moment')} about the origin (0, 0, 0)"

    def _say_filtered(self):
        """The rows shown together, when they are not all of them."""
        on = bool(self.spring_filter())
        self.filtered_text.setVisible(on)
        self.filtered_text.setText("")
        if not on:
            return
        try:
            t = self.doc.results.spring_rows_total(self.table_box.currentText(), self.case_box.currentText(), self._kept)
            self.filtered_text.setText("Filtered rows totals: " + ("-" if t is None else self._totals_words(t)))
        except Exception as exc:
            self.filtered_text.setText(f"Filtered rows totals: {exc}")

    def _filter_again(self):
        if not self._all_rows:
            return
        self._rows = self._spring_rows(self._all_rows)
        self.export_btn.setEnabled(bool(self._rows))
        self.model_rows.set_rows(self._rows)

    def spring_filter(self) -> str:
        """The filter in use, in words ("" none): said in what is exported."""
        if self.table_box.currentText() not in self.SPRING_TABLES:
            return ""
        t = [f"Property {self.prop_box.currentText()}"] if self.prop_box.currentIndex() > 0 else []
        return ", ".join(t + ([f"State {self.state_box.currentText()}"] if self.state_box.isEnabled()
                              and self.state_box.currentData() else []))

    def _say_springs(self, res, case):
        """All springs of the case together, whatever is filtered."""
        try:
            s = res.spring_summary(case)
        except Exception as exc:  # (the table says it too)
            self.spring_text.setText(str(exc))
            return
        if not s:
            self.spring_text.setText("")
            return
        from ..display_units import DisplayUnits
        from .scene import fmt_value
        du = DisplayUnits.of(self.doc.model)
        kl, ul = du.factor("coordinates"), du.label("coordinates")
        lines = []
        if s["total"] is not None:
            lines.append("All springs totals: " + self._totals_words(s["total"]))
        else:
            lines.append(s["why"])
        if s["springs"]:
            text = f"One-way joints {s['springs']}: in contact {s['contact']}, open {s['open']}"
            if s["linear"]:
                text = f"One-way joints {s['springs']}: loaded the wrong way {s['wrong']}. A linear case takes them both ways; use a " \
                       "nonlinear case where any is"
                if not s["wrong"]:
                    text = f"One-way joints {s['springs']}: all in contact, the linear result holds for them"
            lines.append(text)
        items = {"Pressure": "area_load", "Line force": "line_load", "Force": "force"}
        for col, (hi, a, lo, b) in s["extremes"].items():
            k, u = du.factor(items[col]), du.label(items[col])
            at = lambda r: (f"{r['Object']} at " if r["Object"] != r["Joint"] else "") + (  # noqa: E731
                f"{r['Joint']} ({', '.join(fmt_value(r[c] * kl) for c in 'XYZ')} {ul})" + (f" {r['Component']}" if "Component" in r else ""))
            lines.append(f"{col}: max {fmt_value(hi * k)} {u}, {at(a)};  min {fmt_value(lo * k)} {u}, {at(b)}")
        self.spring_text.setText("\n".join(lines))

    def _row_marked(self, r: int):
        """A row clicked: its object is marked in the model."""
        if self._marking or not isinstance(self._rows, list) or not 0 <= r < len(self._rows) or \
                self.table_box.currentText() not in self.SPRING_TABLES or "Object" not in self._rows[r]:
            return
        row = self._rows[r]
        self.object_marked.emit(str(row["Type"]), str(row["Object"]), str(row.get("Joint", "")))

    def mark_object(self, table: str, name: str):
        """An object picked in the model: its first row, when a spring table is shown."""
        if self._marking or not self.isVisible() or self.table_box.currentText() not in self.SPRING_TABLES:
            return
        types = {"points": ("Point",), "frames": ("Line",), "areas": ("Area",)}[table]
        now = self.table.currentIndex().row()
        if 0 <= now < len(self._rows) and self._rows[now].get("Type") in types and self._rows[now].get("Object") == name:
            return  # (the row it was marked from)
        for i, row in enumerate(self._rows):
            if row.get("Type") in types and row.get("Object") == name:
                self._marking = True
                try:
                    self.table.selectRow(i)
                    self.table.scrollTo(self.model_rows.index(i, 0))
                finally:
                    self._marking = False
                return

    BIG_TABLE = 1000

    def _fit_columns(self):
        """Column widths from the header and the first rows (Qt reads 1000 rows by
        default: a cell at a time through Python for a table of 491 400 rows)."""
        h = self.table.horizontalHeader()
        h.setResizeContentsPrecision(100 if self.model_rows.rowCount() > self.BIG_TABLE else 1000)
        self.table.resizeColumnsToContents()


    def export_table(self):
        if self._dirty:
            self.refresh()
        if self.doc.results is None or not self._rows:
            return
        source, results = self._rows, self.doc.results
        name = self.table_box.currentText().split(" (")[0].replace(" ", "_").lower()
        path, flt = QtWidgets.QFileDialog.getSaveFileName(self, "Export table", f"{name}.csv",
                                                          "CSV (*.csv);;Excel (*.xlsx)")
        if not path:
            return
        from . import file_guard
        if self._dirty or source is not self._rows or results is not self.doc.results:
            QtWidgets.QMessageBox.warning(self, "Export Table", "The table changed. Review it before exporting again.")
            return
        if file_guard.refuse(self, path, "Export Table", sidecar=not path.lower().endswith(".xlsx")):
            return
        try:
            info = self.export_info()
            if isinstance(self._rows, UnitsTable):  # every row, written as it is made
                export_rows(self._rows.iter_rows(), path, cols=self._rows.columns(), info=info)
            else:
                export_rows(self._rows, path, info=info)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Export", str(exc))

    def export_info(self) -> dict:
        """What an exported table is traced back by: the build, the model, the table and its
        case, the units, the signs and what the results are of (P-N)."""
        from ..provenance import provenance
        status = self.doc.results_status()[0] if hasattr(self.doc, "results_status") else ""
        kept = self.spring_filter()
        info = provenance(self.doc.model, self.doc.results, path=getattr(self.doc, "path", None),
                          table=self.table_box.currentText().split(" (")[0] + (f" (filtered: {kept})" if kept else ""),
                          case=self.case_box.currentText(), status=status)
        if self.table_box.currentText() in self.SPRING_TABLES and self._all_rows and "error" not in self._all_rows[0]:
            info["springs"] = self.spring_info()
        return info

    def spring_info(self) -> dict:
        """With an exported spring table: the rows in it and in all, and the totals of both, display units."""
        from ..display_units import DisplayUnits
        du, kind, case = DisplayUnits.of(self.doc.model), self.table_box.currentText(), self.case_box.currentText()
        res = self.doc.results

        def said(t):
            return "envelope: no total" if t is None else {
                f"{n} [{du.label(u)}]": x * du.factor(u) for n, u, x in zip(("FX", "FY", "FZ", "MX", "MY", "MZ"),
                                                                            ["force"] * 3 + ["moment"] * 3, t)}
        return {"rows_shown": len(self._kept), "rows_total": len(self._all_rows), "filter": self.spring_filter() or "none",
                "moments_about": "global origin (0, 0, 0)",
                "all_springs_totals": said(res.spring_summary(case).get("total")),
                "filtered_rows_totals": said(res.spring_rows_total(kind, case, self._kept))}


class UnitsTable:
    """An array-backed result table (``len``, ``columns(r)``, ``value(r, col)``,
    e.g. :class:`~structstudio.results.ShellForcesTable`) in the display units:
    the unit in the column name and the value converted when a cell is read -
    the same names and values as :func:`table_in_display_units` on the rows."""

    def __init__(self, base, conv):
        self.base, self.conv = base, conv  # base column -> (shown name, factor)
        self._names = {}

    @classmethod
    def of(cls, model, kind: str, base):
        from ..display_units import DisplayUnits
        key = next((k for k in _COLUMN_ITEMS if kind.startswith(k)), None)
        conv = {}
        if key is not None:
            du = DisplayUnits.of(model)
            for col, item in _COLUMN_ITEMS[key].items():
                label, k = _column_unit(du, item)
                conv[col] = (f"{col} [{label}]", k)
        return cls(base, conv)

    def __len__(self):
        return len(self.base)

    def _shown(self, col: str):
        hit = self._names.get(col)
        if hit is None:
            base = col[:-3] if col.endswith("Min") and col[:-3] in self.conv else col
            if base in self.conv:
                name, k = self.conv[base]
                if base != col:
                    name = name.replace(base, col, 1)
            else:
                name, k = col, None
            hit = self._names[col] = (name, k)
        return hit

    def columns(self, r: int = 0) -> List[str]:
        return [self._shown(c)[0] for c in self.base.columns(r)]

    def _base_columns(self, r: int = 0) -> List[str]:
        return self.base.columns(r)

    def value(self, r: int, base_col: str):
        v = self.base.value(r, base_col)
        k = self._shown(base_col)[1]
        if k is not None and isinstance(v, (int, float)) and not isinstance(v, bool):
            v = v * k
        return v

    def row(self, r: int) -> dict:
        return {self._shown(c)[0]: self.value(r, c) for c in self.base.columns(r)}

    def iter_rows(self):
        for r in range(len(self)):
            yield self.row(r)


class _RowsModel(QtCore.QAbstractTableModel):
    """Read-only table of result rows: a list of dicts (every column of the rows)
    or a :class:`UnitsTable` (values read from its arrays when a cell is drawn)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.rows = []
        self.cols: List[str] = []
        self._base_cols: List[str] = []
        self._tiny: Dict[str, float] = {}  # column -> values below this are rounding errors: 0
        self.places: Dict[str, int] = {}  # (2026-12-11: column -> decimals shown; the rest 6 digits)

    def set_rows(self, rows):
        self.beginResetModel()
        self.rows = rows
        if isinstance(rows, UnitsTable):
            self.cols = rows.columns(0) if len(rows) else []
            self._base_cols = rows._base_columns(0) if len(rows) else []
        else:
            self.cols = _all_columns(rows)
        self._tiny = _rounding_errors(self.rows, self.cols)
        self.endResetModel()

    def rowCount(self, parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else len(self.cols)

    def data(self, index, role=QtCore.Qt.DisplayRole):
        if role not in (QtCore.Qt.DisplayRole, QtCore.Qt.TextAlignmentRole) or not index.isValid():
            return None
        if isinstance(self.rows, UnitsTable):
            v = self.rows.value(index.row(), self._base_cols[index.column()])
        else:
            v = self.rows[index.row()].get(self.cols[index.column()], "")
        if role == QtCore.Qt.TextAlignmentRole:  # numbers under each other
            return int(QtCore.Qt.AlignVCenter | (QtCore.Qt.AlignRight if isinstance(v, float) else QtCore.Qt.AlignLeft))
        if isinstance(v, float) and abs(v) < self._tiny.get(self.cols[index.column()], 0.0):
            v = 0.0
        if isinstance(v, float) and self.places:
            base = self.cols[index.column()].split(" [")[0]
            n = self.places.get(base, self.places.get(base[:-3]) if base.endswith("Min") else None)
            if n is not None:
                from ..display_units import decimals_text
                return decimals_text(v, n)
        if v is None:
            return "n/a"  # (a value the results do not have - never shown as a zero)
        return f"{v:.6g}" if isinstance(v, float) else str(v)

    def headerData(self, section, orientation, role=QtCore.Qt.DisplayRole):
        if role != QtCore.Qt.DisplayRole:
            return None
        if orientation == QtCore.Qt.Horizontal:
            from .symbols import pretty
            if section >= len(self.cols):
                return None
            name = self.cols[section]
            unit = _PLAIN_UNITS.get(name, "")
            return pretty(name) + (f" [{unit}]" if unit else "")
        return str(section + 1)


# result table columns and their display item (Options > Display Units); shell
# resultants are per length ("force/len", "moment/len")
_COLUMN_ITEMS = {
    "Joint displacements": {"Ux": "displacement", "Uy": "displacement", "Uz": "displacement"},
    "Joint reactions": {"FX": "force", "FY": "force", "FZ": "force", "MX": "moment", "MY": "moment", "MZ": "moment"},
    "Frame forces": {"Station": "coordinates", "P": "force", "V2": "force", "V3": "force", "T": "moment",
                     "M2": "moment", "M3": "moment"},
    "Shell forces": {"F11": "force/len", "F22": "force/len", "F12": "force/len", "V13": "force/len",
                     "V23": "force/len", "M11": "moment/len", "M22": "moment/len", "M12": "moment/len"},
    "Story shears": {"VX": "force", "VY": "force", "P": "force"},
    "Base reactions": {"FX": "force", "FY": "force", "FZ": "force", "MX": "moment", "MY": "moment", "MZ": "moment"},
    "Spring forces": {"F1": "force", "F2": "force", "F3": "force", "M1": "moment", "M2": "moment", "M3": "moment",
                      "U1": "displacement", "U2": "displacement", "U3": "displacement", "Line force": "line_load",
                      "Pressure": "area_load", "Length": "coordinates", "Area": "coordinates^2", "X": "coordinates",
                      "Y": "coordinates", "Z": "coordinates"},
    "Spring totals": {"FX": "force", "FY": "force", "FZ": "force", "MX": "moment", "MY": "moment", "MZ": "moment",
                      "Line force": "line_load", "Pressure": "area_load"},
}


def _column_unit(du, item: str):
    """(label, factor) of a column's display item: per length ("force/len"), squared ("coordinates^2") or as it is."""
    if item.endswith("/len"):
        return du.per_length(item[:-4])
    if item.endswith("^2"):
        return du.label(item[:-2]) + "^2", du.factor(item[:-2]) ** 2
    return du.label(item), du.factor(item)


# columns that have no display item: rotations in radians, to six decimals (0.000084 - they
# came out as 8.37002e-05, 13 Dec 2026); a rotation too small for them still shows its digits
ROTATION_PLACES = 6
_PLAIN_PLACES = {"Joint displacements": {"Rx": ROTATION_PLACES, "Ry": ROTATION_PLACES, "Rz": ROTATION_PLACES},
                 "Modal periods": {"Period": 4, "Frequency": 4, "CircFreq": 4, "Eigenvalue": 4},
                 "Modal mass ratios": {"Period": 4, **{s + d: 5 for s in ("", "Sum")
                                                       for d in ("UX", "UY", "UZ", "RX", "RY", "RZ")}},
                 "Story drifts": {"Drift": 6},
                 "Spring forces": {"R1": ROTATION_PLACES, "R2": ROTATION_PLACES, "R3": ROTATION_PLACES}}
# the units of columns that have no display item
_PLAIN_UNITS = {"Rx": "rad", "Ry": "rad", "Rz": "rad", "R1": "rad", "R2": "rad", "R3": "rad", "Period": "s", "Frequency": "Hz", "CircFreq": "rad/s",
                "Eigenvalue": "rad²/s²"}


def _rounding_errors(rows, cols) -> Dict[str, float]:
    """Column -> the size below which a value is what is left of a sum that is zero (1e-9 of the
    largest value of the same kind in the table): shown as 0, not as -0.000000000006 or 3.8e-25.
    (Shell forces are millions of values read from arrays: their largest is not looked for.)"""
    if isinstance(rows, UnitsTable) or not rows:
        return {}
    kind = {}
    for c in cols:
        plain = c.split(" [")[0]
        plain = plain[:-3] if plain.endswith("Min") else plain
        if "[" in c:
            kind[c] = c[c.index("["):]
        elif plain in ("Rx", "Ry", "Rz", "R1", "R2", "R3"):
            kind[c] = "rotation"
        elif plain.replace("Sum", "") in ("UX", "UY", "UZ", "RX", "RY", "RZ"):
            kind[c] = "mass ratio"
        elif plain == "Drift":
            kind[c] = "drift"
    top: Dict[str, float] = {"drift": 1e-3}  # (a drift of 1e-12 is none, even when all are)
    for r in rows:
        for c, k in kind.items():
            v = r.get(c)
            if isinstance(v, float) and v == v and abs(v) != float("inf"):
                top[k] = max(top.get(k, 0.0), abs(v))
    return {c: 1e-9 * top.get(k, 0.0) for c, k in kind.items()}


def table_places(model, kind: str) -> Dict[str, int]:
    """(2026-12-11) The decimals of a result table's columns: those of each column's display
    item (Options > Display Units)."""
    from ..display_units import DisplayUnits
    key = next((k for k in _COLUMN_ITEMS if kind.startswith(k)), None)
    if key is None:
        return dict(_PLAIN_PLACES.get(kind, {}))
    du = DisplayUnits.of(model)
    out = {col: du.decimals(item[:-4] if item.endswith("/len") else item[:-2] if item.endswith("^2") else item)
           for col, item in _COLUMN_ITEMS[key].items()}
    out.update(_PLAIN_PLACES.get(key, {}))
    return out


def _all_columns(rows) -> List[str]:
    """The columns of a list of row dicts: every key, in the order it first comes (a
    column only later rows have - an envelope's minimum - is not lost)."""
    cols: Dict[str, None] = {}
    for r in rows:
        for k in r:
            if k not in cols:
                cols[k] = None
    return list(cols)


def table_in_display_units(model, kind: str, rows: List[dict]) -> List[dict]:
    """Result rows with the values in the display units and the unit in the column
    name ("Uz [mm]", "M3 [tonf-m]")."""
    from ..display_units import DisplayUnits
    if not rows or "error" in rows[0]:
        return rows
    key = next((k for k in _COLUMN_ITEMS if kind.startswith(k)), None)
    if key is None:
        return rows
    du = DisplayUnits.of(model)
    conv = {}
    for col, item in _COLUMN_ITEMS[key].items():
        label, k = _column_unit(du, item)
        conv[col] = (f"{col} [{label}]", k)
    out = []
    for row in rows:
        new = {}
        for col, v in row.items():
            base = col[:-3] if col.endswith("Min") and col[:-3] in conv else col  # envelope minimum
            if base in conv:
                name, k = conv[base]
                if base != col:
                    name = name.replace(base, col, 1)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    v = v * k
            else:
                name = col
            new[name] = v
        out.append(new)
    return out


INCOMPLETE = "Incomplete case"  # (the column of an export of a case that did not come to its end)


def export_rows(rows, path: str, cols: Optional[List[str]] = None, info: Optional[dict] = None):
    """Write table rows (dicts; a list or an iterator, written as they come) to
    .csv or .xlsx (openpyxl when available).  ``cols``: the columns (default:
    every column of the rows, in the order they first come).  A row without a column or
    with None in it (a joint with no story): an empty cell; a number that could not be
    evaluated (NaN or infinity): "n/a" - neither is a zero.
    ``info`` (structstudio.provenance): what the table is traced back by - a sheet "About" of
    the workbook, a file ``<path>.meta.json`` beside the CSV (which stays a plain table)."""
    from ..provenance import NOT_EVALUATED, provenance_rows, write_sidecar
    if cols is None:
        rows = list(rows)
        cols = _all_columns(rows)

    def cell(r, c):
        if c is INCOMPLETE:
            return part
        v = r.get(c)
        if v is None:
            return ""
        if isinstance(v, (float, np.floating)) and not np.isfinite(v):
            return NOT_EVALUATED
        return v
    part = "; ".join(f"{c}: {t}" for c, t in ((info or {}).get("results", {}).get("partial") or {}).items()) if (info or {}).get("case") else ""
    if part:  # (25 Dec 2026, Codex P1-02: a case that did not come to its end is told in the rows themselves, in a copy of them too)
        cols = [*cols, INCOMPLETE]
    if info is not None:
        info = dict(info, columns=list(cols))
    from ..provenance import atomic_export
    xlsx = str(path).lower().endswith(".xlsx")
    with atomic_export(path, csv_metadata=not xlsx) as temp:
        if xlsx:
            from openpyxl import Workbook
            from openpyxl.cell import WriteOnlyCell

            def append(sheet, values):
                # OpenPyXL infers formulas and errors from strings. Table labels,
                # including project names in About, are always literal text.
                cells = []
                for value in values:
                    item = WriteOnlyCell(sheet, value=value)
                    if isinstance(value, str):
                        item.data_type = "s"
                    cells.append(item)
                sheet.append(cells)

            wb = Workbook()
            try:
                ws = wb.active
                append(ws, cols)
                for r in rows:
                    append(ws, [cell(r, c) for c in cols])
                if info is not None:
                    about = wb.create_sheet("About")
                    append(about, ["Key", "Value"])
                    for k, v in provenance_rows(info):
                        append(about, [k, v])
                    about.column_dimensions["A"].width = 24
                    about.column_dimensions["B"].width = 90
                wb.save(temp)
            finally:
                wb.close()
        else:
            import csv
            with open(temp, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=cols)
                w.writeheader()
                for r in rows:
                    w.writerow({c: cell(r, c) for c in cols})
            if info is not None:
                write_sidecar(temp, info)


class LogPanel(QtWidgets.QPlainTextEdit):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setMaximumBlockCount(2000)

    def log(self, text: str):
        self.appendPlainText(text)
