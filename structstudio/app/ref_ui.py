"""The References menu: CAD drawings (DXF files, PDF sheets plotted from CAD) placed in
plan and elevation windows to draw over.  The forms (place a drawing, its layers, the list of references) and the menu
commands of the main window (:class:`ReferenceCommandsMixin`)."""
from __future__ import annotations

import math
import os
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from PySide6 import QtCore, QtGui, QtWidgets

from . import cadref
from . import ref_tools  # noqa: F401  (registers the tools)
from .ref_preview import DrawingPreview
from .numbers import parse_number
from ..io.dxf_read import UNIT_NAMES, UNIT_TO_M, Drawing, DxfError
from ..model import ModelError

UNIT_LABELS = {"mm": "millimetres (mm)", "cm": "centimetres (cm)", "m": "metres (m)", "in": "inches (in)",
               "ft": "feet (ft)", "dm": "decimetres (dm)", "km": "kilometres (km)", "yd": "yards (yd)",
               "mi": "miles (mi)", "usft": "US survey feet", "usin": "US survey inches",
               "usyd": "US survey yards", "usmi": "US survey miles", "dam": "decametres (dam)",
               "hm": "hectometres (hm)", "um": "micrometres (\u00b5m)", "mil": "mils (0.001 in)",
               "uin": "microinches", "nm": "nanometres (nm)", "ang": "\u00e5ngstr\u00f6ms"}
def _metres_to_shown(model) -> float:
    """Model lengths shown per metre."""
    return _du(model)[0] / UNIT_TO_M.get(model.units.length, 1.0)


def unit_for(metres_per_unit: float) -> Tuple[str, float]:
    """(the drawing unit, an extra scale) that make one unit of a file ``metres_per_unit``
    long: a unit of drawings (mm, cm, m, in, ft ...) when one is within 0.5 % (extra 1), else
    the nearest of them with the rest as the extra scale."""
    common = ("mm", "cm", "dm", "m", "in", "ft", "yd", "km", "mi")

    def nearest(units):
        return min(((abs(math.log(metres_per_unit / UNIT_TO_M[u])), u) for u in units))
    gap, best = nearest(common)
    if gap <= math.log(1.005):
        return best, 1.0
    return best, metres_per_unit / UNIT_TO_M[best]


def unit_note_text(dwg: Drawing) -> str:
    """What the file says of its unit, beside the unit chosen."""
    if dwg.unit:
        return "(from the file)"
    if dwg.unit_unknown():
        return (f"(the file states unit code {dwg.unit_code}, which is no drawing unit known here - "
                "choose the unit and check the size)")
    return "(the file does not say - check the size)"


def _wh(size, unit: str) -> str:
    if size is None:
        return "-"
    return f"{size[0]:,.4g} x {size[1]:,.4g} {unit}"


def ask_reading(parent, title: str, name: str, reading: dict, unit: str) -> Optional[str]:
    """Ask the person what a new reading of a reference means for its size (see
    cadref.new_reading): "follow" | "keep" | None (cancelled).  Without a question to
    ask: its default."""
    if not reading or not reading.get("ask"):
        return reading.get("default", "follow") if reading else "follow"
    box = QtWidgets.QMessageBox(parent)
    box.setIcon(QtWidgets.QMessageBox.Question)
    box.setWindowTitle(title)
    sz = reading["sizes"]
    box.setText(f"Reference {name}: {reading['what']}.")
    box.setInformativeText(f"Size before: {_wh(reading['before'], unit)}\n"
                           f"Following the file: {_wh(sz['follow'], unit)}\n"
                           f"Kept as it was: {_wh(sz['keep'], unit)}\n\n"
                           "Check the size against a known length of the drawing.")
    follow = box.addButton("Follow the file", QtWidgets.QMessageBox.AcceptRole)
    keep = box.addButton("Keep as it was", QtWidgets.QMessageBox.AcceptRole)
    box.addButton(QtWidgets.QMessageBox.Cancel)
    box.setDefaultButton(follow if reading.get("default") == "follow" else keep)
    box.exec()
    hit = box.clickedButton()
    return "follow" if hit is follow else "keep" if hit is keep else None


def settle_reload(parent, title: str, readings: Dict[str, dict], unit: str) -> Tuple[Dict[str, str], List[str]]:
    """Ask about each reference whose new version needs it: (choices, notes).  A question
    closed without an answer keeps the reference as it was."""
    choices: Dict[str, str] = {}
    notes: List[str] = []
    for nm, r in readings.items():
        c = ask_reading(parent, title, nm, r, unit)
        if c is None:
            c = "keep" if r.get("keep") is not None else r["default"]
        choices[nm] = c
        n = reading_note(nm, r, c, unit)
        if n:
            notes.append(n)
    return choices, notes


def grid_line_box(model, view: str, k: float = 1.0) -> QtWidgets.QComboBox:
    """A list of the grid lines an elevation of ``view`` can be at ("xz": the lines along X,
    at their y; "yz": along Y, at their x) - chosen by name, the coordinate follows."""
    box = QtWidgets.QComboBox()
    box.addItem("grid line...", None)
    for _key, name, v in cadref.grid_rows(model, view):
        box.addItem(f"{name}   ({'Y' if view == 'xz' else 'X'} = {v * k:g})", v)
    box.setToolTip("The elevation at a grid line: choose it by its name")
    return box


def select_grid(box: QtWidgets.QComboBox, text: str, k: float = 1.0) -> None:
    """Show the grid line at the coordinate typed (shown units; none there: "grid line...")."""
    try:
        v = parse_number(text) / k
    except (ValueError, ZeroDivisionError):
        box.setCurrentIndex(0)
        return
    for i in range(1, box.count()):
        d = box.itemData(i)
        if d is not None and abs(float(d) - v) <= 1e-6 * max(1.0, abs(v)):
            box.setCurrentIndex(i)
            return
    box.setCurrentIndex(0)


def scales_note(dwg: Drawing) -> str:
    """A warning when a PDF page states more than one plot scale (several viewports)."""
    several = list(getattr(dwg, "plot_scales", []) or [])
    if len(several) < 2:
        return ""
    return (f"(the page states {len(several)} scales: " + ", ".join(f"1:{n:g}" for n in several) +
            f" - 1:{several[0]:g} of the largest drawing is offered; what is drawn at another scale measures "
            "wrong: measure a known length in the part you trace)")


def reading_note(name: str, reading: Optional[dict], choice: Optional[str], unit: str) -> str:
    """One line on what a new reading changed (empty: nothing)."""
    if not reading or not (reading.get("what") or reading.get("kind_changed")):
        return ""
    pick = choice if choice in ("follow", "keep") and reading.get(choice) is not None else reading["default"]
    return (f"Reference {name}: {reading['what']} - "
            f"{'follows the file' if pick == 'follow' else 'kept as it was'}, {_wh(reading['sizes'][pick], unit)}")


FILE_FILTER = "Drawings (*.dxf *.pdf);;DXF drawings (*.dxf);;PDF drawings (*.pdf);;All files (*)"
PLACE_TITLE = "Import Drawing"
SHEETS = (("A0", 841, 1189), ("A1", 594, 841), ("A2", 420, 594), ("A3", 297, 420), ("A4", 210, 297))


def _du(model) -> Tuple[float, str]:
    """(factor model length -> shown, its label)."""
    try:
        from ..display_units import DisplayUnits
        du = DisplayUnits.of(model)
        return du.factor("coordinates"), du.label("coordinates")
    except Exception:
        return 1.0, model.units.length


def size_text(dwg: Drawing, unit: str, scale: float = 1.0) -> str:
    """The size of the drawing in metres with ``unit`` as its drawing unit - what tells a
    wrong unit at a glance (a floor plan 42 km or 4 cm wide)."""
    w, h = dwg.size()
    f = UNIT_TO_M.get(unit, 1.0) * scale
    w, h = w * f, h * f

    def fmt(v):
        if v >= 1000:
            return f"{v / 1000:,.2f} km"
        if v < 1:
            return f"{v * 100:,.1f} cm"
        return f"{v:,.2f} m"
    return f"{fmt(w)} x {fmt(h)}"


def sheet_text(dwg: Drawing) -> str:
    """The sheet of a PDF page: "841 x 594 mm (A1)"."""
    if not dwg.sheet:
        return ""
    w, h = dwg.sheet
    name = next((n for n, a, b in SHEETS if abs(min(w, h) - a) <= 2.0 and abs(max(w, h) - b) <= 2.0), "")
    return f"{w:,.0f} x {h:,.0f} mm" + (f" ({name})" if name else "")


def real_size_text(dwg: Drawing, scale: float) -> str:
    """The size of what a PDF page shows at plot scale 1 : ``scale``."""
    w, h = dwg.size()
    w, h = w * scale / 1000.0, h * scale / 1000.0

    def fmt(v):
        if v >= 1000:
            return f"{v / 1000:,.2f} km"
        if v < 1:
            return f"{v * 100:,.1f} cm"
        return f"{v:,.2f} m"
    return f"{fmt(w)} x {fmt(h)}"


def drawing_text(dwg: Drawing) -> str:
    n = len(dwg.seg)
    nt = len(getattr(dwg, "texts", ()))
    t = f"{n:,} line{'s' if n != 1 else ''}" + (f", {nt:,} text{'s' if nt != 1 else ''}" if nt else "") + \
        f" on {sum(1 for v in dwg.layer_counts().values() if v)} layer(s)"
    if dwg.skipped:
        words = {"TEXT": ("text", "texts"), "MTEXT": ("text", "texts"), "HATCH": ("hatch", "hatches"),
                 "FILL": ("filled area", "filled areas"),
                 "IMAGE": ("image", "images"), "ATTRIB": ("text", "texts"), "ATTDEF": ("text", "texts")}
        words["invisible"] = ("invisible object", "invisible objects")
        other = ("other object", "other objects")
        cnt: Dict[tuple, int] = {}
        for k, v in dwg.skipped.items():
            w = ("incomplete object (a coordinate missing)", "incomplete objects (a coordinate missing)") \
                if k.endswith("(incomplete)") else words.get(k, other)
            cnt[w] = cnt.get(w, 0) + v
        t += "   (not drawn: " + ", ".join(f"{v:,} {k[0] if v == 1 else k[1]}" for k, v in cnt.items()) + ")"
    xrefs = getattr(dwg, "xrefs", None)
    if xrefs:
        t += ("   Attached drawings (XREF), not drawn: " + ", ".join(f"{n} ({p})" if p else n for n, p in xrefs) +
              " - bind them in the CAD program and save again to see them")
    return t


class LayerList(QtWidgets.QWidget):
    """The layers of a drawing with a tick each (the number of lines beside the name)."""

    changed = QtCore.Signal()

    def __init__(self, dwg: Drawing, off, parent=None):
        super().__init__(parent)
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        self.list = QtWidgets.QListWidget()
        lines = dwg.layer_counts()
        words = dwg.text_counts() if getattr(dwg, "texts", None) else {}
        counts = {name: lines.get(name, 0) + words.get(name, 0) for name in dwg.layers}
        from ..io.dxf_read import layer_key
        keys = {layer_key(n) for n in off}
        off = {n for n in dwg.layers if layer_key(n) in keys} | set(off)
        for name in sorted(dwg.layers, key=str.lower):
            if not counts.get(name):
                continue  # (a layer with nothing to draw)
            what = f"{lines.get(name, 0):,}" if not words.get(name) else \
                (f"{lines[name]:,} + " if lines.get(name) else "") + f"{words[name]:,} text{'s' if words[name] != 1 else ''}"
            it = QtWidgets.QListWidgetItem(f"{name}    ({what})")
            try:  # (a swatch of the layer's colour, as the picture draws it)
                r, g, b = dwg.layer_rgb[dwg.layers.index(name)]
                pm = QtGui.QPixmap(12, 12)
                pm.fill(QtGui.QColor(int(r), int(g), int(b)))
                it.setIcon(QtGui.QIcon(pm))
            except (ValueError, IndexError):
                pass
            it.setData(QtCore.Qt.UserRole, name)
            it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.Unchecked if name in off else QtCore.Qt.Checked)
            self.list.addItem(it)
        self._hidden = [n for n in off if not counts.get(n)]
        self.list.itemChanged.connect(lambda _: self.changed.emit())
        v.addWidget(self.list)
        h = QtWidgets.QHBoxLayout()
        for text, on in (("All", True), ("None", False)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(lambda _=False, on=on: self.set_all(on))
            h.addWidget(b)
        h.addStretch(1)
        v.addLayout(h)

    def set_all(self, on: bool):
        self.list.blockSignals(True)
        for k in range(self.list.count()):
            self.list.item(k).setCheckState(QtCore.Qt.Checked if on else QtCore.Qt.Unchecked)
        self.list.blockSignals(False)
        self.changed.emit()

    def off(self) -> List[str]:
        out = [self.list.item(k).data(QtCore.Qt.UserRole) for k in range(self.list.count())
               if self.list.item(k).checkState() != QtCore.Qt.Checked]
        return sorted(out + self._hidden)

    def set_off(self, off):
        off = set(off)
        self.list.blockSignals(True)
        for k in range(self.list.count()):
            it = self.list.item(k)
            it.setCheckState(QtCore.Qt.Unchecked if it.data(QtCore.Qt.UserRole) in off else QtCore.Qt.Checked)
        self.list.blockSignals(False)


class PlaceReferenceDialog(QtWidgets.QDialog):
    """References > Place Drawing: the drawing unit of a DXF file / the page and plot scale
    of a PDF sheet (with the size it gives), where it goes (plans of stories / an
    elevation), how it is positioned and kept, its layers."""

    def __init__(self, model, path: str, dwg: Drawing, view: str = "plan", story: Optional[str] = None,
                 ordinate: float = 0.0, near_model: bool = True, parent=None,
                 read_page: Optional[Callable[[int], Drawing]] = None, plot_scale: Optional[float] = None):
        super().__init__(parent)
        self.setWindowTitle(PLACE_TITLE)
        self.model, self.dwg, self.path = model, dwg, path
        self.is_pdf = dwg.source == "pdf"
        self._read_page = read_page
        self._extra = 1.0  # a DXF drawing not drawn 1 : 1 (set by a measured length)
        k, unit = _du(model)
        self._k, self._shown_unit = k, unit
        outer = QtWidgets.QHBoxLayout(self)
        # (the settings scroll on a small screen; OK / Cancel stay in sight below them)
        col = QtWidgets.QVBoxLayout()
        outer.addLayout(col, 0)
        self._left = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(self._left)
        lay.setContentsMargins(0, 0, 0, 0)
        self._scroll = QtWidgets.QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self._scroll.setWidget(self._left)
        col.addWidget(self._scroll, 1)
        # ---- the picture of the drawing (right): its layers as ticked, its size, a length measured
        side = QtWidgets.QVBoxLayout()
        self.preview = DrawingPreview()
        # what a click in the picture does: measure a known length / pick the points to place it by
        modes = QtWidgets.QHBoxLayout()
        self.b_measure = QtWidgets.QToolButton()
        self.b_measure.setText("Measure a Known Length")
        self.b_measure.setToolTip("Drag along a dimension of the drawing (or click its two ends), then type how "
                                  "long it really is and in what unit: the size of the drawing follows")
        self.b_pickpts = QtWidgets.QToolButton()
        self.b_pickpts.setText("Pick Points to Place By")
        self.b_pickpts.setToolTip("Click a point of the drawing (a grid crossing) - and a second one to turn it by; "
                                  "after OK click where they are in the model")
        self.b_clear = QtWidgets.QToolButton()
        self.b_clear.setText("Clear Points")
        self.b_clear.setToolTip("The points picked dropped: back to the point 1 offered")
        grp = QtWidgets.QButtonGroup(self)
        self._mode_grp = grp
        for b in (self.b_measure, self.b_pickpts):
            b.setCheckable(True)
            b.setToolButtonStyle(QtCore.Qt.ToolButtonTextOnly)
            grp.addButton(b)
            modes.addWidget(b)
        modes.addWidget(self.b_clear)
        # what the clicks snap to (F3 in the picture: all on / off)
        self.b_snap = QtWidgets.QToolButton()
        self.b_snap.setText("Snap")
        self.b_snap.setCheckable(True)
        self.b_snap.setChecked(True)
        self.b_snap.setToolTip("Clicks snap to the points ticked in its menu (F3 in the picture: on / off)")
        self.b_snap.setPopupMode(QtWidgets.QToolButton.MenuButtonPopup)
        snap_menu = QtWidgets.QMenu(self.b_snap)
        self.snap_actions = {}
        for kind in DrawingPreview.SNAP_KINDS:
            a = snap_menu.addAction(DrawingPreview.SNAP_NAMES[kind])
            a.setCheckable(True)
            a.setChecked(True)
            a.toggled.connect(lambda on, k=kind: self._snap_kind(k, on))
            self.snap_actions[kind] = a
        self.b_snap.setMenu(snap_menu)
        self.b_snap.toggled.connect(lambda on: self.preview.set_snap(on))
        modes.addWidget(self.b_snap)
        self.places_text = QtWidgets.QLabel()
        modes.addWidget(self.places_text, 1)
        side.addLayout(modes)
        side.addWidget(self.preview, 1)
        row = QtWidgets.QHBoxLayout()
        self.measure_text = QtWidgets.QLabel("Check the size: drag along a dimension of the drawing whose length you "
                                             "know")
        self.real = QtWidgets.QLineEdit()
        self.real.setMaximumWidth(90)
        self.real.setPlaceholderText("real length")
        self.real_unit = QtWidgets.QComboBox()  # (the unit of the length typed: any, whatever the model's)
        for u in ("mm", "cm", "m", "in", "ft", "usft"):
            self.real_unit.addItem(u if u != "usft" else "US ft", u)
        mu = model.units.length if model.units.length in UNIT_TO_M else "m"
        self.real_unit.setCurrentIndex(max(0, self.real_unit.findData(mu)))
        self.b_set = QtWidgets.QPushButton("Set")
        self.b_set.setToolTip("The measured length is really this long: the drawing is scaled to it")
        row.addWidget(self.measure_text, 1)
        for w in (self.real, self.real_unit, self.b_set):
            row.addWidget(w)
            w.setEnabled(False)
        side.addLayout(row)
        outer.addLayout(side, 1)
        self.preview.measured.connect(self._measured)
        self.preview.picked.connect(self._places_changed)
        self.preview.mode_changed.connect(lambda m: self._click_mode(m))
        self.b_set.clicked.connect(self._calibrate)
        self.b_measure.clicked.connect(lambda: self._click_mode("measure"))
        self.b_pickpts.clicked.connect(lambda: self._click_mode("pick"))
        self.b_clear.clicked.connect(lambda: (self.preview.clear_places(), self._places_changed()))
        self.real.returnPressed.connect(self._calibrate)
        form = QtWidgets.QFormLayout()
        name = QtWidgets.QLabel(os.path.basename(path))
        name.setToolTip(path)
        form.addRow("File", name)
        self.page = QtWidgets.QSpinBox()
        self.page.setRange(1, max(1, int(dwg.pages)))
        self.page.setValue(int(dwg.page))
        self.page.setSuffix(f"  of {dwg.pages}")
        self.page.setKeyboardTracking(False)
        if self.is_pdf and dwg.pages > 1:
            form.addRow("Page", self.page)
        self.info = QtWidgets.QLabel(drawing_text(dwg) + (f"\n{dwg.note}" if getattr(dwg, "note", "") else ""))
        self.info.setWordWrap(True)
        form.addRow("Drawing", self.info)
        self.unit = QtWidgets.QComboBox()
        for u in UNIT_NAMES:
            self.unit.addItem(UNIT_LABELS[u], u)
        self.unit.setCurrentIndex(UNIT_NAMES.index(dwg.guess_unit()))
        self.unit_note = QtWidgets.QLabel(unit_note_text(dwg))
        self.unit_note.setWordWrap(True)
        self.sheet = QtWidgets.QLabel(sheet_text(dwg))
        self.plot = QtWidgets.QLineEdit()
        self.plot.setMaximumWidth(90)
        self.plot_note = QtWidgets.QLabel()
        self.plot_note.setWordWrap(True)
        if self.is_pdf:
            # a PDF page is the sheet: millimetres of paper, times its plot scale
            self.unit_note.setText("")
            form.addRow("Sheet", self.sheet)
            row = QtWidgets.QHBoxLayout()
            row.addWidget(QtWidgets.QLabel("1 :"))
            row.addWidget(self.plot)
            row.addWidget(self.plot_note, 1)
            form.addRow("Plot scale", row)
            self._offer_scale(plot_scale)
            self.plot.textChanged.connect(self._size)
            self.page.valueChanged.connect(self._page_changed)
        else:
            row = QtWidgets.QHBoxLayout()
            row.addWidget(self.unit)
            row.addWidget(self.unit_note, 1)
            form.addRow("Drawing unit", row)
        self.size = QtWidgets.QLabel()
        self.size.setStyleSheet("font-weight: 600;")
        form.addRow("Size of the drawing", self.size)
        self.unit.currentIndexChanged.connect(self._size)
        lay.addLayout(form)

        # ---- where
        where = QtWidgets.QGroupBox("Place on")
        g = QtWidgets.QGridLayout(where)
        self.on_plan = QtWidgets.QRadioButton("Plan of the stories ticked")
        self.on_xz = QtWidgets.QRadioButton(f"Elevation X-Z at Y = ")
        self.on_yz = QtWidgets.QRadioButton(f"Elevation Y-Z at X = ")
        self.stories = QtWidgets.QListWidget()
        names = [s.name for s in model.stories_bottom_up()]
        for s in reversed(names):
            it = QtWidgets.QListWidgetItem(s)
            it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.Checked if s == story else QtCore.Qt.Unchecked)
            self.stories.addItem(it)
        self.stories.setMaximumHeight(120)
        self.y_at = QtWidgets.QLineEdit(f"{ordinate * k:g}" if view == "xz" else "0")
        self.x_at = QtWidgets.QLineEdit(f"{ordinate * k:g}" if view == "yz" else "0")
        for w in (self.y_at, self.x_at):
            w.setMaximumWidth(90)
        g.addWidget(self.on_plan, 0, 0, 1, 3)
        g.addWidget(self.stories, 1, 0, 1, 3)
        g.addWidget(self.on_xz, 2, 0)
        g.addWidget(self.y_at, 2, 1)
        g.addWidget(QtWidgets.QLabel(unit), 2, 2)
        g.addWidget(self.on_yz, 3, 0)
        g.addWidget(self.x_at, 3, 1)
        g.addWidget(QtWidgets.QLabel(unit), 3, 2)
        # (or a grid line chosen by its name: its coordinate comes in)
        self.grid_xz = grid_line_box(model, "xz", k)
        self.grid_yz = grid_line_box(model, "yz", k)
        g.addWidget(self.grid_xz, 2, 3)
        g.addWidget(self.grid_yz, 3, 3)
        self.grid_xz.activated.connect(lambda _i: self._grid_picked("xz"))
        self.grid_yz.activated.connect(lambda _i: self._grid_picked("yz"))
        for box_, field, vw in ((self.grid_xz, self.y_at, "xz"), (self.grid_yz, self.x_at, "yz")):
            box_.setVisible(box_.count() > 1)
            field.textEdited.connect(lambda _t, b=box_: b.setCurrentIndex(0))
            if view == vw:  # (the elevation of the window: its grid line shown)
                select_grid(box_, field.text(), k)
        g.setColumnStretch(2, 1)
        {"plan": self.on_plan, "xz": self.on_xz, "yz": self.on_yz}.get(view, self.on_plan).setChecked(True)
        if not names:  # (no stories: a plan at a level)
            self.stories.hide()
            self.on_plan.setText("Plan at the level of the window")
        # what belongs to a choice not made is greyed: only the one ticked can be filled in
        for r in (self.on_plan, self.on_xz, self.on_yz):
            r.toggled.connect(lambda _on: self._where_enabled())
        self._where_enabled()
        lay.addWidget(where)

        # ---- position
        # (three ways only: by the points picked - the usual way -, where a drawing imported before
        # is - the other plans of the project -, or the drawing's own coordinates - a drawing
        # drawn in the coordinates of the model)
        pos = QtWidgets.QGroupBox("Position")
        v = QtWidgets.QVBoxLayout(pos)
        self.pos_pick = QtWidgets.QRadioButton("By points: picked on the drawing (right), then clicked in the model")
        self.pos_pick.setToolTip("Point 1 is offered at first (the dashed mark on the drawing): click a point to move "
                                 "it, a second to turn the drawing by; after OK click where they are in the model (Esc "
                                 "there: left where it is).")
        self.pos_own = QtWidgets.QRadioButton("The drawing's own coordinates (its 0, 0 at the model's 0, 0)")
        # the same place as a drawing placed before (the plans of one project are drawn in the
        # same coordinates: aligned once, the others go where it is)
        self.pos_same = QtWidgets.QRadioButton("The same place as")
        self.same_as = QtWidgets.QComboBox()
        kind = "pdf" if self.is_pdf else "dxf"
        for r in getattr(model, "references", {}).values():
            if cadref.kind_of(r) == kind:
                self.same_as.addItem(f"{r.name}  ({r.source_label()})", r.name)
        (self.pos_own if near_model and not self.is_pdf else self.pos_pick).setChecked(True)
        self.pos_own.setVisible(not self.is_pdf)  # (a sheet has no coordinates of the building)
        # (by points, the clicks in the model follow OK - Esc there leaves it where it is; scripts and
        # tests can turn that off: not a choice on the form)
        self.align = QtWidgets.QCheckBox("Put it in place in the model", self)
        self.align.setChecked(True)
        self.align.hide()
        same_row = QtWidgets.QHBoxLayout()
        same_row.addWidget(self.pos_same)
        same_row.addWidget(self.same_as, 1)
        v.addWidget(self.pos_pick)
        v.addLayout(same_row)
        v.addWidget(self.pos_own)
        for w in (self.pos_same, self.same_as):
            w.setVisible(self.same_as.count() > 0)
        self.pos_pick.toggled.connect(lambda on: on and self._click_mode("pick"))
        for r in (self.pos_pick, self.pos_own, self.pos_same):
            r.toggled.connect(lambda _on: self._position_enabled())
        self._position_enabled()
        lay.addWidget(pos)

        # ---- how it is kept
        keep = QtWidgets.QGroupBox("Keep the drawing")
        v = QtWidgets.QVBoxLayout(keep)
        self.link = QtWidgets.QCheckBox("Linked: read from the file (Reload brings in its changes)")
        self.embed = QtWidgets.QCheckBox("Embedded: a copy inside the model file (the model can be sent alone)")
        self.link.setChecked(True)
        v.addWidget(self.link)
        v.addWidget(self.embed)
        lay.addWidget(keep)

        box = QtWidgets.QGroupBox("Layers shown")
        self._layer_box = QtWidgets.QVBoxLayout(box)
        self.layers = LayerList(dwg, dwg.layers_off)
        self.layers.list.setMaximumHeight(140)
        self.layers.changed.connect(self._layers_changed)
        self._layer_box.addWidget(self.layers)
        # lines read as hatch patterns (evenly spaced parallel lines): off at first - stair treads,
        # louvres, a grid of tiles can be read so; the person sees how many and can show them
        self.c_hatch = QtWidgets.QCheckBox()
        self.c_hatch.setToolTip("Evenly spaced parallel lines (a hatch pattern as plotted) are put on layers of "
                                "their own, off at first.  Stair treads or louvres can be read so: untick to show "
                                "them - they are drawn in orange in the picture to be checked.")
        self.c_hatch.toggled.connect(self._hatch_toggled)
        self._layer_box.addWidget(self.c_hatch)
        self._hatch_offer(dwg)
        lay.addWidget(box)

        self.buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        col.addWidget(self.buttons)
        self._scroll.setMinimumWidth(self._left.sizeHint().width() + self._scroll.verticalScrollBar().sizeHint().width())
        for b in self.buttons.buttons():  # (Enter in the length box sets the length, not OK)
            b.setAutoDefault(False)
        self.preview.set_drawing(dwg, self.layers.off(), self.metres_per_unit())
        self._size()
        self._click_mode("pick" if self.pos_pick.isChecked() else "measure")
        screen = self.screen().availableGeometry() if self.screen() is not None else QtCore.QRect(0, 0, 1280, 800)
        self.resize(min(1180, screen.width() - 40), min(720, screen.height() - 70))  # (also on a small screen)

    # ---- the size of the drawing
    def metres_per_unit(self) -> float:
        """Metres of the building per unit of the file, as the form is set now."""
        if self.is_pdf:
            try:
                return 0.001 * self.plot_scale()
            except ValueError:
                return 0.001
        return UNIT_TO_M.get(self.unit.currentData(), 1.0) * self._extra

    def _measured(self, length: float):
        m = length * self.metres_per_unit()
        self._last = float(length)
        self.measure_text.setText(f"Measured: {m * self._to_shown():,.4g} {self._shown_unit}   -   its real length "
                                  "(and unit):")
        for w in (self.real, self.real_unit, self.b_set):
            w.setEnabled(True)
        self.real.setFocus()

    def _to_shown(self) -> float:
        """Metres -> the length unit the model shows."""
        return self._k / UNIT_TO_M.get(self.model.units.length, 1.0)

    def _calibrate(self):
        """The length measured on the picture is really what was typed: the scale follows."""
        length = self.preview.measured_length()
        try:
            # (metres: the length typed in the unit chosen beside it)
            real = parse_number(self.real.text()) * UNIT_TO_M.get(self.real_unit.currentData(), 1.0)
            if not (real > 0 and length and length > 0):
                raise ValueError
        except ValueError:
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), "Drag along a dimension of the drawing (or click "
                                          "its two ends), then type its real length as a positive number.")
            return
        ratio = real / (length * self.metres_per_unit())
        if self.is_pdf:
            self.plot.setText(f"{float(f'{self.plot_scale() * ratio:.6g}'):g}")
            self.plot_note.setText("(set by the measured length)")
        else:
            # the drawing unit it means: one of the units when it is one (within 0.5 %), else the
            # nearest with the rest as an extra scale
            u, extra = unit_for(real / length)
            self.unit.blockSignals(True)
            self.unit.setCurrentIndex(UNIT_NAMES.index(u))
            self.unit.blockSignals(False)
            self._extra = extra
            self.unit_note.setText("(set by the measured length)" if abs(extra - 1.0) < 1e-12 else
                                   "(the nearest unit; set by the measured length)")
        self._size()
        self._measured(length)
        self.real.clear()

    def _hatch_offer(self, dwg: Drawing):
        hl = [n for n in (getattr(dwg, "hatch_layers", None) or []) if n in dwg.layers]
        counts = dwg.layer_counts()
        n = sum(counts.get(x, 0) for x in hl)
        self._hatch = hl
        self.c_hatch.blockSignals(True)
        self.c_hatch.setChecked(all(x in self.layers.off() for x in hl))
        self.c_hatch.blockSignals(False)
        self.c_hatch.setText(f"Hide the {n:,} line{'s' if n != 1 else ''} read as hatch patterns "
                             f"({', '.join(hl)})" if hl else "")
        self.c_hatch.setVisible(bool(hl))
        self.preview.set_highlight(hl)

    def _hatch_toggled(self, hide: bool):
        off = set(self.layers.off())
        off = (off | set(self._hatch)) if hide else (off - set(self._hatch))
        self.layers.set_off(off)
        self._layers_changed()

    def _layers_changed(self):
        self.preview.set_layers_off(self.layers.off())
        hl = getattr(self, "_hatch", [])
        if hl:
            self.c_hatch.blockSignals(True)
            self.c_hatch.setChecked(all(x in self.layers.off() for x in hl))
            self.c_hatch.blockSignals(False)

    def _offer_scale(self, remembered: Optional[float] = None):
        """The plot scale offered: what the page states, else the last one used, else 100."""
        told = self.dwg.plot_scale
        self.plot.setText(f"{(told or remembered or 100.0):g}")
        self.plot_note.setText(scales_note(self.dwg) or ("(from the file)" if told else
                               "(the file does not say: read a dimension on the picture and measure it)"))

    def plot_scale(self) -> float:
        text = self.plot.text().strip()
        if ":" in text:  # ("1:100" typed whole)
            text = text.split(":")[-1]
        v = parse_number(text)
        if not (v > 0 and v < 1.0e9):
            raise ValueError
        return v

    def _size(self, *_):
        self.preview.set_metres_per_unit(self.metres_per_unit())
        # (the coordinates written at the mouse: the drawing's own, in its unit)
        self.preview.coord_unit = "mm on the sheet" if self.is_pdf else (self.unit.currentData() or "")
        self.preview.update()
        if not self.is_pdf:
            text = size_text(self.dwg, self.unit.currentData(), self._extra)
            if abs(self._extra - 1.0) > 1e-9:
                text += f"   (scaled x {self._extra:.5g} by the measured length)"
            self.size.setText(text)
            return
        try:
            self.size.setText(real_size_text(self.dwg, self.plot_scale()))
        except ValueError:
            self.size.setText("-")

    def _page_changed(self, number: int):
        """Another page of the PDF: read it, and show its lines, sheet and layers."""
        if self._read_page is None or number == self.dwg.page:
            return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            dwg = self._read_page(int(number))
            why = ""
        except DxfError as exc:
            dwg, why = None, str(exc)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        if dwg is None:
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), why)
            self.page.blockSignals(True)
            self.page.setValue(int(self.dwg.page))
            self.page.blockSignals(False)
            return
        typed = self.plot.text()
        self.dwg = dwg
        self.info.setText(drawing_text(dwg))
        self.sheet.setText(sheet_text(dwg))
        if dwg.plot_scale:
            self._offer_scale()
        else:
            self.plot.setText(typed)
            self.plot_note.setText("(the file does not say: read a dimension on the picture and measure it)")
        old = self.layers
        self.layers = LayerList(dwg, dwg.layers_off)
        self.layers.list.setMaximumHeight(140)
        self.layers.changed.connect(self._layers_changed)
        self._layer_box.replaceWidget(old, self.layers)
        old.deleteLater()
        self.preview.set_drawing(dwg, self.layers.off(), self.metres_per_unit())
        self._hatch_offer(dwg)
        self.measure_text.setText("Check the size: click two points of the drawing whose distance you know")
        for w in (self.real, self.real_unit, self.b_set):
            w.setEnabled(False)
        self._size()

    def accept(self):
        try:
            self.values()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), str(exc))
            return
        super().accept()

    def values(self) -> dict:
        view = "plan" if self.on_plan.isChecked() else "xz" if self.on_xz.isChecked() else "yz"
        stories = [self.stories.item(i).text() for i in range(self.stories.count())
                   if self.stories.item(i).checkState() == QtCore.Qt.Checked][::-1]
        level = 0.0
        if view == "plan":
            if self.stories.count() and not stories:
                raise ValueError("Tick the story (or stories) whose plan shows the drawing.")
        else:
            try:
                level = parse_number((self.y_at if view == "xz" else self.x_at).text()) / self._k
            except ValueError:
                raise ValueError("The position of the elevation is not a number.") from None
        if not (self.link.isChecked() or self.embed.isChecked()):
            raise ValueError("Tick Linked, Embedded, or both.")
        if not len(self.dwg.seg):
            raise ValueError("The drawing has no lines to show.")
        scale = float(self._extra)
        if self.is_pdf:
            try:
                scale = self.plot_scale()
            except ValueError:
                raise ValueError("The plot scale is not a positive number (100 for a sheet plotted 1:100).") from None
        same = self.same_as.currentData() if (self.pos_same.isChecked() and self.same_as.count() > 0) else None
        pick = [tuple(map(float, q)) for q in self.preview.places()] if self.pos_pick.isChecked() else None
        return {"view": view, "stories": stories, "level": level,
                "unit": "mm" if self.is_pdf else self.unit.currentData(), "scale": scale, "page": int(self.dwg.page),
                "own": self.pos_own.isChecked(), "link": self.link.isChecked(),
                # (put in place by clicks in the model: by points only)
                "align": self.align.isChecked() and self.pos_pick.isChecked(),
                "embed": self.embed.isChecked(), "layers_off": self.layers.off(), "same_as": same, "pick": pick}

    def _click_mode(self, mode: str):
        """What a click in the picture does: "measure" | "pick" (the points to place it by)
        | "none" (Esc ended the command)."""
        if self.preview.mode() != mode:
            self.preview.set_mode(mode)
        self._mode_grp.setExclusive(False)  # (so that neither can be ticked: no command)
        self.b_measure.setChecked(mode == "measure")
        self.b_pickpts.setChecked(mode == "pick")
        self._mode_grp.setExclusive(True)
        if mode == "pick" and not self.pos_pick.isChecked():
            self.pos_pick.setChecked(True)
        self._places_changed()

    def _where_enabled(self):
        """Greyed: the stories unless a plan, the place of an elevation unless that elevation."""
        self.stories.setEnabled(self.on_plan.isChecked())
        for radio, field, box_ in ((self.on_xz, self.y_at, self.grid_xz), (self.on_yz, self.x_at, self.grid_yz)):
            field.setEnabled(radio.isChecked())
            box_.setEnabled(radio.isChecked())

    def _position_enabled(self):
        """Greyed: the drawing to take the place of unless The same place as; the points
        picked (and their buttons) unless By points."""
        self.same_as.setEnabled(self.pos_same.isChecked())
        by_points = self.pos_pick.isChecked()
        self.b_pickpts.setEnabled(by_points)
        self.preview.show_places = by_points
        self.preview.update()
        self.b_clear.setEnabled(by_points and bool(self.preview.picked_places()))
        if not by_points and self.preview.mode() == "pick":
            self._click_mode("measure")
        if hasattr(self, "places_text"):
            self._places_changed()

    def _snap_kind(self, kind: str, on: bool):
        if on:
            self.preview.snap_kinds.add(kind)
        else:
            self.preview.snap_kinds.discard(kind)

    def keyPressEvent(self, ev):
        """Esc ends what is being done in the picture (a length half measured, then the
        command) - it never closes the form (Cancel does)."""
        if ev.key() == QtCore.Qt.Key_Escape:
            self.preview.escape()
            ev.accept()
            return
        super().keyPressEvent(ev)

    def _places_changed(self):
        n = len(self.preview.picked_places())
        self.b_clear.setEnabled(n > 0 and self.pos_pick.isChecked())
        if not self.pos_pick.isChecked():
            self.places_text.setText("")
            return
        offered = bool(self.preview.places())
        self.places_text.setText(
            ("point 1 is offered (dashed): click a point of the drawing (a grid crossing) to move it there"
             if offered else "click a point of the drawing (a grid crossing)") if n == 0 else
            "point 1 picked - a second one turns it to the model (or OK: moved only)" if n == 1 else
            "points 1 and 2 picked - OK, then click where they are in the model")
        # (where they are in the drawing's own coordinates)
        pts = self.preview.places()
        if pts:
            nb = self.preview._number
            self.places_text.setText(self.places_text.text() + "   [" + "; ".join(
                f"{k}: {nb(q[0])}, {nb(q[1])}" for k, q in enumerate(pts, 1)) + "]")

    def _grid_picked(self, view: str):
        box_, field, radio = (self.grid_xz, self.y_at, self.on_xz) if view == "xz" else \
            (self.grid_yz, self.x_at, self.on_yz)
        v = box_.currentData()
        if v is not None:
            field.setText(f"{v * self._k:g}")
            radio.setChecked(True)


class PlaceByStoryDialog(QtWidgets.QDialog):
    """References > Place by Story: a drawing (a DXF file, a page of a PDF) for each story -
    or for each grid line, as elevations - in one form: the files matched to the rows by
    their names (and the titles of the pages), checked by hand; placed together (one undo
    step), in the same place - the first aligned, the others with it."""

    MODES = (("plan", "Plans of the stories"), ("xz", "Elevations X-Z at the grid lines along X"),
             ("yz", "Elevations Y-Z at the grid lines along Y"))

    def __init__(self, window, files: Sequence[str] = (), mode: str = "plan", parent=None):
        super().__init__(parent or window)
        self.setWindowTitle("Import by Story")
        self.window_, self.doc = window, window.doc
        self.files: List[str] = []
        self._dwg: Dict[tuple, object] = {}  # (file, page) -> Drawing | the reason it cannot be read
        k, self._unit_label = _du(self.doc.model)
        self._k = k
        lay = QtWidgets.QVBoxLayout(self)
        top = QtWidgets.QHBoxLayout()
        self.mode = QtWidgets.QComboBox()
        for key, label in self.MODES:
            self.mode.addItem(label, key)
        self.mode.setCurrentIndex([kk for kk, _ in self.MODES].index(mode if mode in ("plan", "xz", "yz") else "plan"))
        top.addWidget(QtWidgets.QLabel("Import"))
        top.addWidget(self.mode)
        top.addStretch(1)
        self.b_files = QtWidgets.QPushButton("Add Files...")
        self.b_guess = QtWidgets.QPushButton("Match by Name")
        self.b_pages = QtWidgets.QPushButton("Pages in Order")
        self.b_guess.setToolTip("Each row gets the file whose name says its story / grid line (\"L02\", \"2F\", "
                                "\"Story2\", \"ELEV-A\") - or the page of a PDF whose title says it")
        self.b_pages.setToolTip("The pages of the first PDF of several pages, one a row: page 1 to the lowest story "
                                "(the first grid line), and so on")
        for b in (self.b_files, self.b_guess, self.b_pages):
            top.addWidget(b)
        lay.addLayout(top)
        self.table = QtWidgets.QTableWidget(0, 5)
        self.table.verticalHeader().hide()
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        self.table.horizontalHeader().setStretchLastSection(True)
        lay.addWidget(self.table, 1)
        # ---- for them all
        form = QtWidgets.QFormLayout()
        self.default_scale = QtWidgets.QLineEdit("100")
        self.default_scale.setMaximumWidth(80)
        form.addRow("Plot scale of a page that states none  1 :", self.default_scale)
        keep = QtWidgets.QHBoxLayout()
        self.link = QtWidgets.QCheckBox("Linked")
        self.link.setChecked(True)
        self.embed = QtWidgets.QCheckBox("Embedded")
        keep.addWidget(self.link)
        keep.addWidget(self.embed)
        keep.addStretch(1)
        form.addRow("Keep the drawings", keep)
        lay.addLayout(form)
        pos = QtWidgets.QGroupBox("Position (the drawings of one project are drawn in the same coordinates)")
        v = QtWidgets.QVBoxLayout(pos)
        self.pos_align = QtWidgets.QRadioButton("Align the first (2 points) - the others go with it")
        self.pos_own = QtWidgets.QRadioButton("The drawings' own coordinates (their 0, 0 at the model's 0, 0)")
        self.pos_same = QtWidgets.QRadioButton("The same place as")
        self.same_as = QtWidgets.QComboBox()
        for r in cadref.references_of(self.doc.model).values():
            self.same_as.addItem(f"{r.name}  ({r.source_label()})", r.name)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.pos_same)
        row.addWidget(self.same_as, 1)
        v.addWidget(self.pos_align)
        v.addWidget(self.pos_own)
        v.addLayout(row)
        for w in (self.pos_same, self.same_as):
            w.setEnabled(self.same_as.count() > 0)
        self.same_as.activated.connect(lambda _i: self.pos_same.setChecked(True))
        self.pos_align.setChecked(True)
        lay.addWidget(pos)
        self.note = QtWidgets.QLabel()
        self.note.setWordWrap(True)
        lay.addWidget(self.note)
        self.buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        self.buttons.button(QtWidgets.QDialogButtonBox.Ok).setText("Import")
        self.buttons.accepted.connect(self._accept)
        self.buttons.rejected.connect(self.reject)
        for b in self.buttons.buttons():
            b.setAutoDefault(False)
        lay.addWidget(self.buttons)
        self.b_files.clicked.connect(self._add_files)
        self.b_guess.clicked.connect(self.match_by_name)
        self.b_pages.clicked.connect(self.pages_in_order)
        self.mode.currentIndexChanged.connect(lambda _i: self._fill_rows())
        self._fill_rows()
        if files:
            self.add_files(files)
            self.match_by_name()
        screen = self.screen().availableGeometry() if self.screen() is not None else QtCore.QRect(0, 0, 1280, 800)
        self.resize(min(980, screen.width() - 40), min(680, screen.height() - 70))

    # ---- the rows: stories or grid lines
    def kind(self) -> str:
        return self.mode.currentData()

    def rows(self) -> List[Tuple[str, str, float]]:
        m = self.doc.model
        return cadref.story_rows(m) if self.kind() == "plan" else cadref.grid_rows(m, self.kind())

    def _fill_rows(self):
        rows = self.rows()
        self.table.setRowCount(0)
        self.table.setHorizontalHeaderLabels(["Use", "Story" if self.kind() == "plan" else "Grid line", "File",
                                              "Page", "Drawing"])
        for r, (key, name, v) in enumerate(rows):
            self.table.insertRow(r)
            use = QtWidgets.QTableWidgetItem()
            use.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled)
            use.setCheckState(QtCore.Qt.Unchecked)
            self.table.setItem(r, 0, use)
            label = name if self.kind() == "plan" else \
                f"{name}   ({'Y' if self.kind() == 'xz' else 'X'} = {v * self._k:g} {self._unit_label})"
            it = QtWidgets.QTableWidgetItem(label)
            it.setData(QtCore.Qt.UserRole, key)
            it.setFlags(QtCore.Qt.ItemIsEnabled)
            self.table.setItem(r, 1, it)
            box = QtWidgets.QComboBox()
            box.addItem("(none)", "")
            for f in self.files:
                box.addItem(os.path.basename(f), f)
            box.currentIndexChanged.connect(lambda _i, row=r: self._file_changed(row))
            self.table.setCellWidget(r, 2, box)
            page = QtWidgets.QSpinBox()
            page.setRange(1, 1)
            page.setKeyboardTracking(False)
            page.valueChanged.connect(lambda _v, row=r: self._status(row))
            self.table.setCellWidget(r, 3, page)
            self.table.setItem(r, 4, QtWidgets.QTableWidgetItem(""))
        self.table.resizeColumnsToContents()
        self.table.setColumnWidth(2, max(self.table.columnWidth(2), 220))
        self.note.setText("" if rows else ("The model has no stories." if self.kind() == "plan" else
                                           "The model has no grid lines in that direction."))

    def _box(self, r: int) -> QtWidgets.QComboBox:
        return self.table.cellWidget(r, 2)

    def _page(self, r: int) -> QtWidgets.QSpinBox:
        return self.table.cellWidget(r, 3)

    def set_row(self, key: str, path: str, page: int = 1):
        """Row ``key`` (a story, a grid line) gets file ``path`` (and page) and is ticked."""
        for r in range(self.table.rowCount()):
            if self.table.item(r, 1).data(QtCore.Qt.UserRole) == key:
                box = self._box(r)
                i = box.findData(path)
                if i < 0:
                    self.add_files([path])
                    i = box.findData(path)
                box.setCurrentIndex(i)
                self._page(r).setValue(int(page))
                self.table.item(r, 0).setCheckState(QtCore.Qt.Checked)
                self._status(r)
                return

    # ---- the files
    def _add_files(self):
        start = os.path.dirname(self.files[-1]) if self.files else ""
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Drawings for the stories", start, FILE_FILTER)
        if paths:
            self.add_files(paths)
            self.match_by_name()

    def add_files(self, paths: Sequence[str]):
        for p in paths:
            p = os.path.normpath(p)
            if p not in self.files and p.lower().endswith((".dxf", ".pdf")):
                self.files.append(p)
                for r in range(self.table.rowCount()):
                    self._box(r).addItem(os.path.basename(p), p)

    def _drawing(self, path: str, page: int = 1):
        key = (path, int(page))
        if key not in self._dwg:
            try:
                self._dwg[key] = cadref.read_drawing(path, page)
            except DxfError as exc:
                self._dwg[key] = str(exc)
        return self._dwg[key]

    def _pages_of(self, path: str) -> int:
        d = self._drawing(path, 1)
        return int(getattr(d, "pages", 1)) if not isinstance(d, str) else 1

    def _file_changed(self, r: int):
        path = self._box(r).currentData()
        page = self._page(r)
        page.blockSignals(True)
        page.setRange(1, self._pages_of(path) if path else 1)
        page.blockSignals(False)
        if path:
            self.table.item(r, 0).setCheckState(QtCore.Qt.Checked)
        self._status(r)

    def _status(self, r: int):
        path = self._box(r).currentData()
        it = self.table.item(r, 4)
        if not path:
            it.setText("")
            return
        d = self._drawing(path, self._page(r).value())
        if isinstance(d, str):
            it.setText(f"cannot be read: {d}")
            return
        if d.source == "pdf":
            it.setText(f"sheet {d.sheet[0]:.0f} x {d.sheet[1]:.0f} mm, "
                       + (f"1:{d.plot_scale:g} as the page states" if d.plot_scale else "the page states no scale")
                       + (f" ({scales_note(d).strip('()').split(' - ')[0]})" if scales_note(d) else ""))
        else:
            it.setText(size_text(d, d.guess_unit(), 1.0) + ("" if d.unit else "  (unit guessed)"))

    def match_by_name(self):
        """Each row the file (or PDF page) whose name says it (cadref.guess_rows)."""
        rows = [(key, name) for key, name, _v in self.rows()]
        texts = {}
        for f in self.files:  # the titles of the pages of a PDF of several pages
            if f.lower().endswith(".pdf") and self._pages_of(f) > 1:
                for pg in range(1, min(self._pages_of(f), 120) + 1):
                    d = self._drawing(f, pg)
                    if not isinstance(d, str):
                        texts[(f, pg)] = " ".join(t[4] for t in d.texts)
        got = cadref.guess_rows(rows, self.files, "plan" if self.kind() == "plan" else "grid", texts)
        for key, (path, page) in got.items():
            self.set_row(key, path, page)
        n = len(got)
        self.note.setText(f"{n} row{'s' if n != 1 else ''} matched by name - check them, choose the others by hand"
                          if self.files else "Add the files of the drawings first")

    def pages_in_order(self):
        """The pages of the first PDF of several pages, one a row from the bottom (stories) /
        in order (grid lines)."""
        pdf = next((f for f in self.files if f.lower().endswith(".pdf") and self._pages_of(f) > 1), None)
        if pdf is None:
            self.note.setText("No PDF of several pages among the files")
            return
        order = list(range(self.table.rowCount()))
        if self.kind() == "plan":
            order.reverse()  # (the rows are from the top)
        for n, r in enumerate(order[:self._pages_of(pdf)], 1):
            self.set_row(self.table.item(r, 1).data(QtCore.Qt.UserRole), pdf, n)
        self.note.setText(f"Pages 1 to {min(len(order), self._pages_of(pdf))} of {os.path.basename(pdf)} given in "
                          "order - check them")

    # ---- what is placed
    def choices(self) -> List[dict]:
        """[{key, name, level, path, page, drawing}] of the rows ticked with a file."""
        out = []
        for r, (key, name, v) in enumerate(self.rows()):
            if self.table.item(r, 0).checkState() != QtCore.Qt.Checked:
                continue
            path = self._box(r).currentData()
            if not path:
                continue
            out.append({"key": key, "name": name, "level": v, "path": path, "page": self._page(r).value(),
                        "drawing": self._drawing(path, self._page(r).value())})
        return out

    def specs(self) -> Tuple[List[dict], str, Optional[str]]:
        """(the references to place - cadref.add_references -, the position: "align" | "own" |
        "same", the reference whose place is taken).  ValueError: what is wrong (said)."""
        chosen = self.choices()
        if not chosen:
            raise ValueError("Tick a row and choose its file.")
        bad = [c for c in chosen if isinstance(c["drawing"], str)]
        if bad:
            raise ValueError(f"{os.path.basename(bad[0]['path'])} (page {bad[0]['page']}): {bad[0]['drawing']}")
        if not (self.link.isChecked() or self.embed.isChecked()):
            raise ValueError("Tick Linked, Embedded, or both.")
        kinds = {c["drawing"].source for c in chosen}
        how = "align" if self.pos_align.isChecked() else "own" if self.pos_own.isChecked() else "same"
        same = self.same_as.currentData() if how == "same" else None
        if how != "own" and len(kinds) > 1:
            raise ValueError("DXF drawings and PDF sheets have no place in common: place them in two goes "
                             "(or with their own coordinates).")
        if how == "own" and "pdf" in kinds:
            raise ValueError("A PDF sheet has no coordinates of the building: align it, or put it in the same "
                             "place as another sheet.")
        if how == "same":
            src = self.doc.model.references.get(same or "")
            if src is None:
                raise ValueError("Choose the reference whose place they take.")
            if cadref.kind_of(src) not in kinds:
                raise ValueError(f"{same} is a {'PDF sheet' if cadref.kind_of(src) == 'pdf' else 'DXF drawing'}: "
                                 "the drawings chosen are not")
        try:
            default = parse_number(self.default_scale.text().split(":")[-1])
            if not default > 0:
                raise ValueError
        except ValueError:
            raise ValueError("The plot scale of a page that states none is not a positive number.") from None
        view = self.kind()
        out = []
        for c in chosen:
            d = c["drawing"]
            sp = {"path": c["path"], "page": c["page"], "view": view, "embed": self.embed.isChecked(),
                  "link": self.link.isChecked()}
            if view == "plan":
                sp["stories"] = [c["key"]]
            else:
                sp["level"] = c["level"]
            if d.source == "pdf":
                sp["scale"] = float(d.plot_scale or default)
            else:
                sp["unit"] = d.guess_unit()
            out.append(sp)
        return out, how, same

    def _accept(self):
        try:
            self.specs()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), str(exc))
            return
        self.accept()


class AdjustReferenceDialog(QtWidgets.QDialog):
    """References > Adjust: a panel that stays open while the work goes on - the reference
    chosen nudged by a step with the arrows (the keys too), turned by a step or to an angle,
    moved by a distance typed, resized; the mouse tools a click away.

    Apart from the model: while it is open the model is locked and faded (nothing of it is
    selected or changed; a click on a drawing chooses the one adjusted, drawn in full
    colour), and Undo / Redo take back what was done to the drawings - a history of their
    own, which Undo of the model never touches."""

    def __init__(self, window, name: Optional[str] = None):
        super().__init__(window)
        self.setWindowTitle("Adjust Reference")
        self.setModal(False)
        self.setWindowFlag(QtCore.Qt.Tool, True)
        self.window_, self.doc = window, window.doc
        m = self.doc.model
        self._k, self._lu = _du(m)
        lay = QtWidgets.QVBoxLayout(self)
        self.banner = QtWidgets.QLabel("The model is locked while this is open: only the drawings move. Undo / "
                                       "Redo (Ctrl+Z / Ctrl+Y) take back what was done to them, not to the model.")
        self.banner.setWordWrap(True)
        self.banner.setStyleSheet("QLabel { background: #fff1e0; color: #6b3a00; border: 1px solid #f0b060; "
                                  "padding: 4px; }")
        lay.addWidget(self.banner)
        top = QtWidgets.QHBoxLayout()
        self.ref = QtWidgets.QComboBox()
        top.addWidget(QtWidgets.QLabel("Reference"))
        top.addWidget(self.ref, 1)
        lay.addLayout(top)
        self.info = QtWidgets.QLabel()
        self.info.setWordWrap(True)
        lay.addWidget(self.info)
        self.c_pin = QtWidgets.QCheckBox("Pinned in place (untick to adjust it)")
        lay.addWidget(self.c_pin)
        # ---- move
        mv = QtWidgets.QGroupBox("Move")
        g = QtWidgets.QGridLayout(mv)
        # (a step of 100 mm in the unit the model shows)
        self.step = QtWidgets.QLineEdit(f"{0.1 * _metres_to_shown(m):g}")
        self.step.setMaximumWidth(70)
        g.addWidget(QtWidgets.QLabel("Step"), 0, 0)
        g.addWidget(self.step, 0, 1)
        g.addWidget(QtWidgets.QLabel(self._lu), 0, 2)
        self.b_left, self.b_right, self.b_up, self.b_down = (QtWidgets.QToolButton() for _ in range(4))
        for b, t, tip in ((self.b_left, "\u2190", "Left by the step (the Left key)"),
                          (self.b_right, "\u2192", "Right by the step (the Right key)"),
                          (self.b_up, "\u2191", "Up by the step (the Up key)"),
                          (self.b_down, "\u2193", "Down by the step (the Down key)")):
            b.setText(t)
            b.setToolTip(tip + "  - with Shift: ten steps")
            b.setMinimumWidth(34)
        g.addWidget(self.b_up, 0, 4)
        g.addWidget(self.b_left, 1, 3)
        g.addWidget(self.b_right, 1, 5)
        g.addWidget(self.b_down, 2, 4)
        self.du, self.dv = QtWidgets.QLineEdit("0"), QtWidgets.QLineEdit("0")
        for w in (self.du, self.dv):
            w.setMaximumWidth(70)
        self.lab_u, self.lab_v = QtWidgets.QLabel("dX"), QtWidgets.QLabel("dY")
        self.b_move = QtWidgets.QPushButton("Move by")
        row = QtWidgets.QHBoxLayout()
        for w in (self.lab_u, self.du, self.lab_v, self.dv, QtWidgets.QLabel(self._lu), self.b_move):
            row.addWidget(w)
        row.addStretch(1)
        g.addLayout(row, 3, 0, 1, 6)
        lay.addWidget(mv)
        # ---- turn
        rt = QtWidgets.QGroupBox("Rotate (about the middle of the drawing)")
        g = QtWidgets.QGridLayout(rt)
        self.astep = QtWidgets.QLineEdit("1")
        self.astep.setMaximumWidth(60)
        self.b_ccw, self.b_cw = QtWidgets.QToolButton(), QtWidgets.QToolButton()
        self.b_ccw.setText("\u27f2 +")
        self.b_cw.setText("\u27f3 \u2212")
        self.b_ccw.setToolTip("Counter-clockwise by the step (Page Up)")
        self.b_cw.setToolTip("Clockwise by the step (Page Down)")
        self.angle = QtWidgets.QLineEdit()
        self.angle.setMaximumWidth(70)
        self.b_angle = QtWidgets.QPushButton("Set angle")
        g.addWidget(QtWidgets.QLabel("Step"), 0, 0)
        g.addWidget(self.astep, 0, 1)
        g.addWidget(QtWidgets.QLabel("\u00b0"), 0, 2)
        g.addWidget(self.b_ccw, 0, 3)
        g.addWidget(self.b_cw, 0, 4)
        g.addWidget(QtWidgets.QLabel("Angle"), 1, 0)
        g.addWidget(self.angle, 1, 1)
        g.addWidget(QtWidgets.QLabel("\u00b0"), 1, 2)
        g.addWidget(self.b_angle, 1, 3, 1, 2)
        g.setColumnStretch(5, 1)
        lay.addWidget(rt)
        # ---- size
        sc = QtWidgets.QGroupBox("Resize (about the middle of the drawing)")
        h = QtWidgets.QHBoxLayout(sc)
        self.factor = QtWidgets.QLineEdit("1")
        self.factor.setMaximumWidth(70)
        self.b_scale = QtWidgets.QPushButton("Resize x")
        h.addWidget(self.b_scale)
        h.addWidget(self.factor)
        h.addStretch(1)
        lay.addWidget(sc)
        # ---- with the mouse, in the window
        ms = QtWidgets.QGroupBox("With the mouse in the window")
        h = QtWidgets.QHBoxLayout(ms)
        self.tools = {}
        for key, text in (("ref_move", "Move"), ("ref_rotate", "Rotate"), ("ref_align", "Align (2 Points)"),
                          ("ref_scale", "Scale by Length")):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(lambda _=False, k=key: self._tool(k))
            h.addWidget(b)
            self.tools[key] = b
        lay.addWidget(ms)
        self.note = QtWidgets.QLabel()
        self.note.setWordWrap(True)
        lay.addWidget(self.note)
        h = QtWidgets.QHBoxLayout()
        self.b_undo = QtWidgets.QPushButton("Undo")
        self.b_redo = QtWidgets.QPushButton("Redo")
        self.b_undo.setToolTip("Take back the last change of a drawing (Ctrl+Z) - the model is not touched")
        self.b_redo.setToolTip("Do it again (Ctrl+Y)")
        h.addWidget(self.b_undo)
        h.addWidget(self.b_redo)
        h.addStretch(1)
        lay.addLayout(h)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        bb.rejected.connect(self.close)
        lay.addWidget(bb)
        for b in self.findChildren(QtWidgets.QPushButton):
            b.setAutoDefault(False)
            b.setDefault(False)
        # ---- what does what
        self.b_left.clicked.connect(lambda: self.nudge(-1, 0))
        self.b_right.clicked.connect(lambda: self.nudge(1, 0))
        self.b_up.clicked.connect(lambda: self.nudge(0, 1))
        self.b_down.clicked.connect(lambda: self.nudge(0, -1))
        self.b_move.clicked.connect(self._move_by)
        self.b_ccw.clicked.connect(lambda: self.turn(1))
        self.b_cw.clicked.connect(lambda: self.turn(-1))
        self.b_angle.clicked.connect(self._set_angle)
        self.b_scale.clicked.connect(self._resize)
        self.c_pin.clicked.connect(self._pin)
        self.b_undo.clicked.connect(self.undo)
        self.b_redo.clicked.connect(self.redo)
        for seq, fn in (("Ctrl+Z", self.undo), ("Ctrl+Y", self.redo), ("Ctrl+Shift+Z", self.redo)):
            sc = QtGui.QShortcut(QtGui.QKeySequence(seq), self)
            sc.setContext(QtCore.Qt.WidgetWithChildrenShortcut)
            sc.activated.connect(fn)
        self.ref.currentIndexChanged.connect(lambda _i: (self.refresh(), self._focus()))
        self.doc.on_change(self._changed)
        self._locked = False
        self.fill(name)

    # ---- apart from the model while open
    def showEvent(self, ev):
        super().showEvent(ev)
        self._lock(True)

    def hideEvent(self, ev):
        self._lock(False)
        super().hideEvent(ev)

    def closeEvent(self, ev):
        self._lock(False)
        super().closeEvent(ev)

    def _lock(self, on: bool):
        on = bool(on)
        if on == self._locked:
            return
        self._locked = on
        w, st = self.window_, getattr(self.window_, "state", None)
        try:
            self.doc.reference_lock = "Adjust Reference" if on else None
            if st is not None:
                st.reference_chosen = self.choose if on else None
                st.reference_focus = self.current() if on else None
                if on:
                    st.clear_selection()
                st.set_tool("ref_adjust" if on else "select")
            if hasattr(w, "references_redraw"):
                w.references_redraw()
            for vp in getattr(getattr(w, "views", None), "viewports", []):
                vp.invalidate("references")
            if hasattr(w, "_sync_undo_names"):
                w._sync_undo_names()
            if st is not None:
                st.status.emit("Adjust Reference: the model is locked - only the drawings move" if on else
                               "Adjust Reference closed: the model can be edited")
        except RuntimeError:  # (the window is gone)
            pass
        self._sync_undo()

    def _focus(self):
        st = getattr(self.window_, "state", None)
        if self._locked and st is not None:
            st.reference_focus = self.current()
            if hasattr(self.window_, "references_redraw"):
                self.window_.references_redraw()

    def choose(self, name: str):
        """A click on a line of a drawing in the window: that one is adjusted."""
        i = self.ref.findData(name)
        if i >= 0:
            self.ref.setCurrentIndex(i)

    def undo(self) -> bool:
        ok = self.doc.undo_placement()
        self.note.setText(("Undone" if ok else "Nothing to undo of the drawings"))
        self._after_history()
        return ok

    def redo(self) -> bool:
        ok = self.doc.redo_placement()
        self.note.setText(("Redone" if ok else "Nothing to redo"))
        self._after_history()
        return ok

    def _after_history(self):
        if hasattr(self.window_, "references_redraw"):
            self.window_.references_redraw()
        self.refresh()

    def _sync_undo(self):
        u, r = self.doc.placement_undo_name(), self.doc.placement_redo_name()
        self.b_undo.setEnabled(bool(u))
        self.b_redo.setEnabled(bool(r))
        self.b_undo.setText(f"Undo {u}" if u else "Undo")
        self.b_redo.setText(f"Redo {r}" if r else "Redo")

    # ---- which reference
    def fill(self, name: Optional[str] = None):
        keep = name or self.current()
        self.ref.blockSignals(True)
        self.ref.clear()
        for r in cadref.references_of(self.doc.model).values():
            self.ref.addItem(f"{r.name}  ({r.source_label()})", r.name)
        i = self.ref.findData(keep) if keep else -1
        self.ref.setCurrentIndex(i if i >= 0 else 0)
        self.ref.blockSignals(False)
        self.refresh()

    def current(self) -> Optional[str]:
        return self.ref.currentData() if self.ref.count() else None

    def _r(self):
        return cadref.references_of(self.doc.model).get(self.current() or "")

    def _changed(self, what: str):
        try:
            if what == "replaced":  # (another model: this panel was for the last one)
                self.close()
                return
            if self.isVisible() and what in ("model", "references"):
                names = {self.ref.itemData(i) for i in range(self.ref.count())}
                if names != set(cadref.references_of(self.doc.model)):
                    self.fill()
                else:
                    self.refresh()
        except RuntimeError:  # (the panel is gone)
            pass

    def refresh(self):
        self._sync_undo()
        r = self._r()
        on = r is not None
        for w in self.findChildren(QtWidgets.QGroupBox):
            w.setEnabled(on and not r.pinned)
        self.c_pin.setEnabled(on)
        if not on:
            self.info.setText("No reference - References > Import Drawing")
            return
        u, v = {"plan": ("X", "Y"), "xz": ("X", "Z"), "yz": ("Y", "Z")}.get(r.view, ("X", "Y"))
        self.lab_u.setText("d" + u)
        self.lab_v.setText("d" + v)
        self.c_pin.blockSignals(True)
        self.c_pin.setChecked(bool(r.pinned))
        self.c_pin.blockSignals(False)
        where = "Plan: " + ", ".join(r.stories) if (r.view == "plan" and r.stories) else \
            f"{'Plan' if r.view == 'plan' else 'Elevation'} at {r.level * self._k:g} {self._lu}"
        base = r.to_plane((0.0, 0.0), self.doc.model.units.length)
        self.info.setText(f"{where}.  The drawing's 0, 0 is at {u} = {base[0] * self._k:,.4g}, {v} = "
                          f"{base[1] * self._k:,.4g} {self._lu}; turned {r.rotation:.4g}\u00b0; "
                          + (f"1:{r.scale:g}" if cadref.kind_of(r) == "pdf" else f"in {r.unit}, x {r.scale:.6g}"))
        self.angle.setText(f"{r.rotation:.6g}")

    def _centre(self):
        r = self._r()
        m = self.doc.model
        dwg, _ = cadref.drawing_of(r, m, getattr(self.doc, "path", None))
        box = cadref.outline(r, dwg, m.units.length) if dwg is not None else None
        if box is None:
            return tuple(r.origin)
        return (float(box[:, 0].mean()), float(box[:, 1].mean()))

    def _do(self, fn, said: str) -> bool:
        r = self._r()
        if r is None:
            return False
        if r.pinned:
            self.note.setText(f"{r.name} is pinned in place: untick Pinned to adjust it")
            return False
        try:
            fn()
        except (ModelError, ValueError) as exc:
            self.note.setText(exc.message if hasattr(exc, "message") else str(exc))
            return False
        self.note.setText(said)
        if hasattr(self.window_, "references_redraw"):
            self.window_.references_redraw()
        self.refresh()
        return True

    def _num(self, w: QtWidgets.QLineEdit) -> float:
        return parse_number(w.text())

    # ---- the changes
    def nudge(self, du: int, dv: int, times: float = 1.0) -> bool:
        try:
            step = self._num(self.step) * times / self._k
        except ValueError:
            self.note.setText("The step is not a number")
            return False
        name = self.current()
        return self._do(lambda: cadref.move_reference(self.doc, name, (0.0, 0.0), (du * step, dv * step)),
                        f"{name} moved by {du * step * self._k:g}, {dv * step * self._k:g} {self._lu}")

    def _move_by(self):
        try:
            du, dv = self._num(self.du) / self._k, self._num(self.dv) / self._k
        except ValueError:
            self.note.setText("Type the distances as numbers")
            return
        name = self.current()
        self._do(lambda: cadref.move_reference(self.doc, name, (0.0, 0.0), (du, dv)), f"{name} moved")

    def turn(self, sign: int, times: float = 1.0) -> bool:
        try:
            a = self._num(self.astep) * sign * times
        except ValueError:
            self.note.setText("The step of the angle is not a number")
            return False
        name = self.current()
        c = self._centre()
        return self._do(lambda: cadref.rotate_reference(self.doc, name, c, a), f"{name} turned by {a:g}\u00b0")

    def _set_angle(self):
        r = self._r()
        try:
            a = self._num(self.angle) - r.rotation
        except (ValueError, AttributeError):
            self.note.setText("Type the angle in degrees")
            return
        name = self.current()
        c = self._centre()
        self._do(lambda: cadref.rotate_reference(self.doc, name, c, a), f"{name} at {r.rotation + a:g}\u00b0")

    def _resize(self):
        try:
            f = self._num(self.factor)
        except ValueError:
            self.note.setText("Type the factor as a number")
            return
        name = self.current()
        c = self._centre()
        self._do(lambda: cadref.scale_reference(self.doc, name, c, f), f"{name} resized x {f:g}")

    def _pin(self, on: bool):
        r = self._r()
        if r is not None:
            cadref.change_reference(self.doc, r.name, "Pin Reference", pinned=bool(on))
            self.note.setText("")
            self.refresh()

    def _tool(self, key: str):
        name = self.current()
        if name:
            self.window_.reference_tool(key, name)

    def keyPressEvent(self, ev):
        times = 10.0 if ev.modifiers() & QtCore.Qt.ShiftModifier else 1.0
        if isinstance(self.focusWidget(), QtWidgets.QLineEdit) and ev.key() in (QtCore.Qt.Key_Return,
                                                                                 QtCore.Qt.Key_Enter):
            ev.accept()
            return
        moves = {QtCore.Qt.Key_Left: (-1, 0), QtCore.Qt.Key_Right: (1, 0), QtCore.Qt.Key_Up: (0, 1),
                 QtCore.Qt.Key_Down: (0, -1)}
        if ev.key() in moves and not isinstance(self.focusWidget(), QtWidgets.QLineEdit):
            self.nudge(*moves[ev.key()], times)
            ev.accept()
            return
        if ev.key() in (QtCore.Qt.Key_PageUp, QtCore.Qt.Key_PageDown):
            self.turn(1 if ev.key() == QtCore.Qt.Key_PageUp else -1, times)
            ev.accept()
            return
        super().keyPressEvent(ev)


class SamePlaceDialog(QtWidgets.QDialog):
    """Manage > Same Place As: the reference(s) ticked take the place of another one."""

    def __init__(self, model, name: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Same Place As")
        refs = cadref.references_of(model)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(QtWidgets.QLabel("Take the place of (its base point, rotation, scale and unit):"))
        self.source = QtWidgets.QComboBox()
        mine = cadref.kind_of(refs[name]) if name in refs else ""
        others = sorted((r for n, r in refs.items() if n != name), key=lambda r: (cadref.kind_of(r) != mine, r.name))
        for r in others:
            self.source.addItem(f"{r.name}  ({r.source_label()})", r.name)
        lay.addWidget(self.source)
        lay.addWidget(QtWidgets.QLabel("For:"))
        self.targets = QtWidgets.QListWidget()
        for n, r in refs.items():
            it = QtWidgets.QListWidgetItem(f"{n}  ({r.source_label()})")
            it.setData(QtCore.Qt.UserRole, n)
            it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.Checked if n == name else QtCore.Qt.Unchecked)
            self.targets.addItem(it)
        lay.addWidget(self.targets, 1)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def values(self) -> Tuple[str, List[str]]:
        src = self.source.currentData()
        ticked = [self.targets.item(i).data(QtCore.Qt.UserRole) for i in range(self.targets.count())
                  if self.targets.item(i).checkState() == QtCore.Qt.Checked]
        return src, [t for t in ticked if t != src]


class ReferenceLayersDialog(QtWidgets.QDialog):
    """Layers of a reference: ticked = shown (the window follows every tick)."""

    def __init__(self, ref, dwg: Drawing, apply: Callable[[List[str]], None], parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Layers - {ref.name} ({ref.source_label()})")
        self._apply = apply
        self._was = list(ref.layers_off)
        outer = QtWidgets.QHBoxLayout(self)
        lay = QtWidgets.QVBoxLayout()
        outer.addLayout(lay, 0)
        self.preview = DrawingPreview(measuring=False)  # (what the ticks leave, before closing the form)
        self.preview.set_drawing(dwg, ref.layers_off, ref.factor("m"))
        outer.addWidget(self.preview, 1)
        self.layers = LayerList(dwg, ref.layers_off)
        self.layers.setMaximumWidth(340)
        self.layers.changed.connect(self._ticked)
        lay.addWidget(self.layers)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.resize(900, 520)

    def _ticked(self):
        off = self.layers.off()
        self.preview.set_layers_off(off)
        self._apply(off)

    def reject(self):
        if self.layers.off() != sorted(self._was):
            self._apply(self._was)
        super().reject()


COLOR_CHOICES = [("gray", "Grey (faded)"), ("layers", "The drawing's colours"), ("custom", "One colour...")]


class ManageReferencesDialog(QtWidgets.QDialog):
    """References > Manage References: the list, and for the one selected how it is
    shown, snapped to and kept.  Every change is applied at once (and can be undone)."""

    def __init__(self, window, parent=None):
        super().__init__(parent or window)
        self.setWindowTitle("References")
        self.window_ = window
        self.doc = window.doc
        self._fill = False
        lay = QtWidgets.QHBoxLayout(self)
        left = QtWidgets.QVBoxLayout()
        self.table = QtWidgets.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Name", "File", "Shown on", "Kept"])
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self._show)
        left.addWidget(self.table, 1)
        self.preview = DrawingPreview(measuring=False)  # the reference selected, its layers as shown
        self.preview.setMinimumHeight(220)
        self._preview_of = None
        left.addWidget(self.preview, 2)
        row = QtWidgets.QHBoxLayout()
        self.b_add = QtWidgets.QPushButton("Import Drawing...")
        self.b_story = QtWidgets.QPushButton("Import by Story...")
        self.b_del = QtWidgets.QPushButton("Delete")
        self.b_reload = QtWidgets.QPushButton("Reload")
        self.b_relink = QtWidgets.QPushButton("Choose File...")
        self.b_zoom = QtWidgets.QPushButton("Zoom To")
        for b, fn in ((self.b_add, self._add), (self.b_story, self._add_by_story), (self.b_del, self._delete),
                      (self.b_reload, self._reload),
                      (self.b_relink, self._relink), (self.b_zoom, self._zoom)):
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch(1)
        left.addLayout(row)
        lay.addLayout(left, 3)

        self.props = QtWidgets.QGroupBox("Selected reference")
        f = QtWidgets.QFormLayout(self.props)
        self.c_visible = QtWidgets.QCheckBox("Shown")
        self.c_snap = QtWidgets.QCheckBox("Snap to it")
        self.c_pinned = QtWidgets.QCheckBox("Pinned in place")
        self.c_top = QtWidgets.QCheckBox("Drawn over the model (not hidden by extruded sections)")
        self.c_texts = QtWidgets.QCheckBox("Its texts are drawn")
        self.color = QtWidgets.QComboBox()
        for key, label in COLOR_CHOICES:
            self.color.addItem(label, key)
        self.strength = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.strength.setRange(10, 100)
        self.strength.setSingleStep(5)
        self.unit = QtWidgets.QComboBox()
        for u in UNIT_NAMES:
            self.unit.addItem(UNIT_LABELS[u], u)
        self.scale = QtWidgets.QLineEdit()
        self.scale.setMaximumWidth(110)
        self.scale_label = QtWidgets.QLabel("Extra scale")
        self.page = QtWidgets.QSpinBox()
        self.page.setKeyboardTracking(False)
        self.page.setMaximumWidth(110)
        self.page_label = QtWidgets.QLabel("Page of the PDF")
        self.size = QtWidgets.QLabel()
        self.c_link = QtWidgets.QCheckBox("Linked to the file")
        self.c_embed = QtWidgets.QCheckBox("Embedded (a copy in the model file)")
        self.b_layers = QtWidgets.QPushButton("Layers...")
        self.b_stories = QtWidgets.QPushButton("Stories...")
        self.b_same = QtWidgets.QPushButton("Same Place As...")
        self.b_adjust = QtWidgets.QPushButton("Adjust...")
        self.b_adjust.setToolTip("Move, turn or resize it by steps or by numbers typed, in a panel that stays "
                                 "open beside the window (this list closes)")
        self.b_same.setToolTip("Put it (and others) where another reference is: the same base point, rotation and "
                               "scale - the drawings of one project, aligned once")
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        for w in (self.c_visible, self.c_snap, self.c_pinned, self.c_top, self.c_texts):
            f.addRow(w)
        f.addRow("Colour", self.color)
        f.addRow("Strength", self.strength)
        f.addRow("Drawing unit", self.unit)
        f.addRow(self.scale_label, self.scale)
        f.addRow(self.page_label, self.page)
        f.addRow("Size", self.size)
        f.addRow(self.c_link)
        f.addRow(self.c_embed)
        h = QtWidgets.QHBoxLayout()
        h.addWidget(self.b_layers)
        h.addWidget(self.b_stories)
        h.addWidget(self.b_same)
        h.addWidget(self.b_adjust)
        h.addStretch(1)
        f.addRow(h)
        f.addRow(self.status)
        lay.addWidget(self.props, 2)

        self.c_visible.clicked.connect(lambda on: self._set(visible=bool(on)))
        self.c_snap.clicked.connect(lambda on: self._set(snap=bool(on)))
        self.c_pinned.clicked.connect(lambda on: self._set(pinned=bool(on)))
        self.c_top.clicked.connect(lambda on: self._set(on_top=bool(on)))
        self.c_texts.clicked.connect(lambda on: self._set(texts=bool(on)))
        self.color.activated.connect(self._color)
        self.strength.sliderReleased.connect(lambda: self._set(strength=self.strength.value() / 100.0))
        self.strength.actionTriggered.connect(lambda _a: QtCore.QTimer.singleShot(0, self, self._strength_key))
        self.page.valueChanged.connect(self._page)
        self.unit.activated.connect(lambda _i: self._set(unit=self.unit.currentData()))
        self.scale.editingFinished.connect(self._scale)
        self.c_link.clicked.connect(self._storage)
        self.c_embed.clicked.connect(self._storage)
        self.b_layers.clicked.connect(self._layers)
        self.b_stories.clicked.connect(self._stories)
        self.b_same.clicked.connect(self._same_place)
        self.b_adjust.clicked.connect(self._adjust)
        close = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        close.rejected.connect(self.reject)
        close.accepted.connect(self.accept)
        left.addWidget(close)
        # (Enter in a field applies the field: no button of the form is pressed by it)
        for b in self.findChildren(QtWidgets.QPushButton):
            b.setAutoDefault(False)
            b.setDefault(False)
        self.resize(1040, 640)
        self.refresh()

    def keyPressEvent(self, ev):
        if ev.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
            if isinstance(self.focusWidget(), QtWidgets.QLineEdit):
                ev.accept()  # (the field has taken its value: editingFinished)
                return
        super().keyPressEvent(ev)

    # ---- the list
    def current(self) -> Optional[str]:
        r = self.table.currentRow()
        it = self.table.item(r, 0) if r >= 0 else None
        return it.text() if it is not None else None

    def refresh(self, select: Optional[str] = None):
        m = self.doc.model
        keep = select or self.current()
        self._fill = True
        self.table.setRowCount(0)
        for ref in cadref.references_of(m).values():
            r = self.table.rowCount()
            self.table.insertRow(r)
            if ref.view == "plan":
                on = "Plan: " + (", ".join(ref.stories) if ref.stories else f"Z = {ref.level * _du(m)[0]:g}")
                gone = [st for st in ref.stories if st not in m.stories]
                if gone and len(gone) == len(ref.stories):
                    on += "  - story deleted: shown on no plan (Stories...)"
                elif gone:
                    on += f"  - deleted: {', '.join(gone)}"
                if not ref.stories and m.stories and not any(
                        abs(st.elevation - ref.level) <= max(m.options.merge_tolerance, 1e-6) * 10
                        for st in m.stories.values()):
                    on += "  - no story at this level (Stories...)"  # (its story was deleted)
            else:
                on = f"Elevation {'X-Z at Y' if ref.view == 'xz' else 'Y-Z at X'} = {ref.level * _du(m)[0]:g}"
            for c, text in enumerate((ref.name, ref.source_label(), on,
                                      cadref.describe(ref, m, getattr(self.doc, "path", None)))):
                it = QtWidgets.QTableWidgetItem(text)
                if c == 1:  # (the file read now: the project's own, when it was moved or copied)
                    mp = getattr(self.doc, "path", None)
                    kind, where = cadref.source_of(ref, m, mp)
                    tip = where if kind == "file" else ("(the copy in the model)" if kind == "embedded" else
                                                        f"(not found: {ref.path or ref.rel_path})")
                    other = cadref.other_file(ref, mp)
                    if other:
                        tip += f"\n(the file it was placed from is there too, not used: {other})"
                    it.setToolTip(tip)
                self.table.setItem(r, c, it)
            if ref.name == keep:
                self.table.selectRow(r)
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setStretchLastSection(True)
        if self.table.rowCount() and self.table.currentRow() < 0:
            self.table.selectRow(0)
        self._fill = False
        self._show()

    def _ref(self):
        return cadref.references_of(self.doc.model).get(self.current() or "")

    def _show(self):
        if self._fill:
            return
        ref = self._ref()
        on = ref is not None
        self.props.setEnabled(on)
        for b in (self.b_del, self.b_reload, self.b_relink, self.b_zoom):
            b.setEnabled(on)
        if not on:
            self.status.setText("")
            self.size.setText("")
            self._preview_of = None
            self.preview.set_drawing(None)
            return
        m = self.doc.model
        self.c_visible.setChecked(ref.visible)
        self.c_snap.setChecked(ref.snap)
        self.c_pinned.setChecked(ref.pinned)
        self.c_top.setChecked(ref.on_top)
        self.c_texts.setChecked(getattr(ref, "texts", True))
        mode = ref.color if ref.color in ("gray", "layers") else "custom"
        self.color.setCurrentIndex([k for k, _ in COLOR_CHOICES].index(mode))
        self.strength.setValue(int(round(ref.strength * 100)))
        self.unit.setCurrentIndex(UNIT_NAMES.index(ref.unit) if ref.unit in UNIT_NAMES else 2)
        self.scale.setText(f"{ref.scale:.6g}")
        self.c_link.setChecked(bool(ref.path or ref.rel_path))
        self.c_embed.setChecked(bool(ref.embedded))
        self.b_stories.setEnabled(ref.view == "plan" and bool(m.stories))
        self.b_same.setEnabled(len(cadref.references_of(m)) > 1)
        dwg, why = cadref.drawing_of(ref, m, getattr(self.doc, "path", None))
        self.b_layers.setEnabled(dwg is not None)
        # a PDF sheet: millimetres of paper times its plot scale (no drawing unit to choose)
        pdf = dwg.source == "pdf" if dwg is not None else ref.source_label().lower().endswith(".pdf")
        self.unit.setEnabled(not pdf)
        self.scale_label.setText("Plot scale  1 :" if pdf else "Extra scale")
        pages = dwg.pages if (dwg is not None and pdf) else 1
        self.page.blockSignals(True)
        self.page.setRange(1, max(1, pages, int(ref.page)))
        self.page.setValue(int(ref.page))
        self.page.setSuffix(f"  of {pages}" if pdf else "")
        self.page.blockSignals(False)
        for w in (self.page, self.page_label):
            w.setVisible(pdf and pages > 1)
        what = (getattr(dwg, "serial", None), ref.name)
        if what != self._preview_of:  # (the same drawing: the view of the picture is kept)
            self._preview_of = what
            self.preview.set_drawing(dwg, ref.layers_off, ref.factor("m"))
        else:
            self.preview.set_layers_off(ref.layers_off)
            self.preview.set_metres_per_unit(ref.factor("m"))
        if dwg is None:
            self.size.setText("-")
            self.status.setText(f"<b>Not shown:</b> {why}")
        else:
            w, h = dwg.size()
            f = ref.factor("m")
            self.size.setText(f"{w * f:,.2f} x {h * f:,.2f} m")
            note = "The file was changed since it was read - Reload." if cadref.changed_on_disk(
                ref, m, getattr(self.doc, "path", None)) else ""
            mp = getattr(self.doc, "path", None)
            bad = cadref.fallback_of(ref, m, mp)
            if bad:
                age = cadref.copy_age(ref, m)
                note = (f"<b>The linked file cannot be read</b> ({bad}) - the copy in the model is shown"
                        + (f", taken {age}" if age else " (when it was taken is not recorded)")
                        + ": it may be an older version.  Reload to try again, or Choose File.  " + note)
            else:
                kind, where = cadref.source_of(ref, m, mp)
                other = cadref.other_file(ref, mp)
                if kind == "file" and other:
                    note = (f"Read from {where} (beside the model); the file it was placed from is there too "
                            f"and not used: {other}.  " + note)
            if pdf and scales_note(dwg):
                note = ("<b>Several scales:</b> " + scales_note(dwg).strip("()") + ".  " + note).strip()
            elif not pdf and dwg.unit and dwg.unit != ref.unit:
                note = (f"The file states {dwg.unit}; this reference is in {ref.unit}.  " + note).strip()
            told = getattr(self, "_note", "")
            if told:
                note = (told + "  " + note).strip()
                self._note = ""
            self.status.setText(note)

    # ---- changes
    def _try(self, fn) -> bool:
        try:
            fn()
            return True
        except ModelError as exc:
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), exc.message if hasattr(exc, "message") else str(exc))
        except (OSError, DxfError) as exc:
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), str(exc))
        return False

    def _set(self, **changes):
        name = self.current()
        if name:
            self._try(lambda: cadref.change_reference(self.doc, name, "Reference", **changes))
            self.refresh(name)

    def _strength_key(self):
        if not self.strength.isSliderDown():
            ref = self._ref()
            if ref is not None and abs(ref.strength - self.strength.value() / 100.0) > 1e-9:
                self._set(strength=self.strength.value() / 100.0)

    def _color(self, _i=None):
        key = self.color.currentData()
        ref = self._ref()
        if ref is None:
            return
        if key == "custom":
            start = QtGui.QColor(ref.color) if ref.color.startswith("#") else QtGui.QColor("#d9534f")
            c = QtWidgets.QColorDialog.getColor(start, self, "Colour of the reference")
            if not c.isValid():
                self._show()
                return
            key = c.name()
        self._set(color=key)

    def _scale(self):
        ref = self._ref()
        if ref is None:
            return
        try:
            v = parse_number(self.scale.text())
            if not v > 0:
                raise ValueError
        except ValueError:
            self.scale.setText(f"{ref.scale:.6g}")
            return
        if abs(v - ref.scale) > 1e-12 * max(1.0, abs(v)):
            self._set(scale=v)

    def _page(self, number: int):
        name = self.current()
        ref = self._ref()
        if ref is None or int(number) == int(ref.page):
            return
        path = getattr(self.doc, "path", None)
        lu = self.doc.model.units.length
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            got = {}
            self._try(lambda: got.update(r=cadref.page_check(self.doc, name, int(number), path)))
            reading = got.get("r")
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        choice = ask_reading(self, self.windowTitle(), name, reading, lu) if reading is not None else None
        if reading is not None and choice is not None:
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
            try:
                self._try(lambda: cadref.set_page(self.doc, name, int(number), path, choice))
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
            self._note = reading_note(name, reading, choice, lu)
        self.refresh(name)

    def _storage(self):
        name = self.current()
        if name:
            self._try(lambda: cadref.set_storage(self.doc, name, self.c_link.isChecked(), self.c_embed.isChecked(),
                                                 getattr(self.doc, "path", None)))
            self.refresh(name)

    def _layers(self):
        self.window_.reference_layers(self.current(), parent=self)
        self.refresh()

    def _stories(self):
        ref = self._ref()
        if ref is None:
            return
        from .strip_dialog import _story_box
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle(f"Stories - {ref.name}")
        v = QtWidgets.QVBoxLayout(dlg)
        box, lst = _story_box([s.name for s in self.doc.model.stories_bottom_up()], list(ref.stories),
                              "Plans that show the drawing")
        v.addWidget(box)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        v.addWidget(bb)
        if dlg.exec() == QtWidgets.QDialog.Accepted and lst.ticked():
            self._set(stories=lst.ticked())

    def _add_by_story(self):
        names = self.window_.reference_place_by_story(parent=self)
        self.refresh(names[0] if names else None)
        if names and getattr(self.window_.state.tool, "name", "") == "ref_align":
            self.accept()  # (the first is aligned in the window: this list closes)

    def _adjust(self):
        name = self.current()
        if name:
            self.adjust_after = name
            self.accept()

    def _same_place(self):
        name = self.current()
        m = self.doc.model
        if not name or len(cadref.references_of(m)) < 2:
            return
        dlg = SamePlaceDialog(m, name, self)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        src, targets = dlg.values()
        got = {}
        if self._try(lambda: got.update(done=cadref.copy_placement(self.doc, targets, src))):
            done = got.get("done") or []
            left = [t for t in targets if t not in done and t != src]
            self._note = (f"{', '.join(done)}: in the same place as {src}" if done else "") + \
                (f"  (not moved - another kind of file: {', '.join(left)})" if left else "")
            self.window_.references_redraw()
        self.refresh(name)

    def _add(self):
        name = self.window_.reference_place(parent=self, start_align=False)
        self.refresh(name)
        if name and getattr(self.window_, "_place_wants_align", None) == name:
            # Start Align ticked: the tool works in the window - this list closes, the tool starts
            self.align_after = name
            self.accept()

    def _delete(self):
        name = self.current()
        if not name:
            return
        box = QtWidgets.QMessageBox
        if box.question(self, self.windowTitle(), f"Delete reference {name}?\n\n(The drawing file itself is not "
                        "touched.)", box.Yes | box.No, box.Yes) == box.Yes:
            cadref.delete_references(self.doc, [name])
            self.refresh()

    def _reload(self):
        ref = self._ref()
        if ref is not None:
            path = getattr(self.doc, "path", None)
            readings = cadref.reload_check(self.doc, [ref.name], path)
            choices, notes = settle_reload(self, self.windowTitle(), readings, self.doc.model.units.length)
            # (linked + embedded: the copy follows the file; with what the new version says - one undo step)
            cadref.refresh_embedded(self.doc, [ref.name], path, cadref.changes_for(readings, choices))
            self._note = " ".join(notes)
            self.window_.references_redraw()
            self.refresh()

    def _relink(self):
        name = self.current()
        ref = self._ref()
        if ref is None:
            return
        start = os.path.dirname(ref.path) if ref.path else ""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Choose the Drawing File", start, FILE_FILTER)
        if not path:
            return
        mp = getattr(self.doc, "path", None)
        lu = self.doc.model.units.length
        got = {}
        if not self._try(lambda: got.update(r=cadref.relink_check(self.doc, name, path, mp))):
            return
        choice = ask_reading(self, self.windowTitle(), name, got["r"], lu)
        if choice is None:
            return
        if self._try(lambda: cadref.relink(self.doc, name, path, mp, choice)):
            self._note = reading_note(name, got["r"], choice, lu)
            self.window_.references_redraw()
            self.refresh(name)

    def _zoom(self):
        self.window_.reference_zoom(self.current())


class ReferenceCommandsMixin:
    """The References menu of the main window."""

    def reference_commands(self) -> Dict[str, Callable]:
        return {
            "ref.place": self.reference_place,
            "ref.place_story": self.reference_place_by_story,
            "ref.manage": self.reference_manage,
            "ref.align": lambda: self.reference_tool("ref_align"),
            "ref.move": lambda: self.reference_tool("ref_move"),
            "ref.rotate": lambda: self.reference_tool("ref_rotate"),
            "ref.scale": lambda: self.reference_tool("ref_scale"),
            "ref.pin": self.reference_pin,
            "ref.adjust": self.reference_adjust,
            "ref.undo": self.reference_undo,
            "ref.redo": self.reference_redo,
            "ref.layers": self.reference_layers,
            "ref.zoom": self.reference_zoom,
            "ref.reload": self.reference_reload,
        }

    def reference_actions(self) -> Dict[str, QtGui.QAction]:
        """The two switches (made with the other actions, before the menus): the window's
        show / hide, and the snap - the "CAD references" snap of the snap list."""
        self.act_ref_show = self._make("Show in This Window", self.reference_show_window, "Ctrl+Alt+R", checkable=True,
                                       checked=True, tip="Show / hide the references in the active window (Ctrl+Alt+R)")
        # drawings dropped on the window are placed; a linked drawing changed by the CAD program is noticed
        self.setAcceptDrops(True)
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.applicationStateChanged.connect(self._reference_files_checked)
        return {"ref.show_window": self.act_ref_show, "ref.snap": self.snap_actions["cad"]}

    def _dropped_drawings(self, ev) -> List[str]:
        md = ev.mimeData()
        if not md.hasUrls():
            return []
        return [os.path.normpath(u.toLocalFile()) for u in md.urls()
                if u.toLocalFile().lower().endswith((".dxf", ".pdf", ".dwg"))]

    def dragEnterEvent(self, ev):
        if self._dropped_drawings(ev):
            ev.acceptProposedAction()
        else:
            super().dragEnterEvent(ev)

    def dropEvent(self, ev):
        files = self._dropped_drawings(ev)
        if not files:
            super().dropEvent(ev)
            return
        ev.acceptProposedAction()
        # (after the drop has returned to the program it came from)
        QtCore.QTimer.singleShot(0, lambda: self.reference_place_files(files))

    def reference_place_by_story(self, files: Sequence[str] = (), mode: Optional[str] = None,
                                 parent=None) -> List[str]:
        """References > Place by Story: a drawing for each story (or grid line) in one form
        (PlaceByStoryDialog); placed in one undo step - aligned once: the first is aligned
        in the window, the others follow it.  Returns the references made."""
        m = self.doc.model
        if mode is None:
            kind = self.viewport.config.kind
            mode = kind if kind in ("xz", "yz") else "plan"
        if not isinstance(files, (list, tuple)):
            files = ()
        dlg = PlaceByStoryDialog(self, files, mode, parent or self)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return []
        specs, how, same = dlg.specs()
        if how == "same":
            place = cadref.placement_of(m.references[same])
            for sp in specs:
                sp.update(base=place["base"], origin=place["origin"], rotation=place["rotation"], scale=place["scale"],
                          pinned=True)
                if "unit" in sp:
                    sp["unit"] = place["unit"]
        elif how == "own":
            for sp in specs:
                sp["pinned"] = True
        else:  # all where the first goes: in the middle of its window, to be aligned
            first = dlg.choices()[0]["drawing"]
            e = first.extents
            base = (0.5 * (e[0] + e[2]), 0.5 * (e[1] + e[3]))
            target = self._window_for(specs[0])
            origin = self._window_centre(target) if target is not None else (0.0, 0.0)
            for sp in specs:
                sp.update(base=base, origin=origin, pinned=False)
                if "unit" in sp:
                    sp["unit"] = specs[0].get("unit", sp["unit"])
        try:
            names = cadref.add_references(self.doc, specs, "Import by Story")
        except ModelError as exc:
            QtWidgets.QMessageBox.warning(parent or self, "Import by Story",
                                          exc.message if hasattr(exc, "message") else str(exc))
            return []
        k, lu = _du(m)
        where = ", ".join(f"{n} ({sp['stories'][0]})" if sp.get("stories") else
                          f"{n} ({'Y' if sp['view'] == 'xz' else 'X'} = {sp.get('level', 0.0) * k:g} {lu})"
                          for n, sp in zip(names, specs))
        target = self._window_for(specs[0])
        if target is not None:
            self.views.set_active(target)
            if getattr(target, "references_hidden", False):
                target.set_references_hidden(False)
        if how == "align" and target is not None:
            self.state.reference_followers = dict(getattr(self.state, "reference_followers", None) or {})
            self.state.reference_followers[names[0]] = names[1:]
            self.reference_zoom(names[0], window=target)
            self.reference_tool("ref_align", names[0])
            self._info(f"Imported: {where} - align {names[0]} (2 points): the others go with it")
        else:
            if target is not None:
                self.reference_zoom(names[0], window=target, only_if_out=True)
            self._info(f"Imported: {where}" + (" - References > Align puts them in place" if how == "align" else ""))
        return names

    def _window_for(self, spec: dict):
        """A window of the plan of the story / the elevation of a reference to be placed,
        turned there (the active one when it is of that kind)."""
        view = spec.get("view", "plan")
        vp = self.viewport if self.viewport.config.kind == view else \
            next((w for w in self.views.viewports if w.config.kind == view), None)
        if vp is None:
            vp = self.viewport if self.viewport.config.kind != "3d" else \
                next((w for w in self.views.viewports if w.config.kind != "3d"), None)
        if vp is None:
            return None
        if view == "plan":
            st = (spec.get("stories") or [None])[0]
            if st:
                vp.set_view("plan", story=st)
            elif spec.get("level") is not None:
                vp.set_view("plan", z=float(spec.get("level") or 0.0))
        else:
            vp.set_view(view, ordinate=spec.get("level", 0.0))
        return vp

    def reference_place_files(self, files: Sequence[str]) -> List[Tuple[str, Optional[str]]]:
        """Place each of several files (dropped on the window), one form each; then what
        became of each is said.  Returns [(file, reference or None)]."""
        done: List[Tuple[str, Optional[str]]] = []
        many = len(files) > 1
        for f in files:
            done.append((f, self.reference_place(path=f, start_align=not many)))
        if many:
            placed = [f"{os.path.basename(f)} ({n})" for f, n in done if n]
            not_placed = [os.path.basename(f) for f, n in done if not n]
            text = (f"Imported: {', '.join(placed)}" if placed else "Nothing imported") + \
                (f".  Not imported (cancelled or not readable): {', '.join(not_placed)}" if not_placed else "") + \
                (".  References > Align puts each in place." if placed else ".")
            self._info(text)
            QtWidgets.QMessageBox.information(self, PLACE_TITLE, text)
        return done

    def _reference_files_checked(self, state=None):
        """Back in the program: a linked drawing that was saved again meanwhile is told
        once (References > Reload Linked Drawings brings it in)."""
        if state is not None and state != QtCore.Qt.ApplicationActive:
            return
        try:
            m = self.doc.model
            path = getattr(self.doc, "path", None)
            told = getattr(self, "_ref_changed_told", set())
            now = {r.name for r in cadref.references_of(m).values() if cadref.changed_on_disk(r, m, path)}
            new = sorted(now - told)
            self._ref_changed_told = now
            if new:
                self._info(f"Reference {', '.join(new)}: the drawing file was changed - References > Reload Linked "
                           "Drawings shows the new one")
        except Exception:
            pass

    # ---- helpers
    def _ref_window(self):
        return self.viewport

    def _refs_here(self) -> List[str]:
        vp = self.viewport
        return [r.name for r, _, _ in vp.shown_references()] if hasattr(vp, "shown_references") else []

    def _pick_reference(self, title: str, parent=None) -> Optional[str]:
        """The reference a command works on: the only one, the only one in the active
        window, else asked."""
        refs = list(cadref.references_of(self.doc.model))
        if not refs:
            self._info("No reference yet - References > Import Drawing")
            return None
        if len(refs) == 1:
            return refs[0]
        here = self._refs_here()
        if len(here) == 1:
            return here[0]
        m = self.doc.model
        labels = [f"{n}  -  {m.references[n].source_label()}" for n in refs]
        text, ok = QtWidgets.QInputDialog.getItem(parent or self, title, "Reference", labels, 0, False)
        return refs[labels.index(text)] if ok and text in labels else None

    def references_redraw(self):
        for vp in self.views.viewports:
            vp._ref_sig = None
            vp.invalidate("references")

    def sync_reference_actions(self):
        if hasattr(self, "act_ref_show"):
            self.act_ref_show.setChecked(not getattr(self.viewport, "references_hidden", False))

    # ---- commands
    def reference_place(self, parent=None, start_align: bool = True, path: Optional[str] = None) -> Optional[str]:
        settings = getattr(self, "qsettings", None)
        start = settings.value("references/folder", "") if settings is not None else ""
        if not start and getattr(self.doc, "path", None):
            start = os.path.dirname(self.doc.path)
        if not (isinstance(path, str) and path):  # (a file dropped on the window comes with its path)
            path, _ = QtWidgets.QFileDialog.getOpenFileName(parent or self, PLACE_TITLE, start or "", FILE_FILTER)
        if not path:
            return None
        if path.lower().endswith(".dwg"):
            QtWidgets.QMessageBox.information(parent or self, PLACE_TITLE, "A DWG file cannot be read directly.\n\n"
                                              "Open it in the CAD program and save it as DXF (Save As > DXF), or plot "
                                              "it to PDF - both can be imported.")
            return None
        if settings is not None:
            settings.setValue("references/folder", os.path.dirname(path))
        dwg = self._read_drawing(path, 1, parent, first=True)
        if dwg is None:
            return None
        if not len(dwg.seg):
            QtWidgets.QMessageBox.warning(parent or self, PLACE_TITLE,
                                          "The drawing has no lines in its model space to show.")
            return None
        return self._place_drawing(path, dwg, parent, start_align)

    def _read_drawing(self, path: str, page: int = 1, parent=None, first: bool = False) -> Optional[Drawing]:
        """The drawing of a file (a page of a PDF) with the wait cursor; None: it cannot be
        read (told).  ``first``: a PDF page with no lines gives the next one that has some."""
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            return cadref.first_drawing(path, page) if first else cadref.read_drawing(path, page)
        except DxfError as exc:
            QtWidgets.QApplication.restoreOverrideCursor()
            QtWidgets.QMessageBox.warning(parent or self, PLACE_TITLE, str(exc))
            return None
        finally:
            if QtWidgets.QApplication.overrideCursor() is not None:
                QtWidgets.QApplication.restoreOverrideCursor()

    def _place_drawing(self, path: str, dwg: Drawing, parent=None, start_align: bool = True) -> Optional[str]:
        m = self.doc.model
        vp = self.viewport
        kind = vp.config.kind
        pl = vp.plane() if kind != "3d" else None
        story = pl.story if kind == "plan" else None
        if kind == "3d" or (kind == "plan" and story is None and m.stories):
            names = [s.name for s in m.stories_bottom_up()]
            story = names[1] if len(names) > 1 else (names[0] if names else None)
        view = kind if kind in ("xz", "yz") else "plan"
        settings = getattr(self, "qsettings", None)
        last = None
        try:
            last = float(settings.value("references/plot_scale", 0) or 0) or None if settings is not None else None
        except (TypeError, ValueError):
            last = None
        pdf = dwg.source == "pdf"
        # (a sheet has no coordinates of the model: it starts in the middle of the window)
        dlg = PlaceReferenceDialog(m, path, dwg, view, story, pl.value if pl is not None and view != "plan" else 0.0,
                                   (not pdf) and self._drawing_near_model(dwg), parent or self,
                                   read_page=lambda n: cadref.read_drawing(path, n), plot_scale=last)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return None
        v = dlg.values()
        dwg = dlg.dwg  # (another page of the PDF may have been chosen)
        if pdf and settings is not None and v["scale"]:
            settings.setValue("references/plot_scale", float(v["scale"]))
        level = v["level"]
        if v["view"] == "plan" and not v["stories"]:
            level = pl.value if (pl is not None and kind == "plan") else 0.0
        # a window that shows it: the active one when it is a plan / elevation, else the first plan
        target = vp if kind == v["view"] else next((w for w in self.views.viewports if w.config.kind == v["view"]), None)
        if target is not None:
            if v["view"] == "plan":
                if v["stories"] and target.config.story not in v["stories"]:
                    target.set_view("plan", story=v["stories"][0])
            else:
                target.set_view(v["view"], ordinate=level)
            if getattr(target, "references_hidden", False):
                target.set_references_hidden(False)
        base, origin = (0.0, 0.0), (0.0, 0.0)
        rotation, unit, scale = 0.0, v["unit"], v["scale"]
        src = m.references.get(v.get("same_as") or "")
        if src is not None:  # the same place as a drawing placed before (aligned once for all)
            pl_ = cadref.placement_of(src)
            base, origin, rotation, unit, scale = pl_["base"], pl_["origin"], pl_["rotation"], pl_["unit"], pl_["scale"]
            v["align"] = False
        elif not v["own"]:
            # (by points: the first picked goes to the middle of the window until it is clicked in the model)
            e = dwg.extents
            base = tuple(v["pick"][0]) if v.get("pick") else (0.5 * (e[0] + e[2]), 0.5 * (e[1] + e[3]))
            origin = self._window_centre(target) if target is not None else (0.0, 0.0)
        try:
            # (pinned at once when it is not to be aligned: one undo step for the Place)
            name = cadref.add_reference(self.doc, path, v["view"], v["stories"], level, unit, v["embed"],
                                        v["link"], origin, base, v["layers_off"], page=v["page"], scale=scale,
                                        pinned=not v["align"], rotation=rotation)
        except ModelError as exc:
            QtWidgets.QMessageBox.warning(parent or self, PLACE_TITLE,
                                          exc.message if hasattr(exc, "message") else str(exc))
            return None
        if target is not None:
            target = self._show_reference_in(name, target) or target  # (the window shows the plan it is for)
            self.views.set_active(target)
            self.reference_zoom(name, window=target, only_if_out=v["own"] or src is not None)
        shown = real_size_text(dwg, v["scale"]) + f" at 1:{v['scale']:g}" if pdf else \
            size_text(dwg, v["unit"], v["scale"])
        self._info(f"Reference {name}: {os.path.basename(path)} imported ({shown})"
                   + ("" if target is not None else " - open a plan / elevation window to see it"))
        self._place_wants_align = name if v["align"] else None  # (Manage > Import starts it once it is closed)
        self._place_pick = [tuple(q) for q in v["pick"]] if v.get("pick") else None
        if v["align"] and start_align and target is not None:
            if v.get("pick"):  # the points picked on the drawing: now where they are in the model
                self.state.reference_put = {name: [tuple(q) for q in v["pick"]]}
                self.reference_tool("ref_put", name)
            else:
                self.reference_tool("ref_align", name)
        return name

    def _drawing_near_model(self, dwg: Drawing) -> bool:
        """Do the drawing's own coordinates (in its guessed unit) fall on the model's
        grids / objects?  Then "own coordinates" is the position offered."""
        m = self.doc.model
        e = dwg.extents
        if e is None:
            return True
        f = UNIT_TO_M.get(dwg.guess_unit(), 1.0) / UNIT_TO_M.get(m.units.length, 1.0)
        xs = [p.x for p in m.points.values()]
        ys = [p.y for p in m.points.values()]
        try:
            from .tools import grid_ordinates
            gx, gy = grid_ordinates(m)
            xs += list(gx)
            ys += list(gy)
        except Exception:
            pass
        if not xs or not ys:
            return max(abs(v) * f for v in e) < 1.0e4  # an empty model: near its origin
        w = max(max(xs) - min(xs), max(ys) - min(ys), 1.0)
        return not (e[2] * f < min(xs) - w or e[0] * f > max(xs) + w or e[3] * f < min(ys) - w or e[1] * f > max(ys) + w)

    def _window_centre(self, vp) -> Tuple[float, float]:
        cam = vp.renderer.GetActiveCamera()
        return tuple(float(c) for c in vp.plane().to2(tuple(cam.GetFocalPoint())))

    def reference_zoom(self, name: Optional[str] = None, window=None, only_if_out: bool = False):
        name = name or self._pick_reference("Zoom to Reference")
        m = self.doc.model
        ref = cadref.references_of(m).get(name or "")
        if ref is None:
            return
        dwg, why = cadref.drawing_of(ref, m, getattr(self.doc, "path", None))
        if dwg is None:
            self._info(f"Reference {name} cannot be shown: {why}")
            return
        if not ref.visible:  # (zoomed there, the window would show an empty place)
            self._info(f"Reference {name} is hidden - tick Visible (References > Manage References) to see it, "
                       "then zoom to it")
            return
        if ref.view == "plan" and ref.stories and not any(st in m.stories for st in ref.stories):
            self._info(f"Reference {name}: its story was deleted - choose one (References > Manage > Stories) to "
                       "see it")
            return
        vp = window
        if vp is None:
            vp = next((w for w in [self.viewport] + list(self.views.viewports)
                       if any(r.name == name for r, _, _ in w.shown_references())), None)
        if vp is None:  # no window shows it: the active one goes to its plane
            vp = self.viewport
            if ref.view == "plan":
                vp.set_view("plan", story=ref.stories[0]) if ref.stories else vp.set_view("plan", z=ref.level)
            else:
                vp.set_view(ref.view, ordinate=ref.level)
        box = cadref.outline(ref, dwg, m.units.length)
        if box is None:
            return
        pl = vp.plane()
        X = cadref.plane_to_world(pl.kind, pl.value, box)
        if only_if_out:
            # (placed on its own coordinates: only when none of it is in sight)
            w, h = vp.vtk_widget.width() * vp._dpr(), vp.vtk_widget.height() * vp._dpr()
            D = [vp._display(tuple(x)) for x in X]
            if not (max(d[0] for d in D) < 0 or min(d[0] for d in D) > w or max(d[1] for d in D) < 0
                    or min(d[1] for d in D) > h):
                return
        vp.zoom_to(X, margin=0.55)
        vp.render()

    def _shows_reference(self, vp, name: str) -> bool:
        try:
            return any(r.name == name for r, *_ in vp.shown_references())
        except Exception:
            return False

    def _show_reference_in(self, name: str, prefer=None):
        """The active window made one that shows reference ``name`` - ``prefer``, the active
        window, another window that shows it, else a window of its kind turned to its story /
        plane (its references shown) - so that the clicks that put it in place are made on the
        plan it is for, not on the one that happened to be open."""
        r = cadref.references_of(self.doc.model).get(name)
        if r is None:
            return None
        cands = [w for w in [prefer, self.viewport] + list(self.views.viewports) if w is not None]
        vp = next((w for w in cands if w.config.kind == r.view and self._shows_reference(w, name)), None)
        if vp is None:
            vp = self._window_for({"view": r.view, "stories": list(r.stories), "level": r.level})
            if vp is None:
                return None
            if getattr(vp, "references_hidden", False):
                vp.set_references_hidden(False)
                self.sync_reference_actions()
        if vp is not self.viewport:
            self.views.set_active(vp)
        return vp

    def reference_tool(self, tool: str, name: Optional[str] = None):
        if not cadref.references_of(self.doc.model):
            self._info("No reference yet - References > Import Drawing")
            return
        if name and tool in ("ref_put", "ref_align", "ref_move", "ref_rotate", "ref_scale"):
            self._show_reference_in(name)  # (on the plan / elevation it is for)
        vp = self.viewport
        if vp.config.kind == "3d":
            self._info("References are put in place in plan and elevation windows - click in the window that shows it")
        elif getattr(vp, "references_hidden", False):  # (nothing to click on while they are hidden here)
            vp.set_references_hidden(False)
            self.sync_reference_actions()
        self.state.reference_target = name if name else None
        self.state.set_tool(tool)

    def reference_pin(self):
        name = self._pick_reference("Pin / Unpin Reference")
        if not name:
            return
        ref = self.doc.model.references[name]
        cadref.change_reference(self.doc, name, "Pin Reference" if not ref.pinned else "Unpin Reference",
                                pinned=not ref.pinned)
        self._info(f"Reference {name} " + ("pinned in place" if not ref.pinned else "unpinned - it can be moved"))

    def reference_undo(self) -> bool:
        """References > Undo Drawing Position: where the drawings lie has a history of its own
        (the model's Undo never moves a drawing)."""
        name = self.doc.placement_undo_name()
        ok = self.doc.undo_placement()
        self._info(f"Undone: {name}" if ok else "Nothing to undo of the drawings' positions")
        if ok:
            self.references_redraw()
        return ok

    def reference_redo(self) -> bool:
        name = self.doc.placement_redo_name()
        ok = self.doc.redo_placement()
        self._info(f"Redone: {name}" if ok else "Nothing to redo of the drawings' positions")
        if ok:
            self.references_redraw()
        return ok

    def reference_adjust(self, name: Optional[str] = None):
        """References > Adjust: the panel that stays open (one of it) on ``name`` (else the
        reference chosen in the window, else the first)."""
        if not cadref.references_of(self.doc.model):
            self._info("No reference yet - References > Import Drawing")
            return None
        name = name if isinstance(name, str) and name else getattr(self.state, "reference_target", None)
        dlg = getattr(self, "_adjust_dlg", None)
        try:
            if dlg is not None and dlg.doc is not self.doc:  # (another model opened since)
                dlg.close()
                dlg = None
            if dlg is not None:
                dlg.fill(name)
        except RuntimeError:
            dlg = None
        if dlg is None:
            dlg = AdjustReferenceDialog(self, name)
            self._adjust_dlg = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        return dlg

    def reference_layers(self, name: Optional[str] = None, parent=None):
        name = name or self._pick_reference("Layers of a Reference", parent)
        m = self.doc.model
        ref = cadref.references_of(m).get(name or "")
        if ref is None:
            return
        dwg, why = cadref.drawing_of(ref, m, getattr(self.doc, "path", None))
        if dwg is None:
            self._info(f"Reference {name} cannot be shown: {why}")
            return
        was = list(ref.layers_off)

        def live(off):  # (while the form is open the windows follow; one undo step at OK)
            m.references[name].layers_off = list(off)
            self.references_redraw()

        dlg = ReferenceLayersDialog(ref, dwg, live, parent or self)
        ok = dlg.exec() == QtWidgets.QDialog.Accepted
        new = list(m.references[name].layers_off)
        m.references[name].layers_off = was
        if ok and sorted(new) != sorted(was):
            cadref.change_reference(self.doc, name, "Reference Layers", layers_off=new)
        else:
            self.references_redraw()

    def reference_manage(self, select: Optional[str] = None):
        dlg = ManageReferencesDialog(self)
        if isinstance(select, str) and select:
            dlg.refresh(select)
        dlg.exec()
        self.sync_reference_actions()
        adjust = getattr(dlg, "adjust_after", None)
        if adjust and adjust in self.doc.model.references:
            self.reference_adjust(adjust)
            return
        then = getattr(dlg, "align_after", None)
        if then and then in self.doc.model.references:
            pick = getattr(self, "_place_pick", None)
            if pick:
                self.state.reference_put = {then: pick}
            self.reference_tool("ref_put" if pick else "ref_align", then)

    def reference_reload(self):
        m = self.doc.model
        if not cadref.references_of(m):
            self._info("No reference yet - References > Import Drawing")
            return
        path = getattr(self.doc, "path", None)
        readings = cadref.reload_check(self.doc, None, path)  # (every linked file read again)
        choices, notes = settle_reload(self, "Reload References", readings, m.units.length)
        # (linked + embedded: the copies follow the files; with what the new versions say - one undo step)
        fresh = cadref.refresh_embedded(self.doc, None, path, cadref.changes_for(readings, choices))
        self._ref_changed_told = set()
        m = self.doc.model
        self.references_redraw()
        missing = [r.name for r in m.references.values() if cadref.source_of(r, m, path)[0] == "missing"]
        bad = [r.name for r in m.references.values()
               if r.name not in missing and cadref.drawing_of(r, m, path)[0] is None]
        for r in m.references.values():  # a linked file that cannot be read, its copy shown: said so
            why = cadref.fallback_of(r, m, path)
            if why:
                age = cadref.copy_age(r, m)
                notes.append(f"{r.name}: the linked file cannot be read ({why}) - the copy in the model"
                             + (f" taken {age}" if age else "") + " is shown (References > Manage: Choose File)")
        self._info("Linked drawings read again"
                   + (f" - the copy in the model renewed: {', '.join(fresh)}" if fresh else "")
                   + ("".join(f" - {n}" for n in notes))
                   + (f" - not found: {', '.join(missing)}" if missing else "")
                   + (f" - cannot be read: {', '.join(bad)}" if bad else ""))

    def reference_show_window(self, on: bool = True):
        self.viewport.set_references_hidden(not on)
        n = len(cadref.references_of(self.doc.model))
        self._info(("References shown" if on else "References hidden") + " in this window" +
                   ("" if n else " (there is none yet)"))
