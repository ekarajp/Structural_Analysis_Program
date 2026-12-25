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
from .numbers import get_number, parse_number, set_number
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


def confirm_source(parent, name: str, now: dict, path: str, reading: dict, unit: str) -> bool:
    """Before a reference takes another file: both are shown - path, size on disk, check code,
    size in the model - and the person says yes.  The same file chosen again (a reload): no
    question."""
    new = cadref.file_fingerprint(path)
    if (now.get("path") and os.path.normcase(os.path.abspath(now["path"])) == os.path.normcase(os.path.abspath(path))
            and now.get("sha256") and now["sha256"] == new.get("sha256") and not now.get("disk_sha")):
        return True
    if not new or (reading and reading.get("sha256") and reading["sha256"] != new["sha256"]):
        QtWidgets.QMessageBox.warning(parent, "Choose File", "Drawing missing or changed. Choose it again.")
        return False
    reading = reading or {}
    which = reading.get("default", "follow")
    after = reading.get("sizes", {}).get(which)
    settings = reading.get(which) or {}
    new.update(unit=settings.get("unit", now.get("unit")), scale=settings.get("scale", now.get("scale")))
    B = QtWidgets.QMessageBox
    box = B(B.Question, "Choose File", f"Reference {name}: use another drawing?", B.NoButton, parent)
    box.setTextFormat(QtCore.Qt.PlainText)
    box.setInformativeText("Now: " + cadref.source_text(now, unit) + "\n\nNew: "
                           + cadref.source_text({**new, "size": after}, unit))
    yes = box.addButton("Use This File", B.AcceptRole)
    box.addButton(B.Cancel)
    box.setDefaultButton(B.Cancel)
    box.exec()
    return box.clickedButton() is yes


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
    cancelled ("cancel"): that reference is not reloaded - its unit, size and the copy in
    the model stay as they were (Cancel was taken as "Keep as it was", which reads the
    new file in the old unit: a drawing in m kept in mm became 1000 times smaller)."""
    choices: Dict[str, str] = {}
    notes: List[str] = []
    for nm, r in readings.items():
        c = ask_reading(parent, title, nm, r, unit)
        if c is None:
            choices[nm] = "cancel"
            notes.append(f"{nm}: not reloaded (cancelled) - shown as before; reload it again to choose")
            continue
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


def row_unit_scale(lead: bool, d, lead_d, unit: str, scale: float, pdf: bool, same: bool) -> Tuple[str, float]:
    """(unit, scale) of a file of several imported at once.  The one shown: as set in the
    form (or as the drawing it takes the place of).  A sheet: mm at the plot scale it
    states.  A DXF: the unit it states - unless it states the same as the one shown, whose
    unit the user may have corrected (then that correction); a file that states none: the
    unit of the one shown."""
    if lead or same:
        return unit, scale
    if pdf:
        return "mm", float(getattr(d, "plot_scale", None) or scale)
    own, lead_own = getattr(d, "unit", None), getattr(lead_d, "unit", None)
    if not own or own == lead_own:
        return unit, scale
    return own, scale


def row_unit_text(d) -> str:
    if isinstance(d, str):
        return ""
    if getattr(d, "source", None) == "pdf":
        return f"1:{d.plot_scale:g}" if getattr(d, "plot_scale", None) else "1:? (as the one shown)"
    return d.unit if getattr(d, "unit", None) else "? (as the one shown)"


class PlaceReferenceDialog(QtWidgets.QDialog):
    """References > Place Drawing: the drawing unit of a DXF file / the page and plot scale
    of a PDF sheet (with the size it gives), where it goes (plans of stories / an
    elevation), how it is positioned and kept, its layers."""

    def __init__(self, model, path: str, dwg: Drawing, view: str = "plan", story: Optional[str] = None,
                 ordinate: float = 0.0, near_model: bool = True, parent=None,
                 read_page: Optional[Callable[[int], Drawing]] = None, plot_scale: Optional[float] = None,
                 files: Sequence[str] = (), edit=None):
        super().__init__(parent)
        self.setWindowTitle(PLACE_TITLE)
        self.model, self.dwg, self.path = model, dwg, path
        self.is_pdf = dwg.source == "pdf"
        # several files (a plan a story, an elevation a grid line): a row each - matched to the
        # stories by their names -, the one shown is the one placed by points, the others go
        # where it goes (one undo step)
        self.files = [os.path.normpath(f) for f in files] if len(files) > 1 else []
        self.multi = bool(self.files)
        self._dwgs: Dict[tuple, object] = {(os.path.normpath(path), int(dwg.page)): dwg}
        self._shown = (os.path.normpath(path), int(dwg.page))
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
        name = QtWidgets.QLabel(os.path.basename(path) if not self.multi else
                                f"{len(self.files)} files - a row each under Place on")
        name.setToolTip(path if not self.multi else "\n".join(self.files))
        form.addRow("File" if not self.multi else "Files", name)
        self.page = QtWidgets.QSpinBox()
        self.page.setRange(1, max(1, int(dwg.pages)))
        self.page.setValue(int(dwg.page))
        self.page.setSuffix(f"  of {dwg.pages}")
        self.page.setKeyboardTracking(False)
        if self.is_pdf and dwg.pages > 1 and not self.multi:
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
        self.y_at, self.x_at = QtWidgets.QLineEdit("0"), QtWidgets.QLineEdit("0")
        if view in ("xz", "yz"):
            set_number(self.y_at if view == "xz" else self.x_at, ordinate * k, "g")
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
        if self.multi:  # (a row each file: the story - the grid line - it is for)
            self.on_plan.setText("Plans of the stories")
            self.on_xz.setText("Elevations X-Z at the grid lines along X")
            self.on_yz.setText("Elevations Y-Z at the grid lines along Y")
            for w in (self.stories, self.y_at, self.x_at, self.grid_xz, self.grid_yz):
                w.hide()
            for lab in where.findChildren(QtWidgets.QLabel):
                lab.hide()
            self.rows_table = QtWidgets.QTableWidget(0, 5)
            self.rows_table.setHorizontalHeaderLabels(["Use", "File", "Page", "Story", "Unit / scale"])
            self.rows_table.verticalHeader().hide()
            self.rows_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
            self.rows_table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
            self.rows_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
            self.rows_table.setTabKeyNavigation(False)  # (read only: Tab goes on to the next field, the arrows move in it)
            self.rows_table.horizontalHeader().setStretchLastSection(True)
            self.rows_table.setMinimumHeight(150)
            self.rows_table.setToolTip("The story (grid line) of each file - matched by the names of the files; "
                                       "click a row to see that drawing on the right (the one shown is the one "
                                       "placed by points: the others go where it goes)")
            g.addWidget(self.rows_table, 4, 0, 1, 4)
            self.rows_note = QtWidgets.QLabel()
            self.rows_note.setWordWrap(True)
            g.addWidget(self.rows_note, 5, 0, 1, 4)
            if view not in ("xz", "yz"):
                self.on_plan.setChecked(True)
            self._fill_rows()
            self.rows_table.currentCellChanged.connect(lambda r, _c, _r0, _c0: self._show_row(r))
            self.rows_table.itemChanged.connect(self._row_ticked)
            for r in (self.on_plan, self.on_xz, self.on_yz):
                r.toggled.connect(lambda on: on and self._fill_rows())
        # what belongs to a choice not made is greyed: only the one ticked can be filled in
        for r in (self.on_plan, self.on_xz, self.on_yz):
            r.toggled.connect(lambda _on: self._where_enabled())
        self._where_enabled()
        lay.addWidget(where)

        # ---- position
        # (three ways only: by the points picked - the usual way -, where a drawing imported before
        # is - the other plans of the project -, or the drawing's own coordinates - a drawing
        # drawn in the coordinates of the model; a reference edited: where it is, in numbers, too)
        pos = QtWidgets.QGroupBox("Position")
        v = QtWidgets.QVBoxLayout(pos)
        self.edit_ref = edit
        self.pos_keep = QtWidgets.QRadioButton("Where it is - or at these numbers:")
        self.pos_keep.setToolTip("Where the drawing's own 0, 0 lies in the model and how far it is turned - "
                                 "type other numbers to move / turn it exactly")
        keep_row = QtWidgets.QHBoxLayout()
        self.keep_x, self.keep_y, self.keep_angle = QtWidgets.QLineEdit(), QtWidgets.QLineEdit(), QtWidgets.QLineEdit()
        for w in (self.keep_x, self.keep_y, self.keep_angle):
            w.setMaximumWidth(90)
        u_lbl, v_lbl = {"xz": ("X", "Z"), "yz": ("Y", "Z")}.get(getattr(edit, "view", "plan"), ("X", "Y"))
        keep_row.addSpacing(22)
        for lab, w in ((f"0, 0 of the drawing at {u_lbl}", self.keep_x), (v_lbl, self.keep_y)):
            keep_row.addWidget(QtWidgets.QLabel(lab))
            keep_row.addWidget(w)
        keep_row.addWidget(QtWidgets.QLabel(unit))
        keep_row.addWidget(QtWidgets.QLabel("  turned"))
        keep_row.addWidget(self.keep_angle)
        keep_row.addWidget(QtWidgets.QLabel("\u00b0"))
        keep_row.addStretch(1)
        self._keep_widgets = [self.keep_x, self.keep_y, self.keep_angle]
        v.addWidget(self.pos_keep)
        v.addLayout(keep_row)
        if edit is not None:
            at = edit.to_plane((0.0, 0.0), model.units.length)
            # (shown rounded, kept to the last digit while left as they are: OK changes nothing)
            set_number(self.keep_x, at[0] * k, ".10g")
            set_number(self.keep_y, at[1] * k, ".10g")
            set_number(self.keep_angle, edit.rotation, ".10g")
        else:
            self.pos_keep.hide()
            for i in range(keep_row.count()):
                w = keep_row.itemAt(i).widget()
                if w is not None:
                    w.hide()
        self.pos_pick = QtWidgets.QRadioButton("By points: picked on the drawing (right), then clicked in the model")
        self.pos_pick.setToolTip("Point 1 is offered at first (the dashed mark on the drawing): click a point to move "
                                 "it, a second to turn the drawing by; after OK click where they are in the model (Esc "
                                 "there: left where it is).")
        self.pos_own = QtWidgets.QRadioButton("The drawing's own coordinates (its 0, 0 at the model's 0, 0)", self)
        # the same place as a drawing placed before (the plans of one project are drawn in the
        # same coordinates: aligned once, the others go where it is)
        self.pos_same = QtWidgets.QRadioButton("The same place as")
        self.same_as = QtWidgets.QComboBox()
        kind = "pdf" if self.is_pdf else "dxf"
        for r in getattr(model, "references", {}).values():
            if cadref.kind_of(r) == kind and (edit is None or r.name != edit.name):
                self.same_as.addItem(f"{r.name}  ({r.source_label()})", r.name)
        # (a new drawing: by points at first; one edited: where it is - Apply then moves nothing, 2026-11-30)
        (self.pos_keep if edit is not None else self.pos_pick).setChecked(True)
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
        for r in (self.pos_pick, self.pos_own, self.pos_same, self.pos_keep):
            r.toggled.connect(lambda _on: self._position_enabled())
        self._position_enabled()
        lay.addWidget(pos)

        # ---- how it is kept
        keep = QtWidgets.QGroupBox("Keep the drawing", self)
        keep.setVisible(edit is None)  # (a reference edited: Linked / Embedded in Manage References)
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
        if edit is not None:
            self._as_edited(edit)
        self.preview.set_drawing(dwg, self.layers.off(), self.metres_per_unit())
        self._size()
        self._click_mode("pick" if self.pos_pick.isChecked() else "measure")
        screen = self.screen().availableGeometry() if self.screen() is not None else QtCore.QRect(0, 0, 1280, 800)
        self.resize(min(1180, screen.width() - 40), min(720, screen.height() - 70))  # (also on a small screen)

    def _as_edited(self, ref):
        """Edit Reference: the form as the reference is (where it is on, its unit / scale,
        its layers)."""
        self.setWindowTitle(f"Edit Reference {ref.name} - {ref.source_label()}")
        (self.on_xz if ref.view == "xz" else self.on_yz if ref.view == "yz" else self.on_plan).setChecked(True)
        if ref.view == "plan":
            for i in range(self.stories.count()):
                it = self.stories.item(i)
                it.setCheckState(QtCore.Qt.Checked if it.text() in ref.stories else QtCore.Qt.Unchecked)
        else:
            set_number(self.y_at if ref.view == "xz" else self.x_at, ref.level * self._k, ".10g")
        if self.is_pdf:
            set_number(self.plot, ref.scale, "g")
            self.plot_note.setText("(as set)")
        else:
            i = self.unit.findData(ref.unit)
            if i >= 0:
                self.unit.setCurrentIndex(i)
            self._extra = float(ref.scale or 1.0)
            self.unit_note.setText("(as set)")
        self.layers.set_off(ref.layers_off)
        self._hatch_offer(self.dwg)
        self._layers_changed()
        self.buttons.button(QtWidgets.QDialogButtonBox.Ok).setText("Apply")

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
            set_number(self.plot, float(f"{self.plot_scale() * ratio:.6g}"), "g")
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
        set_number(self.plot, told or remembered or 100.0, "g")
        self.plot_note.setText(scales_note(self.dwg) or ("(from the file)" if told else
                               "(the file does not say: read a dimension on the picture and measure it)"))

    def plot_scale(self) -> float:
        text = self.plot.text().strip()
        v = parse_number(text.split(":")[-1]) if ":" in text else get_number(self.plot)  # ("1:100" typed whole)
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
            self._shown = (self._shown[0], int(number))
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
        self._show_drawing(dwg)

    def _show_drawing(self, dwg: Drawing, keep_scale: bool = False):
        """Another drawing on the right (a page of the PDF, another file of the rows): its
        lines, sheet and layers."""
        typed = self.plot.text()
        self.dwg = dwg
        self.info.setText(drawing_text(dwg))
        self.sheet.setText(sheet_text(dwg))
        if self.is_pdf:
            if dwg.plot_scale and not keep_scale:
                self._offer_scale()
            else:
                self.plot.setText(typed)
                if not dwg.plot_scale:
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

    # ---- several files: a row each
    def _targets(self) -> List[Tuple[str, str, float]]:
        """[(key, name, value)]: the stories (from the top) or the grid lines the rows go to."""
        view = "plan" if self.on_plan.isChecked() else "xz" if self.on_xz.isChecked() else "yz"
        return cadref.story_rows(self.model) if view == "plan" else cadref.grid_rows(self.model, view)

    def _drawing(self, path: str, page: int = 1):
        """The drawing of a file (page) of the rows, read once; a string: why it cannot be."""
        key = (os.path.normpath(path), int(page))
        if key not in self._dwgs:
            try:
                self._dwgs[key] = cadref.read_drawing(path, int(page))
            except DxfError as exc:
                self._dwgs[key] = str(exc)
        return self._dwgs[key]

    def _fill_rows(self):
        """A row a file: its story (grid line) matched by its name (cadref.guess_rows)."""
        t = self.rows_table
        targets = self._targets()
        plan = self.on_plan.isChecked()
        t.setHorizontalHeaderLabels(["Use", "File", "Page", "Story" if plan else "Grid line", "Unit / scale"])
        got = cadref.guess_rows([(k, n) for k, n, _v in targets], self.files, "plan" if plan else "grid")
        by_file = {os.path.normpath(f): key for key, (f, _pg) in got.items()}
        keep = t.currentRow()
        t.blockSignals(True)
        t.setRowCount(0)
        for r, f in enumerate(self.files):
            t.insertRow(r)
            use = QtWidgets.QTableWidgetItem()
            use.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
            t.setItem(r, 0, use)
            it = QtWidgets.QTableWidgetItem(os.path.basename(f))
            it.setToolTip(f)
            it.setData(QtCore.Qt.UserRole, f)
            t.setItem(r, 1, it)
            d = self._drawing(f, 1)
            page = QtWidgets.QSpinBox()
            page.setRange(1, int(getattr(d, "pages", 1)) if not isinstance(d, str) else 1)
            page.setEnabled(page.maximum() > 1)
            page.setKeyboardTracking(False)
            page.valueChanged.connect(lambda _v, row=r: self._row_page(row))
            t.setCellWidget(r, 2, page)
            box = QtWidgets.QComboBox()
            box.addItem("(choose)", None)
            for key, name, v in targets:
                box.addItem(name if plan else f"{name}   ({'Y' if self.on_xz.isChecked() else 'X'} = "
                            f"{v * self._k:g} {self._shown_unit})", key)
            i = box.findData(by_file.get(os.path.normpath(f)))
            box.setCurrentIndex(max(0, i))
            box.currentIndexChanged.connect(lambda _i, row=r: self._row_target(row))
            t.setCellWidget(r, 3, box)
            use.setCheckState(QtCore.Qt.Checked if (i > 0 and not isinstance(d, str)) else QtCore.Qt.Unchecked)
            ut = QtWidgets.QTableWidgetItem(row_unit_text(d))
            ut.setToolTip("Each file is imported in the unit it states (a sheet: at its own plot scale); "
                          "a file that states none takes the unit of the file shown on the right")
            t.setItem(r, 4, ut)
            if isinstance(d, str):
                use.setFlags(QtCore.Qt.ItemIsEnabled)
                it.setText(f"{os.path.basename(f)}  (cannot be read: {d})")
        t.resizeColumnsToContents()
        t.blockSignals(False)
        row = keep if 0 <= keep < t.rowCount() else 0
        t.setCurrentCell(row, 1)
        n = sum(1 for r in range(t.rowCount()) if t.cellWidget(r, 3).currentData() is not None)
        self.rows_note.setText(f"{n} of {len(self.files)} matched by their names - check them, choose the others; "
                               "the row shown on the right is placed by points, the others go where it goes"
                               if targets else ("The model has no stories." if plan else
                                                "The model has no grid lines in that direction."))

    def _row_ticked(self, it) -> None:
        """The file shown on the right unticked: another ticked file is shown (its points
        picked again) - the points picked on a file that is not imported would place the
        others (a drawing 1000 m away)."""
        if it is None or it.column() != 0 or it.checkState() == QtCore.Qt.Checked:
            return
        path, page = self._row_source(it.row())
        if (os.path.normpath(path), int(page)) != self._shown:
            return
        for r in range(self.rows_table.rowCount()):
            if self.rows_table.item(r, 0).checkState() == QtCore.Qt.Checked:
                self.rows_table.setCurrentCell(r, 1)  # (shows it: _show_row)
                return

    def _row_target(self, r: int):
        box = self.rows_table.cellWidget(r, 3)
        it = self.rows_table.item(r, 0)
        if box.currentData() is not None and (it.flags() & QtCore.Qt.ItemIsUserCheckable):
            it.setCheckState(QtCore.Qt.Checked)

    def _row_page(self, r: int):
        if r == self.rows_table.currentRow():
            self._show_row(r)

    def _row_source(self, r: int) -> Tuple[str, int]:
        return self.rows_table.item(r, 1).data(QtCore.Qt.UserRole), self.rows_table.cellWidget(r, 2).value()

    def _show_row(self, r: int):
        """The drawing of row ``r`` on the right (the one placed by points)."""
        if not self.multi or r < 0 or r >= self.rows_table.rowCount():
            return
        path, page = self._row_source(r)
        d = self._drawing(path, page)
        if isinstance(d, str) or (os.path.normpath(path), int(page)) == self._shown:
            return
        self._shown = (os.path.normpath(path), int(page))
        self.path = path
        prev = self.dwg
        # the file shown in its own unit / plot scale (as it is imported: row_unit_scale) - a
        # correction made to the one before kept when this one states the same
        own_scale = self.is_pdf and d.plot_scale and d.plot_scale != getattr(prev, "plot_scale", None)
        self._show_drawing(d, keep_scale=not own_scale)
        if not self.is_pdf and d.unit and d.unit != getattr(prev, "unit", None) and d.unit in UNIT_NAMES:
            self.unit.setCurrentIndex(UNIT_NAMES.index(d.unit))
        # (points picked on the file shown before are in its coordinates: picked again here)
        if self.preview.picked_places():
            self.preview.clear_places()
        self._places_changed()

    def rows(self) -> List[dict]:
        """[{path, page, key, name, value, drawing, lead}] of the rows ticked with a story
        (grid line).  ValueError: what is wrong."""
        out = []
        targets = {k: (n, v) for k, n, v in self._targets()}
        for r in range(self.rows_table.rowCount()):
            if self.rows_table.item(r, 0).checkState() != QtCore.Qt.Checked:
                continue
            key = self.rows_table.cellWidget(r, 3).currentData()
            path, page = self._row_source(r)
            if key is None:
                raise ValueError(f"Choose the {'story' if self.on_plan.isChecked() else 'grid line'} of "
                                 f"{os.path.basename(path)} (or untick it).")
            d = self._drawing(path, page)
            if isinstance(d, str):
                raise ValueError(f"{os.path.basename(path)}: {d}")
            n, v = targets.get(key, (key, 0.0))
            out.append({"path": path, "page": int(page), "key": key, "name": n, "value": v, "drawing": d,
                        "lead": (os.path.normpath(path), int(page)) == self._shown})
        if not out:
            raise ValueError("Tick a file and choose its story (grid line).")
        if not any(o["lead"] for o in out):
            # (the file shown - whose points were picked - is not imported: its points place nothing)
            if self.pos_pick.isChecked():
                raise ValueError("The file shown on the right is not ticked: click a ticked file in the list "
                                 "and pick its points.")
            out[0]["lead"] = True
        return out

    def layers_for(self, dwg: Drawing) -> List[str]:
        """The layers off of another drawing of the rows: its own as read, with those turned
        off (on) in the one shown turned off (on) too."""
        mine = set(self.layers.off())
        read = set(self.dwg.layers_off)
        off, on = mine - read, read - mine
        return sorted((set(dwg.layers_off) | off) - on)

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
        rows = self.rows() if self.multi else None
        if rows is not None:  # (each row its story / grid line)
            lead = next(o for o in rows if o["lead"])
            stories = [lead["key"]] if view == "plan" else []
            level = lead["value"] if view != "plan" else 0.0
        elif view == "plan":
            if self.stories.count() and not stories:
                raise ValueError("Tick the story (or stories) whose plan shows the drawing.")
        else:
            try:
                level = get_number(self.y_at if view == "xz" else self.x_at) / self._k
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
                "embed": self.embed.isChecked(), "layers_off": self.layers.off(), "same_as": same, "pick": pick,
                "rows": rows, "keep": self._keep_values()}

    def _keep_values(self) -> Optional[Tuple[float, float, float]]:
        """Edit Reference, Where it is: (u, v of the drawing's 0, 0 in model units, angle)."""
        if self.edit_ref is None or not self.pos_keep.isChecked():
            return None
        try:
            return (get_number(self.keep_x) / self._k, get_number(self.keep_y) / self._k,
                    get_number(self.keep_angle))
        except ValueError:
            raise ValueError("Type where the drawing's 0, 0 is and how far it is turned as numbers.") from None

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
        for w in getattr(self, "_keep_widgets", ()):
            w.setEnabled(self.pos_keep.isChecked())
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
            set_number(field, v * self._k, ".12g")
            radio.setChecked(True)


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
        self.table.setTabKeyNavigation(False)  # (read only: Tab goes on to the next field, the arrows move in it)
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
        self.b_add.setToolTip("One file - or several (a plan a story): a row each, placed together")
        self.b_edit = QtWidgets.QPushButton("Edit...")
        self.b_edit.setToolTip("The import form again, as this reference is: where it is shown, its unit / scale "
                               "(a length measured), its layers, where it lies (in numbers, by points, the same "
                               "place as another) - also a double click on its row")
        self.b_del = QtWidgets.QPushButton("Delete")
        self.b_reload = QtWidgets.QPushButton("Reload")
        self.b_relink = QtWidgets.QPushButton("Choose File...")
        self.b_zoom = QtWidgets.QPushButton("Zoom To")
        for b, fn in ((self.b_add, self._add), (self.b_edit, self._edit), (self.b_del, self._delete),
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
        self.source_details = QtWidgets.QPlainTextEdit()
        self.source_details.setReadOnly(True)
        self.source_details.setTabChangesFocus(True)
        self.source_details.setAccessibleName("Selected drawing source, units and check code")
        self.source_details.setFixedHeight(4 * self.source_details.fontMetrics().lineSpacing() + 12)
        self.c_top = QtWidgets.QCheckBox("Drawn over the model (not hidden by extruded sections)")
        self.c_texts = QtWidgets.QCheckBox("Its texts are drawn")
        self.color = QtWidgets.QComboBox()
        for key, label in COLOR_CHOICES:
            self.color.addItem(label, key)
        self.strength = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.strength.setRange(10, 100)
        self.strength.setSingleStep(5)
        self.size = QtWidgets.QLabel()
        self.c_link = QtWidgets.QCheckBox("Linked to the file")
        self.c_embed = QtWidgets.QCheckBox("Embedded (a copy in the model file)")
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        f.addRow(self.source_details)
        for w in (self.c_visible, self.c_snap, self.c_top, self.c_texts):
            f.addRow(w)
        f.addRow("Colour", self.color)
        f.addRow("Strength", self.strength)
        f.addRow("Size", self.size)
        f.addRow(self.c_link)
        f.addRow(self.c_embed)
        f.addRow(self.status)
        lay.addWidget(self.props, 2)

        self.c_visible.clicked.connect(lambda on: self._set(visible=bool(on)))
        self.c_snap.clicked.connect(self._toggle_snap)
        self.c_top.clicked.connect(lambda on: self._set(on_top=bool(on)))
        self.c_texts.clicked.connect(lambda on: self._set(texts=bool(on)))
        self.color.activated.connect(self._color)
        self.strength.sliderReleased.connect(lambda: self._set(strength=self.strength.value() / 100.0))
        self.strength.actionTriggered.connect(lambda _a: QtCore.QTimer.singleShot(0, self, self._strength_key))
        self.c_link.clicked.connect(self._storage)
        self.c_embed.clicked.connect(self._storage)
        self.table.cellDoubleClicked.connect(lambda _r, _c: self._edit())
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
                    # (which file it is, not only its name: path, size, check code, unit, size - P-C)
                    info = cadref.source_info(ref, m, mp)
                    it.setData(QtCore.Qt.UserRole, self._identity(info))
                    tip = cadref.source_text(info, m.units.length) if kind != "missing" \
                        else f"(not found: {ref.path or ref.rel_path})"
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
        for b in (self.b_edit, self.b_del, self.b_reload, self.b_relink, self.b_zoom):
            b.setEnabled(on)
        if not on:
            self.status.setText("")
            self.size.setText("")
            self.source_details.clear()
            self._preview_of = None
            self.preview.set_drawing(None)
            return
        m = self.doc.model
        source = self.table.item(self.table.currentRow(), 1)
        self.source_details.setPlainText(source.toolTip())
        self.c_visible.setChecked(ref.visible)
        self.c_snap.setChecked(ref.snap)
        self.c_top.setChecked(ref.on_top)
        self.c_texts.setChecked(getattr(ref, "texts", True))
        mode = ref.color if ref.color in ("gray", "layers") else "custom"
        self.color.setCurrentIndex([k for k, _ in COLOR_CHOICES].index(mode))
        self.strength.setValue(int(round(ref.strength * 100)))
        self.c_link.setChecked(bool(ref.path or ref.rel_path))
        self.c_embed.setChecked(bool(ref.embedded))
        dwg, why = cadref.drawing_of(ref, m, getattr(self.doc, "path", None))
        self.b_edit.setEnabled(dwg is not None)
        pdf = dwg.source == "pdf" if dwg is not None else ref.source_label().lower().endswith(".pdf")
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
            self.size.setText(f"{w * f:,.2f} x {h * f:,.2f} m   (" + (f"1:{ref.scale:g}" + (
                f", page {ref.page}" if dwg.pages > 1 else "") if pdf else f"in {ref.unit}" + (
                f" x {ref.scale:.5g}" if abs(ref.scale - 1.0) > 1e-9 else "")) + ")")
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

    @staticmethod
    def _identity(info):
        return (info.get("kind"), info.get("path"), info.get("sha256"), info.get("unit"), info.get("scale"))

    def _toggle_snap(self, on):
        ref = self._ref()
        if not ref:
            return
        if on:
            info = cadref.source_info(ref, self.doc.model, getattr(self.doc, "path", None))
            prior = self.table.item(self.table.currentRow(), 1).data(QtCore.Qt.UserRole)
            if (info.get("kind") == "missing" or info.get("disk_sha") or not info.get("sha256")
                    or self._identity(info) != tuple(prior or ())):
                self.refresh(ref.name)
                QtWidgets.QMessageBox.warning(self, "Snap to it",
                                              "The source is missing or changed. Reload and check the drawing "
                                              "before enabling snap.")
                return
        self._set(snap=bool(on))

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

    def _storage(self):
        name = self.current()
        if name:
            self._try(lambda: cadref.set_storage(self.doc, name, self.c_link.isChecked(), self.c_embed.isChecked(),
                                                 getattr(self.doc, "path", None)))
            self.refresh(name)

    def _edit(self):
        """Edit: the import form again for the reference selected (this list waits; when
        points are to be clicked in the model it closes - they follow)."""
        name = self.current()
        if not name:
            return
        done = self.window_.reference_edit(name, parent=self)
        if done == "put":
            self.put_after = name
            self.accept()
            return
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
            cancelled = [n for n, c in choices.items() if c == "cancel"]
            cadref.keep_old_readings(self.doc, readings, cancelled, path)
            # (linked + embedded: the copy follows the file; with what the new version says - one undo step)
            if ref.name not in cancelled:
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
        if not confirm_source(self, name, cadref.source_info(ref, self.doc.model, mp), path, got["r"], lu):
            return  # (another drawing: used for drawing and snapping only once it is confirmed)
        choice = ask_reading(self, self.windowTitle(), name, got["r"], lu)
        if choice is None:
            return
        if self._try(lambda: cadref.relink(self.doc, name, path, mp, choice,
                                            expected_sha256=got["r"]["sha256"])):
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
            "ref.manage": self.reference_manage,
            "ref.move": lambda: self.reference_tool("ref_move"),
            "ref.rotate": lambda: self.reference_tool("ref_rotate"),
            "ref.edit": self.reference_edit,
            "ref.undo": self.reference_undo,
            "ref.redo": self.reference_redo,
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
        # each drawing of the active window shown / hidden on its own (a submenu that stays open)
        self.act_ref_here = QtGui.QAction("Drawings in This Window", self)
        self.ref_here_menu = QtWidgets.QMenu("Drawings in This Window", self)
        self.ref_here_menu.aboutToShow.connect(lambda: self.fill_drawings_here(self.ref_here_menu, manage=False))
        self.act_ref_here.setMenu(self.ref_here_menu)
        self.act_ref_here.setToolTip("Show / hide each drawing of the active window - or only one of them")
        return {"ref.show_window": self.act_ref_show, "ref.snap": self.snap_actions["cad"],
                "ref.here": self.act_ref_here}

    def drawings_here(self, vp=None) -> List[str]:
        """The references of the window's plan / elevation - shown or hidden."""
        vp = vp or self.viewport
        if vp is None or vp.config.kind == "3d":
            return []
        pl = vp.plane()
        m = self.doc.model
        tol = max(m.options.merge_tolerance, 1e-6) * 10
        return [r.name for r in cadref.references_of(m).values()
                if cadref.replace(r, visible=True).shown_on(pl.kind, pl.value, pl.story, tol, m.stories)]

    def set_drawings_shown(self, shown: Dict[str, bool], title: str = "Show Reference") -> None:
        """Each drawing named shown (True) or hidden - one step; a window that hid all its
        drawings shows them again when one is to be shown."""
        m = self.doc.model
        change = {n: bool(v) for n, v in shown.items() if n in m.references and m.references[n].visible != bool(v)}
        if any(shown.values()) and getattr(self.viewport, "references_hidden", False):
            self.viewport.set_references_hidden(False)
            self.sync_reference_actions()
            self.viewport._sync_ref_button()
        if not change:
            return

        def mutate(model):
            for n, v in change.items():
                model.references[n].visible = v
        self.doc.edit_design(mutate, "references")
        self.references_redraw()

    def set_drawings_here(self, shown: Dict[str, bool], vp=None) -> None:
        """Drawings in This Window: each drawing named shown (True) or hidden in window ``vp``
        only - the other windows (the plan of another story the same drawing is on) and the
        model are not changed (was: hidden in every window, the model changed).  A drawing
        hidden everywhere (Manage References: Shown) ticked here is shown again everywhere."""
        vp = vp or self.viewport
        m = self.doc.model
        off = set(getattr(vp, "refs_off", ()))
        everywhere = {}
        for n, v in shown.items():
            if n not in m.references:
                continue
            if v:
                off.discard(n)
                if not m.references[n].visible:
                    everywhere[n] = True
            else:
                off.add(n)
        vp.refs_off = frozenset(off)
        if any(shown.values()) and getattr(vp, "references_hidden", False):
            vp.set_references_hidden(False)
            self.sync_reference_actions()
        if everywhere:
            self.set_drawings_shown(everywhere)
        vp._ref_snap = None
        vp._ref_sig = None
        vp.invalidate("references")
        vp._sync_ref_button()

    def fill_drawings_here(self, menu: QtWidgets.QMenu, vp=None, manage: bool = True) -> None:
        """A row a drawing of the active window (``vp``: of that window): ticked = shown (the
        menu stays open to tick several), "Only" = it alone; then all shown / all hidden."""
        menu.clear()
        vp = vp or self.viewport
        names = self.drawings_here(vp)
        m = self.doc.model
        if not names:
            a = menu.addAction("No drawing on this plan / elevation" if vp.config.kind != "3d" else
                               "Open a plan / elevation window")
            a.setEnabled(False)
            return
        if getattr(vp, "references_hidden", False):
            a = menu.addAction("(all hidden in this window - Show in This Window, Ctrl+Alt+R)")
            a.setEnabled(False)
        boxes = {}
        for n in names:
            r = m.references[n]
            row = QtWidgets.QWidget()
            h = QtWidgets.QHBoxLayout(row)
            h.setContentsMargins(8, 2, 6, 2)
            c = QtWidgets.QCheckBox(f"{n}   {r.source_label()}")
            c.setChecked(bool(r.visible) and n not in getattr(vp, "refs_off", ()))
            c.setToolTip("Ticked: shown in this window (the other windows keep their own; References > "
                         "Manage References: Shown hides it in every window)")
            only = QtWidgets.QToolButton()
            only.setText("Only")
            only.setToolTip(f"Show {n} alone - the other drawings here hidden")
            h.addWidget(c, 1)
            h.addWidget(only)
            wa = QtWidgets.QWidgetAction(menu)
            wa.setDefaultWidget(row)
            menu.addAction(wa)
            boxes[n] = c
            c.toggled.connect(lambda on, n=n: self.set_drawings_here({n: on}, vp))
            only.clicked.connect(lambda _=False, n=n: (self.set_drawings_here({k: k == n for k in names}, vp),
                                                      [b.setChecked(k == n) for k, b in boxes.items()]))
        menu.addSeparator()
        menu.addAction("Show All Here", lambda: self.set_drawings_here({k: True for k in names}, vp))
        menu.addAction("Hide All Here", lambda: self.set_drawings_here({k: False for k in names}, vp))
        if manage:  # (not in the References menu's own list: Manage References is just below it there)
            menu.addAction("Manage References...", lambda: self.reference_manage())

    def reference_here_popup(self) -> None:
        """The Drawings in This Window list at the mouse."""
        menu = QtWidgets.QMenu(self)
        menu.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        self.fill_drawings_here(menu)
        menu.popup(QtGui.QCursor.pos())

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

    def _window_for(self, spec: dict):
        """A window of the plan of the story / the elevation of a reference to be placed,
        turned there (the active one when it is of that kind).  Of the open windows (24 Dec 2026: a closed one was
        taken, and the drawing went where nobody saw it); none of that kind: the active one is turned."""
        view = spec.get("view", "plan")
        vp = self.viewport if self.viewport.config.kind == view else \
            next((w for w in self.views.visible_viewports() if w.config.kind == view), None)
        if vp is None:
            vp = self.viewport if self.viewport.config.kind != "3d" else \
                next((w for w in self.views.visible_viewports() if w.config.kind != "3d"), self.viewport)
        if view == "plan":
            st = (spec.get("stories") or [None])[0]
            if st:
                vp.set_view("plan", story=st)
            elif spec.get("level") is not None:
                vp.set_view("plan", z=float(spec.get("level") or 0.0))
        else:
            vp.set_view(view, ordinate=spec.get("level", 0.0))
        return vp

    def reference_place_files(self, files: Sequence[str]) -> Optional[str]:
        """Files dropped on the window: Import Drawing with them (several: one form, a row each).
        Returns the reference made (several: the one placed by points)."""
        files = list(files)
        return self.reference_place(path=files if len(files) > 1 else files[0]) if files else None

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
        files: List[str] = []
        if isinstance(path, (list, tuple)):  # (several files dropped / chosen)
            files, path = list(path), None
        elif not (isinstance(path, str) and path):  # (a file dropped on the window comes with its path)
            files, _ = QtWidgets.QFileDialog.getOpenFileNames(parent or self, PLACE_TITLE, start or "", FILE_FILTER)
        if files:
            dwgs = [f for f in files if f.lower().endswith(".dwg")]
            files = [f for f in files if not f.lower().endswith(".dwg")]
            if dwgs and not files:
                path = dwgs[0]
            elif len(files) == 1:
                path, files = files[0], []
            elif files:
                kinds = {os.path.splitext(f)[1].lower() for f in files}
                if len(kinds) > 1:
                    QtWidgets.QMessageBox.information(parent or self, PLACE_TITLE,
                                                      "DXF drawings and PDF sheets have no place in common: import "
                                                      "the DXF files together, then the PDF files.")
                    return None
                path = files[0]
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
        return self._place_drawing(path, dwg, parent, start_align, files=files)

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

    def _place_drawing(self, path: str, dwg: Drawing, parent=None, start_align: bool = True,
                       files: Sequence[str] = ()) -> Optional[str]:
        """The Import Drawing form for ``path`` (or for several ``files``: a row each, the one
        shown placed by points, the others where it goes) and what it says done.  Returns the
        reference made (several: the one placed by points)."""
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
                                   read_page=lambda n: cadref.read_drawing(path, n), plot_scale=last, files=files)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return None
        v = dlg.values()
        dwg = dlg.dwg  # (another page of the PDF - another file of the rows - may have been chosen)
        path = dlg.path
        if pdf and settings is not None and v["scale"]:
            settings.setValue("references/plot_scale", float(v["scale"]))
        level = v["level"]
        if v["view"] == "plan" and not v["stories"]:
            level = pl.value if (pl is not None and kind == "plan") else 0.0
        # a window that shows it: the active one when it is a plan / elevation, else an open one of that kind, else the
        # active one turned to it
        target = vp if kind == v["view"] else self._window_for({"view": v["view"], "stories": v["stories"], "level": level})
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
        followers: List[str] = []
        try:
            if v.get("rows"):  # several files: all in one undo step, where the one shown goes
                specs = []
                lead_d = next(o["drawing"] for o in v["rows"] if o["lead"])
                for o in v["rows"]:
                    d = o["drawing"]
                    # each file in its own unit / plot scale (a file in m beside one in mm: 5 m
                    # stays 5 m, not 5 mm) - the one shown as set in the form
                    r_unit, r_scale = row_unit_scale(o["lead"], d, lead_d, unit, scale, pdf, src is not None)
                    # the same real point of the project as the base point of the one shown
                    k = cadref.physical_factor(unit, scale) / cadref.physical_factor(r_unit, r_scale)
                    sp = {"path": o["path"], "page": o["page"], "view": v["view"], "embed": v["embed"],
                          "link": v["link"], "origin": origin, "base": (base[0] * k, base[1] * k),
                          "rotation": rotation, "unit": r_unit, "scale": r_scale,
                          "layers_off": v["layers_off"] if o["lead"] else dlg.layers_for(d)}
                    if v["view"] == "plan":
                        sp["stories"] = [o["key"]]
                    else:
                        sp["level"] = o["value"]
                    specs.append(sp)
                made = cadref.add_references(self.doc, specs, PLACE_TITLE)
                k = next(i for i, o in enumerate(v["rows"]) if o["lead"])
                name = made[k]
                followers = [n for i, n in enumerate(made) if i != k]
                if v["align"] and followers:  # (put in place by points: the others follow it)
                    self.state.reference_followers = dict(getattr(self.state, "reference_followers", None) or {})
                    self.state.reference_followers[name] = followers
            else:
                name = cadref.add_reference(self.doc, path, v["view"], v["stories"], level, unit, v["embed"],
                                            v["link"], origin, base, v["layers_off"], page=v["page"], scale=scale,
                                            rotation=rotation)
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
        if followers:
            where = ", ".join(f"{n} ({o['name']})" for n, o in zip([name] + followers,
                                                                  [o for o in v["rows"] if o["lead"]] +
                                                                  [o for o in v["rows"] if not o["lead"]]))
            self._info(f"Imported: {where}" + (f" - click where point 1 of {name} is in the model: the others go "
                                               "with it" if v["align"] else ""))
        else:
            self._info(f"Reference {name}: {os.path.basename(path)} imported ({shown})"
                       + ("" if target is not None else " - open a plan / elevation window to see it"))
        self._place_wants_align = name if v["align"] else None  # (Manage > Import starts it once it is closed)
        self._place_pick = [tuple(q) for q in v["pick"]] if v.get("pick") else None
        if v["align"] and start_align and target is not None:
            if v.get("pick"):  # the points picked on the drawing: now where they are in the model
                self.state.reference_put = {name: [tuple(q) for q in v["pick"]]}
                self.reference_tool("ref_put", name)
            else:
                self.reference_tool("ref_move", name)  # (no point picked: moved into place in the model)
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
            self._info(f"Reference {name} is hidden - tick Shown (References > Manage References) to see it, "
                       "then zoom to it")
            return
        if ref.view == "plan" and ref.stories and not any(st in m.stories for st in ref.stories):
            self._info(f"Reference {name}: its story was deleted - choose one (References > Edit Reference) to "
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
        said = ""
        if getattr(vp, "references_hidden", False) or name in getattr(vp, "refs_off", ()):
            # hidden in this window: zoomed there it would show an empty place - shown here
            # again (only it, when all were hidden here) and said so
            if getattr(vp, "references_hidden", False):
                vp.refs_off = frozenset(set(self.drawings_here(vp)) - {name})
                vp.set_references_hidden(False)
                self.sync_reference_actions()
            else:
                vp.refs_off = frozenset(set(vp.refs_off) - {name})
            vp._ref_snap = None
            vp._ref_sig = None
            vp.invalidate("references")
            vp._sync_ref_button()
            said = f"Reference {name} was hidden in this window - shown again here"
        box = cadref.outline(ref, dwg, m.units.length)
        if box is None:
            return
        if said:
            self._info(said)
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
        self.state.reference_redraw = self.references_redraw  # (the drawing(s) a command works on stand out)
        if vp.config.kind != "3d":  # (the command starts on this window's plane - a plane taken over
            self.state.tool.set_plane(vp.plane())  # later would end it, and the points picked with it)
        self.state.set_tool(tool)

    def reference_undo(self) -> bool:
        """The last move / turn / resize of a drawing taken back, whatever was done after it
        (no menu item since 2026-12-02: Edit > Undo takes back every step in order)."""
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

    def reference_edit(self, name: Optional[str] = None, parent=None) -> Optional[str]:
        """References > Edit Reference: the import form again, as the reference is - where it
        is on, its unit / scale (a length measured), its layers, where it lies (in numbers, by
        points picked, the same place as another, its own coordinates).  One undo step.
        Returns "put" when clicks in the model are to follow (by points), "done", or None."""
        m = self.doc.model
        name = name if isinstance(name, str) and name else self._pick_reference("Edit Reference", parent)
        ref = cadref.references_of(m).get(name) if name else None
        if ref is None:
            return None
        mpath = getattr(self.doc, "path", None)
        dwg, why = cadref.drawing_of(ref, m, mpath)
        if dwg is None:
            QtWidgets.QMessageBox.warning(parent or self, "Edit Reference",
                                          f"{why}\n\nManage References > Choose File finds it again.")
            return None
        pdf = cadref.kind_of(ref) == "pdf"
        def pages(n, ref=ref):
            d, w = cadref.drawing_of(cadref.replace(ref, page=int(n)), m, mpath)
            if d is None:
                raise DxfError(w)
            return d
        read_page = pages if pdf else None
        dlg = PlaceReferenceDialog(m, cadref.linked_path(ref, mpath) or ref.path or ref.source_label(), dwg,
                                   ref.view, ref.stories[0] if ref.stories else None, ref.level, False,
                                   parent or self, read_page=read_page, plot_scale=ref.scale if pdf else None,
                                   edit=ref)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return None
        v = dlg.values()
        try:
            lu = m.units.length
            old = cadref.replace(cadref.references_of(self.doc.model)[name])
            src = cadref.references_of(self.doc.model).get(v["same_as"]) if v["same_as"] else None

            def mutate(model):
                r = model.references[name]
                r.view = v["view"]
                if v["view"] == "plan":
                    r.stories = list(v["stories"])
                    if r.stories and r.stories[0] in model.stories:
                        r.level = model.stories[r.stories[0]].elevation
                else:
                    r.stories = []
                    r.level = float(v["level"])
                r.page = int(v["page"])  # (another page of a sheet: its plot scale as the form had it)
                r.unit = v["unit"]
                r.scale = float(v["scale"])
                r.layers_off = list(v["layers_off"])
                if v["keep"] is not None:  # (where it is - or at the numbers typed)
                    x, y, ang = v["keep"]
                    r.base, r.origin, r.rotation = (0.0, 0.0), (float(x), float(y)), float(ang) % 360.0
                elif v["own"]:
                    r.base, r.origin, r.rotation = (0.0, 0.0), (0.0, 0.0), 0.0
                elif src is not None:
                    for k_, val in cadref.placement_of(src).items():
                        setattr(r, k_, val)
                elif v["pick"]:  # (stays where it is now; the clicks in the model put it in place)
                    p = v["pick"][0]
                    r.base, r.origin = tuple(p), tuple(old.to_plane(p, lu))
            cadref._edit(self.doc, mutate, f"Edit Reference {name}")
        except ModelError as exc:
            QtWidgets.QMessageBox.warning(parent or self, "Edit Reference",
                                          exc.message if hasattr(exc, "message") else str(exc))
            return None
        self.references_redraw()
        if v["pick"] and v["align"]:
            self.state.reference_put = {name: list(v["pick"])}
            if parent is None:
                self.reference_tool("ref_put", name)
            return "put"
        self._info(f"Reference {name} changed")
        return "done"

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
        put = getattr(dlg, "put_after", None)
        if put and put in self.doc.model.references:  # (Edit by points: the clicks in the model)
            self.reference_tool("ref_put", put)
            return
        then = getattr(dlg, "align_after", None)
        if then and then in self.doc.model.references:
            pick = getattr(self, "_place_pick", None)
            if pick:
                self.state.reference_put = {then: pick}
            self.reference_tool("ref_put" if pick else "ref_move", then)

    def reference_reload(self):
        m = self.doc.model
        if not cadref.references_of(m):
            self._info("No reference yet - References > Import Drawing")
            return
        path = getattr(self.doc, "path", None)
        readings = cadref.reload_check(self.doc, None, path)  # (every linked file read again)
        choices, notes = settle_reload(self, "Reload References", readings, m.units.length)
        cancelled = [n for n, c in choices.items() if c == "cancel"]
        cadref.keep_old_readings(self.doc, readings, cancelled, path)
        # (linked + embedded: the copies follow the files; with what the new versions say - one undo step;
        # a reload cancelled: that one left as it was)
        names = None if not cancelled else [n for n in cadref.references_of(m) if n not in cancelled]
        fresh = cadref.refresh_embedded(self.doc, names, path, cadref.changes_for(readings, choices))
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
        self.viewport._sync_ref_button()
        n = len(cadref.references_of(self.doc.model))
        self._info(("References shown" if on else "References hidden") + " in this window" +
                   ("" if n else " (there is none yet)"))
