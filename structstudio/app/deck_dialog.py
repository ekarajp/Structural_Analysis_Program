"""Define > Deck / Precast Sections: floors laid in panels - a metal deck with concrete over
it, or precast hollow core, solid plank or double-T units.

(Redone 16 Dec 2026, owner's asks.)  Two ways, nothing else to fill in:

* **Catalog** - pick the product (country, company, product, strands / deck, topping): its values
  are shown, not edited; its capacity is the manufacturer's load table at each span drawn (shown
  when the catalog has one).
* **Manual** - starts from the product picked; every value typed, a precast unit's strands too;
  its strength is computed (structstudio.design.precast) and shown as a table of spans.

A floor may be **not designed** (it only carries its weight - from its geometry - and its loads).
The topping's crack-control reinforcement is chosen and checked here (ACI 318-19 24.4.3).  The
symbols of the fields are drawn on the section."""
from __future__ import annotations

import copy
import math
from typing import Dict, Optional

from PySide6 import QtCore, QtGui, QtWidgets

from ..display_units import DisplayUnits
from ..model import deck as D
from ..model.base import ModelError
from ..model.properties import ShellSection

PRECAST = ("hollow_core", "solid_plank", "double_tee")
# (field, symbol, label, kinds) - the symbols are those drawn on the section
GEOMETRY = [
    ("width", "b", "Panel width", D.DECK_KINDS),
    ("h", "hr", "Rib depth", ("metal_deck",)),
    ("h", "h", "Unit depth", PRECAST),
    ("topping", "tc", "Concrete over the ribs", ("metal_deck",)),
    ("topping", "t", "Topping", PRECAST),
    ("rib_top", "bt", "Rib width, top", ("metal_deck",)),
    ("rib_bottom", "bb", "Rib width, bottom", ("metal_deck",)),
    ("pitch", "p", "Rib spacing", ("metal_deck",)),
    ("sheet_t", "ts", "Sheet thickness", ("metal_deck",)),
    ("cores", "n", "Number of cores", ("hollow_core",)),
    ("core_d", "D", "Core diameter", ("hollow_core",)),
    ("flange_t", "tf", "Flange thickness", ("double_tee",)),
    ("stem_top", "st", "Stem width, top", ("double_tee",)),
    ("stem_bottom", "sb", "Stem width, bottom", ("double_tee",)),
    ("pitch", "p", "Stem spacing", ("double_tee",)),
]
GAMMA_P = ((0.28, "fpy/fpu >= 0.90 (low relaxation)"), (0.40, "fpy/fpu >= 0.85"), (0.55, "fpy/fpu >= 0.80"))
LAYOUTS = (("start", "Full panels from the start, the remainder at the end"),
           ("end", "Full panels from the end, the remainder at the start"),
           ("center", "Centred: equal remainders at both edges"),
           ("manual", "Manual: the first joint at a distance"))


class DeckPreview(QtWidgets.QWidget):
    """The section across the span: two panels side by side, the concrete over them, the strands,
    and the symbols of the fields with their values."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.deck: Optional[D.DeckData] = None
        self.scale_text = ""
        self.dim_f = 1000.0  # model length -> the unit shown
        self.setMinimumHeight(190)

    def set_deck(self, d: Optional[D.DeckData], scale_text: str = ""):
        self.deck, self.scale_text = d, scale_text
        self.update()

    def paintEvent(self, _ev):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        pal = self.palette()
        p.fillRect(self.rect(), pal.color(QtGui.QPalette.Base))
        d = self.deck
        if d is None or d.width <= 0 or d.h <= 0:
            p.setPen(pal.color(QtGui.QPalette.Text))
            p.drawText(self.rect(), QtCore.Qt.AlignCenter, "Give b (panel width) and the depth")
            return
        W = 2.0 * d.width
        H = d.h + max(d.topping, 0.0)
        m = 14.0
        right = 120.0  # room for the depths
        s = min((self.width() - 2 * m - right) / W, (self.height() - 2 * m - 52) / H)
        x0 = m + (self.width() - 2 * m - right - W * s) / 2
        yb = self.height() - m - 30  # bottom of the units
        X = lambda x: x0 + x * s  # noqa: E731
        Y = lambda y: yb - y * s  # noqa: E731
        conc = QtGui.QColor(205, 205, 200)
        unit = QtGui.QColor(175, 180, 190)
        steel = QtGui.QColor(40, 60, 130)
        edge = QtGui.QPen(QtGui.QColor(60, 60, 60), 1)
        txt = pal.color(QtGui.QPalette.Text)
        f = self.dim_f
        if d.kind == "metal_deck":
            pts = self._deck_profile(d)
            poly = QtGui.QPolygonF([QtCore.QPointF(X(x), Y(y)) for x, y in pts]
                                   + [QtCore.QPointF(X(W), Y(H)), QtCore.QPointF(X(0), Y(H))])
            p.setPen(edge)
            p.setBrush(conc)
            p.drawPolygon(poly)
            p.setPen(QtGui.QPen(steel, max(2.0, d.sheet_t * s)))
            p.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(X(x), Y(y)) for x, y in pts]))
        else:
            if d.topping > 0:
                p.setPen(edge)
                p.setBrush(conc)
                p.drawRect(QtCore.QRectF(X(0), Y(H), W * s, d.topping * s))
            for k in range(2):
                ox = k * d.width
                p.setPen(edge)
                p.setBrush(unit)
                if d.kind == "double_tee":
                    p.drawRect(QtCore.QRectF(X(ox), Y(d.h), d.width * s, max(d.flange_t, 0.0) * s))
                    sp = d.pitch if d.pitch > 0 else d.width / 2
                    for c in (ox + d.width / 2 - sp / 2, ox + d.width / 2 + sp / 2):
                        top, bot = d.stem_top or d.stem_bottom, d.stem_bottom or d.stem_top
                        stem = QtGui.QPolygonF([QtCore.QPointF(X(c - top / 2), Y(d.h - d.flange_t)),
                                                QtCore.QPointF(X(c + top / 2), Y(d.h - d.flange_t)),
                                                QtCore.QPointF(X(c + bot / 2), Y(0)),
                                                QtCore.QPointF(X(c - bot / 2), Y(0))])
                        p.drawPolygon(stem)
                else:
                    p.drawRect(QtCore.QRectF(X(ox) + 1, Y(d.h), d.width * s - 2, d.h * s))
                    if d.kind == "hollow_core" and d.cores > 0 and d.core_d > 0:
                        p.setBrush(pal.color(QtGui.QPalette.Base))
                        step = d.width / d.cores
                        for i in range(d.cores):
                            cx = ox + step * (i + 0.5)
                            r = d.core_d / 2 * s
                            p.drawEllipse(QtCore.QPointF(X(cx), Y(d.h / 2)), r, r)
                # the strands (owner's ask): in the webs, at their cover
                n = int(getattr(d, "strands", 0) or 0)
                if n > 0 and getattr(d, "strand_cover", 0):
                    p.setPen(QtGui.QPen(QtGui.QColor(150, 20, 20), 1))
                    p.setBrush(QtGui.QColor(200, 40, 40))
                    rr = max(2.5, (getattr(d, "strand_d", 0) or 0) / 2 * s)
                    for xs in self.strand_x(d, ox):
                        p.drawEllipse(QtCore.QPointF(X(xs), Y(d.strand_cover)), rr, rr)
        p.setPen(QtGui.QPen(QtGui.QColor(200, 40, 40), 1, QtCore.Qt.DashLine))
        p.drawLine(QtCore.QPointF(X(d.width), Y(0) + 4), QtCore.QPointF(X(d.width), Y(H) - 4))
        # the symbols and values: b over the first panel, the depths at the right end, the rest below
        p.setPen(QtGui.QPen(txt, 1))
        yt = Y(H) - 7
        p.drawLine(QtCore.QPointF(X(0), yt), QtCore.QPointF(X(d.width), yt))
        for xx in (X(0), X(d.width)):
            p.drawLine(QtCore.QPointF(xx, yt - 4), QtCore.QPointF(xx, yt + 4))
        p.drawText(QtCore.QRectF(X(0), yt - 18, d.width * s, 14), QtCore.Qt.AlignCenter, f"b = {d.width * f:.0f}")
        xr = X(W) + 4
        marks = [(0.0, d.h, "hr" if d.kind == "metal_deck" else "h")]
        if d.topping > 0:
            marks.append((d.h, H, "tc" if d.kind == "metal_deck" else "t"))
        for y0_, y1_, name in marks:
            p.drawLine(QtCore.QPointF(xr, Y(y0_)), QtCore.QPointF(xr, Y(y1_)))
            p.drawText(QtCore.QPointF(xr + 3, (Y(y0_) + Y(y1_)) / 2 + 4), f"{name} = {(y1_ - y0_) * f:.0f}")
        below = []
        if d.kind == "metal_deck" and d.pitch > 0:
            below.append(f"p = {d.pitch * f:.0f}, bt = {d.rib_top * f:.0f}, bb = {d.rib_bottom * f:.0f}, "
                         f"ts = {d.sheet_t * f:.2f}")
        if d.kind == "hollow_core" and d.cores:
            below.append(f"n = {d.cores} cores" + (f", D = {d.core_d * f:.0f}" if d.core_d else ""))
        if d.kind == "double_tee":
            below.append(f"tf = {d.flange_t * f:.0f}, st / sb = {d.stem_top * f:.0f} / {d.stem_bottom * f:.0f}, "
                         f"p = {d.pitch * f:.0f}")
        n = int(getattr(d, "strands", 0) or 0)
        if d.kind != "metal_deck" and n:
            below.append(f"{n} strands, ds = {(d.strand_d or 0) * f:.1f}, c = {(d.strand_cover or 0) * f:.0f}")
        if d.kind != "metal_deck" and d.strand_cover and n:
            xc = X(2 * d.width - d.width / max(n, 1) / 2)
            p.drawLine(QtCore.QPointF(xc + 10, Y(0)), QtCore.QPointF(xc + 10, Y(d.strand_cover)))
            p.drawText(QtCore.QPointF(xc + 13, Y(d.strand_cover / 2) + 4), "c")
        if below:
            p.drawText(QtCore.QRectF(0, yb + 2, self.width(), 14), QtCore.Qt.AlignCenter, ";  ".join(below))
        p.setPen(pal.color(QtGui.QPalette.Text))
        p.drawText(QtCore.QRectF(0, self.height() - 16, self.width(), 16), QtCore.Qt.AlignCenter,
                   self.scale_text or "")

    @staticmethod
    def strand_x(d, ox: float = 0.0):
        """The strands across one panel: in the webs between the cores of a hollow core, in the
        stems of a double-T, else equally spaced."""
        n = int(getattr(d, "strands", 0) or 0)
        if n <= 0:
            return []
        if d.kind == "hollow_core" and d.cores > 0:
            step = d.width / d.cores
            webs = [ox + step * k for k in range(1, d.cores)] + [ox + step * 0.25, ox + d.width - step * 0.25]
            webs.sort()
            if n <= len(webs):
                idx = [round(i * (len(webs) - 1) / max(n - 1, 1)) for i in range(n)] if n > 1 else [len(webs) // 2]
                return [webs[i] for i in idx]
        if d.kind == "double_tee":
            sp = d.pitch if d.pitch > 0 else d.width / 2
            cs = [ox + d.width / 2 - sp / 2, ox + d.width / 2 + sp / 2]
            return [cs[i % 2] + (i // 2 - (n // 2 - 1) / 2) * 0.0 for i in range(n)]
        return [ox + d.width * (i + 0.5) / n for i in range(n)]

    @staticmethod
    def _deck_profile(d: D.DeckData):
        """The deck line over two panels: troughs (concrete ribs) down, crests up."""
        pitch = d.pitch if d.pitch > 0 else d.width / 3
        top, bot = d.rib_top or pitch / 2, d.rib_bottom or d.rib_top or pitch / 2
        crest = max(pitch - top, 0.0)
        side = max((top - bot) / 2, 0.0)
        pts, x = [], 0.0
        W = 2 * d.width
        pts.append((0.0, d.h))
        while x < W - 1e-9:
            xs = [x + crest / 2, x + crest / 2 + side, x + crest / 2 + side + bot, x + crest / 2 + top]
            ys = [d.h, 0.0, 0.0, d.h]
            for xx, yy in zip(xs, ys):
                if xx <= W:
                    pts.append((xx, yy))
            x += pitch
        pts.append((W, pts[-1][1] if pts[-1][0] >= W - 1e-9 else d.h))
        return pts


class LayoutSketch(QtWidgets.QWidget):
    """(owner's ask) How the panels are arranged across a floor, for the option chosen: a floor
    seen from above, local 2 across, the span (local 1) up; full panels grey, cut ones purple."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.mode = "start"
        self.setFixedHeight(96)
        self.setMinimumWidth(300)

    def set_mode(self, mode: str):
        self.mode = mode or "start"
        self.update()

    def paintEvent(self, _ev):
        from ..design.deck_check import panel_bounds
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        pal = self.palette()
        p.fillRect(self.rect(), pal.color(QtGui.QPalette.Base))
        W, b = 4.4, 1.0
        mode = self.mode
        strips = panel_bounds(0.0, W, b, "start" if mode == "manual" else mode, 0.35 if mode == "manual" else 0.0)
        x0, y0, h = 34.0, 18.0, self.height() - 40.0
        s = (self.width() - x0 - 16.0) / W
        for v0, v1 in strips:
            cut = (v1 - v0) < b - 1e-6
            p.setPen(QtGui.QPen(QtGui.QColor(70, 70, 70), 1))
            p.setBrush(QtGui.QColor(158, 46, 184, 110) if cut else QtGui.QColor(190, 194, 202))
            p.drawRect(QtCore.QRectF(x0 + v0 * s, y0, (v1 - v0) * s, h))
            if not cut:
                p.drawText(QtCore.QRectF(x0 + v0 * s, y0, (v1 - v0) * s, h), QtCore.Qt.AlignCenter, "b")
        txt = pal.color(QtGui.QPalette.Text)
        p.setPen(QtGui.QPen(txt, 1))
        # the span (local 1) and the start / end of local 2
        p.drawLine(QtCore.QPointF(14, y0 + h), QtCore.QPointF(14, y0))
        p.drawLine(QtCore.QPointF(14, y0), QtCore.QPointF(10, y0 + 7))
        p.drawLine(QtCore.QPointF(14, y0), QtCore.QPointF(18, y0 + 7))
        p.drawText(QtCore.QPointF(2, y0 - 4), "span")
        p.drawText(QtCore.QPointF(x0, self.height() - 6), "start")
        fm = p.fontMetrics()
        p.drawText(QtCore.QPointF(x0 + W * s - fm.horizontalAdvance("end"), self.height() - 6), "end")
        if mode == "manual":  # (the distance to the first joint, over the floor)
            y = y0 - 7
            p.drawLine(QtCore.QPointF(x0, y), QtCore.QPointF(x0 + 0.35 * s, y))
            for xx in (x0, x0 + 0.35 * s):
                p.drawLine(QtCore.QPointF(xx, y - 3), QtCore.QPointF(xx, y + 3))
            p.drawText(QtCore.QPointF(x0 + 0.35 * s + 5, y + 4), "first joint at this distance")


def _spin(dec=2, suffix="", hi=1e9):
    w = QtWidgets.QDoubleSpinBox()
    w.setRange(0, hi)
    w.setDecimals(dec)
    if suffix:
        w.setSuffix(" " + suffix)
    return w


def _read_only(w, on: bool):
    """A field shown but not edited (catalog values)."""
    if isinstance(w, QtWidgets.QAbstractSpinBox):
        w.setReadOnly(on)
        w.setButtonSymbols(QtWidgets.QAbstractSpinBox.NoButtons if on else QtWidgets.QAbstractSpinBox.UpDownArrows)
    else:
        w.setEnabled(not on)


class DeckSectionsDialog(QtWidgets.QDialog):
    def __init__(self, doc, parent=None):
        super().__init__(parent)
        self.doc = doc
        self.model = doc.model
        self.du = DisplayUnits.of(self.model)
        # section dimensions in the chosen display unit, else in mm (a deck is in mm whatever
        # the model's length unit)
        if "section_dim" in self.du.chosen:
            self.dim_f, self.dim_label = self.du.factor("section_dim"), self.du.label("section_dim")
        else:
            self.dim_f, self.dim_label = self.model.units.factor("length") / 1e-3, "mm"
        self.setWindowTitle("Deck / Precast Sections")
        self.resize(1000, 700)
        self.table: Dict[str, ShellSection] = {k: copy.deepcopy(v) for k, v in self.model.shell_sections.items()
                                               if getattr(v, "deck", None) is not None}
        self.deleted = set()
        self.cats = D.catalogs()
        self._loading = False
        self.current: Optional[str] = None

        lay = QtWidgets.QHBoxLayout(self)
        left = QtWidgets.QVBoxLayout()
        self.list = QtWidgets.QListWidget()
        self.list.currentTextChanged.connect(self._select)
        left.addWidget(self.list, 1)
        row = QtWidgets.QHBoxLayout()
        for text, slot in (("Add", self.add), ("Copy", self.copy), ("Delete", self.delete)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        left.addLayout(row)
        lay.addLayout(left, 1)

        right = QtWidgets.QVBoxLayout()
        self.preview = DeckPreview()
        self.preview.setMinimumHeight(210)
        self.preview.dim_f = self.dim_f
        right.addWidget(self.preview)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        body = QtWidgets.QWidget()
        form = QtWidgets.QVBoxLayout(body)
        scroll.setWidget(body)
        right.addWidget(scroll, 1)
        lay.addLayout(right, 3)

        top = QtWidgets.QFormLayout()
        self.name = QtWidgets.QLineEdit()
        self.name.setReadOnly(True)
        top.addRow("Name", self.name)
        self.material = QtWidgets.QComboBox()
        self.material.addItems([n for n, m in self.model.materials.items()
                                if getattr(m, "type", "") in ("Concrete", "Other")] or list(self.model.materials))
        self.material.setToolTip("The concrete poured over the deck / the topping (and of the units' weight)")
        top.addRow("Concrete (topping)", self.material)
        form.addLayout(top)

        # ---- product
        g = QtWidgets.QGroupBox("Product")
        gl = QtWidgets.QGridLayout(g)
        self.from_cat = QtWidgets.QRadioButton("Catalog")
        self.typed = QtWidgets.QRadioButton("Manual")
        self.from_cat.setToolTip("A manufacturer's product: its values and load table, not edited")
        self.typed.setToolTip("Every value typed (starting from the product picked); the strength is computed")
        gl.addWidget(self.from_cat, 0, 0)
        gl.addWidget(self.typed, 0, 1)
        self.country, self.company, self.product = QtWidgets.QComboBox(), QtWidgets.QComboBox(), QtWidgets.QComboBox()
        self.variant, self.top_choice = QtWidgets.QComboBox(), QtWidgets.QComboBox()
        self.kind = QtWidgets.QComboBox()
        for k in D.DECK_KINDS:
            self.kind.addItem(D.KIND_TITLES[k], k)
        labels = (("Country", self.country), ("Company", self.company), ("Product", self.product),
                  ("Strands", self.variant), ("Topping", self.top_choice))
        for i, (t, w) in enumerate(labels):
            gl.addWidget(QtWidgets.QLabel(t), 1 + i, 0)
            gl.addWidget(w, 1 + i, 1, 1, 2)
        self.variant_label = gl.itemAtPosition(4, 0).widget()
        self.top_label = gl.itemAtPosition(5, 0).widget()
        gl.addWidget(QtWidgets.QLabel("Kind"), 6, 0)
        gl.addWidget(self.kind, 6, 1, 1, 2)
        brow = QtWidgets.QHBoxLayout()
        self.import_btn = QtWidgets.QPushButton("Import Catalog...")
        self.import_btn.setToolTip("Add a catalog file (JSON) to your catalog folder")
        self.import_btn.clicked.connect(self.import_catalog)
        brow.addWidget(self.import_btn)
        brow.addStretch(1)
        gl.addLayout(brow, 7, 0, 1, 3)
        self.cat_note = QtWidgets.QLabel("")
        self.cat_note.setWordWrap(True)
        gl.addWidget(self.cat_note, 8, 0, 1, 3)
        form.addWidget(g)

        # ---- section (the symbols are drawn on the section)
        g2 = QtWidgets.QGroupBox("Section (the letters are those of the drawing)")
        self.geo_form = QtWidgets.QFormLayout(g2)
        self.geo: Dict[tuple, QtWidgets.QWidget] = {}
        self.geo_rows = []
        for fld, sym, label, kinds in GEOMETRY:
            key = (fld, sym)
            if fld == "cores":
                w = QtWidgets.QSpinBox()
                w.setRange(0, 40)
            else:
                w = _spin(2 if fld == "sheet_t" else 1, self.dim_label)
            w.valueChanged.connect(self._changed)
            self.geo[key] = w
            self.geo_form.addRow(f"{sym}  {label}", w)
            self.geo_rows.append((key, kinds))
        al = self.du.label("area_load")
        self.unit_w = _spin(3, al)
        self.unit_w.setToolTip("The steel deck's own weight (a typed metal deck)")
        self.unit_w.valueChanged.connect(self._changed)
        self.geo_form.addRow("Steel deck weight", self.unit_w)
        self.weight_info = QtWidgets.QLabel("")
        self.geo_form.addRow("Floor weight", self.weight_info)
        form.addWidget(g2)

        # ---- strands and the units' concrete (a typed precast unit)
        self.g_ps = QtWidgets.QGroupBox("Strands and the units' concrete")
        fp = QtWidgets.QFormLayout(self.g_ps)
        sl = self.du.label("stress")
        self.unit_fc = _spin(2, sl)
        self.strands = QtWidgets.QSpinBox()
        self.strands.setRange(0, 60)
        self.strand_area = _spin(1, f"{self.dim_label}²")
        self.strand_d = _spin(1, self.dim_label)
        self.strand_cover = _spin(1, self.dim_label)
        self.strand_fpu = _spin(1, sl)
        self.gamma = QtWidgets.QComboBox()
        for v, t in GAMMA_P:
            self.gamma.addItem(t, v)
        self.fpi = _spin(2, "x fpu", 1.0)
        self.losses = _spin(1, "%", 100.0)
        for w in (self.unit_fc, self.strands, self.strand_area, self.strand_d, self.strand_cover, self.strand_fpu,
                  self.fpi, self.losses):
            w.valueChanged.connect(self._changed)
        self.gamma.currentIndexChanged.connect(self._changed)
        fp.addRow("f'c of the units", self.unit_fc)
        fp.addRow("Strands per panel", self.strands)
        fp.addRow("Area of one strand", self.strand_area)
        fp.addRow("ds  strand diameter", self.strand_d)
        fp.addRow("c  bottom to strand centre", self.strand_cover)
        fp.addRow("fpu", self.strand_fpu)
        fp.addRow("Strand type", self.gamma)
        fp.addRow("Initial stress fpi", self.fpi)
        fp.addRow("Total losses", self.losses)
        self.ps_note = QtWidgets.QLabel("")
        self.ps_note.setWordWrap(True)
        fp.addRow(self.ps_note)
        form.addWidget(self.g_ps)

        # ---- capacity
        g3 = QtWidgets.QGroupBox("Capacity")
        f3 = QtWidgets.QFormLayout(g3)
        self.design = QtWidgets.QCheckBox("Design this floor (unticked: not designed - it only carries its "
                                          "weight and loads)")
        self.design.toggled.connect(self._changed)
        f3.addRow(self.design)
        self.shored = QtWidgets.QCheckBox("Shored while the topping is poured")
        self.shored.toggled.connect(self._changed)
        f3.addRow(self.shored)
        self.defl = QtWidgets.QComboBox()
        self.defl.addItem("L/240 (no damage-prone partitions)", 240.0)
        self.defl.addItem("L/480 (partitions likely damaged)", 480.0)
        self.defl.currentIndexChanged.connect(self._changed)
        f3.addRow("Deflection after partitions", self.defl)
        self.cap_label = QtWidgets.QLabel("")
        self.cap_label.setWordWrap(True)
        f3.addRow(self.cap_label)
        self.cap_table = QtWidgets.QTableWidget()
        self.cap_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.cap_table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        f3.addRow(self.cap_table)
        form.addWidget(g3)

        # ---- the topping's crack control (24.4.3)
        self.g_mesh = QtWidgets.QGroupBox("Crack control in the topping")
        fm = QtWidgets.QFormLayout(self.g_mesh)
        self.mesh = QtWidgets.QComboBox()
        for k, t in (("none", "None"), ("mesh", "Welded wire mesh"), ("bars", "Bars")):
            self.mesh.addItem(t, k)
        self.mesh_d = _spin(1, self.dim_label)
        self.mesh_bar = QtWidgets.QComboBox()
        for n, rs in sorted(self.model.rebar_sizes.items(), key=lambda kv: (kv[1].diameter, kv[0])):
            self.mesh_bar.addItem(n, n)
        self.mesh_s = _spin(0, self.dim_label)
        for w in (self.mesh, self.mesh_bar):
            w.currentIndexChanged.connect(self._changed)
        for w in (self.mesh_d, self.mesh_s):
            w.valueChanged.connect(self._changed)
        fm.addRow("Type", self.mesh)
        fm.addRow("Wire diameter", self.mesh_d)
        fm.addRow("Bar", self.mesh_bar)
        fm.addRow("Spacing (each way)", self.mesh_s)
        self.mesh_info = QtWidgets.QLabel("")
        self.mesh_info.setWordWrap(True)
        fm.addRow(self.mesh_info)
        form.addWidget(self.g_mesh)

        # ---- laying
        g4 = QtWidgets.QGroupBox("Laying (the span along local 1 of each floor; length as drawn)")
        f4 = QtWidgets.QFormLayout(g4)
        self.lay_from = QtWidgets.QComboBox()
        for k, t in LAYOUTS:
            self.lay_from.addItem(t, k)
        self.lay_off = _spin(3, self.du.label("coordinates"), 1e6)
        self.lay_from.currentIndexChanged.connect(self._changed)
        self.lay_off.valueChanged.connect(self._changed)
        f4.addRow("Panels", self.lay_from)
        self.lay_sketch = LayoutSketch()
        f4.addRow(self.lay_sketch)
        f4.addRow("First joint from the start", self.lay_off)
        form.addWidget(g4)

        self.source = QtWidgets.QLabel("")
        self.source.setWordWrap(True)
        form.addWidget(self.source)
        form.addStretch(1)

        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        right.addWidget(bb)

        self.from_cat.toggled.connect(self._mode)
        self.country.currentTextChanged.connect(self._fill_companies)
        self.company.currentTextChanged.connect(self._fill_products)
        self.product.currentIndexChanged.connect(self._fill_variants)
        self.variant.currentIndexChanged.connect(self._pick)
        self.top_choice.currentIndexChanged.connect(self._pick)
        self.kind.currentIndexChanged.connect(self._changed)
        self.material.currentIndexChanged.connect(self._changed)
        self._fill_countries()
        for n in self.table:
            self.list.addItem(n)
        if self.list.count():
            self.list.setCurrentRow(0)
        else:
            self._enable(False)

    # ------------------------------------------------------------------ catalogs
    def _fill_countries(self):
        self.country.blockSignals(True)
        self.country.clear()
        self.country.addItems(sorted({c["country"] for _, c in self.cats}))
        self.country.blockSignals(False)
        self._fill_companies()
        self.from_cat.setEnabled(bool(self.cats))
        if not self.cats:
            self.cat_note.setText("No catalog found: Manual, or Import Catalog.")

    def _fill_companies(self, *_):
        self.company.blockSignals(True)
        self.company.clear()
        self.company.addItems(sorted({c["company"] for _, c in self.cats if c["country"] == self.country.currentText()}))
        self.company.blockSignals(False)
        self._fill_products()

    def _fill_products(self, *_):
        self.product.blockSignals(True)
        self.product.clear()
        for i, (path, c) in enumerate(self.cats):
            if c["country"] == self.country.currentText() and c["company"] == self.company.currentText():
                for j, p in enumerate(c["products"]):
                    self.product.addItem(f"{p['name']}  ({D.KIND_TITLES.get(p['kind'], p['kind'])})", (i, j))
        self.product.blockSignals(False)
        self._fill_variants()

    def _cat_product(self):
        ij = self.product.currentData()
        if ij is None:
            return None, None, None
        path, c = self.cats[ij[0]]
        return path, c, c["products"][ij[1]]

    def _fill_variants(self, *_):
        path, c, p = self._cat_product()
        for w in (self.variant, self.top_choice):
            w.blockSignals(True)
            w.clear()
        if p is not None:
            self.variant.addItems(D.product_variants(p))
            lu = c["units"]["length"]
            for t in D.product_toppings(c, p):
                extra = ""
                if p["kind"] == "metal_deck":
                    extra = f"  (slab {t + float(p['geometry'].get('hr', 0)):g} {lu})"
                self.top_choice.addItem(f"{t:g} {lu}{extra}", t)
            deck = p["kind"] == "metal_deck"
            self.variant_label.setText("Deck thickness" if deck else "Strands")
            self.top_label.setText("Concrete over ribs" if deck else "Topping")
            self.cat_note.setText(f"{c['company']}, {c['country']}")
        for w in (self.variant, self.top_choice):
            w.blockSignals(False)
        self._pick()

    def _pick(self, *_):
        if self._loading or not self.from_cat.isChecked() or self.current is None:
            return
        path, c, p = self._cat_product()
        if p is None or self.top_choice.currentData() is None:
            return
        d = D.deck_from_product(c, p, self.variant.currentText(), float(self.top_choice.currentData()),
                                self.model.units, path)
        old = self.table[self.current].deck
        for k in ("layout_from", "layout_offset", "shored", "design", "defl_total", "mesh", "mesh_d", "mesh_bar",
                  "mesh_s", "mesh_material"):
            setattr(d, k, getattr(old, k))
        self.table[self.current].deck = d
        self._load(self.current)

    def import_catalog(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Import Deck / Precast Catalog", "",
                                                        "Deck catalog (*.json)")
        if not path:
            return
        try:
            out = D.import_catalog(path)
        except (D.CatalogError, OSError) as exc:
            QtWidgets.QMessageBox.warning(self, "Import Catalog", str(exc))
            return
        self.cats = D.catalogs()
        self._fill_countries()
        QtWidgets.QMessageBox.information(self, "Import Catalog", f"Added: {out}")

    # ------------------------------------------------------------------ list
    def _new_name(self, base="DECK"):
        k = 1
        names = set(self.model.shell_sections) | set(self.table)
        while f"{base}{k}" in names:
            k += 1
        return f"{base}{k}"

    def add(self):
        from ..model.project_settings import default_material
        mat = default_material(self.model, "concrete_slab") or (self.material.itemText(0) if self.material.count() else "")
        if not mat:
            QtWidgets.QMessageBox.warning(self, "Deck / Precast Sections", "Define a concrete material first.")
            return
        name = self._new_name()
        sec = ShellSection(name, mat, type="Deck", model_type="Membrane", one_way_load=True)
        sec.deck = D.DeckData()
        self.table[name] = sec
        self.list.addItem(name)
        self.list.setCurrentRow(self.list.count() - 1)
        if self.cats:
            self.from_cat.setChecked(True)
            self._pick()

    def copy(self):
        if self.current is None:
            return
        self._store()
        name = self._new_name()
        sec = copy.deepcopy(self.table[self.current])
        sec.name = name
        self.table[name] = sec
        self.list.addItem(name)
        self.list.setCurrentRow(self.list.count() - 1)

    def delete(self):
        if self.current is None:
            return
        used = [a.name for a in self.model.areas.values() if a.section == self.current]
        if used:
            QtWidgets.QMessageBox.information(self, "Deck / Precast Sections",
                                              f"{self.current} is used by {len(used)} floor(s): assign them another "
                                              "section first.")
            return
        self.deleted.add(self.current)
        del self.table[self.current]
        self.current = None
        self.list.takeItem(self.list.currentRow())

    def _select(self, name):
        if self.current is not None and self.current in self.table:
            self._store()
        self.current = name or None
        self._enable(self.current is not None)
        if self.current:
            self._load(self.current)

    def _enable(self, on: bool):
        for w in self.findChildren(QtWidgets.QGroupBox):
            w.setEnabled(on)

    # ------------------------------------------------------------------ form
    def _load(self, name):
        self._loading = True
        try:
            sec = self.table[name]
            d = sec.deck
            self.name.setText(name)
            i = self.material.findText(sec.material)
            if i >= 0:
                self.material.setCurrentIndex(i)
            from_cat = bool(d.product) and not d.edited and bool(self.cats)
            self.from_cat.setChecked(from_cat)
            self.typed.setChecked(not from_cat)
            if from_cat:
                self._select_catalog(d)
            self.kind.setCurrentIndex(max(self.kind.findData(d.kind), 0))
            for (fld, _sym), w in self.geo.items():
                val = getattr(d, fld)
                if fld == "cores":
                    w.setValue(int(val or 0))
                else:
                    w.setValue(float(val or 0.0) * self.dim_f)
            self.unit_w.setValue(float(d.unit_weight or 0.0) * self.du.factor("area_load"))
            sf = self.du.factor("stress")
            self.unit_fc.setValue(float(d.unit_fc or 0.0) * sf)
            self.strands.setValue(int(d.strands or 0))
            self.strand_area.setValue(float(d.strand_area or 0.0) * self.dim_f ** 2)
            self.strand_d.setValue(float(d.strand_d or 0.0) * self.dim_f)
            self.strand_cover.setValue(float(d.strand_cover or 0.0) * self.dim_f)
            self.strand_fpu.setValue(float(d.strand_fpu or 0.0) * sf)
            self.gamma.setCurrentIndex(max(self.gamma.findData(float(d.strand_gamma_p or 0.28)), 0))
            self.fpi.setValue(float(d.strand_fpi or 0.70))
            self.losses.setValue(float(d.losses if d.losses is not None else 20.0))
            self.design.setChecked(bool(getattr(d, "design", True)))
            self.shored.setChecked(bool(d.shored))
            self.defl.setCurrentIndex(max(self.defl.findData(float(d.defl_total or 240.0)), 0))
            self.mesh.setCurrentIndex(max(self.mesh.findData(d.mesh or "none"), 0))
            self.mesh_d.setValue(float(d.mesh_d or 0.0) * self.dim_f)
            i = self.mesh_bar.findData(d.mesh_bar)
            if i >= 0:
                self.mesh_bar.setCurrentIndex(i)
            self.mesh_s.setValue(float(d.mesh_s or 0.0) * self.dim_f)
            mode = d.layout_from if d.layout_from in dict(LAYOUTS) else "start"
            if mode == "start" and d.layout_offset:
                mode = "manual"
            self.lay_from.setCurrentIndex(max(self.lay_from.findData(mode), 0))
            self.lay_off.setValue(float(d.layout_offset or 0.0) * self.du.factor("coordinates"))
        finally:
            self._loading = False
        self._refresh()

    def _select_catalog(self, d):
        for w, text in ((self.country, d.country), (self.company, d.company)):
            i = w.findText(text)
            if i >= 0:
                w.setCurrentIndex(i)
        for i in range(self.product.count()):
            ij = self.product.itemData(i)
            if self.cats[ij[0]][1]["products"][ij[1]]["name"] == d.product:
                self.product.setCurrentIndex(i)
                break
        i = self.variant.findText(d.variant)
        if i >= 0:
            self.variant.setCurrentIndex(i)
        path, c, p = self._cat_product()
        if c is not None:
            t = d.topping * self.model.units.factor("length") / D.LENGTH_UNITS[c["units"]["length"]]
            for k in range(self.top_choice.count()):
                if abs(float(self.top_choice.itemData(k)) - t) < 1e-6 * max(1.0, t):
                    self.top_choice.setCurrentIndex(k)

    def _mode(self, *_):
        if self._loading or self.current is None:
            return
        if self.from_cat.isChecked():
            self._pick()  # back to the catalog's values
        else:
            self._store()  # (Manual: the values stay, now editable)
            self.table[self.current].deck.edited = True
            self._refresh()

    def _changed(self, *_):
        if self._loading or self.current is None:
            return
        self._refresh()

    def _deck_from_form(self) -> D.DeckData:
        d = copy.deepcopy(self.table[self.current].deck)
        cat = self.from_cat.isChecked()
        if not cat:  # (catalog values are not edited: only Manual reads the fields)
            d.kind = self.kind.currentData()
            kinds = {k: kinds for k, kinds in self.geo_rows}
            for (fld, sym), w in self.geo.items():
                if d.kind not in kinds[(fld, sym)]:
                    continue
                setattr(d, fld, int(w.value()) if fld == "cores" else w.value() / self.dim_f)
            if d.product:
                d.edited = True
            d.total_weight = None  # (from the geometry)
            d.tables = []  # (Manual: the strength is computed, not the manufacturer's table)
            d.unit_weight = self.unit_w.value() / self.du.factor("area_load") if d.kind == "metal_deck" else 0.0
            sf = self.du.factor("stress")
            d.unit_fc = self.unit_fc.value() / sf if self.unit_fc.value() > 0 else None
            d.strands = int(self.strands.value())
            d.strand_area = self.strand_area.value() / self.dim_f ** 2
            d.strand_d = self.strand_d.value() / self.dim_f
            d.strand_cover = self.strand_cover.value() / self.dim_f
            d.strand_fpu = self.strand_fpu.value() / sf
            d.strand_gamma_p = float(self.gamma.currentData() or 0.28)
            d.strand_fpi = self.fpi.value()
            d.losses = self.losses.value()
        d.design = self.design.isChecked()
        d.shored = self.shored.isChecked()
        d.defl_total = float(self.defl.currentData() or 240.0)
        d.mesh = self.mesh.currentData() or "none"
        d.mesh_d = self.mesh_d.value() / self.dim_f
        d.mesh_bar = self.mesh_bar.currentData() or ""
        d.mesh_s = self.mesh_s.value() / self.dim_f
        mode = self.lay_from.currentData() or "start"
        d.layout_from = "start" if mode == "manual" else mode
        d.layout_offset = self.lay_off.value() / self.du.factor("coordinates") if mode == "manual" else 0.0
        return d

    def _store(self):
        if self.current is None or self.current not in self.table or self._loading:
            return
        sec = self.table[self.current]
        sec.deck = self._deck_from_form()
        sec.material = self.material.currentText() or sec.material

    def _refresh(self, *_):
        if self.current is None or self._loading:
            return
        cat = self.from_cat.isChecked()
        d = self._deck_from_form()
        kind = d.kind
        for w in (self.country, self.company, self.product, self.variant, self.top_choice, self.import_btn):
            w.setEnabled(cat)
        self.kind.setEnabled(not cat)
        for (key, kinds) in self.geo_rows:
            w = self.geo[key]
            show = kind in kinds
            w.setVisible(show)
            lab = self.geo_form.labelForField(w)
            if lab is not None:
                lab.setVisible(show)
            _read_only(w, cat)
        show_w = kind == "metal_deck" and not cat
        self.unit_w.setVisible(show_w)
        self.geo_form.labelForField(self.unit_w).setVisible(show_w)
        mat = self.model.materials.get(self.material.currentText())
        wd = float(getattr(mat, "weight_density", 0.0) or 0.0) if mat is not None else 0.0
        w = D.deck_weight(d, wd)
        lf = self.du.factor("area_load")
        src = "catalog" if d.total_weight is not None else "from the geometry"
        self.weight_info.setText(f"{w * lf:.3f} {self.du.label('area_load')} ({src})")
        # strands: a typed precast unit only (a catalog's are in its tables)
        self.g_ps.setVisible(kind in PRECAST and not cat)
        self.defl.setEnabled(not cat and d.design)
        self.defl.setVisible(not cat)
        self.f3_label(self.defl, not cat)
        self.shored.setEnabled(d.design)
        self.g_mesh.setVisible(d.topping > 0)
        self.lay_sketch.set_mode(self.lay_from.currentData() or "start")
        self.lay_off.setVisible((self.lay_from.currentData() or "") == "manual")
        self.f4_label(self.lay_off, (self.lay_from.currentData() or "") == "manual")
        df = self.dim_f
        self.preview.set_deck(d, f"{D.KIND_TITLES[d.kind]}: depth {d.h * df:.0f} + {d.topping * df:.0f} "
                                 f"{self.dim_label}, panel {d.width * df:.0f} {self.dim_label} (two panels shown)")
        # (owner's ask: the catalog's source and notes are not written out - in the tooltip)
        detail = [f"Source: {d.source}" if d.source else "Typed in"]
        if d.load_basis:
            detail.append("Loads: " + d.load_basis)
        if d.notes:
            detail.append(d.notes.replace("\n", "; "))
        self.source.setText("")
        self.source.setToolTip("\n".join(detail))
        self.cat_note.setToolTip("\n".join(detail))
        self._capacity(d, cat, wd)
        self._mesh_info(d)

    def f3_label(self, w, show):
        lab = w.parentWidget().layout().labelForField(w) if w.parentWidget() else None
        if lab is not None:
            lab.setVisible(show)

    f4_label = f3_label

    # ------------------------------------------------------------------ capacity
    def _capacity(self, d, cat: bool, wd: float):
        tw = self.cap_table
        tw.clear()
        tw.setRowCount(0)
        tw.setColumnCount(0)
        al, cl = self.du.label("area_load"), self.du.label("coordinates")
        cf, lf = self.du.factor("coordinates"), self.du.factor("area_load")
        if not d.design:
            self.cap_label.setText("Not designed: the floor carries its weight (from its geometry) and its loads to "
                                   "the supports; no capacity is checked.")
            tw.setVisible(False)
            return
        if cat:
            want = "shored" if d.shored else "unshored"
            rows = [t for t in d.tables if t.shoring in (want, "")] or list(d.tables)
            if not rows:
                self.cap_label.setText("The catalog gives no load table for this product: not designed here. Tick "
                                       "Manual and give the strands to design it.")
                tw.setVisible(False)
                return
            spans = sorted({s for t in rows for s in t.spans})
            tw.setColumnCount(len(spans))
            tw.setRowCount(len(rows))
            tw.setHorizontalHeaderLabels([f"{s * cf:g}" for s in spans])
            tw.setVerticalHeaderLabels([" ".join(x for x in (f"{t.n_spans} span(s)" if t.n_spans else "", t.shoring)
                                                 if x) or "-" for t in rows])
            for r, t in enumerate(rows):
                for k, (sp, val) in enumerate(zip(t.spans, t.loads)):
                    it = QtWidgets.QTableWidgetItem(f"{val * lf:.3g}")
                    if k < len(t.shore) and t.shore[k]:
                        it.setBackground(QtGui.QColor(200, 210, 240))
                        it.setToolTip("shoring needed while the concrete is poured")
                    tw.setItem(r, spans.index(sp), it)
            self.cap_label.setText(f"The manufacturer's allowable superimposed load ({al}) at the span ({cl}). The "
                                   "check takes the span of each panel as drawn: D/C = load on it / this.")
        else:
            from ..design import precast as PC
            if d.kind not in PC.PRECAST_KINDS:
                self.cap_label.setText("A metal deck typed in is not designed here: use a catalog's product (its "
                                       "tables), or untick Design.")
                tw.setVisible(False)
                return
            mat = self.model.materials.get(self.material.currentText())
            fc_top = float(getattr(mat, "fc", 0.0) or 0.0) if mat is not None else 0.0
            if not PC.designable(d):
                self.cap_label.setText("Give the strands and the f'c of the units: the strength is computed from "
                                       "them.")
                tw.setVisible(False)
                self.ps_note.setText("")
                return
            try:
                ps = PC.from_deck(d, self.model.units, fc_top)
            except ValueError as exc:
                self.cap_label.setText(str(exc))
                tw.setVisible(False)
                return
            A_ = self.model.units.factor("force") / self.model.units.factor("length") ** 2
            rows = PC.load_table(ps, D.deck_weight(d, wd) * A_)
            tw.setColumnCount(len(rows))
            tw.setRowCount(2)
            tw.setHorizontalHeaderLabels([f"{r[0] * self.du.si_factor('coordinates'):g}" for r in rows])
            tw.setVerticalHeaderLabels([f"Live ({al})", "Governs"])
            af = self.du.si_factor("area_load")
            for k, (sp, wl, why) in enumerate(rows):
                tw.setItem(0, k, QtWidgets.QTableWidgetItem(f"{wl * af:.3g}"))
                tw.setItem(1, k, QtWidgets.QTableWidgetItem(why))
            mf, vf = self.du.si_factor("moment"), self.du.si_factor("force")
            self.ps_note.setText(
                f"phi Mn {ps.phi_mn * mf:.2f} {self.du.label('moment')}/m (phi {ps.phi:.2f}, fps "
                f"{ps.fps * self.du.si_factor('stress'):.0f} {self.du.label('stress')}); fse "
                f"{ps.fse * self.du.si_factor('stress'):.0f} {self.du.label('stress')}; composite I "
                f"{ps.I_comp * 1e8 / ps.b:.0f} cm⁴/m"
                + ("; " + "; ".join(ps.notes) if ps.notes else ""))
            self.cap_label.setText(f"Computed (ACI 318-19): the allowable superimposed live load ({al}) of a simple "
                                   f"span ({cl}) - 1.2 D + 1.6 L, D its own weight; moment, shear at h/2, live "
                                   "deflection L/360. The check takes each span as drawn and the floor's own loads.")
        tw.resizeColumnsToContents()
        h = tw.horizontalHeader().height() + sum(tw.rowHeight(r) for r in range(tw.rowCount())) + 2 * tw.frameWidth() + 18
        tw.setFixedHeight(max(60, min(h, 170)))
        tw.setVisible(True)

    def _mesh_info(self, d):
        from ..design import precast as PC
        kind = d.mesh or "none"
        self.mesh_d.setVisible(kind == "mesh")
        self.f3_label(self.mesh_d, kind == "mesh")
        self.mesh_bar.setVisible(kind == "bars")
        self.f3_label(self.mesh_bar, kind == "bars")
        self.mesh_s.setVisible(kind != "none")
        self.f3_label(self.mesh_s, kind != "none")
        L = self.model.units.factor("length")
        t = float(d.topping or 0.0) * L
        req, smax, _dc, _ok = PC.crack_control(t, 1.0, 0.0)
        base = (f"Needed: As {req * 1e6:.0f} mm²/m each way (0.0018 x {t * 1000:.0f} mm, ACI 318-19 24.4.3.2), "
                f"spacing at most {smax * 1000:.0f} mm (24.4.3.3).")
        self.mesh_info.setStyleSheet("")
        if kind == "none":
            self.mesh_info.setText(base + " None chosen.")
            return
        if kind == "mesh":
            db = float(d.mesh_d or 0.0) * L
            area = math.pi * db * db / 4.0
        else:
            rs = self.model.rebar_sizes.get(d.mesh_bar)
            area = float(rs.area) * L * L if rs is not None else 0.0
            db = float(rs.diameter) * L if rs is not None else 0.0
        s = float(d.mesh_s or 0.0) * L
        if area <= 0 or s <= 0:
            self.mesh_info.setText(base + " Give the size and the spacing.")
            return
        _req, _smax, dc, ok = PC.crack_control(t, area / s, s)
        best = min(smax, math.floor(area / req / 0.005 + 1e-9) * 0.005) if req > 0 else smax
        self.mesh_info.setText(base + f" Provided: {area / s * 1e6:.0f} mm²/m at {s * 1000:.0f} mm - D/C {dc:.2f} "
                               f"{'OK' if ok else 'NG'}; this size will do at {best * 1000:.0f} mm or closer.")
        # (owner's ask: pass or fail seen at once - green / red)
        self.mesh_info.setStyleSheet("color: rgb(20, 130, 40); font-weight: bold" if ok else
                                     "color: rgb(200, 30, 30); font-weight: bold")

    # ------------------------------------------------------------------ OK
    def accept(self):
        self._store()
        for name, sec in self.table.items():
            d = sec.deck
            if d.width <= 0 or d.h <= 0:
                QtWidgets.QMessageBox.warning(self, "Deck / Precast Sections",
                                              f"{name}: give the panel width and the depth.")
                return
            if sec.material not in self.model.materials:
                QtWidgets.QMessageBox.warning(self, "Deck / Precast Sections", f"{name}: choose the concrete.")
                return
        table, deleted = self.table, set(self.deleted)

        def mutate(model):
            for n in deleted:
                model.shell_sections.pop(n, None)
            for n, sec in table.items():
                s = copy.deepcopy(sec)
                D.apply_deck(model, s)
                model.shell_sections[n] = s
        from .commands import checked_edit
        try:
            checked_edit(self.doc, mutate)
        except ModelError as exc:
            QtWidgets.QMessageBox.warning(self, "Cannot apply", f"{exc.message}\n\nNothing was changed.")
            return
        super().accept()
