"""Define > Deck / Precast Sections: floors laid in panels - a metal deck with concrete over
it, or precast hollow core, solid plank or double-T units - from a manufacturer's catalog
(chosen by country and company) or typed in, with a drawing of the section as laid."""
from __future__ import annotations

import copy
from typing import Dict, Optional

from PySide6 import QtCore, QtGui, QtWidgets

from ..display_units import DisplayUnits
from ..model import deck as D
from ..model.base import ModelError
from ..model.properties import ShellSection

# (field, label, display item, kinds)
GEOMETRY = [
    ("h", "Rib depth hr", "section_dim", ("metal_deck",)),
    ("h", "Unit depth h", "section_dim", ("hollow_core", "solid_plank", "double_tee")),
    ("width", "Panel (cover) width", "section_dim", D.DECK_KINDS),
    ("rib_top", "Concrete rib width, top", "section_dim", ("metal_deck",)),
    ("rib_bottom", "Concrete rib width, bottom", "section_dim", ("metal_deck",)),
    ("pitch", "Rib spacing", "section_dim", ("metal_deck",)),
    ("sheet_t", "Sheet thickness", "section_dim", ("metal_deck",)),
    ("cores", "Number of cores", None, ("hollow_core",)),
    ("core_d", "Core diameter", "section_dim", ("hollow_core",)),
    ("flange_t", "Flange thickness", "section_dim", ("double_tee",)),
    ("stem_top", "Stem width, top", "section_dim", ("double_tee",)),
    ("stem_bottom", "Stem width, bottom", "section_dim", ("double_tee",)),
    ("pitch", "Stem spacing", "section_dim", ("double_tee",)),
    ("topping", "Concrete over the ribs tc", "section_dim", ("metal_deck",)),
    ("topping", "Topping", "section_dim", ("hollow_core", "solid_plank", "double_tee")),
]


class DeckPreview(QtWidgets.QWidget):
    """The section across the span: two panels side by side, the concrete over them."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.deck: Optional[D.DeckData] = None
        self.scale_text = ""
        self.dim_f = 1000.0  # model length -> the unit shown
        self.setMinimumHeight(170)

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
            p.drawText(self.rect(), QtCore.Qt.AlignCenter, "Give the panel width and depth")
            return
        W = 2.0 * d.width
        H = d.h + max(d.topping, 0.0)
        m = 14.0
        right = 110.0  # room for the depths
        s = min((self.width() - 2 * m - right) / W, (self.height() - 2 * m - 40) / H)
        x0 = m + (self.width() - 2 * m - right - W * s) / 2
        yb = self.height() - m - 16  # bottom of the units
        X = lambda x: x0 + x * s  # noqa: E731
        Y = lambda y: yb - y * s  # noqa: E731
        conc = QtGui.QColor(205, 205, 200)
        unit = QtGui.QColor(175, 180, 190)
        steel = QtGui.QColor(40, 60, 130)
        edge = QtGui.QPen(QtGui.QColor(60, 60, 60), 1)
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
        p.setPen(QtGui.QPen(QtGui.QColor(200, 40, 40), 1, QtCore.Qt.DashLine))
        p.drawLine(QtCore.QPointF(X(d.width), Y(0) + 4), QtCore.QPointF(X(d.width), Y(H) - 4))
        # dimensions: the panel width over the first panel, the depths at the right end
        txt = pal.color(QtGui.QPalette.Text)
        p.setPen(QtGui.QPen(txt, 1))
        f = self.dim_f
        yt = Y(H) - 7
        p.drawLine(QtCore.QPointF(X(0), yt), QtCore.QPointF(X(d.width), yt))
        for xx in (X(0), X(d.width)):
            p.drawLine(QtCore.QPointF(xx, yt - 4), QtCore.QPointF(xx, yt + 4))
        p.drawText(QtCore.QRectF(X(0), yt - 18, d.width * s, 14), QtCore.Qt.AlignCenter,
                   f"{d.width * f:.0f}")
        xr = X(W) + 4
        marks = [(0.0, d.h, "hr" if d.kind == "metal_deck" else "h")]
        if d.topping > 0:
            marks.append((d.h, H, "tc" if d.kind == "metal_deck" else "topping"))
        for y0_, y1_, name in marks:
            p.drawLine(QtCore.QPointF(xr, Y(y0_)), QtCore.QPointF(xr, Y(y1_)))
            p.drawText(QtCore.QPointF(xr + 3, (Y(y0_) + Y(y1_)) / 2 + 4), f"{name} {(y1_ - y0_) * f:.0f}")
        if d.kind == "metal_deck" and d.pitch > 0:
            p.drawText(QtCore.QPointF(X(d.width) + 6, Y(0) + 13),
                       f"ribs @ {d.pitch * f:.0f}, {d.rib_top * f:.0f} / {d.rib_bottom * f:.0f}")
        if d.kind == "hollow_core" and d.cores:
            p.drawText(QtCore.QPointF(X(d.width) + 6, Y(0) + 13),
                       f"{d.cores} cores per panel" + (f", round {d.core_d * f:.0f} (same void)" if d.core_d else ""))
        p.setPen(pal.color(QtGui.QPalette.Text))
        p.drawText(QtCore.QRectF(0, self.height() - 16, self.width(), 16), QtCore.Qt.AlignCenter,
                   self.scale_text or "")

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
        self.resize(980, 680)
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
        # the section as chosen, always in sight (above the form, not scrolled away)
        self.preview = DeckPreview()
        self.preview.setMinimumHeight(190)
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
        self.material.setToolTip("The concrete poured over the deck / the topping: its weight and its "
                                 "in-plane stiffness")
        top.addRow("Concrete", self.material)
        form.addLayout(top)

        g = QtWidgets.QGroupBox("Product")
        gl = QtWidgets.QGridLayout(g)
        self.from_cat = QtWidgets.QRadioButton("From a catalog")
        self.typed = QtWidgets.QRadioButton("Typed in")
        gl.addWidget(self.from_cat, 0, 0)
        gl.addWidget(self.typed, 0, 1)
        self.country, self.company, self.product = QtWidgets.QComboBox(), QtWidgets.QComboBox(), QtWidgets.QComboBox()
        self.variant, self.top_choice = QtWidgets.QComboBox(), QtWidgets.QComboBox()
        self.kind = QtWidgets.QComboBox()
        for k in D.DECK_KINDS:
            self.kind.addItem(D.KIND_TITLES[k], k)
        labels = (("Country", self.country), ("Company", self.company), ("Product", self.product),
                  ("Deck / strands", self.variant), ("Concrete over", self.top_choice))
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
        self.table_btn = QtWidgets.QPushButton("Load Table...")
        self.table_btn.clicked.connect(self.show_table)
        brow.addWidget(self.import_btn)
        brow.addWidget(self.table_btn)
        brow.addStretch(1)
        gl.addLayout(brow, 7, 0, 1, 3)
        self.cat_note = QtWidgets.QLabel("")
        self.cat_note.setWordWrap(True)
        gl.addWidget(self.cat_note, 8, 0, 1, 3)
        form.addWidget(g)

        g2 = QtWidgets.QGroupBox("Geometry (change any value: the product becomes typed)")
        self.geo_form = QtWidgets.QFormLayout(g2)
        self.geo: Dict[str, QtWidgets.QWidget] = {}
        self.geo_rows = []
        for fld, label, item, kinds in GEOMETRY:
            key = (fld, label)
            if fld == "cores":
                w = QtWidgets.QSpinBox()
                w.setRange(0, 40)
                w.valueChanged.connect(self._edited)
            else:
                w = QtWidgets.QDoubleSpinBox()
                w.setRange(0, 1e9)
                w.setDecimals(2)
                w.setSuffix(" " + self.dim_label)
                w.valueChanged.connect(self._edited)
            self.geo[key] = w
            self.geo_form.addRow(label, w)
            self.geo_rows.append((key, kinds))
        form.addWidget(g2)

        g3 = QtWidgets.QGroupBox("Weight and capacity")
        f3 = QtWidgets.QFormLayout(g3)
        al = " " + self.du.label("area_load")
        self.unit_w = QtWidgets.QDoubleSpinBox()
        self.unit_w.setRange(0, 1e9)
        self.unit_w.setDecimals(3)
        self.unit_w.setSuffix(al)
        self.unit_w.valueChanged.connect(self._edited)
        f3.addRow("Weight of the sheet / unit", self.unit_w)
        self.weight_info = QtWidgets.QLabel("")
        f3.addRow("Floor weight", self.weight_info)
        self.shored = QtWidgets.QCheckBox("Shored while the concrete is poured (tables for shored units)")
        self.shored.toggled.connect(self._refresh)
        f3.addRow("", self.shored)
        self.span_basis = QtWidgets.QComboBox()
        self.span_basis.addItem("Clear span (between support faces)", "clear")
        self.span_basis.addItem("Span between support centres", "centres")
        f3.addRow("Span of the tables", self.span_basis)
        # (2026-12-16, owner's ask) the capacity used: the table at each span, or one picked from it
        # (a cell clicked) / typed - the check gives D/C = superimposed load / capacity
        self.cap_mode = QtWidgets.QComboBox()
        self.cap_mode.addItem("From the load table at each span", "table")
        self.cap_mode.addItem("Chosen (click a cell of the table, or type)", "chosen")
        self.cap_mode.currentIndexChanged.connect(self._refresh)
        f3.addRow("Capacity", self.cap_mode)
        self.allow = QtWidgets.QDoubleSpinBox()
        self.allow.setRange(0, 1e9)
        self.allow.setDecimals(3)
        self.allow.setSuffix(al)
        self.allow.setSpecialValueText("none")
        self.allow.setToolTip("Allowable superimposed load (table mode: used only where no table reaches the span)")
        self.max_span = QtWidgets.QDoubleSpinBox()
        self.max_span.setRange(0, 1e6)
        self.max_span.setDecimals(3)
        self.max_span.setSuffix(" " + self.du.label("coordinates"))
        self.max_span.setSpecialValueText("any")
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.allow)
        row.addWidget(QtWidgets.QLabel("up to a span of"))
        row.addWidget(self.max_span)
        f3.addRow("Allowable load", row)
        self.cap_table = QtWidgets.QTableWidget()
        self.cap_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.cap_table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.cap_table.cellClicked.connect(self._cap_pick)
        self.cap_label = QtWidgets.QLabel("")
        self.cap_label.setWordWrap(True)
        f3.addRow(self.cap_label)
        f3.addRow(self.cap_table)
        form.addWidget(g3)

        # (2026-12-16) the strength and stiffness of the units, as CYPECAD's data sheet: typed
        # (the catalogs give load tables) - each one 0: that check is not made
        g5 = QtWidgets.QGroupBox("Strength and stiffness of the units (0: not checked)")
        f5 = QtWidgets.QFormLayout(g5)
        mlab = f"{self.du.label('moment')}/{self.du.label('coordinates')}"
        vlab = f"{self.du.label('force')}/{self.du.label('coordinates')}"
        self.phi_mn, self.phi_vn = QtWidgets.QDoubleSpinBox(), QtWidgets.QDoubleSpinBox()
        self.unit_E, self.unit_I = QtWidgets.QDoubleSpinBox(), QtWidgets.QDoubleSpinBox()
        for w, suf, dec in ((self.phi_mn, mlab, 2), (self.phi_vn, vlab, 2), (self.unit_E, self.du.label("stress"), 0),
                            (self.unit_I, "cm⁴", 0)):
            w.setRange(0, 1e12)
            w.setDecimals(dec)
            w.setSuffix(" " + suf)
            w.valueChanged.connect(self._refresh)
        self.defl = QtWidgets.QComboBox()
        self.defl.addItem("L/240 (no damage-prone partitions)", 240.0)
        self.defl.addItem("L/480 (partitions likely damaged)", 480.0)
        f5.addRow("phi Mn per width", self.phi_mn)
        f5.addRow("phi Vn per width", self.phi_vn)
        f5.addRow("E of the units' concrete", self.unit_E)
        f5.addRow("I of one panel", self.unit_I)
        f5.addRow("Deflection after partitions", self.defl)
        form.addWidget(g5)

        g4 = QtWidgets.QGroupBox("Panels as laid (span along local axis 1 of each floor)")
        f4 = QtWidgets.QFormLayout(g4)
        self.lay_from = QtWidgets.QComboBox()
        for k, t in (("start", "From the start of local 2"), ("end", "From the end of local 2"),
                     ("center", "Centred (equal cut panels at both edges)")):
            self.lay_from.addItem(t, k)
        self.lay_off = QtWidgets.QDoubleSpinBox()
        self.lay_off.setRange(-1e6, 1e6)
        self.lay_off.setDecimals(3)
        self.lay_off.setSuffix(" " + self.du.label("coordinates"))
        f4.addRow("Laid", self.lay_from)
        f4.addRow("Offset of the first joint", self.lay_off)
        self.min_w = QtWidgets.QDoubleSpinBox()
        self.min_bear = QtWidgets.QDoubleSpinBox()
        for w in (self.min_w, self.min_bear):
            w.setRange(0, 1e6)
            w.setDecimals(1)
            w.setSuffix(" " + self.dim_label)
            w.setSpecialValueText("not checked")
            w.valueChanged.connect(self._refresh)
        f4.addRow("Narrowest cut panel", self.min_w)
        f4.addRow("Minimum bearing (precast)", self.min_bear)
        form.addWidget(g4)

        self.source = QtWidgets.QLabel("")
        self.source.setWordWrap(True)
        self.source.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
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
        self.kind.currentIndexChanged.connect(self._kind_changed)
        for w in (self.span_basis, self.lay_from):
            w.currentIndexChanged.connect(self._refresh)
        for w in (self.allow, self.max_span, self.lay_off):
            w.valueChanged.connect(self._refresh)
        self.material.currentIndexChanged.connect(self._refresh)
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
            self.cat_note.setText("No catalog found. Import a catalog file, or type the product in. "
                                  "Catalog folders: " + "; ".join(D.catalog_dirs()))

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
            note = c.get("country_note", "")
            self.cat_note.setText(f"{c.get('title', '')} - {c['company']}, {c['country']}"
                                  + (f" ({note})" if note else ""))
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
        for k in ("layout_from", "layout_offset", "shored"):
            setattr(d, k, getattr(old, k))
        for k in ("min_width", "min_bearing", "unit_I"):  # (the catalog's, else as typed)
            if getattr(d, k) is None:
                setattr(d, k, getattr(old, k))
        for k in ("phi_mn", "phi_vn", "unit_E", "defl_total"):  # (typed: kept)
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

    def show_table(self):
        if self.current is None:
            return
        d = self._deck_from_form()
        dl = QtWidgets.QDialog(self)
        dl.setWindowTitle(f"Load table - {d.product or self.current}")
        v = QtWidgets.QVBoxLayout(dl)
        tw = QtWidgets.QTableWidget()
        rows = d.tables
        spans = sorted({s for t in rows for s in t.spans})
        tw.setColumnCount(len(spans))
        tw.setRowCount(len(rows))
        cf, lf = self.du.factor("coordinates"), self.du.factor("area_load")
        tw.setHorizontalHeaderLabels([f"{s * cf:g}" for s in spans])
        tw.setVerticalHeaderLabels([" ".join(x for x in (t.variant, f"{t.n_spans} span(s)" if t.n_spans else "",
                                                          t.shoring) if x) for t in rows])
        for r, t in enumerate(rows):
            for s, val, k in zip(t.spans, t.loads, range(len(t.loads))):
                it = QtWidgets.QTableWidgetItem(f"{val * lf:.3g}")
                if k < len(t.shore) and t.shore[k]:
                    it.setBackground(QtGui.QColor(200, 210, 240))
                    it.setToolTip("shoring needed while the concrete is poured")
                tw.setItem(r, spans.index(s), it)
        v.addWidget(QtWidgets.QLabel(f"Allowable superimposed load ({self.du.label('area_load')}) at the span "
                                     f"({self.du.label('coordinates')}); shaded: shoring while poured"))
        v.addWidget(tw)
        dl.resize(900, 300)
        dl.exec()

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
            for (fld, label), w in self.geo.items():
                val = getattr(d, fld)
                w.blockSignals(True)
                if fld == "cores":
                    w.setValue(int(val or 0))
                else:
                    w.setValue(float(val or 0.0) * self.dim_f)
                w.blockSignals(False)
            self.unit_w.blockSignals(True)
            self.unit_w.setValue(float(d.unit_weight or 0.0) * self.du.factor("area_load"))
            self.unit_w.blockSignals(False)
            self.shored.setChecked(bool(d.shored))
            self.span_basis.setCurrentIndex(max(self.span_basis.findData(d.span_basis), 0))
            self.cap_mode.setCurrentIndex(max(self.cap_mode.findData(getattr(d, "capacity", "table")), 0))
            self.allow.setValue(float(d.allowable or 0.0) * self.du.factor("area_load"))
            self.max_span.setValue(float(d.max_span or 0.0) * self.du.factor("coordinates"))
            self.lay_from.setCurrentIndex(max(self.lay_from.findData(d.layout_from), 0))
            self.lay_off.setValue(float(d.layout_offset or 0.0) * self.du.factor("coordinates"))
            self.min_w.setValue(float(d.min_width or 0.0) * self.dim_f)
            mf = self.du.factor("moment") / self.du.factor("coordinates")
            vf = self.du.factor("force") / self.du.factor("coordinates")
            self.phi_mn.setValue(float(d.phi_mn or 0.0) * mf)
            self.phi_vn.setValue(float(d.phi_vn or 0.0) * vf)
            self.unit_E.setValue(float(d.unit_E or 0.0) * self.du.factor("stress"))
            self.unit_I.setValue(float(d.unit_I or 0.0) * self.model.units.factor("inertia") * 1e8)
            self.defl.setCurrentIndex(max(self.defl.findData(float(d.defl_total or 240.0)), 0))
            self.min_bear.setValue(float(d.min_bearing or 0.0) * self.dim_f)
        finally:
            self._loading = False
        self._mode_widgets()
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

    def _mode_widgets(self):
        cat = self.from_cat.isChecked()
        for w in (self.country, self.company, self.product, self.variant, self.top_choice):
            w.setEnabled(cat)
        self.kind.setEnabled(not cat)

    def _mode(self, *_):
        self._mode_widgets()
        if self.from_cat.isChecked() and not self._loading and self.current is not None:
            self._pick()  # back to the catalog's values

    def _kind_changed(self, *_):
        if not self._loading and self.current is not None:
            self._edited()
        self._refresh()

    def _edited(self, *_):
        if self._loading or self.current is None:
            return
        if self.from_cat.isChecked():
            self._loading = True
            self.typed.setChecked(True)
            self._loading = False
            self._mode_widgets()
        self._refresh()

    def _deck_from_form(self) -> D.DeckData:
        d = copy.deepcopy(self.table[self.current].deck)
        d.kind = self.kind.currentData()
        kinds = {k: kinds for k, kinds in self.geo_rows}
        for (fld, label), w in self.geo.items():
            if d.kind not in kinds[(fld, label)]:
                continue
            if fld == "cores":
                setattr(d, fld, int(w.value()))
            else:
                setattr(d, fld, w.value() / self.dim_f)
        d.unit_weight = self.unit_w.value() / self.du.factor("area_load")
        if self.typed.isChecked() and d.product:
            d.edited = True
            d.total_weight = None  # (from the geometry, as typed)
        d.shored = self.shored.isChecked()
        d.span_basis = self.span_basis.currentData()
        d.capacity = self.cap_mode.currentData() or "table"
        d.allowable = self.allow.value() / self.du.factor("area_load") if self.allow.value() > 0 else None
        d.max_span = (self.max_span.value() / self.du.factor("coordinates")
                      if d.allowable is not None and self.max_span.value() > 0 else None)
        d.layout_from = self.lay_from.currentData()
        d.layout_offset = self.lay_off.value() / self.du.factor("coordinates")
        d.min_width = self.min_w.value() / self.dim_f if self.min_w.value() > 0 else None
        d.min_bearing = self.min_bear.value() / self.dim_f if self.min_bear.value() > 0 else None
        mf = self.du.factor("moment") / self.du.factor("coordinates")
        vf = self.du.factor("force") / self.du.factor("coordinates")
        d.phi_mn = self.phi_mn.value() / mf if self.phi_mn.value() > 0 else None
        d.phi_vn = self.phi_vn.value() / vf if self.phi_vn.value() > 0 else None
        d.unit_E = self.unit_E.value() / self.du.factor("stress") if self.unit_E.value() > 0 else None
        d.unit_I = (self.unit_I.value() * 1e-8 / self.model.units.factor("inertia")
                    if self.unit_I.value() > 0 else None)
        d.defl_total = float(self.defl.currentData() or 240.0)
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
        kind = self.kind.currentData()
        for (key, kinds) in self.geo_rows:
            w = self.geo[key]
            show = kind in kinds
            w.setVisible(show)
            lab = self.geo_form.labelForField(w)
            if lab is not None:
                lab.setVisible(show)
        d = self._deck_from_form()
        mat = self.model.materials.get(self.material.currentText())
        wd = float(getattr(mat, "weight_density", 0.0) or 0.0) if mat is not None else 0.0
        w = D.deck_weight(d, wd)
        lf = self.du.factor("area_load")
        src = "catalog" if d.total_weight is not None else "from the geometry and the concrete"
        self.weight_info.setText(f"{w * lf:.3f} {self.du.label('area_load')} ({src}); in-plane thickness "
                                 f"{D.membrane_thickness(d) * self.dim_f:.0f} {self.dim_label}")
        df = self.dim_f
        self.preview.set_deck(d, f"{D.KIND_TITLES[d.kind]}: depth {d.h * df:.0f} + {d.topping * df:.0f} "
                                 f"{self.dim_label}, panel {d.width * df:.0f} {self.dim_label} (two panels shown)")
        # (owner's ask: the catalog's source and notes are not written out - the data are in the
        # program; they stay in the tooltip; only a warning when its values were changed by hand)
        detail = [f"Source: {d.source}" if d.source else "Typed in"]
        if d.load_basis:
            detail.append("Loads: " + d.load_basis)
        if d.notes:
            detail.append(d.notes.replace("\n", "; "))
        self.source.setText("Catalog values changed by hand: check the capacity" if d.edited and d.tables else "")
        self.source.setStyleSheet("color: rgb(170, 90, 0)")
        self.source.setToolTip("\n".join(detail))
        self.cat_note.setToolTip("\n".join(detail))
        self.table_btn.setVisible(False)  # (the table is in the form: Capacity)
        self._fill_cap_table(d)

    # ------------------------------------------------------------------ capacity
    def _cap_rows(self, d):
        """The table rows of the construction chosen (shored / unshored; rows that say neither)."""
        want = "shored" if d.shored else "unshored"
        rows = [t for t in d.tables if t.shoring in (want, "")] or list(d.tables)
        return rows

    def _fill_cap_table(self, d):
        tw = self.cap_table
        rows = self._cap_rows(d)
        spans = sorted({s for t in rows for s in t.spans})
        cf, lf = self.du.factor("coordinates"), self.du.factor("area_load")
        tw.blockSignals(True)
        tw.clear()
        tw.setColumnCount(len(spans))
        tw.setRowCount(len(rows))
        tw.setHorizontalHeaderLabels([f"{s * cf:g}" for s in spans])
        tw.setVerticalHeaderLabels([" ".join(x for x in (t.variant, f"{t.n_spans} span(s)" if t.n_spans else "",
                                                          t.shoring) if x) or "-" for t in rows])
        self._cap_cells = {}
        pick = None
        for r, t in enumerate(rows):
            for k, (sp, val) in enumerate(zip(t.spans, t.loads)):
                it = QtWidgets.QTableWidgetItem(f"{val * lf:.3g}")
                if k < len(t.shore) and t.shore[k]:
                    it.setBackground(QtGui.QColor(200, 210, 240))
                    it.setToolTip("shoring needed while the concrete is poured")
                c = spans.index(sp)
                tw.setItem(r, c, it)
                self._cap_cells[(r, c)] = (float(val), float(sp))
                # (the cell whose values the fields hold, to the decimals the fields show)
                if (d.capacity == "chosen" and d.allowable is not None and abs(val - d.allowable) <= 0.6e-3 / lf
                        and d.max_span is not None and abs(sp - d.max_span) <= 0.6e-3 / cf):
                    pick = (r, c)
        tw.resizeColumnsToContents()
        h = tw.horizontalHeader().height() + sum(tw.rowHeight(r) for r in range(tw.rowCount())) + 2 * tw.frameWidth() + 18
        tw.setFixedHeight(max(60, min(h, 170)))
        if pick is not None:
            tw.setCurrentCell(*pick)
        else:
            tw.clearSelection()
        tw.blockSignals(False)
        tw.setVisible(bool(rows))
        al, cl = self.du.label("area_load"), self.du.label("coordinates")
        if not rows:
            self.cap_label.setText("No load table: type the allowable load (and the span it holds to).")
        elif d.capacity == "chosen":
            self.cap_label.setText(
                f"Chosen: {float(d.allowable or 0) * lf:.3g} {al}" + (f" up to a span of {d.max_span * cf:g} {cl}"
                                                                    if d.max_span else "")
                + ". The check: D/C = superimposed load / this; a longer span fails.")
        else:
            self.cap_label.setText(f"Allowable superimposed load ({al}) at the span ({cl}); the check takes each "
                                   "span's own value. Click a cell to use that one instead.")

    def _cap_pick(self, r, c):
        v = getattr(self, "_cap_cells", {}).get((r, c))
        if v is None:
            return
        val, sp = v
        for w, x in ((self.allow, val * self.du.factor("area_load")), (self.max_span, sp * self.du.factor("coordinates"))):
            w.blockSignals(True)
            w.setValue(x)
            w.blockSignals(False)
        self.cap_mode.setCurrentIndex(self.cap_mode.findData("chosen"))  # (refreshes)
        self._store()
        self._refresh()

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

