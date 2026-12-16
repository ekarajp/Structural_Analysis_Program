"""Design > Deck / Precast Floor Check: every span of every panel of the deck / precast floors -
the superimposed service load against the allowable load of the product's table, the cut
panels and the bearings; the panels' quantities; and, for a catalog product, the first variant
of its line (strands, deck thickness) that passes every span."""
from __future__ import annotations

import copy

from PySide6 import QtCore, QtGui, QtWidgets

from ..design import deck_check as D
from ..display_units import DisplayUnits

COLUMNS = ("Floor", "Section", "Panel", "Span", "Spans", "Superimposed", "Allowable", "D/C",
           "Mu/phiMn", "Vu/phiVn", "Defl./limit", "Result", "Note")
RESULT = COLUMNS.index("Result")


def check_rows(model):
    """(rows of text, summary) for the window and the tests."""
    du = DisplayUnits.of(model)
    cf, lf = du.factor("coordinates"), du.factor("area_load")
    out, floors = [], set()
    for c in D.deck_checks(model):
        floors.add(c.area)
        notes = list(c.problems)
        if c.shore:
            notes.append("shore at mid-span while poured")
        if c.cut:
            notes.append("cut panel")
        if c.how:
            notes.append(c.how)
        if c.calc:  # (a typed precast unit: its computed strength)
            mf, vf = du.si_factor("moment"), du.si_factor("force")
            notes.append(f"phi Mn {c.calc['phi_mn'] * mf:.2f} {du.label('moment')}/m, phi Vc "
                         f"{c.calc['phi_vc'] * vf:.2f} {du.label('force')}/m, camber at erection "
                         f"{c.calc['camber'] * 1000:.1f} mm, Class {c.calc['cls']}")
        if c.combo:
            notes.append(f"strength: {c.combo}")
        notes += c.notes
        r3 = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
        out.append([c.area, c.section, str(c.panel + 1), f"{c.span * cf:.3f}", str(c.n_spans or "-"),
                    f"{c.load * lf:.3f}", "-" if c.allowable is None else f"{c.allowable * lf:.3f}",
                    r3(c.ratio), r3(c.mu_ratio), r3(c.vu_ratio), r3(c.defl_ratio), c.status, "; ".join(notes)])
    n_ng = sum(1 for r in out if r[RESULT] == "NG")
    n_none = sum(1 for r in out if r[RESULT] in ("No capacity", "No support"))
    n_nd = sum(1 for r in out if r[RESULT] == "Not designed")
    summary = (f"{len(floors)} floor(s), {len(out)} span(s): {n_ng} fail, {n_none} without a "
               f"capacity or a support" + (f", {n_nd} not designed" if n_nd else "")
               + f".  Loads: {du.label('area_load')}, spans: {du.label('coordinates')}.")
    return out, summary


def quantity_rows(model):
    du = DisplayUnits.of(model)
    cf = du.factor("coordinates")
    af = cf * cf
    return [[q.section, q.product, str(q.full), f"{q.length_full * cf:.2f}", str(q.cut), f"{q.length_cut * cf:.2f}",
             f"{q.area * af:.2f}"] for q in D.deck_quantities(model)]


TOP_COLUMNS = ("Floors", "Section", "Support", "Spans", "Mu-", "d", "As req.", "As min.", "Bars", "As prov.",
               "Past the support", "ld", "Result", "Combination", "Note")


def top_bar_rows(model, bar=None, material=None):
    """(2026-12-16) The top bars over the supports of precast floors with a topping, as text."""
    du = DisplayUnits.of(model)
    cf = du.si_factor("coordinates")
    mf, ml = du.si_factor("moment"), du.label("moment")
    out = []
    for r in D.deck_top_bars(model, bar, material):
        bars = f"{r.bar} @ {r.spacing * 1000:.0f} mm" if r.bar else "-"
        out.append([", ".join(r.areas), r.section, D.support_text(r.support),
                    f"{r.left * cf:.2f} / {r.right * cf:.2f}", f"{r.mu * mf:.2f}", f"{r.d * 1000:.0f}",
                    f"{r.as_req * 1e6:.0f}", f"{r.as_min * 1e6:.0f}", bars, f"{r.as_prov * 1e6:.0f}",
                    f"{r.ext_left * cf:.2f} / {r.ext_right * cf:.2f}", f"{r.ld * 1000:.0f}", r.status, r.combo,
                    "; ".join(r.notes)])
    units = f"Mu- {ml} per m width; d, ld mm; As mm²/m; spans, lengths {du.label('coordinates')}"
    return out, units


def _table(headers, rows):
    t = QtWidgets.QTableWidget(len(rows), len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.verticalHeader().setVisible(False)
    t.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
    for r, row in enumerate(rows):
        for k, text in enumerate(row):
            t.setItem(r, k, QtWidgets.QTableWidgetItem("" if text is None else str(text)))
    t.resizeColumnsToContents()
    return t


class DeckCheckDialog(QtWidgets.QDialog):
    def __init__(self, model, parent=None, doc=None):
        super().__init__(parent)
        self.model, self.doc = model, doc
        self.setWindowTitle("Deck / Precast Floor Check")
        self.resize(1050, 560)
        v = QtWidgets.QVBoxLayout(self)
        self.head = QtWidgets.QLabel("")
        self.head.setWordWrap(True)
        v.addWidget(self.head)
        self.tabs = QtWidgets.QTabWidget()
        v.addWidget(self.tabs, 1)

        spans = QtWidgets.QWidget()
        sv = QtWidgets.QVBoxLayout(spans)
        self.only_ng = QtWidgets.QCheckBox("Only spans that fail or have no capacity")
        self.only_ng.toggled.connect(self._filter)
        sv.addWidget(self.only_ng)
        self.table = QtWidgets.QTableWidget(0, len(COLUMNS))
        sv.addWidget(self.table, 1)
        note = QtWidgets.QLabel(
            "Superimposed: the gravity area loads of the Dead, Super Dead, Live, Roof Live and Snow patterns on the "
            "floor, unfactored, all at once (the product's self weight and its concrete are not in it). Allowable: "
            "the product table at the next tabulated span not shorter than the span (no interpolation), for the "
            "construction and the number of continuous spans of the deck. A preliminary check: the catalog's "
            "own conditions (supports, bearing, concrete, fire rating) and the manufacturer's design govern.")
        note.setWordWrap(True)
        sv.addWidget(note)
        self.tabs.addTab(spans, "Spans")

        self.qty = QtWidgets.QWidget()
        QtWidgets.QVBoxLayout(self.qty)
        self.tabs.addTab(self.qty, "Quantities")

        sel = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(sel)
        lv.addWidget(QtWidgets.QLabel("The first variant of each catalog product (strands / deck thickness, same "
                                      "concrete) that passes every span of its floors:"))
        self.sel_table = QtWidgets.QTableWidget(0, 4)
        self.sel_table.setHorizontalHeaderLabels(("Section", "Now", "Passes", "Note"))
        self.sel_table.verticalHeader().setVisible(False)
        self.sel_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        lv.addWidget(self.sel_table, 1)
        row = QtWidgets.QHBoxLayout()
        self.find_btn = QtWidgets.QPushButton("Find")
        self.find_btn.clicked.connect(self.find_variants)
        self.apply_btn = QtWidgets.QPushButton("Use the Variants Found")
        self.apply_btn.setEnabled(False)
        self.apply_btn.clicked.connect(self.apply_variants)
        row.addWidget(self.find_btn)
        row.addWidget(self.apply_btn)
        row.addStretch(1)
        lv.addLayout(row)
        self.tabs.addTab(sel, "Product Selection")

        # the strength combinations (Mu, Vu): ticked ones; none ticked - all the model's
        cmb = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(cmb)
        cv.addWidget(QtWidgets.QLabel(
            "Combinations for Mu and Vu (none ticked: all of the model's; the model has none: ACI 318-19 "
            "5.3.1 - 1.4D, 1.2D + 1.6L + 0.5(Lr or S), 1.2D + 1.6(Lr or S) + 1.0L). Deflection: service loads "
            "(dead and superimposed dead sustained, live / roof live / snow), ACI 318-19 Table 24.2.2."))
        self.combo_list = QtWidgets.QListWidget()
        chosen = set(getattr(model.design, "deck_combos", []) or [])
        for n in model.load_combinations:
            it = QtWidgets.QListWidgetItem(n)
            it.setCheckState(QtCore.Qt.Checked if n in chosen else QtCore.Qt.Unchecked)
            self.combo_list.addItem(it)
        cv.addWidget(self.combo_list, 1)
        self.combo_btn = QtWidgets.QPushButton("Use These and Check Again")
        self.combo_btn.setEnabled(doc is not None)
        self.combo_btn.clicked.connect(self.apply_combos)
        cv.addWidget(self.combo_btn)
        self.tabs.addTab(cmb, "Combinations")
        self.found = []

        # (2026-12-16) the top bars over the supports of precast floors that run on (owner's ask)
        top = QtWidgets.QWidget()
        tv = QtWidgets.QVBoxLayout(top)
        pick = QtWidgets.QHBoxLayout()
        self.top_bar = QtWidgets.QComboBox()
        sizes = sorted(model.rebar_sizes.items(), key=lambda kv: (kv[1].diameter, kv[0]))
        self.top_bar.addItem("Auto (12 mm)", "")
        for n, _rs in sizes:
            self.top_bar.addItem(n, n)
        self.top_mat = QtWidgets.QComboBox()
        self.top_mat.addItem("Project's rebar", "")
        for n, mm in model.materials.items():
            if (getattr(mm, "type", "") or "") == "Rebar":
                self.top_mat.addItem(n, n)
        for cb, val in ((self.top_bar, getattr(model.design, "deck_top_bar", "")),
                        (self.top_mat, getattr(model.design, "deck_top_material", ""))):
            i = cb.findData(val or "")
            cb.setCurrentIndex(max(i, 0))
        pick.addWidget(QtWidgets.QLabel("Bar"))
        pick.addWidget(self.top_bar)
        pick.addWidget(QtWidgets.QLabel("Material"))
        pick.addWidget(self.top_mat)
        pick.addStretch(1)
        tv.addLayout(pick)
        self.top_units = QtWidgets.QLabel("")
        tv.addWidget(self.top_units)
        self.top_table = QtWidgets.QTableWidget(0, len(TOP_COLUMNS))
        self.top_table.setHorizontalHeaderLabels(TOP_COLUMNS)
        self.top_table.verticalHeader().setVisible(False)
        self.top_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        tv.addWidget(self.top_table, 1)
        tnote = QtWidgets.QLabel(
            "Precast units with a topping that run on over a beam or wall into the next span: the floor taken as "
            "continuous on pin supports at their centres (one EI) for the loads put on after the topping has set "
            "(the area loads; its own weight too when shored), the strength combinations of the Combinations tab, "
            "live on all spans and on the two spans next to the support (ACI 318-19 6.4.2); Mu- at the support's "
            "centre. As: 1 m wide, d to the bars' centre (slab cover), phi 0.90 tension-controlled, at least 0.0018 "
            "x topping (24.4.3.2), spacing at most 3h and 450 mm (7.7.2.3). Past the support's centre: the "
            "farthest point of inflection + max(d, 12 db, ln/16) (7.7.3.8.4, all the bars), at least half the "
            "support + ld (Table 25.4.2.3). Not checked: the units' own negative-moment capacity, the joint "
            "between unit and topping, a metal deck's crack-control bars.")
        tnote.setWordWrap(True)
        tv.addWidget(tnote)
        self.tabs.addTab(top, "Top Bars")
        self.top_bar.currentIndexChanged.connect(self._top_pick)
        self.top_mat.currentIndexChanged.connect(self._top_pick)

        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        self.refresh()

    def refresh(self):
        rows, summary = check_rows(self.model)
        self.head.setText(summary if rows else
                          "No floor has a deck / precast section (Define > Deck / Precast Sections, then "
                          "Assign > Slab > Deck / Precast Section).")
        self.table.clear()
        self.table.setColumnCount(len(COLUMNS))
        self.table.setRowCount(len(rows))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        for r, row in enumerate(rows):
            for k, text in enumerate(row):
                it = QtWidgets.QTableWidgetItem(text)
                if k == RESULT and text != "OK":
                    it.setForeground(QtGui.QColor(200, 30, 30) if text == "NG" else QtGui.QColor(170, 110, 0))
                self.table.setItem(r, k, it)
        self.table.resizeColumnsToContents()
        self._filter(self.only_ng.isChecked())
        lay = self.qty.layout()
        while lay.count():
            w = lay.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        du = DisplayUnits.of(self.model)
        L, A = du.label("coordinates"), du.label("coordinates") + "²"
        self.qty_table = _table(("Section", "Product", "Whole", f"Length ({L})", "Cut", f"Length ({L})",
                                 f"Area ({A})"), quantity_rows(self.model))
        lay.addWidget(self.qty_table)
        lay.addWidget(QtWidgets.QLabel("A metal deck: one panel per strip of each floor; precast units: one per "
                                       "span between two beams. Lengths along the span, between support centres."))
        self._top_refresh()

    def _top_refresh(self):
        rows, units = top_bar_rows(self.model, self.top_bar.currentData() or None, self.top_mat.currentData() or None)
        self.top_units.setText(units if rows else
                               "No precast floor with a topping runs on over a support into another span.")
        self.top_table.setRowCount(len(rows))
        res = TOP_COLUMNS.index("Result")
        for r, row in enumerate(rows):
            for k, text in enumerate(row):
                it = QtWidgets.QTableWidgetItem(text)
                if k == res and text != "OK":
                    it.setForeground(QtGui.QColor(200, 30, 30))
                self.top_table.setItem(r, k, it)
        self.top_table.resizeColumnsToContents()

    def _top_pick(self, *_):
        bar, mat = self.top_bar.currentData() or "", self.top_mat.currentData() or ""
        if self.doc is not None and (bar, mat) != (getattr(self.model.design, "deck_top_bar", ""),
                                                   getattr(self.model.design, "deck_top_material", "")):
            def mutate(model):
                model.design.deck_top_bar, model.design.deck_top_material = bar, mat
            self.doc.edit_design(mutate)
            self.model = self.doc.model
        self._top_refresh()

    def _filter(self, on):
        for r in range(self.table.rowCount()):
            st = self.table.item(r, RESULT).text()
            self.table.setRowHidden(r, bool(on) and st in ("OK", "Cantilever"))

    def apply_combos(self):
        names = [self.combo_list.item(i).text() for i in range(self.combo_list.count())
                 if self.combo_list.item(i).checkState() == QtCore.Qt.Checked]
        if self.doc is None or names == list(getattr(self.model.design, "deck_combos", []) or []):
            self.refresh()
            return

        def mutate(model):
            model.design.deck_combos = list(names)
        self.doc.edit(mutate)
        self.model = self.doc.model
        self.refresh()

    def find_variants(self):
        self.found = D.suggest_products(self.model)
        self.sel_table.setRowCount(len(self.found))
        for r, (sn, now, pick, note) in enumerate(self.found):
            for k, text in enumerate((sn, now, pick or "-", note)):
                self.sel_table.setItem(r, k, QtWidgets.QTableWidgetItem(text))
        self.sel_table.resizeColumnsToContents()
        self.apply_btn.setEnabled(self.doc is not None and any(p and p != now for _, now, p, _ in self.found))

    def apply_variants(self):
        from ..model import deck as MD
        changes = {sn: pick for sn, now, pick, _ in self.found if pick and pick != now}
        if not changes or self.doc is None:
            return
        cats = MD.catalogs()
        new = {}
        for sn, pick in changes.items():
            d = self.model.shell_sections[sn].deck
            found = next(((p, c, pr) for p, c in cats if c["country"] == d.country and c["company"] == d.company
                          for pr in c["products"] if pr["name"] == d.product), None)
            if found is None:
                continue
            path, cat, prod = found
            topping = d.topping * self.model.units.factor("length") / MD.LENGTH_UNITS[cat["units"]["length"]]
            nd = MD.deck_from_product(cat, prod, pick, round(topping, 6), self.model.units, path)
            for k in ("layout_from", "layout_offset", "shored", "min_width", "min_bearing", "allowable", "max_span"):
                setattr(nd, k, getattr(d, k))
            new[sn] = nd

        def mutate(model):
            for sn, nd in new.items():
                sec = model.shell_sections[sn]
                sec.deck = copy.deepcopy(nd)
                MD.apply_deck(model, sec)
        self.doc.edit(mutate)
        self.model = self.doc.model
        self.refresh()
        self.find_variants()
