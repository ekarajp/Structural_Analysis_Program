"""Auto Hinges > Advanced (22 Dec 2026, owner: adjustable in no less detail than ETABS's Auto Hinge Assignment Data, and
understood): every input of the tables, each opening on what the program works out, in tabs - General, Beams, Columns, Steel
and braces, EN 1998-3, Cases.  The options themselves: design.hinges_dpt1303.AutoOptions."""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

from PySide6 import QtWidgets

BRB_SIDE = (("h", "Hardening factor h", 1.0, 100.0, 1.0, "h >= 1 at full hardening"),
            ("x2", "Max plastic def. x2 / SF", 0.0, 1e6, 1.0, "Full hardening at x2 times the deformation SF"),
            ("x4", "Accumulated x4 / SF", 0.0, 1e6, 1.0, "Full hardening at x4 times the deformation SF"),
            ("a", "Accumulated weight a", 0.0, 1.0, 0.0, "0 <= a <= 1"))


def _spin(lo, hi, dec, val=0.0, tip="", width=96):
    s = QtWidgets.QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setValue(val)
    s.setToolTip(tip)
    s.setMaximumWidth(width)
    return s


def _combo(items, tip=""):
    c = QtWidgets.QComboBox()
    for text, data in items:
        c.addItem(text, data)
    c.setToolTip(tip)
    return c


def _pick(c, data):
    i = c.findData(data)
    if i >= 0:
        c.setCurrentIndex(i)


class HysteresisDialog(QtWidgets.QDialog):
    """The parameters of one cyclic model (HingeProperty.hyst_params)."""

    def __init__(self, kind: str, params: Dict[str, float], parent=None):
        super().__init__(parent)
        from .hinge_dialogs import DEGRADING_SIDE, PIVOT_PARAMS
        self.setWindowTitle(f"{kind} hysteresis")
        g = QtWidgets.QGridLayout(self)
        self.w: Dict[str, QtWidgets.QDoubleSpinBox] = {}
        side = {"Degrading": DEGRADING_SIDE, "BRB Hardening": BRB_SIDE}.get(kind, ())
        one = {"Pivot": PIVOT_PARAMS, "Concrete": (("f", "Energy factor f", 0.0, 1.0, 0.0,
                                                    "0 a clean gap, 1 the most energy"),),
               "Degrading": (("s", "Stiffness degradation s", 0.0, 1.0, 0.0, "0 all elastic, 1 all stiffness"),
                             ("w", "Larger-smaller weight w", 0.0, 1.0, 0.0, "Usually 0"))}.get(kind, ())
        r = 0
        if side:
            g.addWidget(QtWidgets.QLabel("Positive"), 0, 1)
            g.addWidget(QtWidgets.QLabel("Negative"), 0, 2)
            r = 1
        for key, lab, lo, hi, val, tip in side:
            g.addWidget(QtWidgets.QLabel(lab), r, 0)
            for c, s in ((1, "pos"), (2, "neg")):
                k = f"{key}_{s}"
                self.w[k] = _spin(lo, hi, 4, float(params.get(k, val)), tip)
                g.addWidget(self.w[k], r, c)
            r += 1
        for key, lab, lo, hi, val, tip in one:
            g.addWidget(QtWidgets.QLabel(lab), r, 0)
            self.w[key] = _spin(lo, hi, 4, float(params.get(key, val)), tip)
            g.addWidget(self.w[key], r, 1)
            r += 1
        if not self.w:
            g.addWidget(QtWidgets.QLabel("No parameters for this model"), r, 0, 1, 3)
            r += 1
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        g.addWidget(bb, r, 0, 1, 3)

    def values(self) -> Dict[str, float]:
        return {k: w.value() for k, w in self.w.items()}


class _Hysteresis(QtWidgets.QWidget):
    """Hysteresis: the program's or one of the models, with its parameters."""

    def __init__(self, own: str):
        super().__init__()
        from .hinge_dialogs import HYSTERESIS_TYPES
        self.params: Dict[str, float] = {}
        h = QtWidgets.QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        self.kind = _combo([(f"Program ({own})", "")] + [(k, k) for k in HYSTERESIS_TYPES],
                           "Cyclic behaviour (time history, load reversals)")
        self.btn = QtWidgets.QPushButton("Parameters...")
        self.btn.setAutoDefault(False)
        self.btn.clicked.connect(self.edit)
        self.kind.currentIndexChanged.connect(self._changed)
        h.addWidget(self.kind, 1)
        h.addWidget(self.btn)
        self._changed()

    def _changed(self, *_):
        self.params = {}
        self.btn.setEnabled(self.kind.currentData() in ("Pivot", "Degrading", "Concrete", "BRB Hardening"))

    def edit(self):
        d = HysteresisDialog(self.kind.currentData(), self.params, self)
        if d.exec() == QtWidgets.QDialog.Accepted:
            self.params = d.values()


class _Source(QtWidgets.QWidget):
    """Where a number comes from: the program, a load case or combination of the last run, or typed."""

    def __init__(self, own: str, cases: Sequence[str], spins: Sequence[Tuple[str, QtWidgets.QDoubleSpinBox]], extra=(),
                 tip: str = "", case: bool = True, auto: str = "auto"):
        super().__init__()
        self.what = _combo([(own, auto)] + ([("Case / combination", "case")] if case else []) + [("User Defined", "user")]
                           + list(extra), tip)
        if case and not cases:  # (nothing run yet)
            it = self.what.model().item(self.what.findData("case"))
            it.setEnabled(False)
            it.setToolTip("Run the analysis first")
        self.case = _combo([(c, c) for c in cases], "Its results from the last run")
        self.spins = [s for _t, s in spins]
        h = QtWidgets.QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(self.what, 1)
        h.addWidget(self.case, 1)
        self.labels = []
        for text, s in spins:
            lab = QtWidgets.QLabel(text)
            self.labels.append(lab)
            h.addWidget(lab)
            h.addWidget(s)
        self.what.currentIndexChanged.connect(self._sync)
        self._sync()

    def _sync(self, *_):
        w = self.what.currentData()
        self.case.setVisible(w == "case")
        for x in self.labels + self.spins:
            x.setVisible(w not in ("case", "auto", "same"))


class _Ratio(QtWidgets.QWidget):
    """A ratio worked out from the model, or typed."""

    def __init__(self, hi: float, val: float, dec: int, tip: str, own: str = "From the model"):
        super().__init__()
        self.what = _combo([(own, None), ("User Defined", "user")], tip)
        self.val = _spin(-hi if dec < 4 else 0.0, hi, dec, val, tip)
        h = QtWidgets.QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(self.what, 1)
        h.addWidget(self.val)
        self.what.currentIndexChanged.connect(lambda *_: self.val.setVisible(bool(self.what.currentData())))
        self.val.setVisible(False)

    def value(self) -> Optional[float]:
        return self.val.value() if self.what.currentData() else None

    def set(self, x: Optional[float]):
        self.what.setCurrentIndex(0 if x is None else 1)
        if x is not None:
            self.val.setValue(x)


ROMAN = ("i", "ii", "iii", "iv")


class AdvancedTabs(QtWidgets.QTabWidget):
    """The tabs; ``own``: the window's earlier widgets by name, put in their tab."""

    def __init__(self, own: Dict[str, Any], cases: Sequence[str], force: Tuple[float, str], parent=None):
        super().__init__(parent)
        self.k, unit = force  # (model force -> shown)
        big = 1e12

        def page(name):
            w = QtWidgets.QWidget()
            f = QtWidgets.QFormLayout(w)
            f.setVerticalSpacing(4)
            self.addTab(w, name)
            return f

        # ---- General
        f = self.f_general = page("General")
        self.ends = _combo([("Both ends", "both"), ("Start (I)", "I"), ("End (J)", "J")], "Bending hinges; braces: at I")
        self.offset = _spin(0.0, 0.5, 3, 0.0, "From the face of the joint, as a part of the clear length (0 at the face)")
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.ends, 1)
        row.addWidget(QtWidgets.QLabel(" From the face, x clear length "))
        row.addWidget(self.offset)
        f.addRow("Where", row)
        f.addRow(own["replace"])
        f.addRow("Members", own["member"])
        f.addRow("Rotations", own["rotations"])
        self.ultimate = _Ratio(3.0, 1.1, 2, "Force at C over the yield force at B; the program keeps it flat (1.0)",
                               "Program (1.0)")
        f.addRow("Force at C / B", self.ultimate)
        self.after_e = _combo([("Force drops", "drop"), ("Last segment extended", "keep")],
                              "Beyond point E of the curve")
        f.addRow("After point E", self.after_e)
        f.addRow("Steel braces", own["braces"])
        # ---- Beams
        f = self.f_beams = page("Concrete beams")
        self.beam_v = _Source("Program: gravity + both ends yielding", cases, [("V", _spin(0, big, 2))],
                              tip="Design shear V of the table's V / (bw d sqrt f'c)")
        f.addRow(f"Shear V [{unit}]", self.beam_v)
        self.beam_rho = _Ratio(5.0, 0.0, 3, "(rho - rho') / rho balanced, tension less compression bars, both sides alike")
        f.addRow("(rho - rho') / rho bal", self.beam_rho)
        self.beam_conf = _combo([("From the model", "auto"), ("Conforming", "yes"), ("Not conforming", "no")],
                                "Conforming: hoops at d/3 or closer in the hinge region, Vs at least 3/4 of V")
        f.addRow("Stirrups", self.beam_conf)
        self.beam_cond = _combo([("Flexure or shear (program)", "auto"), ("Development or splicing (iii)", "iii"),
                                 ("Embedment into the joint (iv)", "iv")],
                                "iii, iv: ASCE 41-13 / 41-17; the program cannot see laps and embedments")
        f.addRow("Controlled by", self.beam_cond)
        # ---- Columns
        f = self.f_cols = page("Columns")
        kinds = (("P-M2-M3", "P-M2-M3"), ("M2 and M3, two hinges", "M2+M3"), ("M2-M3", "M2-M3"), ("P-M3", "P-M3"),
                 ("P-M2", "P-M2"), ("M3", "M3"), ("M2", "M2"))
        para = ("Parametric P-M2-M3", "Parametric P-M2-M3")
        tip = "P-: the moment strength follows the axial force while pushed; M2-M3, M2, M3: it stays that at P"
        self.dofs = _combo(kinds[:1] + (para,) + kinds[1:], tip)
        self.sdofs = _combo((para,) + kinds, tip)
        f.addRow("Type, concrete", self.dofs)
        f.addRow("Type, steel", self.sdofs)
        f.addRow(own["pm"])
        self.col_p = _Source("Program: gravity", cases, [("P", _spin(-big, big, 2, tip="Compression +"))],
                             tip="Axial force of the yield moments and of the table (compression +)")
        f.addRow(f"P [{unit}]", self.col_p)
        self.col_nud = _Source("Same as P", cases, [("P", _spin(0, big, 2, tip="Compression +"))], auto="same",
                               tip="ASCE 41-17: NUD, the largest compression with the lateral forces (Eq. 7-34)")
        f.addRow(f"P with lateral [{unit}]", self.col_nud)
        self.v2, self.v3 = _spin(0, big, 3), _spin(0, big, 3)
        self.col_v = _Source("Program: both ends yielding", cases, [("V2", self.v2), ("V3", self.v3)],
                             extra=[("Ratio V / capacity", "ratio")],
                             tip="Shear at flexural yielding; the ratio: VyE / VCol0E (41-17), Vp / Vo (41-13)")
        f.addRow(f"Shear [{unit}]", self.col_v)
        self.col_rho = _Ratio(0.1, 0.006, 5, "Av / (bw s), both directions alike", "From the column's ties")
        f.addRow("Av / (bw s)", self.col_rho)
        self.col_sd = _Ratio(5.0, 0.5, 3, "Tie spacing over the depth d", "From the column's ties")
        f.addRow("s / d", self.col_sd)
        self.col_cond = QtWidgets.QComboBox()
        f.addRow("Controlled by", self.col_cond)
        self.hoops = own["hoops"]
        f.addRow("Hoops", self.hoops)
        # ---- Strength and hysteresis
        f = self.f_mat = page("Strength, hysteresis")
        f.addRow("Concrete, x fy", own["factors"])
        f.addRow("Steel, Fye / fy", own["steel"])
        self.h_conc, self.h_steel = _Hysteresis("Takeda"), _Hysteresis("Kinematic")
        f.addRow("Hysteresis, concrete", self.h_conc)
        f.addRow("Hysteresis, steel", self.h_steel)
        self.steel_force = _combo([("No hinge (listed)", "none"), ("Hinge, elastic beyond", "elastic"),
                                   ("Hinge, force drops at the strength", "drop")],
                                  "P/PCL over 0.5 (41-13) or PG/Pye over 0.6 (41-17): the table gives no rotation")
        self.f_cols.addRow("Steel, P too large", self.steel_force)
        # ---- EN 1998-3 and the cases
        f = self.f_en = page("EN 1998-3")
        for lab, w in own["en"]:
            f.addRow(lab, w)
        f = self.f_cases = page("Cases")
        for lab, w in own["cases"]:
            f.addRow(lab, w)
        self.show_for("", "")

    def _tab(self, form) -> int:
        return self.indexOf(form.parentWidget())

    def show_for(self, std: str, steel: str):
        """What the standards of concrete ``std`` and ``steel`` use: the other rows and tabs are not shown."""
        a13, a17 = std == "ASCE 41-13", std == "ASCE 41-17"
        en = std.startswith("EN")
        self.setTabVisible(self._tab(self.f_beams), not en)
        self.setTabVisible(self._tab(self.f_en), en)
        f = self.f_cols
        for w, on in ((self.col_nud, a17), (self.col_v, not en), (self.col_rho, not en), (self.col_sd, not en),
                      (self.col_cond, a13 or a17)):
            f.setRowVisible(w, on)
        f.setRowVisible(self.hoops, a13 or a17)
        self.f_beams.setRowVisible(self.beam_cond, a13 or a17)
        self.col_v.what.model().item(self.col_v.what.findData("ratio")).setEnabled(a13 or a17)
        for c, on in ((self.dofs, a17), (self.sdofs, steel.startswith("AISC"))):  # (the parametric ones: those tables)
            k = c.findData("Parametric P-M2-M3")
            c.model().item(k).setEnabled(on)
            if not on and c.currentIndex() == k:
                _pick(c, "P-M2-M3")
                c.setProperty("back", True)
            elif on and c.property("back"):  # (put aside only by the standard)
                if c.currentData() == "P-M2-M3":
                    c.setCurrentIndex(k)
                c.setProperty("back", False)
        cur = self.col_cond.currentData()
        self.col_cond.clear()
        self.col_cond.addItem("Program: flexure, shear or both" if a13 else "Not by development or splicing", "auto")
        names = {"i": "Flexure (i)", "ii": "Flexure - shear (ii)", "iii": "Shear (iii)", "iv": "Development or splicing (iv)"}
        for c in ROMAN if a13 else ("iv",):
            self.col_cond.addItem(names[c] if a13 else "Development or splicing", c)
        _pick(self.col_cond, cur or "auto")

    # ---- the options
    def values(self) -> Dict[str, Any]:
        k = self.k
        v = self.col_v.what.currentData()
        kv = 1.0 if v == "ratio" else 1.0 / k
        return dict(
            ends=self.ends.currentData(), offset=self.offset.value(), ultimate=self.ultimate.value(),
            after_e=self.after_e.currentData(), beam_v=self.beam_v.what.currentData(),
            beam_v_case=self.beam_v.case.currentData() or "", beam_v_value=self.beam_v.spins[0].value() / k,
            beam_rho=self.beam_rho.value(), beam_conforming=self.beam_conf.currentData(),
            beam_condition=self.beam_cond.currentData(), col_dofs=self.dofs.currentData(), steel_dofs=self.sdofs.currentData(),
            col_p=self.col_p.what.currentData(), col_p_case=self.col_p.case.currentData() or "",
            col_p_value=self.col_p.spins[0].value() / k, col_nud=self.col_nud.what.currentData(),
            col_nud_case=self.col_nud.case.currentData() or "", col_nud_value=self.col_nud.spins[0].value() / k,
            col_v=v, col_v_case=self.col_v.case.currentData() or "", col_v2=self.v2.value() * kv,
            col_v3=self.v3.value() * kv, col_rho=self.col_rho.value(), col_s_d=self.col_sd.value(),
            col_condition=self.col_cond.currentData(), steel_force=self.steel_force.currentData(),
            hyst_concrete=self.h_conc.kind.currentData(), hyst_steel=self.h_steel.kind.currentData(),
            hyst_params={n: dict(w.params) for n, w in (("concrete", self.h_conc), ("steel", self.h_steel)) if w.params})

    def used(self) -> Dict[str, Any]:
        """``values`` with what is not in use left as it starts (a case's name when nothing comes from a case)."""
        v = self.values()
        for what, case, nums in (("beam_v", "beam_v_case", ("beam_v_value",)), ("col_p", "col_p_case", ("col_p_value",)),
                                 ("col_nud", "col_nud_case", ("col_nud_value",)),
                                 ("col_v", "col_v_case", ("col_v2", "col_v3"))):
            if v[what] != "case":
                v[case] = ""
            if v[what] not in ("user", "ratio"):
                v.update({n: 0.0 for n in nums})
        return v

    def load(self, o) -> None:
        """Show the options ``o`` (AutoOptions)."""
        k = self.k
        for c, x in ((self.ends, o.ends), (self.after_e, o.after_e), (self.beam_conf, o.beam_conforming),
                     (self.beam_cond, o.beam_condition), (self.dofs, o.col_dofs), (self.sdofs, o.steel_dofs or o.col_dofs),
                     (self.col_cond, o.col_condition),
                     (self.steel_force, o.steel_force), (self.h_conc.kind, o.hyst_concrete),
                     (self.h_steel.kind, o.hyst_steel), (self.beam_v.what, o.beam_v), (self.beam_v.case, o.beam_v_case),
                     (self.col_p.what, o.col_p), (self.col_p.case, o.col_p_case), (self.col_nud.what, o.col_nud),
                     (self.col_nud.case, o.col_nud_case), (self.col_v.what, o.col_v), (self.col_v.case, o.col_v_case)):
            _pick(c, x)
        self.offset.setValue(o.offset)
        for w, x in ((self.ultimate, o.ultimate), (self.beam_rho, o.beam_rho), (self.col_rho, o.col_rho),
                     (self.col_sd, o.col_s_d)):
            w.set(x)
        kv = 1.0 if o.col_v == "ratio" else k
        for s, x in ((self.beam_v.spins[0], o.beam_v_value * k), (self.col_p.spins[0], o.col_p_value * k),
                     (self.col_nud.spins[0], o.col_nud_value * k), (self.v2, o.col_v2 * kv), (self.v3, o.col_v3 * kv)):
            s.setValue(x)
        self.h_conc.params = dict(o.hyst_params.get("concrete", {}))
        self.h_steel.params = dict(o.hyst_params.get("steel", {}))


def shared_options(model, frames: Sequence[str]) -> Dict[str, Any]:
    """The options (AutoOptions' fields) the auto hinges of ``frames`` were made with when they all agree, else {}."""
    plain, seen = False, []
    for f in frames:
        for a in model.frames[f].hinges or ():
            p = model.hinge_properties.get(a.property)
            info = getattr(p, "source_info", None) or {}
            if info.get("recommended"):
                plain = True
                continue
            if "options" in info:
                one = dict({"standard": "DPT 1303-57"}, **info["options"])
            elif getattr(p, "generated", "") and info.get("standard"):
                one = {"standard": str(info["standard"])}
            else:
                one = {}
            if one not in seen:
                seen.append(one)
    if len(seen) == 1:
        return seen[0]
    return {"standard": "ASCE 41-17", "steel_standard": "AISC 342-22", "col_dofs": "P-M2-M3", "steel_dofs":
            "Parametric P-M2-M3"} if plain and not seen else {}
