"""Define > Materials > Nonlinear Properties: the uniaxial stress-strain law of a material
for the nonlinear analyses (fibers, pushover, time history) - a model suited to the material
type, its parameters (in the display units) filled from the material or from a rule
(unconfined Kent-Park, confined Mander, the material's fy and E), and the stress-strain
graph, monotonic and cyclic, from the engine's own material (what the analysis uses)."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from ..model.nonlinear import NonlinearMaterial
from ..model.properties import Material

# engine type -> (title, [(param, label, kind)]); kind: stress | strain | ratio
MODELS: Dict[str, Tuple[str, List[Tuple[str, str, str]]]] = {
    "Concrete02": ("Concrete with tension (Concrete02)", [
        ("fpc", "Compressive strength f'c (negative)", "stress"),
        ("epsc0", "Strain at f'c, εc0 (negative)", "strain"),
        ("fpcu", "Crushing stress f'cu (negative)", "stress"),
        ("epscu", "Crushing strain εcu (negative)", "strain"),
        ("lam", "Unloading slope ratio λ", "ratio"),
        ("ft", "Tensile strength ft", "stress"),
        ("Ets", "Tension softening slope Ets", "stress")]),
    "Concrete01": ("Kent-Scott-Park, no tension (Concrete01)", [
        ("fpc", "Compressive strength f'c (negative)", "stress"),
        ("epsc0", "Strain at f'c, εc0 (negative)", "strain"),
        ("fpcu", "Crushing stress f'cu (negative)", "stress"),
        ("epscu", "Crushing strain εcu (negative)", "strain")]),
    "Steel02": ("Menegotto-Pinto steel (Steel02)", [
        ("Fy", "Yield strength fy", "stress"),
        ("E0", "Modulus of elasticity E", "stress"),
        ("b", "Strain-hardening ratio b", "ratio"),
        ("R0", "Transition R0", "ratio"),
        ("cR1", "cR1", "ratio"),
        ("cR2", "cR2", "ratio")]),
    "Steel01": ("Bilinear steel (Steel01)", [
        ("Fy", "Yield strength fy", "stress"),
        ("E0", "Modulus of elasticity E", "stress"),
        ("b", "Strain-hardening ratio b", "ratio")]),
    "ElasticPP": ("Elastic-perfectly plastic", [
        ("E", "Modulus of elasticity E", "stress"),
        ("epsyP", "Yield strain εy", "strain")]),
}
STEELS = ["Steel02", "Steel01", "ElasticPP"]
BY_TYPE = {"Concrete": ["Concrete02", "Concrete01"], "Steel": STEELS, "Rebar": STEELS,
           "Tendon": ["Steel02", "ElasticPP"], "Masonry": ["Concrete02", "Concrete01"]}


def models_for(mtype: str) -> List[str]:
    return BY_TYPE.get(mtype, list(MODELS))


def _mpa(model) -> float:
    """1 MPa in model stress units."""
    try:
        return 1000.0 / model.units.factor("stress")
    except Exception:
        return 1000.0


def default_nonlinear(mat: Material, model, name: Optional[str] = None) -> NonlinearMaterial:
    """A first nonlinear law for ``mat``: unconfined Kent-Park concrete from f'c, Steel02 from
    fy and E (typical values where the material has none)."""
    mpa = _mpa(model)
    name = name or mat.name
    E = mat.E if mat.E else 200e3 * mpa
    if mat.type in ("Concrete", "Masonry"):
        fc = abs(mat.fc) if mat.fc else 28.0 * mpa
        return NonlinearMaterial.unconfined_concrete(name, fc)
    fy = mat.fy if mat.fy else {"Rebar": 390.0, "Tendon": 1675.0}.get(mat.type, 345.0) * mpa
    nm = NonlinearMaterial.rebar(name, fy, E, b=0.01 if mat.type != "Tendon" else 0.02)
    nm.params["R0"] = 18.0
    return nm


def stress_strain(nm: NonlinearMaterial, cyclic: bool = False) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Branches (strain, stress) of the engine material ``nm`` (model units): monotonic
    compression and tension from zero, or one cyclic history of growing amplitude."""
    from ..engine.nonlinear.materials import make_material
    p = {k: v for k, v in nm.params.items() if v is not None}
    t = nm.type

    def run(path):
        m = make_material(t, p)
        s = []
        for e in path:
            m.set_trial(np.array([e]))
            s.append(float(m.stress[0]))
            m.commit()
        return np.asarray(path, float), np.asarray(s, float)
    if t.startswith("Concrete"):
        ecu = abs(p.get("epscu", 0.005)) or 0.005
        ec0 = abs(p.get("epsc0", 0.002)) or 0.002
        ft = abs(p.get("ft", 0.0)) if t == "Concrete02" else 0.0
        Ec = 2 * abs(p.get("fpc", 1.0)) / ec0
        et = max(8.0 * ft / Ec, 0.1 * ec0) if ft > 0 else 0.1 * ec0
        if cyclic:
            path = [0.0]
            for a in (0.5, 1.0, 1.5, 2.0, 3.0):
                amp = min(a * ec0, 1.25 * ecu)
                path += list(np.linspace(path[-1], -amp, 40)) + list(np.linspace(-amp, 0.6 * et, 40))
            return [run(path)]
        return [run(np.linspace(0.0, -1.3 * ecu, 160)), run(np.linspace(0.0, et, 60))]
    if t == "ElasticPP":
        ey = abs(p.get("epsyP", 0.002)) or 0.002
    else:
        ey = abs(p.get("Fy", 1.0) / (p.get("E0", 1.0) or 1.0))
    emax = max(10.0 * ey, 0.02)
    if cyclic:
        path = [0.0]
        for a in (1.0, 2.0, 4.0, 6.0, 8.0):
            amp = min(a * ey, emax)
            path += list(np.linspace(path[-1], amp, 40)) + list(np.linspace(amp, -amp, 80))
        return [run(path)]
    return [run(np.linspace(0.0, emax, 160)), run(np.linspace(0.0, -emax, 160))]


class StressStrainPlot(QtWidgets.QWidget):
    """A small stress-strain graph: axes through zero, ticks, the curve(s), the peak marked."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(380, 260)
        self.branches: List[Tuple[np.ndarray, np.ndarray]] = []
        self.k_stress, self.stress_unit = 1.0, ""
        self.message = ""

    def set_data(self, branches, k_stress: float, unit: str, message: str = ""):
        self.branches, self.k_stress, self.stress_unit, self.message = branches, k_stress, unit, message
        self.update()

    @staticmethod
    def _ticks(lo, hi, n=5):
        span = hi - lo
        if span <= 0:
            return [lo]
        raw = span / n
        mag = 10 ** math.floor(math.log10(raw))
        step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=raw)
        start = math.ceil(lo / step) * step
        return [start + i * step for i in range(int((hi - start) / step) + 1)]

    def paintEvent(self, _ev):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        pal = self.palette()
        p.fillRect(self.rect(), pal.color(QtGui.QPalette.Base))
        fg = pal.color(QtGui.QPalette.Text)
        L, R, T, B = 64, 14, 14, 40
        w, h = self.width() - L - R, self.height() - T - B
        if self.message or not self.branches:
            p.setPen(fg)
            p.drawText(self.rect(), QtCore.Qt.AlignCenter, self.message or "No curve")
            return
        xs = np.concatenate([b[0] for b in self.branches])
        ys = np.concatenate([b[1] for b in self.branches]) * self.k_stress
        x0, x1 = min(float(xs.min()), 0.0), max(float(xs.max()), 0.0)
        y0, y1 = min(float(ys.min()), 0.0), max(float(ys.max()), 0.0)
        dx, dy = (x1 - x0) or 1.0, (y1 - y0) or 1.0
        x0, x1, y0, y1 = x0 - 0.04 * dx, x1 + 0.04 * dx, y0 - 0.08 * dy, y1 + 0.08 * dy

        def X(x):
            return L + (x - x0) / (x1 - x0) * w

        def Y(y):
            return T + (y1 - y) / (y1 - y0) * h
        grid = QtGui.QColor(fg)
        grid.setAlpha(40)
        f = p.font()
        f.setPointSizeF(max(7.0, f.pointSizeF() - 1))
        p.setFont(f)
        for tx in self._ticks(x0, x1):
            p.setPen(grid)
            p.drawLine(QtCore.QPointF(X(tx), T), QtCore.QPointF(X(tx), T + h))
            p.setPen(fg)
            p.drawText(QtCore.QRectF(X(tx) - 30, T + h + 2, 60, 14), QtCore.Qt.AlignHCenter, f"{tx:.6g}")
        for ty in self._ticks(y0, y1):
            p.setPen(grid)
            p.drawLine(QtCore.QPointF(L, Y(ty)), QtCore.QPointF(L + w, Y(ty)))
            p.setPen(fg)
            p.drawText(QtCore.QRectF(0, Y(ty) - 7, L - 4, 14), QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter,
                       f"{ty:.6g}")
        p.setPen(QtGui.QPen(fg, 1.2))
        p.drawLine(QtCore.QPointF(L, Y(0)), QtCore.QPointF(L + w, Y(0)))
        p.drawLine(QtCore.QPointF(X(0), T), QtCore.QPointF(X(0), T + h))
        p.drawText(QtCore.QRectF(L, T + h + 18, w, 16), QtCore.Qt.AlignHCenter, "Strain")
        p.save()
        p.translate(12, T + h / 2)
        p.rotate(-90)
        p.drawText(QtCore.QRectF(-h / 2, -10, h, 16), QtCore.Qt.AlignHCenter,
                   f"Stress [{self.stress_unit}]" if self.stress_unit else "Stress")
        p.restore()
        pen = QtGui.QPen(QtGui.QColor(200, 40, 40), 2.0)
        p.setPen(pen)
        for ex, sy in self.branches:
            path = QtGui.QPainterPath(QtCore.QPointF(X(ex[0]), Y(sy[0] * self.k_stress)))
            for a, b in zip(ex[1:], sy[1:]):
                path.lineTo(QtCore.QPointF(X(a), Y(b * self.k_stress)))
            p.drawPath(path)
        i = int(np.argmax(np.abs(ys)))  # the peak
        p.setBrush(QtGui.QColor(200, 40, 40))
        p.drawEllipse(QtCore.QPointF(X(xs[i]), Y(ys[i])), 3.5, 3.5)
        p.setPen(fg)
        txt = f"{ys[i]:.4g} at ε = {xs[i]:.4g}"
        tw = p.fontMetrics().horizontalAdvance(txt)
        px = X(xs[i]) + 6 if X(xs[i]) + 6 + tw < L + w else X(xs[i]) - 6 - tw  # (kept inside the graph)
        p.drawText(QtCore.QPointF(px, Y(ys[i]) + (14 if ys[i] < 0 else -6)), txt)


class NonlinearMaterialDialog(QtWidgets.QDialog):
    """Edit the nonlinear law of one material.  ``result``: the NonlinearMaterial (None =
    the material has no nonlinear law) after OK."""

    def __init__(self, mat: Material, model, current: Optional[NonlinearMaterial], parent=None):
        super().__init__(parent)
        self.mat, self.model = mat, model
        self.setWindowTitle(f"Nonlinear Properties - {mat.name} ({mat.type})")
        self.resize(860, 520)
        self.result: Optional[NonlinearMaterial] = None
        self.removed = False
        from .panels import field_unit
        import dataclasses as _dc
        fE = next(f for f in _dc.fields(Material) if f.name == "E")
        self.k, unit = field_unit(mat, fE)  # stress: model -> shown (Options > Display Units)
        self.unit = unit or ""
        nm = current if current is not None else default_nonlinear(mat, model)
        self.name = nm.name
        lay = QtWidgets.QHBoxLayout(self)
        left = QtWidgets.QVBoxLayout()
        lay.addLayout(left, 1)
        top = QtWidgets.QFormLayout()
        self.kind = QtWidgets.QComboBox()
        for t in models_for(mat.type) + ([nm.type] if nm.type not in models_for(mat.type) and nm.type in MODELS else []):
            self.kind.addItem(MODELS[t][0], t)
        top.addRow("Model", self.kind)
        left.addLayout(top)
        fill = QtWidgets.QHBoxLayout()
        fill.addWidget(QtWidgets.QLabel("Fill in:"))
        if mat.type in ("Concrete", "Masonry", "Other"):
            b1 = QtWidgets.QPushButton("Unconfined (Kent-Park)")
            b1.setToolTip("From f'c of the material: parabola to f'c at 0.002, linear to 0.2 f'c at 0.005")
            b1.clicked.connect(self._fill_unconfined)
            b2 = QtWidgets.QPushButton("Confined (Mander)...")
            b2.setToolTip("Mander, Priestley & Park (1988) from f'c, the ties' fy and volumetric ratio")
            b2.clicked.connect(self._fill_mander)
            fill.addWidget(b1)
            fill.addWidget(b2)
        if mat.type not in ("Concrete", "Masonry"):
            b3 = QtWidgets.QPushButton("From fy and E of the material")
            b3.clicked.connect(self._fill_steel)
            fill.addWidget(b3)
        fill.addStretch(1)
        left.addLayout(fill)
        self.params_box = QtWidgets.QWidget()
        self.params_form = QtWidgets.QFormLayout(self.params_box)
        left.addWidget(self.params_box)
        self.notes = QtWidgets.QLabel(nm.notes)
        self.notes.setWordWrap(True)
        left.addWidget(self.notes)
        left.addStretch(1)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        rm = bb.addButton("No nonlinear properties", QtWidgets.QDialogButtonBox.DestructiveRole)
        rm.setToolTip("The material stays linear (elastic) in the nonlinear analyses")
        rm.clicked.connect(self._remove)
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        left.addWidget(bb)
        right = QtWidgets.QVBoxLayout()
        self.plot = StressStrainPlot()
        right.addWidget(self.plot, 1)
        self.cyclic = QtWidgets.QCheckBox("Cyclic loading (growing amplitude)")
        self.cyclic.toggled.connect(self._redraw)
        right.addWidget(self.cyclic)
        lay.addLayout(right, 1)
        self.edits: Dict[str, QtWidgets.QLineEdit] = {}
        self._values: Dict[str, Dict[str, float]] = {nm.type: dict(nm.params)}
        self.kind.setCurrentIndex(max(0, self.kind.findData(nm.type)))
        self.kind.currentIndexChanged.connect(self._kind_changed)
        self._build(nm.type, nm.params)

    # ---- parameters -----------------------------------------------------
    def _shown(self, kind, v):
        return v * self.k if (kind == "stress" and v is not None) else v

    def _build(self, t, params):
        from .numbers import format_number
        while self.params_form.rowCount():
            self.params_form.removeRow(0)
        self.edits.clear()
        self._t = t
        for key, label, kind in MODELS[t][1]:
            v = params.get(key)
            e = QtWidgets.QLineEdit("" if v is None else format_number(self._shown(kind, v), ".6g"))
            e.textChanged.connect(self._redraw)
            unit = f" [{self.unit}]" if kind == "stress" and self.unit else (" [-]" if kind != "stress" else "")
            self.params_form.addRow(label + unit, e)
            self.edits[key] = e
        self._redraw()

    def _kind_changed(self, *_):
        t = self.kind.currentData()
        try:
            self._values[self._t] = self.params()
        except ValueError:
            pass
        if t not in self._values:  # a new model: from the material
            base = default_nonlinear(self.mat, self.model)
            if t == base.type:
                p = base.params
            elif t == "Concrete01":
                p = {k: base.params[k] for k in ("fpc", "epsc0", "fpcu", "epscu")} if base.type == "Concrete02" else \
                    {"fpc": -28.0 * _mpa(self.model), "epsc0": -0.002, "fpcu": -5.6 * _mpa(self.model), "epscu": -0.005}
            elif t == "Concrete02":
                p = NonlinearMaterial.unconfined_concrete("x", abs(self.mat.fc or 28.0 * _mpa(self.model))).params
            elif t == "Steel01":
                p = {"Fy": base.params.get("Fy", 345.0 * _mpa(self.model)), "E0": base.params.get("E0", self.mat.E),
                     "b": 0.01}
            elif t == "ElasticPP":
                E = base.params.get("E0", self.mat.E) or 200e3 * _mpa(self.model)
                p = {"E": E, "epsyP": base.params.get("Fy", 345.0 * _mpa(self.model)) / E}
            else:
                p = base.params
            self._values[t] = dict(p)
        self._build(t, self._values[t])

    def params(self) -> Dict[str, float]:
        from .numbers import parse_number
        out = {}
        for key, label, kind in MODELS[self._t][1]:
            text = self.edits[key].text().strip()
            if text == "":
                continue
            v = parse_number(text)
            out[key] = v / self.k if kind == "stress" else v
        return out

    def material(self) -> NonlinearMaterial:
        return NonlinearMaterial(self.name, self._t, self.params(), self.notes.text())

    def _redraw(self, *_):
        try:
            nm = self.material()
            br = stress_strain(nm, self.cyclic.isChecked())
            if not all(np.all(np.isfinite(b[1])) for b in br):
                raise ValueError("the curve is not finite")
            self.plot.set_data(br, self.k, self.unit)
        except (ValueError, TypeError, ZeroDivisionError, KeyError) as exc:
            self.plot.set_data([], self.k, self.unit, f"Cannot draw: {exc}")

    # ---- fill in ----------------------------------------------------------
    def _set(self, nm: NonlinearMaterial):
        self._values[nm.type] = dict(nm.params)
        self.notes.setText(nm.notes)
        i = self.kind.findData(nm.type)
        self.kind.blockSignals(True)
        self.kind.setCurrentIndex(i)
        self.kind.blockSignals(False)
        self._build(nm.type, nm.params)

    def _fill_unconfined(self):
        fc = abs(self.mat.fc) if self.mat.fc else 28.0 * _mpa(self.model)
        nm = NonlinearMaterial.unconfined_concrete(self.name, fc)
        nm.notes = f"Unconfined (Kent-Park) from f'c = {fc * self.k:.4g} {self.unit}"
        self._set(nm)

    def _fill_mander(self):
        mpa = _mpa(self.model)
        d = QtWidgets.QDialog(self)
        d.setWindowTitle("Confined concrete (Mander)")
        f = QtWidgets.QFormLayout(d)
        fc = QtWidgets.QLineEdit(f"{(abs(self.mat.fc) if self.mat.fc else 28 * mpa) * self.k:.6g}")
        fyh = QtWidgets.QLineEdit(f"{390 * mpa * self.k:.6g}")
        rho = QtWidgets.QLineEdit("0.01")
        ke = QtWidgets.QLineEdit("0.75")
        f.addRow(f"f'c of the concrete [{self.unit}]", fc)
        f.addRow(f"Yield strength of the ties fyh [{self.unit}]", fyh)
        f.addRow("Volumetric ratio of the ties ρs [-]", rho)
        f.addRow("Confinement effectiveness ke [-]", ke)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(d.accept)
        bb.rejected.connect(d.reject)
        f.addRow(bb)
        if d.exec() != QtWidgets.QDialog.Accepted:
            return
        from .numbers import parse_number
        try:
            nm = NonlinearMaterial.confined_concrete_mander(
                self.name, parse_number(fc.text()) / self.k, parse_number(fyh.text()) / self.k,
                parse_number(rho.text()), parse_number(ke.text()), Ec=self.mat.E or None)
        except (ValueError, ZeroDivisionError) as exc:
            QtWidgets.QMessageBox.warning(self, "Mander", str(exc))
            return
        self._set(nm)

    def _fill_steel(self):
        base = default_nonlinear(self.mat, self.model, self.name)
        t = self.kind.currentData()
        if t == "Steel01":
            base = NonlinearMaterial.bilinear_steel(self.name, base.params["Fy"], base.params["E0"])
        elif t == "ElasticPP":
            base = NonlinearMaterial(self.name, "ElasticPP", {"E": base.params["E0"],
                                                               "epsyP": base.params["Fy"] / base.params["E0"]})
        base.notes = "From fy and E of the material"
        self._set(base)

    # ---- result -------------------------------------------------------------
    def _ok(self):
        try:
            nm = self.material()
            stress_strain(nm)
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.warning(self, "Nonlinear properties", f"Cannot use these values: {exc}")
            return
        self.result = nm
        self.accept()

    def _remove(self):
        self.result, self.removed = None, True
        self.accept()
