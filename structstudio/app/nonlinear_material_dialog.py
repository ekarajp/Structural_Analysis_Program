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

# engine type -> (title, [(param, label, kind)]); kind: stress | strain | ratio, or
# cstress / cstrain: a compressive value, typed and shown positive (kept negative inside)
MODELS: Dict[str, Tuple[str, List[Tuple[str, str, str]]]] = {
    "Concrete02": ("Concrete with tension softening (Kent-Park)", [
        ("fpc", "Compressive strength f'c", "cstress"),
        ("epsc0", "Strain at f'c, εc0", "cstrain"),
        ("fpcu", "Crushing stress f'cu", "cstress"),
        ("epscu", "Crushing strain εcu", "cstrain"),
        ("lam", "Unloading slope ratio λ", "ratio"),
        ("ft", "Tensile strength ft", "stress"),
        ("Ets", "Tension softening slope Ets", "stress")]),
    "Concrete01": ("Concrete, no tension (Kent-Scott-Park)", [
        ("fpc", "Compressive strength f'c", "cstress"),
        ("epsc0", "Strain at f'c, εc0", "cstrain"),
        ("fpcu", "Crushing stress f'cu", "cstress"),
        ("epscu", "Crushing strain εcu", "cstrain")]),
    "Steel02": ("Steel, smooth yielding (Menegotto-Pinto)", [
        ("Fy", "Yield strength fy", "stress"),
        ("E0", "Modulus of elasticity E", "stress"),
        ("b", "Strain-hardening ratio b", "ratio"),
        ("R0", "Transition R0", "ratio"),
        ("cR1", "cR1", "ratio"),
        ("cR2", "cR2", "ratio")]),
    "Steel01": ("Steel, bilinear", [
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


# the curves offered, in engineering terms: key -> (title, help, [(input, label, kind, default)])
# kind: stress (display units) | strain | ratio | flag; defaults in MPa for stresses
CURVES: Dict[str, Tuple[str, str, List[Tuple[str, str, str, float]]]] = {
    "unconfined": ("Unconfined concrete (Kent-Park)",
                   "Cover / plain concrete: a parabola up to f'c at \u03b5c0, then a straight line down to "
                   "0.2 f'c at \u03b5cu.", [
                       ("fc", "Compressive strength f'c", "stress", 28.0),
                       ("eps_c0", "Strain at f'c, \u03b5c0", "strain", 0.002),
                       ("eps_cu", "Ultimate strain \u03b5cu", "strain", 0.005),
                       ("tension", "Include tensile strength ft = 0.1 f'c", "flag", 1.0)]),
    "mander": ("Confined concrete (Mander)",
               "Core concrete confined by ties or spirals (Mander, Priestley & Park 1988): a higher "
               "strength f'cc and a much larger ultimate strain.", [
                   ("fc", "Compressive strength f'c (unconfined)", "stress", 28.0),
                   ("fyh", "Yield strength of the ties fyh", "stress", 390.0),
                   ("rho_s", "Volumetric ratio of the ties \u03c1s", "ratio", 0.01),
                   ("ke", "Confinement effectiveness ke (rectangular 0.75, circular 0.95)", "ratio", 0.75),
                   ("tension", "Include tensile strength ft = 0.1 f'c", "flag", 1.0)]),
    "epp": ("Elastic-perfectly plastic",
            "Elastic up to fy, then flat - simple and conservative.", [
                ("fy", "Yield strength fy", "stress", 345.0),
                ("E", "Modulus of elasticity E", "stress", 200e3)]),
    "bilinear": ("Bilinear with strain hardening",
                 "Elastic up to fy, then a straight line with slope b\u00b7E.", [
                     ("fy", "Yield strength fy", "stress", 345.0),
                     ("E", "Modulus of elasticity E", "stress", 200e3),
                     ("b", "Hardening ratio b (post-yield slope / E)", "ratio", 0.01)]),
    "smooth": ("Smooth yielding (Menegotto-Pinto)",
               "Reinforcing steel: a smooth knee at yield, hardening b\u00b7E, and the rounded loops "
               "(Bauschinger effect) of cyclic loading.", [
                   ("fy", "Yield strength fy", "stress", 390.0),
                   ("E", "Modulus of elasticity E", "stress", 200e3),
                   ("b", "Hardening ratio b (post-yield slope / E)", "ratio", 0.01)]),
}
CURVES_BY_TYPE = {"Concrete": ["unconfined", "mander"], "Masonry": ["unconfined"],
                  "Steel": ["bilinear", "smooth", "epp"], "Rebar": ["smooth", "bilinear", "epp"],
                  "Tendon": ["smooth", "epp"]}


def curves_for(mtype: str) -> List[str]:
    return CURVES_BY_TYPE.get(mtype, list(CURVES))


def curve_inputs_from(mat: Material, curve: str, model) -> Dict[str, float]:
    """The inputs of ``curve`` for material ``mat``: its own f'c, fy, E where it has them,
    the typical values otherwise (model units)."""
    mpa = _mpa(model)
    out = {}
    for key, _, kind, d in CURVES[curve][2]:
        v = d * mpa if kind == "stress" else d
        if key == "fc" and mat.fc:
            v = abs(mat.fc)
        elif key == "fy" and mat.fy:
            v = mat.fy
        elif key == "E" and mat.E:
            v = mat.E
        elif key == "fy" and mat.type == "Tendon":
            v = 1675.0 * mpa
        out[key] = v
    return out


def make_curve(name: str, curve: str, inp: Dict[str, float], mat: Optional[Material] = None,
               model=None) -> NonlinearMaterial:
    """The engine material of a curve from its inputs (model units)."""
    if curve == "unconfined":
        nm = NonlinearMaterial.unconfined_concrete(name, inp["fc"], inp.get("eps_c0", 0.002),
                                                   inp.get("eps_cu", 0.005), 0.1 if inp.get("tension") else 0.0)
    elif curve == "mander":
        nm = NonlinearMaterial.confined_concrete_mander(name, inp["fc"], inp["fyh"], inp["rho_s"],
                                                        inp.get("ke", 0.75), Ec=(mat.E if mat is not None and mat.E else None),
                                                        ft_ratio=0.1 if inp.get("tension") else 0.0)
    elif curve == "epp":
        nm = NonlinearMaterial(name, "ElasticPP", {"E": inp["E"], "epsyP": inp["fy"] / inp["E"]})
    elif curve == "bilinear":
        nm = NonlinearMaterial.bilinear_steel(name, inp["fy"], inp["E"], inp.get("b", 0.01))
    elif curve == "smooth":
        nm = NonlinearMaterial.rebar(name, inp["fy"], inp["E"], inp.get("b", 0.01))
    else:
        raise ValueError(f"unknown curve {curve!r}")
    nm.curve, nm.inputs = curve, dict(inp)
    return nm


def _mpa(model) -> float:
    """1 MPa in model stress units."""
    try:
        return 1.0e6 / model.units.factor("stress")  # (factor: Pa per model stress unit)
    except Exception:
        return 1000.0


def default_nonlinear(mat: Material, model, name: Optional[str] = None) -> NonlinearMaterial:
    """A first nonlinear law for ``mat``: the first curve offered for its type, from its own
    f'c / fy / E (typical values where it has none)."""
    curve = curves_for(mat.type)[0]
    return make_curve(name or mat.name, curve, curve_inputs_from(mat, curve, model), mat, model)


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
        self.compression_up = False
        self.title = ""

    def set_data(self, branches, k_stress: float, unit: str, message: str = "", compression_up: bool = False):
        """``compression_up``: concrete - compression drawn positive (strain and stress)."""
        sg = -1.0 if compression_up else 1.0
        self.branches = [(sg * e, sg * s) for e, s in branches]
        self.k_stress, self.stress_unit, self.message = k_stress, unit, message
        self.compression_up = compression_up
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
        L, R, T, B = 64, 14, (20 if self.title else 14), 40
        w, h = self.width() - L - R, self.height() - T - B
        if self.message or not self.branches:
            p.setPen(fg)
            p.drawText(self.rect(), QtCore.Qt.AlignCenter, self.message or "No curve")
            return
        if self.title:
            p.setPen(fg)
            p.drawText(QtCore.QRectF(L, 0, w, T + 2), QtCore.Qt.AlignLeft | QtCore.Qt.AlignBottom, self.title)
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
        p.drawText(QtCore.QRectF(L, T + h + 18, w, 16), QtCore.Qt.AlignHCenter,
                   "Strain (compression +)" if self.compression_up else "Strain")
        p.save()
        p.translate(12, T + h / 2)
        p.rotate(-90)
        p.drawText(QtCore.QRectF(-h / 2, -10, h, 16), QtCore.Qt.AlignHCenter,
                   ("Stress (compression +)" if self.compression_up else "Stress")
                   + (f" [{self.stress_unit}]" if self.stress_unit else ""))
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
        txt = f"peak {ys[i]:.6g} at strain {xs[i]:.4g}"
        tw = p.fontMetrics().horizontalAdvance(txt)
        px = X(xs[i]) + 6 if X(xs[i]) + 6 + tw < L + w else X(xs[i]) - 6 - tw  # (kept inside the graph)
        below = ys[i] < 0 or Y(ys[i]) < T + 18  # (not over the title at the top)
        if below and Y(ys[i]) + 16 > T + h - 2:  # (nor over the strain numbers at the bottom)
            below = False
        p.drawText(QtCore.QPointF(px, Y(ys[i]) + (16 if below else -6)), txt)


class NonlinearMaterialDialog(QtWidgets.QDialog):
    """Edit the nonlinear law of one material: pick a curve, type its engineering values
    (taken from the material), see the stress-strain graph.  ``result``: the
    NonlinearMaterial after OK.  (Whether an analysis is nonlinear is chosen in its load
    case: every material has a curve, the default one until it is set here.)"""

    def __init__(self, mat: Material, model, current: Optional[NonlinearMaterial], parent=None):
        super().__init__(parent)
        self.mat, self.model = mat, model
        self.setWindowTitle(f"Nonlinear Properties - {mat.name} ({mat.type})")
        self.resize(900, 520)
        self.result: Optional[NonlinearMaterial] = None
        from .panels import field_unit
        import dataclasses as _dc
        fE = next(f for f in _dc.fields(Material) if f.name == "E")
        self.k, unit = field_unit(mat, fE)  # stress: model -> shown (Options > Display Units)
        self.unit = unit or ""
        self.name = current.name if current is not None else mat.name
        self._custom = current if (current is not None and current.curve not in CURVES) else None
        self._inputs: Dict[str, Dict[str, float]] = {}
        if current is not None and current.curve in CURVES:
            self._inputs[current.curve] = dict(current.inputs)
        lay = QtWidgets.QHBoxLayout(self)
        left = QtWidgets.QVBoxLayout()
        lay.addLayout(left, 1)
        top = QtWidgets.QFormLayout()
        self.curve = QtWidgets.QComboBox()
        for c in curves_for(mat.type):
            self.curve.addItem(CURVES[c][0], c)
        if self._custom is not None:
            self.curve.addItem("Parameters typed directly", "custom")
        top.addRow("Stress-strain curve", self.curve)
        left.addLayout(top)
        self.help = QtWidgets.QLabel("")
        self.help.setWordWrap(True)
        self.help.setStyleSheet("color: #555555;")
        left.addWidget(self.help)
        self.inputs_box = QtWidgets.QWidget()
        self.inputs_form = QtWidgets.QFormLayout(self.inputs_box)
        left.addWidget(self.inputs_box)
        self.result_label = QtWidgets.QLabel("")
        self.result_label.setWordWrap(True)
        left.addWidget(self.result_label)
        self.adv_toggle = QtWidgets.QCheckBox("Show the solver parameters (advanced)")
        self.adv_toggle.toggled.connect(lambda on: self.adv.setVisible(on))
        left.addWidget(self.adv_toggle)
        self.adv = QtWidgets.QLabel("")
        self.adv.setWordWrap(True)
        self.adv.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.adv.setVisible(False)
        left.addWidget(self.adv)
        left.addStretch(1)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        left.addWidget(bb)
        right = QtWidgets.QVBoxLayout()
        self.plot = StressStrainPlot()
        right.addWidget(self.plot, 3)
        # concrete in tension: strains about ten times smaller than in compression - its own,
        # enlarged graph (on the main one it lies on the zero line)
        self.tplot = StressStrainPlot()
        self.tplot.title = "Tension (enlarged)"
        self.tplot.setMinimumHeight(170)
        right.addWidget(self.tplot, 2)
        self.cyclic = QtWidgets.QCheckBox("Show cyclic loading (loops of growing size)")
        self.cyclic.toggled.connect(self._redraw)
        right.addWidget(self.cyclic)
        lay.addLayout(right, 1)
        self.edits: Dict[str, QtWidgets.QWidget] = {}
        start = current.curve if (current is not None and current.curve in CURVES) else (
            "custom" if self._custom is not None else curves_for(mat.type)[0])
        self.curve.setCurrentIndex(max(0, self.curve.findData(start)))
        self.curve.currentIndexChanged.connect(self._curve_changed)
        self._build()

    # ---- inputs -----------------------------------------------------------
    def _key(self):
        return self.curve.currentData()

    def _build(self):
        from .numbers import format_number
        while self.inputs_form.rowCount():
            self.inputs_form.removeRow(0)
        self.edits.clear()
        c = self._key()
        if c == "custom":
            self.help.setText("These parameters were typed directly (e.g. by an older version or a "
                              "fiber section). Choose a curve above to make them from engineering values.")
            self._redraw()
            return
        title, help_, rows = CURVES[c]
        self.help.setText(help_)
        inp = self._inputs.get(c) or curve_inputs_from(self.mat, c, self.model)
        self._inputs[c] = dict(inp)
        for key, label, kind, _ in rows:
            v = inp.get(key)
            if kind == "flag":
                e = QtWidgets.QCheckBox()
                e.setChecked(bool(v))
                e.toggled.connect(self._redraw)
                self.inputs_form.addRow(label, e)
            else:
                shown = v * self.k if (kind == "stress" and v is not None) else v
                e = QtWidgets.QLineEdit("" if shown is None else format_number(shown, ".6g"))
                e.textChanged.connect(self._redraw)
                unit = f" [{self.unit}]" if kind == "stress" and self.unit else ""
                self.inputs_form.addRow(label + unit, e)
            self.edits[key] = e
        self._redraw()

    def _curve_changed(self, *_):
        last = getattr(self, "_last", None)
        if last in CURVES:  # what was typed for the previous curve, kept for a return to it
            try:
                self._inputs[last] = self.inputs(last)
            except (ValueError, KeyError):
                pass
        self._build()

    def inputs(self, c: Optional[str] = None) -> Dict[str, float]:
        """The values typed for curve ``c`` (the one shown), in model units."""
        from .numbers import parse_number
        c = c or self._key()
        out = {}
        for key, label, kind, _ in CURVES[c][2]:
            e = self.edits[key]
            if kind == "flag":
                out[key] = 1.0 if e.isChecked() else 0.0
                continue
            text = e.text().strip()
            if text == "":
                raise ValueError(f"{label}: enter a value")
            v = parse_number(text)
            if v <= 0 and kind != "flag":
                raise ValueError(f"{label}: must be more than zero")
            out[key] = v / self.k if kind == "stress" else v
        return out

    def material(self) -> NonlinearMaterial:
        c = self._key()
        self._last = c
        if c == "custom":
            return self._custom
        return make_curve(self.name, c, self.inputs(), self.mat, self.model)

    def _redraw(self, *_):
        try:
            nm = self.material()
            br = stress_strain(nm, self.cyclic.isChecked())
            if not all(np.all(np.isfinite(b[1])) for b in br):
                raise ValueError("the curve is not finite")
            concrete = nm.type.startswith("Concrete")
            self.plot.title = "Compression" if concrete else ""
            self.plot.set_data(br, self.k, self.unit, compression_up=concrete)
            self.tplot.setVisible(concrete)
            if concrete:
                tb = [b for b in stress_strain(nm, False)[1:]]  # the monotonic tension branch
                if (nm.params.get("ft") or 0.0) > 0 and tb:
                    # the same signs as the compression graph (compression +): tension to the
                    # left and down, so the two read as one curve
                    self.tplot.set_data(tb, self.k, self.unit, compression_up=True)
                else:
                    self.tplot.set_data([], self.k, self.unit, "No tensile strength (ft = 0): cracks at once")
            self._describe(nm)
        except (ValueError, TypeError, ZeroDivisionError, KeyError) as exc:
            self.plot.set_data([], self.k, self.unit, f"{exc}")
            self.result_label.setText("")

    def _describe(self, nm: NonlinearMaterial):
        p, k, u = nm.params, self.k, self.unit

        def g(v):
            return f"{v:.6g}"
        if nm.type.startswith("Concrete"):
            txt = (f"Peak {g(abs(p['fpc']) * k)} {u} at strain {abs(p['epsc0']):.4g};  "
                   f"ultimate strain {abs(p['epscu']):.4g} ({g(abs(p['fpcu']) * k)} {u})")
            if p.get("ft"):
                txt += f";  tension {g(p['ft'] * k)} {u}"
        elif nm.type == "ElasticPP":
            txt = f"Yield {g(p['E'] * p['epsyP'] * k)} {u} at strain {p['epsyP']:.4g}"
        else:
            txt = (f"Yield {g(p['Fy'] * k)} {u} at strain {p['Fy'] / p['E0']:.4g};  "
                   f"hardening {p['b'] * 100:.3g} % of E")
        self.result_label.setText(txt)
        names = {"fpc": "f'c", "epsc0": "\u03b5c0", "fpcu": "f'cu", "epscu": "\u03b5cu", "lam": "\u03bb (unloading)",
                 "ft": "ft", "Ets": "Ets (tension softening)", "Fy": "fy", "E0": "E", "b": "b", "R0": "R0",
                 "cR1": "cR1", "cR2": "cR2", "E": "E", "epsyP": "\u03b5y"}
        self.adv.setText("  ".join(f"{names.get(kk, kk)} = {v:.6g}" for kk, v in p.items() if v is not None)
                         + "\n(stresses in model units; compression negative)")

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
