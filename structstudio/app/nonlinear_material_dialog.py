"""Define > Materials > Nonlinear Properties: the uniaxial stress-strain curve of a material
for the nonlinear analyses.

A curve is chosen by its engineering name (unconfined concrete, bilinear / smooth /
elastic-perfectly plastic steel) and made from the material's own values (f'c, fy, fu, E -
read from the material, never typed twice) plus the few values that are the curve's own
(ultimate strains ...).  The graph is drawn by the engine's material - what an analysis uses.

Confined concrete is not offered here: confinement comes from the ties of a section (one
concrete serves many sections, each with a cover and a core), so it belongs to the section.
The engine material (``ConcreteMander``) and ``NonlinearMaterial.mander_concrete`` remain;
files that stored a confined curve on a material are read by
``Model.retire_material_confinement``.

Every material has a curve: the default one of its type until another is chosen; a curve
is stored (``Material.nonlinear`` -> a :class:`NonlinearMaterial` with ``curve`` and
``inputs``) only when it is not the default, and is made again whenever the material's
values change (:func:`regenerate`)."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from ..model.nonlinear import NonlinearMaterial
from ..model.properties import Material

# engine type -> title (a curve whose parameters were typed directly: no recipe)
MODELS: Dict[str, str] = {
    "Concrete02": "Concrete with tension softening (Kent-Park)",
    "Concrete01": "Concrete, no tension (Kent-Scott-Park)",
    "ConcreteMander": "Confined concrete (Mander)",
    "ConcreteThorenfeldt": "Concrete, Popovics-Thorenfeldt",
    "ConcreteEPP": "Concrete, elastic-perfectly plastic",
    "SteelPlateau": "Steel with yield plateau and hardening",
    "Steel02": "Steel, smooth yielding (Menegotto-Pinto)",
    "Steel01": "Steel, bilinear",
    "ElasticPP": "Elastic-perfectly plastic",
}
_NEED_LABEL = {"fc": "the compressive strength f'c", "fy": "the yield strength fy", "E": "the modulus of elasticity E"}
_MAT_LABEL = {"fc": "Compressive strength f'c", "fy": "Yield strength fy", "fu": "Tensile strength fu",
              "E": "Modulus of elasticity E"}

# the curves offered: key -> (title, help, material values it is made from, the values of its
# own [(key, label, kind, default)]).  kind: strain | ratio | stress (display units) |
# opt_strain / opt_ratio (blank = automatic) | flag
CURVES: Dict[str, Tuple[str, str, Tuple[str, ...], List[tuple]]] = {
    "unconfined": ("Unconfined concrete (Kent-Park)",
                   "Concrete without confinement: a parabola up to f'c at εc0, then a straight line down to "
                   "0.2 f'c at εcu. With εc0 = 2 f'c / E the curve starts with the modulus E of the material. "
                   "Confinement by ties or spirals is a property of the section (its core), not of the "
                   "material: it is not set here.",
                   ("fc", "E"), [
                       ("eps_c0", "Strain at f'c, εc0", "opt_strain", "2 f'c / E"),
                       ("eps_cu", "Ultimate strain εcu", "strain", 0.005),
                       ("tension", "Include tensile strength ft = 0.1 f'c", "flag", 1.0)]),
    "thorenfeldt": ("Popovics-Thorenfeldt (Collins & Mitchell)",
                    "A smooth curve that starts with E, rises to f'c and falls more steeply for stronger "
                    "concrete: σ = f'c·n·x / (n − 1 + x^(n·k)), x = ε/εc0, n = 0.8 + f'c/17, "
                    "k = 1 before the peak and 0.67 + f'c/62 (at least 1) after it (f'c in MPa); "
                    "εc0 = (f'c / E)·n / (n − 1). Confinement by ties is set with the section, not here.",
                    ("fc", "E"), [
                        ("eps_cu", "Ultimate strain εcu", "strain", 0.0035),
                        ("tension", "Include tensile strength ft = 0.1 f'c", "flag", 1.0)]),
    "hognestad": ("Hognestad",
                  "A parabola up to f'c at εc0 = 2 f'c / E (so it starts with E), then a straight line "
                  "down to 0.85 f'c at εcu = 0.0038.",
                  ("fc", "E"), [
                      ("eps_cu", "Ultimate strain εcu", "strain", 0.0038),
                      ("tension", "Include tensile strength ft = 0.1 f'c", "flag", 1.0)]),
    "concrete_epp": ("Elastic-perfectly plastic (simple)",
                     "Straight with slope E up to f'c, then constant f'c up to εcu - the simple curve "
                     "for hand checks. The stress stays f'c beyond εcu too: εcu is the strain limit "
                     "used by the checks.",
                     ("fc", "E"), [
                         ("eps_cu", "Ultimate strain εcu", "strain", 0.0035),
                         ("tension", "Include tensile strength ft = 0.1 f'c", "flag", 1.0)]),
    "plateau": ("Yield plateau and strain hardening (Mander)",
                "As mill tests of hot-rolled bars and mild steel show: elastic to fy, flat at fy (the "
                "yield plateau) up to εsh, then the hardening curve σ = fu − (fu − fy)·((εu − ε)/(εu − εsh))^p "
                "up to the material's fu at εu. Under cyclic load the plateau is followed until the first "
                "reversal after yielding; after it the bar yields gradually (Bauschinger effect, as Smooth). "
                "εsh is about 0.008-0.02 (take it from the mill certificate when known).",
                ("fy", "E"), [
                    ("eps_sh", "Strain at the start of hardening, εsh", "strain", None),
                    ("eps_u", "Strain at fu, εu", "strain", None),
                    ("p", "Hardening exponent p", "ratio", 2.0)]),
    "bilinear": ("Bilinear with strain hardening",
                 "Elastic up to fy with a sharp corner, then a straight line that reaches the "
                 "material's fu at εu (the slope follows from fy, fu and εu: to change it, change fu "
                 "or εu). Under cyclic load it unloads with E and yields again sharply at fy in the "
                 "other direction (square-cornered loops) - structural steel, simple models.",
                 ("fy", "E"), [
                     ("eps_u", "Strain at fu, εu", "strain", None)]),
    "smooth": ("Smooth yielding (Menegotto-Pinto)",
               "Under one-way load almost the same line as Bilinear (a slightly rounded knee). The "
               "difference is under cyclic load: after a reversal it yields early and gradually "
               "(Bauschinger effect), so the loops are rounded and narrower - as tests on "
               "reinforcing bars show; it dissipates less energy than Bilinear. The hardening slope "
               "follows from fy, the material's fu and εu.",
               ("fy", "E"), [
                   ("eps_u", "Strain at fu, εu", "strain", None)]),
    "epp": ("Elastic-perfectly plastic",
            "Elastic up to fy, then flat - simple and conservative.",
            ("fy", "E"), []),
}
# the first of each list is the default: the curve closest to tests and most used in practice -
# concrete: Popovics-Thorenfeldt (strength-dependent descent, starts with E); hot-rolled rebar
# and mild steel: the yield plateau and hardening of their tests; tendons and aluminium (no
# plateau): Menegotto-Pinto (Bauschinger effect under cyclic load).
_STEELS = ["plateau", "smooth", "bilinear", "epp"]
_CONCRETES = ["thorenfeldt", "unconfined", "hognestad", "concrete_epp"]
CURVES_BY_TYPE = {"Concrete": _CONCRETES, "Masonry": ["unconfined", "concrete_epp"],
                  "Steel": _STEELS, "Aluminum": ["smooth", "bilinear", "epp"], "Rebar": _STEELS,
                  "Tendon": ["smooth", "epp"]}
_EPS_U = {"Rebar": 0.10, "Steel": 0.15, "Tendon": 0.04}  # strain at the tensile strength (typical)
_EPS_SH = {"Rebar": 0.01, "Steel": 0.015}  # strain at the start of hardening (typical)


def curves_for(mtype: str) -> List[str]:
    return CURVES_BY_TYPE.get(mtype, list(CURVES))


def default_curve(mat: Material) -> str:
    """The curve a material has until another is chosen: the first of its type; a type
    with every curve (Other) by what the material has (fy: steel, else f'c: concrete)."""
    if mat.type in CURVES_BY_TYPE:
        return CURVES_BY_TYPE[mat.type][0]
    return "plateau" if (mat.fy or not mat.fc) else "thorenfeldt"


def missing_values(curve: str, mat: Material) -> List[str]:
    """What the material lacks for ``curve`` (words for a message)."""
    return [_NEED_LABEL[k] for k in CURVES[curve][2] if not getattr(mat, k, None)]


def default_inputs(curve: str, mat: Material, model) -> Dict[str, float]:
    """The values of the curve's own, as first shown (model units; the automatic ones absent)."""
    out: Dict[str, float] = {}
    for key, _, kind, d in CURVES[curve][3]:
        if kind in ("opt_strain", "opt_ratio"):
            continue  # blank: automatic
        if key == "eps_u":
            d = _EPS_U.get(mat.type, 0.10)
        elif key == "eps_sh":
            d = _EPS_SH.get(mat.type, 0.01)
        out[key] = float(d)
    return out


def clean_inputs(curve: str, inputs: Dict[str, float]) -> Dict[str, float]:
    """``inputs`` with only the curve's own values (those of the material - f'c, fy, E of an
    older version - are read from the material)."""
    keys = {r[0] for r in CURVES[curve][3]}
    out = {k: float(v) for k, v in (inputs or {}).items() if k in keys and v is not None}
    if any(k in (inputs or {}) for k in ("fc", "fy", "E")):
        # a curve stored by the first version of this form: it wrote its then defaults
        # (eps_c0 = 0.002) as if typed - it is the automatic value now.  (A typed hardening
        # ratio b of older laws is dropped above: b follows from the material's fu now.)
        if out.get("eps_c0") == 0.002:
            del out["eps_c0"]
    return out


def make_curve(name: str, curve: str, inputs: Dict[str, float], mat: Material, model=None) -> NonlinearMaterial:
    """The engine material of ``curve`` for material ``mat`` (its f'c / fy / fu / E) and the
    curve's own ``inputs`` (model units).  ValueError (in words) for values no curve can
    be made from."""
    if curve not in CURVES:
        raise ValueError(f"unknown curve {curve!r}")
    lack = missing_values(curve, mat)
    if lack:
        raise ValueError(f"The material has no value for {' and '.join(lack)}: enter it in the material form")
    inp = clean_inputs(curve, inputs)
    E = float(mat.E)
    note = ""
    if curve == "unconfined":
        fc = abs(float(mat.fc))
        ft_ratio = 0.1 if inp.get("tension", 1.0) else 0.0
        e0 = inp.get("eps_c0") or 2.0 * fc / E
        ecu = inp.get("eps_cu", 0.005)
        if not 0.0 < e0 < 0.02:
            raise ValueError(f"The strain at f'c (εc0 = {e0:.4g}) is out of range (0 to 0.02): check f'c and E "
                             f"of the material, or type εc0")
        if ecu <= 1.05 * e0:
            raise ValueError(f"The ultimate strain εcu ({ecu:.4g}) must be larger than the strain at f'c "
                             f"(εc0 = {e0:.4g})")
        if ecu > 0.1:
            raise ValueError(f"The ultimate strain εcu ({ecu:.4g}) is out of range (up to 0.1)")
        nm = NonlinearMaterial.unconfined_concrete(name, fc, e0, ecu, ft_ratio)
    elif curve in ("thorenfeldt", "hognestad", "concrete_epp"):
        fc = abs(float(mat.fc))
        ft = (0.1 * fc) if inp.get("tension", 1.0) else 0.0
        ecu = inp.get("eps_cu", CURVES[curve][3][0][3])
        if curve == "thorenfeldt":
            units = getattr(model, "units", None)
            if units is None:
                raise ValueError("This curve needs the units of the model (f'c in MPa)")
            fmpa = fc * units.factor("stress") / 1e6
            n = 0.8 + fmpa / 17.0
            if n <= 1.05:
                raise ValueError(f"f'c = {fmpa:.3g} MPa is too low for this curve (n = 0.8 + f'c/17 must be above 1)")
            k = max(1.0, 0.67 + fmpa / 62.0)
            e0 = fc / E * n / (n - 1.0)
            x = ecu / e0
            fcu = fc * x * n / (n - 1.0 + x ** (n * k)) if x > 1.0 else fc
        elif curve == "hognestad":
            e0, fcu = 2.0 * fc / E, 0.85 * fc
        else:
            e0, fcu = fc / E, fc
        if not 0.0 < e0 < 0.02:
            raise ValueError(f"The strain at f'c (εc0 = {e0:.4g}) is out of range (0 to 0.02): check f'c and E "
                             f"of the material")
        if ecu <= 1.05 * e0:
            raise ValueError(f"The ultimate strain εcu ({ecu:.4g}) must be larger than the strain at f'c "
                             f"(εc0 = {e0:.4g})")
        if ecu > 0.1:
            raise ValueError(f"The ultimate strain εcu ({ecu:.4g}) is out of range (up to 0.1)")
        # unloading slope ratio: 0.1, raised when needed for a continuous unloading branch
        lam = min(0.95, max(0.1, 1.02 * fcu / (E * ecu)))
        if lam > 0.1:
            note = f"unloading ratio λ = {lam:.3g} (0.1 would make the unloading branch jump)"
        common = {"fpc": -fc, "epsc0": -e0, "epscu": -ecu, "lam": lam, "ft": ft, "Ets": 0.1 * E}
        if curve == "thorenfeldt":
            nm = NonlinearMaterial(name, "ConcreteThorenfeldt", dict(common, Ec=E, k=k))
        elif curve == "hognestad":
            nm = NonlinearMaterial(name, "Concrete02", dict(common, fpcu=-fcu))
        else:
            nm = NonlinearMaterial(name, "ConcreteEPP", common)
    else:
        fy = float(mat.fy)
        ey = fy / E
        if not ey < 0.05:
            raise ValueError(f"The yield strain fy / E = {ey:.4g} is out of range: check fy and E of the material")
        if curve == "epp":
            nm = NonlinearMaterial(name, "ElasticPP", {"E": E, "epsyP": ey})
        else:
            eu = inp.get("eps_u") or _EPS_U.get(mat.type, 0.10)
            if eu <= 1.5 * ey or eu > 0.5:
                raise ValueError(f"The strain at fu (εu = {eu:.4g}) must be well beyond the yield strain "
                                 f"({ey:.4g}) and not above 0.5")
            # the hardening slope is not typed: it follows from the material's fu, so the curve
            # and the material never disagree about the tensile strength
            fu = float(mat.fu) if mat.fu else 0.0
            if fu >= fy:
                b = (fu - fy) / (E * (eu - ey))
                note = "reaches fu at εu" if fu > fy else "fu = fy: no hardening"
            else:  # no tensile strength given: the usual least ratio fu / fy = 1.25
                b = 0.25 * fy / (E * (eu - ey))
                note = "the material has no fu: fu = 1.25 fy assumed - enter fu in the material"
            if not 0.0 <= b < 1.0:
                raise ValueError(f"The hardening ratio b ({b:g}) must be between 0 and 1 (1 % is typed 0.01)")
            inp["eps_u"] = eu
            if curve == "plateau":
                esh = inp.get("eps_sh") or _EPS_SH.get(mat.type, 0.01)
                pw = inp.get("p", 2.0)
                if not 1.05 * ey < esh < 0.95 * eu:
                    raise ValueError(f"The strain at the start of hardening (εsh = {esh:.4g}) must lie between "
                                     f"the yield strain ({ey:.4g}) and εu ({eu:.4g})")
                if not 1.0 <= pw <= 10.0:
                    raise ValueError(f"The hardening exponent p ({pw:g}) must be between 1 and 10 (2 is usual)")
                fu_ = fu if fu >= fy else 1.25 * fy
                inp["eps_sh"], inp["p"] = esh, pw
                nm = NonlinearMaterial(name, "SteelPlateau", {"Fy": fy, "E0": E, "fu": fu_, "epssh": esh,
                                                              "epssu": eu, "p": pw, "R0": 18.0,
                                                              "cR1": 0.925, "cR2": 0.15})
            elif curve == "bilinear":
                nm = NonlinearMaterial.bilinear_steel(name, fy, E, b)
            else:
                nm = NonlinearMaterial.rebar(name, fy, E, b)
    nm.curve, nm.inputs, nm.notes = curve, inp, note
    return nm


def default_nonlinear(mat: Material, model, name: Optional[str] = None) -> NonlinearMaterial:
    """The curve a material has until another is chosen (ValueError: the material lacks a
    value it needs, in words)."""
    curve = default_curve(mat)
    return make_curve(name or mat.name, curve, default_inputs(curve, mat, model), mat, model)


def is_default(law: NonlinearMaterial, mat: Material, model) -> bool:
    """``law`` is the default curve of ``mat`` with its default values."""
    if law.curve != default_curve(mat):
        return False
    a, b = clean_inputs(law.curve, law.inputs), default_inputs(law.curve, mat, model)
    return set(a) == set(b) and all(abs(a[k] - b[k]) <= 1e-9 * max(1.0, abs(b[k])) for k in a)


def regenerate(law: NonlinearMaterial, mat: Material, model) -> NonlinearMaterial:
    """``law`` made again from the material's present values (a law with a recipe; one typed
    directly is returned as it is)."""
    if law.curve not in CURVES:
        return law
    return make_curve(law.name, law.curve, law.inputs, mat, model)


def law_title(law: NonlinearMaterial) -> str:
    return CURVES[law.curve][0] if law.curve in CURVES else MODELS.get(law.type, law.type)


# ------------------------------------------------------------------ the curve as points
def _engine(nm: NonlinearMaterial):
    from ..engine.nonlinear.materials import make_material
    return make_material(nm.type, {k: v for k, v in nm.params.items() if v is not None})


def _concrete_shape(nm: NonlinearMaterial):
    """(Ec, strain at the peak, peak stress, ultimate strain, stress there, ft) - positive."""
    p = nm.params
    m = _engine(nm)
    ec0, ecu = abs(p["epsc0"]), abs(p["epscu"])
    Ec = float(m.initial_tangent[0])
    fcu = abs(float(getattr(m, "fcu", p.get("fpcu", 0.0)) or 0.0))
    ft = abs(p.get("ft") or 0.0) if nm.type != "Concrete01" else 0.0
    return Ec, ec0, abs(p["fpc"]), ecu, fcu, ft


def stress_strain(nm: NonlinearMaterial, cyclic: bool = False) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Branches (strain, stress) of the engine material ``nm`` (model units, tension +):
    monotonic - concrete: compression, tension; steel: tension, compression - or one cyclic
    history of growing amplitude.  The monotonic branches pass through the key points
    (peak, ultimate strain, yield)."""
    t = nm.type

    def run(path):
        m = _engine(nm)
        s = []
        for e in path:
            m.set_trial(np.array([e]))
            s.append(float(m.stress[0]))
            m.commit()
        return np.asarray(path, float), np.asarray(s, float)

    def mono(end, keys, n=160):
        pts = np.unique(np.concatenate([np.linspace(0.0, abs(end), n), [k for k in keys if 0.0 < k < abs(end)]]))
        return run(np.sign(end) * pts)
    if t.startswith("Concrete"):
        Ec, ec0, _, ecu, _, ft = _concrete_shape(nm)
        et0 = ft / Ec if ft > 0 else 0.0
        et = 12.5 * et0 if ft > 0 else 0.1 * ec0  # (to the end of the tension softening)
        if cyclic:
            path = [0.0]
            for a in (0.5, 1.0, 1.5, 2.0, 3.0):
                amp = min(a * ec0, 1.25 * ecu)
                path += list(np.linspace(path[-1], -amp, 40)) + list(np.linspace(-amp, 0.6 * et, 40))
            return [run(path)]
        return [mono(-1.3 * ecu, (ec0, ecu)), mono(et, (et0,), 80)]
    p = nm.params
    ey = abs(p["epsyP"]) if t == "ElasticPP" else abs(p["Fy"] / p["E0"])
    eu = (nm.inputs or {}).get("eps_u")
    if cyclic:
        path = [0.0]
        for a in (1.0, 2.0, 4.0, 6.0, 8.0):
            amp = a * ey
            path += list(np.linspace(path[-1], amp, 40)) + list(np.linspace(amp, -amp, 80))
        return [run(path)]
    emax = 1.1 * eu if eu else max(10.0 * ey, 0.02)
    keys = (ey, eu or 0.0, p.get("epssh", 0.0))
    return [mono(emax, keys, 240), mono(-emax, keys, 240)]


def key_points(nm: NonlinearMaterial) -> Dict[str, Tuple[float, float]]:
    """The named points of the curve (strain, stress; model units, tension +)."""
    if nm.type.startswith("Concrete"):
        Ec, ec0, fc, ecu, fcu, ft = _concrete_shape(nm)
        out = {"peak": (-ec0, -fc), "ultimate": (-ecu, -fcu)}
        if ft > 0:
            out["tension"] = (ft / Ec, ft)
        return out
    p = nm.params
    if nm.type == "ElasticPP":
        return {"yield": (p["epsyP"], p["E"] * p["epsyP"])}
    ey = p["Fy"] / p["E0"]
    out = {"yield": (ey, p["Fy"])}
    if nm.type == "SteelPlateau":
        out["hardening"] = (p["epssh"], p["Fy"])
    eu = (nm.inputs or {}).get("eps_u")
    if eu:
        m = _engine(nm)
        for e in np.linspace(0.0, eu, 400)[1:]:
            m.set_trial(np.array([e]))
            m.commit()
        out["at_eu"] = (eu, float(m.stress[0]))
    return out


def _n6(v: float) -> str:
    """A number to six significant digits, written out (25000000, not 2.5e+07)."""
    v = float(f"{v:.6g}")
    return f"{v:.12g}" if 1e-4 <= abs(v) < 1e15 or v == 0 else f"{v:.6g}"


# ------------------------------------------------------------------------------- graph
class StressStrainPlot(QtWidgets.QWidget):
    """A small stress-strain graph: axes through zero, ticks, the curve(s) and named points."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(380, 260)
        self.branches: List[Tuple[np.ndarray, np.ndarray]] = []
        self.markers: List[Tuple[float, float, str]] = []
        self.k_stress, self.stress_unit = 1.0, ""
        self.message = ""
        self.compression_up = False
        self.title = ""

    def set_data(self, branches, k_stress: float, unit: str, message: str = "", compression_up: bool = False,
                 markers=()):
        """``compression_up``: concrete - compression drawn positive (strain and stress).
        ``markers``: [(strain, stress, text)] in the signs of ``branches``."""
        sg = -1.0 if compression_up else 1.0
        self.branches = [(sg * e, sg * s) for e, s in branches]
        self.markers = [(sg * e, sg * s, text) for e, s, text in markers]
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
        return [start + i * step for i in range(int((hi - start) / step + 1e-9) + 1)]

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
            p.drawText(self.rect().adjusted(12, 8, -12, -8), QtCore.Qt.AlignCenter | QtCore.Qt.TextWordWrap,
                       self.message or "No curve")
            return
        if self.title:
            p.setPen(fg)
            p.drawText(QtCore.QRectF(L, 0, w, T + 2), QtCore.Qt.AlignLeft | QtCore.Qt.AlignBottom, self.title)
        xs = np.concatenate([b[0] for b in self.branches])
        ys = np.concatenate([b[1] for b in self.branches]) * self.k_stress
        x0, x1 = min(float(xs.min()), 0.0), max(float(xs.max()), 0.0)
        y0, y1 = min(float(ys.min()), 0.0), max(float(ys.max()), 0.0)
        dx, dy = (x1 - x0) or 1.0, (y1 - y0) or 1.0
        x0, x1, y0, y1 = x0 - 0.04 * dx, x1 + 0.04 * dx, y0 - 0.08 * dy, y1 + 0.10 * dy

        def X(x):
            return L + (x - x0) / (x1 - x0) * w

        def Y(y):
            return T + (y1 - y) / (y1 - y0) * h
        grid = QtGui.QColor(fg)
        grid.setAlpha(40)
        f = p.font()
        f.setPointSizeF(max(7.0, f.pointSizeF() - 1))
        p.setFont(f)
        fm = p.fontMetrics()
        for tx in self._ticks(x0, x1):
            p.setPen(grid)
            p.drawLine(QtCore.QPointF(X(tx), T), QtCore.QPointF(X(tx), T + h))
            p.setPen(fg)
            p.drawText(QtCore.QRectF(X(tx) - 30, T + h + 2, 60, 14), QtCore.Qt.AlignHCenter, _n6(tx))
        for ty in self._ticks(y0, y1):
            p.setPen(grid)
            p.drawLine(QtCore.QPointF(L, Y(ty)), QtCore.QPointF(L + w, Y(ty)))
            p.setPen(fg)
            p.drawText(QtCore.QRectF(0, Y(ty) - 7, L - 4, 14), QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter,
                       _n6(ty))
        p.setPen(QtGui.QPen(fg, 1.2))
        p.drawLine(QtCore.QPointF(L, Y(0)), QtCore.QPointF(L + w, Y(0)))
        p.drawLine(QtCore.QPointF(X(0), T), QtCore.QPointF(X(0), T + h))
        sign = " (compression +)" if self.compression_up else ""
        p.drawText(QtCore.QRectF(L, T + h + 18, w, 16), QtCore.Qt.AlignHCenter, "Strain" + sign)
        unit = f" [{self.stress_unit}]" if self.stress_unit else ""
        # the longest stress label that fits the height of the graph (a short graph: no clipping)
        ylab = next((t for t in ("Stress" + sign + unit, "Stress" + unit, "Stress")
                     if fm.horizontalAdvance(t) <= h + B - 6), "")
        p.save()
        p.translate(12, T + h / 2)
        p.rotate(-90)
        tw = fm.horizontalAdvance(ylab)
        p.drawText(QtCore.QRectF(-tw / 2 - 2, -10, tw + 4, 16), QtCore.Qt.AlignHCenter, ylab)
        p.restore()
        red = QtGui.QColor(200, 40, 40)
        p.setPen(QtGui.QPen(red, 2.0))
        p.setBrush(QtCore.Qt.NoBrush)
        for ex, sy in self.branches:
            path = QtGui.QPainterPath(QtCore.QPointF(X(ex[0]), Y(sy[0] * self.k_stress)))
            for a, b in zip(ex[1:], sy[1:]):
                path.lineTo(QtCore.QPointF(X(a), Y(b * self.k_stress)))
            p.drawPath(path)
        # named points: their text inside the graph, apart from each other and - where there
        # is room - off the curve and the axes
        line_pts = []
        for ex, sy in self.branches:
            px_, py_ = X(ex), Y(sy * self.k_stress)
            for i in range(len(px_) - 1):
                n = max(1, int(max(abs(px_[i + 1] - px_[i]), abs(py_[i + 1] - py_[i])) // 5))
                for t in range(n):
                    line_pts.append((px_[i] + (px_[i + 1] - px_[i]) * t / n, py_[i] + (py_[i + 1] - py_[i]) * t / n))
        line_pts = np.array(line_pts) if line_pts else np.zeros((0, 2))
        used: List[QtCore.QRectF] = []
        for mx, my, text in self.markers:
            px, py = X(mx), Y(my * self.k_stress)
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(red)
            p.drawEllipse(QtCore.QPointF(px, py), 3.5, 3.5)
            tw = fm.horizontalAdvance(text)
            best = None
            for ox, oy in ((8, -8), (8, 16), (-8 - tw, -8), (-8 - tw, 16), (-tw / 2, -12), (-tw / 2, 20),
                           (14, 4), (-14 - tw, 4), (8, -22), (-8 - tw, -22), (8, 30), (-8 - tw, 30)):
                r = QtCore.QRectF(px + ox, py + oy - fm.ascent(), tw, fm.height())
                if r.left() < L + 2 or r.right() > L + w or r.top() < T or r.bottom() > T + h \
                        or any(r.intersects(u) for u in used):
                    continue
                g = r.adjusted(-3, -2, 3, 2)
                hits = int(np.count_nonzero((line_pts[:, 0] >= g.left()) & (line_pts[:, 0] <= g.right())
                                            & (line_pts[:, 1] >= g.top()) & (line_pts[:, 1] <= g.bottom())))
                hits += 20 * (g.left() <= X(0) <= g.right()) + 20 * (g.top() <= Y(0) <= g.bottom())  # the axes
                if best is None or hits < best[0]:
                    best = (hits, r)
                if hits == 0:
                    break
            r = best[1] if best else QtCore.QRectF(min(max(px + 8, L + 2), L + w - tw), py - 8 - fm.ascent(), tw, fm.height())
            used.append(r)
            p.setPen(fg)
            p.drawText(r, QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter, text)


# ------------------------------------------------------------------------------ dialog
class NonlinearMaterialDialog(QtWidgets.QDialog):
    """The stress-strain curve of one material: choose a curve, see what it takes from the
    material, type the values of its own, see the graph.

    After OK: ``is_default`` - the default curve of the type with its default values
    (nothing to store: ``result`` is None); else ``result`` - the :class:`NonlinearMaterial`
    to store under ``result.name``.  ``name``: the name a new law takes."""

    def __init__(self, mat: Material, model, current: Optional[NonlinearMaterial], parent=None,
                 name: Optional[str] = None):
        super().__init__(parent)
        self.mat, self.model = mat, model
        self.setWindowTitle(f"Nonlinear Properties - {mat.name} ({mat.type})")
        self.resize(940, 580)
        self.result: Optional[NonlinearMaterial] = None
        self.is_default = False
        from .panels import field_unit
        import dataclasses as _dc
        fE = next(f for f in _dc.fields(Material) if f.name == "E")
        self.k, unit = field_unit(mat, fE)  # stress: model -> shown (Options > Display Units)
        self.unit = unit or ""
        self.name = current.name if current is not None else (name or mat.name)
        self._custom = current if (current is not None and current.curve not in CURVES) else None
        self._inputs: Dict[str, Dict[str, float]] = {}
        if current is not None and current.curve in CURVES:
            self._inputs[current.curve] = clean_inputs(current.curve, current.inputs)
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
        dim = QtGui.QColor(self.palette().color(QtGui.QPalette.WindowText))
        dim.setAlpha(170)  # (a quieter text in either theme)
        hp = self.help.palette()
        hp.setColor(QtGui.QPalette.WindowText, dim)
        self.help.setPalette(hp)
        left.addWidget(self.help)
        self.mat_box = QtWidgets.QGroupBox("From the material (change them in the material form)")
        self.mat_form = QtWidgets.QFormLayout(self.mat_box)
        left.addWidget(self.mat_box)
        self.inputs_box = QtWidgets.QGroupBox("Values of this curve")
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
        self.status = QtWidgets.QLabel(
            "Stored with the material. In this version the nonlinear analyses read the materials named in the "
            "fiber sections: this curve is not applied to them automatically yet.")
        self.status.setWordWrap(True)
        self.status.setPalette(hp)
        left.addWidget(self.status)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        self.default_button = bb.addButton("Default curve", QtWidgets.QDialogButtonBox.ResetRole)
        self.default_button.setToolTip("The default curve of this material type, with its default values")
        self.default_button.clicked.connect(self.reset_default)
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
        self.tplot.setMinimumSize(300, 190)
        # cyclic loading, shown all the time for every material: the curves of one material
        # differ most there (unloading, reloading, the Bauschinger effect of steel)
        self.cplot = StressStrainPlot()
        self.cplot.setMinimumSize(300, 190)
        below = QtWidgets.QHBoxLayout()
        below.addWidget(self.tplot, 1)
        below.addWidget(self.cplot, 1)
        right.addLayout(below, 2)
        lay.addLayout(right, 1)
        self.edits: Dict[str, QtWidgets.QWidget] = {}
        start = current.curve if (current is not None and current.curve in CURVES
                                  and current.curve in curves_for(mat.type)) else (
            "custom" if self._custom is not None else default_curve(mat))
        self.curve.setCurrentIndex(max(0, self.curve.findData(start)))
        self._last = self._key()
        self.curve.currentIndexChanged.connect(self._curve_changed)
        self._build()

    # ---- the form -----------------------------------------------------------
    def _key(self):
        return self.curve.currentData()

    def _number(self, v) -> str:
        from .numbers import format_number
        return format_number(v, ".12g")

    def _build(self):
        for form in (self.mat_form, self.inputs_form):
            while form.rowCount():
                form.removeRow(0)
        self.edits.clear()
        c = self._key()
        if c is None:  # (no entry chosen: the default curve of the material)
            self.curve.setCurrentIndex(max(0, self.curve.findData(default_curve(self.mat))))
            return
        if c == "custom":
            self.help.setText("The parameters of this curve were typed directly (an older file, or a material "
                              "made for a fiber section). Choose a curve above to make it from the material.")
            self.mat_box.setVisible(False)
            self.inputs_box.setVisible(False)
            self._redraw()
            return
        title, help_, needs, rows = CURVES[c]
        self.help.setText(help_)
        self.mat_box.setVisible(True)
        u = f" [{self.unit}]" if self.unit else ""
        shown = list(needs) + (["fu"] if c in ("bilinear", "smooth") else [])
        for key in shown:
            v = getattr(self.mat, key, None)
            lab = QtWidgets.QLabel(self._number(abs(v) * self.k) if v else
                                   ("not given" if key == "fu" else "NOT GIVEN - enter it in the material form"))
            lab.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            self.mat_form.addRow(_MAT_LABEL[key] + u, lab)
        self.inputs_box.setVisible(bool(rows))
        inp = self._inputs.get(c)
        if inp is None:
            inp = default_inputs(c, self.mat, self.model)
        self._inputs[c] = dict(inp)
        for key, label, kind, auto in rows:
            v = inp.get(key)
            if kind == "flag":
                e = QtWidgets.QCheckBox()
                e.setChecked(bool(v if v is not None else 1.0))
                e.toggled.connect(self._redraw)
                self.inputs_form.addRow(label, e)
            else:
                stress = kind == "stress"
                e = QtWidgets.QLineEdit("" if v is None else self._number(v * self.k if stress else v))
                if kind.startswith("opt_"):
                    e.setPlaceholderText(f"auto: {auto}")
                    label += " (blank = auto)"
                e.setMinimumWidth(110)
                e.textChanged.connect(self._redraw)
                self.inputs_form.addRow(label + (u if stress else ""), e)
            self.edits[key] = e
        self._redraw()

    def _curve_changed(self, *_):
        last = self._last
        if last in CURVES:  # what was typed for the previous curve, kept for a return to it
            try:
                self._inputs[last] = self.inputs(last)
            except (ValueError, KeyError):
                pass
        self._last = self._key()
        self._build()

    def reset_default(self):
        """The default curve of the type, with its default values."""
        c = default_curve(self.mat)
        self._inputs.pop(c, None)
        i = self.curve.findData(c)
        if i == self.curve.currentIndex():
            self._build()
        else:
            self._last = None  # (nothing of the curve left is kept)
            self.curve.setCurrentIndex(i)

    def inputs(self, c: Optional[str] = None) -> Dict[str, float]:
        """The values typed for curve ``c`` (the one shown), in model units; a blank
        automatic value is absent."""
        from .numbers import parse_number
        c = c or self._key()
        out = {}
        for key, label, kind, _ in CURVES[c][3]:
            e = self.edits[key]
            if kind == "flag":
                out[key] = 1.0 if e.isChecked() else 0.0
                continue
            text = e.text().strip()
            if text == "":
                if kind.startswith("opt_"):
                    continue
                raise ValueError(f"{label}: enter a value")
            try:
                v = parse_number(text)
            except ValueError as exc:
                raise ValueError(f"{label}: {exc}") from None
            if v < 0 or (v == 0 and kind != "opt_ratio"):
                raise ValueError(f"{label}: must be more than zero")
            out[key] = v / self.k if kind == "stress" else v
        return out

    def material(self) -> NonlinearMaterial:
        c = self._key()
        if c == "custom":
            return self._custom
        return make_curve(self.name, c, self.inputs(), self.mat, self.model)

    def _redraw(self, *_):
        try:
            nm = self.material()
            concrete = nm.type.startswith("Concrete")
            br = stress_strain(nm, False)
            if not all(np.all(np.isfinite(b[1])) for b in br):
                raise ValueError("These values give no finite curve")
            kp = key_points(nm)
            k, u = self.k, self.unit

            def at(point, word):
                e, s = kp[point]
                return (e, s, f"{word} {_n6(abs(s) * k)} at {abs(e):.4g}")
            if concrete:
                marks = [at("peak", "f'cc" if nm.type == "ConcreteMander" else "f'c"), at("ultimate", "εcu:")]
            else:
                marks = ([at("yield", "fy")] + ([at("hardening", "εsh:")] if "hardening" in kp else [])
                         + ([at("at_eu", "εu:")] if "at_eu" in kp else []))
            self.plot.title = "Compression" if concrete else "Monotonic loading"
            self.plot.set_data(br, k, u, compression_up=concrete, markers=marks)
            if concrete:
                self.cplot.title = "Cyclic loading"
            else:
                self.cplot.title = "Cyclic loading (to ±8 εy)"
            self.cplot.set_data(stress_strain(nm, True), k, u, compression_up=concrete)
            self.tplot.setVisible(concrete)
            if concrete:
                tb = stress_strain(nm, False)[1:]  # the monotonic tension branch
                if "tension" in kp and tb:
                    # the same signs as the compression graph (compression +): tension to the
                    # left and down, so the two read as one curve
                    self.tplot.set_data(tb, k, u, compression_up=True, markers=[at("tension", "ft")])
                else:
                    self.tplot.set_data([], k, u, "No tensile strength (ft = 0): the concrete cracks at once")
            self._describe(nm, kp)
        except (ValueError, TypeError, KeyError, ArithmeticError) as exc:
            text = "These values give no curve" if isinstance(exc, ArithmeticError) else str(exc)
            self.plot.set_data([], self.k, self.unit, text)
            self.tplot.set_data([], self.k, self.unit, " ")
            self.cplot.set_data([], self.k, self.unit, " ")
            self.result_label.setText("")
            self.adv.setText("")

    def _describe(self, nm: NonlinearMaterial, kp):
        p, k, u = nm.params, self.k, self.unit

        g = _n6
        if nm.type.startswith("Concrete"):
            Ec, ec0, fc, ecu, fcu, ft = _concrete_shape(nm)
            txt = (f"Peak {g(fc * k)} {u} at strain {ec0:.4g};  ultimate strain {ecu:.4g} ({g(fcu * k)} {u});  "
                   f"initial stiffness {g(Ec * k)} {u}")
            if ft:
                txt += f";  tensile strength {g(ft * k)} {u}"
        elif nm.type == "ElasticPP":
            txt = f"Yield {g(p['E'] * p['epsyP'] * k)} {u} at strain {p['epsyP']:.4g}"
        elif nm.type == "SteelPlateau":
            esh_slope = p["p"] * (p["fu"] - p["Fy"]) / (p["epssu"] - p["epssh"])
            txt = (f"Yield {g(p['Fy'] * k)} {u} at strain {p['Fy'] / p['E0']:.4g};  plateau to εsh = "
                   f"{p['epssh']:.4g};  hardening starts with {esh_slope / p['E0'] * 100:.3g} % of E")
        else:
            txt = (f"Yield {g(p['Fy'] * k)} {u} at strain {p['Fy'] / p['E0']:.4g};  "
                   f"hardening b = {p['b'] * 100:.3g} % of E")
            if "at_eu" in kp:
                txt += f";  {g(kp['at_eu'][1] * k)} {u} at εu = {kp['at_eu'][0]:.4g}"
                txt += ". The curve goes on beyond εu: the bar does not break in the analysis"
        if nm.notes:
            txt += f"  ({nm.notes})"
        self.result_label.setText(txt)
        names = {"fpc": "f'c", "epsc0": "εc0", "fpcu": "f'cu", "epscu": "εcu", "lam": "λ (unloading)",
                 "ft": "ft", "Ets": "Ets (tension softening)", "Fy": "fy", "E0": "E", "b": "b", "R0": "R0",
                 "cR1": "cR1", "cR2": "cR2", "E": "E", "epsyP": "εy", "Ec": "Ec", "k": "k (after the peak)",
                 "fu": "fu", "epssh": "εsh", "epssu": "εu", "p": "p"}
        self.adv.setText("  ".join(f"{names.get(kk, kk)} = {v:.6g}" for kk, v in p.items() if v is not None)
                         + "\n(stresses in model units; compression negative)")

    # ---- result ---------------------------------------------------------------
    def _ok(self):
        try:
            nm = self.material()
            stress_strain(nm)
        except Exception as exc:  # noqa: BLE001
            text = "These values give no curve" if isinstance(exc, ArithmeticError) else str(exc)
            QtWidgets.QMessageBox.warning(self, "Nonlinear properties", text)
            return
        self.is_default = nm.curve in CURVES and is_default(nm, self.mat, self.model)
        self.result = None if self.is_default else nm
        self.accept()
