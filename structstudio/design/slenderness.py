"""Slenderness of concrete columns: the moment magnification method of ACI 318-19 6.6.4, for
the interaction diagram (Design > Concrete Frame Design > Interaction Diagram).

For each load combination (each alternative of an envelope on its own) the column's moments
about each local axis are magnified:

* nonsway (6.6.4.5): Mc = delta M2, delta = Cm / (1 - Pu / (0.75 Pc)) >= 1, Cm = 0.6 - 0.4 M1/M2
  (M1/M2 negative in single curvature; 1.0 with loads along the column), M2 at least
  M2,min = Pu (15 + 0.03 h) mm (6.6.4.5.4; then Cm = 1.0); neglected when
  k lu / r <= 34 + 12 M1/M2 and <= 40 (6.2.5.1b, c);
* sway (6.6.4.6): the ends M = Mns + delta_s Ms, delta_s = 1 / (1 - sum Pu / (0.75 sum Pc)) >= 1
  over the columns of the story (6.6.4.6.2b), or 1 when the cases with lateral load are solved
  with the stiffness of a P-Delta case (6.6.4.6.2c), then 6.6.4.5 along the length with those
  ends (6.6.4.6.4); neglected when k lu / r <= 22 (6.2.5.1a).
* Pc = pi^2 (EI)eff / (k lu)^2 (6.6.4.4.2); (EI)eff = 0.4 Ec Ig / (1 + beta_dns) (6.6.4.4.4a) or
  (0.2 Ec Ig + Es Ise) / (1 + beta_dns) (b); beta_dns = factored sustained axial load / factored
  axial load of the same combination (sway: beta_ds = 0, no sustained lateral load is taken).
* k: nonsway 1.0 (6.6.4.4.3); sway from the alignment chart (Fig. R6.2.5.1, its equation) with
  psi = sum(EI / l) of the columns / sum(EI / l) of the beams at each end, I by Table
  6.6.3.1.1(a) (columns 0.70 Ig, beams 0.35 Ig), the beams weighted by the square of the cosine
  between them and the direction of sway; a joint whose rotations are held: psi = 0; nothing
  framing in: psi = infinite.  Typed values are used as they are.
* lu: the column's length less the depth of the deepest beam at its top joint (the beams hang
  below the floor's joints), unless typed.
* 6.2.5.3: the second-order moment over 1.4 times the first-order one is reported.

Sway / nonsway (6.6.4.1): typed for a column and axis, else (owner's ask) from the story's
stability index Q = sum Pu Delta_o / (Vus lc) <= 0.05 nonsway (6.6.4.3b), worked out for each
combination from the analysis (:func:`story_flexibility`, :func:`story_axial`); no lateral load
case in the model: sway (on the safe side).  The parts of
a combination: its load cases with a lateral load (wind / seismic / notional patterns, X / Y
accelerations, a response spectrum) are the sway part, the others the nonsway part; the
sustained part: the cases loading Dead or SuperDead patterns (a case loading those and others
is taken whole - beta_dns on the high side).  A response spectrum has no sign: its part is
added to the nonsway one in the worse sense and Cm is then 1.0.

Units: SI (N, m) inside; P compression positive."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SUSTAINED_TYPES = ("Dead", "SuperDead")
LATERAL_TYPES = ("Wind", "Seismic", "Notional")
PSI_INF = 1e6


class SlenderError(ValueError):
    pass


@dataclass
class AxisResult:
    axis: str  # "2" (Mu2) or "3" (Mu3)
    sway: bool
    k: float
    lu: float
    r: float
    klu_r: float
    limit: float  # the slenderness that may be neglected (6.2.5.1)
    neglected: bool
    M1: float = 0.0  # first-order ends (sway: magnified), signed
    M2: float = 0.0
    M2min: float = 0.0
    Cm: float = 1.0
    EI: float = 0.0
    Pc: float = 0.0
    delta_s: float = 1.0
    delta: float = 1.0
    Mc: float = 0.0  # the design moment (magnitude)
    M_first: float = 0.0  # the largest first-order end moment (magnitude)
    notes: List[str] = field(default_factory=list)

    @property
    def M_base(self) -> float:
        """The first-order moment 6.2.5.3 compares with: the largest end, at least M2,min."""
        return max(self.M_first, self.M2min)

    @property
    def over_14(self) -> bool:
        return self.M_base > 0 and self.Mc > 1.4 * self.M_base * (1 + 1e-9)


@dataclass
class SlenderResult:
    combo: str
    Pu: float
    beta_dns: float
    axes: Dict[str, AxisResult]
    unstable: bool = False
    notes: List[str] = field(default_factory=list)

    @property
    def Mc2(self) -> float:
        return self.axes["2"].Mc

    @property
    def Mc3(self) -> float:
        return self.axes["3"].Mc


# ----------------------------------------------------------------------------- the model
def _xyz(model, pname) -> np.ndarray:
    p = model.points[pname]
    return np.array([p.x, p.y, p.z], float) * model.units.factor("length")


def is_vertical(model, fname: str) -> bool:
    f = model.frames[fname]
    a, b = _xyz(model, f.point_i), _xyz(model, f.point_j)
    v = b - a
    n = float(np.linalg.norm(v))
    return n > 0 and abs(v[2]) / n > 0.999


def _frames_at(model, pname: str) -> List[str]:
    return [n for n, f in model.frames.items() if pname in (f.point_i, f.point_j)
            and (f.type or "") not in ("Null", "Rigid")]


def _top_bottom(model, fname: str) -> Tuple[str, str]:
    f = model.frames[fname]
    return (f.point_j, f.point_i) if _xyz(model, f.point_j)[2] >= _xyz(model, f.point_i)[2] else (f.point_i, f.point_j)


def column_axes(model, fname: str) -> np.ndarray:
    from ..mesh.geometry import frame_axes
    f = model.frames[fname]
    return frame_axes(_xyz(model, f.point_i), _xyz(model, f.point_j), f.angle)


def frame_length(model, fname: str) -> float:
    f = model.frames[fname]
    return float(np.linalg.norm(_xyz(model, f.point_j) - _xyz(model, f.point_i)))


def auto_lu(model, fname: str) -> float:
    """The length less the depth of the deepest beam at the top joint (m)."""
    top, _ = _top_bottom(model, fname)
    L = model.units.factor("length")
    d = 0.0
    for n in _frames_at(model, top):
        if n == fname or is_vertical(model, n):
            continue
        s = model.frame_sections.get(model.frames[n].section)
        if s is not None and s.t3:
            d = max(d, s.t3 * L)
    return max(frame_length(model, fname) - d, 0.0)


def _section(model, fname: str):
    return model.frame_sections.get(model.frames[fname].section)


def gross_I(model, fname: str, axis: str) -> float:
    """Ig about local ``axis`` ("3": bending in the 1-2 plane, depth t3; "2"), m^4."""
    s = _section(model, fname)
    if s is None:
        return 0.0
    L4 = model.units.factor("length") ** 4
    return float((s.I33 if axis == "3" else s.I22) or 0.0) * L4


def depth(model, fname: str, axis: str) -> float:
    """h in the direction stability is considered: t3 for M3, t2 for M2 (round: the diameter), m."""
    from ..model.reinforcement import is_round
    s = _section(model, fname)
    L = model.units.factor("length")
    if s is None:
        return 0.0
    if is_round(s):
        return s.t3 * L
    return ((s.t3 if axis == "3" else (s.t2 or s.t3)) or 0.0) * L


def radius(model, fname: str, axis: str) -> float:
    """r by 6.2.5.2: 0.30 h (rectangular), 0.25 D (round), else sqrt(Ig / Ag)."""
    from ..model.reinforcement import is_round
    s = _section(model, fname)
    if s is None:
        return 0.0
    if is_round(s):
        return 0.25 * depth(model, fname, axis)
    if s.shape in ("Rectangular", "") and s.t3:
        return 0.30 * depth(model, fname, axis)
    A = (s.A or 0.0) * model.units.factor("length") ** 2
    return math.sqrt(gross_I(model, fname, axis) / A) if A > 0 else 0.0


def Ec_of(model, fname: str) -> float:
    s = _section(model, fname)
    mat = model.materials.get(s.material) if s is not None else None
    return float(mat.E or 0.0) * model.units.factor("stress") if mat is not None else 0.0


def psi(model, joint: str, fname: str, axis: str) -> float:
    """sum(Ec 0.70 Ig / lc) of the columns / sum(Ec 0.35 Ig / l) of the beams at ``joint``, for
    sway of column ``fname`` across its local ``axis`` ("3": along local 2)."""
    p = model.points[joint]
    if any(p.restraints[3:5]):
        return 0.0
    ax = column_axes(model, fname)
    d = ax[1] if axis == "3" else ax[2]  # the direction the column's ends move apart in
    cols = beams = 0.0
    for n in _frames_at(model, joint):
        L = frame_length(model, n)
        if L <= 0:
            continue
        E = Ec_of(model, n)
        if is_vertical(model, n):
            cols += E * 0.70 * gross_I(model, n, axis if n == fname else _same_axis(model, n, d)) / L
        else:
            f = model.frames[n]
            u = _xyz(model, f.point_j) - _xyz(model, f.point_i)
            u = u / np.linalg.norm(u)
            w = float(np.dot(u, d)) ** 2
            beams += w * E * 0.35 * gross_I(model, n, "3") / L
    if beams <= 0:
        return PSI_INF
    return cols / beams


def _same_axis(model, n: str, d: np.ndarray) -> str:
    ax = column_axes(model, n)
    return "3" if abs(float(np.dot(ax[1], d))) >= abs(float(np.dot(ax[2], d))) else "2"


def k_sway(psi_a: float, psi_b: float) -> float:
    """The alignment chart of sway frames (Fig. R6.2.5.1(b)), by its equation
    (psi_a psi_b (pi/k)^2 - 36) / (6 (psi_a + psi_b)) = (pi/k) / tan(pi/k), k >= 1."""
    a, b = min(psi_a, PSI_INF), min(psi_b, PSI_INF)
    if a + b <= 1e-12:
        return 1.0

    def g(k):
        x = math.pi / k
        return (a * b * x * x - 36.0) / (6.0 * (a + b)) - x / math.tan(x)
    # g > 0 just past k = 1 (tan(pi/k) -> 0-), g -> -36 / (6 (a + b)) - 1 < 0 as k grows
    lo, hi = 1.0 + 1e-9, 2.0
    while g(hi) > 0:
        lo, hi = hi, hi * 2.0
        if hi > 1e4:
            return math.inf  # (both ends free to turn: no sway stiffness)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if g(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def k_of(model, fname: str, axis: str, sway: bool, typed: Optional[float]) -> float:
    if typed:
        return float(typed)
    if not sway:
        return 1.0
    top, bot = _top_bottom(model, fname)
    return k_sway(psi(model, top, fname, axis), psi(model, bot, fname, axis))


def Ise_of(model, fname: str, axis: str, rebar=None) -> Tuple[float, float]:
    """(Ise about the section's centre, Es) of the column's bars, SI (0, 0: no bars)."""
    from . import interaction as IA
    try:
        sec = IA.column_section(model, fname, rebar)
    except Exception:
        return 0.0, 0.0
    k = 0 if axis == "3" else 1
    return float(sum(b[2] * b[k] ** 2 for b in sec.bars)), sec.Es


def EI_eff(model, fname: str, axis: str, beta: float, method: str = "a", rebar=None) -> float:
    Ec, Ig = Ec_of(model, fname), gross_I(model, fname, axis)
    if method == "b":
        Ise, Es = Ise_of(model, fname, axis, rebar)
        if Es > 0:
            return (0.2 * Ec * Ig + Es * Ise) / (1.0 + beta)
    return 0.4 * Ec * Ig / (1.0 + beta)


def story_columns(model, fname: str) -> List[str]:
    """The vertical columns whose top is at the level of this one's (the story)."""
    z = _xyz(model, _top_bottom(model, fname)[0])[2]
    out = []
    for n, f in model.frames.items():
        if f.type == "Column" or (f.type not in ("Beam", "Null", "Rigid", "Brace") and is_vertical(model, n)):
            if is_vertical(model, n) and abs(_xyz(model, _top_bottom(model, n)[0])[2] - z) < 1e-3:
                out.append(n)
    if fname not in out:
        out.append(fname)
    return out


def has_span_loads(model, fname: str) -> bool:
    return any(getattr(ld, "kind", "") in ("distributed", "point") for ld in model.frames[fname].loads)


# ----------------------------------------------------------------------- combinations
def case_sets(model, name: str, depth: int = 0) -> List[Dict[str, float]]:
    """The load-case factors of combination ``name``: one set per alternative (an envelope
    gives one per item, a linear add the sums of its items' alternatives)."""
    from ..model.loads import combo_kind
    if depth > 8:
        return []
    if name in model.load_combinations:
        c = model.load_combinations[name]
        parts = [[{k: f * it.scale for k, f in s.items()} for s in case_sets(model, it.name, depth + 1)]
                 for it in c.items]
        parts = [p for p in parts if p]
        if not parts:
            return []
        kind = combo_kind(c.type)
        if kind == "linearadd":
            out = [{}]
            for alts in parts:
                new = []
                for base in out:
                    for s in alts:
                        d = dict(base)
                        for k, f in s.items():
                            d[k] = d.get(k, 0.0) + f
                        new.append(d)
                out = new[:64]
            return out
        if kind == "envelope":
            return [s for alts in parts for s in alts]
        raise SlenderError(f"{name}: a {c.type} combination - its parts cannot be told apart")
    if name in model.load_cases:
        return [{name: 1.0}]
    return []


def case_kind(model, name: str) -> str:
    """"sway" (lateral load), "spectrum" (a response spectrum: no sign) or "gravity"."""
    from ..model.loads import LinearStaticCase, ResponseSpectrumCase
    c = model.load_cases[name]
    if isinstance(c, ResponseSpectrumCase):
        return "spectrum"
    if isinstance(c, LinearStaticCase):
        types = {model.load_patterns[p].type for p, f in c.loads.items() if f and p in model.load_patterns}
        acc = {d for d, f in (c.acceleration_loads or {}).items() if f}
        if types & set(LATERAL_TYPES) or acc & {"UX", "UY"}:
            return "sway"
        return "gravity"
    if getattr(c, "type", "") in ("Modal", "Buckling"):
        return "none"
    return "gravity"


def is_sustained(model, name: str) -> bool:
    c = model.load_cases[name]
    loads = getattr(c, "loads", None) or {}
    return any(f and p in model.load_patterns and model.load_patterns[p].type in SUSTAINED_TYPES
               for p, f in loads.items())


def with_p_delta(model, name: str) -> bool:
    c = model.load_cases[name]
    sf = getattr(c, "stiffness_from", None)
    if not sf:
        mc = getattr(c, "modal_case", None)
        sf = getattr(model.load_cases.get(mc), "stiffness_from", None) if mc else None
    return bool(sf) and getattr(model.load_cases.get(sf), "type", "") == "PDelta"


class _Forces:
    """End forces of frames per load case, SI: (P_end_i, P_end_j) compression +, M2, M3."""

    def __init__(self, model, results):
        self.model, self.results, self.cache = model, results, {}

    def ends(self, frame: str, case: str):
        key = (frame, case)
        if key not in self.cache:
            F = self.model.units.factor("force")
            Mf = self.model.units.factor("moment")
            ff = self.results.frame_forces(frame, case)
            a = np.asarray(ff.forces, float)
            self.cache[key] = (np.array([-a[0, 0], -a[-1, 0]]) * F, np.array([a[0, 4], a[-1, 4]]) * Mf,
                               np.array([a[0, 5], a[-1, 5]]) * Mf)
        return self.cache[key]


def _parts(fc: _Forces, model, frame: str, cases: Dict[str, float]):
    """{"gravity" / "sway" / "spectrum" / "sustained": (P[2], M2[2], M3[2])} summed with factors."""
    z = lambda: [np.zeros(2), np.zeros(2), np.zeros(2)]  # noqa: E731
    out = {"gravity": z(), "sway": z(), "spectrum": z(), "sustained": z()}
    for cn, f in cases.items():
        if not f or cn not in model.load_cases:
            continue
        kind = case_kind(model, cn)
        if kind == "none":
            continue
        P, M2, M3 = fc.ends(frame, cn)
        if kind == "spectrum":
            f = abs(f)
            P, M2, M3 = np.abs(P), np.abs(M2), np.abs(M3)
        for k, v in enumerate((P, M2, M3)):
            out[kind][k] = out[kind][k] + f * v
        if kind == "gravity" and is_sustained(model, cn):
            out["sustained"][0] = out["sustained"][0] + f * P
    return out


# ------------------------------------------------------------------------- the method
def _cm(M1: float, M2: float) -> float:
    """6.6.4.5.3a from the signed end moments (the frame's internal moments: the same sign at
    both ends is single curvature, M1/M2 negative)."""
    if abs(M2) <= 0:
        return 1.0
    ratio = -(M1 / M2)  # internal moments of one sign: single curvature -> negative
    return 0.6 - 0.4 * ratio


def _ends(m: np.ndarray) -> Tuple[float, float]:
    """(M1, M2): the smaller and the larger end, signed."""
    a, b = float(m[0]), float(m[1])
    return (a, b) if abs(a) <= abs(b) else (b, a)


def _nonsway(Pu, m_ends, h, k, lu, r, EI, cm_one, check_neglect=True):
    """6.6.4.5 for the signed end moments ``m_ends`` (2): (delta, Mc, M2, M2min, Cm, Pc, neglected,
    limit, unstable)."""
    M1, M2 = _ends(m_ends)
    ratio = -(M1 / M2) if abs(M2) > 0 else 0.0  # M1/M2: negative in single curvature
    limit = min(34.0 + 12.0 * ratio, 40.0)
    klr = k * lu / r if r > 0 else math.inf
    if check_neglect and klr <= limit:
        return 1.0, abs(M2), M2, 0.0, 1.0, 0.0, True, limit, False
    M2min = max(Pu, 0.0) * (0.015 + 0.03 * h)
    Cm = 1.0 if cm_one else _cm(M1, M2)
    Mb = abs(M2)
    if M2min > Mb:
        Mb, Cm = M2min, 1.0
    if Pu <= 0:
        return 1.0, abs(M2), M2, M2min, Cm, 0.0, False, limit, False
    Pc = math.pi ** 2 * EI / (k * lu) ** 2 if k * lu > 0 else math.inf
    den = 1.0 - Pu / (0.75 * Pc)
    if den <= 0:
        return math.inf, math.inf, M2, M2min, Cm, Pc, False, limit, True
    d = max(1.0, Cm / den)
    return d, d * Mb, M2, M2min, Cm, Pc, False, limit, False


@dataclass
class ColumnInput:
    lu: Optional[float] = None  # m (None: auto)
    k2: Optional[float] = None
    k3: Optional[float] = None
    sway2: Optional[bool] = None  # None: from the story's stability index Q (6.6.4.3b)
    sway3: Optional[bool] = None
    transverse: Optional[bool] = None  # loads along the column (Cm = 1.0); None: from its loads


def column_input(model, fname: str, prefs=None) -> ColumnInput:
    """The column's typed values (the Interaction Diagram window; ``prefs``: those of the model's
    design preferences unless given), SI."""
    prefs = prefs if prefs is not None else getattr(model.design, "slenderness", None)
    rec = prefs.columns.get(fname) if prefs is not None else None
    if rec is None:
        return ColumnInput()
    L = model.units.factor("length")
    return ColumnInput(rec.lu * L if rec.lu else None, rec.k2 or None, rec.k3 or None, rec.sway2, rec.sway3,
                       rec.transverse)


def magnified(model, results, fname: str, cases: Optional[Sequence[str]] = None, method: Optional[str] = None,
              rebar=None, prefs=None, _fc: Optional[_Forces] = None) -> List[SlenderResult]:
    """The magnified design moments of column ``fname`` for each combination (``cases``; default
    every combination, else every case), one result per alternative of an envelope.  ``prefs``:
    the slenderness preferences (default the model's)."""
    if not is_vertical(model, fname):
        raise SlenderError(f"{fname}: not vertical - slenderness is done for vertical columns only")
    prefs = prefs if prefs is not None else getattr(model.design, "slenderness", None)
    method = method or (getattr(prefs, "ei", "a") if prefs is not None else "a")
    inp = column_input(model, fname, prefs)
    fc = _fc or _Forces(model, results)
    names = list(cases) if cases is not None else (list(model.load_combinations) or
                                                   [n for n in model.load_cases if case_kind(model, n) != "none"])
    lu = inp.lu if inp.lu else auto_lu(model, fname)
    cm_one = inp.transverse if inp.transverse is not None else has_span_loads(model, fname)
    story = None
    flex: Dict[str, tuple] = {}
    out = []
    from . import composite as CP
    csec = None
    if CP.is_composite(model, fname):  # (an encased composite column: AISC 360 Appendix 8)
        try:
            csec = CP.column_section(model, fname, rebar)
        except Exception as exc:
            raise SlenderError(str(exc))
    for cn in names:
        try:
            alts = case_sets(model, cn)
        except SlenderError as exc:
            out.append(SlenderResult(cn, 0.0, 0.0, {}, notes=[str(exc)]))
            continue
        for ai, cs in enumerate(alts):
            label = cn if len(alts) == 1 else f"{cn} ({ai + 1})"
            try:
                parts = _parts(fc, model, fname, cs)
            except Exception as exc:  # a case without results
                out.append(SlenderResult(label, 0.0, 0.0, {}, notes=[f"no results ({exc})"]))
                continue
            g, s, rs, sus = parts["gravity"], parts["sway"], parts["spectrum"], parts["sustained"]
            Pu = float(np.max(g[0] + s[0] + rs[0]))
            beta = float(min(max(np.max(sus[0]) / Pu, 0.0), 1.0)) if Pu > 0 else 0.0
            res = SlenderResult(label, Pu, beta, {})
            lateral = [c for c, f in cs.items() if f and c in model.load_cases
                       and case_kind(model, c) in ("sway", "spectrum")]
            pdelta = bool(lateral) and all(with_p_delta(model, c) for c in lateral)
            for axis in ("2", "3"):
                k_idx = 1 if axis == "2" else 2
                sway = inp.sway2 if axis == "2" else inp.sway3
                qnote = ""
                if sway is None:  # (from the story's stability index, 6.6.4.3b)
                    if axis not in flex:
                        flex[axis] = story_flexibility(model, results, fname, axis, fc)
                    f_, why_f = flex[axis]
                    if f_ is None:
                        sway, qnote = True, f"M{axis}: sway ({why_f})"
                    else:
                        sPu = story_axial(model, results, fname, cn, cs, fc)
                        Q = sPu * f_
                        sway = bool(Q > Q_LIMIT)
                        qnote = f"M{axis}: Q {Q:.3f} {'> 0.05 sway' if sway else '<= 0.05 nonsway'}"
                    res.notes.append(qnote)
                h, r = depth(model, fname, axis), radius(model, fname, axis)
                Mns, Ms, Mrs = g[k_idx], s[k_idx], rs[k_idx]
                first = Mns + Ms
                M_first = float(np.max(np.abs(first) + Mrs))
                ar = AxisResult(axis, sway, 1.0, lu, r, 0.0, 0.0, False, M_first=M_first)
                if csec is not None:
                    if story is None and sway and not pdelta:
                        story = story_columns(model, fname)
                    _aisc_axis(model, fc, ar, res, csec, fname, axis, sway, inp, lu, g, s, rs, cs, cm_one,
                               pdelta, story, prefs, method, rebar)
                    res.axes[axis] = ar
                    continue
                if sway:
                    ks = k_of(model, fname, axis, True, inp.k2 if axis == "2" else inp.k3)
                    ar.k = ks
                    ar.klu_r = ks * lu / r if r > 0 else math.inf
                    ar.limit = 22.0
                    if ar.klu_r <= 22.0:
                        ar.neglected = True
                        ar.Mc = M_first
                        M1, M2 = _ends(first)
                        ar.M1, ar.M2 = M1, M2
                        res.axes[axis] = ar
                        continue
                    if pdelta:
                        ds = 1.0
                        ar.notes.append("delta_s 1: the lateral cases use a P-Delta stiffness (6.6.4.6.2c)")
                    else:
                        if story is None:
                            story = story_columns(model, fname)
                        ds, why = _delta_s(model, fc, story, cs, axis, fname, prefs, lu, ks, method, rebar)
                        if why:
                            ar.notes.append(why)
                    ar.delta_s = ds
                    if not math.isfinite(ds):
                        res.unstable = True
                        ar.delta = ar.Mc = math.inf
                        res.axes[axis] = ar
                        continue
                    if np.any(Mrs > 0):  # no sign: the worse sense, Cm 1.0
                        ends = np.abs(Mns) + ds * (np.abs(Ms) + Mrs)
                        cm1 = True
                    else:
                        ends = Mns + ds * Ms
                        cm1 = cm_one
                    kn = 1.0
                    EI = EI_eff(model, fname, axis, beta, method, rebar)
                    d, Mc, M2, M2min, Cm, Pc, _, _, unst = _nonsway(Pu, ends, h, kn, lu, r, EI, cm1, False)
                    M1, _M2 = _ends(ends)
                    ar.M1, ar.M2, ar.M2min, ar.Cm, ar.EI, ar.Pc, ar.delta = M1, M2, M2min, Cm, EI, Pc, d
                    ar.Mc = max(float(np.max(np.abs(ends))), Mc)
                    if unst:
                        res.unstable = True
                else:
                    kn = k_of(model, fname, axis, False, inp.k2 if axis == "2" else inp.k3)
                    ar.k = kn
                    if np.any(Mrs > 0):
                        ends = np.abs(Mns) + Mrs
                        cm1 = True
                    else:
                        ends = first
                        cm1 = cm_one
                    EI = EI_eff(model, fname, axis, beta, method, rebar)
                    d, Mc, M2, M2min, Cm, Pc, negl, limit, unst = _nonsway(Pu, ends, h, kn, lu, r, EI, cm1)
                    M1, _M2 = _ends(ends)
                    ar.klu_r = kn * lu / r if r > 0 else math.inf
                    ar.limit, ar.neglected = limit, negl
                    ar.M1, ar.M2, ar.M2min, ar.Cm, ar.EI, ar.Pc, ar.delta, ar.Mc = M1, M2, M2min, Cm, EI, Pc, d, Mc
                    if unst:
                        res.unstable = True
                res.axes[axis] = ar
            if res.unstable:
                res.notes.append("Pr >= Pe1: unstable - a larger section or a shorter column" if csec is not None
                                 else "Pu >= 0.75 Pc: unstable - a larger section or a shorter column")
            for a in res.axes.values():
                if csec is None and a.over_14 and math.isfinite(a.Mc):
                    res.notes.append(f"M{a.axis}: second-order {a.Mc / max(a.M_base, 1e-12):.2f} x first-order "
                                     "(over 1.4, 6.2.5.3)")
            out.append(res)
    return out


Q_LIMIT = 0.05  # 6.6.4.3(b)


def _lateral_cases(model) -> List[str]:
    """The load cases that give the story's lateral stiffness: the static ones with lateral load,
    else the response spectra."""
    st = [n for n in model.load_cases if case_kind(model, n) == "sway"]
    return st or [n for n in model.load_cases if case_kind(model, n) == "spectrum"]


def _sway_dir(model, fname: str, axis: str) -> np.ndarray:
    ax = column_axes(model, fname)
    d = ax[1] if axis == "3" else ax[2]
    d = np.array([d[0], d[1], 0.0])
    n = float(np.linalg.norm(d))
    return d / n if n > 0 else np.array([1.0, 0.0, 0.0])


def _abs_max(row: dict, key: str) -> float:
    return max(abs(float(row.get(key, 0.0) or 0.0)), abs(float(row.get(key + "Min", 0.0) or 0.0)))


def story_flexibility(model, results, fname: str, axis: str, fc: Optional["_Forces"] = None):
    """(theta / V, how) of the story of column ``fname`` for sway across its ``axis`` (1/N; None:
    not found, with the reason): the largest over the lateral load cases of the story's drift
    ratio over its shear in each global direction, weighted by the square of the direction's
    share of the sway (dx^2 fX + dy^2 fY).  With stories: the story drifts (the largest of the
    story's joints) and the story shears (columns and walls); without: the story's columns -
    the largest drift of their ends over their height, the sum of their shears."""
    cases = _lateral_cases(model)
    if not cases:
        return None, "no lateral load case: Q not found"
    L = model.units.factor("length")
    F = model.units.factor("force")
    d = _sway_dir(model, fname, axis)
    top, bot = _top_bottom(model, fname)
    st = model.story_at(_xyz(model, top)[2] / L, tol=1e-3 / L) if getattr(model, "stories", None) else None
    best = {"X": 0.0, "Y": 0.0}
    found = set()
    for c in cases:
        try:
            if st is not None:
                sh = next((r for r in results.story_shears(c) if r.get("Story") == st.name), None)
                dr = {r["Direction"]: r for r in results.story_drifts(c) if r.get("Story") == st.name}
                if sh is None or not dr:
                    continue
                V = {"X": _abs_max(sh, "VX") * F, "Y": _abs_max(sh, "VY") * F}
                th = {k: float(dr[k]["Drift"] or 0.0) if k in dr else 0.0 for k in ("X", "Y")}
            else:
                fc = fc or _Forces(model, results)
                Vv = np.zeros(3)
                th = {"X": 0.0, "Y": 0.0}
                for n in story_columns(model, fname):
                    ff = results.frame_forces(n, c)
                    ax = column_axes(model, n)
                    Vv += (float(ff.forces[-1, 1]) * ax[1] + float(ff.forces[-1, 2]) * ax[2]) * F
                    t, b = _top_bottom(model, n)
                    h = float(_xyz(model, t)[2] - _xyz(model, b)[2])
                    du = (np.asarray(results.joint_displacement(t, c))[:2]
                          - np.asarray(results.joint_displacement(b, c))[:2]) * L
                    th["X"] = max(th["X"], abs(float(du[0])) / h)
                    th["Y"] = max(th["Y"], abs(float(du[1])) / h)
                V = {"X": abs(float(Vv[0])), "Y": abs(float(Vv[1]))}
        except Exception:
            continue
        vmax = max(V.values())
        for k in ("X", "Y"):
            if V[k] > 1e-6 * max(vmax, 1.0) and th[k] > 0:
                best[k] = max(best[k], th[k] / V[k])
                found.add(k)
    lacking = [k for k, dk in (("X", d[0]), ("Y", d[1])) if dk * dk > 1e-6 and k not in found]
    if lacking:
        return None, f"no lateral load in {' / '.join(lacking)}: Q not found"
    return d[0] ** 2 * best["X"] + d[1] ** 2 * best["Y"], ("stories" if st is not None else "columns")


def story_axial(model, results, fname: str, combo: str, cs: Dict[str, float], fc: "_Forces") -> float:
    """sum Pu of the story of column ``fname`` (N): the story's axial force of the combination
    (columns and walls; the larger of a two-valued one) with stories, else the sum over its
    columns of each one's larger end of the combination's part ``cs``."""
    L = model.units.factor("length")
    top, _ = _top_bottom(model, fname)
    st = model.story_at(_xyz(model, top)[2] / L, tol=1e-3 / L) if getattr(model, "stories", None) else None
    if st is not None:
        try:
            sh = next((r for r in results.story_shears(combo) if r.get("Story") == st.name), None)
            if sh is not None:
                return _abs_max(sh, "P") * model.units.factor("force")
        except Exception:
            pass
    tot = 0.0
    for n in story_columns(model, fname):
        try:
            parts = _parts(fc, model, n, cs)
        except Exception:
            continue
        tot += max(float(np.max(parts["gravity"][0] + parts["sway"][0] + parts["spectrum"][0])), 0.0)
    return tot


def _aisc_axis(model, fc, ar, res, csec, fname, axis, sway, inp, lu, g, s, rs, cs, cm_one, pdelta, story, prefs,
               method, rebar):
    """AISC 360 Appendix 8 (LRFD, alpha 1.0) for an encased composite column: Mr = B1 Mnt + B2 Mlt
    (A-8-1), Pr = Pnt + B2 Plt (A-8-2); B1 = Cm / (1 - Pr / Pe1) >= 1 (A-8-3), Cm (A-8-4) from the
    no-translation moments (1.0 with loads along the column), Pe1 = pi^2 EI / Lc1^2 (A-8-5) with
    (EI)eff (I2-5) and Lc1 = k lu (k 1.0 unless typed); B2 = 1 / (1 - P_story / Pe_story) (A-8-6),
    Pe_story the sum of the story's columns' pi^2 EI / (K lu)^2 (K sway from the alignment chart) -
    an estimate of the story's sidesway buckling - or 1 with P-Delta lateral cases.  Nonsway: every
    moment is Mnt."""
    from . import composite as CP
    k_idx = 1 if axis == "2" else 2
    Mnt = g[k_idx] if sway else g[k_idx] + s[k_idx]
    Mlt = s[k_idx] if sway else np.zeros(2)
    Mrs = rs[k_idx]
    Pnt = g[0] if sway else g[0] + s[0]
    Plt = (s[0] if sway else np.zeros(2)) + rs[0]
    B2 = 1.0
    if sway:
        ks = k_of(model, fname, axis, True, inp.k2 if axis == "2" else inp.k3)
        ar.k = ks
        if pdelta:
            ar.notes.append("B2 1: the lateral cases use a P-Delta stiffness")
        else:
            B2, why = _b2(model, fc, story, cs, axis, fname, prefs, lu, ks, method, rebar, csec)
            if why:
                ar.notes.append(why)
        ar.delta_s = B2
        if not math.isfinite(B2):
            res.unstable = True
            ar.delta = ar.Mc = math.inf
            return
    Pr = float(np.max(Pnt + B2 * Plt))
    res.Pu = max(res.Pu, Pr) if axis == "3" else Pr  # (the larger of the two directions' Pr)
    kn = (inp.k2 if axis == "2" else inp.k3) if not sway else None
    kn = float(kn) if kn else 1.0
    if not sway:
        ar.k = kn
    EI = CP.EI_eff(csec, axis)
    Pe1 = math.pi ** 2 * EI / (kn * lu) ** 2 if kn * lu > 0 else math.inf
    if np.any(Mrs > 0):
        Cm = 1.0
        ends = np.abs(Mnt)
        lt = np.abs(Mlt) + Mrs
    else:
        M1, M2 = _ends(Mnt)
        Cm = 1.0 if cm_one else _cm(M1, M2)
        ends, lt = Mnt, Mlt
    ar.klu_r = kn * lu / ar.r if ar.r > 0 else math.inf
    ar.EI, ar.Pc, ar.Cm = EI, Pe1, Cm
    if Pr <= 0:
        B1 = 1.0
    elif Pr >= Pe1:
        res.unstable = True
        ar.delta = ar.Mc = math.inf
        return
    else:
        B1 = max(1.0, Cm / (1.0 - Pr / Pe1))
    ar.delta = B1
    if np.any(Mrs > 0):
        Mr = np.abs(B1 * ends) + B2 * lt
    else:
        Mr = np.abs(B1 * ends + B2 * lt)
    k = int(np.argmax(Mr))
    ar.M1, ar.M2 = _ends(ends + lt)
    ar.Mc = float(Mr[k])
    ar.M2 = math.copysign(abs(ar.M2), float((B1 * ends + B2 * lt)[k]) or 1.0)


def _b2(model, fc, story, cs, axis, fname, prefs, lu, k_this, method, rebar, csec) -> Tuple[float, str]:
    """A-8-6 with Pe_story = sum of pi^2 EI / (K lu)^2 of the story's columns (composite: (EI)eff,
    concrete: 0.4 Ec Ig)."""
    from . import composite as CP
    ax0 = column_axes(model, fname)
    d = ax0[1] if axis == "3" else ax0[2]
    sP = sPe = 0.0
    for n in story:
        try:
            parts = _parts(fc, model, n, cs)
        except Exception:
            continue
        sP += float(np.max(parts["gravity"][0] + parts["sway"][0] + parts["spectrum"][0]))
        ax = axis if n == fname else _same_axis(model, n, d)
        if n == fname:
            k, l_ = k_this, lu
        else:
            ci = column_input(model, n, prefs)
            sw = ci.sway2 if ax == "2" else ci.sway3
            k = k_of(model, n, ax, True, (ci.k2 if ax == "2" else ci.k3) if sw is not False else None)
            l_ = ci.lu or auto_lu(model, n)
        if k * l_ <= 0 or not math.isfinite(k):
            continue
        if n == fname:
            EI = CP.EI_eff(csec, ax)
        elif CP.is_composite(model, n):
            try:
                EI = CP.EI_eff(CP.column_section(model, n), ax)
            except Exception:
                continue
        else:
            if Ec_of(model, n) <= 0:
                continue
            EI = EI_eff(model, n, ax, 0.0, "a")
        sPe += math.pi ** 2 * EI / (k * l_) ** 2
    if sPe <= 0:
        return math.inf, "no sway-resisting columns in the story"
    den = 1.0 - sP / sPe
    if den <= 0:
        return math.inf, "P_story >= Pe_story: the story is unstable"
    return max(1.0, 1.0 / den), f"story: {len(story)} column(s), P_story / Pe_story {sP / sPe:.3f}"


def _delta_s(model, fc, story, cs, axis, fname, prefs, lu, k_this, method, rebar) -> Tuple[float, str]:
    """6.6.4.6.2(b): 1 / (1 - sum Pu / (0.75 sum Pc)) over the story's columns; beta_ds = 0."""
    ax0 = column_axes(model, fname)
    d = ax0[1] if axis == "3" else ax0[2]
    sPu = sPc = 0.0
    for n in story:
        try:
            parts = _parts(fc, model, n, cs)
        except Exception:
            continue
        P = parts["gravity"][0] + parts["sway"][0] + parts["spectrum"][0]
        sPu += float(np.max(P))
        ax = axis if n == fname else _same_axis(model, n, d)
        if n == fname:
            k, l_ = k_this, lu
        else:
            ci = column_input(model, n, prefs)
            sw = ci.sway2 if ax == "2" else ci.sway3
            k = k_of(model, n, ax, True, (ci.k2 if ax == "2" else ci.k3) if sw is not False else None)
            l_ = ci.lu or auto_lu(model, n)
        if Ec_of(model, n) <= 0 or k * l_ <= 0 or not math.isfinite(k):
            continue
        EI = EI_eff(model, n, ax, 0.0, method, rebar if n == fname else None)
        sPc += math.pi ** 2 * EI / (k * l_) ** 2
    if sPc <= 0:
        return math.inf, "no sway-resisting columns in the story"
    den = 1.0 - sPu / (0.75 * sPc)
    if den <= 0:
        return math.inf, "sum Pu >= 0.75 sum Pc: the story is unstable"
    return max(1.0, 1.0 / den), f"story: {len(story)} column(s), sum Pu / sum Pc {sPu / sPc:.3f}"
