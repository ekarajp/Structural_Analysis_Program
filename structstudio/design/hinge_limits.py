"""(22 Dec 2026, owner: besides the tables' values, really worked out ones too) The plastic rotations a member end can
take in bending, two ways that check each other:

* ``by_table`` - a standard's table: steel by AISC 342-22 (Table C3.6 columns and braces, C2.2 beams;
  hinges_aisc342), concrete by ASCE 41-17 (Table 10-7 beams, 10-8 / 10-9 columns; the same routine as Auto Hinges,
  the materials' strengths as they are);
* ``by_section`` - the moment - curvature analysis of the member's own section and bars (section_capacity: Priestley,
  Calvi and Kowalsky 2007), with the shear strength as it falls with ductility and the strain limits of ASCE 41-17
  10.3.3.1.  Lap splices, bar slip but the strain penetration, and strength lost in cycles are not in it - the tables,
  from tests, have them in their numbers;
* ``by_section_held`` - what a hinge uses of the section's: not over the table's C, IO, LS, CP when there is a table
  row for the member (``cap``), and beyond C - of which the analysis says nothing - the table's E and residual.

Both at the gravity axial force: ``gravity_P`` (QG of ASCE 41-17 Eq. 7-3) or one given.  Rotations in rad, SI."""
from __future__ import annotations

from typing import NamedTuple, Optional, Tuple

import numpy as np

from .hinges_steel41 import NoPlastic


class Limits(NamedTuple):
    C: float
    E: Optional[float]  # (None: the method says nothing beyond C)
    c: Optional[float]  # residual strength / yield
    io: float
    ls: float
    cp: float
    hard: float         # what the strength rises from B to C, of the yield strength
    text: str
    warn: str = ""      # what the method's own conditions are not met in
    used: dict = {}     # what went into the table's row (INPUTS' keys, SI)


# (22 Dec 2026, owner: no less to adjust than with the other standards) What the engineer can give in place of what the
# program works out for a member, in FrameHingeAssignment.inputs ({key: value}, forces in model units): P (gravity,
# compression +) for all; concrete beams: V, rho ((rho - rho') / rho_bal), stirrups ("yes" / "no": conforming),
# beam_condition ("i" .. "iv"); concrete columns: NUD (with the lateral forces), ratio
# (VyE / VCol0E), rho_t, s_d, condition ("iv": development or splicing), hooks ("90" / "other"); steel: K, Lb (/ L); LC (/ L)
INPUTS = ("P", "V", "rho", "stirrups", "beam_condition", "NUD", "ratio", "rho_t", "s_d", "condition", "hooks",
          "K", "LC", "Lb", "strength")
INPUT_FORCES = ("P", "V", "NUD")


# (22 Dec 2026, owner: Define sets the starting values - all of them) What a property by a standard sets itself in place of
# each member's: HingeProperty.table["set"] (par["set"], parametric) - "C", "E" plastic rotations (rad), "hard" the moment
# at C and "c" at D, E over My, "io", "ls", "cp" (rad), "rot" / "my" factors on what is not typed / on My; "neg": the same
# keys for the negative side when it is not as the positive one.  And its table inputs (INPUTS) in table["inputs"], which
# an assignment's own go before.
SET_KEYS = ("C", "E", "hard", "c", "io", "ls", "cp")


def set_side(s: Optional[dict], side: str = "pos") -> dict:
    s = s or {}
    return dict(s["neg"]) if side == "neg" and s.get("neg") is not None else {k: v for k, v in s.items() if k != "neg"}


def as_set(v: Optional[Limits], s: dict) -> Limits:
    """The Limits ``v`` of a member with what the property sets; ``v`` None: all of them set."""
    if not s:
        return v
    k = float(s.get("rot", 1.0) or 1.0)
    if v is None:
        v = Limits(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "")

    def rot(key, x):
        return float(s[key]) if key in s else None if x is None else x * k
    C, E = rot("C", v.C), rot("E", v.E)
    said = [n for n, key in (("C", "C"), ("E", "E"), ("M at C", "hard"), ("D / B", "c"), ("IO", "io"), ("LS", "ls"),
                             ("CP", "cp")) if key in s] + ([f"rotations x {k:g}"] if k != 1.0 else [])
    io, ls, cp = rot("io", v.io), rot("ls", v.ls), rot("cp", v.cp)
    if not io <= ls * (1 + 1e-9) or not ls <= cp * (1 + 1e-9):
        raise ValueError(f"IO {io:.4g}, LS {ls:.4g}, CP {cp:.4g} are out of order with what the property sets - set all three")
    return v._replace(C=C, E=None if E is None else max(E, C), io=io, ls=ls, cp=cp,
                      hard=float(s["hard"]) - 1.0 if "hard" in s else v.hard, c=float(s["c"]) if "c" in s else v.c,
                      text=v.text + ("; set in the property: " + ", ".join(said) if said else ""))


def with_set(make, s: Optional[dict]):
    """(positive, negative) of ``make()`` with the property's ``s``; a member its standard has no row for is taken when
    every value is set."""
    p, n = set_side(s), set_side(s, "neg")
    try:
        got = make()
    except ValueError:
        if all(k in p for k in SET_KEYS) and all(k in n for k in SET_KEYS):
            return as_set(None, p), as_set(None, n)
        raise
    return as_set(got[0], p), as_set(got[1], n)


def en_limits(sides, s: Optional[dict]):
    """((My, Limits) positive, negative) of EN 1998-3's two sides with the property's ``s``."""
    from . import hinges_en1998_3 as EN
    pp = [EN.params(v) for v in sides]
    lim = with_set(lambda: tuple(Limits(q[0], q[1], q[2], q[3], q[4], q[5], 0.0, "EN 1998-3 Annex A") for q in pp), s)
    return tuple((v.My * float(set_side(s, w).get("my", 1.0) or 1.0), x) for v, x, w in zip(sides, lim, ("pos", "neg")))


def points_of(my: float, v: Limits, flat: bool = False):
    """B to E: [(plastic rotation, moment)]."""
    c = v.c or 0.0
    return [(0.0, my), (v.C, my * (1.0 if flat else 1.0 + v.hard)), (v.C, my * c),
            (max(v.E if v.E is not None else v.C, v.C), my * c)]


CASE = "case:"  # (a force of INPUTS from an analysis: "case:" and the name of a load case or combination)


def force_cases(model) -> list:
    """The load cases and combinations P and V can be of: linear static ones, and their linear sums."""
    out = [n for n, c in model.load_cases.items()
           if getattr(c, "type", "") == "LinearStatic" and not getattr(c, "stiffness_from", None)]
    return out + [n for n in getattr(model, "load_combinations", None) or {} if _sum_of(model, n) is not None]


def _sum_of(model, name: str, seen=()):
    """{linear static case: scale} of a case or a combination; None when it is not a linear sum of them."""
    from ..model.loads import combo_kind
    c = model.load_cases.get(name)
    if c is not None and name not in (getattr(model, "load_combinations", None) or {}):
        return {name: 1.0} if getattr(c, "type", "") == "LinearStatic" and not getattr(c, "stiffness_from", None) else None
    co = (getattr(model, "load_combinations", None) or {}).get(name)
    if co is None or combo_kind(co.type) != "linearadd" or name in seen:
        return None
    out = {}
    for it in co.items:
        if it.is_combo:
            d = _sum_of(model, it.name, tuple(seen) + (name,))
        else:
            k = model.load_cases.get(it.name)
            d = {it.name: 1.0} if k is not None and getattr(k, "type", "") == "LinearStatic" and not getattr(
                k, "stiffness_from", None) else None
        if d is None:
            return None
        for n, f in d.items():
            out[n] = out.get(n, 0.0) + f * float(it.scale)
    return out or None


def case_force(model, am, frame: str, name: str, key: str, dof: str = "M3") -> float:
    """P (compression +, of the two ends the larger compression) or V (the larger of the two ends, in the plane of
    ``dof``) of ``frame`` under the load case or combination ``name``: model units.  One linear analysis for each."""
    ends = getattr(am, "_case_ends", None) if am is not None else None
    if ends is None:
        ends = {}
        if am is not None:
            am._case_ends = ends
    if (name, frame) not in ends:
        cases = _sum_of(model, name)
        if cases is None:
            raise ValueError(f"{name} is not a linear static load case or a linear sum of them - pick another for P or V")
        import copy
        from ..engine.solvers import Engine
        from ..mesh.mesher import build_analysis_model
        from ..results import Results
        m = copy.deepcopy(model)
        m.load_cases = {n: c for n, c in m.load_cases.items() if n in cases}
        m.load_combinations = {}
        a = build_analysis_model(m)
        eng = Engine(m, a)
        r = eng.run(list(cases))
        res = Results(m, a, r, eng)
        for n, f in model.frames.items():
            if n == frame or f.hinges:
                ends[(name, n)] = sum(k * np.asarray(res.frame_end_forces(n, c), float) for c, k in cases.items())
    F = ends[(name, frame)]
    if key == "V":
        return float(np.abs(F[:, 2 if dof == "M2" else 1]).max())
    a, b = -float(F[0][0]), -float(F[1][0])  # (CSI P: tension +)
    return max(a, b) if max(a, b) > 0 else min(a, b)


def with_inputs(prop, x, where=None):
    """The property as it is on a frame whose assignment gives ``x`` (INPUTS), before what the property gives for every
    member; itself without any, or when its values are not each member's own.  They go in the working copy's table (or
    ``par``, parametric) as "inputs".  ``where`` (model, analysis model, frame): the forces of load cases as numbers."""
    import dataclasses
    if prop is None or not own_hinge(prop):
        return prop
    own = prop.dof.upper() in ("PARS", "PARC")
    g = {**(((prop.par if own else prop.table) or {}).get("inputs") or {}), **(x or {})}
    if not g:
        return prop
    g = {k: v for k, v in g.items() if v != "auto"}  # (an assignment's "auto": the program's, not the property's)
    if where is not None:
        for k in INPUT_FORCES:
            if str(g.get(k, "")).startswith(CASE):
                g[k] = case_force(*where, g[k][len(CASE):], k, prop.dof)
    if own:
        par, k = dict(prop.par or {}), {}
        if "LC" in g:
            k["lc_ratio"] = float(g.pop("LC"))
        if "Lb" in g:
            par["lb"] = float(g.pop("Lb"))
        if "P" in g and not isinstance(g["P"], str):
            par.update(pg="typed", stiff_P=float(g["P"]))
        if "K" in g:
            k["buckling_k"] = float(g["K"])
        return dataclasses.replace(prop, par=dict(par, inputs=g), **k)
    t = dict(prop.table)
    for a, b in (("LC", "lv_ratio"), ("Lb", "lb_ratio")):
        if a in g:
            t[b] = float(g.pop(a))
    return dataclasses.replace(prop, table=dict(t, inputs=g))


def given_inputs(model, asg) -> dict:
    """What an assignment and its property give for the table's row, the assignment's first."""
    p = model.hinge_properties.get(asg.property)
    return {**(((p.par or {}).get("inputs") or (p.table or {}).get("inputs") or {}) if p is not None else {}),
            **(getattr(asg, "inputs", None) or {})}


def assigned(model, asg, am=None, frame: str = ""):
    """The hinge property of an assignment with what was given for that frame; None when it is not defined."""
    p = with_inputs(model.hinge_properties.get(asg.property), getattr(asg, "inputs", None),
                    (model, am, frame) if frame else None)
    return at_free_end(p, model, am, frame, given_inputs(model, asg)) if frame and p is not None else p


def at_free_end(prop, model, am, frame: str, given=None):
    """(24 Dec 2026, owner: a hinge of Define on a cantilever) The property on ``frame``: with "ends": "auto" in its table
    (par, parametric), a member with a free end bends in one curvature - LC = L, Lb just under L so that Cb is 1 - unless
    LC or Lb is given."""
    import dataclasses
    own = prop.dof.upper() in ("PARS", "PARC")
    t = dict((prop.par if own else prop.table) or {})
    if t.get("ends") != "auto" or frame not in model.frames:
        return prop
    free = getattr(am, "_free_ends", None) if am is not None else None
    if free is None:
        free = free_ends(model)
        if am is not None:
            am._free_ends = free
    if not free(model.frames[frame]):
        return prop
    g, k = given or {}, {}
    if own:
        if "Lb" not in g:
            t["lb"] = 0.99
        if "LC" not in g:
            k["lc_ratio"] = 1.0
        return dataclasses.replace(prop, par=t, **k)
    t.update({b: v for a, b, v in (("LC", "lv_ratio", 1.0), ("Lb", "lb_ratio", 0.99)) if a not in g})
    return dataclasses.replace(prop, table=t)


# (24 Dec 2026, owner) ASCE 41-17 7.5.1.3 and Table 10-1: what yields is taken at its expected strength - 1.50 f'c, 1.25 fy
# of the specified (lower-bound) ones.  INPUTS "strength": "expected"; without it the materials' own, as before.
EXPECTED = (1.50, 1.25)


def concrete_factors(inputs) -> Tuple[float, float]:
    """(f'c, fy) factors of ``inputs``."""
    return EXPECTED if (inputs or {}).get("strength") == "expected" else (1.0, 1.0)


def _options(inputs) -> dict:
    """AutoOptions' fields of ``inputs`` (concrete)."""
    x, o = dict(inputs or {}), {}
    if x.get("strength") == "expected":
        o.update(fc_factor=EXPECTED[0], fy_factor=EXPECTED[1])
    for k, name in (("rho", "beam_rho"), ("stirrups", "beam_conforming"), ("beam_condition", "beam_condition"),
                    ("rho_t", "col_rho"), ("s_d", "col_s_d"), ("condition", "col_condition"),
                    ("hooks", "asce_detail")):
        if k in x:
            o[name] = x[k]
    if "V" in x:
        o.update(beam_v="user", beam_v_value=float(x["V"]))
    if "NUD" in x:
        o.update(col_nud="user", col_nud_value=float(x["NUD"]))
    if "ratio" in x:
        o.update(col_v="ratio", col_v2=float(x["ratio"]), col_v3=float(x["ratio"]))
    return o


def is_steel(model, frame: str) -> bool:
    sec = model.frame_sections.get(model.frames[frame].section)
    mat = model.materials.get(sec.material) if sec is not None else None
    return mat is not None and (getattr(mat, "type", "") or "").lower() == "steel"


def property_material(p, model=None) -> str:
    """The material a hinge property is for: "concrete", "steel" or "" (User Defined: any).  With ``model``, one that does not say
    is for what all its members are of.  (25 Dec 2026: here, not in the windows - Check Model and the analysis ask it too)"""
    from .hinges_dpt1303 import SOURCE
    info = getattr(p, "source_info", None) or {}
    m, kind, dof = str(info.get("member", "")), str(info.get("defaults_kind", "")), (p.dof or "").upper()
    if info.get("material"):
        return str(info["material"])
    if info.get("picked") and p.table:  # (by the standard picked in its window)
        return str(info["picked"])
    if dof in ("PARS", "PARC"):
        return "steel" if dof == "PARS" else "concrete"
    if m:
        return "steel" if m.startswith("steel") else "concrete"
    if kind in ("asce4117", "en", "dpt", "concrete", "aisc342", "steel"):
        return "steel" if kind in ("aisc342", "steel") else "concrete"
    if (p.table or {}).get("standard") in (SOURCE, "EN 1998-3") or str(p.generated or "").startswith("Auto ("):  # (steel's: "member")
        return "concrete"
    if model is not None:
        got = {is_steel(model, n) for n, f in model.frames.items() if any(h.property == p.name for h in f.hinges or ())}
        if len(got) == 1:
            return "steel" if got.pop() else "concrete"
    return ""


def property_use(p) -> str:
    """"Beam" or "Column", what a hinge property is for: by its type, else as it was made for; "" either."""
    use = str((p.source_info or {}).get("use") or (p.table or {}).get("member") or "").lower()
    if p.is_interacting or p.is_pmm or p.pm_interaction or p.dof.upper() in ("PARS", "PARC", "IPMM"):
        return "Column"
    if (p.source_info or {}).get("recommended"):  # (recommended_kinds: M3 is its beam)
        return "Beam"
    return {"beam": "Beam", "column": "Column"}.get(use, "")


def members_of(p, model, material: str = ""):
    """([frames whose own values the standard gives ``p``], [(frame, why left out)]): the frames the hinge is on, else those it is
    for - of its material (``material``: as its window has it) and use, never another's (25 Dec 2026, Codex P1-01)."""
    mat, use = material or property_material(p, model), property_use(p)
    is_ = {n: "steel" if is_steel(model, n) else "concrete" for n, f in model.frames.items() if f.type in ("Beam", "Column", "Brace")}
    on = [n for n in is_ if any(h.property == p.name for h in model.frames[n].hinges or ())]
    left = [(n, f"{is_[n]}, not {mat}") for n in on or is_ if mat and is_[n] != mat]
    fit = [n for n in on or is_ if not mat or is_[n] == mat]
    if not on:
        first = use or next((t for t in (("Beam", "Column") if p.dof == "M3" else ("Column", "Beam"))
                             if any(model.frames[n].type == t for n in fit)), "Beam")
        left += [(n, f"a {model.frames[n].type.lower()}, not a {first.lower()}") for n in fit if model.frames[n].type != first]
        fit = [n for n in fit if model.frames[n].type == first]
    return fit, left


def material_issues(model):
    """[(first frame, hinge property, text)] the hinges on members of the other material (25 Dec 2026: such a hinge ran without a word -
    a concrete table's rotations on a steel beam)."""
    from .hinges_dpt1303 import MEMBER_STANDARDS
    on = {}
    for n, f in model.frames.items():
        for h in f.hinges or ():
            on.setdefault(h.property, {})[n] = True
    out = []
    for name, frames in on.items():
        p = model.hinge_properties.get(name)
        mat = property_material(p) if p is not None else ""
        bad = [n for n in frames if mat and is_steel(model, n) != (mat == "steel")]
        if bad:
            other = "concrete" if mat == "steel" else "steel"
            how = "each takes its own material's table" if (p.table or {}).get("standard") in MEMBER_STANDARDS else f"its values are {mat}'s"
            out.append((bad[0], name, f"Hinge {name} is for {mat} members, on {other} here ({how}): {', '.join(bad[:8])}"
                                      + (f" and {len(bad) - 8} more" if len(bad) > 8 else "")))
    return out


def expected_yield(model, frame: str, factor: float = 1.0) -> float:
    """Fye of a steel member (Pa): the material's, or its fy x ``factor``."""
    mat = model.materials[model.frame_sections[model.frames[frame].section].material]
    if not mat.fy:
        raise ValueError(f"the steel of frame {frame} has no fy")
    return (mat.fye if getattr(mat, "fye", None) else mat.fy * float(factor or 1.0)) * model.units.factor("stress")


def gravity_P(model, am, frame: str) -> Tuple[float, str]:
    """(axial force N, compression +, of the two ends the larger compression; where from) under QG = QD + 0.25 QL + QS
    (ASCE 41-17 Eq. 7-3): a linear analysis, once for an analysis model."""
    g = getattr(am, "_gravity_QG", None) if am is not None else None
    if g is None or (g[0] and frame not in g[1]):
        g = _gravity(model, frame)
        if am is not None:
            am._gravity_QG = g
    if not g[0]:
        return 0.0, "no dead or live load pattern"
    return g[1][frame], "QD + 0.25 QL + QS (ASCE 41-17 Eq. 7-3)"


def gravity_V(model, am, frame: str) -> Tuple[float, float]:
    """(V2 at I, at J), N, of a member under the same QG (25 Dec 2026)."""
    g = getattr(am, "_gravity_QG", None) if am is not None else None
    if g is None or len(g) < 3 or (g[0] and frame not in g[2]):
        g = _gravity(model, frame)
        if am is not None:
            am._gravity_QG = g
    return g[2].get(frame, (0.0, 0.0))


def _gravity(model, frame, more=()):
    """(the load patterns of QG, {frame: axial force}, {frame: (V2 at I, at J)} of ``frame``, of ``more`` and of every frame
    with hinges)."""
    from .hinges_dpt1303 import gravity_case_loads, gravity_forces
    loads = gravity_case_loads(model, "ASCE 41-17")
    if not loads:
        return loads, {}, {}
    res, F = gravity_forces(model, loads), model.units.factor("force")
    out, shear, more = {}, {}, {frame, *more}
    for n, f in model.frames.items():
        if n in more or f.hinges:
            ef = res.frame_end_forces(n, "__QG")
            a, b = -float(ef[0][0]) * F, -float(ef[1][0]) * F  # (CSI P: tension +)
            out[n] = max(a, b) if max(a, b) > 0 else min(a, b)
            shear[n] = (abs(float(ef[0][1])) * F, abs(float(ef[1][1])) * F)
    return loads, out, shear


class _At:
    """Stands for the gravity analysis in the Auto Hinges routine: one axial force, compression +, and the shear at each end."""

    def __init__(self, P, V=(0.0, 0.0)):
        self.P, self.V = P, V

    def frame_end_forces(self, frame, case):
        out = np.zeros((2, 6))
        out[:, 0] = -self.P
        out[:, 1] = self.V
        return out


def by_table(model, frame: str, dof: str, P: float, L: float, Fye: float = 0.0, K: float = 1.0, Lb: float = 0.0,
             Cb: float = 1.0, inputs: Optional[dict] = None, am=None, end: str = "I"):
    """(positive, negative) Limits; ValueError with the reason when the tables have none, NoPlastic when they allow no
    plastic rotation.  ``Lb``: a steel member's unbraced length (m; 0: braced).  ``inputs``: INPUTS.  ``end``: of a concrete
    beam, whose bars, stirrups and gravity shear (of ``am``) are of each end - 25 Dec 2026: the bars of I were taken at both and
    the gravity shear left out of V = Vgravity + (Mn+ + Mn-) / clear span."""
    kind = model.frames[frame].type
    if is_steel(model, frame):
        from . import hinges_aisc342 as A
        from .hinges_steel41 import i_section
        sec = model.frame_sections[model.frames[frame].section]
        s = i_section(model, sec, model.materials[sec.material])
        axis = "33" if dof == "M3" else "22"
        beam = kind == "Beam" and abs(P) < 0.1 * s.A * Fye  # (C3.1)
        r = A.beam(s, Fye, L, axis, Lb, Cb) if beam else A.column(s, Fye, L, P, axis, K, Lb, Cb)
        thy = (s.Z33 / s.I33 if axis == "33" else s.Z22 / s.I22) * Fye * L / (6 * s.E)
        if P < 0 and not beam:
            # (in tension under gravity: the row's larger rotations are not counted on - an earthquake can take the
            # tension away; the lower of the tension row and of compression at P = 0)
            z = A.column(s, Fye, L, 0.0, axis, K, Lb, Cb)
            r = A.Row(*(min(a, b) for a, b in zip(r[:7], z[:7])), r.text + "; not over " + z.text)
        v = Limits(r.a, r.b, r.c, r.io, r.ls, r.cp, r.hard * r.a / thy, r.text, used={
            "P": P, "K": K, "Lb": Lb, "PPye": abs(P) / (s.A * Fye), "bt": s.lam_f, "hw": s.lam_w, "Lr": L / s.ry})
        return v, v
    from .hinges_dpt1303 import AutoOptions, auto_hinges
    F = model.units.factor("force")
    Vg = gravity_V(model, am, frame) if kind == "Beam" and "V" not in (inputs or {}) else (0.0, 0.0)
    rep = auto_hinges(model, [frame], AutoOptions(standard="ASCE 41-17", pm_columns=False, **_options(inputs)), _At(
        P / F, [v / F for v in Vg]))
    h = next((x for x in rep.hinges if x.dof == dof and x.end == end), None)
    if h is None:
        raise ValueError(next((why for _f, why in rep.skipped), "no table for this member"))

    def lim(p):
        if not p[0] > 0:
            raise NoPlastic("a = 0 (shear or axial failure first, ASCE 41-17)")
        return Limits(p[0], p[1], p[2], p[3], p[4], p[5], 0.0, "ASCE " + h.row,
                      used=dict(h.used, Vg=Vg[end == "J"]) if kind == "Beam" and "V" not in (inputs or {}) else h.used)
    return lim(h.params), lim(h.params_neg or h.params)


def by_section(model, frame: str, dof: str, P: float, LC: float, Fye: float = 0.0, strength=(1.0, 1.0)):
    """(positive, negative) Limits from the member's own section; ValueError with the reason when not possible."""
    from . import section_capacity as SC
    kind = model.frames[frame].type
    if is_steel(model, frame):
        c = SC.of_steel(model, frame, dof, P, LC, Fye)
        caps = (c, c)
    elif kind == "Beam":
        caps = SC.of_beam(model, frame, dof, LC, strength)
    else:
        c = SC.of_column(model, frame, dof, P, LC, strength)
        caps = (c, c)

    def lim(c):
        if not c.theta_u > 0:
            raise NoPlastic("no plastic rotation: the limit strain comes before the nominal strength")
        io, ls, cp = c.limits()
        text = (f"Priestley et al. 2007: phi_y {c.phi_y:.4g}, {c.governs}; {c.lp_note}"
                + "".join("; " + n for n in c.notes))
        return Limits(cp, None, None, io, ls, cp, max(c.Mu / c.MN - 1.0, 0.0), text, "; ".join(c.notes))
    return lim(caps[0]), lim(caps[1])


def held(sec: Limits, tab: Optional[Limits], cap: bool = True, why: str = "") -> Limits:
    """The section's ``sec`` as a hinge uses it: with the table's E and residual beyond C, and with ``cap`` not over
    the table's values.  No table row (``why``): E at C - the strength counted as lost there."""
    if tab is None:
        return sec._replace(E=sec.C, c=0.0, warn="; ".join(x for x in (
            sec.warn, f"no table to hold the section's rotations to ({why}); all strength lost at C") if x))
    C, io, ls, cp = sec.C, sec.io, sec.ls, sec.cp
    text = sec.text + "; beyond C: " + tab.text
    if cap:
        C, io, ls, cp = min(C, tab.C), min(io, tab.io), min(ls, tab.ls), min(cp, tab.cp)
        if (C, io, ls, cp) != (sec.C, sec.io, sec.ls, sec.cp):
            text += "; held to the table: " + ", ".join(
                n for n, a, b in (("C", C, sec.C), ("IO", io, sec.io), ("LS", ls, sec.ls), ("CP", cp, sec.cp)) if a < b)
    return Limits(C, max(tab.E, C), tab.c, io, ls, cp, sec.hard * (C / sec.C if sec.C > 0 else 0.0), text, sec.warn, tab.used)


def by_section_held(model, frame: str, dof: str, P: float, L: float, lc: float, Fye: float = 0.0, K: float = 1.0,
                    cap: bool = True, Lb: float = 0.0, Cb: float = 1.0, inputs: Optional[dict] = None, am=None, end: str = "I"):
    """(positive, negative) of ``held``; NoPlastic also when the table allows no plastic rotation (with ``cap``)."""
    s = by_section(model, frame, dof, P, lc * L, Fye, concrete_factors(inputs))
    t, why = (None, None), ""
    try:
        t = by_table(model, frame, dof, P, L, Fye, K, Lb, Cb, inputs, am, end)
    except NoPlastic:
        if cap:
            raise
        why = "it allows no plastic rotation"
    except ValueError as exc:
        why = str(exc)
    return tuple(held(a, b, cap, why) for a, b in zip(s, t))


def cb_linear(lc: float, lb: float) -> float:
    """Cb (AISC 360 F1-1) of a straight moment diagram that is 0 at ``lc`` of the length, braced at its ends (``lb`` =
    Lb / L 1); 1.0 for a part of the length."""
    if lb < 0.999:
        return 1.0
    m = [abs(1.0 - x / max(lc, 1e-6)) for x in (0.25, 0.5, 0.75, 1.0)]
    top = max(1.0, m[3])
    return min(12.5 * top / (2.5 * top + 3 * m[0] + 4 * m[1] + 3 * m[2]), 3.0)


def axial_E(model, frame: str, P: float, L: float, Fye: float, K: float) -> Tuple[float, float, str]:
    """Point E of the axial deformation (plastic, m): (tension, compression, where from).

    Steel: AISC 342-22 Table C3.3, columns in tension, b = 7 dT; in compression Table C3.4, d = n dc total - given for
    braces: a column's compression is force-controlled in the standard (its strength is checked, C3-10, C3-11), so
    this is the nearest document, not its rule for columns.  Concrete: the total strains e of ASCE 41-17 Table 10-17,
    columns as chords of infilled frames, all other cases: 0.03 in tension, 0.01 in compression, over the length - the
    nearest document again."""
    U = model.units
    if is_steel(model, frame):
        import dataclasses
        import math
        from . import hinges_aisc342 as A
        from .hinges_steel41 import i_section, pcl_360_10
        sec = model.frame_sections[model.frames[frame].section]
        s = i_section(model, sec, model.materials[sec.material])
        EA = s.E * s.A
        fh, _fm, wh, _wm = A.limits_341(s, Fye, max(P, 0.0) / (s.A * Fye))
        lam = max(s.lam_f / fh, s.lam_w / wh)
        lr = K * L / min(s.ry, s.rx) / math.sqrt(s.E / s.fy)
        n = 3.0 * lam ** -1.0 * lr if s.kind == "Box" else 5.6 * lam ** -1.7 * lr ** 0.40
        pce = pcl_360_10(dataclasses.replace(s, fy=Fye), K * L, K * L)[0]
        return 7.0 * s.A * Fye * L / EA, max(n - 1.0, 0.1) * pce * L / EA, \
            f"AISC 342-22 Table C3.3 (tension, 7 dT), C3.4 (compression, n {n:.3g}, given for braces)"
    from .interaction import column_section
    cs = column_section(model, frame)
    sec = model.frame_sections[model.frames[frame].section]
    Ec = model.materials[sec.material].E * U.factor("stress")
    Po = 0.85 * cs.fc * (cs.Ag - cs.Ast) + cs.fy * cs.Ast
    return max(0.03 - cs.fy / cs.Es, 1e-3) * L, max(0.01 - Po / (Ec * cs.Ag), 1e-3) * L, \
        "ASCE 41-17 Table 10-17 (total strain 0.03, 0.01; given for chords of infilled frames)"


def own_hinge(hp) -> bool:
    """Whether the hinge property takes each member's own values (a table for its material or its section)."""
    from .hinges_dpt1303 import MEMBER_STANDARDS
    if hp is None:
        return False
    if hp.dof.upper() in ("PARS", "PARC"):
        return ((getattr(hp, "par", None) or {}).get("limits") or "typed") != "typed"
    return (getattr(hp, "table", None) or {}).get("standard") in MEMBER_STANDARDS


def _member(model, am, frame, table, factor):
    """(length m, gravity P, where from, LC / L, Lb, Cb, Fye) of ``frame`` for a table of MEMBER_STANDARDS."""
    import math
    fr = model.frames[frame]
    a, b = model.points[fr.point_i], model.points[fr.point_j]
    L = math.dist((a.x, a.y, a.z), (b.x, b.y, b.z)) * model.units.factor("length")
    steel = is_steel(model, frame)
    given = (table.get("inputs") or {}).get("P")
    if fr.type == "Beam" and not steel:
        P, src = 0.0, "a beam"
    elif given is not None:
        P, src = float(given) * model.units.factor("force"), "as given"
    else:
        P, src = gravity_P(model, am, frame)
    lc, lb = float(table.get("lv_ratio", 0.5) or 0.5), float(table.get("lb_ratio", 0.0) or 0.0)
    return L, P, src, lc, lb * L, cb_linear(lc, lb), expected_yield(model, frame, factor) if steel else 0.0


def _of_table(model, frame, dof, table, L, P, lc, Lb, Cb, Fye, K, am=None, end="I"):
    from .hinges_dpt1303 import MEMBER_SECTION
    x = table.get("inputs") or {}
    K = float(x.get("K", K) or K)
    if table.get("standard") == MEMBER_SECTION:
        return with_set(lambda: by_section_held(model, frame, dof, P, L, lc, Fye, K, bool(table.get("cap_table", True)), Lb,
                                                Cb, x, am, end), table.get("set"))
    return with_set(lambda: by_table(model, frame, dof, P, L, Fye, K, Lb, Cb, x, am, end), table.get("set"))


def member_rotations(model, am, frame: str, axes, table: dict, factor: float = 1.0, K: float = 1.0):
    """({axis: Limits, of its two directions the smaller}, gravity P) of an interacting hinge."""
    L, P, _src, lc, Lb, Cb, Fye = _member(model, am, frame, table, factor)
    return {ax: min(_of_table(model, frame, ax, table, L, P, lc, Lb, Cb, Fye, K, am), key=lambda v: (v.cp, v.C))
            for ax in axes}, P


def member_curve(model, am, frame: str, prop, dof: str, end: str = "I") -> dict:
    """(22 Dec 2026, owner: the curve is always drawn) The curve the analysis gives a hinge property whose values are each
    member's own on ``frame`` about ``dof`` (M2 / M3), as nonlinear.builder makes it: {"pos" / "neg": {"My" N m, "points"
    [(plastic rotation, M N m)] B to E, "acceptance"}, "P" N (compression +), "text", "used" (INPUTS as they went in,
    SI)}.  ValueError with what the member lacks."""
    from .hinges_dpt1303 import MEMBER_SECTION, MEMBER_STANDARDS, MEMBER_TABLE
    prop = at_free_end(prop, model, am, frame, (prop.par if prop.dof.upper() in ("PARS", "PARC") else prop.table or {}).get("inputs"))
    par, kind = prop.par or {}, prop.dof.upper()
    t = dict(prop.table or {})
    x = dict(t.get("inputs") or {})
    if kind in ("PARS", "PARC"):
        x = dict(par.get("inputs") or {})
        if par.get("pg") == "typed":
            x["P"] = float(par.get("stiff_P", 0.0) or 0.0)
        t = {"standard": MEMBER_SECTION if par.get("limits") == "section" else MEMBER_TABLE, "lv_ratio": prop.lc_ratio,
             "lb_ratio": par.get("lb", 0.0), "cap_table": par.get("cap_table", True), "set": par.get("set")}
    if t.get("standard") in MEMBER_STANDARDS:
        if kind not in ("M2", "M3"):
            x.setdefault("K", float(getattr(prop, "buckling_k", 1.0) or 1.0))
        t["inputs"] = x
        a, b, P, _src = member_hinge(model, am, frame, end, dof, t, prop.yield_factor)
        up = (a[1].hard, b[1].hard)
        if kind not in ("M2", "M3"):  # (one set for both directions: the smaller; the strength's rise: parametric only)
            low = min((a[1], b[1]), key=lambda v: (v.cp, v.C))
            a, b, up = (a[0], low), (b[0], low), (0.0, 0.0)
            if "hard" in (t.get("set") or {}):
                up = (low.hard, low.hard)
            if kind in ("PARS", "PARC") and (par.get("curve") == "trilinear" or "hard" in (par.get("set") or {})):  # (elastic - perfectly plastic: flat)
                other, _P = member_rotations(model, am, frame, ("M2", "M3"), t, prop.yield_factor)
                up = (min(v.hard for v in other.values()),) * 2
        rows = [(my, (v.C, v.E if v.E is not None else v.C, v.c or 0.0), (v.io, v.ls, v.cp), h)
                for (my, v), h in zip((a, b), up)]
        text, used = a[1].text, a[1].used
    else:
        from . import hinges_en1998_3 as EN
        from .interaction import column_section
        used = {}
        sides = EN.member_hinge(model, frame, end, dof, t)
        rows = [(my, (v.C, v.E, v.c or 0.0), (v.io, v.ls, v.cp), v.hard) for my, v in en_limits(sides, t.get("set"))]
        cs = column_section(model, frame) if t.get("member") == "column" else None
        P, text = (float(t.get("p_ratio", 0.0)) * cs.Ag * cs.fc if cs is not None else 0.0), "EN 1998-3 Annex A"
    out = {"P": P, "text": text, "used": used}
    for side, (my, (c_, e, r), acc, h) in zip(("pos", "neg"), rows):
        out[side] = {"My": my, "points": [(0.0, my), (c_, my * (1.0 + h)), (c_, r * my), (max(e, c_), r * my)],
                     "acceptance": tuple(acc)}
    return out


def recommended_kinds(expected: bool = True) -> dict:
    """{(use, steel?, a free end?): its hinge properties} of recommended(): the same whatever the model.

    (24 Dec 2026, owner: the first choices the best for use) Concrete at its ``expected`` strengths (steel has them); a
    member with a free end told by itself ("ends"); a concrete column's loops of Takeda's energy ("loops") - full ones, as
    before, take too much of an earthquake's energy; a push one way is the same."""
    from ..model.nonlinear import HingeProperty
    from .hinges_dpt1303 import MEMBER_TABLE
    curve = [(0.0, 1.0), (0.0, 1.0), (0.0, 0.0), (0.0, 0.0)]

    def make(name, dof, hyst, free, **k):
        # (22 Dec 2026, owner: columns P-M2-M3) one hinge for the axial force and both axes
        lc, lb = (1.0, 0.99) if free else (0.5, 1.0)  # (Lb just under L: cb_linear gives 1, F1 for a free end)
        if dof == "PARS":
            k.update(par={"limits": "table", "lb": lb, "ends": "auto"}, use_yield_deformation=True, lc_ratio=lc)
        else:
            k["table"] = {"standard": MEMBER_TABLE, "lv_ratio": lc, "lb_ratio": lb, "ends": "auto"}
            if name.startswith("Concrete") and expected:
                k["table"]["inputs"] = {"strength": "expected"}
        k.setdefault("yield_from_member", True)
        return HingeProperty(name, dof, list(curve), force_sf=0.0, deformation_sf=1.0, hysteresis=hyst, yield_factor=1.10,
                             source_info={"recommended": True, "material": name.split()[0].lower()}, **k)
    kinds = {}
    for free, tag in ((False, ""), (True, " Cantilever")):
        kinds.update({
            ("Beam", True, free): [make(f"Steel Beam{tag}", "M3", "Kinematic", free)],
            ("Beam", False, free): [make(f"Concrete Beam{tag}", "M3", "Takeda", free)],
            ("Column", True, free): [make(f"Steel Column{tag}", "PARS", "Isotropic", free, pm_surface="AISC 342-22")],
            ("Column", False, free): [make(f"Concrete Column{tag}", "IPMM", "Isotropic", free, pm_surface="ACI 318 phi 1",
                                           yield_from_member=False, pm_axial_hardening=False, par={"loops": "takeda"})]})
    return kinds


def free_ends(model):
    """fr -> whether an end of the frame is free: no other frame, no area, no support there."""
    used = {}
    for f in model.frames.values():
        for q in (f.point_i, f.point_j):
            used[q] = used.get(q, 0) + 1
    held_up = {q for a in model.areas.values() for q in a.points}
    return lambda fr: any(used[q] == 1 and q not in held_up and not any(model.points[q].restraints or ())
                          for q in (fr.point_i, fr.point_j))


def recommended(model, frames, am=None, rows=None, expected: bool = True):
    """(22 Dec 2026, owner: a hinge that is safe and to the standard with nothing to set)  Hinges for ``frames`` from
    their material and use alone: ({property name: HingeProperty}, {frame: [property names, at both ends]}, {frame: why
    it has none}).

    Beams M3, concrete columns P-M2-M3 on the section's ACI 318 surface (phi 1), steel columns parametric P-M2-M3
    on the surface of AISC 342-22 Eq. C3-4 - rotations and IO, LS, CP by the table for the material (AISC 342-22,
    ASCE 41-17) at each member's gravity axial force, every member tried here first.  What cannot be known is taken on
    the safe side: steel braced against lateral-torsional buckling at the member's ends only; a member with a free end
    bends in one curvature (LC = L, and Cb 1).  Braces: their own (Auto Hinges).  ``rows``: gets (frame, DOF, end,
    (My+, My-) N m, (Limits+, Limits-), P N) of each hinge."""
    from .hinges_dpt1303 import MEMBER_TABLE
    kinds = recommended_kinds(expected)
    if am is None:
        from types import SimpleNamespace
        am = SimpleNamespace()
    free_end = free_ends(model)
    props, out, none = {}, {}, {}
    for f in frames:
        fr = model.frames[f]
        ps = kinds.get((fr.type, is_steel(model, f), free_end(fr)))
        if ps is None:
            none[f] = f"a {fr.type.lower()}: use Auto Hinges"
            continue
        got = []
        try:
            for p in ps:
                for dof in (("M3", "M2") if p.dof in ("PARS", "IPMM") else (p.dof,)):
                    t = p.table or {"standard": MEMBER_TABLE, "lv_ratio": p.lc_ratio, "lb_ratio": p.par["lb"]}
                    for end in ("I", "J"):
                        a, b, P, _src = member_hinge(model, am, f, end, dof, t, p.yield_factor)
                        got.append((f, dof, end, (a[0], b[0]), (a[1], b[1]), P))
        except Exception as exc:  # noqa: BLE001 (said for the member)
            none[f] = str(exc)
            continue
        props.update({p.name: p for p in ps})
        out[f] = [p.name for p in ps]
        if rows is not None:
            rows += got
    return props, out, none


def assign_recommended(model, props, given, replace: bool = True, where=(0.0, 1.0)) -> None:
    """Put recommended()'s answer in the model: the properties and, at ``where`` (relative places), the hinges of each frame (in place
    of its own with ``replace``; automatic properties no frame uses any more go)."""
    import copy
    import dataclasses
    from ..model.nonlinear import FrameHingeAssignment
    as_name = {}
    for n, p in props.items():
        k, use = 1, n
        while use in model.hinge_properties and model.hinge_properties[use] != dataclasses.replace(p, name=use):
            k, use = k + 1, f"{n} {k + 1}"  # (one of that name changed by the user is kept; this gets a name of its own)
        as_name[n] = use
        model.hinge_properties[use] = dataclasses.replace(copy.deepcopy(p), name=use)
    old = set()
    for f, names in given.items():
        fr = model.frames[f]
        if replace:
            old |= {h.property for h in fr.hinges or ()}
        fr.hinges = ([] if replace else list(fr.hinges or ())) + [
            FrameHingeAssignment(as_name[n], rd) for rd in where for n in names]
    used = {h.property for g in model.frames.values() for h in g.hinges or ()}
    for n in old - used:
        if getattr(model.hinge_properties.get(n), "generated", ""):
            del model.hinge_properties[n]


def member_hinge(model, am, frame: str, end: str, dof: str, table: dict, factor: float = 1.0):
    """((My, Limits) positive, negative, gravity P, where from) of an M2 / M3 hinge whose values are each member's own
    (HingeProperty.table with a standard of hinges_dpt1303.MEMBER_STANDARDS); N, m."""
    from .hinges_dpt1303 import member_yield
    if dof not in ("M2", "M3"):
        raise ValueError("for M2 / M3 hinges")
    fr = model.frames[frame]
    steel, beam = is_steel(model, frame), fr.type == "Beam"
    L, P, src, lc, Lb, Cb, Fye = _member(model, am, frame, table, factor)
    lim = _of_table(model, frame, dof, table, L, P, lc, Lb, Cb, Fye, 1.0, am, end)
    if steel:
        from . import hinges_aisc342 as A
        from .hinges_steel41 import i_section
        sec = model.frame_sections[fr.section]
        s = i_section(model, sec, model.materials[sec.material])
        m = A.strength(s, Fye, P, "33" if dof == "M3" else "22", Lb, Cb)
        my = (m, m)
    else:
        from .interaction import column_section
        k = concrete_factors(table.get("inputs"))
        if beam:
            my = member_yield(model, frame, dof, end, {"member": "beam"}, k)
        else:
            cs = column_section(model, frame)
            my = member_yield(model, frame, dof, end, {"member": "column", "p_ratio": P / (cs.Ag * cs.fc)}, k)
    f = [float(set_side(table.get("set"), w).get("my", 1.0) or 1.0) for w in ("pos", "neg")]
    return (my[0] * f[0], lim[0]), (my[1] * f[1], lim[1]), P, src
