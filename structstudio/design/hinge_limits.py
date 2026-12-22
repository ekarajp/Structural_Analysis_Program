"""(22 Dec 2026, owner: besides the tables' values, really worked out ones too) The plastic rotations a member end can
take in bending, two ways that check each other:

* ``by_table`` - a standard's table: steel by AISC 342-22 (Table C3.6 columns and braces, C2.2 beams;
  hinges_aisc342), concrete by ASCE 41-17 (Table 10-7 beams, 10-8 / 10-9 columns; the same routine as Auto Hinges,
  the materials' strengths as they are);
* ``by_section`` - the moment - curvature analysis of the member's own section and bars (section_capacity: Priestley,
  Calvi and Kowalsky 2007).  In flexure only: no shear failure, lap splice, bar slip but the strain penetration, or
  strength lost in cycles - the tables, from tests, have them in their numbers.

Both at the gravity axial force: ``gravity_P`` (QG of ASCE 41-17 Eq. 7-3) or one given.  Rotations in rad, SI."""
from __future__ import annotations

from typing import NamedTuple, Optional, Tuple

import numpy as np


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


def is_steel(model, frame: str) -> bool:
    sec = model.frame_sections.get(model.frames[frame].section)
    mat = model.materials.get(sec.material) if sec is not None else None
    return mat is not None and (getattr(mat, "type", "") or "").lower() == "steel"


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


def _gravity(model, frame):
    """(the load patterns of QG, {frame: axial force} of ``frame`` and of every frame with hinges)."""
    from .hinges_dpt1303 import gravity_case_loads, gravity_forces
    loads = gravity_case_loads(model, "ASCE 41-17")
    if not loads:
        return loads, {}
    res, F = gravity_forces(model, loads), model.units.factor("force")
    out = {}
    for n, f in model.frames.items():
        if n == frame or f.hinges:
            ef = res.frame_end_forces(n, "__QG")
            a, b = -float(ef[0][0]) * F, -float(ef[1][0]) * F  # (CSI P: tension +)
            out[n] = max(a, b) if max(a, b) > 0 else min(a, b)
    return loads, out


class _At:
    """Stands for the gravity analysis in the Auto Hinges routine: one axial force, compression +."""

    def __init__(self, P):
        self.P = P

    def frame_end_forces(self, frame, case):
        out = np.zeros((2, 6))
        out[:, 0] = -self.P
        return out


def by_table(model, frame: str, dof: str, P: float, L: float, Fye: float = 0.0, K: float = 1.0):
    """(positive, negative) Limits; ValueError with the reason when the tables have none."""
    kind = model.frames[frame].type
    if is_steel(model, frame):
        from . import hinges_aisc342 as A
        from .hinges_steel41 import i_section
        sec = model.frame_sections[model.frames[frame].section]
        s = i_section(model, sec, model.materials[sec.material])
        axis = "33" if dof == "M3" else "22"
        beam = kind == "Beam" and abs(P) < 0.1 * s.A * Fye  # (C3.1)
        r = A.beam(s, Fye, L, axis) if beam else A.column(s, Fye, L, P, axis, K)
        thy = (s.Z33 / s.I33 if axis == "33" else s.Z22 / s.I22) * Fye * L / (6 * s.E)
        v = Limits(r.a, r.b, r.c, r.io, r.ls, r.cp, r.hard * r.a / thy, r.text)
        return v, v
    from .hinges_dpt1303 import AutoOptions, auto_hinges
    rep = auto_hinges(model, [frame], AutoOptions(standard="ASCE 41-17", pm_columns=False), _At(
        P / model.units.factor("force")))
    h = next((x for x in rep.hinges if x.dof == dof), None)
    if h is None:
        raise ValueError(next((why for _f, why in rep.skipped), "no table for this member"))

    def lim(p):
        if not p[0] > 0:
            raise ValueError("a = 0 (shear or axial failure first, ASCE 41-17)")
        return Limits(p[0], p[1], p[2], p[3], p[4], p[5], 0.0, "ASCE " + h.row)
    return lim(h.params), lim(h.params_neg or h.params)


def by_section(model, frame: str, dof: str, P: float, LC: float, Fye: float = 0.0):
    """(positive, negative) Limits from the member's own section; ValueError with the reason when not possible."""
    from . import section_capacity as SC
    kind = model.frames[frame].type
    if is_steel(model, frame):
        c = SC.of_steel(model, frame, dof, P, LC, Fye)
        caps = (c, c)
    elif kind == "Beam":
        caps = SC.of_beam(model, frame, dof, LC)
    else:
        c = SC.of_column(model, frame, dof, P, LC)
        caps = (c, c)

    def lim(c):
        if not c.theta_u > 0:
            raise ValueError("no plastic rotation: the limit strain comes before the nominal strength")
        io, ls, cp = c.limits()
        text = (f"Priestley et al. 2007: phi_y {c.phi_y:.4g}, phi_u {c.phi_u:.4g} 1/m at {c.why_u}; {c.lp_note}"
                + "".join("; " + n for n in c.notes))
        return Limits(cp, None, None, io, ls, cp, max(c.Mu / c.MN - 1.0, 0.0), text, "; ".join(c.notes))
    return lim(caps[0]), lim(caps[1])
