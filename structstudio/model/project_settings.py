"""Define > Project Settings (2026-12-10): the project's global settings - the standards it is
designed to, the materials a new section or new bars start from, and the rebar detailing the
members take unless given their own (cover, seismic detailing: ``ConcreteFramePrefs``;
development, laps and hooks: by ACI 318-19, worked out here).

The standards listed are those the program works to; a standard the program does not yet use
for anything is said so where it is chosen."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List

# (the standards offered, and what in the program uses each now)
CODES = {
    "concrete_code": (["ACI 318-19"], "rebar detailing checks (fit, legs, seismic spacing, ld, laps)"),
    "steel_code": (["AISC 360-16"], "not used yet (steel frame design to come)"),
    "seismic_code": (["ASCE 7-16", "DPT 1301/1302-61"], "not used yet (seismic loads are set in their load patterns)"),
}

# the materials a new object starts from: key -> (title, material types)
DEFAULT_MATERIALS = {
    "concrete_frame": ("Concrete - beams, columns", ("Concrete",)),
    "concrete_slab": ("Concrete - slabs", ("Concrete",)),
    "concrete_wall": ("Concrete - walls", ("Concrete",)),
    "steel": ("Structural steel", ("Steel", "ColdFormed", "Cold-formed")),
    "rebar": ("Rebar - longitudinal", ("Rebar",)),
    "tie": ("Rebar - stirrups, ties", ("Rebar",)),
}


@dataclass
class ProjectSettings:
    """The standards and the default materials ("" - the first material of the type)."""

    concrete_code: str = "ACI 318-19"
    steel_code: str = "AISC 360-16"
    seismic_code: str = "ASCE 7-16"
    concrete_frame: str = ""
    concrete_slab: str = ""
    concrete_wall: str = ""
    steel: str = ""
    rebar: str = ""
    tie: str = ""


def settings(model) -> ProjectSettings:
    s = getattr(model.design, "project", None)
    return s if s is not None else ProjectSettings()


def materials_of(model, key: str) -> List[str]:
    """The model's materials that can be the default ``key``."""
    types = DEFAULT_MATERIALS[key][1]
    out = [n for n, m in model.materials.items() if m.type in types]
    if key == "tie":  # (plain round bars first: the usual ties)
        out.sort(key=lambda n: 0 if "SR" in n.upper() else 1)
    return out


def default_material(model, key: str) -> str:
    """The material a new object of ``key`` starts from: the project's, else the first of its
    type ("" none)."""
    name = getattr(settings(model), key, "") or ""
    ok = materials_of(model, key)
    if name in ok:
        return name
    return ok[0] if ok else ""


# ---------------------------------------------------------------- hooks and development (ACI 318-19)
def standard_hook(db: float) -> Dict[str, float]:
    """Table 25.3.1 - a longitudinal bar's standard hook (m): the bend's least inside diameter,
    the straight extension of a 90-degree and of a 180-degree hook."""
    bend = 6 * db if db <= 0.0255 else 8 * db if db <= 0.0365 else 10 * db
    return {"bend": bend, "ext90": 12 * db, "ext180": max(4 * db, 0.065)}


def tie_hook(db: float) -> Dict[str, float]:
    """Table 25.3.2 - a stirrup's / tie's hook (m): the bend's least inside diameter, the
    extension of a 90-degree and of a 135-degree hook (the 135-degree also a seismic hook,
    25.3.4)."""
    small = db <= 0.0165  # (No. 16 and smaller)
    return {"bend": (4 if small else 6) * db, "ext90": (6 if small else 12) * db,
            "ext135": max(6 * db, 0.075)}


def hooked_development(db: float, fy: float, fc: float, lam: float = 1.0) -> float:
    """25.4.3.1 - the development length of a hooked bar in tension (m; ``fy`` / ``fc`` MPa):
    (fy psi_e psi_r psi_o psi_c / (23 lambda sqrt(f'c))) db^1.5, at least 8 db and 150 mm -
    uncoated (psi_e 1), no confining ties taken (psi_r 1.6), not taken as in a column core
    (psi_o 1.25), psi_c = f'c/105 + 0.6 below 40 MPa; sqrt(f'c) <= 8.3 MPa (25.4.1.4)."""
    if not (db > 0 and fy > 0 and fc > 0):
        return 0.0
    psi_c = fc / 105 + 0.6 if fc < 40 else 1.0
    l_mm = fy * 1.0 * 1.6 * 1.25 * psi_c / (23 * lam * min(math.sqrt(fc), 8.3)) * (db * 1000) ** 1.5
    return max(l_mm / 1000, 8 * db, 0.150)


def detailing_rows(model, concrete: str = None, rebar: str = None) -> List[dict]:
    """Per bar size (smallest first): its development and lap lengths in the project's default
    concrete (beams, columns) with its default longitudinal bars, and its hooks - each in m:
    {"size", "db", "ld", "ld_top", "lap", "lap_top", "ldh", "hook": standard_hook, "tie": tie_hook,
    "fc", "fy"}; lengths 0 where f'c or fy is not given.  ``concrete`` / ``rebar``: other
    materials than the defaults (the window, before its choice is kept)."""
    from .reinforcement import development
    L = model.units.factor("length")
    S = model.units.factor("stress") / 1e6
    conc = model.materials.get(concrete or default_material(model, "concrete_frame"))
    bar = model.materials.get(rebar or default_material(model, "rebar"))
    fc = (getattr(conc, "fc", 0.0) or 0.0) * S
    fy = (getattr(bar, "fy", 0.0) or 0.0) * S
    rows = []
    for n, rs in sorted(model.rebar_sizes.items(), key=lambda kv: (kv[1].diameter, kv[0])):
        db = rs.diameter * L
        bot, top = development(db, fy, fc, False), development(db, fy, fc, True)
        rows.append({"size": n, "db": db, "ld": bot["ld"], "ld_top": top["ld"], "lap": bot["lap"] or 0.0,
                     "lap_top": top["lap"] or 0.0, "ldh": hooked_development(db, fy, fc),
                     "hook": standard_hook(db), "tie": tie_hook(db), "fc": fc, "fy": fy})
    return rows
