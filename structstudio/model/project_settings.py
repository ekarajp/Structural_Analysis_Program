"""Define > Project Settings (2026-12-10): the project's global settings - the standards it is
designed to, the materials a new section or new bars start from, and the rebar detailing the
members take unless given their own (cover, seismic detailing: ``ConcreteFramePrefs``;
development, laps and hooks: by ACI 318-19, worked out here).

The standards listed are those the program works to; a standard the program does not yet use
for anything is said so where it is chosen."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# (the standards offered, and what in the program uses each now)
CODES = {
    "concrete_code": (["ACI 318-19"], "rebar detailing checks (fit, legs, seismic spacing, ld, laps)"),
    "steel_code": (["AISC 360-16"], "not used yet (steel frame design to come)"),
    "cold_formed_code": (["AISI S100-16"], "not used yet (cold-formed steel design to come)"),
    "wind_code": (["ASCE 7-16", "DPT 1311-50"], "not used yet (wind loads are set in their load patterns)"),
    "seismic_code": (["ASCE 7-16", "DPT 1301/1302-61"], "not used yet (seismic loads are set in their load patterns)"),
}

# Local regulations used together with the standards chosen (optional, 2026-12-10): a country's
# building law - where it is stricter it governs, where it says nothing the standard does
# (``stricter``); any number of them may be taken together.  Built in: their provisions as the program knows them - (clause, what it sets,
# what in the program uses it now) - only provisions read from the regulations themselves; none
# sets a rebar detailing value (cover in mm, ld, laps, hooks), so none changes a value yet.  The
# user may add others (``ProjectSettings.local_laws``: {"name", "provisions": [[clause, what,
# note]]}) - kept with the project, listed for the record.
LOCAL_LAWS = {
    "Thailand": (
        ("MR 2566 · 6-7", "Load combinations (allowable stress, strength)", "not used yet"),
        ("MR 2566 · 8", "Strength reduction factors (concrete, steel)", "not used yet (strength design to come)"),
        ("MR 2566 · 11-16", "Minimum live loads, reductions, impact", "not used yet"),
        ("MR 2566 · 23-24", "Fire resistance; cover for it (values in separate announcements)", "not used yet"),
        ("MR 2564", "Earthquake design (zones, standards)", "not entered yet"),
    ),
}
LOCAL_LAW_NOTES = {"Thailand": "MR 2566: Ministerial Regulation on structural design and materials, B.E. 2566 · "
                               "MR 2564: on earthquake resistance, B.E. 2564"}


def local_law_names(model) -> List[str]:
    """The regulations that can be chosen: the built-in ones, then the project's own."""
    own = [d.get("name", "") for d in (getattr(settings(model), "local_laws", None) or []) if d.get("name")]
    return list(LOCAL_LAWS) + [n for n in own if n not in LOCAL_LAWS]


def local_law_provisions(model, name: str, own: Optional[list] = None) -> List[tuple]:
    if name in LOCAL_LAWS:
        return list(LOCAL_LAWS[name])
    for d in (own if own is not None else getattr(settings(model), "local_laws", None) or []):
        if d.get("name") == name:
            return [tuple((list(r) + ["", "", ""])[:3]) for r in d.get("provisions", [])]
    return []


def stricter(model, code_value: float, law_values, larger_is_stricter: bool = True) -> float:
    """The value that governs: the standard's, or the strictest of the local regulations'
    taken (Project Settings > Also meet, any number) where stricter; ``law_values`` - one value,
    or {regulation name: value}; a regulation silent (None, or not in it): the standard's."""
    used = set(getattr(settings(model), "also_meet", None) or [])
    if not used or law_values is None:
        return code_value
    if isinstance(law_values, dict):
        vals = [v for k, v in law_values.items() if k in used and v is not None]
    else:
        vals = [law_values]
    pick = max if larger_is_stricter else min
    return pick([code_value] + vals)


# the materials a new object starts from: key -> (title, material types)
DEFAULT_MATERIALS = {
    "concrete_frame": ("Concrete - beams, columns", ("Concrete",)),
    "concrete_slab": ("Concrete - slabs", ("Concrete",)),
    "concrete_wall": ("Concrete - walls", ("Concrete",)),
    "steel": ("Structural steel", ("Steel",)),
    "cold_formed": ("Cold-formed steel", ("ColdFormed", "Cold-formed")),
    "rebar": ("Rebar - longitudinal", ("Rebar",)),
    "tie": ("Rebar - stirrups, ties", ("Rebar",)),
}


# what the development / lap lengths and hooks are worked out by (Rebar page)
DETAIL_CODES = ("ACI 318-19", "ACI 318-14")
# the detailing values a bar size can be given by hand (m): key -> column title
DETAIL_KEYS = (("ld", "ld"), ("ld_top", "ld top"), ("lap", "Lap B"), ("lap_top", "Lap top"), ("ldh", "ldh"),
               ("hook_bend", "Hook bend"), ("ext90", "90° ext"), ("tie_bend", "Tie bend"), ("ext135", "135° ext"))


@dataclass
class ProjectSettings:
    """The standards and the default materials ("" - the first material of the type); the
    detailing standard and the values given by hand (2026-12-10: {bar size: {DETAIL_KEYS key:
    metres}} - used for every member, whatever its concrete); the project's default units
    ("" - none set: the model's own; ``display_units`` as Model.display_units)."""

    concrete_code: str = "ACI 318-19"
    steel_code: str = "AISC 360-16"
    cold_formed_code: str = "AISI S100-16"
    wind_code: str = "ASCE 7-16"
    seismic_code: str = "ASCE 7-16"
    also_meet: List[str] = field(default_factory=list)  # names of local_law_names, any number
    local_laws: List[dict] = field(default_factory=list)
    concrete_frame: str = ""
    concrete_slab: str = ""
    concrete_wall: str = ""
    steel: str = ""
    cold_formed: str = ""
    rebar: str = ""
    tie: str = ""
    detailing_code: str = "ACI 318-19"
    detailing_own: Dict[str, Dict[str, float]] = field(default_factory=dict)
    units: str = ""
    display_units: Dict[str, str] = field(default_factory=dict)

    def convert_units(self, src, dst) -> "ProjectSettings":
        """Nothing to convert: the lengths given by hand are kept in metres whatever the model's
        units (``detailing_own``); the rest are names."""
        import copy
        return copy.deepcopy(self)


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


def hooked_development(db: float, fy: float, fc: float, lam: float = 1.0, code: str = "ACI 318-19") -> float:
    """25.4.3.1 - the development length of a hooked bar in tension (m; ``fy`` / ``fc`` MPa):
    (fy psi_e psi_r psi_o psi_c / (23 lambda sqrt(f'c))) db^1.5, at least 8 db and 150 mm -
    uncoated (psi_e 1), no confining ties taken (psi_r 1.6), not taken as in a column core
    (psi_o 1.25), psi_c = f'c/105 + 0.6 below 40 MPa; sqrt(f'c) <= 8.3 MPa (25.4.1.4).
    ACI 318-14 25.4.3.1: (0.24 fy psi_e psi_c psi_r / (lambda sqrt(f'c))) db, the 25.4.3.2
    factors taken as 1.0 (no side cover or ties counted on), at least 8 db and 150 mm."""
    if not (db > 0 and fy > 0 and fc > 0):
        return 0.0
    if code == "ACI 318-14":
        return max(0.24 * fy / (lam * min(math.sqrt(fc), 8.3)) * db, 8 * db, 0.150)
    psi_c = fc / 105 + 0.6 if fc < 40 else 1.0
    l_mm = fy * 1.0 * 1.6 * 1.25 * psi_c / (23 * lam * min(math.sqrt(fc), 8.3)) * (db * 1000) ** 1.5
    return max(l_mm / 1000, 8 * db, 0.150)


def detailing_code(model) -> str:
    c = getattr(settings(model), "detailing_code", "") or DETAIL_CODES[0]
    return c if c in DETAIL_CODES else DETAIL_CODES[0]


def own_lengths(model) -> Dict[str, Dict[str, float]]:
    return dict(getattr(settings(model), "detailing_own", None) or {})


def apply_own_lengths(model, row: dict, own: Optional[Dict[str, Dict[str, float]]] = None) -> dict:
    """A row of reinforcement.set_lengths with the lengths its bar size was given by hand
    (ld, ld top, lap, lap top): those replace the code's, said in its notes."""
    mine = (own if own is not None else own_lengths(model)).get(row["size"]) or {}
    for side, ld_key, lap_key in (("bottom", "ld", "lap"), ("top", "ld_top", "lap_top")):
        d = row[side]
        given = []
        if mine.get(ld_key):
            d["ld"] = mine[ld_key]
            given.append("ld")
        if mine.get(lap_key):
            d["lap"] = mine[lap_key]
            d["lap_note"] = ""
            given.append("lap")
        if given:
            d["method"] = "by hand"
            note = " and ".join(given) + " by hand (Project Settings)"
            if note not in d["notes"]:
                d["notes"] = [n for n in d["notes"] if "not given" not in n] + [note]
    return row


def detailing_rows(model, concrete: str = None, rebar: str = None, code: str = None,
                   own: Optional[Dict[str, Dict[str, float]]] = None) -> List[dict]:
    """Per bar size (smallest first): its development and lap lengths in the project's default
    concrete (beams, columns) with its default longitudinal bars, and its hooks - each in m:
    {"size", "db", "ld", "ld_top", "lap", "lap_top", "ldh", "hook": standard_hook, "tie": tie_hook,
    "fc", "fy", "code": the values by ``code``, "own": the keys given by hand}; the values given
    by hand (``own``, else the project's) in place of the code's; lengths 0 where f'c or fy is
    not given.  ``concrete`` / ``rebar`` / ``code`` / ``own``: other than the project's (the
    window, before its choice is kept)."""
    from .reinforcement import development
    L = model.units.factor("length")
    S = model.units.factor("stress") / 1e6
    conc = model.materials.get(concrete or default_material(model, "concrete_frame"))
    bar = model.materials.get(rebar or default_material(model, "rebar"))
    fc = (getattr(conc, "fc", 0.0) or 0.0) * S
    fy = (getattr(bar, "fy", 0.0) or 0.0) * S
    code = code or detailing_code(model)
    own = own if own is not None else own_lengths(model)
    rows = []
    for n, rs in sorted(model.rebar_sizes.items(), key=lambda kv: (kv[1].diameter, kv[0])):
        db = rs.diameter * L
        bot, top = development(db, fy, fc, False, code=code), development(db, fy, fc, True, code=code)
        h, t = standard_hook(db), tie_hook(db)
        code_vals = {"ld": bot["ld"], "ld_top": top["ld"], "lap": bot["lap"] or 0.0, "lap_top": top["lap"] or 0.0,
                     "ldh": hooked_development(db, fy, fc, code=code), "hook_bend": h["bend"], "ext90": h["ext90"],
                     "tie_bend": t["bend"], "ext135": t["ext135"]}
        mine = {k: v for k, v in (own.get(n) or {}).items() if k in code_vals and v and v > 0}
        vals = dict(code_vals, **mine)
        rows.append(dict(vals, size=n, db=db, code=code_vals, own=set(mine), fc=fc, fy=fy,
                         hook=dict(h, bend=vals["hook_bend"], ext90=vals["ext90"]),
                         tie=dict(t, bend=vals["tie_bend"], ext135=vals["ext135"])))
    return rows


def project_units(model) -> Optional[Tuple[object, Dict[str, str]]]:
    """The project's default units (UnitSystem, display units), None when not set."""
    s = settings(model)
    if not getattr(s, "units", ""):
        return None
    from ..units import UnitSystem
    try:
        return UnitSystem.parse(s.units), dict(s.display_units or {})
    except ValueError:
        return None
