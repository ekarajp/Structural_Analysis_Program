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

from .base import at_most

# (the standards offered, and what in the program uses each now)
CODES = {
    "concrete_code": (["ACI 318-19"], "rebar detailing checks (fit, legs, seismic spacing, ld, laps)"),
    "steel_code": (["AISC 360-16", "AISC 360-22", "AISC 360-10"], "not used yet (steel frame design to come)"),
    # (2026-12-16) encased composite (steel-reinforced concrete) columns: their detailing checks
    "composite_code": (["AISC 360-22", "AISC 360-16", "AISC 360-10"],
                       "encased composite column checks (I1.3 materials, I2.1a, I2.1e)"),
    "cold_formed_code": (["AISI S100-16"], "not used yet (cold-formed steel design to come)"),
    "wind_code": (["ASCE 7-16", "DPT 1311-50"], "not used yet (wind loads are set in their load patterns)"),
    "seismic_code": (["ASCE 7-16", "DPT 1301/1302-61"], "not used yet (seismic loads are set in their load patterns)"),
}

# Local regulations used together with the standards chosen (optional, 2026-12-10): a country's
# building law - where it is stricter it governs, where it says nothing the standard does
# (``stricter``); any number of them may be taken together.  Built in: their provisions as the program knows them - (clause, what it sets,
# what in the program uses it now, [(item, value, note)]) - only provisions and values read from
# the regulations themselves; none sets a rebar detailing value (cover in mm, ld, laps, hooks) and
# no program value takes one yet, so none changes a value yet.  The
# user may add others (``ProjectSettings.local_laws``: {"name", "provisions": [[clause, what,
# note, values]]}) - kept with the project, listed for the record.  Each provision's values can be
# looked at (``law_details``).
# Thailand: Ministerial Regulation on structural design and the materials of building structures,
# B.E. 2566 (Royal Gazette vol. 140, part 54 Kor, 6 September 2566) - the values as written there,
# in its units; clauses that leave the values to announcements say so.
_TH_COMBOS_ASD = [("Dead + live", "D + L", ""), ("Wind", "D + 0.75 (L + W)", ""), ("Wind", "0.6 D + W", ""),
                  ("Earthquake", "D + 0.7 E", ""), ("Earthquake", "D + 0.525 E + 0.75 L", ""),
                  ("Earthquake", "0.6 D + 0.7 E", ""),
                  ("Earth / fluid pressure, temperature", "D + L + H + F + T", "")]
_TH_COMBOS_LRFD = [("Dead + live", "1.4 D + 1.7 L", ""), ("Wind", "0.75 (1.4 D + 1.7 L) + 1.6 W", ""),
                   ("Wind", "0.9 D + 1.6 W", ""), ("Earthquake", "0.75 (1.4 D + 1.7 L) + 1.0 E", ""),
                   ("Earthquake", "0.9 D + 1.0 E", ""), ("Earth / water pressure", "1.4 D + 1.7 L + 1.7 H", ""),
                   ("Earth / water pressure", "0.9 D + 1.7 H", ""), ("Fluid pressure", "1.4 D + 1.7 L + 1.4 F", ""),
                   ("Fluid pressure", "0.9 D + 1.4 F", ""),
                   ("Temperature, shrinkage, creep, settlement", "0.75 (1.4 D + 1.4 T + 1.7 L)", ""),
                   ("Temperature, shrinkage, creep, settlement", "1.4 D + 1.4 T", "")]
_TH_PHI = [("RC flexure, no axial force", "0.90 / 0.75", "with / without specified construction QC"),
           ("RC axial tension", "0.90 / 0.75", "with / without QC"),
           ("RC axial compression, spiral column", "0.75 / 0.625", "with / without QC"),
           ("RC axial compression, tied column", "0.70 / 0.60", "with / without QC"),
           ("RC shear and torsion", "0.85 / 0.70", "with / without QC"),
           ("RC bearing on concrete", "0.70 / 0.60", "with / without QC"),
           ("Steel tension, yielding", "0.90", ""), ("Steel tension, fracture", "0.75", ""),
           ("Steel compression", "0.90", ""), ("Steel flexure", "0.90", ""), ("Steel shear", "0.90", ""),
           ("Steel connections / bolts, tension", "0.75", ""), ("Steel connections / bolts, shear", "0.75", "")]
_TH_LIVE = [("Assembly: fixed seats", "300", "kg/m²"), ("Assembly: seats not fixed", "400", "kg/m²"),
            ("Assembly: halls, stairs, corridors", "500", "kg/m²"), ("Assembly: stages", "500", "kg/m²"),
            ("Library: reading rooms", "300", "kg/m²"), ("Library: reading with shelves", "400", "kg/m²"),
            ("Library: stacks", "600", "kg/m²"),
            ("Sports, museums: fixed seats", "300", "kg/m²"), ("Sports: stands", "500", "kg/m²"),
            ("Sports halls, museums", "500", "kg/m²"), ("Sports, museums: stages, halls, stairs", "500", "kg/m²"),
            ("Office areas", "250", "kg/m²"), ("Office: halls, stairs, corridors", "300", "kg/m²"),
            ("Office: mainframe rooms, archives", "500", "kg/m²"),
            ("Retail", "400", "kg/m²"), ("Wholesale", "500", "kg/m²"), ("Shopping: halls", "500", "kg/m²"),
            ("Shopping: stairs, corridors", "400", "kg/m²"), ("Shopping: storage", "500", "kg/m²"),
            ("Shophouse: commercial part, stairs", "300", "kg/m²"), ("Shophouse: dwelling part", "200", "kg/m²"),
            ("School: classrooms, staff rooms, computer rooms", "250", "kg/m²"),
            ("School: lecture rooms, labs, kitchens", "300", "kg/m²"), ("School: halls, stairs", "400", "kg/m²"),
            ("School: mainframe rooms, archives", "500", "kg/m²"),
            ("Hospital: private rooms", "200", "kg/m²"), ("Hospital: staff rooms", "250", "kg/m²"),
            ("Hospital: wards, X-ray, operating, labs, kitchens", "300", "kg/m²"),
            ("Hospital: halls, stairs", "400", "kg/m²"),
            ("Industry: storage, warehouses, factory floors", "500", "kg/m²"),
            ("House: rooms, balconies, stairs", "200", "kg/m²"),
            ("Hotel / condo: rooms", "200", "kg/m²"), ("Hotel / condo: offices", "250", "kg/m²"),
            ("Hotel / condo: service areas, halls, stairs", "400", "kg/m²"), ("Hotel / condo: storage", "500", "kg/m²"),
            ("Parking: cars up to 7 seats, motorcycles", "300", "kg/m²"),
            ("Parking: buses, empty trucks", "800", "kg/m²"),
            ("Fire stairs", "400", "kg/m², not less than the stairs of the building's group"),
            ("Walkways between buildings, dance floors", "500", "kg/m²"),
            ("Roofs", "50", "kg/m²"), ("Concrete canopies", "100", "kg/m²"), ("Roof decks", "200", "kg/m²"),
            # (clause 12, as the Gazette has it: the part that carries more takes the greater load)
            ("Heavier actual load", "the greater",
             "clause 12: machines, equipment or other live load above the table - for the part that carries it")]
_TH_REDUCE = [("Reduction applies to", "foundations, columns, walls",
               "clause 13: the load carried down to them, subject to clause 14; dead load in full"),
              ("Roof; 1st and 2nd floors below it", "0 %", "clause 13, on floor live loads"),
              ("3rd floor below the roof", "10 %", ""), ("4th", "20 %", ""), ("5th", "30 %", ""),
              ("6th", "40 %", ""), ("7th and below", "50 %", ""),
              ("Other parts of the building", "-", "clause 13: by the Minister's announcement or the agencies' "
                                                   "criteria - not added to the reduction by floors"),
              ("Not reduced", "-", "clause 14: assembly, libraries, museums, stands, warehouses, factories, "
                                   "schools, hospitals, parking; live load over 500 kg/m²"),
              ("Impact: lifts, hoists", "+100 %", "clause 16"), ("Impact: light machinery", "+20 %", ""),
              ("Impact: reciprocating machines, generators", "+50 %", ""),
              ("Impact: hung floors, balconies", "+33 %", "")]
_TH_WIND = [("Urban / suburban: up to 10 m", "0.6 kN/m² (60 kgf/m²)", "rectangular, H <= 40 m and <= 3 x "
                                                                       "least width"),
            ("Urban / suburban: 10 - 20 m", "0.8 kN/m² (80 kgf/m²)", ""),
            ("Urban / suburban: 20 - 40 m", "1.2 kN/m² (120 kgf/m²)", ""),
            ("Open / coastal: up to 10 m", "1.0 kN/m² (100 kgf/m²)", ""),
            ("Open / coastal: 10 - 20 m", "1.2 kN/m² (120 kgf/m²)", ""),
            ("Open / coastal: 20 - 40 m", "1.6 kN/m² (160 kgf/m²)", ""),
            ("Public buildings of 1,000 m² or more", "+15 %", "on the tables above"),
            ("Other buildings", "-", "by the method announced (or the agencies' criteria)")]
_TH_FIRE = [("Floors 1 - 4 from the top", "1 h", "2 h: fuel stores, high-rise, theatres, hospitals, "
                                                  "public health, education"),
            ("Floors 5 - 14 from the top", "2 h", "columns, walls, beams, joists, slabs"),
            ("Floor 15 from the top and below, basements", "3 h / 2 h", "columns, walls, beams / joists, slabs"),
            ("Roof structure", "1 h", "exceptions in clause 23 (4)"),
            ("Concrete cover for it", "-", "clause 24: set by announcement, not in this regulation")]
LOCAL_LAWS = {
    "Thailand": (
        ("MR 2566 · 6", "Load combinations, allowable stress", "not used yet", _TH_COMBOS_ASD),
        ("MR 2566 · 7", "Load combinations, strength", "not used yet", _TH_COMBOS_LRFD),
        ("MR 2566 · 8", "Strength reduction factors (concrete, steel)", "not used yet (strength design to come)",
         _TH_PHI),
        ("MR 2566 · 11-12", "Minimum live loads", "not used yet", _TH_LIVE),
        ("MR 2566 · 13-16", "Live load reductions, impact", "not used yet", _TH_REDUCE),
        ("MR 2566 · 17", "Wind pressure (simple buildings)", "not used yet", _TH_WIND),
        ("MR 2566 · 18", "Earthquake: by the earthquake regulation (MR 2564)", "-", []),
        ("MR 2566 · 23-24", "Fire resistance; its cover by announcement", "not used yet", _TH_FIRE),
        ("MR 2564", "Earthquake design (zones, standards)", "not entered yet", []),
    ),
}
LOCAL_LAW_NOTES = {"Thailand": "MR 2566: Ministerial Regulation on structural design and materials, B.E. 2566 "
                               "(Royal Gazette vol. 140, part 54 Kor, 6 Sep 2566) · MR 2564: on earthquake "
                               "resistance, B.E. 2564"}


def local_law_names(model) -> List[str]:
    """The regulations that can be chosen: the built-in ones, then the project's own."""
    own = [d.get("name", "") for d in (getattr(settings(model), "local_laws", None) or []) if d.get("name")]
    return list(LOCAL_LAWS) + [n for n in own if n not in LOCAL_LAWS]


def local_law_provisions(model, name: str, own: Optional[list] = None) -> List[tuple]:
    """(clause, what it sets, used / note) per provision of regulation ``name``."""
    return [d[:3] for d in law_details(model, name, own)]


def law_details(model, name: str, own: Optional[list] = None) -> List[tuple]:
    """(clause, what it sets, used / note, [(item, value, note)]) per provision - the values
    it sets, as the regulation writes them (the user's own: their Value text, one per line,
    "item = value" or just a value)."""
    if name in LOCAL_LAWS:
        return [(c, w, u, list(v)) for c, w, u, v in LOCAL_LAWS[name]]
    for d in (own if own is not None else getattr(settings(model), "local_laws", None) or []):
        if d.get("name") == name:
            out = []
            for r in d.get("provisions", []):
                c, w, n, v = (list(r) + ["", "", "", ""])[:4]
                vals = []
                for line in str(v or "").splitlines():
                    line = line.strip()
                    if line:
                        item, _eq, val = line.partition("=")
                        vals.append((item.strip(), val.strip(), "") if _eq else ("", line, ""))
                out.append((c, w, n, vals))
            return out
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
    composite_code: str = "AISC 360-22"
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


def drop_bad_own_lengths(model) -> List[str]:
    """Lengths given by hand per bar size that are no lengths (infinite, NaN, not > 0 - an old
    file) are taken out: the code's length is used, as for a size without one.  Returns what
    was taken out, to be said (P04, 2026-12-12: an Infinity read from an old file was written
    back by Save As, into a file strict JSON readers refuse)."""
    import math
    s = getattr(model.design, "project", None)
    own = getattr(s, "detailing_own", None) if s is not None else None
    out = []
    for size in list(own or {}):
        vals = own[size]
        for key in list(vals if isinstance(vals, dict) else {}):
            v = vals[key]
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or v <= 0:
                out.append(f"{size} {key} = {v!r}")
                del vals[key]
        if not vals:
            del own[size]
    return out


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
# ACI 318M-19 Appendix B. The No. is a designation, not a diameter
# boundary. Require both the catalog identity and its listed diameter.
_ASTM_HOOK_SIZES = {
    "#3": (10, 9.5), "#4": (13, 12.7), "#5": (16, 15.9), "#6": (19, 19.1),
    "#7": (22, 22.2), "#8": (25, 25.4), "#9": (29, 28.7), "#10": (32, 32.3),
    "#11": (36, 35.8), "#14": (43, 43.0), "#18": (57, 57.3),
}
# (14 Dec 2026) the same bars of the inch-pound standard: nominal diameter, in (ACI 318-14
# Appendix A) - the catalog's "ASTM A615 (inch-pound)" sizes are these exactly in mm
_ASTM_HOOK_INCHES = {
    "#3": 0.375, "#4": 0.500, "#5": 0.625, "#6": 0.750, "#7": 0.875, "#8": 1.000, "#9": 1.128,
    "#10": 1.270, "#11": 1.410, "#14": 1.693, "#18": 2.257,
}


def hook_status(model, size: str, tie: bool = False, *, code: Optional[str] = None,
                own: Optional[Dict[str, Dict[str, float]]] = None) -> dict:
    """Review of a hook's bar-size mapping and the project's editable dimensions.

    Geometry stays available for old models and 3-D previews. A drawing based on
    diameter alone cannot establish a code designation. This does not certify
    material, fit, development, seismic or placement requirements.
    """
    from .base import at_least

    rs = model.rebar_sizes.get(size)
    code = code or detailing_code(model)
    number = None
    note = ""
    if rs is None or not _is_length(rs.diameter):
        return dict(number=None, review=True, note="Review missing or invalid bar size.", below=(),
                    below_estimate=(), manual=())
    db = rs.diameter * model.units.factor("length")
    inch_name = size[:-5] if size.endswith(" (in)") else None  # ("#6 (in)": the inch-pound #6)
    nominal = _ASTM_HOOK_SIZES.get(inch_name or size)
    if code != "ACI 318-19":
        note = f"Review bar size against {code}."
    elif nominal and rs.name == size and (rs.standard, bool(inch_name)) in (("ASTM A615", False),
                                                                             ("ASTM A615 (inch-pound)", True)):
        inch = bool(inch_name)
        want = _ASTM_HOOK_INCHES[inch_name] * 25.4 if inch else nominal[1]
        if at_most(db * 1000, want) and at_least(db * 1000, want):
            number = nominal[0]
            if tie and number > 25:
                note = "Review tie size. Table 25.3.2 stops at No. 25."
        elif inch:
            note = f"Review diameter. {inch_name} is {_ASTM_HOOK_INCHES[inch_name]:.3f} in ({want:g} mm)."
        else:
            note = f"Review diameter. No. {nominal[0]} is {nominal[1]:g} mm in Appendix B."
    else:
        note = "Review bar size. No confirmed ACI 318M-19 designation."

    own = (own_lengths(model) if own is None else own).get(size) or {}
    h = tie_hook(db) if tie else standard_hook(db)
    limits = {"tie_bend": h["bend"], "ext135": h["ext135"]} if tie else \
        {"hook_bend": h["bend"], "ext90": h["ext90"]}
    manual = tuple(k for k in limits if _is_length(own.get(k)))
    short = tuple(k for k in manual if not at_least(float(own[k]), limits[k]))
    # A review flag for an unlisted size must not hide a second condition.
    # Only describe a table minimum when the table actually covers this bar.
    below, estimate = ((), short) if note else (short, ())
    if short:
        fields = ", ".join(dict(DETAIL_KEYS)[k] for k in short)
        if estimate:
            note += f" Below drawing estimate: {fields}."
        else:
            note = f"Review values below the table minimum: {fields}."
    return dict(number=number, review=bool(note), note=note, below=below,
                below_estimate=estimate, manual=manual)


def standard_hook(db: float) -> Dict[str, float]:
    """Longitudinal hook geometry (m) using legacy diameter bands for drawing.
    See hook_status for actual Table 25.3.1 applicability and manual lengths."""
    bend = 6 * db if at_most(db, 0.0255) else 8 * db if at_most(db, 0.0365) else 10 * db
    return {"bend": bend, "ext90": 12 * db, "ext180": max(4 * db, 0.065)}


def tie_hook(db: float) -> Dict[str, float]:
    """Stirrup / tie hook geometry for drawing. See hook_status for actual
    Table 25.3.2 applicability. Values in metres include the least inside
    diameter (4 db to No. 16, 6 db No. 19 to No. 25), the straight extension of a 90-degree hook
    (the greater of 6 db and 75 mm to No. 16, 12 db above) and of a 135-degree hook (the greater
    of 6 db and 75 mm; also a seismic hook, 25.3.4)."""
    small = at_most(db, 0.0165)  # (No. 16 and smaller)
    return {"bend": (4 if small else 6) * db, "ext90": max(6 * db, 0.075) if small else 12 * db,
            "ext135": max(6 * db, 0.075)}


def hooked_development(db: float, fy: float, fc: float, lam: float = 1.0, code: str = "ACI 318-19") -> float:
    """25.4.3.1 - the development length of a hooked bar in tension (m; ``fy`` / ``fc`` MPa):
    (fy psi_e psi_r psi_o psi_c / (23 lambda sqrt(f'c))) db^1.5, at least 8 db and 150 mm -
    uncoated (psi_e 1), no confining ties taken (psi_r 1.6), not taken as in a column core
    (psi_o 1.25), psi_c = f'c/105 + 0.6 below 42 MPa and 1.0 from there (ACI 318M-19 Table
    25.4.3.2, read 13 Dec 2026; the two meet at 42 MPa - it was cut at 40 MPa, where the value
    jumped from 0.981 to 1.0 and a change of units moved f'c = 40 MPa across the jump: DS01);
    sqrt(f'c) <= 8.3 MPa (25.4.1.4).
    ACI 318-14 25.4.3.1: (0.24 fy psi_e psi_c psi_r / (lambda sqrt(f'c))) db, the 25.4.3.2
    factors taken as 1.0 (no side cover or ties counted on), at least 8 db and 150 mm."""
    if not (db > 0 and fy > 0 and fc > 0):
        return 0.0
    if code == "ACI 318-14":
        return max(0.24 * fy / (lam * min(math.sqrt(fc), 8.3)) * db, 8 * db, 0.150)
    psi_c = min(fc / 105 + 0.6, 1.0)  # (f'c/105 + 0.6 below 42 MPa, 1.0 from 42 MPa)
    l_mm = fy * 1.0 * 1.6 * 1.25 * psi_c / (23 * lam * min(math.sqrt(fc), 8.3)) * (db * 1000) ** 1.5
    return max(l_mm / 1000, 8 * db, 0.150)


def detailing_code(model) -> str:
    c = getattr(settings(model), "detailing_code", "") or DETAIL_CODES[0]
    return c if c in DETAIL_CODES else DETAIL_CODES[0]


def own_lengths(model) -> Dict[str, Dict[str, float]]:
    """The lengths given by hand, {bar size: {key: m}} - only lengths: a value that is not a
    finite positive number (a file holding Infinity, NaN, text) is not one and is left out."""
    out = {}
    for size, vals in (getattr(settings(model), "detailing_own", None) or {}).items():
        good = {k: float(v) for k, v in (vals or {}).items() if _is_length(v)}
        if good:
            out[size] = good
    return out


def _is_length(v) -> bool:
    try:
        return math.isfinite(float(v)) and float(v) > 0 and not isinstance(v, bool)
    except (TypeError, ValueError):
        return False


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
            if d.get("lap") is None and d.get("lap_note"):
                # (a lap the code does not permit - a bar above No. 36: the length given is
                # used, and what the code says of it is still said)
                d["lap_not_permitted"] = True
            else:
                d["lap_note"] = ""
            d["lap"] = mine[lap_key]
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
    window, before its choice is kept). See hook_status and tie_status in each row for size
    and manual-value warnings before using nominal geometry."""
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
                         hook_status=hook_status(model, n, code=code, own=own),
                         tie_status=hook_status(model, n, tie=True, code=code, own=own),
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
