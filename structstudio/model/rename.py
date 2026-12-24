"""Rename a definition (material, slab section, load pattern, load case, combination, diaphragm,
group) with everything that names it.

Definitions refer to each other by name, so a new name is a change in every object that uses the
old one: the loads of a pattern are on joints, frames, shells and load panels, in the cases, the
mass source ...  :data:`FIELDS` says which fields hold which kind of name; :func:`retarget` walks
whatever it is given (dataclasses, dicts, lists) with that table.  Frame sections have their own
(:meth:`Model.rename_frame_section`: nonprismatic segments, rebar sets by section).
"""
from __future__ import annotations

import dataclasses
from typing import Iterable, List, Tuple

from .base import ModelError

RENAMABLE = ("materials", "shell_sections", "load_patterns", "load_cases", "load_combinations", "diaphragms",
             "groups", "point_spring_properties", "line_spring_properties", "area_spring_properties", "link_properties",
             "soil_profiles")
WORDS = {"materials": "material", "shell_sections": "slab / wall section", "load_patterns": "load pattern",
         "load_cases": "load case", "load_combinations": "load combination", "diaphragms": "diaphragm",
         "groups": "group", "point_spring_properties": "point spring property",
         "line_spring_properties": "line spring property", "area_spring_properties": "area spring property",
         "link_properties": "link property", "soil_profiles": "soil profile"}

# kind -> {class name: its fields that hold such a name (a str, or a list / dict keyed by names)}
# ("*": the field whatever the class)
FIELDS = {
    "materials": {"*": ("long_material", "tie_material", "bar_material", "mesh_material", "deck_top_material"),
                  "FrameSection": ("material",), "ShellSection": ("material",), "Tendon": ("material",),
                  "WallRebar": ("material",),
                  "ProjectSettings": ("concrete_frame", "concrete_slab", "concrete_wall", "steel", "cold_formed",
                                      "rebar", "tie")},
    "shell_sections": {"Area": ("section",)},
    "load_patterns": {"PointLoad": ("pattern",), "GroundDisplacement": ("pattern",), "FrameLoad": ("pattern",),
                      "AreaLoad": ("pattern",), "PanelLoadCase": ("pattern",), "TendonLoad": ("pattern",),
                      "MassSource": ("load_patterns",), "LinearStaticCase": ("loads",), "PDeltaCase": ("loads",),
                      "LinearBucklingCase": ("loads",), "NonlinearStaticCase": ("loads",)},
    "load_cases": {"*": ("stiffness_from", "modal_case", "initial_case"),
                   "SlabColumnDriftPrefs": ("combos", "seismic_cases"), "DesignPreferences": ("deck_combos",)},
    "load_combinations": {"SlabColumnDriftPrefs": ("combos", "seismic_cases"),
                          "DesignPreferences": ("deck_combos",)},
    "diaphragms": {"Point": ("diaphragm",), "Area": ("diaphragm",)},
    "groups": {"*": ("group",)},
    "point_spring_properties": {"Point": ("spring_property",)},
    "line_spring_properties": {"Frame": ("spring_property",)},
    "area_spring_properties": {"Area": ("spring_property",)},
    "link_properties": {"SpringLink": ("link",), "LineSpringProperty": ("link",), "AreaSpringProperty": ("link",),
                        "LinkObject": ("property",)},
    "soil_profiles": {},
}


def _swap(value, old: str, new: str):
    """``value`` of a field that holds names, with ``old`` as ``new`` (the order kept)."""
    if value == old:
        return new
    if isinstance(value, dict):
        return {(new if k == old else k): v for k, v in value.items()} if old in value else value
    if isinstance(value, (list, tuple)) and old in value:
        return type(value)(new if v == old else v for v in value)
    return value


def retarget(objects: Iterable, kind: str, old: str, new: str) -> None:
    """Every reference to the ``kind`` named ``old`` inside ``objects`` changed to ``new`` (in
    place).  The definition itself keeps its name (:func:`rename` renames it)."""
    from .loads import ComboItem
    from .nonlinear import HingeProperty, NonlinearStaticCase, TimeHistoryLoad
    table = FIELDS[kind]
    anywhere = table.get("*", ())
    seen = set()
    stack = list(objects)
    while stack:
        o = stack.pop()
        if isinstance(o, dict):
            stack.extend(o.values())
        elif isinstance(o, (list, tuple)):
            stack.extend(o)
        elif dataclasses.is_dataclass(o) and not isinstance(o, type):
            if id(o) in seen:
                continue
            seen.add(id(o))
            names = anywhere + table.get(type(o).__name__, ())
            for f in dataclasses.fields(o):
                v = getattr(o, f.name)
                if f.name in names:
                    w = _swap(v, old, new)
                    if w is not v:
                        setattr(o, f.name, w)
                elif isinstance(v, (dict, list, tuple)) or dataclasses.is_dataclass(v):
                    stack.append(v)
            if kind == "materials":
                for part in getattr(o, "geometry", None) or []:  # the pieces of a Section Designer section
                    if isinstance(part, dict) and part.get("material") == old:
                        part["material"] = new
                if isinstance(o, HingeProperty):
                    for row in o.fibers or []:
                        if len(row) > 3 and row[3] == old:
                            row[3] = new
            elif kind == "load_patterns":
                if isinstance(o, TimeHistoryLoad) and not o.type.lower().startswith("acc") and o.name == old:
                    o.name = new
            elif kind == "load_cases":
                if isinstance(o, NonlinearStaticCase):
                    o.mode_loads = [(new if ml and ml[0] == old else ml[0], *ml[1:]) for ml in o.mode_loads or []]
                if isinstance(o, ComboItem) and not o.is_combo and o.name == old:
                    o.name = new
            elif kind == "load_combinations":
                if isinstance(o, ComboItem) and o.is_combo and o.name == old:
                    o.name = new


def _owners(model, kind: str) -> List:
    """What may name a definition of this kind (the big tables only when they do)."""
    m = model
    defs = [m.frame_sections, m.shell_sections, getattr(m, "tendons", {}), m.mass_sources, m.load_cases,
            m.load_combinations, m.design, getattr(m, "hinge_properties", {})]
    objs = [m.points, m.frames, m.areas, m.panel_loads]
    springs = [m.point_spring_properties, m.line_spring_properties, m.area_spring_properties, m.links]
    return {"load_cases": defs, "load_combinations": defs, "link_properties": springs, "soil_profiles": []}.get(
        kind, defs + objs)


def check_name(model, kind: str, old: str, new: str) -> str:
    """The new name cleaned; ModelError with the reason when it cannot be used."""
    new = str(new).strip()
    if kind not in RENAMABLE:
        raise ModelError("NOT_RENAMABLE", f"{kind} cannot be renamed")
    table = getattr(model, kind)
    if old not in table:
        raise ModelError("UNKNOWN_NAME", f"There is no {WORDS[kind]} {old!r}")
    if not new:
        raise ModelError("BAD_NAME", "Type a name")
    if new != old and new in table:
        raise ModelError("DUPLICATE_NAME", f"A {WORDS[kind]} named {new!r} already exists")
    other = {"load_cases": "load_combinations", "load_combinations": "load_cases"}.get(kind)
    if other and new in getattr(model, other):
        raise ModelError("DUPLICATE_NAME", f"A {WORDS[other]} is named {new!r}: results are asked for by name")
    return new


def rename(model, kind: str, old: str, new: str) -> str:
    """Rename the definition ``old`` of ``kind`` (a table of :data:`RENAMABLE`) in the model and
    in everything that names it; its place in the table is kept.  Returns the name given."""
    new = check_name(model, kind, old, new)
    if new == old:
        return new
    table = getattr(model, kind)
    renamed = {}
    for k, v in table.items():
        if k == old:
            if hasattr(v, "name"):
                v.name = new
            k = new
        renamed[k] = v
    table.clear()
    table.update(renamed)
    retarget(_owners(model, kind), kind, old, new)
    return new


def rename_many(model, kind: str, pairs: Iterable[Tuple[str, str]]) -> None:
    """Several renames in the order they were made."""
    for old, new in pairs:
        rename(model, kind, old, new)
