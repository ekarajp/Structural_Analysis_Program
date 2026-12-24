"""Model editing commands behind the ETABS-style menus (Edit, Select, Assign).

Every function works on a :class:`~.document.Document` (one undoable edit) or a
:class:`~structstudio.model.Model` and has no Qt dependency, so the menu
behaviour is unit-tested without a window.  The names follow the ETABS menu
commands they implement (e.g. *Edit > Merge Joints*, *Edit > Edit Frames >
Join Frames*, *Assign > Copy Assigns*).
"""
from __future__ import annotations

import copy
import dataclasses
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..model import Model, ModelError
from ..model.objects import Area, Frame, Group, GridLine, Point
from .document import Document
from ..model.area_panels import copy_area_panels
from ..model.frame_ops import joined_loads, refer_reversed, reverse_frame, turn_frame, turn_loads
from ..model.point_ops import (clone_assignments, has_assignments, merge_points, plan_map, resolve_merge,
                               turn_assignments, turns_directions)
from ..model.springs import differs_in_plan

XYZ = Tuple[float, float, float]
Selection = Tuple[List[str], List[str], List[str]]  # frames, areas, points
FREE6 = (False,) * 6


# ------------------------------------------------------------------ helpers
def _not_turned(joints) -> str:
    return (f"Joints {', '.join(joints[:6])}{' ...' if len(joints) > 6 else ''}: their point spring property acts in the "
            "global axes and did not turn with them - check it")


def _sel_points(model: Model, frames: Iterable[str], areas: Iterable[str], points: Iterable[str]) -> List[str]:
    """All points used by the selection (selected joints first, in order)."""
    out: List[str] = []
    seen = set()
    for n in list(points):
        if n in model.points and n not in seen:
            out.append(n)
            seen.add(n)
    for n in frames:
        f = model.frames.get(n)
        if f is not None:
            for p in (f.point_i, f.point_j):
                if p not in seen:
                    out.append(p)
                    seen.add(p)
    for n in areas:
        a = model.areas.get(n)
        if a is not None:
            for p in a.points:
                if p not in seen:
                    out.append(p)
                    seen.add(p)
    return out


def _frame_kwargs(f: Frame) -> dict:
    """Everything a copied frame keeps (assignments, not geometry or identity)."""
    kw = {}
    for fl in dataclasses.fields(Frame):
        if fl.name in ("name", "point_i", "point_j", "section", "type", "story", "loads", "label", "group"):
            continue
        kw[fl.name] = copy.deepcopy(getattr(f, fl.name))
    return kw


def _area_kwargs(a: Area) -> dict:
    kw = {}
    for fl in dataclasses.fields(Area):
        if fl.name in ("name", "points", "section", "type", "story", "loads", "label", "group"):
            continue
        kw[fl.name] = copy.deepcopy(getattr(a, fl.name))
    return kw


def checked_edit(doc: Document, func, what: str = "model") -> None:
    """``doc.edit(func)`` that refuses a change which breaks the model: when the change
    brings a new error of :meth:`Model.validate` (a material with E = 0, a section
    without thickness, a deleted material / pattern that is still used, a tolerance
    larger than the members ...) nothing is changed and a ModelError says why.  The
    errors the model already had do not stop the change."""
    before = {(e.code, e.message) for e in doc.model.validate()}

    def mutate(model: Model):
        func(model)
        new = [e for e in model.validate() if (e.code, e.message) not in before]
        if new:
            more = f" (and {len(new) - 5} more)" if len(new) > 5 else ""
            raise ModelError(new[0].code, "; ".join(e.message for e in new[:5]) + more)

    doc.edit(mutate, what)


def area_groups(model: Model, name: str) -> list:
    """The groups an area is listed in - taken before it is replaced by its pieces."""
    return [g for g in model.groups.values() if name in g.areas]


def regroup_areas(groups: list, old: str, new: Sequence[str]) -> None:
    """The pieces of a divided area take its place in its groups."""
    for g in groups:
        g.areas = [n for n in g.areas if n != old] + [n for n in new if n not in g.areas or n == old]


def _restory(model: Model) -> None:
    """Every object on the story of its present elevation (see ``Model.story_for``; each
    object stays in its tower).  This runs after every command that moves or copies
    objects, over the whole model: the story at an elevation is worked out once per level
    (and per tower), not once per object - 50 000 objects took 0.7 s per command."""
    tol = model.options.merge_tolerance
    stories, P = model.stories, model.points
    multi = model.multi_tower
    cache: dict = {}
    tower_of: dict = {}
    active = getattr(model, "active_tower", None)
    active = active if active in model.towers else None

    def tower(story):
        if story not in tower_of:
            tower_of[story] = model.tower_of_story(story) if story in stories else None
        return tower_of[story]

    def at(z, hint, xy):
        """story_at(z, tol, tower=hint, xy=xy).name: with a tower the answer depends on
        (z, tower) only; one tower: on z only."""
        if multi and hint is None and active is None:
            s = model.story_at(z, tol, tower=None, xy=xy() if callable(xy) else xy)  # (by plan position)
            return s.name if s else None
        key = (z, hint)
        if key not in cache:
            s = model.story_at(z, tol, tower=hint, xy=None)
            cache[key] = s.name if s else None
        return cache[key]

    for p in P.values():
        p.story = at(p.z, tower(p.story) if multi else None, (p.x, p.y)) or p.story
    for f in model.frames.values():
        pi, pj = P[f.point_i], P[f.point_j]
        hint = None
        if multi:
            hint = tower(f.story) if f.story in stories else model._tower_hint([pi, pj])
        f.story = at(pi.z if pi.z >= pj.z else pj.z, hint, ((pi.x + pj.x) / 2, (pi.y + pj.y) / 2)) or f.story
    for a in model.areas.values():
        pts = [P[n] for n in a.points]
        hint = None
        if multi:
            hint = tower(a.story) if a.story in stories else model._tower_hint(pts)
        a.story = at(max(q.z for q in pts), hint,
                     lambda pts=pts: (sum(q.x for q in pts) / len(pts), sum(q.y for q in pts) / len(pts))) or a.story


def _used_points(model: Model) -> set:
    """Joints something refers to: frames, shells, line springs, links."""
    used = set()
    for f in model.frames.values():
        used |= {f.point_i, f.point_j}
    for a in model.areas.values():
        used |= set(a.points)
    for s in getattr(model, "line_springs", {}).values():
        used |= {s.point_i, s.point_j}
    for lk in getattr(model, "links", {}).values():
        used |= {lk.point_i, lk.point_j}
    return used


def _unused_points(model: Model, candidates=None) -> List[str]:
    """Joints nothing uses and with nothing assigned (supports, springs - rotational too -,
    masses, loads, a diaphragm ...).  ``candidates``: only among these (a command tidies
    up the joints it made free, not joints the user put elsewhere)."""
    from ..model.point_ops import has_assignments
    used = _used_points(model)
    pool = model.points if candidates is None else {n: model.points[n] for n in candidates if n in model.points}
    return [n for n, p in pool.items() if n not in used and not has_assignments(p)]


# ------------------------------------------------------- copy / paste (Edit)
@dataclass
class Clipboard:
    """Geometry and properties of copied objects (ETABS Cut / Copy / Paste:
    objects come with their properties; Paste asks for the offset).  It keeps the
    units it was copied in and the definitions the objects use (sections,
    materials, load patterns, diaphragms), so it pastes into another model or
    after a change of units (function audit FA10)."""

    points: Dict[str, Point] = field(default_factory=dict)
    frames: List[Frame] = field(default_factory=list)
    areas: List[Area] = field(default_factory=list)
    panels: Dict[str, list] = field(default_factory=dict)  # area name -> its area-load panels
    units: object = None  # UnitSystem of the copied values
    definitions: Dict[str, dict] = field(default_factory=dict)  # table -> {name: definition}
    strips: list = field(default_factory=list)  # design strips (copies)
    free_panels: list = field(default_factory=list)  # drawn load panels (no area of their own)
    receiver_ends: Dict[str, tuple] = field(default_factory=dict)  # receiver frame -> (I, J) xyz

    @property
    def empty(self) -> bool:
        return not (self.points or self.frames or self.areas or self.strips or self.free_panels)

    def in_units(self, units) -> "Clipboard":
        """The same objects expressed in ``units``."""
        if self.units is None or units is None or self.units == units:
            return self
        from ..model.base import convert_dataclass
        src = self.units

        def cv(o):
            return convert_dataclass(o, src, units)
        out = Clipboard(points={k: cv(v) for k, v in self.points.items()}, frames=[cv(f) for f in self.frames],
                        areas=[cv(a) for a in self.areas], units=units,
                        strips=[ds.convert_units(src, units) for ds in self.strips])
        r = src.factor("length") / units.factor("length")
        for k, lst in self.panels.items():
            new = []
            for pl in lst:
                q = cv(pl)
                q.points = [tuple(v * r for v in pt) for pt in getattr(q, "points", [])]
                new.append(q)
            out.panels[k] = new
        out.free_panels = []
        for pl in self.free_panels:
            q = cv(pl)
            q.points = [tuple(v * r for v in pt) for pt in getattr(q, "points", [])]
            out.free_panels.append(q)
        out.receiver_ends = {k: tuple(tuple(v * r for v in e) for e in ends) for k, ends in self.receiver_ends.items()}
        out.definitions = {t: {n: cv(d) for n, d in table.items()} for t, table in self.definitions.items()}
        return out


DEFINITION_TABLES = ("materials", "frame_sections", "shell_sections", "load_patterns", "diaphragms",
                     # nonlinear definitions a copied member names (a plastic hinge pasted without
                     # its property: a model that no longer validates)
                     "hinge_properties", "frame_nonlinear", "fiber_sections", "nonlinear_materials",
                     # (2026-12-13, WF03) the bar sizes a copied member's bars name (their steel is
                     # in "materials"): pasted into another project without them the bars had no
                     # size or took the other project's - DB16 of 12 mm, SD40 of 235 MPa
                     "rebar_sizes", "beam_reinforcement", "column_reinforcement",
                     # (24 Dec 2026) the spring properties of joints, frames and shells, and their links
                     "point_spring_properties", "line_spring_properties", "area_spring_properties", "link_properties")
_MARK_TABLES = ("beam_reinforcement", "column_reinforcement")


def _mark_table(frame):
    return "column_reinforcement" if frame.type == "Column" else "beam_reinforcement"


def _definition_table(model, table):
    """Scheduled marks live under design. Member bars are stored on frames."""
    return getattr(model.design if table in _MARK_TABLES else model, table)


def _spring_refs(points, frames, areas):
    """(table, name) of the spring properties copied objects name."""
    for table, objs in (("point_spring_properties", points), ("line_spring_properties", frames),
                        ("area_spring_properties", areas)):
        for o in objs:
            if getattr(o, "spring_property", None):
                yield table, o.spring_property


def _spring_link_names(table: str, prop) -> List[str]:
    """The link properties a spring property names."""
    if table == "point_spring_properties":
        return [r.link for r in prop.links]
    return [prop.link] if getattr(prop, "link", None) else []


REBAR_MATERIAL_FIELDS = ("long_material", "tie_material")
REBAR_SIZE_FIELDS = ("size", "extra_size", "stirrup_size", "bar_size", "tie_size", "corner_top", "corner_bottom")


def rebar_refs(bars, rename: Optional[Callable[[str, str], str]] = None) -> List[Tuple[str, str]]:
    """[(table, name)] of the bar sizes ("rebar_sizes") and steels ("materials") the bars of a
    member name, through all their zones, layers and bars placed by hand; with ``rename``
    (table, name) -> name they are renamed in place."""
    import dataclasses as _dc
    out: List[Tuple[str, str]] = []

    def walk(o):
        if _dc.is_dataclass(o) and not isinstance(o, type):
            for f in _dc.fields(o):
                v = getattr(o, f.name)
                table = ("materials" if f.name in REBAR_MATERIAL_FIELDS else
                         "rebar_sizes" if f.name in REBAR_SIZE_FIELDS else None)
                if table and isinstance(v, str):
                    if v:
                        out.append((table, v))
                        if rename is not None:
                            setattr(o, f.name, rename(table, v))
                else:
                    walk(v)
        elif isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                walk(v)
    walk(bars)
    return out


def _segment_sections(sections: dict, roots: Iterable[str], existing=()) -> List[str]:
    """Resolve nonprismatic start/end sections, including shared descendants.

    Iterative DFS distinguishes a repeated section from a cycle. When adding
    definitions, stop at a destination section explicitly kept by the user.
    """
    stack = [(name, False) for name in roots]
    active, done, ordered = set(), set(), []
    while stack:
        name, leaving = stack.pop()
        if leaving:
            active.remove(name)
            done.add(name)
            continue
        if name in done or name in existing:
            continue
        if name in active:
            raise ModelError("CYCLIC_DEFINITION",
                             f"Nonprismatic frame section {name!r} refers back to itself through its segments.")
        active.add(name)
        ordered.append(name)
        stack.append((name, True))
        for i, row in enumerate(getattr(sections[name], "nonprismatic", None) or (), 1):
            for key in ("start", "end"):
                child = row.get(key) if isinstance(row, dict) else None
                if not isinstance(child, str) or not child.strip() or child not in sections:
                    raise ModelError("MISSING_DEFINITION",
                                     f"Frame section {name!r}, segment {i}: missing {key} section {child!r}.")
                stack.append((child, False))
    return ordered


def _definitions(model: Model, frames: Sequence[Frame], areas: Sequence[Area], points: Sequence[Point]) -> Dict[str, dict]:
    """Every definition the copied objects refer to."""
    out: Dict[str, dict] = {t: {} for t in DEFINITION_TABLES}

    def take(table: str, name):
        src = _definition_table(model, table)
        if name and name in src and name not in out[table]:
            out[table][name] = copy.deepcopy(src[name])
    for f in frames:
        take("frame_sections", f.section)
        sec = model.frame_sections.get(f.section)
        if sec is not None:
            take("materials", sec.material)
        for ld in f.loads:
            take("load_patterns", ld.pattern)
        for h in getattr(f, "hinges", None) or []:
            take("hinge_properties", h.property)
        take("frame_nonlinear", getattr(f, "nonlinear", None))
        for table, name in rebar_refs(getattr(f, "rebar", None)):
            take(table, name)
        if f.reinforcement:
            table = _mark_table(f)
            take(table, f.reinforcement)
            mark = out[table].get(f.reinforcement)
            if mark is None:
                raise ModelError("MISSING_DEFINITION", f"{f.name}: missing {CONFLICT_WORDS[table]} "
                                 f"{f.reinforcement!r}. Correct the source before copying.")
            for key, name in rebar_refs(mark):
                if name not in _definition_table(model, key):
                    raise ModelError("MISSING_DEFINITION", f"{mark.name}: missing {CONFLICT_WORDS[key]} "
                                     f"{name!r}. Correct the source before copying.")
                take(key, name)
            # Legacy beam sets can hold a zone per section: "end|B300".
            for zone in getattr(mark, "zones", {}):
                section = zone.partition("|")[2]
                if section:
                    take("frame_sections", section)
    for a in areas:
        take("shell_sections", a.section)
        sec = model.shell_sections.get(a.section) if a.section else None
        if sec is not None:
            take("materials", sec.material)
        take("diaphragms", a.diaphragm)
        for ld in a.loads:
            take("load_patterns", ld.pattern)
    for p in points:
        take("diaphragms", p.diaphragm)
        for ld in list(p.loads) + list(p.ground_displacements):
            take("load_patterns", ld.pattern)
    for table, name in _spring_refs(points, frames, areas):
        take(table, name)
    for table in ("point_spring_properties", "line_spring_properties", "area_spring_properties"):
        for prop in list(out[table].values()):
            for name in _spring_link_names(table, prop):
                take("link_properties", name)
    # what the nonlinear definitions name in turn: fiber sections, their materials and
    # elastic sections
    for h in list(out["hinge_properties"].values()):
        take("fiber_sections", getattr(h, "fiber_section", None))
        for mat in {f[3] for f in getattr(h, "fibers", None) or []}:
            take("materials" if mat in model.materials else "nonlinear_materials", mat)
    for nl in list(out["frame_nonlinear"].values()):
        take("fiber_sections", getattr(nl, "section", None))
    for fs in list(out["fiber_sections"].values()):
        for mat in (fs.core_material, fs.cover_material, fs.steel_material):
            take("nonlinear_materials", mat)
        take("frame_sections", fs.frame_section)
    for name in _segment_sections(model.frame_sections, out["frame_sections"]):
        take("frame_sections", name)
    for t in ("frame_sections", "shell_sections"):
        for d in list(out[t].values()):
            take("materials", getattr(d, "material", None))
            for g in getattr(d, "geometry", None) or []:
                if isinstance(g, dict):
                    take("materials", g.get("material"))
    for m in list(out["materials"].values()):  # a material's own stress-strain curve goes with it
        take("nonlinear_materials", getattr(m, "nonlinear", None))
    return out


def _require_copyable(model: Model):
    """An object clipboard cannot represent opaque source fields or lost imports."""
    keys = list(getattr(model, "unknown_data", {}) or {}) + list(getattr(model, "unknown_fields", []) or [])
    if keys:
        raise ModelError("UNKNOWN_DATA", "Copy blocked. This file contains data that cannot be carried to "
                         f"another model ({', '.join(keys[:5])}). Use a version that understands these fields.")
    if getattr(model, "import_issues", None):
        raise ModelError("IMPORT_INCOMPLETE", "Copy blocked. Review the import losses first. Correct the source "
                         "and import it again, or explicitly accept the missing items before copying.")


def copy_objects(model: Model, frames: Sequence[str], areas: Sequence[str], points: Sequence[str],
                 strips: Sequence[str] = (), panels: Sequence[str] = ()) -> Clipboard:
    """The selection on the clipboard: joints, frames, shells (with their area loads),
    drawn load panels, design strips and the definitions they use."""
    from ..model.area_panels import receiver_ends
    _require_copyable(model)
    clip = Clipboard(units=model.units)
    clip.strips = [copy.deepcopy(model.design_strips[n]) for n in strips if n in model.design_strips]
    clip.free_panels = [copy.deepcopy(model.panel_loads[n]) for n in panels
                        if n in model.panel_loads and not model.panel_loads[n].area]
    for n in _sel_points(model, frames, areas, points):
        clip.points[n] = copy.deepcopy(model.points[n])
    clip.frames = [copy.deepcopy(model.frames[n]) for n in frames if n in model.frames]
    clip.areas = [copy.deepcopy(model.areas[n]) for n in areas if n in model.areas]
    for a in clip.areas:
        clip.panels[a.name] = [copy.deepcopy(p) for p in model.panel_loads.values() if p.area == a.name]
    clip.definitions = _definitions(model, clip.frames, clip.areas, list(clip.points.values()))
    clip.receiver_ends = receiver_ends(model, [p for lst in clip.panels.values() for p in lst] + clip.free_panels)
    for lst in list(clip.panels.values()) + [clip.free_panels]:
        for pl in lst:
            for ld in getattr(pl, "loads", None) or []:
                pat = getattr(ld, "pattern", None)
                if pat and pat in model.load_patterns:
                    clip.definitions["load_patterns"].setdefault(pat, copy.deepcopy(model.load_patterns[pat]))
    return clip


def _missing_definitions(model: Model, clip: Clipboard) -> Tuple[Dict[str, List[str]], List[str]]:
    """(definitions the paste must add: table -> names, names that are needed but
    not in the clipboard either)."""
    add: Dict[str, List[str]] = {t: [] for t in DEFINITION_TABLES}
    lost: List[str] = []

    def need(table: str, name, what: str):
        if not name or name in _definition_table(model, table):
            return
        if name in clip.definitions.get(table, {}):
            if name not in add[table]:
                add[table].append(name)
        else:
            lost.append(f"{what} {name!r}")
    for f in clip.frames:
        if f.type not in ("Null", "Rigid"):
            need("frame_sections", f.section, "frame section")
    for a in clip.areas:
        need("shell_sections", a.section, "shell section")
    defs = clip.definitions
    for f in clip.frames:
        for h in getattr(f, "hinges", None) or []:
            need("hinge_properties", h.property, "hinge property")
        need("frame_nonlinear", getattr(f, "nonlinear", None), "frame nonlinear property")
        for table, name in rebar_refs(getattr(f, "rebar", None)):
            need(table, name, "rebar material" if table == "materials" else "bar size")
        if f.reinforcement:
            table = _mark_table(f)
            need(table, f.reinforcement, CONFLICT_WORDS[table])
    for table in _MARK_TABLES:
        for name in add[table]:
            mark = defs[table][name]
            for key, ref in rebar_refs(mark):
                need(key, ref, CONFLICT_WORDS[key])
            for zone in getattr(mark, "zones", {}):
                section = zone.partition("|")[2]
                if section in defs.get("frame_sections", {}):
                    need("frame_sections", section, "frame section")
    for n in add["hinge_properties"]:
        need("fiber_sections", getattr(defs["hinge_properties"][n], "fiber_section", None), "fiber section")
        for mat in sorted({f[3] for f in getattr(defs["hinge_properties"][n], "fibers", None) or []}):
            own = mat in defs.get("materials", {}) or mat not in defs.get("nonlinear_materials", {})
            need("materials" if own else "nonlinear_materials", mat, "material" if own else "nonlinear material")
    for n in add["frame_nonlinear"]:
        need("fiber_sections", getattr(defs["frame_nonlinear"][n], "section", None), "fiber section")
    for n in add["fiber_sections"]:
        fs = defs["fiber_sections"][n]
        for mat in (fs.core_material, fs.cover_material, fs.steel_material):
            need("nonlinear_materials", mat, "nonlinear material")
        if fs.frame_section:
            need("frame_sections", fs.frame_section, "frame section")
    add["frame_sections"] = _segment_sections(defs.get("frame_sections", {}), add["frame_sections"],
                                               existing=model.frame_sections)
    for t in ("frame_sections", "shell_sections"):
        for n in add[t]:
            section = clip.definitions[t][n]
            need("materials", getattr(section, "material", None), "material")
            for g in getattr(section, "geometry", None) or []:
                if isinstance(g, dict):
                    need("materials", g.get("material"), "component material")
    for n in add["materials"]:
        need("nonlinear_materials", getattr(defs["materials"][n], "nonlinear", None), "nonlinear material")
    pats = {ld.pattern for f in clip.frames for ld in f.loads} | {ld.pattern for a in clip.areas for ld in a.loads}
    pats |= {ld.pattern for p in clip.points.values() for ld in list(p.loads) + list(p.ground_displacements)}
    for lst in list(clip.panels.values()) + [clip.free_panels]:
        for pl in lst:
            pats |= {getattr(ld, "pattern", None) for ld in getattr(pl, "loads", None) or []}
    for pat in sorted(x for x in pats if x):
        need("load_patterns", pat, "load pattern")
    for table, name in _spring_refs(clip.points.values(), clip.frames, clip.areas):
        need(table, name, CONFLICT_WORDS[table])
    for table in ("point_spring_properties", "line_spring_properties", "area_spring_properties"):
        for n in add[table]:
            for name in _spring_link_names(table, defs[table][n]):
                need("link_properties", name, "link property")
    dias = {p.diaphragm for p in clip.points.values()} | {a.diaphragm for a in clip.areas}
    for d in sorted(x for x in dias if x):
        need("diaphragms", d, "diaphragm")
    return add, lost


def _same_definition(a, b, rel: float = 1e-9) -> bool:
    """Two definitions alike in value (numbers to a relative ``rel``: a clipboard
    converted to the model's units can differ in the last digits)."""
    import dataclasses as _dc

    def norm(v):
        if _dc.is_dataclass(v) and not isinstance(v, type):
            return {f.name: norm(getattr(v, f.name)) for f in _dc.fields(v)}
        if isinstance(v, dict):
            return {k: norm(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [norm(x) for x in v]
        return v

    def same(x, y):
        if isinstance(x, bool) or isinstance(y, bool):
            return x == y
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            return abs(float(x) - float(y)) <= rel * max(abs(float(x)), abs(float(y)), 1e-300)
        if isinstance(x, dict) and isinstance(y, dict):
            return x.keys() == y.keys() and all(same(x[k], y[k]) for k in x)
        if isinstance(x, list) and isinstance(y, list):
            return len(x) == len(y) and all(same(p, q) for p, q in zip(x, y))
        return x == y
    return same(norm(a), norm(b))


def definition_conflicts(model: Model, clip: Clipboard) -> List[Tuple[str, str]]:
    """(table, name) of the definitions the copied objects use that the model has under
    the same name but different in value (a section B 0.30 deep copied into a model
    whose B is 0.60 deep) - compared in the model's units."""
    clip = clip.in_units(model.units)
    # A section with an identical name and dimensions may still refer to a
    # different material. Propagate renames through the definition graph before
    # showing the choice. Only definitions, never the geometry, are duplicated.
    probe = Clipboard(definitions=clip.definitions)
    out = []
    while True:
        added = []
        for table in DEFINITION_TABLES:
            mine = _definition_table(model, table)
            for name, d in probe.definitions.get(table, {}).items():
                if name in mine and not _same_definition(mine[name], d):
                    added.append((table, name))
        if not added:
            return out
        out.extend(added)
        probe = renamed_clipboard(model, probe, added)


def renamed_clipboard(model: Model, clip: Clipboard, names: Sequence[Tuple[str, str]]) -> Clipboard:
    """A copy of ``clip`` in which the definitions ``names`` ((table, name)) get free
    names in ``model`` ("B (2)"), with every reference to them changed (frames, shells,
    section materials, loads of joints / frames / shells / panels, diaphragms)."""
    out = copy.deepcopy(clip)
    new: Dict[Tuple[str, str], str] = {}
    for table, name in names:
        k = 2
        taken = set(_definition_table(model, table)) | set(out.definitions.get(table, {}))
        while f"{name} ({k})" in taken:
            k += 1
        new[(table, name)] = f"{name} ({k})"

    def ren(table, name):
        return new.get((table, name), name)
    for (table, name), nn in new.items():
        d = out.definitions[table].pop(name)
        if hasattr(d, "name"):
            d.name = nn
        out.definitions[table][nn] = d
    for t in ("frame_sections", "shell_sections"):
        for d in out.definitions.get(t, {}).values():
            if getattr(d, "material", None):
                d.material = ren("materials", d.material)
            for g in getattr(d, "geometry", None) or []:
                if isinstance(g, dict) and g.get("material"):
                    g["material"] = ren("materials", g["material"])
    for section in out.definitions.get("frame_sections", {}).values():
        for row in section.nonprismatic or ():
            for key in ("start", "end"):
                row[key] = ren("frame_sections", row[key])
    for m in out.definitions.get("materials", {}).values():
        if getattr(m, "nonlinear", None):
            m.nonlinear = ren("nonlinear_materials", m.nonlinear)
    for h in out.definitions.get("hinge_properties", {}).values():
        if getattr(h, "fiber_section", None):
            h.fiber_section = ren("fiber_sections", h.fiber_section)
        for row in getattr(h, "fibers", None) or []:
            row[3] = ren("materials", ren("nonlinear_materials", row[3]))
    for nl in out.definitions.get("frame_nonlinear", {}).values():
        nl.section = ren("fiber_sections", nl.section)
    for fs in out.definitions.get("fiber_sections", {}).values():
        for attr in ("core_material", "cover_material", "steel_material"):
            if getattr(fs, attr):
                setattr(fs, attr, ren("nonlinear_materials", getattr(fs, attr)))
        if fs.frame_section:
            fs.frame_section = ren("frame_sections", fs.frame_section)
    for table in _MARK_TABLES:
        for mark in out.definitions.get(table, {}).values():
            rebar_refs(mark, ren)
            if table == "beam_reinforcement":
                from ..model.reinforcement import split_key, zone_key
                zones = {}
                for key, bars in mark.zones.items():
                    position, section = split_key(key)
                    key = zone_key(position, ren("frame_sections", section)) if section else key
                    if key in zones:
                        raise ModelError("DEFINITION_CONFLICT", f"{mark.name}: duplicate rebar zone {key!r}.")
                    zones[key] = bars
                mark.zones = zones
    for d in out.definitions.get("point_spring_properties", {}).values():
        for r in d.links:
            r.link = ren("link_properties", r.link)
    for table in ("line_spring_properties", "area_spring_properties"):
        for d in out.definitions.get(table, {}).values():
            if d.link:
                d.link = ren("link_properties", d.link)
    for table, objs in (("point_spring_properties", out.points.values()), ("line_spring_properties", out.frames),
                        ("area_spring_properties", out.areas)):
        for o in objs:
            if getattr(o, "spring_property", None):
                o.spring_property = ren(table, o.spring_property)
    for f in out.frames:
        f.section = ren("frame_sections", f.section)
        if f.reinforcement:
            f.reinforcement = ren(_mark_table(f), f.reinforcement)
        for ld in f.loads:
            ld.pattern = ren("load_patterns", ld.pattern)
        for h in getattr(f, "hinges", None) or []:
            h.property = ren("hinge_properties", h.property)
        if getattr(f, "nonlinear", None):
            f.nonlinear = ren("frame_nonlinear", f.nonlinear)
        rebar_refs(getattr(f, "rebar", None), ren)
    for a in out.areas:
        if a.section:
            a.section = ren("shell_sections", a.section)
        a.diaphragm = ren("diaphragms", a.diaphragm) if a.diaphragm else a.diaphragm
        for ld in a.loads:
            ld.pattern = ren("load_patterns", ld.pattern)
    for p in out.points.values():
        p.diaphragm = ren("diaphragms", p.diaphragm) if p.diaphragm else p.diaphragm
        for ld in list(p.loads) + list(p.ground_displacements):
            ld.pattern = ren("load_patterns", ld.pattern)
    for pl in [q for lst in out.panels.values() for q in lst] + out.free_panels:
        for c in pl.loads:
            c.pattern = ren("load_patterns", c.pattern)
    return out


CONFLICT_WORDS = {"materials": "material", "frame_sections": "frame section", "shell_sections": "shell section",
                  "load_patterns": "load pattern", "diaphragms": "diaphragm", "hinge_properties": "hinge property",
                  "frame_nonlinear": "frame nonlinear property", "fiber_sections": "fiber section",
                  "nonlinear_materials": "nonlinear material", "rebar_sizes": "bar size",
                  "beam_reinforcement": "beam rebar set", "column_reinforcement": "column rebar set",
                  "point_spring_properties": "point spring property", "line_spring_properties": "line spring property",
                  "area_spring_properties": "area spring property", "link_properties": "link property"}


def _resolve_paste(model: Model, clip: Clipboard, on_conflict):
    # Also validate an older/incomplete clipboard before any conflict renaming.
    sections = clip.definitions.get("frame_sections", {})
    _segment_sections(sections, sections)
    conflicts = definition_conflicts(model, clip)
    if conflicts and on_conflict not in ("existing", "rename"):
        raise ModelError("DEFINITION_CONFLICT", "Cannot paste: this model has " + ", ".join(
            f"{CONFLICT_WORDS[t]} {n!r}" for t, n in conflicts) + " under the same name but different - "
            "choose to use this model's definitions or to bring the copied ones under new names")
    if conflicts and on_conflict == "rename":
        clip = renamed_clipboard(model, clip, conflicts)
    add, lost = _missing_definitions(model, clip)
    if lost:
        raise ModelError("MISSING_DEFINITION", "Cannot paste: the copied objects use " + ", ".join(lost) +
                         ", which this model does not have. Define them first.")
    return clip, add, conflicts


def paste_objects(doc: Document, clip: Clipboard, dx: float, dy: float, dz: float,
                  on_conflict: Optional[str] = None) -> Selection:
    """Paste a clipboard at an offset; returns the new (frames, areas, points).

    Definitions the objects need that the model does not have (a section copied
    from another model) come with them and are reported; a joint that lands on an
    existing joint keeps that joint's own assignments (reported).  Nothing is
    skipped silently: when a definition is missing everywhere the paste stops
    before changing the model."""
    out: Selection = ([], [], [])
    paste_objects.last_strips = []
    out_panels: List[str] = []
    paste_objects.last_panels = out_panels
    if clip.empty:
        return out
    clip = clip.in_units(doc.model.units)
    strips_made: List[str] = []
    paste_objects.last_strips = strips_made

    def strips_too(model: Model):
        from .strip_commands import transform_strips
        names = []
        for ds in clip.strips:  # (into the model under a free name, moved, then the copy kept)
            tmp = copy.deepcopy(ds)
            k = len(names) + 1
            while f"_clip{k}" in model.design_strips:
                k += 1
            tmp.name = f"_clip{k}"
            model.design_strips[tmp.name] = tmp
            names.append(tmp.name)
        strips_made.extend(transform_strips(model, names, lambda p: p + np.array([dx, dy, dz]), copy=True,
                                            notes=notes))
        for n in names:
            model.design_strips.pop(n, None)

    if clip.strips and not (clip.points or clip.frames or clip.areas or clip.free_panels):
        notes: List[str] = []
        doc.edit_design(strips_too)
        for t in dict.fromkeys(notes):
            doc.note(t, "info")
        return out
    clip, add, conflicts = _resolve_paste(doc.model, clip, on_conflict)
    notes: List[str] = []

    def mutate(model: Model):
        for table in DEFINITION_TABLES:
            for n in add[table]:
                _definition_table(model, table)[n] = copy.deepcopy(clip.definitions[table][n])
        added = [f"{CONFLICT_WORDS.get(t, t)} {n}" for t in DEFINITION_TABLES for n in add[t]]
        if added:
            notes.append("Paste added the definitions the objects use: " + ", ".join(added))
        if conflicts and on_conflict == "existing":
            notes.append("Paste used this model's " + ", ".join(f"{CONFLICT_WORDS[t]} {n}" for t, n in conflicts) +
                         " (the copied ones of the same name were different)")
        new_pts: Dict[str, Point] = {}
        kept = []
        with model.point_index():  # (a scan of every joint per pasted joint is slow in a large model)
            for n, p in clip.points.items():
                existing = model.find_point(p.x + dx, p.y + dy, p.z + dz)
                q = existing or model.add_point(p.x + dx, p.y + dy, p.z + dz)
                if existing is None:
                    clone_assignments(p, q)
                elif has_assignments(p):
                    kept.append(q.name)
                new_pts[n] = q
                out[2].append(q.name)
        if kept:
            notes.append(f"{len(kept)} pasted joint(s) landed on existing joints ({', '.join(kept[:6])}"
                         f"{'...' if len(kept) > 6 else ''}): those joints keep their own supports, springs and loads")
        from ..model.area_panels import area_polygon, carry_panel
        fmap: Dict[str, str] = {}
        for f in clip.frames:
            g = model.add_frame(new_pts[f.point_i], new_pts[f.point_j], f.section, type=f.type, **_frame_kwargs(f))
            g.loads = copy.deepcopy(f.loads)
            out[0].append(g.name)
            fmap[f.name] = g.name
        shift = np.array([dx, dy, dz], float)

        def T(p):
            return np.asarray(p, float) + shift
        for a in clip.areas:
            b = model.add_area([new_pts[p] for p in a.points], a.section, type=a.type, **_area_kwargs(a))
            b.loads = copy.deepcopy(a.loads)
            for panel in clip.panels.get(a.name, []):
                q = model.add_area_panel(b.name, copy.deepcopy(panel.loads), distribution=panel.distribution,
                                         span_dir=panel.span_dir)
                q.receivers = None if panel.receivers is None else list(panel.receivers)
                q.label = panel.label
                q.points = list(panel.points)
                carry_panel(model, q, T, fmap, clip.receiver_ends, notes)
                q.points = area_polygon(model, b)
            out[1].append(b.name)
        for panel in clip.free_panels:  # drawn load panels (Cut / Copy keep them too)
            q = copy.deepcopy(panel)
            q.name = model._next_name("PL", model.panel_loads)
            q.points = [tuple(float(v) for v in T(np.array(c, float))) for c in panel.points]
            carry_panel(model, q, T, fmap, clip.receiver_ends, notes)
            model.panel_loads[q.name] = q
            out_panels.append(q.name)
        _restory_new(model, out)
        if clip.strips:
            strips_too(model)

    doc.edit(mutate)
    for t in notes:
        doc.note(t, "info")
    return out


def _restory_new(model: Model, sel: Selection) -> None:
    for n in sel[0]:
        f = model.frames[n]
        f.story = model.story_for(f, "frame") or f.story
    for n in sel[1]:
        a = model.areas[n]
        a.story = model.story_for(a, "area") or a.story


# ------------------------------------------------------------ replicate (Edit)
def _is_translation(T) -> bool:
    o = np.asarray(T(np.zeros(3)), float)
    return all(np.allclose(np.asarray(T(e), float) - o, e, atol=1e-9) for e in np.eye(3))


def replicate_transform(doc: Document, frames: Sequence[str], areas: Sequence[str], points: Sequence[str],
                        transforms: Sequence[Callable[[np.ndarray], np.ndarray]],
                        reverse_areas: bool = False, delete_original: bool = False,
                        extra: Optional[Callable[[Model], None]] = None,
                        strips: Sequence[str] = (), panels: Sequence[str] = ()) -> List[str]:
    """Copy the selection once per transform (xyz -> xyz).  Used by the Linear,
    Radial and Mirror tabs of *Edit > Replicate* and by Copy / Rotate / Mirror
    with the copy option.  New joints get every assignment of their original
    (supports, springs, masses, diaphragm, local axes, loads, ground
    displacements); a copy that lands on an existing joint leaves that joint as it
    is (reported).  ``extra`` runs inside the same undo step.  Design strips: copied
    too (strips only: a design edit - the analysis results stay).  ``panels``: drawn load
    panels (no area of their own) copied with them - each copy carries its load to the
    copies of its frames (a panel selected with its beams was left behind: half the load)."""
    created: List[str] = []
    frames, areas, points = list(frames), list(areas), list(points)
    strips = [n for n in strips if n in doc.model.design_strips]
    panels = [n for n in dict.fromkeys(panels) if n in doc.model.panel_loads and not doc.model.panel_loads[n].area]
    replicate_transform.last_fmaps = []  # per transform: original frame -> copy (``extra`` may use it)
    if not transforms or not (frames or areas or points or strips or panels):
        return created
    notes: List[str] = []
    from .strip_commands import transform_strips
    if strips and not (frames or areas or points or panels or extra):
        def strips_only(model: Model):
            for T in transforms:
                created.extend(transform_strips(model, strips, T, copy=True, notes=notes))
            if delete_original:
                for n in strips:
                    model.design_strips.pop(n, None)
        doc.edit_design(strips_only)
        for t in dict.fromkeys(notes):
            doc.note(t, "info")
        return created

    def mutate(model: Model):
        from ..model.area_panels import floor_side, receiver_ends, turn_floor_axes
        kept: List[str] = []
        turned = False  # a copy kept directional values as assigned (not a plan rotation / mirror)
        tilted: List[str] = []
        global_springs: List[str] = []
        sel_areas = set(areas)
        src_frames = receiver_ends(model, [p for p in model.panel_loads.values()
                                           if p.area in sel_areas or p.name in panels])
        # (the joints of the copies are looked up in a spatial index: a scan of every joint
        # per copied joint took seconds in a large model)
        with model.point_index():
            for T in transforms:
                cache: Dict[str, Point] = {}
                fmap: Dict[str, str] = {}  # original frame -> its copy (load panels: receivers)
                rigid = _is_translation(T)
                A = None if rigid else plan_map(T)  # rotation about Z / mirror in a vertical plane

                def moved(name: str) -> Point:
                    nonlocal turned
                    if name not in cache:
                        p = model.points[name]
                        x, y, z = (float(v) for v in T(np.array([p.x, p.y, p.z], float)))
                        existing = model.find_point(x, y, z)
                        q = existing or model.add_point(x, y, z)
                        if existing is None:
                            clone_assignments(p, q)
                            if A is not None:
                                if not turn_assignments(q, A):
                                    tilted.append(q.name)
                                if differs_in_plan(model, q.spring_property):
                                    global_springs.append(q.name)
                            elif not rigid and turns_directions(p):
                                turned = True
                        elif has_assignments(p) and existing.name != name:
                            kept.append(existing.name)
                        cache[name] = q
                    return cache[name]

                for n in points:
                    created.append(moved(n).name)
                for n in frames:
                    f = model.frames[n]
                    g = model.add_frame(moved(f.point_i), moved(f.point_j), f.section, type=f.type, **_frame_kwargs(f))
                    g.loads = copy.deepcopy(f.loads)
                    if A is not None:
                        pi, pj = model.points[g.point_i], model.points[g.point_j]
                        turn_frame(g, A, vertical=math.hypot(pi.x - pj.x, pi.y - pj.y) <= model.options.merge_tolerance)
                    created.append(g.name)
                    fmap[n] = g.name
                for n in areas:
                    a = model.areas[n]
                    pts = [moved(p) for p in a.points]
                    if reverse_areas:
                        pts = pts[::-1]
                    b = model.add_area(pts, a.section, type=a.type, **_area_kwargs(a))
                    b.loads = copy.deepcopy(a.loads)
                    if A is not None:
                        b.loads = turn_loads(b.loads, A, "area")
                        turn_floor_axes(model, b, floor_side(model, a.points), A)
                    copy_area_panels(model, n, b.name, T, fmap, src_frames, notes)
                    created.append(b.name)
                for n in panels:
                    created.append(copy_free_panel(model, n, T, fmap, src_frames, notes).name)
                replicate_transform.last_fmaps.append(dict(fmap))
                if strips:
                    created.extend(transform_strips(model, strips, T, copy=True, notes=notes))
        if tilted:
            notes.append(f"Joints {', '.join(tilted[:6])}: tilted local axes could not be turned with the copy - "
                         "their supports / springs are kept as assigned")
        if kept:
            notes.append(f"{len(set(kept))} copied joint(s) landed on existing joints ({', '.join(sorted(set(kept))[:6])}): "
                         "those joints keep their own supports, springs and loads")
        if turned:
            notes.append("These copies are turned out of the plan (an elevation rotation): their joint loads, "
                         "supports and springs are kept in the same global directions as the originals")
        if global_springs:
            notes.append(_not_turned(global_springs))
        if extra is not None:
            extra(model)
        if delete_original:
            _delete_originals(model, frames, areas, points, created)
            for n in strips:
                model.design_strips.pop(n, None)
            for n in panels:
                model.panel_loads.pop(n, None)
        _restory(model)

    doc.edit(mutate)
    for t in dict.fromkeys(notes):
        doc.note(t, "info")
    return created


def copy_free_panel(model: Model, name: str, T, fmap=None, src_frames=None, notes=None, story=None):
    """A copy of drawn load panel ``name`` moved by the transform ``T``: its loads, span and
    receivers go with it (the receivers: the copies of its frames, or the frames already
    where the copy lands - :func:`carry_panel`); on the story at its new level."""
    from ..model.area_panels import carry_panel
    p = model.panel_loads[name]
    q = copy.deepcopy(p)
    q.name = model._next_name("PL", model.panel_loads)
    q.points = [tuple(float(v) for v in T(np.array(c, float))) for c in p.points]
    carry_panel(model, q, T, fmap if fmap is not None else {}, src_frames, notes)
    if story is None and q.points:
        s = model.story_at(min(c[2] for c in q.points), model.options.merge_tolerance)
        story = s.name if s is not None else None
    q.story = story
    model.panel_loads[q.name] = q
    return q


def _delete_originals(model: Model, frames, areas, points, created) -> None:
    originals = set(_sel_points(model, frames, areas, points))
    for n in frames:
        model.frames.pop(n, None)
    for n in areas:
        model.areas.pop(n, None)
        for pn in [p.name for p in model.panel_loads.values() if p.area == n]:
            del model.panel_loads[pn]  # the original's area loads go with it
    keep = set(created)
    used = set()
    for f in model.frames.values():
        used |= {f.point_i, f.point_j}
    for a in model.areas.values():
        used |= set(a.points)
    for s in getattr(model, "line_springs", {}).values():
        used |= {s.point_i, s.point_j}
    for lk in getattr(model, "links", {}).values():
        used |= {lk.point_i, lk.point_j}
    explicit = set(points)
    for n in originals:
        if n in keep or n in used:
            continue
        # a joint the user selected goes (its copy has its assignments); a joint that only
        # ended a deleted member goes when nothing else is assigned to it
        if n in explicit or not has_assignments(model.points[n]):
            model.points.pop(n, None)
            for g in model.groups.values():
                if n in g.points:
                    g.points.remove(n)


def linear_transforms(dx: float, dy: float, dz: float, count: int):
    return [lambda p, k=k: p + np.array([dx, dy, dz]) * k for k in range(1, max(count, 0) + 1)]


def radial_transforms(cx: float, cy: float, angle_deg: float, count: int):
    """Rotation about a vertical axis through (cx, cy), ``count`` copies."""
    out = []
    for k in range(1, max(count, 0) + 1):
        a = math.radians(angle_deg * k)
        c, s = math.cos(a), math.sin(a)

        def T(p, c=c, s=s):
            x, y = p[0] - cx, p[1] - cy
            return np.array([cx + c * x - s * y, cy + s * x + c * y, p[2]])

        out.append(T)
    return out


def mirror_transform(axis: str, value: float):
    """Mirror about the vertical plane X = value (``axis`` "x") or Y = value ("y")."""
    k = 0 if axis.lower() == "x" else 1

    def T(p):
        q = p.copy()
        q[k] = 2 * value - p[k]
        return q

    return [T]


# ------------------------------------------------------------- extrude (Edit)
def extrude_points_to_frames(doc: Document, points: Sequence[str], dx: float, dy: float, dz: float,
                             count: int, section: str, frame_type: Optional[str] = None) -> List[str]:
    """*Edit > Extrude > Extrude Joints to Frames* (linear)."""
    created: List[str] = []
    points = list(points)
    if not points or count < 1:
        return created
    if section not in doc.model.frame_sections:
        raise ModelError("UNKNOWN_SECTION", f"Frame section {section!r} is not defined")

    def mutate(model: Model):
        for n in points:
            prev = model.points[n]
            for k in range(1, count + 1):
                nxt = model.add_point(prev.x + dx, prev.y + dy, prev.z + dz)
                created.append(model.add_frame(prev, nxt, section, type=frame_type).name)
                prev = nxt

    doc.edit(mutate)
    return created


def extrude_frames_to_shells(doc: Document, frames: Sequence[str], dx: float, dy: float, dz: float,
                             count: int, section: Optional[str], area_type: Optional[str] = None,
                             delete_frames: bool = False) -> List[str]:
    """*Edit > Extrude > Extrude Frames to Shells* (linear).  All or nothing: a
    frame parallel to the extrusion (it would give a shell of zero area) stops the
    command before anything is made (function audit FA14)."""
    created: List[str] = []
    frames = [n for n in frames if n in doc.model.frames]
    if not frames or count < 1:
        return created
    if section is not None and section not in doc.model.shell_sections:
        raise ModelError("UNKNOWN_SECTION", f"Shell section {section!r} is not defined")
    m = doc.model
    v = np.array([dx, dy, dz], float)
    if np.linalg.norm(v) <= max(m.options.merge_tolerance, 1e-12):
        raise ModelError("ZERO_EXTRUSION", "The extrusion vector is zero")
    bad = []
    for n in frames:
        f = m.frames[n]
        d = np.subtract(m.points[f.point_j].xyz, m.points[f.point_i].xyz)
        area = np.linalg.norm(np.cross(d, v))
        if area <= 1e-9 * max(np.linalg.norm(d) * np.linalg.norm(v), 1e-30):
            bad.append(n)
    if bad:
        raise ModelError("PARALLEL_EXTRUSION",
                         f"{', '.join(bad[:8])}{'...' if len(bad) > 8 else ''}: parallel to the extrusion direction, "
                         "the shell would have no area. Nothing was extruded; deselect them or change the direction.")

    def mutate(model: Model):
        for n in frames:
            f = model.frames[n]
            a, b = model.points[f.point_i], model.points[f.point_j]
            for k in range(1, count + 1):
                a2 = model.add_point(a.x + dx, a.y + dy, a.z + dz)
                b2 = model.add_point(b.x + dx, b.y + dy, b.z + dz)
                created.append(model.add_area([a, b, b2, a2], section, type=area_type).name)
                a, b = a2, b2
            if delete_frames:
                model.frames.pop(n)

    doc.edit(mutate)
    return created


# ---------------------------------------------------------- joints (Edit)
def beam_axis_moves(model: Model, frames: Sequence[str], distance: Optional[float] = None
                    ) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], List[str]]:
    """Shifts (global, model units) of the ends I and J of each beam for *Move Beams
    to Real Axis*: ``distance`` given - that distance square to the beam in plan, + to
    the left of I -> J seen from above; None - the beam's own insertion offsets: their
    horizontal part (cardinal point + joint offsets) and the vertical part of its joint
    offsets (a beam really higher / lower).  The vertical part of the cardinal point
    stays an offset: the line is the beam's top (8) at the slab, its axis half a depth
    below.  Also the reasons for the beams left out."""
    from ..mesh.geometry import frame_axes, frame_insertion_offsets
    moves: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    notes: List[str] = []
    tol = model.options.merge_tolerance
    for n in frames:
        f = model.frames.get(n)
        if f is None:
            continue
        if f.type != "Beam":
            notes.append(f"{n}: not a beam ({f.type}) - left as it is")
            continue
        a = np.array(model.points[f.point_i].xyz, float)
        b = np.array(model.points[f.point_j].xyz, float)
        if distance is None:
            oi, oj = frame_insertion_offsets(model, f)
            gi = np.array(f.joint_offset_i, float)
            gj = np.array(f.joint_offset_j, float)
            if getattr(f, "joint_offset_local", False):
                try:
                    ax = frame_axes(a, b, f.angle)
                except ValueError:
                    ax = np.eye(3)
                gi, gj = ax.T @ gi, ax.T @ gj
            si = np.array([oi[0], oi[1], gi[2]])
            sj = np.array([oj[0], oj[1], gj[2]])
            si[np.abs(si) <= tol] = 0.0
            sj[np.abs(sj) <= tol] = 0.0
        else:
            d = b - a
            d[2] = 0.0
            L = float(np.linalg.norm(d))
            if L <= tol:
                notes.append(f"{n}: vertical in plan - left as it is")
                continue
            left = np.array([-d[1], d[0], 0.0]) / L
            si = sj = left * float(distance)
        if max(np.linalg.norm(si), np.linalg.norm(sj)) <= tol:
            notes.append(f"{n}: no offset to move it by - it is already on its axis")
            continue
        moves[n] = (si, sj)
    return moves, notes


def offset_zone_issues(model: Model, frames: Sequence[str], assign: Optional[dict] = None,
                       in_analysis_only: bool = True) -> List[str]:
    """Beams whose insertion offsets, in the analysis, reach outside the rigid zone of
    their joints (with ``assign``: as they would be with those values):

    * sideways - an end of the axis outside the column at that joint (in plan); with
      no column there, any sideways offset of the axis;
    * up / down - the joint's level outside the beam's depth (the slab the joint stands
      for no longer touches the beam).

    There the offset way joins the beam by a rigid arm that does not exist in the real
    building; Move Beams to Real Axis puts the beam where it is (the same as drawing it
    there).  One line per beam end / beam."""
    from ..mesh.geometry import column_containing, frame_insertion_offsets
    tol = model.options.merge_tolerance
    out: List[str] = []
    for n in frames:
        f0 = model.frames.get(n)
        if f0 is None or f0.type != "Beam":
            continue
        f = copy.copy(f0)
        rec = _real_axis_record(model, f0)
        if rec is not None:  # a moved beam: judged from the joints it was drawn on
            if assign is not None and _same_insertion(model, f0, assign):
                continue  # (moved with these values already: nothing changes)
            f.point_i, f.point_j = rec["joints"]
            f.joint_offset_i, f.joint_offset_j = tuple(f0.real_axis_offset_i), tuple(f0.real_axis_offset_j)
            f.joint_offset_local = bool(rec.get("local", False))
        for k, v in (assign or {}).items():
            setattr(f, k, v)
        if in_analysis_only and not getattr(f, "offsets_in_analysis", True):
            continue  # drawn off the joints only: not in the analysis
        try:
            oi, oj = frame_insertion_offsets(model, f)
        except (ValueError, KeyError):
            continue
        sec = model.frame_sections.get(f.section)
        depth = float(getattr(sec, "t3", 0.0) or 0.0)
        for end, p, o in (("I", f.point_i, oi), ("J", f.point_j, oj)):
            h = np.array([o[0], o[1], 0.0])
            hn = float(np.linalg.norm(h))
            if hn <= tol:
                continue
            j = np.array(model.points[p].xyz, float)
            half_width = 0.5 * float(getattr(sec, "t2", 0.0) or 0.0)
            if column_containing(model, p, j + h, tol, grow=half_width) is not None:
                continue  # its axis in the column, or its body still overlapping it: it bears on the column
            cols = [c for c in model.frames.values() if c.type == "Column" and p in (c.point_i, c.point_j)]
            where = f"clear of column {cols[0].name}" if cols else "with no column there"
            out.append(f"{n} end {end}: its axis is {hn:.3f} sideways off joint {p}, {where}")
        vz = 0.5 * (oi[2] + oj[2])
        if abs(vz) > 0.5 * depth + tol:
            gap = abs(vz) - 0.5 * depth
            out.append(f"{n}: the beam is {gap:.3f} {'above' if vz > 0 else 'below'} its joints' level "
                       f"(outside its depth {depth:.3f})")
    return out


def _real_axis_record(model: Model, f) -> Optional[dict]:
    """The beam's Move-to-Real-Axis record while it still describes the beam: its ends are
    where the move put them and the joints it came from still exist."""
    rec = getattr(f, "real_axis", None)
    if not rec or [f.point_i, f.point_j] != list(rec.get("ends", ())):
        return None
    if any(p not in model.points for p in rec.get("joints", ())) or len(rec.get("joints", ())) != 2:
        return None
    return rec


def moved_beam_state(model: Model, name: str) -> Optional[dict]:
    """A beam moved by Move Beams to Real Axis, as it was assigned: {"joints": (I, J) it was
    on, "local", "offset_i", "offset_j"} - what the Insertion Point form shows for it (with
    the move ticked); None for a beam that was not moved (or was changed since)."""
    f = model.frames.get(name)
    rec = _real_axis_record(model, f) if f is not None else None
    if rec is None:
        return None
    if rec.get("moved_by"):  # moved by a distance (Edit > Move Beams to Real Axis): that move, global
        return {"joints": tuple(rec["joints"]), "local": False,
                "offset_i": tuple(rec["moved_by"][0]), "offset_j": tuple(rec["moved_by"][1])}
    return {"joints": tuple(rec["joints"]), "local": bool(rec.get("local", False)),
            "offset_i": tuple(f.real_axis_offset_i), "offset_j": tuple(f.real_axis_offset_j)}


def _restore_moved_beam(m: Model, f, notes: List[str]) -> bool:
    """Takes a Move Beams to Real Axis back: the beam on the joints it came from with the
    joint offsets it had, the rigid links / joints the move made removed, the beams whose
    ends followed it back on their joints."""
    rec = _real_axis_record(m, f)
    stale = getattr(f, "real_axis", None)
    f.real_axis = None
    if rec is None:
        if stale:
            notes.append(f"{f.name}: changed since it was moved - it stays where it is")
        return False
    f.point_i, f.point_j = rec["joints"]
    f.joint_offset_i, f.joint_offset_j = tuple(f.real_axis_offset_i), tuple(f.real_axis_offset_j)
    f.joint_offset_local = bool(rec.get("local", False))
    f.real_axis_offset_i = f.real_axis_offset_j = (0.0, 0.0, 0.0)
    for ln in rec.get("links", ()):
        g = m.frames.get(ln)
        if g is not None and g.type == "Rigid":
            del m.frames[ln]
    for gname, end, old, new in rec.get("followers", ()):
        g = m.frames.get(gname)
        if g is not None and old in m.points and getattr(g, "point_" + end) == new:
            setattr(g, "point_" + end, old)
    unused = set(_unused_points(m))
    for p in rec.get("points", ()):
        if p in unused:
            m.points.pop(p, None)
    return True


def _in_polygon(x: float, y: float, poly) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def _move_to_axis(m: Model, names: Sequence[str], distance: Optional[float], notes: List[str]):
    """The work of Move Beams to Real Axis in ``m`` (see move_beams_to_axis): returns
    (beams moved, rigid links made)."""
    from ..mesh.geometry import (column_containing, frame_axes, frame_insertion_offsets, member_through,
                                 point_on_segment)
    tol = m.options.merge_tolerance
    moves, nn = beam_axis_moves(m, names, distance)
    notes.extend(nn)
    made_links: List[str] = []
    if not moves:
        return [], made_links
    xyz = lambda p: np.array(m.points[p].xyz, float)
    records: Dict[str, dict] = {}
    made_points: set = set()

    def new_point(at, like, beam) -> str:
        before = len(m.points)
        q = m.add_point(float(at[0]), float(at[1]), float(at[2]))  # an existing joint there is used
        if len(m.points) > before:
            made_points.add(q.name)
        if q.name in made_points and q.name not in records[beam]["points"]:
            records[beam]["points"].append(q.name)  # (made here, perhaps for another beam: whoever is put back last removes it)
        p = m.points[like]
        if q.story is None:
            q.story = p.story
        if q.diaphragm is None and p.diaphragm is not None and abs(at[2] - p.z) <= tol:
            q.diaphragm = p.diaphragm  # (in the floor plane only)
        return q.name

    wanted: List[Tuple[str, str, str, bool]] = []  # (beam, joint left, new joint, inner): after all moves
    existing = set(m.points)  # (the ends this command makes are never "joints on the old line" of the next beam)
    for n, (si, sj) in moves.items():
        f = m.frames[n]
        pi, pj = f.point_i, f.point_j
        a, b = xyz(pi), xyz(pj)
        records[n] = rec = {"joints": [pi, pj], "ends": [pi, pj], "local": bool(getattr(f, "joint_offset_local", False)),
                            "links": [], "points": [], "followers": []}
        if distance is not None:  # moved by a distance, not by its offsets: the form shows that move
            rec["moved_by"] = [[float(x) for x in si], [float(x) for x in sj]]
        f.real_axis_offset_i, f.real_axis_offset_j = tuple(f.joint_offset_i), tuple(f.joint_offset_j)
        used = set()  # joints on the old line that other objects use
        for g in m.frames.values():
            if g.name != n:
                used.update((g.point_i, g.point_j))
        inner = []
        for p in m.points.values():
            if p.name in (pi, pj) or p.name not in used or p.name not in existing:
                continue
            t = point_on_segment(np.array(p.xyz, float), a, b, tol)
            if t is not None and 0.0 < t < 1.0:
                inner.append((p.name, t))
        ni, nj = new_point(a + si, pi, n), new_point(b + sj, pj, n)
        # the offsets it is moved by are now the move itself
        old_axes = frame_axes(a, b, f.angle)
        gi = np.array(f.joint_offset_i, float)
        gj = np.array(f.joint_offset_j, float)
        if rec["local"]:
            gi, gj = old_axes.T @ gi, old_axes.T @ gj
        if distance is None:
            gi, gj = gi - si, gj - sj
        f.point_i, f.point_j = ni, nj
        if rec["local"]:
            new_axes = frame_axes(xyz(ni), xyz(nj), f.angle)
            gi, gj = new_axes @ gi, new_axes @ gj
        clean = lambda v: tuple(0.0 if abs(x) < 1e-12 else float(x) for x in v)
        f.joint_offset_i, f.joint_offset_j = clean(gi), clean(gj)
        wanted.append((n, pi, ni, False))
        wanted.append((n, pj, nj, False))
        for pname, t in inner:
            s = (1.0 - t) * si + t * sj
            wanted.append((n, pname, new_point(xyz(pname) + s, pname, n), True))
        dz = 0.5 * (si[2] + sj[2])
        if abs(dz) > tol:
            notes.append(f"{n}: moved {abs(dz):.3f} {'up' if dz > 0 else 'down'} - out of the floor plane, "
                         f"the slab is not joined to it along its length")

    # ---- what each moved end is joined to: the model as it is after all the moves ----
    moved_names = set(moves)
    member = lambda g: g.type not in ("Rigid", "Null")

    def add_link(beam, p_from, p_to):
        if p_from == p_to:
            return
        if any(g.type == "Rigid" and {g.point_i, g.point_j} == {p_from, p_to} for g in m.frames.values()):
            return  # already linked
        name = m.add_frame(p_from, p_to, "None", type="Rigid").name
        made_links.append(name)
        records[beam]["links"].append(name)

    def on_column(J, C):  # a column with an end at J whose axis passes through C (partway)
        for c in m.frames.values():
            if c.type == "Column" and J in (c.point_i, c.point_j) and c.auto_mesh and c.mesh_at_intersections:
                if point_on_segment(C, xyz(c.point_i), xyz(c.point_j), tol) is not None:
                    return c.name
        return None

    def joined_at(N, beam):
        """What the joint N is joined to, other than ``beam``: members ending at or passing
        through it, rigid links, wall / floor corners."""
        q = xyz(N)
        out = []
        for g in m.frames.values():
            if g.name == beam or g.type == "Null":
                continue
            if N in (g.point_i, g.point_j):
                out.append(g.name)
            elif member(g) and g.auto_mesh and g.mesh_at_intersections and \
                    point_on_segment(q, xyz(g.point_i), xyz(g.point_j), tol) is not None:
                out.append(g.name)
        out += [a.name for a in m.areas.values() if N in a.points]
        return out

    def in_floor(N) -> Optional[str]:
        q = xyz(N)
        for a in m.areas.values():
            if a.type != "Floor":
                continue
            P = [m.points[p].xyz for p in a.points]
            if all(abs(p[2] - q[2]) <= tol for p in P) and _in_polygon(q[0], q[1], [(p[0], p[1]) for p in P]):
                return a.name
        return None

    def meet(line_a, line_b, seg_a, seg_b):
        """The point where the line through line_a, line_b meets the segment seg_a - seg_b
        (in plan, same level), with its parameters (t along the line, u along the segment)."""
        d, e = line_b - line_a, seg_b - seg_a
        den = d[0] * e[1] - d[1] * e[0]
        if abs(den) <= 1e-9 * max(np.linalg.norm(d) * np.linalg.norm(e), 1e-30) or abs(seg_a[2] - line_a[2]) > tol:
            return None
        w = seg_a - line_a
        t = (w[0] * e[1] - w[1] * e[0]) / den
        u = (w[0] * d[1] - w[1] * d[0]) / den
        return line_a + t * d, t, u

    def followers(beam, J):
        """Members that ended on the moved beam's old line at J (no column there): their
        end goes to where their line meets the beam's new axis - as drawn there."""
        f = m.frames[beam]
        a, b = xyz(f.point_i), xyz(f.point_j)
        if any(c.type == "Column" and J in (c.point_i, c.point_j) for c in m.frames.values()):
            return
        for g in list(m.frames.values()):
            if g.name == beam or not member(g) or g.name in moved_names or J not in (g.point_i, g.point_j):
                continue
            end = "i" if g.point_i == J else "j"
            far = g.point_j if end == "i" else g.point_i
            hit = meet(xyz(far), xyz(J), a, b)
            if hit is None:
                continue
            P, t, u = hit
            L = np.linalg.norm(b - a)
            if t <= 1e-6 or u < -tol / L or u > 1.0 + tol / L:
                continue  # behind its other end, or beside the beam
            N = new_point(P, J, beam)
            if N == far:
                continue
            setattr(g, "point_" + end, N)
            records[beam]["followers"].append([g.name, end, J, N])
            notes.append(f"{g.name}: its end moved from joint {J} to {N} on {beam}'s real axis (as drawn there)")

    def meet_support(beam, J, N):
        """A beam end outside the column, on nothing: where its new axis meets a member
        that frames into the joint it left (a skew girder), it ends there - trimmed or
        extended.  Returns that joint, or None."""
        f = m.frames[beam]
        end = "i" if f.point_i == N else "j"
        other = xyz(f.point_j if end == "i" else f.point_i)
        q, reach = xyz(N), float(np.linalg.norm(xyz(N) - xyz(J)))
        def candidates():
            for g in m.frames.values():  # members of the joint it left (ending at it or passing through it)
                if g.name != beam and member(g) and g.type != "Column" and g.name not in moved_names \
                        and g.auto_mesh and g.mesh_at_intersections and \
                        (J in (g.point_i, g.point_j)
                         or point_on_segment(xyz(J), xyz(g.point_i), xyz(g.point_j), tol) is not None):
                    yield g
            for g in m.frames.values():  # beams moved away from that same joint: a corner, they meet
                if g.name != beam and g.name in records and J in records[g.name]["joints"]:
                    yield g
        for g in candidates():
            hit = meet(other, q, xyz(g.point_i), xyz(g.point_j))
            if hit is None:
                continue
            P, t, u = hit
            Lg = max(float(np.linalg.norm(xyz(g.point_j) - xyz(g.point_i))), 1e-30)
            if t <= 0.5 or not (-tol / Lg <= u <= 1.0 + tol / Lg) or np.linalg.norm(P - q) > 3.0 * reach + tol:
                continue
            P_name = new_point(P, N, beam)
            setattr(f, "point_" + end, P_name)
            if N != P_name and N in records[beam]["points"] and N in _unused_points(m):
                m.points.pop(N, None)  # (the joint first made for that end)
                records[beam]["points"].remove(N)
            change = np.linalg.norm(P - other) - np.linalg.norm(q - other)
            notes.append(f"{beam}: end {'extended' if change > 0 else 'trimmed'} {abs(change):.3f} to frame into "
                         f"{g.name} at joint {P_name} - no rigid link")
            return P_name
        return None

    def free_end(beam, J, N, why):
        floor = in_floor(N)
        if floor:
            notes.append(f"{beam}: joint {N} is {why} - no rigid link (outside the rigid zone); there the beam "
                         f"rests on slab {floor} only. Draw the member that carries it there, if there is one")
        else:
            notes.append(f"{beam}: joint {N} is {why} - no rigid link (outside the rigid zone) and NOT SUPPORTED "
                         f"there: draw what carries the beam (a column, a beam or a wall), or the analysis has "
                         f"nothing to hold that end")

    for beam, J, N, inner in wanted:
        f = m.frames[beam]
        jx, q = xyz(J), xyz(N)
        sz = q[2] - jx[2]
        H = np.array([q[0], q[1], jx[2]])  # the new joint in plan, at the level of the joint left
        in_col = column_containing(m, J, H, tol) is not None
        if abs(sz) <= tol:  # ---- moved in the floor plane
            if in_col:
                add_link(beam, J, N)  # inside the column: its joint zone
                continue
            if inner:
                followers(beam, J)
                continue  # (the beam passes there; whatever crosses its new line joins it)
            if N not in (f.point_i, f.point_j):
                continue
            sup = joined_at(N, beam)
            if sup:
                notes.append(f"{beam}: frames into {sup[0]} at joint {N} (outside the column) - no rigid link")
                continue
            half_width = 0.5 * float(getattr(m.frame_sections.get(f.section), "t2", 0.0) or 0.0)
            col = column_containing(m, J, H, tol, grow=half_width)
            if col is not None:  # its axis is past the column's face, its body still on the column
                add_link(beam, J, N)
                notes.append(f"{beam}: at joint {N} its axis is past the face of column {col} but the beam still "
                             f"bears on it (its width overlaps the column) - a rigid link "
                             f"{np.linalg.norm(q - jx):.3f} long to the column's joint")
            elif meet_support(beam, J, N) is None:
                free_end(beam, J, N, "clear of the column and on no member")
            continue
        # ---- moved up / down as well: what is there at its own height
        C = jx + np.array([0.0, 0.0, sz])
        if in_col:
            col = on_column(J, C)
            if col is not None:  # the column goes on past it
                if np.linalg.norm(H - jx) <= tol:
                    notes.append(f"{beam}: frames into column {col} partway along it at joint {N} - no rigid link")
                else:
                    add_link(beam, new_point(C, J, beam), N)  # the column's joint zone at that height
                continue
            try:  # the column ends at the joint: the rigid zone reaches as far as the beam's own depth
                oi, oj = frame_insertion_offsets(m, f)
                cv = 0.5 * (oi[2] + oj[2])
            except (ValueError, KeyError):
                cv = 0.0
            depth = float(getattr(m.frame_sections.get(f.section), "t3", 0.0) or 0.0)
            if abs(sz + cv) <= 0.5 * depth + tol:
                add_link(beam, J, N)
                continue
        else:
            g = member_through(m, J, H, tol, exclude=moved_names)
            gd = float(getattr(m.frame_sections.get(m.frames[g].section), "t3", 0.0) or 0.0) if g else 0.0
            if g is not None and abs(sz) <= gd + tol:  # within the side beam's depth: cast into it
                add_link(beam, new_point(H, J, beam), N)
                notes.append(f"{beam}: joined to {g} {np.linalg.norm(H - jx):.3f} from joint {J} (outside the "
                             f"column) by a rigid link {abs(sz):.3f} {'up' if sz > 0 else 'down'}")
                continue
        if inner or N not in (f.point_i, f.point_j):
            continue
        sup = joined_at(N, beam)
        if sup:
            notes.append(f"{beam}: frames into {sup[0]} at joint {N} - no rigid link")
        else:
            free_end(beam, J, N, f"{abs(sz):.3f} {'above' if sz > 0 else 'below'} its joint, on no member")
    for n, rec in records.items():
        f = m.frames[n]
        rec["ends"] = [f.point_i, f.point_j]
        f.real_axis = rec
    return list(moves), made_links


def _same_insertion(m: Model, f, fields: dict) -> bool:
    """The values of the Insertion Point form are those the moved beam ``f`` was moved with."""
    rec = _real_axis_record(m, f)
    if rec is None:
        return False
    near = lambda a, b: all(abs(float(x) - float(y)) <= 1e-9 for x, y in zip(a, b))
    st = moved_beam_state(m, f.name)
    for k, v in fields.items():
        if k == "offsets_in_analysis":
            continue
        if k == "joint_offset_i":
            ok = near(v, st["offset_i"])
        elif k == "joint_offset_j":
            ok = near(v, st["offset_j"])
        elif k == "joint_offset_local":
            ok = bool(v) == bool(st["local"])
        else:
            ok = getattr(f, k, None) == v
        if not ok:
            return False
    return True


def set_insertion_point(doc: Document, frames: Sequence[str], fields: dict, move: bool = False):
    """*Assign > Frame > Insertion Point* in one undo step.  ``fields``: the cardinal point
    and joint offsets to assign.  ``move``: the beams are then moved by them to their real
    axis (see move_beams_to_axis).  A beam that was moved before is first put back on its
    joints - so un-ticking the move takes it back, and changed offsets move it afresh from
    where it was drawn; one moved with these same values is left as it is.
    Returns (beams moved, rigid links made, notes, beams put back)."""
    moved: List[str] = []
    links: List[str] = []
    notes: List[str] = []
    restored: List[str] = []

    model = doc.model
    if move and all(n not in model.frames or (
            _same_insertion(model, model.frames[n], fields)
            and fields.get("offsets_in_analysis", model.frames[n].offsets_in_analysis) == model.frames[n].offsets_in_analysis)
            for n in frames):
        return moved, links, notes, restored  # every beam is moved with these values already: nothing to do

    def mutate(m: Model):
        todo = []
        for n in frames:
            f = m.frames.get(n)
            if f is None:
                continue
            if getattr(f, "real_axis", None):
                if move and _same_insertion(m, f, fields):
                    if "offsets_in_analysis" in fields:
                        f.offsets_in_analysis = fields["offsets_in_analysis"]
                    continue  # moved with these values already
                shared = list((f.real_axis or {}).get("points", ()))
                if _restore_moved_beam(m, f, notes):
                    restored.append(n)
                    leftover.extend(shared)
            for k, v in fields.items():
                setattr(f, k, v)
            todo.append(n)
        unused = set(_unused_points(m)) if leftover else ()
        for p in leftover:  # joints the moves made, shared by beams put back together
            if p in unused:
                m.points.pop(p, None)
        if move and todo:
            mv, lk = _move_to_axis(m, todo, None, notes)
            moved.extend(mv)
            links.extend(lk)
        _restory(m)
    leftover: List[str] = []
    doc.edit(mutate)
    return moved, links, notes, restored


def move_beams_to_axis(doc: Document, frames: Sequence[str], distance: Optional[float] = None,
                       assign: Optional[dict] = None):
    """*Move Beams to Real Axis* (Assign > Frame > Insertion Point): each beam is moved to the line where
    it really is - in plan by ``distance`` (+ to the left of I -> J), or by its own insertion
    offsets (see beam_axis_moves: up / down too).  The beam keeps its section, loads
    (relative positions), releases, local axes and the vertical part of its cardinal point;
    the offsets it was moved by become zero.  The beam remembers where it came from
    (Frame.real_axis), so the move can be taken back (set_insertion_point).

    What each moved end is joined to is decided here, as the beam really is built - a
    rigid link ONLY inside the rigid zone of the joint it left:

    * inside the column at that joint (in plan) - a rigid link: the column's joint zone.
      Moved up / down too: joined to the column at its own height (on the column's axis
      it frames in, beside it a rigid link from the axis there); where the column ends
      at the joint, a rigid link as long as the joint's level is within the beam's depth;
    * outside the column - never a rigid link along the plan (it would stiffen what it
      lies on, or invent a support): on a member (the side beam, any beam or joint there)
      it frames into it; where its axis meets a skew member of the joint it left, it is
      trimmed / extended to it; otherwise the end is as drawn - resting on the slab it
      lies in, or not supported (a note says so: draw what carries it).  Moved down / up
      beside the joint within the side beam's depth: a joint on that beam and a short
      rigid link down / up (the two are cast together);
    * beams that ended on its old line (no column there) follow to its new axis.

    Floors are not changed: draw or reshape them to the real slab edge.  ``assign``: frame
    fields set first (the Insertion Point form).  Returns (beams moved, rigid links made,
    notes); one undo step."""
    if assign is not None:
        return set_insertion_point(doc, frames, assign, move=True)[:3]
    moves, notes = beam_axis_moves(doc.model, frames, distance)
    if not moves:
        return [], [], notes
    notes = []
    out: List = [[], []]

    def mutate(m: Model):
        out[0], out[1] = _move_to_axis(m, frames, distance, notes)
        _restory(m)
    doc.edit(mutate)
    return out[0], out[1], notes


def merge_joints(doc: Document, points: Sequence[str], tolerance: float) -> int:
    """*Edit > Merge Joints*: selected joints within ``tolerance`` of an earlier
    selected joint are merged into it.  Their assignments are combined (supports,
    springs and masses add, loads are kept) and every object that refers to them -
    frames, shells, line springs, links, groups, monitored joints - is re-pointed;
    frames that collapse to zero length are removed.  Two joints that cannot be
    combined (different diaphragms ...) stop the command before any change.
    Returns the number of joints merged."""
    names = sorted(set(points) & set(doc.model.points),
                   key=lambda n: (doc.model.points[n].z, doc.model.points[n].x, doc.model.points[n].y, n))
    if len(names) < 2:
        return 0
    target: Dict[str, str] = {}
    keep: List[str] = []
    m = doc.model
    for n in names:
        p = m.points[n]
        for k in keep:
            q = m.points[k]
            if abs(p.z - q.z) <= tolerance and math.dist((p.x, p.y, p.z), (q.x, q.y, q.z)) <= tolerance:
                target[n] = k
                break
        else:
            keep.append(n)
    if not target:
        return 0
    choices = resolve_merge(m, target)  # different values: the user chooses first (or nothing happens)

    def mutate(model: Model):
        removed = merge_points(model, target, choices)
        if removed["frames"] or removed["areas"]:
            doc.note(f"Merge Joints removed {len(removed['frames'])} frame(s) and {len(removed['areas'])} shell(s) "
                     "that collapsed", "info")

    doc.edit(mutate)
    return len(target)


def align_points(doc: Document, points: Sequence[str], axis: str, value: float) -> int:
    """*Edit > Align Joints/Frames/Edges*: joints to an X, Y or Z ordinate."""
    k = "xyz".index(axis.lower())
    names = [n for n in points if n in doc.model.points]
    if not names:
        return 0

    def mutate(model: Model):
        for n in names:
            setattr(model.points[n], "xyz"[k], float(value))
        _restory(model)

    doc.edit(mutate)
    return len(names)


# ---------------------------------------------------------- frames (Edit)
def reverse_frames(doc: Document, frames: Sequence[str]) -> int:
    """*Edit > Edit Frames > Reverse Frame Connectivity*: swap ends I and J.  The
    member stays the same physical member: loads keep their place (relative or
    absolute distances), end conditions, hinges and local axes follow
    (function audit FA08)."""
    names = [n for n in frames if n in doc.model.frames]

    def mutate(model: Model):
        for n in names:
            f = model.frames[n]
            L = math.dist(model.points[f.point_i].xyz, model.points[f.point_j].xyz)
            reverse_frame(f, L)
        refer_reversed(model, names)

    if names:
        doc.edit(mutate)
    return len(names)


def _collinear(a: np.ndarray, b: np.ndarray, c: np.ndarray, tol: float) -> bool:
    u, v = b - a, c - b
    n = np.linalg.norm(u) * np.linalg.norm(v)
    return n > 0 and np.linalg.norm(np.cross(u, v)) / n < 1e-6 and float(np.dot(u, v)) > 0


def _join_problem(model: Model, f: Frame, g: Frame, mid: str, f_at_mid: str, g_at_mid: str,
                  keep_mid: bool = False) -> Optional[str]:
    """Why f and g cannot become one member without losing something (None: they can).
    ``keep_mid``: the joint between them stays (other objects use it), so what is
    assigned to it stays too."""
    pm = model.points[mid]
    if not keep_mid and has_assignments(pm):
        return f"joint {mid} between them has supports, springs, mass or loads"
    for h, end in ((f, f_at_mid), (g, g_at_mid)):
        rel = h.releases_i if end == "i" else h.releases_j
        fx = (h.fixity_i_trans, h.fixity_i_rot) if end == "i" else (h.fixity_j_trans, h.fixity_j_rot)
        off = h.end_offset_i if end == "i" else h.end_offset_j
        jo = h.joint_offset_i if end == "i" else h.joint_offset_j
        if any(rel) or any(fx[0]) or any(fx[1]):
            return f"{h.name} has an end release at joint {mid}"
        if off or any(jo):
            return f"{h.name} has an end offset at joint {mid}"
    if any(ld.kind == "temperature" for h in (f, g) for ld in h.loads):
        return "temperature loads cannot be joined"
    if f.hinges or g.hinges:
        return "hinges are assigned (join them, then assign the hinges)"
    for k in ("cardinal_point", "modifiers", "mass_per_length", "rigid_factor", "auto_end_offsets", "pier",
              "spandrel", "tension_limit", "compression_limit", "foundation", "spring_property", "nonlinear", "joint_offset_local",
              "hinge_no_drop", "hinge_negative_stiffness"):
        if getattr(f, k) != getattr(g, k):
            return f"{f.name} and {g.name} have a different {k.replace('_', ' ')}"
    return None


def _column_through(model: Model, joint: str, skip=()) -> Optional[str]:
    """ "a column" when a column (or a rigid link) runs through ``joint`` without ending
    there (a column drawn through several stories), else None."""
    q = np.asarray(model.points[joint].xyz, float)
    tol = model.options.merge_tolerance
    names = {h.name for h in skip}
    for c in model.frames.values():
        if c.type not in ("Column", "Rigid") or c.name in names or joint in (c.point_i, c.point_j):
            continue
        a = np.asarray(model.points[c.point_i].xyz, float)
        b = np.asarray(model.points[c.point_j].xyz, float)
        d = b - a
        L2 = float(d @ d)
        if L2 <= 0:
            continue
        t = float((q - a) @ d) / L2
        if 0.0 < t < 1.0 and float(np.linalg.norm(a + t * d - q)) <= tol:
            return "a column" if c.type == "Column" else "a rigid link"
    return None


def join_frames(doc: Document, frames: Sequence[str]) -> List[str]:
    """*Edit > Edit Frames > Join Frames*: selected collinear frames with the same
    section that meet end to end are joined into one.  Every load of both frames is
    kept at its place along the joined member, the outer end conditions are kept;
    pairs that would lose something (a release or an end offset at the joint between
    them ...) are not joined and the reason is reported (function audit FA07).

    The joint between them is removed when nothing else uses it.  When a slab, a
    wall, another beam, a support or a load uses it, it stays: the joined member still
    gets an analysis node there (the frame is meshed at the joints on it), so the
    model is connected as before.  Not across a column or a rigid link (one of the
    selection too), and not two columns through a joint that beams, slabs or walls
    use: the automatic rigid end zones at the column ends would be lost and the results
    would change."""
    m = doc.model
    names = [n for n in frames if n in m.frames]
    if len(names) < 2:
        return []
    usage: Dict[str, int] = {}
    hard: Dict[str, str] = {}  # joint -> what makes it impossible to join through it
    stiff: Dict[str, set] = {}  # joint -> the columns / rigid links ending there (selected or not)
    for f in m.frames.values():
        for p in (f.point_i, f.point_j):
            usage[p] = usage.get(p, 0) + 1
            if f.type in ("Column", "Rigid"):
                stiff.setdefault(p, set()).add(f.name)
    for a in m.areas.values():
        for p in a.points:
            usage[p] = usage.get(p, 0) + 10
    for s in getattr(m, "line_springs", {}).values():
        for p in (s.point_i, s.point_j):
            usage[p] = usage.get(p, 0) + 10
    for lk in getattr(m, "links", {}).values():
        for p in (lk.point_i, lk.point_j):
            if p:
                usage[p] = usage.get(p, 0) + 10
                hard.setdefault(p, "a link")
    joined: List[str] = []
    problems: List[str] = []
    found = {"pairs": 0}

    def mutate(model: Model):
        pool = set(names)
        changed = True
        while changed:
            changed = False
            for n in sorted(pool):
                f = model.frames.get(n)
                if f is None:
                    continue
                for o in sorted(pool - {n}):
                    g = model.frames.get(o)
                    if g is None:
                        continue
                    if not ({f.point_i, f.point_j} & {g.point_i, g.point_j}):
                        continue
                    # (a, mid, b): the joined member runs a -> b; f_end / g_end: their end at mid
                    if f.point_j == g.point_i:
                        a, mid, b, fe, ge = f.point_i, f.point_j, g.point_j, "j", "i"
                    elif f.point_j == g.point_j:
                        a, mid, b, fe, ge = f.point_i, f.point_j, g.point_i, "j", "j"
                    elif f.point_i == g.point_j:
                        a, mid, b, fe, ge = g.point_i, f.point_i, f.point_j, "i", "j"
                    elif f.point_i == g.point_i:
                        a, mid, b, fe, ge = g.point_j, f.point_i, f.point_j, "i", "i"
                    else:
                        continue
                    P = lambda q: np.array(model.points[q].xyz, float)  # noqa: E731
                    if not _collinear(P(a), P(mid), P(b), model.options.merge_tolerance):
                        continue  # meeting at an angle (a corner): not a pair to join
                    found["pairs"] += 1
                    if g.section != f.section or g.type != f.type:
                        problems.append(f"{f.name} + {g.name}: different section or type")
                        continue
                    keep_mid = usage.get(mid, 0) != 2 or has_assignments(model.points[mid])
                    # another column / rigid link at the joint (one of the selection too: joined
                    # itself or not, the members framing into it take their rigid zones from it)
                    others = {x for x in stiff.get(mid, ()) if x not in (f.name, g.name) and x in model.frames}
                    on = hard.get(mid) or (("a rigid link" if all(model.frames[x].type == "Rigid" for x in others)
                                            else "a column") if others else None) or _column_through(model, mid, (f, g))
                    if on:
                        problems.append(f"{f.name} + {g.name}: joint {mid} between them is on {on} "
                                        "(joining would remove the rigid end zones there and change the results)")
                        continue
                    if f.type in ("Column", "Rigid") and usage.get(mid, 0) != 2:
                        # two columns through a floor joint: the beams and slabs there take their
                        # rigid end zones from the ends of the columns - one column through the
                        # joint has no end there (the periods changed by several per cent)
                        problems.append(f"{f.name} + {g.name}: joint {mid} between them is used by beams, slabs or "
                                        "walls (they take their rigid zones from the column ends there; joining "
                                        "would change the results)")
                        continue
                    if keep_mid and not all(h.auto_mesh and h.mesh_at_intersections for h in (f, g)):
                        problems.append(f"{f.name} + {g.name}: joint {mid} is used by other objects and the frames "
                                        "are not meshed at intersections (they would no longer connect there)")
                        continue
                    Lf = float(np.linalg.norm(P(f.point_j) - P(f.point_i)))
                    Lg = float(np.linalg.norm(P(g.point_j) - P(g.point_i)))
                    f_first = fe == "j"  # f is the a-side piece; f always runs the joined member's way
                    f_flip = False
                    g_flip = (ge == "j") if f_first else (ge == "i")  # g runs the other way
                    ang_g = -g.angle if g_flip else g.angle
                    if abs(ang_g - f.angle) > 1e-9:
                        problems.append(f"{f.name} + {g.name}: different local axis angles")
                        continue
                    why = _join_problem(model, f, g, mid, fe, ge, keep_mid)
                    if why:
                        problems.append(f"{f.name} + {g.name}: {why}")
                        continue
                    L = Lf + Lg
                    if f_first:
                        parts = [(f, Lf, 0.0, f_flip), (g, Lg, Lf, g_flip)]
                    else:
                        parts = [(g, Lg, 0.0, g_flip), (f, Lf, Lg, f_flip)]
                    loads = joined_loads(parts, L)
                    old_f = copy.deepcopy(f)
                    # outer end conditions: end a from the a-side piece, end b from the b-side piece
                    def end_of(h, at):  # (releases, fixity trans, fixity rot, offset, joint offset) of h at joint `at`
                        if h.point_i == at:
                            return (h.releases_i, h.fixity_i_trans, h.fixity_i_rot, h.end_offset_i, h.joint_offset_i)
                        return (h.releases_j, h.fixity_j_trans, h.fixity_j_rot, h.end_offset_j, h.joint_offset_j)
                    ea = end_of(old_f if f_first else g, a)
                    eb = end_of(g if f_first else old_f, b)
                    f.point_i, f.point_j = a, b
                    f.releases_i, f.fixity_i_trans, f.fixity_i_rot, f.end_offset_i, f.joint_offset_i = ea
                    f.releases_j, f.fixity_j_trans, f.fixity_j_rot, f.end_offset_j, f.joint_offset_j = eb
                    f.loads = loads
                    model.frames.pop(o)
                    if not keep_mid:
                        model.points.pop(mid, None)
                    for grp in model.groups.values():
                        if o in grp.frames:
                            grp.frames.remove(o)
                            if f.name not in grp.frames:
                                grp.frames.append(f.name)
                        if mid in grp.points and not keep_mid:
                            grp.points.remove(mid)
                    pool.discard(o)
                    joined.append(o)
                    changed = True
                    break
                if changed:
                    break

    doc.edit(mutate)
    # (a pair is tried from each of its frames: "B1 + B2" and "B2 + B1" are one refusal)
    seen, told = set(), []
    for p_ in problems:
        head, _sep, why = p_.partition(": ")
        key = (frozenset(head.split(" + ")), why)
        if key not in seen:
            seen.add(key)
            told.append(p_)
    if told:
        doc.note("Not joined: " + "; ".join(told), "warning")
    join_frames.last_problems = told
    join_frames.last_pairs = found["pairs"]
    return joined


# ---------------------------------------------------------- shells (Edit)
def divide_shells(doc: Document, areas: Sequence[str], n1: int, n2: int) -> List[str]:
    """*Edit > Edit Shells > Divide Shells* ("Divide quadrilaterals / triangles into"
    n1 x n2 objects).  Quadrilaterals only; other shapes are left unchanged."""
    created: List[str] = []
    names = [n for n in areas if n in doc.model.areas and len(doc.model.areas[n].points) == 4]
    if not names or n1 < 1 or n2 < 1 or (n1 == 1 and n2 == 1):
        return created

    def mutate(model: Model):
        for n in names:
            originals = [p for p in model.panel_loads.values() if p.area == n]  # before names get reused
            for p in originals:
                del model.panel_loads[p.name]
            groups, n0 = area_groups(model, n), len(created)
            a = model.areas.pop(n)
            c = [np.array(model.points[p].xyz, float) for p in a.points]
            grid = [[None] * (n2 + 1) for _ in range(n1 + 1)]
            for i in range(n1 + 1):
                for j in range(n2 + 1):
                    s, t = i / n1, j / n2
                    xyz = (1 - s) * (1 - t) * c[0] + s * (1 - t) * c[1] + s * t * c[2] + (1 - s) * t * c[3]
                    grid[i][j] = model.add_point(*xyz)
            for i in range(n1):
                for j in range(n2):
                    b = model.add_area([grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]], a.section,
                                       type=a.type, **_area_kwargs(a))
                    b.loads = copy.deepcopy(a.loads)
                    b.label, b.group = a.label, a.group
                    for p in originals:  # every piece gets the floor's area loads
                        q = model.add_area_panel(b.name, copy.deepcopy(p.loads), distribution=p.distribution,
                                                 span_dir=p.span_dir)
                        q.receivers, q.label = p.receivers, p.label
                    created.append(b.name)
            regroup_areas(groups, n, created[n0:])

    doc.edit(mutate)
    return created


def reverse_area_axis(doc: Document, areas: Sequence[str]) -> int:
    """*Edit > Edit Shells > Reverse Wall Local 3 Axis* (point order reversed)."""
    names = [n for n in areas if n in doc.model.areas]

    def mutate(model: Model):
        for n in names:
            a = model.areas[n]
            a.points = a.points[::-1]

    if names:
        doc.edit(mutate)
    return len(names)


# ------------------------------------------------------------- grids (Edit)
def _next_grid_name(model: Model, direction: str) -> str:
    used = {g.name for g in model.grid_lines}
    if direction == "X":
        for k in range(1, 10000):
            s, n = "", k
            while n:
                n, r = divmod(n - 1, 26)
                s = chr(65 + r) + s
            if s not in used:
                return s
    k = 1
    while str(k) in used:
        k += 1
    return str(k)


def add_grid_lines_at_points(doc: Document, points: Sequence[str]) -> int:
    """*Edit > Add Grid Lines at Selected Joints*: X and Y grid lines through
    the selected joints where none exists yet."""
    m = doc.model
    tol = max(m.options.merge_tolerance, 1e-9)
    pts = [m.points[n] for n in points if n in m.points]
    if not pts:
        return 0
    new: List[Tuple[str, float]] = []
    from ..model.grids import global_ordinate, is_plain
    plain = next((n for n, gs in m.grid_systems.items() if is_plain(gs)), None) or \
        (None if m.grid_systems else "G1")
    if plain is None:
        from ..model.base import ModelError
        raise ModelError("NO_CARTESIAN_GRID", "Add grid lines at joints needs a Cartesian grid system along the "
                                              "global axes (Define > Grid Systems)")
    o = m.grid_systems[plain].origin if plain in m.grid_systems else (0.0, 0.0)
    for p in pts:
        for d, v in (("X", p.x), ("Y", p.y)):
            if not any(g.direction == d and global_ordinate(m, g) is not None and abs(global_ordinate(m, g) - v) <= tol
                       for g in m.grid_lines) and \
                    not any(dd == d and abs(vv - v) <= tol for dd, vv in new):
                new.append((d, v))
    if not new:
        return 0

    def mutate(model: Model):
        system = plain
        if system not in model.grid_systems:
            from ..model.objects import GridSystem
            model.grid_systems[system] = GridSystem(name=system)
        for d, v in new:
            model.grid_lines.append(GridLine(system=system, name=_next_grid_name(model, d), direction=d,
                                             ordinate=v - (o[0] if d == "X" else o[1])))
        model.grid_lines.sort(key=lambda g: ("XYZG".find(g.direction[0]), g.ordinate))

    doc.edit(mutate)
    return len(new)


# ------------------------------------------------------------ labels (Edit)
LABEL_PREFIX = {"Beam": "B", "Column": "C", "Brace": "D", "Null": "N", "Rigid": "RL", "Floor": "F", "Wall": "W",
                "Ramp": "R", "Opening": "O"}
CORNERS = ("bottom-left", "top-left", "bottom-right", "top-right")


def _plan_key(rules, x: float, y: float, tol: float):
    """Sort key of a plan position under the label rules: rows (or columns) from the
    start corner."""
    sx = -1.0 if "right" in rules.corner else 1.0
    sy = -1.0 if "top" in rules.corner else 1.0

    def r(v):
        return round(v / tol)
    return (r(sy * y), r(sx * x)) if rules.order != "XY" else (r(sx * x), r(sy * y))


def relabel_plan(model: Model, rules=None) -> Dict[Tuple[str, str], str]:
    """The labels Auto Relabel All gives under ``rules`` (default: the model's):
    {(kind, name): label} for kind point / frame / area."""
    rules = rules or model.label_rules
    pts = model.points
    tol = max(model.options.merge_tolerance, 1e-6)
    pre = dict(DEFAULT_PREFIXES)
    pre.update({k: str(v) for k, v in (rules.prefixes or {}).items()})
    order_st = {st.name: k for k, st in enumerate(model.stories_bottom_up())}
    if model.multi_tower:  # the story number within its tower
        for t in model.tower_names():
            for k, st in enumerate(model.stories_of(t)):
                order_st[st.name] = k

    def tag(story):
        if rules.story_tag == "name" and story:
            return f"{story}{rules.story_sep}"
        if rules.story_tag == "number" and story in order_st:
            return f"{order_st[story]}{rules.story_sep}"
        return ""

    def num(n):
        v = int(rules.start) + n * int(rules.step)
        return str(v).zfill(int(rules.digits)) if rules.digits else str(v)

    items = []  # (story, type key, kind, name, plan key)
    if rules.frames:
        for f in model.frames.values():
            a, b = pts[f.point_i], pts[f.point_j]
            items.append((f.story, f.type if f.type in LABEL_PREFIX else "Beam", "frame", f.name,
                          _plan_key(rules, (a.x + b.x) / 2, (a.y + b.y) / 2, tol)))
    if rules.shells:
        for ar in model.areas.values():
            P = [pts[q] for q in ar.points]
            items.append((ar.story, ar.type if ar.type in LABEL_PREFIX else "Floor", "area", ar.name,
                          _plan_key(rules, sum(q.x for q in P) / len(P), sum(q.y for q in P) / len(P), tol)))
    if rules.joints:
        for p in pts.values():
            items.append((p.story, "Joint", "point", p.name, _plan_key(rules, p.x, p.y, tol)))
    stories = [None] + [st.name for st in model.stories_bottom_up()]
    rank = {s: k for k, s in enumerate(stories)}
    items.sort(key=lambda it: (rank.get(it[0], len(stories)), it[4], it[2], it[1]))
    counters: Dict[tuple, int] = {}
    out = {}
    for story, typ, kind, name, _ in items:
        # one count per prefix (B1, C1 ...) or one over the types; joints count on their own
        group = typ if rules.by_type else ("Joint" if kind == "point" else "all")
        key = (story if rules.per_story else None, group)
        n = counters.get(key, 0)
        counters[key] = n + 1
        out[(kind, name)] = f"{tag(story)}{pre.get(typ, '')}{num(n)}"
    return out


DEFAULT_PREFIXES = dict(LABEL_PREFIX, Joint="")


def auto_relabel(doc: Document, rules=None) -> int:
    """*Edit > Auto Relabel All*: labels from the label rules (Edit > Auto Relabel All
    form; default B1, B2 ... C1 ... F1 ... W1 ..., joints 1, 2, ... per story in rows
    from the bottom-left).  ``rules`` given: kept as the model's rules.  Labels are
    display names: the analysis does not use them, so the results and the lock stay
    (one undo step that keeps them too)."""
    import dataclasses as _dc
    rules = _dc.replace(rules, prefixes=dict(rules.prefixes)) if rules is not None else None
    if rules is not None and rules.corner not in CORNERS:
        raise ModelError("BAD_OPTION", f"Start corner {rules.corner!r}: use {', '.join(CORNERS)}")
    plan = relabel_plan(doc.model, rules)
    tables = {"point": "points", "frame": "frames", "area": "areas"}

    def mutate(model: Model):
        if rules is not None:
            model.label_rules = rules
        for (kind, name), lab in plan.items():
            getattr(model, tables[kind])[name].label = lab

    doc.edit_design(mutate, what="labels")
    return len(plan)


def label_new_objects(model: Model, before: Dict[str, set]) -> int:
    """After a command: the joints / frames / shells it made (names not in ``before``,
    {table: names}) get the next labels under the label rules - when the model uses
    labels for that kind (some object has one).  A copy whose label is used on its story
    already (a piece of a divided shell, a pasted floor on the same story) gets the next
    label too; a copy on another story keeps it (the same label on every story).
    Returns the number of labels given."""
    import re
    rules = model.label_rules
    pts = model.points
    tol = max(model.options.merge_tolerance, 1e-6)
    pre = dict(DEFAULT_PREFIXES)
    pre.update({k: str(v) for k, v in (rules.prefixes or {}).items()})
    order_st = {st.name: k for k, st in enumerate(model.stories_bottom_up())}
    if model.multi_tower:
        for t in model.tower_names():
            for k, st in enumerate(model.stories_of(t)):
                order_st[st.name] = k

    def tag(story):
        if rules.story_tag == "name" and story:
            return f"{story}{rules.story_sep}"
        if rules.story_tag == "number" and story in order_st:
            return f"{order_st[story]}{rules.story_sep}"
        return ""

    tail = re.compile(r"(\d+)$")
    given = 0
    for kind, table, on in (("frame", "frames", rules.frames), ("area", "areas", rules.shells),
                            ("point", "points", rules.joints)):
        objs = getattr(model, table)
        old = before.get(table)
        if old is None or not on:
            continue
        new = [n for n in objs if n not in old]
        if not new or not any(objs[n].label for n in objs if n in old):
            continue

        def typ(o):
            if kind == "point":
                return "Joint"
            t = getattr(o, "type", None)
            return t if t in LABEL_PREFIX else ("Beam" if kind == "frame" else "Floor")

        def group(o):
            return typ(o) if rules.by_type else ("Joint" if kind == "point" else "all")

        def where(o):
            if kind == "point":
                return o.x, o.y
            P = [pts[o.point_i], pts[o.point_j]] if kind == "frame" else [pts[q] for q in o.points]
            return sum(q.x for q in P) / len(P), sum(q.y for q in P) / len(P)

        used: Dict[Optional[str], set] = {}  # story -> labels there
        top: Dict[tuple, int] = {}  # (story or None, group) -> the highest number used
        newset = set(new)
        for n, o in objs.items():
            if n in newset or not o.label:
                continue
            used.setdefault(o.story, set()).add(o.label)
            m_ = tail.search(o.label)
            if m_:
                key = (o.story if rules.per_story else None, group(o))
                top[key] = max(top.get(key, int(rules.start) - int(rules.step)), int(m_.group(1)))
        order = sorted(new, key=lambda n: _plan_key(rules, *where(objs[n]), tol))
        for n in order:
            o = objs[n]
            here = used.setdefault(o.story, set())
            if o.label and o.label not in here:
                here.add(o.label)  # (a copy on another story keeps its label)
                continue
            key = (o.story if rules.per_story else None, group(o))
            k = top.get(key, int(rules.start) - int(rules.step)) + int(rules.step)
            while True:
                num = str(k).zfill(int(rules.digits)) if rules.digits else str(k)
                lab = f"{tag(o.story)}{pre.get(typ(o), '')}{num}"
                if lab not in here:
                    break
                k += int(rules.step) or 1
            top[key] = k
            o.label = lab
            here.add(lab)
            given += 1
    return given


def prefix_clashes(rules) -> List[Tuple[str, List[str]]]:
    """Object types that would share a label prefix under ``rules`` (one count per type:
    a beam B1 and a brace B1 on one story) - [(prefix, types)]."""
    if not rules.by_type:
        return []
    pre = dict(DEFAULT_PREFIXES)
    pre.update({k: str(v) for k, v in (rules.prefixes or {}).items()})
    frames = ("Beam", "Column", "Brace", "Null", "Rigid")
    shells = ("Floor", "Wall", "Ramp", "Opening")
    out = []
    for kinds in (frames, shells):
        seen: Dict[str, List[str]] = {}
        for t in kinds:
            seen.setdefault(pre.get(t, ""), []).append(t)
        out += [(p, ts) for p, ts in seen.items() if len(ts) > 1]
    return out


# ------------------------------------------------------- Edit > Change Labels
LABEL_KINDS = {"point": "points", "frame": "frames", "area": "areas", "strip": "design_strips"}


def _label_xy(model: Model, kind: str, o):
    """(z, y, x) of an object for the plan order of labels (bottom story first)."""
    if kind == "point":
        return (o.z, o.y, o.x)
    if kind == "frame":
        a, b = model.points[o.point_i], model.points[o.point_j]
        return (max(a.z, b.z), (a.y + b.y) / 2, (a.x + b.x) / 2)
    if kind == "area":
        P = [model.points[q] for q in o.points]
        return (max(p.z for p in P), sum(p.y for p in P) / len(P), sum(p.x for p in P) / len(P))
    P = o.points
    return (P[0][2], sum(p[1] for p in P) / len(P), sum(p[0] for p in P) / len(P))


def label_of(o) -> str:
    """The label shown for an object (its name when it has none)."""
    return o.label or o.name


def number_labels(model: Model, kind: str, names: Sequence[str], prefix: str = "", start: int = 1,
                  step: int = 1, suffix: str = "", order: str = "position", per_story: bool = True,
                  width: int = 0) -> List[Tuple[str, str]]:
    """New labels for the objects ``names`` of ``kind``: prefix + number + suffix, the
    numbers from ``start`` by ``step``, in plan order (Y then X, as Auto Relabel) or in
    the order of the present labels; ``per_story``: every story starts again at ``start``
    (a label may repeat on each story, ETABS); ``width``: zero-padded digits.
    Returns [(name, new label)]."""
    table = getattr(model, LABEL_KINDS[kind])
    objs = [table[n] for n in names if n in table]
    tol = max(model.options.merge_tolerance, 1e-9)

    def r(v):
        return round(v / tol) * tol

    if order == "position":
        objs.sort(key=lambda o: tuple(r(v) for v in _label_xy(model, kind, o)))
    else:
        import re
        objs.sort(key=lambda o: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", label_of(o))])
    out = []
    counters: Dict[Optional[str], int] = {}
    for o in objs:
        st = o.story if per_story else None
        k = counters.get(st, 0)
        counters[st] = k + 1
        n = int(start) + k * int(step)
        out.append((o.name, f"{prefix}{str(n).zfill(int(width)) if width else n}{suffix}"))
    return out


def label_clashes(model: Model, kind: str, new: Dict[str, str]) -> List[Tuple[str, str]]:
    """(label, story) that two objects of ``kind`` would share on one story (frames of
    another type, e.g. a beam and a column both "1", do count)."""
    table = getattr(model, LABEL_KINDS[kind])
    seen: Dict[Tuple[str, Optional[str]], str] = {}
    out = []
    for n, o in table.items():
        lab = new.get(n, label_of(o))
        key = (lab, o.story)
        if key in seen:
            out.append(key)
        else:
            seen[key] = n
    return sorted(set(out), key=lambda t: (str(t[1]), t[0]))


def change_labels(doc: Document, kind: str, labels: Dict[str, str]) -> int:
    """*Edit > Change Labels*: the objects get the labels ``{name: label}`` (an empty
    label: back to the name).  Labels are display names: the analysis results and the
    lock stay; one undo step."""
    if kind not in LABEL_KINDS:
        raise ModelError("BAD_OPTION", f"Unknown object kind {kind!r}")
    clean = {}
    for n, lab in labels.items():
        lab = (lab or "").strip()
        if any(c in lab for c in "\r\n\t"):
            raise ModelError("BAD_NAME", f"Label {lab!r}: no line breaks or tabs")
        clean[n] = lab or None
    table = getattr(doc.model, LABEL_KINDS[kind])
    todo = {n: lab for n, lab in clean.items() if n in table and table[n].label != lab}
    if not todo:
        return 0

    def mutate(model: Model):
        t = getattr(model, LABEL_KINDS[kind])
        for n, lab in todo.items():
            t[n].label = lab

    doc.edit_design(mutate, what="labels")
    return len(todo)


# ----------------------------------------------------------- assign helpers
# assignments that cannot be negative, and what they are called
_NOT_NEGATIVE = {"mass_per_length": "Additional mass", "mass_per_area": "Additional mass", "mass": "Additional mass",
                 "rotational_mass": "Additional mass", "max_mesh_size": "The mesh size",
                 "max_station_spacing": "The station spacing", "foundation": "The spring stiffness"}


def refuse_impossible(kind: str, values: dict) -> None:
    """ModelError for a value no object can have (a negative stiffness modifier or mass), before
    anything is changed - it came out as a failed analysis."""
    from ..model.properties import negative_modifiers
    for k, v in values.items():
        if k in ("modifiers", "lateral_modifiers"):
            bad = negative_modifiers(v)
            if bad:
                raise ModelError("NEGATIVE_MODIFIER", f"Modifiers cannot be negative: {', '.join(bad)}.")
        elif k in _NOT_NEGATIVE or (k, kind) == ("spring", "area"):
            nums = v if isinstance(v, (list, tuple)) else [v]
            if any(isinstance(x, (int, float)) and x < 0 for x in nums):
                raise ModelError("NEGATIVE_VALUE", f"{_NOT_NEGATIVE.get(k, 'The subgrade modulus')} cannot be negative.")
        elif k == "rigid_factor" and v is not None and not 0.0 <= float(v) <= 1.0:
            raise ModelError("RIGID_FACTOR", "The rigid-zone factor is between 0 and 1.")


def assign(doc: Document, kind: str, names: Sequence[str], **values) -> int:
    """Set attributes on selected objects (``kind``: point | frame | area)."""
    refuse_impossible(kind, values)
    table = {"point": "points", "frame": "frames", "area": "areas"}[kind]
    names = [n for n in names if n in getattr(doc.model, table)]
    if not names or not values:
        return 0

    def mutate(model: Model):
        objs = getattr(model, table)
        for n in names:
            for k, v in values.items():
                setattr(objs[n], k, copy.deepcopy(v))

    doc.edit(mutate)
    return len(names)


ASSIGN_FIELDS = {
    # (2026-12-13, WF04: local axes - springs and restraints are along them; foundation, hinges,
    # nonlinear behaviour, lateral modifiers)
    "point": ("restraints", "local_axes", "springs", "rotational_springs", "spring_property", "mass", "rotational_mass",
              "diaphragm", "panel_zone"),
    "frame": ("section", "angle", "releases_i", "releases_j", "fixity_i_trans", "fixity_i_rot", "fixity_j_trans",
              "fixity_j_rot", "end_offset_i", "end_offset_j", "rigid_factor", "auto_end_offsets", "cardinal_point",
              "display_cardinal", "joint_offset_i", "joint_offset_j", "joint_offset_local", "offsets_in_analysis", "modifiers", "mass_per_length",
              "tension_limit", "compression_limit", "auto_mesh", "mesh_segments", "mesh_at_intersections", "mesh_at_floor",
              "max_station_spacing", "min_stations", "pier", "spandrel", "reinforcement", "foundation", "spring_property", "nonlinear",
              "hinges", "hinge_no_drop", "hinge_negative_stiffness"),
    "area": ("section", "diaphragm", "angle", "modifiers", "lateral_modifiers", "mass_per_area", "auto_mesh",
             "mesh_type", "max_mesh_size", "fine_mesh", "mesh_divisions", "edge_releases", "spring", "spring_property", "pier",
             "spandrel", "wall_hinge", "wall_rebar"),
}
ASSIGN_TABLES = {"point": "points", "frame": "frames", "area": "areas"}


@dataclass
class AssignClipboard:
    """*Assign > Copy Assigns*: the assignments and the loads of one object.

    (2026-12-13, WF01) It carries the units they were copied in: what is pasted into a model of
    other units (the units changed in between, or another project) is put into those units by
    the model's own converter - every tagged quantity: forces, moments, line and area loads,
    springs, masses, offsets, temperatures.  Before, the numbers were pasted as they were:
    10 kN became 10 N."""

    kind: str
    values: dict
    loads: list
    units: object = None
    source: object = None  # the object copied (a copy), for the conversion of its tagged fields
    ground: list = field(default_factory=list)  # a joint's ground displacements (loads)
    # an area's load panels: where each receiver is on the area - ("edge", i) the frame along its
    # edge i, ("ends", xyz_i, xyz_j) another frame by its ends from the area's first corner
    receiver_places: list = field(default_factory=list)
    definitions: Dict[str, dict] = field(default_factory=dict)

    def package(self, loads=True) -> Clipboard:
        """Only references actually assigned, excluding geometry and detailed rebar."""
        item = copy.deepcopy(self.source)
        package = Clipboard(units=self.units, definitions=dict(self.definitions))
        if item is None:
            return package
        if not loads:
            package.definitions.pop("load_patterns", None)
            item.loads = []
        if self.kind == "point":
            if not loads:
                item.ground_displacements = []
            package.points[item.name] = item
        elif self.kind == "frame":
            item.rebar = None
            package.frames = [item]
        else:
            item.loads = []
            package.areas = [item]
            if loads:
                package.panels[item.name] = self.loads
        return package

    def in_units(self, dst) -> "AssignClipboard":
        """The clipboard in other units (itself when they are its own)."""
        src = self.units
        if src is None or dst is None or src == dst:
            return self
        from ..model.base import convert_dataclass
        obj = convert_dataclass(copy.deepcopy(self.source), src, dst)
        vals = {k: copy.deepcopy(getattr(obj, k)) for k in self.values}
        ratio = src.factor("length") / dst.factor("length")
        if self.kind == "area":
            loads = [convert_dataclass(copy.deepcopy(p), src, dst) for p in self.loads]
        else:
            loads = copy.deepcopy(obj.loads)
        places = [[None if q is None else (q if q[0] == "edge" else
                                           ("ends", tuple(v * ratio for v in q[1]), tuple(v * ratio for v in q[2])))
                   for q in row] for row in self.receiver_places]
        return AssignClipboard(self.kind, vals, loads, dst, obj,
                               copy.deepcopy(getattr(obj, "ground_displacements", [])), places,
                               Clipboard(units=src, definitions=self.definitions).in_units(dst).definitions)


def _receiver_place(model: Model, area, frame_name: str):
    """Where frame ``frame_name`` is on ``area``: ("edge", i) along its edge i, else ("ends", the
    two ends from the area's first corner); None when the frame is not in the model."""
    f = model.frames.get(frame_name)
    if f is None:
        return None
    n = len(area.points)
    for i in range(n):
        if {area.points[i], area.points[(i + 1) % n]} == {f.point_i, f.point_j}:
            return ("edge", i)
    o = model.points[area.points[0]].xyz
    rel = lambda p: tuple(a - b for a, b in zip(model.points[p].xyz, o))
    return ("ends", rel(f.point_i), rel(f.point_j))


def _receiver_at(model: Model, area, place) -> Optional[str]:
    """The frame of ``model`` at ``place`` of ``area`` (:func:`_receiver_place`), or None."""
    if place is None:
        return None
    if place[0] == "edge":
        n = len(area.points)
        if place[1] >= n:
            return None
        ends = {area.points[place[1]], area.points[(place[1] + 1) % n]}
        return next((f.name for f in model.frames.values() if {f.point_i, f.point_j} == ends), None)
    o = model.points[area.points[0]].xyz
    tol = max(model.options.merge_tolerance, 1e-9)
    want = [tuple(a + b for a, b in zip(o, d)) for d in place[1:]]
    near = lambda p, q: all(abs(a - b) <= tol for a, b in zip(model.points[p].xyz, q))
    for f in model.frames.values():
        if (near(f.point_i, want[0]) and near(f.point_j, want[1])) or \
                (near(f.point_i, want[1]) and near(f.point_j, want[0])):
            return f.name
    return None


def copy_assigns(model: Model, kind: str, name: str) -> AssignClipboard:
    """*Assign > Copy Assigns* from one object."""
    _require_copyable(model)
    obj = getattr(model, ASSIGN_TABLES[kind])[name]
    vals = {k: copy.deepcopy(getattr(obj, k)) for k in ASSIGN_FIELDS[kind] if hasattr(obj, k)}
    loads = copy.deepcopy(obj.loads)
    places = []
    if kind == "area":  # area loads are the panels made from the area
        loads = [copy.deepcopy(p) for p in model.panel_loads.values() if p.area == name]
        places = [[_receiver_place(model, obj, r) for r in (p.receivers or [])] for p in loads]
    clip = AssignClipboard(kind, vals, loads, model.units, copy.deepcopy(obj),
                           copy.deepcopy(getattr(obj, "ground_displacements", [])), places)
    pack = clip.package()
    clip.definitions = _definitions(model, pack.frames, pack.areas, list(pack.points.values()))
    if kind == "area":
        for panel in loads:
            for ld in panel.loads:
                if ld.pattern in model.load_patterns:
                    clip.definitions["load_patterns"][ld.pattern] = copy.deepcopy(model.load_patterns[ld.pattern])
    return clip


def paste_assigns(doc: Document, clip: AssignClipboard, names: Sequence[str], loads: bool = True,
                  notes: Optional[list] = None, *, on_conflict: Optional[str] = None) -> int:
    """*Assign > Paste Assigns* to selected objects of the same kind: the
    assignments and (with ``loads``) the loads in one undo step (function audit
    FA12).  In the units of the model (WF01); with the loads of a joint go its ground
    displacements (WF04); a load panel's receivers are the frames at the same places of the
    area pasted to (WF05) - where one is not there, every frame in the panel receives and
    ``notes`` says so."""
    table = ASSIGN_TABLES[clip.kind]
    names = [n for n in names if n in getattr(doc.model, table)]
    clip = clip.in_units(doc.model.units)
    vals = dict(clip.values)
    if not names or not (vals or loads):
        return 0
    if getattr(doc.model, "unknown_fields", None) or getattr(doc.model, "unknown_data", None):
        raise ModelError("UNKNOWN_DATA", "Paste Assigns blocked. Replacing assignments could erase "
                         "data this version cannot read. Use a version that understands these fields.")
    said = notes if notes is not None else []
    if clip.kind == "frame" and vals.get("reinforcement"):
        if clip.source is None or any(_mark_table(doc.model.frames[n]) != _mark_table(clip.source) for n in names):
            raise ModelError("REBAR_MARK_KIND", "Paste Assigns blocked. Beam and column reinforcement sets "
                             "are not interchangeable. Select members of the same kind as the source.")
    pack, add, conflicts = _resolve_paste(doc.model, clip.package(loads), on_conflict)
    copied_loads, ground = clip.loads, clip.ground
    if conflicts and on_conflict == "rename":
        obj = next(iter(pack.points.values())) if pack.points else (pack.frames or pack.areas)[0]
        vals = {k: getattr(obj, k) for k in clip.values}
        if loads:
            copied_loads = pack.panels[obj.name] if pack.areas else obj.loads
            if clip.kind == "point":
                ground = obj.ground_displacements

    def mutate(m: Model):
        for key in DEFINITION_TABLES:
            for name in add[key]:
                _definition_table(m, key)[name] = copy.deepcopy(pack.definitions[key][name])
        objs = getattr(m, table)
        for x in names:
            for k, v in vals.items():
                # Rebuilding identical objects changes snapshot identity and can
                # discard Redo. Preserve exact values, including very small loads.
                if not _same_definition(getattr(objs[x], k), v, rel=0.0):
                    setattr(objs[x], k, copy.deepcopy(v))
        if not loads:
            return
        if clip.kind == "area":
            for x in names:
                for pn in [p.name for p in m.panel_loads.values() if p.area == x]:  # paste replaces
                    del m.panel_loads[pn]
                for k_panel, panel in enumerate(copied_loads):
                    q = m.add_area_panel(x, copy.deepcopy(panel.loads), distribution=panel.distribution,
                                         span_dir=panel.span_dir)
                    if panel.receivers is None:
                        continue
                    places = clip.receiver_places[k_panel] if k_panel < len(clip.receiver_places) else []
                    got = [_receiver_at(m, objs[x], pl) for pl in places]
                    if len(got) == len(panel.receivers) and all(got):
                        q.receivers = got
                    else:  # (never the frames of the area copied from: they are not under this one)
                        q.receivers = None
                        said.append(f"{x}: the receiving frames of the load copied were not all found here - "
                                    f"every frame in the panel receives")
        else:
            for x in names:
                if not _same_definition(objs[x].loads, copied_loads, rel=0.0):
                    objs[x].loads = copy.deepcopy(copied_loads)
                if clip.kind == "point" and not _same_definition(objs[x].ground_displacements, ground, rel=0.0):
                    objs[x].ground_displacements = copy.deepcopy(ground)

    doc.edit(mutate)
    added = [f"{CONFLICT_WORDS[key]} {n}" for key in DEFINITION_TABLES for n in add[key]]
    if added:
        said.append("Added definitions: " + ", ".join(added))
    if add["load_patterns"]:
        said.append("New load patterns have no load case assigned automatically. Check the load cases before analysis.")
    if conflicts and on_conflict == "existing":
        said.append("Used the destination definitions for " + ", ".join(n for _, n in conflicts))
    return len(names)


def assign_to_group(doc: Document, group: str, frames: Sequence[str], areas: Sequence[str],
                    points: Sequence[str], replace: bool = False) -> int:
    """*Assign > Assign Objects to Group*.  A group is a name for a set of objects, nothing the
    analysis uses: the results and the lock stay."""
    if not group:
        raise ModelError("INVALID_NAME", "Group name is empty")

    def mutate(model: Model):
        g = model.groups.get(group)
        if g is None:
            g = model.groups[group] = Group(name=group)
        if replace:
            g.points, g.frames, g.areas = [], [], []
        for lst, names, table in ((g.frames, frames, model.frames), (g.areas, areas, model.areas),
                                  (g.points, points, model.points)):
            for n in names:
                if n in table and n not in lst:
                    lst.append(n)
        for n in frames:
            if n in model.frames:
                model.frames[n].group = group
        for n in areas:
            if n in model.areas:
                model.areas[n].group = group

    doc.edit_design(mutate, what="groups")
    return len(frames) + len(areas) + len(points)


def remove_from_group(doc: Document, group: str, frames: Sequence[str], areas: Sequence[str],
                      points: Sequence[str]) -> None:
    """Define > Group Definitions > Remove Selection."""
    gone_f, gone_a, gone_p = set(frames), set(areas), set(points)

    def mutate(model: Model):
        g = model.groups[group]
        g.frames = [n for n in g.frames if n not in gone_f]
        g.areas = [n for n in g.areas if n not in gone_a]
        g.points = [n for n in g.points if n not in gone_p]
        for table, names in ((model.frames, gone_f), (model.areas, gone_a)):
            for n in names:
                if n in table and table[n].group == group:
                    table[n].group = None

    doc.edit_design(mutate, what="groups")


def delete_group(doc: Document, group: str) -> None:
    """Define > Group Definitions > Delete: the group, not its objects."""
    def mutate(model: Model):
        model.groups.pop(group, None)
        for table in (model.frames, model.areas, model.panel_loads):
            for o in table.values():
                if o.group == group:
                    o.group = None

    doc.edit_design(mutate, what="groups")


def rename_group(doc: Document, old: str, new: str) -> None:
    from ..model.rename import rename
    doc.edit_design(lambda m: rename(m, "groups", old, new), what="groups")


# -------------------------------------------------------- select helpers
def objects_with_material(model: Model, material: str) -> Selection:
    fs = [f.name for f in model.frames.values()
          if f.section in model.frame_sections and model.frame_sections[f.section].material == material]
    ar = [a.name for a in model.areas.values()
          if a.section in model.shell_sections and model.shell_sections[a.section].material == material]
    return fs, ar, []


def objects_with_shell_section(model: Model, section: str) -> Selection:
    return [], [a.name for a in model.areas.values() if a.section == section], []


def objects_with_spring(model: Model, kind: str, name: str) -> Selection:
    """The joints / frames / shells of a point / line / area spring property."""
    from ..model.springs import users_of
    got = users_of(model, kind, name)
    return (got if kind == "frame" else [], got if kind == "area" else [], got if kind == "point" else [])


def objects_with_frame_section(model: Model, section: str) -> Selection:
    return [f.name for f in model.frames.values() if f.section == section], [], []


def objects_in_group(model: Model, group: str) -> Selection:
    g = model.groups.get(group)
    if g is None:
        return [], [], []
    fr = set(g.frames) | {f.name for f in model.frames.values() if f.group == group}
    ar = set(g.areas) | {a.name for a in model.areas.values() if a.group == group}
    return sorted(fr & set(model.frames)), sorted(ar & set(model.areas)), [p for p in g.points if p in model.points]


def objects_with_label(model: Model, kind: str, text: str) -> Selection:
    """Objects whose label (or unique name) equals one of the comma separated ``text``."""
    wanted = {t.strip() for t in text.replace(";", ",").split(",") if t.strip()}
    table = {"point": model.points, "frame": model.frames, "area": model.areas}[kind]
    names = [o.name for o in table.values() if (o.label or o.name) in wanted or o.name in wanted]
    return ((names, [], []) if kind == "frame" else ([], names, []) if kind == "area" else ([], [], names))


def objects_with_pier(model: Model, label: str, spandrel: bool = False) -> Selection:
    attr = "spandrel" if spandrel else "pier"
    return ([f.name for f in model.frames.values() if getattr(f, attr) == label],
            [a.name for a in model.areas.values() if getattr(a, attr) == label], [])


# ------------------------------------------------------------- measure
def measure(points: Sequence[XYZ], kind: str, units: Optional[Tuple[float, str]] = None) -> str:
    """Status text of *View > Measure* (Line / Area / Angle).  ``units``: (factor, label)
    of the lengths shown (Display Units of coordinates) - the text says its unit (a length
    of 3 in a model in m shown in mm read as 3 mm)."""
    k, u = units if units else (1.0, "")
    u2 = f" {u}²" if u else ""
    u1 = f" {u}" if u else ""
    # (from the first point: coordinates far from the origin - a survey grid - cancel out
    # in the area otherwise; 10 x 10 mm at 800 km read 128 mm²)
    P0 = np.array(points[0], float) if len(points) else np.zeros(3)
    P = [np.array(p, float) - P0 for p in points]
    if kind == "line" and len(P) >= 2:
        d = (P[1] - P[0]) * k
        return (f"Length = {np.linalg.norm(d):.4g}{u1}   (dX {d[0]:.4g}, dY {d[1]:.4g}, dZ {d[2]:.4g})")
    if kind == "angle" and len(P) >= 3:
        u_, v = P[0] - P[1], P[2] - P[1]
        nu, nv = np.linalg.norm(u_), np.linalg.norm(v)
        tiny = 1e-12 * max(1.0, *(float(np.linalg.norm(p)) for p in P))
        if nu <= tiny or nv <= tiny:
            return "Angle: not defined - a point is on the vertex (click the three points apart)"
        c = float(np.dot(u_, v) / (nu * nv))
        return f"Angle = {math.degrees(math.acos(max(-1.0, min(1.0, c)))):.4g} deg"
    if kind == "area" and len(P) >= 3:
        n = np.zeros(3)
        for i in range(len(P)):
            n += np.cross(P[i], P[(i + 1) % len(P)])
        per = sum(np.linalg.norm(P[(i + 1) % len(P)] - P[i]) for i in range(len(P)))
        text = f"Area = {np.linalg.norm(n) / 2 * k * k:.4g}{u2}   Perimeter = {per * k:.4g}{u1}"
        try:
            from ..mesh import polygon2d as pg
            A = np.array(P)
            nrm = n if np.linalg.norm(n) > 1e-12 * max(1.0, per) ** 2 else next(
                (c for c in (np.cross(A[i] - A[0], A[j] - A[0]) for i in range(1, len(A))
                             for j in range(i + 1, len(A))) if np.linalg.norm(c) > 1e-12 * max(1.0, per) ** 2), None)
            if nrm is None:
                raise ValueError("on one line")
            e3 = nrm / np.linalg.norm(nrm)
            e1 = next(A[i] - A[0] for i in range(1, len(A)) if np.linalg.norm(A[i] - A[0]) > 0)
            e1 = e1 - (e1 @ e3) * e3
            e1 /= np.linalg.norm(e1)
            Q = np.column_stack([A @ e1, A @ np.cross(e3, e1)])
            if pg.self_intersects(Q, 1e-9 * max(1.0, per)):
                text += "   (the outline crosses itself: the parts turning opposite ways cancel in the area)"
        except Exception:
            pass
        return text
    return ""
