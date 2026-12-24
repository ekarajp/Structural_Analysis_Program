"""Spring properties (Define > Spring Properties): named supports of joints, lines and areas.

* :class:`PointSpringProperty` - stiffness of a joint in the GLOBAL axes and / or grounded links;
* :class:`LineSpringProperty` - stiffness per length of a frame / null line, in its LOCAL axes;
* :class:`AreaSpringProperty` - stiffness per area of a floor / wall, in its LOCAL axes;
* :class:`SoilProfile` - the soil layers of a site (data; no spring is made from them).

A line / area property may take its behaviour from a link property (Link Properties) instead:
the link's values then belong to its reference length / area, and each joint takes the share of
its tributary length / area.

Signs of the one-way options: a movement toward the + local axis is tension (the object leaves
the support), toward the - local axis compression (it bears on it).
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .base import q, qlist

ONE_WAY = ("None", "Compression Only", "Tension Only")
ONE_WAY_TEXT = {"None": "None (linear)", "Compression Only": "Compression only", "Tension Only": "Tension only"}
AXIAL_DIRECTIONS = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")
SPRING_TABLES = {"point": "point_spring_properties", "frame": "line_spring_properties",
                 "area": "area_spring_properties"}
SPRING_WORDS = {"point": "point spring", "frame": "line spring", "area": "area spring"}


def one_way(value) -> str:
    """The one-way option a text names (any case; "Compression" = "Compression Only"), or as it is."""
    key = str(value or "None").strip().lower().replace("_", " ")
    for o in ONE_WAY:
        if key == o.lower() or key == o.split()[0].lower() or (o == "None" and key.startswith("none")):
            return o
    return str(value)


@dataclass
class SpringLink:
    """A single-joint (grounded) link of a point spring: link property ``link`` with its axis 1 along the
    global direction ``axis``; axis 2 as the program's lines (vertical axis 1: +X, else upward), turned by
    ``angle`` degrees about +1 (right-hand rule)."""

    link: str = ""
    axis: str = "+Z"
    angle: float = 0.0


@dataclass
class PointSpringProperty:
    name: str
    stiffness: Tuple[float, float, float] = qlist("translational_stiffness", lambda: (0.0, 0.0, 0.0))  # global X Y Z
    rotational: Tuple[float, float, float] = qlist("rotational_stiffness", lambda: (0.0, 0.0, 0.0))  # about X Y Z
    links: List[SpringLink] = field(default_factory=list)
    color: Optional[str] = None
    notes: str = ""


@dataclass
class LineSpringProperty:
    name: str
    stiffness: Tuple[float, float, float] = qlist("force_per_area", lambda: (0.0, 0.0, 0.0))  # local 1 2 3, per length
    rotational: float = q("force", 0.0)  # about local 1, per length (force x length / rad / length)
    nonlinear2: str = "None"  # ONE_WAY
    nonlinear3: str = "None"
    link: Optional[str] = None  # a link property in place of the values above
    color: Optional[str] = None
    notes: str = ""

    def __post_init__(self):
        self.nonlinear2, self.nonlinear3 = one_way(self.nonlinear2), one_way(self.nonlinear3)


@dataclass
class AreaSpringProperty:
    name: str
    stiffness: Tuple[float, float, float] = qlist("weight_per_volume", lambda: (0.0, 0.0, 0.0))  # local 1 2 3, per area
    nonlinear3: str = "None"
    link: Optional[str] = None
    color: Optional[str] = None
    notes: str = ""

    def __post_init__(self):
        self.nonlinear3 = one_way(self.nonlinear3)


@dataclass
class SoilLayer:
    """A soil layer from ``top`` (elevation of its top) down to the top of the next one.  None: not given."""

    name: str = "Layer1"
    top: float = q("length", 0.0)
    unit_weight: Optional[float] = q("weight_per_volume", None)
    shear_modulus: Optional[float] = q("stress", None)
    poisson: Optional[float] = None
    cohesion: Optional[float] = q("stress", None)
    friction_angle: Optional[float] = None  # degrees
    shear_wave_velocity: Optional[float] = q("velocity", None)
    color: Optional[str] = None


@dataclass
class SoilProfile:
    """Layers of soil, top first.  ``g_reduction``: G / Gmax at the strain of the design motion;
    ``damping_ratio``: hysteretic damping of the soil as a fraction (0.05 = 5 %)."""

    name: str
    layers: List[SoilLayer] = field(default_factory=list)
    g_reduction: float = 1.0
    damping_ratio: float = 0.05
    notes: str = ""


SPRING_TYPES = (SpringLink, PointSpringProperty, LineSpringProperty, AreaSpringProperty, SoilLayer, SoilProfile)


# ------------------------------------------------------------------ links: 6 x 6 matrices
def matrix_factor(units, i: int, j: int) -> float:
    """SI factor of term (i, j) of a link's 6 x 6 stiffness (U1 U2 U3 R1 R2 R3)."""
    rot = (i > 2) + (j > 2)
    return units.factor(("translational_stiffness", "force", "rotational_stiffness")[rot])


def convert_matrix(M, src, dst):
    if M is None:
        return None
    return [[float(M[i][j]) * matrix_factor(src, i, j) / matrix_factor(dst, i, j) for j in range(6)] for i in range(6)]


# ------------------------------------------------------------------ soil
def shear_modulus_from_velocity(layer: SoilLayer, units) -> Optional[float]:
    """Gmax = (unit weight / g) Vs^2 in the model's units; None without both."""
    if layer.unit_weight is None or layer.shear_wave_velocity is None:
        return None
    rho = layer.unit_weight * units.factor("weight_per_volume") / 9.80665
    vs = layer.shear_wave_velocity * units.factor("velocity")
    return rho * vs * vs / units.factor("stress")


def velocity_from_shear_modulus(layer: SoilLayer, units) -> Optional[float]:
    if not layer.unit_weight or layer.shear_modulus is None or layer.shear_modulus < 0:
        return None
    rho = layer.unit_weight * units.factor("weight_per_volume") / 9.80665
    return math.sqrt(layer.shear_modulus * units.factor("stress") / rho) / units.factor("velocity")


def soil_problems(p: SoilProfile, units) -> List[Tuple[str, str]]:
    """[(severity, text)] of a soil profile: values no soil has, layers out of order."""
    out: List[Tuple[str, str]] = []
    if not p.layers:
        out.append(("warning", "No soil layer"))
    for k, a in enumerate(p.layers):
        n = a.name or f"Layer {k + 1}"
        for v, what in ((a.top, "top"), (a.unit_weight, "unit weight"), (a.shear_modulus, "shear modulus"),
                        (a.cohesion, "cohesion"), (a.shear_wave_velocity, "shear wave velocity"),
                        (a.friction_angle, "friction angle"), (a.poisson, "Poisson's ratio")):
            if v is not None and not math.isfinite(v):
                out.append(("error", f"{n}: the {what} is not a number"))
            elif v is not None and v < 0 and what != "top":
                out.append(("error", f"{n}: the {what} is negative"))
        if a.unit_weight == 0:
            out.append(("error", f"{n}: the unit weight is 0"))
        if a.poisson is not None and a.poisson >= 0.5:
            out.append(("error", f"{n}: Poisson's ratio must be below 0.5"))
        if a.friction_angle is not None and a.friction_angle >= 90:
            out.append(("error", f"{n}: the friction angle must be below 90 deg"))
        if k and a.top >= p.layers[k - 1].top:
            out.append(("error", f"{n}: its top is not below the top of {p.layers[k - 1].name}"))
        g = shear_modulus_from_velocity(a, units)
        if g and a.shear_modulus and abs(a.shear_modulus - g) > 0.05 * g:
            out.append(("warning", f"{n}: G and Vs disagree - (unit weight / g) Vs² = {g:.4g} {units.shown('stress')}"))
    names = [a.name for a in p.layers]
    for n in sorted({n for n in names if names.count(n) > 1}):
        out.append(("warning", f"Layer name {n} is used more than once"))
    if not (math.isfinite(p.g_reduction) and 0 < p.g_reduction <= 1):
        out.append(("error", "The shear modulus reduction factor must be above 0, up to 1"))
    if not (math.isfinite(p.damping_ratio) and 0 <= p.damping_ratio < 1):
        out.append(("error", "The damping ratio is a fraction from 0 to below 1 (0.05 = 5 %)"))
    return out


# ------------------------------------------------------------------ checks of the properties
def _numbers(values) -> bool:
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)


def link_problems(prop) -> List[Tuple[str, str]]:
    """[(severity, text)] of a link property as a support."""
    import numpy as np
    from .nonlinear import LINK_DOF_TYPES
    out: List[Tuple[str, str]] = []
    seen = set()
    for d in prop.dofs:
        name = str(d.dof).upper()
        if name not in ("U1", "U2", "U3", "R1", "R2", "R3"):
            out.append(("error", f"unknown direction {d.dof!r}"))
            continue
        if name in seen:
            out.append(("error", f"{name} is given twice"))
        seen.add(name)
        if str(d.type) not in LINK_DOF_TYPES:
            out.append(("error", f"{name}: unknown type {d.type!r}"))
            continue
        vals = [d.k, d.c, d.yield_force, d.post_yield_ratio, d.exponent, d.open] + [v for pt in d.points for v in pt]
        if not _numbers(vals):
            out.append(("error", f"{name}: a value is not a finite number"))
            continue
        if d.type == "Fixed":
            continue
        if d.k < 0 or d.c < 0 or d.open < 0:
            out.append(("error", f"{name}: stiffness, damping and opening cannot be negative"))
        if d.type in ("Wen", "ElasticPP") and not (d.k > 0 and d.yield_force > 0):
            out.append(("error", f"{name}: {d.type} needs a stiffness and a yield force above 0"))
        if d.type == "Damper" and not (d.c > 0 and d.exponent > 0):
            out.append(("error", f"{name}: a damper needs a damping coefficient and an exponent above 0"))
        if d.type in ("Gap", "Hook") and d.k <= 0:
            out.append(("error", f"{name}: a {d.type.lower()} needs a stiffness above 0"))
        if d.type in ("MultiLinear", "MultiLinearElastic"):
            xs = [p[0] for p in d.points]
            if len([x for x in xs if x != 0]) < 1:
                out.append(("error", f"{name}: a multilinear curve needs points"))
            elif d.type == "MultiLinearElastic":
                if any(b <= a for a, b in zip(xs, xs[1:])):
                    out.append(("error", f"{name}: the deformations of the curve must increase"))
                elif len(xs) < 2 or min(xs) > 0 or max(xs) < 0:
                    out.append(("error", f"{name}: the curve must run from - to +, through 0"))
                elif abs(np.interp(0.0, xs, [p[1] for p in d.points])) > 1e-9 * max(abs(p[1]) for p in d.points):
                    out.append(("error", f"{name}: the force at deformation 0 must be 0"))
        elif d.type == "Linear" and d.k == 0 and d.c == 0 and prop.k_matrix is None:
            out.append(("info", f"{name}: active with K = 0 - free to move (Fixed holds it)"))
    if not prop.dofs:
        out.append(("error", "no direction is active"))
    linear = [i for i, n in enumerate(("U1", "U2", "U3", "R1", "R2", "R3"))
              if any(str(d.dof).upper() == n and d.type == "Linear" for d in prop.dofs)]
    for M, what in ((prop.k_matrix, "stiffness"), (prop.c_matrix, "damping")):
        if M is None:
            continue
        A = np.asarray(M, float)
        if A.shape != (6, 6) or not np.all(np.isfinite(A)):
            out.append(("error", f"the coupled {what} must be 6 x 6 finite numbers"))
            continue
        scale = float(np.abs(A).max()) or 1.0
        if np.abs(A - A.T).max() > 1e-9 * scale:
            out.append(("error", f"the coupled {what} is not symmetric"))
        off = [i for i in range(6) if i not in linear and (np.any(A[i]) or np.any(A[:, i]))]
        if off:
            out.append(("error", f"the coupled {what} has values for directions that are not active linear ones"))
        elif linear:
            S = A[np.ix_(linear, linear)]
            dg = np.sqrt(np.clip(np.diag(S), 0, None))
            dg = np.where(dg > 0, dg, 1.0)
            if np.linalg.eigvalsh(S / np.outer(dg, dg)).min() < -1e-9:
                out.append(("error", f"the coupled {what} is not positive (it would give energy): lower the terms off the "
                                     "diagonal"))
    if not (_numbers([prop.ref_length, prop.ref_area]) and prop.ref_length > 0 and prop.ref_area > 0):
        out.append(("error", "the reference length and area must be above 0"))
    if not _numbers([prop.mass, prop.weight]) or prop.mass < 0 or prop.weight < 0:
        out.append(("error", "mass and weight cannot be negative"))
    return out


def property_problems(kind: str, p, links: Dict[str, object]) -> List[Tuple[str, str]]:
    """[(severity, text)] of a point / frame (line) / area spring property."""
    out: List[Tuple[str, str]] = []
    vals = list(p.stiffness) + (list(p.rotational) if kind == "point" else [p.rotational] if kind == "frame" else [])
    if not _numbers(vals):
        return [("error", "a stiffness is not a finite number")]
    if any(v < 0 for v in vals):
        out.append(("error", "a stiffness is negative"))
    if kind == "point":
        rows = [(r.link, r.axis, float(r.angle) if _numbers([r.angle]) else math.nan) for r in p.links]
        for k, (link, axis, angle) in enumerate(rows):
            if link not in links:
                out.append(("error", f"link row {k + 1}: " + (f"link property {link!r} is not defined" if link
                                                              else "choose a link property")))
            if axis not in AXIAL_DIRECTIONS:
                out.append(("error", f"link row {k + 1}: unknown direction {axis!r}"))
            if not math.isfinite(angle):
                out.append(("error", f"link row {k + 1}: the angle is not a number"))
        same = sorted({r for r in rows if rows.count(r) > 1})
        for link, axis, angle in same:
            out.append(("warning", f"link {link}, {axis}, {angle:g} deg is there {rows.count((link, axis, angle))} times: "
                                   "all of them act"))
        if not any(vals) and not p.links:
            out.append(("warning", "every stiffness is 0: it supports nothing"))
        return out
    if p.link is not None:
        if p.link not in links:
            out.append(("error", f"link property {p.link!r} is not defined" if p.link else "choose a link property"))
        return out
    for axis, opt in ((2, getattr(p, "nonlinear2", None)), (3, p.nonlinear3)):
        if opt is None:
            continue
        if opt not in ONE_WAY:
            out.append(("error", f"local {axis}: unknown option {opt!r}"))
        elif opt != "None" and not p.stiffness[axis - 1]:
            out.append(("warning", f"local {axis}: {ONE_WAY_TEXT[opt].lower()}, but its stiffness is 0"))
    if not any(vals):
        out.append(("warning", "every stiffness is 0: it supports nothing"))
    return out


MOST_MADE = 100  # (more different values than this: a list nobody could use - the values stay on the objects)


def own_values(kind: str, o) -> Tuple[float, ...]:
    """The spring values an object holds itself: a joint's 3 + 3, a frame's 3, a shell's modulus; () when none."""
    v = (*o.springs, *o.rotational_springs) if kind == "point" else tuple(o.foundation) if kind == "frame" else (o.spring or 0.0,)
    return tuple(float(x) for x in v) if any(v) else ()


def clear_own_values(kind: str, o) -> None:
    if kind == "point":
        o.springs = o.rotational_springs = (0.0, 0.0, 0.0)
    elif kind == "frame":
        o.foundation = (0.0, 0.0, 0.0)
    else:
        o.spring = None


def own_values_to_properties(model) -> dict:
    """(24 Dec 2026, owner's choice: a spring is defined in Define > Spring Properties and only chosen in Assign.)  The values
    joints and shells of older files and imports hold themselves become point / area spring properties, one for all the
    objects with the same values; with a property already there, one with both.  The springs are the same ones, so the
    results are too.  What a property cannot say stays on the object: values along the turned axes of a joint, a modulus
    beside a link or a one-way spring - and line springs (in the frame's own stiffness, not at its joints).
    Returns {"point": {property: [objects]}, "area": {...}, "left": {"point": [...], "area": [...], "frame": [...]},
    "rows": [{"kind", "property" (None: left where it was), "was" (the property it had), "objects", "values" (as given, model
    units), "why" (left: the reason)}]}."""
    colors = ("#2ca02c", "#17a2b8", "#1f77b4", "#9467bd", "#7f7f7f", "#d9a400", "#e377c2", "#d62728")
    out: dict = {"point": {}, "area": {}, "left": {"point": [], "area": [], "frame": []}, "rows": []}

    def stays(kind, names, objs, why):
        same: Dict[tuple, List[str]] = {}
        for n in names:
            same.setdefault((objs[n].spring_property, own_values(kind, objs[n])), []).append(n)
        out["left"][kind] += names
        out["rows"] += [{"kind": kind, "property": None, "was": was, "objects": ns, "values": v, "why": why}
                        for (was, v), ns in same.items()]
    for kind, objs, prefix, cls in (("point", model.points, "PS", PointSpringProperty), ("area", model.areas, "AS", AreaSpringProperty)):
        table = getattr(model, SPRING_TABLES[kind])
        groups: Dict[tuple, List[str]] = {}
        for n, o in objs.items():
            v = own_values(kind, o)
            if not v:
                continue
            p = table.get(o.spring_property) if o.spring_property else None
            turned = kind == "point" and o.local_axes and any(o.local_axes) and \
                not (v[0] == v[1] == v[2] and v[3] == v[4] == v[5])
            why = ("Not a stiffness: negative or not a number" if not _numbers(v) or min(v) < 0 else
                   "Along the turned axes of the joint; a property acts in the global axes" if turned else
                   f"Its property {o.spring_property} is not defined" if o.spring_property and p is None else
                   "On an opening: not used" if kind == "area" and o.is_opening else
                   f"Beside {p.name}, a link or a one-way spring: both act" if kind == "area" and p is not None and (
                       p.link is not None or p.nonlinear3 != "None") else "")
            if why:
                stays(kind, [n], objs, why)
                continue
            groups.setdefault((o.spring_property or None, tuple(float(f"{x:.12g}") for x in v)), []).append(n)
        if len(groups) > MOST_MADE:
            stays(kind, [n for names in groups.values() for n in names], objs,
                  f"{len(groups)} different values, more than {MOST_MADE}")
            continue
        k = 0
        for (prop, _v), names in groups.items():
            k += 1
            while f"{prefix}{k}" in table:
                k += 1
            v = own_values(kind, objs[names[0]])
            old = table.get(prop) if prop else None
            new = copy.deepcopy(old) if old is not None else cls("", color=colors[(k - 1) % len(colors)])
            new.name = f"{prefix}{k}"
            if kind == "point":
                new.stiffness = tuple(a + b for a, b in zip(new.stiffness, v[:3]))
                new.rotational = tuple(a + b for a, b in zip(new.rotational, v[3:]))
            else:
                new.stiffness = (new.stiffness[0], new.stiffness[1], new.stiffness[2] + v[0])
            table[new.name] = new
            out["rows"].append({"kind": kind, "property": new.name, "was": prop, "objects": names, "values": v, "why": ""})
            for n in names:
                objs[n].spring_property = new.name
                clear_own_values(kind, objs[n])
            out[kind][new.name] = names
    stays("frame", [n for n, f in model.frames.items() if own_values("frame", f)], model.frames,
          "Along the whole frame, in its own stiffness; Line Springs act at its joints")
    return out


def users_of(model, kind: str, name: str) -> List[str]:
    """The objects a spring property is assigned to."""
    table = {"point": model.points, "frame": model.frames, "area": model.areas}[kind]
    return [n for n, o in table.items() if getattr(o, "spring_property", None) == name]


def held_by_springs(model) -> set:
    """The joints springs stand under: their own, those of their property, the ends of the frames and the corners of the
    shells that have line / area springs."""
    out = {n for n, p in model.points.items() if any(p.springs) or any(p.rotational_springs) or p.spring_property}
    for f in model.frames.values():
        if f.spring_property or any(f.foundation):
            out |= {f.point_i, f.point_j}
    for a in model.areas.values():
        if (a.spring_property or a.spring) and not a.is_opening:
            out |= set(a.points)
    return out


def spring_directions(model, name: str) -> Tuple[bool, ...]:
    """Global directions (UX ... RZ) a point spring property gives something in."""
    import numpy as np
    from ..mesh.supports import link_axes
    p = model.point_spring_properties[name]
    on = [bool(v) for v in (*p.stiffness, *p.rotational)]
    for r in p.links:
        lk = model.link_properties.get(r.link)
        if lk is None or r.axis not in AXIAL_DIRECTIONS:
            continue
        axes = np.asarray(link_axes(r.axis, r.angle))
        for d in lk.dofs:
            i = ("U1", "U2", "U3", "R1", "R2", "R3").index(str(d.dof).upper())
            for g in range(3):
                if abs(axes[i % 3][g]) > 1e-9:
                    on[g + (3 if i > 2 else 0)] = True
    return tuple(on)


def assignment_notes(model) -> List[Tuple[str, str, str, List[str]]]:
    """[(severity, table of the objects or "", text, objects)] for Check Model: what is defined and assigned but does not
    do what it seems to, and what the load cases do with it - before a run."""
    out: List[Tuple[str, str, str, List[str]]] = []
    some = lambda v: ", ".join(v[:6]) + (" ..." if len(v) > 6 else "")  # noqa: E731
    tables = {"point": "points", "frame": "frames", "area": "areas"}
    for kind, table in SPRING_TABLES.items():
        defined = getattr(model, table)
        for name, p in defined.items():
            for sev, text in property_problems(kind, p, model.link_properties):
                if sev == "warning":
                    users = users_of(model, kind, name)
                    out.append(("warning" if users else "info", tables[kind] if users else "",
                                f"{SPRING_WORDS[kind].capitalize()} {name}: {text}", users))
    for name, lk in model.link_properties.items():
        if link_users(model, name):
            out += [("info", "", f"Link property {name}: {t}", []) for s, t in link_problems(lk) if s == "info"]
    for name, p in model.soil_profiles.items():
        out += [("warning", "", f"Soil profile {name}: {t}", []) for _s, t in soil_problems(p, model.units)]
    both = [n for n, p in model.points.items() if p.spring_property and (any(p.springs) or any(p.rotational_springs))]
    if both:
        out.append(("info", "points", f"{len(both)} joint(s) have springs of their own and a spring property ({some(both)}): "
                    "both act", both))
    both = [n for n, f in model.frames.items() if f.spring_property and any(f.foundation)]
    if both:
        out.append(("info", "frames", f"{len(both)} frame(s) have line springs of their own and a property ({some(both)}): both "
                    "act", both))
    both = [n for n, a in model.areas.items() if a.spring_property and a.spring]
    if both:
        out.append(("info", "areas", f"{len(both)} shell(s) have an area spring of their own and a property ({some(both)}): "
                    "both act", both))
    idle: List[str] = []
    for n, p in model.points.items():
        on = [bool(v) for v in (*p.springs, *p.rotational_springs)]
        if p.spring_property in model.point_spring_properties:
            on = [a or b for a, b in zip(on, spring_directions(model, p.spring_property))]
        if any(a and b for a, b in zip(on, p.restraints)) and not (p.local_axes and any(p.local_axes)):
            idle.append(n)
    if idle:
        out.append(("info", "points", f"{len(idle)} joint(s) have a spring in a direction that is restrained ({some(idle)}): "
                    "the spring takes nothing there", idle))
    off = [n for n, a in model.areas.items() if a.is_opening and (a.spring_property or a.spring)]
    if off:
        out.append(("warning", "areas", f"Area springs on opening(s) {some(off)} are not used", off))
    up = []
    for kind, objs in (("frame", model.frames), ("area", model.areas)):
        for n, o in objs.items():
            if o.spring_property in getattr(model, SPRING_TABLES[kind]) and _holds_up_only(model, kind, o):
                up.append((kind, n))
    for kind in ("frame", "area"):
        names = [n for k, n in up if k == kind]
        if names:
            out.append(("warning", tables[kind], f"{len(names)} {'frame' if kind == 'frame' else 'shell'}(s) have one-way springs "
                        f"that hold against moving up only ({some(names)}): the ground under them does the opposite "
                        "(Compression Only). Correct for ties to the ground", names))
    out += [(sev, "", text, []) for sev, _c, text in case_limits(model) if sev == "info"]
    return out


def _holds_up_only(model, kind: str, o) -> bool:
    """A frame / shell whose spring across it holds one way: against moving up, near enough vertically."""
    import numpy as np
    from ..mesh.geometry import frame_axes, shell_axes
    p = getattr(model, SPRING_TABLES[kind])[o.spring_property]
    ways = {}
    if p.link is not None:
        lk = model.link_properties.get(p.link)
        for d in (lk.dofs if lk else ()):
            if d.type in ("Gap", "Hook") and str(d.dof).upper() in ("U1", "U2", "U3"):
                ways[int(str(d.dof)[1]) - 1] = -1 if d.type == "Gap" else 1
    else:
        for i in (1, 2):
            opt = getattr(p, f"nonlinear{i + 1}", "None")
            if opt != "None" and p.stiffness[i]:
                ways[i] = -1 if opt == "Compression Only" else 1
    if not ways:
        return False
    try:
        if kind == "frame":
            axes = frame_axes(np.array(model.points[o.point_i].xyz, float), np.array(model.points[o.point_j].xyz, float), o.angle)
        else:
            P = np.array([model.points[q].xyz for q in o.points], float)
            axes = shell_axes(P, o.angle)
            if o.type != "Wall" and axes[2][2] < 0:
                axes = shell_axes(P[::-1], o.angle)
    except (KeyError, ValueError):
        return False
    z = [s * float(axes[i][2]) for i, s in ways.items() if abs(axes[i][2]) > 0.7]
    return bool(z) and min(z) > 0


def link_users(model, name: str) -> List[str]:
    """What uses a link property: spring properties and links."""
    out = [f"point spring {p.name}" for p in model.point_spring_properties.values()
           if any(r.link == name for r in p.links)]
    out += [f"line spring {p.name}" for p in model.line_spring_properties.values() if p.link == name]
    out += [f"area spring {p.name}" for p in model.area_spring_properties.values() if p.link == name]
    return out + [f"link {lk.name}" for lk in model.links.values() if lk.property == name]


def differs_in_plan(model, name: Optional[str]) -> bool:
    """A point spring that is not alike in every direction of the plan: it acts in the global axes, so it does
    not turn with a joint that is rotated or mirrored."""
    p = model.point_spring_properties.get(name or "")
    if p is None:
        return False
    if p.stiffness[0] != p.stiffness[1] or p.rotational[0] != p.rotational[1]:
        return True
    for r in p.links:
        lk = model.link_properties.get(r.link)
        if r.axis[1:] != "Z":
            return True
        if lk is not None and (lk.k_matrix or lk.c_matrix or any(str(d.dof).upper() not in ("U1", "R1") for d in lk.dofs)):
            return True
    return False


def one_way_dofs(model, kind: str, p) -> bool:
    """The property has a direction that does not act both ways (or not in a straight line) without memory."""
    links = model.link_properties
    if kind == "point":
        names = [r.link for r in p.links]
    elif p.link is not None:
        names = [p.link]
    else:
        return any(opt != "None" and p.stiffness[a - 1] for a, opt in
                   ((2, getattr(p, "nonlinear2", "None")), (3, p.nonlinear3)))
    return any(d.type in ("Gap", "Hook", "MultiLinearElastic") for n in names if n in links for d in links[n].dofs)


def case_limits(model) -> List[Tuple[str, str, str]]:
    """[(severity, case, text)]: what the springs in use do not do in the load cases of the model."""
    from .loads import ModalCase, ResponseSpectrumCase
    links = model.link_properties
    one, memory, damped = set(), set(), set()
    for kind, table in SPRING_TABLES.items():
        objs = {"point": model.points, "frame": model.frames, "area": model.areas}[kind]
        for n in {o.spring_property for o in objs.values() if getattr(o, "spring_property", None)}:
            p = getattr(model, table).get(n)
            if p is None:
                continue
            if one_way_dofs(model, kind, p):
                one.add(n)
            for name in ([r.link for r in p.links] if kind == "point" else [p.link] if p.link else []):
                lk = links.get(name)
                if lk is None:
                    continue
                if any(d.type in ("Wen", "ElasticPP", "MultiLinear", "Damper") for d in lk.dofs):
                    memory.add(n)
                if lk.c_matrix is not None or any(d.type == "Linear" and d.c for d in lk.dofs):
                    damped.add(n)
    out: List[Tuple[str, str, str]] = []
    if not (one or memory or damped):
        return out

    def names(s):
        return ", ".join(sorted(s)[:4]) + (" ..." if len(s) > 4 else "")
    from .nonlinear import NonlinearStaticCase, TimeHistoryCase
    linear, modal = [], []
    for name, c in model.load_cases.items():
        method = str(getattr(c, "method", "")).lower().replace(" ", "").replace("-", "") if isinstance(c, TimeHistoryCase) else ""
        if method.startswith(("fna", "fast")):
            if one or memory:
                out.append(("error", name, f"FNA does not take one-way or yielding springs ({names(one | memory)}): use Direct "
                                           "Integration"))
            if damped:
                modal.append(name)
        elif method.startswith("modal") or isinstance(c, (ModalCase, ResponseSpectrumCase)):
            linear.append(name)
            modal.append(name)
        elif not (isinstance(c, NonlinearStaticCase) or (isinstance(c, TimeHistoryCase) and c.nonlinear)):
            linear.append(name)
    some = lambda v: ", ".join(v[:4]) + (" ..." if len(v) > 4 else "")  # noqa: E731
    if linear and (one or memory):
        out.append(("info", "", f"Springs {names(one | memory)} act both ways, elastic, in the linear cases ({some(linear)}): their "
                                "one-way or yielding law acts in Nonlinear Static and nonlinear Direct Integration cases"))
    if modal and (damped or any(d.type == "Damper" for n in links for d in links[n].dofs) and memory):
        out.append(("info", "", f"The damping of springs {names(damped | memory)} acts in Direct Integration time histories only, "
                                f"not in {some(modal)}"))
    return out


def validate_springs(model, err) -> None:
    """The errors of the spring and link properties and of what names them (Model.validate)."""
    links = model.link_properties
    for sev, case, text in case_limits(model):
        if sev == "error":
            err("SPRING_CASE", f"Case {case!r}: {text}", f"load_cases.{case}")
    for kind, table in SPRING_TABLES.items():
        for name, p in getattr(model, table).items():
            for sev, text in property_problems(kind, p, links):
                if sev == "error":
                    err("SPRING_PROPERTY", f"{SPRING_WORDS[kind].capitalize()} {name!r}: {text} "
                        "(Define > Spring Properties)", f"{table}.{name}")
    used = {r.link for p in model.point_spring_properties.values() for r in p.links}
    used |= {p.link for t in ("line_spring_properties", "area_spring_properties") for p in getattr(model, t).values()
             if p.link}
    for name in sorted(n for n in used if n in links):
        for sev, text in link_problems(links[name]):
            if sev == "error":
                err("LINK_PROPERTY", f"Link property {name!r}: {text}", f"link_properties.{name}")
    for kind, table, objs in (("point", "point_spring_properties", model.points),
                              ("frame", "line_spring_properties", model.frames),
                              ("area", "area_spring_properties", model.areas)):
        defined = getattr(model, table)
        for n, o in objs.items():
            sp = getattr(o, "spring_property", None)
            if sp and sp not in defined:
                word = {"point": "Point", "frame": "Frame", "area": "Area"}[kind]
                err("UNKNOWN_SPRING_PROPERTY", f"{word} {n!r}: {SPRING_WORDS[kind]} {sp!r} is not defined",
                    f"{ {'point': 'points', 'frame': 'frames', 'area': 'areas'}[kind]}.{n}")


__all__ = ["ONE_WAY", "ONE_WAY_TEXT", "AXIAL_DIRECTIONS", "SPRING_TABLES", "SPRING_WORDS", "SPRING_TYPES", "SpringLink",
           "PointSpringProperty", "LineSpringProperty", "AreaSpringProperty", "SoilLayer", "SoilProfile",
           "shear_modulus_from_velocity", "velocity_from_shear_modulus", "soil_problems", "link_problems",
           "property_problems", "differs_in_plan", "users_of", "link_users", "one_way_dofs", "case_limits",
           "validate_springs", "convert_matrix", "held_by_springs", "assignment_notes", "own_values",
           "clear_own_values", "own_values_to_properties",
           "matrix_factor", "one_way"]
