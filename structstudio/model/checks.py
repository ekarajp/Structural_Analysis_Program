"""Model check (Analyze > Check Model): geometry problems the analysis would not
stop on but that change the results - members drawn twice, overlapping
members, joints that should be one, shells or frames with no size.

:func:`geometry_issues` checks the whole model; :func:`duplicates_of` checks
only the given frames / areas (fast: used after every drawing / copy / move).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from .point_ops import coincident_groups


def _cross3(a, b) -> np.ndarray:
    """Cross product of two 3-vectors (the arithmetic of ``np.cross`` without its per-call
    overhead - the checks run after every command)."""
    a0, a1, a2 = float(a[0]), float(a[1]), float(a[2])
    b0, b1, b2 = float(b[0]), float(b[1]), float(b[2])
    return np.array([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0])


@dataclass
class GeometryIssue:
    severity: str  # error | warning | info
    code: str
    message: str
    frames: List[str] = field(default_factory=list)
    areas: List[str] = field(default_factory=list)
    points: List[str] = field(default_factory=list)


def _xyz(model, n) -> np.ndarray:
    return np.array(model.points[n].xyz, float)


def area_size(model, a) -> float:
    pts = [_xyz(model, n) for n in a.points if n in model.points]
    if len(pts) < 3:
        return 0.0
    v = np.zeros(3)
    for k in range(len(pts)):
        v += _cross3(pts[k], pts[(k + 1) % len(pts)])
    return float(np.linalg.norm(v) / 2)


def _line_key(a: np.ndarray, b: np.ndarray, tol: float):
    """A key shared by every segment on the same infinite line (rounded)."""
    d = b - a
    n = np.linalg.norm(d)
    if n <= tol:
        return None
    d = d / n
    # canonical direction: first non-zero component positive
    for c in d:
        if abs(c) > 1e-9:
            if c < 0:
                d = -d
            break
    foot = a - np.dot(a, d) * d  # closest point of the line to the origin
    q = max(tol, 1e-9) * 10
    return (tuple(np.round(d, 6)), tuple(np.round(foot / q).astype(int)))


def _frame_index(model, tol: float, only: Optional[Set[str]] = None):
    """(frames by their two joints, frames by the line they lie on: (name, t0, t1) along
    the line).  All frames at once (this runs after every command that makes or moves a
    member): the keys are those of :func:`_line_key`.  ``only``: just the entries of
    these frames - the frames on their joints and on their lines (the lines of every
    frame are worked out as arrays; the dictionaries, the slow part in a large model,
    hold what the frames asked about need)."""
    pairs: Dict[frozenset, List[str]] = {}
    lines: Dict[tuple, List[Tuple[str, float, float]]] = {}
    pts = model.points
    frames = [f for f in model.frames.values() if f.point_i in pts and f.point_j in pts]
    if only is not None:
        wanted = {frozenset((f.point_i, f.point_j)) for f in frames if f.name in only}
        for f in frames:
            key = frozenset((f.point_i, f.point_j))
            if key in wanted:
                pairs.setdefault(key, []).append(f.name)
    else:
        for f in frames:
            pairs.setdefault(frozenset((f.point_i, f.point_j)), []).append(f.name)
    if not frames:
        return pairs, lines
    A = np.array([pts[f.point_i].xyz for f in frames], float)
    B = np.array([pts[f.point_j].xyz for f in frames], float)
    D = B - A
    L = np.sqrt(np.einsum("ij,ij->i", D, D))
    ok = L > tol
    with np.errstate(divide="ignore", invalid="ignore"):
        D = D / L[:, None]
    # canonical direction: first non-zero component positive
    big = np.abs(D) > 1e-9
    first = np.argmax(big, axis=1)
    lead = D[np.arange(len(D)), first]
    D = np.where(((lead < 0) & big.any(axis=1))[:, None], -D, D)
    foot = A - np.einsum("ij,ij->i", A, D)[:, None] * D
    q = max(tol, 1e-9) * 10
    with np.errstate(invalid="ignore"):
        Dk = np.round(D, 6)
        Fk = np.round(foot / q)
    T0, T1 = np.einsum("ij,ij->i", A, Dk), np.einsum("ij,ij->i", B, Dk)
    lo, hi = np.minimum(T0, T1), np.maximum(T0, T1)
    rows = np.flatnonzero(ok)
    if only is not None:
        # the frames on the lines of the frames asked about: rows with the same key
        K = np.ascontiguousarray(np.hstack([Dk, Fk]) + 0.0)  # (+ 0.0: -0.0 is 0.0, as in a tuple key)
        V = K.view([("", K.dtype)] * K.shape[1]).ravel()
        mine = np.array([f.name in only for f in frames], bool) & ok
        rows = np.flatnonzero(ok & np.isin(V, V[mine])) if mine.any() else rows[:0]
    Dl, Fl = Dk.tolist(), Fk.tolist()
    for k in rows.tolist():
        key = (tuple(Dl[k]), tuple(int(v) for v in Fl[k]))
        lines.setdefault(key, []).append((frames[k].name, float(lo[k]), float(hi[k])))
    return pairs, lines


def _overlaps(seg: List[Tuple[str, float, float]], tol: float) -> List[Tuple[str, str, float]]:
    """(f, g, overlap length) of segments on one line that overlap by more than tol."""
    out = []
    seg = sorted(seg, key=lambda s: s[1])
    active: List[Tuple[str, float, float]] = []
    for s in seg:
        active = [a for a in active if a[2] > s[1] + tol]
        for a in active:
            ov = min(a[2], s[2]) - s[1]
            if ov > tol:
                out.append((a[0], s[0], ov))
        active.append(s)
    return out


def _link_in_joint_zone(model, f, tol: float) -> bool:
    """A rigid link from a column's joint to a point inside that column's section (in
    plan, same level): the beam joined to the column inside its joint zone."""
    if f.type != "Rigid":
        return False
    from ..mesh.geometry import column_containing
    for p, q in ((f.point_i, f.point_j), (f.point_j, f.point_i)):
        # (a beam ending there whose body still overlaps the column bears on it: half its width more)
        grow = max([0.5 * float(getattr(model.frame_sections.get(g.section), "t2", 0.0) or 0.0)
                    for g in model.frames.values() if g.type == "Beam" and q in (g.point_i, g.point_j)] or [0.0])
        if column_containing(model, p, model.points[q].xyz, tol, grow=grow) is not None:
            return True
    return False


def duplicates_of(model, frames: Iterable[str] = (), areas: Iterable[str] = ()) -> List[GeometryIssue]:
    """Duplicate / overlapping members and duplicate shells involving the given ones."""
    tol = max(model.options.merge_tolerance, 1e-9)
    frames = [n for n in frames if n in model.frames]
    areas = [n for n in areas if n in model.areas]
    out: List[GeometryIssue] = []
    if frames:
        mine = set(frames)
        pairs, lines = _frame_index(model, tol, mine if len(mine) < len(model.frames) else None)
        seen: Set[frozenset] = set()
        for n in frames:
            f = model.frames[n]
            others = [o for o in pairs.get(frozenset((f.point_i, f.point_j)), []) if o != n]
            if others:
                key = frozenset([n] + others)
                if key not in seen:
                    seen.add(key)
                    out.append(GeometryIssue("warning", "DUPLICATE_FRAME",
                                             f"{n} lies exactly on {', '.join(others)} (same two joints): a member "
                                             "drawn twice doubles its stiffness and weight", [n] + others))
        for key, seg in lines.items():
            if not any(s[0] in mine for s in seg) or len(seg) < 2:
                continue
            for a, b, ov in _overlaps(seg, tol):
                if (a in mine or b in mine) and frozenset((a, b)) not in seen:
                    fa, fb = model.frames[a], model.frames[b]
                    if {fa.point_i, fa.point_j} == {fb.point_i, fb.point_j}:
                        continue
                    if fa.type == "Rigid" and fb.type == "Rigid":
                        continue  # rigid links over each other: one rigid body, nothing counted twice
                    if _link_in_joint_zone(model, fa, tol) or _link_in_joint_zone(model, fb, tol):
                        continue  # a rigid link inside a column: the joint zone, rigid anyway
                    seen.add(frozenset((a, b)))
                    out.append(GeometryIssue("warning", "OVERLAPPING_FRAMES",
                                             f"{a} and {b} overlap along {ov:.4g} (same line): part of the member "
                                             "is there twice", [a, b]))
    if areas:
        sets: Dict[frozenset, List[str]] = {}
        for a in model.areas.values():
            sets.setdefault(frozenset(a.points), []).append(a.name)
        seen_a: Set[frozenset] = set()
        for n in areas:
            others = [o for o in sets.get(frozenset(model.areas[n].points), []) if o != n]
            key = frozenset([n] + others)
            if others and key not in seen_a:
                seen_a.add(key)
                out.append(GeometryIssue("warning", "DUPLICATE_AREA",
                                         f"{n} lies exactly on {', '.join(others)} (same corners): a slab / wall "
                                         "drawn twice doubles its stiffness and weight", areas=[n] + others))
    return out


def drawing_issues(model, frames: Iterable[str] = (), areas: Iterable[str] = ()) -> List[GeometryIssue]:
    """What the last command made that is probably not what was meant (shown right after
    it): members / shells on top of others, a member end left hanging just beside a joint
    or member (a missed snap), a floor / wall overlapping another."""
    tol = max(model.options.merge_tolerance, 1e-9)
    frames = [n for n in frames if n in model.frames]
    areas = [n for n in areas if n in model.areas]
    out = duplicates_of(model, frames, areas)
    for check, names in ((_near_misses, frames), (_area_overlaps, areas)):
        if names:
            try:
                out += check(model, tol, set(names))
            except Exception:
                pass
    return out


def _reinforcement_marks(model, tol) -> List[GeometryIssue]:
    """The rebar sets of beams / columns (Design > Concrete Frame Design):
    sets naming undefined bar sizes or materials, frames naming a set that is not there (or
    one of the other kind), a set changing inside a span (it changes only at a support), a
    line with a set but no support, a set at more than one place, bars that do not fit a
    section the set is on; and, as notes, a set on several section sizes or on spans of much
    different lengths.  (The tags - the names in the drawings - are not checked here: a tag
    shared by sets whose bars differ is told when the drawings and reports are made.)"""
    from .reinforcement import (SPAN_RATIO_NOTE, check_marks, corner_problems, fit_problems, mark_users,
                                set_places, tag_positions, tag_spans, unused_sets)
    out: List[GeometryIssue] = []
    design = model.design
    # the beams' own bars (span by span, 2026-12-09)
    from .beam_rebar import span_problems, tag_conflicts
    from .column_rebar import column_problems, column_tag_conflicts
    for sev, code, msg, frames in span_problems(model) + column_problems(model):
        out.append(GeometryIssue(sev, code, msg, frames=frames))
    from .wall_rebar import wall_problems  # (22 Dec 2026: walls' bars, ACI 318-19 11.6, 11.7, 18.10)
    for sev, code, msg, areas in wall_problems(model):
        out.append(GeometryIssue(sev, code, msg, areas=areas))
    for tag, cols in column_tag_conflicts(model):
        out.append(GeometryIssue("warning", "REBAR_TAG_CONFLICT",
                                 f"Column tag {tag} is on column stacks with different bars or sizes "
                                 f"({', '.join(cols[:8])}): one tag in the drawings would stand for two details - give "
                                 f"one of them another tag (or Auto Tag)", frames=cols))
    for tag, firsts in tag_conflicts(model):
        out.append(GeometryIssue("warning", "REBAR_TAG_CONFLICT",
                                 f"Beam tag {tag} is on spans with different bars or sizes ({', '.join(firsts[:8])}): "
                                 f"one tag in the drawings would stand for two details - give one of them another tag "
                                 f"(or Auto Tag)", frames=firsts))
    if not (design.beam_reinforcement or design.column_reinforcement
            or any(f.reinforcement for f in model.frames.values())):
        return out
    for code, msg in check_marks(design, model.rebar_sizes, model.materials, model.frames):
        frames = [msg.split(":")[0].split()[-1]] if code == "UNKNOWN_REBAR_MARK" else []
        out.append(GeometryIssue("warning", code, msg, frames=frames))
    from .reinforcement import is_concrete_frame, label_conflicts, mark_users as _users, missing_data
    for kind, table in (("Beam", design.beam_reinforcement), ("Column", design.column_reinforcement)):
        for name, r in table.items():
            lack = missing_data(kind, r, model.materials)
            if lack:  # (a set without its grade or sizes is not one to give bars by)
                users = _users(model.frames, name, kind)
                out.append(GeometryIssue(
                    "warning", "REBAR_SET_INCOMPLETE",
                    f"{kind} rebar set {name} is not complete - no {', no '.join(lack)} (Define > Materials / "
                    f"Reinforcing Bar Sizes, then the set's window)" +
                    (f"; on {len(users)} member(s)" if users else ""), frames=users))
    for kind, tag, names in label_conflicts(design, model):  # (one tag, two details: not for the drawings)
        users = [n for nm in names for n in _users(model.frames, nm, kind)]
        out.append(GeometryIssue(
            "warning", "REBAR_TAG_CONFLICT",
            f"{kind} tag {tag} is on rebar sets with different bars ({', '.join(names)}): one tag in the drawings "
            f"would stand for two details - give one of them another tag (or Auto Tag)", frames=users))
    other = sorted(n for n, f in model.frames.items() if f.reinforcement and not is_concrete_frame(model, n))
    if other:  # (a rebar set is for concrete members: a steel or other member never uses one)
        out.append(GeometryIssue(
            "warning", "REBAR_SET_NOT_CONCRETE",
            f"{len(other)} member(s) of a section that is not concrete have a rebar set ({', '.join(other[:8])}"
            f"{' ...' if len(other) > 8 else ''}): it is not used - Assign Beam / Column Rebar Set > none "
            f"takes it off", frames=other))
    from .beam_lines import beam_lines
    marked = [n for n, f in model.frames.items() if f.type == "Beam" and f.reinforcement]
    lines = beam_lines(model, marked) if marked else []
    for ln in lines:
        for i, g in enumerate(ln.segments):
            fr = ln.segment_frames(i)
            tags = sorted({model.frames[n].reinforcement or "(none)" for n in fr})
            if len(tags) > 1:
                what = "cantilever" if g.kind == "cantilever" else "span"
                out.append(GeometryIssue(
                    "warning", "REBAR_TAG_IN_SPAN",
                    f"the {what} {fr[0]} ... {fr[-1]} of a beam line has more than one rebar set "
                    f"({', '.join(tags)}): a set changes only at a support (Detailing > "
                    f"Add/Edit Beam Rebar, whole spans)", frames=list(fr)))
        if not ln.supports:
            out.append(GeometryIssue(
                "warning", "REBAR_LINE_UNSUPPORTED",
                f"the beam line {ln.frames[0]} ... {ln.frames[-1]} has a rebar set but no support "
                f"(no column, wall, restraint or deeper beam): its schedule positions cannot be placed",
                frames=list(ln.frames)))
    for kind, table in (("Beam", design.beam_reinforcement), ("Column", design.column_reinforcement)):
        for name, r in sorted(table.items()):
            users = [n for n in mark_users(model.frames, name)
                     if (model.frames[n].type == "Column") == (kind == "Column")]
            if not users:
                continue
            places = set_places(model, kind, name, lines=lines if kind == "Beam" else None)
            if len(places) > 1:
                out.append(GeometryIssue(
                    "warning", "REBAR_SET_SHARED",
                    f"{kind} rebar set {name} is at {len(places)} places: a rebar set is the bars of one place "
                    f"(a run of {'whole spans of one depth along a beam line' if kind == 'Beam' else 'columns in a stack'})"
                    f" - Assign {kind} Rebar Set again gives each place a set of its own (with the same bars)",
                    frames=users))
            if kind == "Beam":
                bad = corner_problems(r)
                if bad:
                    out.append(GeometryIssue(
                        "warning", "REBAR_CORNER_BARS",
                        f"Beam rebar set {name}: the 1st layer of a section is not its 2 corner bars "
                        f"({'; '.join(bad[:3])}{' ...' if len(bad) > 3 else ''}) - open the set (Beam Rebar Sets): "
                        f"the corner bars are the same along the whole set", frames=users))
            sections = sorted({model.frames[n].section for n in users if is_concrete_frame(model, n)})
            positions = None
            if kind == "Beam":
                mine = [ln for ln in lines if set(users) & set(ln.frames)]
                if any(ln.supports for ln in mine):
                    positions = tag_positions(model.frames, mine, name)
            for msg in fit_problems(model, r, sections, positions):
                out.append(GeometryIssue(
                    "warning", "REBAR_BARS_DONT_FIT",
                    f"{kind} rebar set {name}: the bars do not fit in {msg}",
                    frames=[n for n in users if model.frames[n].section == msg.split(":")[0]]))
            if len(sections) > 1:
                out.append(GeometryIssue(
                    "info", "REBAR_TAG_SIZES",
                    f"{kind} rebar set {name} is on {len(sections)} section sizes "
                    f"({', '.join(sections)}): "
                    + "the same bars in each, checked in each", frames=users))
            if kind == "Beam":
                spans = tag_spans(model.frames, [ln for ln in lines if set(users) & set(ln.frames)], name)
                if len(spans) > 1 and min(spans) > 0 and max(spans) / min(spans) > SPAN_RATIO_NOTE + 1e-9:
                    out.append(GeometryIssue(
                        "info", "REBAR_TAG_SPANS",
                        f"Beam rebar set {name} is on {len(spans)} spans, the longest "
                        f"{max(spans) / min(spans):.2g} times the shortest: the same bars in each "
                        f"(another set for the short or the long spans may suit them better)", frames=users))
    idle = unused_sets(model)
    if idle:
        names = ", ".join(n for _k, n in idle[:8]) + (" ..." if len(idle) > 8 else "")
        out.append(GeometryIssue(
            "info", "REBAR_SET_UNUSED",
            f"{len(idle)} rebar set(s) have no place - no beam or column carries them ({names}): give them a place "
            f"(Assign Beam / Column Rebar Set) or delete them (Beam / Column Rebar Sets)"))
    return out


def geometry_issues(model) -> List[GeometryIssue]:
    """Every geometry problem of the model (Check Model)."""
    tol = max(model.options.merge_tolerance, 1e-9)
    out: List[GeometryIssue] = []
    for f in model.frames.values():
        if f.point_i in model.points and f.point_j in model.points and \
                math.dist(model.points[f.point_i].xyz, model.points[f.point_j].xyz) <= tol:
            out.append(GeometryIssue("error", "ZERO_LENGTH_FRAME", f"{f.name} has no length (its two ends coincide)",
                                     [f.name]))
    for a in model.areas.values():
        if len(set(a.points)) != len(a.points):
            out.append(GeometryIssue("error", "REPEATED_CORNER", f"{a.name} uses a joint twice", areas=[a.name]))
        elif area_size(model, a) <= tol * tol * 10:
            out.append(GeometryIssue("error", "ZERO_AREA", f"{a.name} has no area (its corners are on one line)",
                                     areas=[a.name]))
    out += duplicates_of(model, list(model.frames), list(model.areas))
    for grp in coincident_groups(model.points.values(), tol):
        out.append(GeometryIssue("warning", "COINCIDENT_JOINTS",
                                 f"joints {', '.join(sorted(grp))} are at the same place but not connected "
                                 "(Edit > Merge Joints)", points=sorted(grp)))
    used = set()
    for f in model.frames.values():
        used |= {f.point_i, f.point_j}
    for a in model.areas.values():
        used |= set(a.points)
    for s in getattr(model, "line_springs", {}).values():
        used |= {s.point_i, s.point_j}
    for lk in getattr(model, "links", {}).values():
        used |= {lk.point_i, lk.point_j}
    from .point_ops import has_assignments
    lonely = [n for n, p in model.points.items() if n not in used and not has_assignments(p)]
    if lonely:
        out.append(GeometryIssue("info", "UNUSED_JOINTS",
                                 f"{len(lonely)} joint(s) are used by nothing and carry nothing "
                                 f"({', '.join(lonely[:8])}{'...' if len(lonely) > 8 else ''})", points=lonely))
    for check in (_near_misses, _area_overlaps, _base_without_support, _columns_through_floors, _far_away, _section_sizes,
                  _material_moduli, _self_weight, _upward_gravity_loads, _membrane_cantilevers,
                  _membrane_without_beams, _one_way_not_carried, _stiffness_sets, _reinforcement_marks, _springs):
        try:
            out += check(model, tol)
        except Exception:  # a check must never stop Check Model / the analysis
            pass
    return out


# ------------------------------------------------------------------ the mistakes of a new user
def _metre(model) -> float:
    """One metre in model length units."""
    try:
        return 1.0 / model.units.factor("length")
    except Exception:
        return 1.0


def _near_misses(model, tol, only: Optional[Set[str]] = None) -> List[GeometryIssue]:
    """A member end left hanging just beside a joint or a member (a snap missed): the two
    are not joined, so the load goes another way than drawn.  Only free ends - an end
    joint used by that one member and nothing else, with no support - are looked at."""
    near = 0.12 * _metre(model)
    use: Dict[str, int] = {}
    for f in model.frames.values():
        for q in (f.point_i, f.point_j):
            use[q] = use.get(q, 0) + 1
    for a in model.areas.values():
        for q in a.points:
            use[q] = use.get(q, 0) + 2
    for s in getattr(model, "line_springs", {}).values():
        for q in (s.point_i, s.point_j):
            use[q] = use.get(q, 0) + 2
    for lk in getattr(model, "links", {}).values():
        for q in (lk.point_i, lk.point_j):
            use[q] = use.get(q, 0) + 2
    ends = []
    for f in model.frames.values():
        if f.type == "Null" or (only is not None and f.name not in only):
            continue
        for q in (f.point_i, f.point_j):
            p = model.points.get(q)
            if p is not None and use.get(q) == 1 and not any(p.restraints) and not any(p.springs) \
                    and not any(getattr(p, "rotational_springs", (0, 0, 0))) and not p.spring_property:
                ends.append((f, q))
    if not ends:
        return []
    names = [n for n in model.points if n in use]
    X = np.array([model.points[n].xyz for n in names], float)
    frames = [g for g in model.frames.values() if g.type != "Null" and g.point_i in model.points and g.point_j in model.points]
    A = np.array([model.points[g.point_i].xyz for g in frames], float)
    B = np.array([model.points[g.point_j].xyz for g in frames], float)
    if len(frames):
        ab = B - A
        L2 = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-30)
        flo, fhi = np.minimum(A, B) - near, np.maximum(A, B) + near
    out = []
    for f, q in ends:
        x = np.array(model.points[q].xyz, float)
        other = f.point_j if q == f.point_i else f.point_i
        # the joints / members within ``near`` of the end, nearest first (the nearest six,
        # as before; only what is inside the box around the end is measured - a copy with
        # hundreds of free ends in a large model measured every joint and member for each)
        box = np.flatnonzero(np.all(np.abs(X - x) <= near, axis=1))
        d = np.linalg.norm(X[box] - x, axis=1)
        box, d = box[d <= near], d[d <= near]
        best = None
        for j in np.argsort(d, kind="stable")[:6]:
            k = box[j]
            if names[k] in (q, other) or not (tol < d[j] <= near):
                continue
            best = (float(d[j]), f"joint {names[k]}")
            break
        if best is None and len(frames):
            box = np.flatnonzero(np.all((flo <= x) & (fhi >= x), axis=1))
            t = np.clip(np.einsum("ij,ij->i", x - A[box], ab[box]) / L2[box], 0.0, 1.0)
            dist = np.linalg.norm(A[box] + t[:, None] * ab[box] - x, axis=1)
            box, dist = box[dist <= near], dist[dist <= near]
            for j in np.argsort(dist, kind="stable")[:6]:
                g = frames[box[j]]
                if g.name == f.name or q in (g.point_i, g.point_j) or other in (g.point_i, g.point_j):
                    continue
                if tol < dist[j] <= near:
                    best = (float(dist[j]), f"{g.type.lower()} {g.name}")
                break
        if best is not None:
            out.append(GeometryIssue(
                "warning", "NEAR_MISS",
                f"the end of {f.name} at joint {q} is {best[0]:.3f} from {best[1]} but not joined to it - "
                f"it hangs free, the load does not go into {best[1].split()[-1]} (a missed snap?). Move the end onto "
                f"it, or merge the joints (Edit > Merge Joints)", [f.name], points=[q]))
    return out


def _plane_key(model, a, tol):
    P = np.array([model.points[q].xyz for q in a.points], float)
    if len(P) < 3:
        return None, None
    c = P.mean(axis=0)
    n = np.zeros(3)
    for i in range(len(P)):  # Newell's normal
        p0, p1 = P[i], P[(i + 1) % len(P)]
        n += _cross3(p0 - c, p1 - c)
    L = np.linalg.norm(n)
    if L <= 1e-12:
        return None, None
    n = n / L
    k = int(np.argmax(np.abs(n)))
    if n[k] < 0:
        n = -n
    return n, P


def _inside_2d(pt, poly, eps) -> int:
    """1 strictly inside, 0 on the boundary (within eps), -1 outside."""
    x, y = pt
    m = len(poly)
    for i in range(m):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % m]
        dx, dy = x2 - x1, y2 - y1
        L2 = dx * dx + dy * dy
        t = 0.0 if L2 <= 0 else max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / L2))
        if math.hypot(x1 + t * dx - x, y1 + t * dy - y) <= eps:
            return 0
    inside = False
    for i in range(m):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % m]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return 1 if inside else -1


def _cross_properly(p1, p2, q1, q2, eps) -> bool:
    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    d1, d2 = orient(q1, q2, p1), orient(q1, q2, p2)
    d3, d4 = orient(p1, p2, q1), orient(p1, p2, q2)
    s = eps * max(1.0, math.dist(p1, p2), math.dist(q1, q2))
    return ((d1 > s and d2 < -s) or (d1 < -s and d2 > s)) and ((d3 > s and d4 < -s) or (d3 < -s and d4 > s))


def _area_overlaps(model, tol, only: Optional[Set[str]] = None) -> List[GeometryIssue]:
    """Two floors (or two walls) in one plane covering part of the same surface: that
    part has twice the slab - its weight, its loads and its stiffness counted twice.
    (Exactly the same corners is the duplicate check's.)"""
    groups: Dict[tuple, list] = {}
    cand = [a for a in model.areas.values()
            if a.type in ("Floor", "Wall") and len(a.points) >= 3 and all(q in model.points for q in a.points)]
    if only is not None and cand:
        # only the areas whose box meets the box of one of the areas asked about can overlap
        # it (the others are not looked at: this runs after every command).  Boxes as
        # arrays: a story copied in a 50 000 object model took 2.3 s here as Python loops
        pts = model.points
        lo = np.empty((len(cand), 3))
        hi = np.empty((len(cand), 3))
        for k, a in enumerate(cand):
            X = [pts[q].xyz for q in a.points]
            lo[k] = [min(c) for c in zip(*X)]
            hi[k] = [max(c) for c in zip(*X)]
        mine = np.array([a.name in only for a in cand], bool)
        e = max(tol, 1e-9)
        keep = np.zeros(len(cand), bool)
        if mine.any():
            mlo, mhi = lo[mine], hi[mine]
            # first the box of all of them (most of a large model is nowhere near) ...
            near = np.flatnonzero(np.all((lo <= mhi.max(axis=0) + e) & (hi >= mlo.min(axis=0) - e), axis=1))
            # ... then box against box, in blocks (memory)
            step = max(1, 2_000_000 // max(len(mlo), 1))
            for s0 in range(0, len(near), step):
                idx = near[s0:s0 + step]
                meet = np.all((lo[idx, None, :] <= mhi[None, :, :] + e) & (hi[idx, None, :] >= mlo[None, :, :] - e), axis=2)
                keep[idx] = meet.any(axis=1)
        cand = [a for a, k in zip(cand, keep) if k]
    for a in cand:
        n, P = _plane_key(model, a, tol)
        if n is None:
            continue
        d = float(n @ P.mean(axis=0))
        key = (a.type, tuple(np.round(n, 3)), round(d / max(tol * 10, 1e-9)))
        groups.setdefault(key, []).append((a, n, P))
    out = []
    eps = max(tol, 1e-9)
    for items in groups.values():
        if len(items) < 2 or (only is not None and not any(a.name in only for a, _, _ in items)):
            continue
        n = items[0][1]
        u = np.cross(n, [0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = u / np.linalg.norm(u)
        v = np.cross(n, u)
        polys = [(a, [(float(p @ u), float(p @ v)) for p in P]) for a, _, P in items]
        B = np.array([(min(x for x, _ in pg), min(y for _, y in pg), max(x for x, _ in pg), max(y for _, y in pg))
                      for _, pg in polys], float)
        # the pairs whose boxes meet, with at least one of the areas asked about (each
        # pair once, lower index first: the order of the plain double loop)
        asked = np.array([only is None or a.name in only for a, _ in polys], bool)
        order = np.arange(len(polys))
        pairs = []
        for i in np.flatnonzero(asked):
            meet = ~((B[i, 0] >= B[:, 2] - eps) | (B[:, 0] >= B[i, 2] - eps) |
                     (B[i, 1] >= B[:, 3] - eps) | (B[:, 1] >= B[i, 3] - eps))
            meet &= (order > i) | ~asked  # (a pair of two asked about: from the lower one)
            meet[i] = False
            pairs += [(min(i, int(j)), max(i, int(j))) for j in np.flatnonzero(meet)]
        for i, j in sorted(pairs):
            (a, pa), (b, pb) = polys[i], polys[j]
            if only is not None and a.name not in only and b.name not in only:
                continue
            if set(a.points) == set(b.points):
                continue  # (drawn twice: the duplicate check says so)
            hit = any(_inside_2d(p, pb, eps) == 1 for p in pa) or any(_inside_2d(p, pa, eps) == 1 for p in pb)
            if not hit:
                ca = (sum(x for x, _ in pa) / len(pa), sum(y for _, y in pa) / len(pa))
                cb = (sum(x for x, _ in pb) / len(pb), sum(y for _, y in pb) / len(pb))
                hit = (_inside_2d(ca, pb, eps) == 1 and _inside_2d(ca, pa, eps) == 1) or \
                      (_inside_2d(cb, pa, eps) == 1 and _inside_2d(cb, pb, eps) == 1)
            if not hit:
                hit = any(_cross_properly(pa[k], pa[(k + 1) % len(pa)], pb[l], pb[(l + 1) % len(pb)], 1e-9)
                          for k in range(len(pa)) for l in range(len(pb)))
            if hit:
                what = "floors" if a.type == "Floor" else "walls"
                out.append(GeometryIssue(
                    "warning", "AREAS_OVERLAP",
                    f"{what} {a.name} and {b.name} overlap: where they overlap the {a.type.lower()} is there twice "
                    f"- its weight, loads and stiffness counted twice. Reshape one so they only meet at their edges",
                    areas=[a.name, b.name]))
    return out


def _base_without_support(model, tol) -> List[GeometryIssue]:
    """A column or wall standing on a joint at the lowest level that has no support."""
    used = [q for f in model.frames.values() for q in (f.point_i, f.point_j)] + \
        [q for a in model.areas.values() for q in a.points]
    zs = [model.points[q].z for q in used if q in model.points]
    if not zs:
        return []
    z0 = min(zs)
    from .springs import held_by_springs
    held = held_by_springs(model)
    if not held and not any(any(p.restraints) for p in model.points.values()):
        return []  # nothing supported at all: the analysis says so plainly
    bad: Dict[str, str] = {}
    for f in model.frames.values():
        if f.type != "Column":
            continue
        for q in (f.point_i, f.point_j):
            p = model.points.get(q)
            if p is not None and abs(p.z - z0) <= tol and not any(p.restraints) and q not in held:
                bad.setdefault(q, f.name)
    for a in model.areas.values():
        if a.type != "Wall":
            continue
        for q in a.points:
            p = model.points.get(q)
            if p is not None and abs(p.z - z0) <= tol and not any(p.restraints) and q not in held:
                bad.setdefault(q, a.name)
    if not bad:
        return []
    pts = sorted(bad)
    return [GeometryIssue("warning", "BASE_NOT_SUPPORTED",
                          f"{len(pts)} joint(s) at the base level carry a column / wall but have no support: "
                          + ", ".join(f"{q} ({bad[q]})" for q in pts[:6]) + ("..." if len(pts) > 6 else "")
                          + " - the member hangs from the rest of the structure. Assign > Joint > Restraints",
                          frames=[bad[q] for q in pts if bad[q] in model.frames][:1], points=pts)]


def _springs(model, tol) -> List[GeometryIssue]:
    """(24 Dec 2026) The spring properties: what is assigned but takes nothing, and what the load cases do with one-way and
    yielding springs (springs.assignment_notes)."""
    from .springs import assignment_notes
    return [GeometryIssue(sev, "SPRINGS", text, **({table: names} if table else {}))
            for sev, table, text, names in assignment_notes(model)]


def _columns_through_floors(model, tol) -> List[GeometryIssue]:
    """A vertical column drawn through several stories: at a joint inside it where beams
    or braces end it has no end, so the rigid end zone a column has inside the depth of
    its beams is not taken there (a frame of 3.5 m stories: the first period 6% longer
    than with one column per story).  Dividing it at those joints gives the usual model."""
    ends: Dict[tuple, List[str]] = {}
    q = max(tol, 1e-9) * 8.0
    for f in model.frames.values():
        if f.type not in ("Beam", "Brace"):
            continue
        for n in (f.point_i, f.point_j):
            p = model.points.get(n)
            if p is not None:
                ends.setdefault((round(p.x / q), round(p.y / q)), []).append(n)
    if not ends:
        return []
    found: List[Tuple[str, List[str]]] = []
    for c in model.frames.values():
        if c.type != "Column":
            continue
        a, b = model.points.get(c.point_i), model.points.get(c.point_j)
        if a is None or b is None or abs(a.x - b.x) > tol or abs(a.y - b.y) > tol:
            continue
        z0, z1 = min(a.z, b.z), max(a.z, b.z)
        kx, ky = round(a.x / q), round(a.y / q)
        hit = []
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                for n in ends.get((kx + i, ky + j), ()):
                    p = model.points[n]
                    if n not in hit and z0 + tol < p.z < z1 - tol and abs(p.x - a.x) <= tol and abs(p.y - a.y) <= tol:
                        hit.append(n)
        if hit:
            found.append((c.name, sorted(hit)))
    if not found:
        return []
    names = [n for n, _ in found]
    joints = sorted({q for _, hit in found for q in hit})
    return [GeometryIssue(  # one line for the whole model, whatever the number of columns
        "warning", "COLUMN_THROUGH_FLOOR",
        f"{len(names)} column(s) run through a joint where beams end without ending there "
        f"({', '.join(names[:6])}{'...' if len(names) > 6 else ''}): a column has no rigid end zone inside those "
        "beams, the frame is softer than with one column per story - select them and use Edit > Edit Frames > "
        "Divide Frames > Intersections (joints on the frame)", frames=names, points=joints)]


def _far_away(model, tol) -> List[GeometryIssue]:
    """Joints far outside the grid (a slip of the mouse, or a length in the wrong units)."""
    from .grids import global_ordinate
    xs = [v for g in model.grid_lines if g.direction == "X" for v in [global_ordinate(model, g)] if v is not None]
    ys = [v for g in model.grid_lines if g.direction == "Y" for v in [global_ordinate(model, g)] if v is not None]
    if len(xs) < 2 or len(ys) < 2:
        return []
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    margin = max(math.hypot(x1 - x0, y1 - y0), 20.0 * _metre(model))
    used = {q for f in model.frames.values() for q in (f.point_i, f.point_j)} | \
        {q for a in model.areas.values() for q in a.points}
    far = [q for q in used if q in model.points and (
        model.points[q].x < x0 - margin or model.points[q].x > x1 + margin or
        model.points[q].y < y0 - margin or model.points[q].y > y1 + margin)]
    if not far:
        return []
    owners = [f.name for f in model.frames.values() if f.point_i in far or f.point_j in far]
    return [GeometryIssue("warning", "FAR_FROM_GRID",
                          f"{len(far)} joint(s) lie far outside the grid ({', '.join(sorted(far)[:5])}) - "
                          f"a click that slipped, or a length typed in other units?"
                          + (f" Used by {', '.join(owners[:4])}" if owners else ""), owners[:1], points=sorted(far))]


def _section_sizes(model, tol) -> List[GeometryIssue]:
    """A frame section of a catalogue shape whose dimensions are not valid (zero depth
    ...): its properties are not those of any real section."""
    from .section_shapes import SHAPES, check_dims
    used = {f.section for f in model.frames.values()}
    out = []
    for s in model.frame_sections.values():
        sh = SHAPES.get(getattr(s, "shape", "General"))
        if sh is None or s.name not in used:
            continue
        dims = {k: getattr(s, k, None) for k in ("t3", "t2", "tf", "tw", "t2b", "tfb", "dis", "lip", "r", "r2")}
        dims.update({k: v for k, v in (getattr(s, "params", None) or {}).items() if k == "slope"})
        try:
            errs = check_dims(sh, dims)
        except Exception:
            errs = []
        if errs:
            out.append(GeometryIssue("error", "INVALID_SECTION",
                                     f"section {s.name}: " + "; ".join(errs) + " - Define > Section Properties",
                                     [f.name for f in model.frames.values() if f.section == s.name][:1]))
    return out


_E_RANGE = {"Concrete": (5e9, 6e10), "Steel": (1.5e11, 2.5e11), "Rebar": (1.5e11, 2.5e11),
            "Tendon": (1.5e11, 2.5e11), "Aluminum": (5e10, 9e10), "Masonry": (1e9, 3e10)}


def _material_moduli(model, tol) -> List[GeometryIssue]:
    """E far from that of the material type (a value typed in other units: MPa for kN/m2 ...)."""
    try:
        to_pa = model.units.factor("stress")
    except Exception:
        return []
    used = {getattr(s, "material", None) for s in model.frame_sections.values()} | \
        {getattr(s, "material", None) for s in model.shell_sections.values()}
    out = []
    for m in model.materials.values():
        r = _E_RANGE.get(m.type)
        if r is None or m.name not in used or m.E <= 0:
            continue
        e = m.E * to_pa
        if not (r[0] <= e <= r[1]):
            ratio = e / math.sqrt(r[0] * r[1])
            hint = f" ({ratio:.3g} times the usual)" if ratio < 0.05 or ratio > 20 else ""
            out.append(GeometryIssue("warning", "UNUSUAL_E",
                                     f"material {m.name} ({m.type}): E = {m.E:.6g} is far from a {m.type.lower()}'s "
                                     f"{r[0] / to_pa:.4g} - {r[1] / to_pa:.4g}{hint}: typed in other units? "
                                     f"Define > Materials"))
    return out


def _self_weight(model, tol) -> List[GeometryIssue]:
    sw = [p for p in model.load_patterns.values() if abs(getattr(p, "self_weight_multiplier", 0.0)) > 0]
    if len(sw) > 1:
        return [GeometryIssue("warning", "SELF_WEIGHT_TWICE",
                              f"self weight is in {len(sw)} load patterns ({', '.join(p.name for p in sw)}): "
                              f"combined, it is counted {len(sw)} times. Keep the multiplier 1 in one pattern "
                              f"(Dead) only - Define > Load Patterns")]
    if not sw and (model.frames or model.areas) and model.load_patterns:
        used = {getattr(x, "material", None) for x in model.frame_sections.values()} | \
            {getattr(x, "material", None) for x in model.shell_sections.values()}
        if any(getattr(m, "weight_density", 0.0) > 0 for n, m in model.materials.items() if n in used):
            # (a note, not a warning: test models leave it out on purpose)
            return [GeometryIssue("info", "NO_SELF_WEIGHT",
                                  "no load pattern includes the self weight, though the materials have weight: "
                                  "the members' own weight is in no load. Usually the Dead pattern has self "
                                  "weight multiplier 1 - Define > Load Patterns")]
    return []


def _stiffness_sets(model, tol) -> List[GeometryIssue]:
    """Shells with other modifiers in the lateral load cases: which cases use them."""
    from .loads import (LATERAL_PATTERN_TYPES, LinearStaticCase, ModalCase, ResponseSpectrumCase,
                        stiffness_set_of)
    from .nonlinear import NonlinearStaticCase, TimeHistoryCase
    secs = {n for n, s in model.shell_sections.items() if s.lateral_modifiers is not None}
    areas = [a.name for a in model.areas.values()
             if not a.is_opening and (a.lateral_modifiers is not None or a.section in secs)]
    if not areas:
        return []
    out = []
    lateral, gravity = [], []
    for name, case in model.load_cases.items():
        if isinstance(case, (NonlinearStaticCase, TimeHistoryCase)):
            gravity.append(name)
            continue
        try:
            s = stiffness_set_of(model, name)
        except Exception as exc:
            out.append(GeometryIssue("error", "BAD_STIFFNESS_SET", str(exc)))
            continue
        (lateral if s == "lateral" else gravity).append(name)
        if isinstance(case, LinearStaticCase) and s == "gravity" and (case.stiffness or "auto") == "auto":
            types = {model.load_patterns[p].type for p, f in case.loads.items() if f and p in model.load_patterns}
            if types & set(LATERAL_PATTERN_TYPES):
                out.append(GeometryIssue(
                    "warning", "MIXED_STIFFNESS_CASE",
                    f"Load case {name} has both gravity and lateral load patterns: it is solved with the gravity "
                    f"stiffness (the shells' modifiers, not their lateral ones). Split it, or set its Stiffness "
                    f"(Define > Load Cases) to lateral"))
        if s == "gravity" and isinstance(case, (ModalCase, ResponseSpectrumCase)):
            out.append(GeometryIssue(
                "info", "GRAVITY_SET_DYNAMIC",
                f"Load case {name} ({case.type}) is set to the gravity stiffness: the shells' lateral modifiers "
                f"are not used in it"))
    nl = [n for n, c in model.load_cases.items() if isinstance(c, (NonlinearStaticCase, TimeHistoryCase))]
    out.append(GeometryIssue(
        "info", "STIFFNESS_SETS",
        f"{len(areas)} slab / wall object(s) have other stiffness modifiers in the lateral cases: "
        f"lateral stiffness: {', '.join(lateral) or '(no case)'}; gravity stiffness: {', '.join(gravity) or '-'}"
        + (f" (nonlinear / time history cases {', '.join(nl)} always use the gravity stiffness)" if nl else "")
        + ". The combinations add the results of both (linear superposition)", areas=areas[:50]))
    return out


def _membrane_without_beams(model, tol) -> List[GeometryIssue]:
    """A membrane floor with no beam under it: its loads would be lost (an error)."""
    from ..mesh.panel_loads import membrane_floors_without_beams, membrane_span
    names = membrane_floors_without_beams(model)
    out = []
    for name in names:
        a = model.areas[name]
        if membrane_span(model, name) is not None:
            out.append(GeometryIssue(
                "error", "MEMBRANE_NO_BEAMS",
                f"Membrane floor {name} (section {a.section}, one-way) has no beam across its span (local 1 "
                f"axis): a one-way floor gives its loads only to the beams crossing that direction, so its loads "
                f"and self weight would go nowhere. Turn the area's local axes (Assign > Shell > Local Axes), "
                f"draw the beams, or make the section two-way", areas=[name]))
            continue
        out.append(GeometryIssue(
            "error", "MEMBRANE_NO_BEAMS",
            f"Membrane floor {name} (section {a.section}) has no beam under it: a membrane carries nothing out "
            f"of its plane, so its loads and self weight would go nowhere. A flat slab / post-tensioned slab "
            f"without beams must be a shell (Define > Shell Sections: Shell-Thin / Shell-Thick), or draw the "
            f"beams under it", areas=[name]))
    return out


def _one_way_not_carried(model, tol) -> List[GeometryIssue]:
    """Parts of one-way membrane floors / drawn one-way load panels with no beam across the
    span (the red hatched bands): their loads go nowhere (a warning, said before the run;
    a floor with no beam across it at all is MEMBRANE_NO_BEAMS)."""
    from ..mesh.panel_loads import one_way_layout, panel_one_way_layout, polygon_area, polygon_frame
    out = []
    m2 = _metre(model) ** 2

    def whole(P):
        try:
            o, e1, e2, _ = polygon_frame(P)
        except ValueError:
            return 0.0
        return polygon_area(np.array([[(p - o) @ e1, (p - o) @ e2] for p in P]))
    for name, a in model.areas.items():
        try:
            lay = one_way_layout(model, name)
        except (KeyError, ValueError):
            continue
        if lay is None or not lay.gaps or lay.no_beam_across:
            continue
        g = sum(x[1] for x in lay.gaps)
        P = np.array([model.points[q].xyz for q in a.points], float)
        pct = 100.0 * g / (whole(P) or 1.0)
        out.append(GeometryIssue(
            "warning", "ONE_WAY_NOT_CARRIED",
            f"One-way floor {name}: {g / m2:.3g} m2 ({pct:.0f} %) in {len(lay.gaps)} band(s) has no beam across "
            f"its span (the red hatch): the loads there go nowhere. Add a beam across, turn the span (Local "
            f"axis 2 angle + 90) or make the section two-way", areas=[name]))
    for pname, pl in getattr(model, "panel_loads", {}).items():
        try:
            lay = panel_one_way_layout(model, pname)
        except (KeyError, ValueError):
            continue
        if lay is None or not lay.gaps:
            continue
        g = sum(x[1] for x in lay.gaps)
        pct = 100.0 * g / (whole(np.asarray(pl.points, float)) or 1.0)
        what = "has no beam across its span at all" if lay.no_beam_across else \
            f"has {g / m2:.3g} m2 ({pct:.0f} %) with no beam across its span"
        out.append(GeometryIssue(
            "warning", "ONE_WAY_NOT_CARRIED",
            f"One-way load panel {pname} {what} (the red hatch): that load goes nowhere. Add a beam across, "
            f"turn its span or make it two-way"))
    return out


def _membrane_cantilevers(model, tol) -> List[GeometryIssue]:
    """Membrane floors that cantilever past a beam: where the moment at the root goes
    (a membrane has no bending stiffness - the analysis puts it on the frames)."""
    from ..mesh.panel_loads import membrane_cantilever_notes
    notes = membrane_cantilever_notes(model)
    agg: Dict[tuple, list] = {}
    for floor, bar, mode, far, S, pattern, F in notes:
        k = (floor, bar, mode, far)
        a = agg.setdefault(k, [0.0, 0.0])
        a[0] += abs(S)
        a[1] += abs(F)
    out = []
    m = _metre(model)
    for (floor, bar, mode, far), (S, F) in sorted(agg.items(), key=lambda kv: str(kv[0])):
        lever = S / F if F > 0 else 0.0
        if lever < 0.15 * m:  # a slab edge a little past the beam: nothing worth saying
            continue
        if mode == "torsion":
            out.append(GeometryIssue(
                "info", "MEMBRANE_CANTILEVER_TORSION",
                f"Membrane floor {floor} cantilevers about {2 * lever / m:.2f} m past {bar} with no floor behind it: "
                f"the moment at the root goes into {bar} as torsion (design {bar} for torsion, or make {floor} a "
                f"shell / add a beam at its free edge)", frames=[bar], areas=[floor]))
        else:
            out.append(GeometryIssue(
                "info", "MEMBRANE_CANTILEVER",
                f"Membrane floor {floor} cantilevers about {2 * lever / m:.2f} m past {bar}: the moment at the root is "
                f"balanced by the floor behind it - more load on {bar}, less on {far} (the span behind as simply "
                f"supported). The floor's own moments come from a shell model (Slab Design Model)",
                frames=[bar, far] if far else [bar], areas=[floor]))
    return out


def _upward_gravity_loads(model, tol) -> List[GeometryIssue]:
    """Gravity loads with a negative value act upward: usually a sign typed by mistake."""
    frames = sorted({f.name for f in model.frames.values() for ld in getattr(f, "loads", ())
                     if getattr(ld, "direction", "") == "Gravity"
                     and (getattr(ld, "value_a", 0.0) < 0 or getattr(ld, "value_b", 0.0) < 0)})
    panels = sorted({p.area or p.name for p in getattr(model, "panel_loads", {}).values() for c in p.loads
                     if getattr(c, "direction", "") == "Gravity" and getattr(c, "value", 0.0) < 0})
    pts = sorted({n for n, p in model.points.items() for ld in getattr(p, "loads", ())
                  if getattr(ld, "direction", "Gravity") == "Gravity" and getattr(ld, "value", 0.0) < 0})
    out = []
    if frames or panels or pts:
        where = ", ".join(frames[:4] + panels[:4] + pts[:4])
        out.append(GeometryIssue("warning", "UPWARD_GRAVITY_LOAD",
                                 f"gravity loads with a negative value push UP on {where}"
                                 f"{'...' if len(frames) + len(panels) + len(pts) > 12 else ''} - a minus typed by "
                                 f"mistake? (a downward load is positive)", frames[:1],
                                 areas=[a for a in panels if a in model.areas][:1]))
    return out


__all__ = ["GeometryIssue", "geometry_issues", "duplicates_of", "drawing_issues", "area_size"]
