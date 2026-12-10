"""The bars of a concrete column, as a property of the column itself (Design > Concrete Frame
Design > Add/Edit Column Rebar, 2026-12-09) - as a beam's (:mod:`structstudio.model.beam_rebar`).

Each column (one storey of a column stack) carries its own bars and ties (``Frame.rebar``, a
:class:`ColumnRebar`): the longitudinal bars (on each face of a rectangle, around a circle), the
ties (size, legs, spacing, a closer spacing over a length at each end), materials, cover,
status and tag.  The columns edited together are one after the other in one stack
(:func:`structstudio.model.reinforcement.column_stacks`).  There are no column rebar sets any
more: the tag is the column's name in the drawings, shared by the columns with the same details.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

from .base import q
from typing import Dict, List, Optional, Sequence, Tuple

from .reinforcement import (ColumnReinforcement, column_stacks, fit_problems, is_concrete_frame, lengths_text,
                            missing_data, set_lengths)

# the length of the closer ties at a column's ends: lo of ACI 318-19 18.7.5.1 (special moment
# frames) - the larger of the column's depth, 1/6 of its clear height and 450 mm
LO_MIN = 0.450  # m


@dataclass
class ColumnRebar(ColumnReinforcement):
    """A column's own bars and ties (the fields of :class:`ColumnReinforcement`; no name)."""

    name: str = ""
    cover_own: bool = False  # the cover overridden here (else the project's: rebar_defaults)
    # (2026-12-09) the closer ties' length at the top end (``end_length``: at the bottom); 0 at
    # either - lo, the standard (ACI 318-19 18.7.5.1 / 18.4.3.3)
    end_length_top: float = q("length", 0.0)


COLUMN_REBAR_TYPES = (ColumnRebar,)


def own_bars(frame) -> Optional[ColumnRebar]:
    r = getattr(frame, "rebar", None)
    return r if isinstance(r, ColumnReinforcement) else None


def _is_circular(model, frame: str) -> bool:
    return getattr(model.frame_sections.get(model.frames[frame].section), "shape", "") == "Circular"


def pick_columns(model, frames: Sequence[str], gaps_ok: bool = False) -> Tuple[List[str], List[str], List[str]]:
    """(the whole stack bottom up, the columns picked in it - one after the other (``gaps_ok``:
    or not) -, the frames left out) for the selected ``frames`` - ValueError saying why not."""
    cols = [f for f in frames if f in model.frames and model.frames[f].type == "Column"]
    other = [f for f in cols if not is_concrete_frame(model, f)]
    cols = [f for f in cols if f not in other]
    if not cols:
        raise ValueError("No concrete column is selected: select a column (or columns one above the other), then "
                         "Add/Edit Column Rebar")
    stacks = column_stacks(model, cols)
    mine = [g for g in stacks if set(g) & set(cols)]
    if len(mine) > 1:
        firsts = sorted(g[0] for g in mine)
        raise ValueError(f"The columns selected are in {len(mine)} column stacks (at {', '.join(firsts[:6])}): select "
                         f"columns one above the other in one stack")
    if not mine:
        return list(cols[:1]), list(cols[:1]), other + cols[1:]
    stack = mine[0]
    idx = sorted(stack.index(c) for c in cols if c in stack)
    gap = [i for i in range(idx[0], idx[-1] + 1) if i not in idx]
    if gap and not gaps_ok:
        raise ValueError(f"The columns selected are not one above the other: {stack[gap[0]]} between them is not "
                         f"selected - select it too, or the columns on one side only")
    return stack, [stack[i] for i in idx], other + [c for c in cols if c not in stack]


def whole_stack(model, stack: Sequence[str], picked: Sequence[str]) -> List[str]:
    """(2026-12-11) The concrete columns of ``stack`` (bottom up) on either side of ``picked``:
    all of the column, as far as it is concrete."""
    idx = sorted(stack.index(c) for c in picked if c in stack)
    if not idx:
        return list(picked)
    lo, hi = idx[0], idx[-1]
    while lo > 0 and is_concrete_frame(model, stack[lo - 1]):
        lo -= 1
    while hi < len(stack) - 1 and is_concrete_frame(model, stack[hi + 1]):
        hi += 1
    return [c for i, c in enumerate(stack[lo:hi + 1], lo) if i in idx or is_concrete_frame(model, c)]


def clear_height(model, frame: str) -> float:
    """A column's clear height (model units): its length less the depth of the deepest beam at
    its top joint."""
    fr = model.frames[frame]
    a, b = model.points[fr.point_i], model.points[fr.point_j]
    top = fr.point_j if b.z >= a.z else fr.point_i
    length = abs(b.z - a.z) or ((b.x - a.x) ** 2 + (b.y - a.y) ** 2 + (b.z - a.z) ** 2) ** 0.5
    depth = 0.0
    for f in model.frames.values():
        if f.type == "Beam" and top in (f.point_i, f.point_j):
            s = model.frame_sections.get(f.section)
            depth = max(depth, (s.t3 or 0.0) if s is not None else 0.0)
    return max(0.0, length - depth)


def end_length_lo(model, frame: str) -> float:
    """lo of ACI 318-19 18.7.5.1 (model units): the larger of the column's section depth (its
    larger side, a circle's diameter), 1/6 of its clear height and 450 mm."""
    L = model.units.factor("length")
    s = model.frame_sections.get(model.frames[frame].section)
    side = max((s.t3 or 0.0), (s.t2 or 0.0)) if s is not None else 0.0
    return max(side, clear_height(model, frame) / 6.0, LO_MIN / L)


def face_setbacks(model, below_sec: str, above_sec: str) -> Tuple[float, float]:
    """How far the faces of the column above are set back from those below (m), along local 2
    and local 3 (the two columns on one axis: half the difference of their sides; negative: the
    column above is larger)."""
    L = model.units.factor("length")
    a, b = model.frame_sections.get(below_sec), model.frame_sections.get(above_sec)
    if a is None or b is None:
        return 0.0, 0.0

    def sides(s):
        if s.shape == "Circular":
            return (s.t3 or 0.0) * L, (s.t3 or 0.0) * L
        return (s.t2 or 0.0) * L, (s.t3 or 0.0) * L
    (a2, a3), (b2, b3) = sides(a), sides(b)
    return (a2 - b2) / 2, (a3 - b3) / 2


def offset_notes(model, below: str, above: str, below_sec: str, above_sec: str, k: float, unit: str) -> List[str]:
    """What ACI 318-19 10.7.4 asks where the column above (``above``) is another size: a face
    set back less than 75 mm - the bars of the column below bent over at no more than 1 in 6,
    ties within 150 mm of the bends (10.7.4.1, 10.7.6.4); 75 mm or more - the bars stop at the
    floor and separate dowels lap with the bars above (10.7.4.2); larger above - dowels for its
    bars.  ``k``: model length -> ``unit``."""
    L = model.units.factor("length")
    out = []
    d2, d3 = face_setbacks(model, below_sec, above_sec)
    pairs = [("both sides", d2)] if abs(d2 - d3) < 1e-9 else [("local 2", d2), ("local 3", d3)]
    for axis, d in pairs:
        mm = abs(d) * 1000.0
        if abs(d) < 1e-6:
            continue
        shown = abs(d) / L * k
        if d < 0:
            out.append(f"{above} above larger by {shown:.3g} {unit} ({axis}): dowels from here")
        elif mm < 75 - 1e-6:
            out.append(f"{above} above set back {shown:.3g} {unit} ({axis}): bars bent 1 in 6 (rise {6 * shown:.3g} "
                       f"{unit}), ties within 150 mm of bends (ACI 318-19 10.7.4.1, 10.7.6.4)")
        else:
            out.append(f"{above} above set back {shown:.3g} {unit} ({axis}, \u2265 75 mm): bars stop, dowels "
                       f"(ACI 318-19 10.7.4.2)")
    return out


# ---------------------------------------------------------------------------- the checks
def column_problems(model) -> List[tuple]:
    """The problems of the columns' own bars: (severity, code, message, [frames])."""
    out = []
    for n, f in model.frames.items():
        r = own_bars(f)
        if r is None:
            continue
        if f.type != "Column":
            out.append(("warning", "REBAR_NOT_COLUMN", f"{f.type} {n} carries column bars: only columns take them "
                                                      "(Remove Rebar from Selection)", [n]))
            continue
        if not is_concrete_frame(model, n):
            out.append(("warning", "REBAR_SET_NOT_CONCRETE", f"Column {n} carries bars but its section {f.section} is "
                                                            "not concrete", [n]))
            continue
        lack = missing_data("Column", r, model.materials)
        if lack:
            out.append(("warning", "REBAR_SET_INCOMPLETE", f"Column {n}: no {', '.join(lack)}", [n]))
        for sz in sorted({r.bar_size, r.tie_size} - {""}):
            if sz not in model.rebar_sizes:
                out.append(("warning", "REBAR_MARK_SIZE", f"Column {n}: bar size {sz} is not defined (Define > "
                                                          "Reinforcing Bar Sizes)", [n]))
        for p in fit_problems(model, r, [f.section]):
            out.append(("warning", "REBAR_BARS_DONT_FIT", f"Column {n}: the bars do not fit - {p}", [n]))
        from .seismic import column_seismic_problems
        for p in column_seismic_problems(model, n, r):
            out.append(("warning", "REBAR_SEISMIC_SPACING", f"Column {n}: {p}", [n]))
    return out


def column_tag_conflicts(model) -> List[Tuple[str, List[str]]]:
    """Tags given to columns whose details (section or bars) differ: [(tag, [columns])]."""
    by: Dict[str, dict] = {}
    for n, f in model.frames.items():
        r = own_bars(f)
        if r is None or f.type != "Column" or not r.label:
            continue
        by.setdefault(r.label, {}).setdefault((f.section, _signature(r, _is_circular(model, n))), []).append(n)
    return [(t, [c for cs in d.values() for c in cs]) for t, d in sorted(by.items()) if len(d) > 1]


def _signature(r: ColumnReinforcement, circular: bool) -> tuple:
    bars = (r.bars_total,) if circular else (r.bars_2, r.bars_3)
    return (r.long_material, r.tie_material, round(r.cover, 9), round(r.aggregate, 9), r.bar_size) + bars + \
        (r.tie_size, r.tie_legs_2, r.tie_legs_3, round(r.tie_spacing, 9), round(r.tie_spacing_end, 9),
         round(r.end_length, 9) if r.tie_spacing_end else 0.0,
         round(getattr(r, "end_length_top", 0.0), 9) if r.tie_spacing_end else 0.0)


# ------------------------------------------------------------------------- copying the bars
def copy_to_columns(model, source: str, targets: Sequence[str]) -> dict:
    """The bars of column ``source`` given to each of ``targets`` of the same section size;
    {"done": [columns], "skipped": [(column, why)]}."""
    from .beam_rebar import same_size
    r = own_bars(model.frames[source])
    out = {"done": [], "skipped": []}
    if r is None:
        return out
    sec = model.frames[source].section
    for t in targets:
        if t == source or t not in model.frames:
            continue
        f = model.frames[t]
        if f.type != "Column":
            continue
        if not same_size(model, sec, f.section):
            out["skipped"].append((t, f"another size ({f.section}; the bars are of {sec})"))
            continue
        rr = copy.deepcopy(r)
        rr.label, rr.tag_locked = "", False
        f.rebar = rr
        f.reinforcement = None
        out["done"].append(t)
    return out


# ----------------------------------------------------------------------------- the tags
def auto_tag_columns(model, prefix: str = "C", by_floor: bool = False, first_floor: int = 1,
                     used: Optional[set] = None) -> int:
    """The tags of the columns for the drawings (2026-12-11): one tag for a column stack, base to
    top - the stacks with the same details storey by storey (section size, bars and ties) share
    one; C1, C2 ... from the smallest section up (then the least steel, then the place).  A
    locked tag in a stack is kept and given to the rest of it (and to the stacks with the same
    details).  ``by_floor`` is for the beams: a column's tag runs over its floors.  The number of
    columns whose tag changed."""
    import math
    have = {n for n, f in model.frames.items() if f.type == "Column" and own_bars(f) is not None}
    if not have:
        return 0
    sizes = model.rebar_sizes
    seen, stacks = set(), []
    for g in column_stacks(model):
        run = [n for n in g if n in have]
        if run:
            stacks.append(run)
            seen.update(run)
    stacks += [[n] for n in sorted(have - seen)]  # (a column off the stacks: alone)

    def one(n):
        f = model.frames[n]
        r = own_bars(f)
        sec = model.frame_sections.get(f.section)
        circ = getattr(sec, "shape", "") == "Circular"
        dims = (getattr(sec, "shape", ""), round(getattr(sec, "t3", 0) or 0, 9), round(getattr(sec, "t2", 0) or 0, 9))
        area = (math.pi * (sec.t3 or 0) ** 2 / 4 if circ else (sec.t2 or 0) * (sec.t3 or 0)) if sec is not None else 0.0
        nb = r.bars_total if circ else r.bar_count()
        steel = nb * (sizes[r.bar_size].area if r.bar_size in sizes else 0.0)
        return r, dims, area, steel, _signature(r, circ)
    info = []
    for run in stacks:
        parts = [one(n) for n in run]
        p = model.points.get(model.frames[run[0]].point_i)
        place = (round(p.z, 6), round(p.y, 6), round(p.x, 6)) if p is not None else (0, 0, 0)
        key = tuple((d, sg) for _r, d, _a, _s, sg in parts)
        info.append(([r for r, *_x in parts], key, parts[0][2], sum(x[3] for x in parts), place))
    info.sort(key=lambda t: (t[2], t[1], t[3], t[4]))
    groups: List[list] = []
    for t in info:
        for g in groups:
            if g[0][1] == t[1]:
                g.append(t)
                break
        else:
            groups.append([t])
    used = set(used or ())
    used |= {r.label for t in info for r in t[0] if r.tag_locked and r.label}
    i = 1
    changed = 0
    for g in groups:
        locked = [r.label for t in g for r in t[0] if r.tag_locked and r.label]
        if locked:
            tag = locked[0]
        else:
            while f"{prefix}{i}" in used:
                i += 1
            tag = f"{prefix}{i}"
            used.add(tag)
        for rs, *_rest in g:
            own = next((r.label for r in rs if r.tag_locked and r.label), None)  # (a stack's own lock)
            for r in rs:
                if not r.tag_locked and r.label != (own or tag):
                    r.label = own or tag
                    changed += 1
    return changed


# ---------------------------------------------------------- the columns' bars in a table
def column_rows(model) -> List[dict]:
    """A row for each column with bars, by place (story from the bottom, then y, x)."""
    L = model.units.factor("length")
    have = [n for n, f in model.frames.items() if f.type == "Column" and own_bars(f) is not None]

    def place(n):
        p = model.points.get(model.frames[n].point_i)
        return (p.z, p.y, p.x) if p is not None else (0, 0, 0)
    rows = []
    for n in sorted(have, key=place):
        f = model.frames[n]
        r = own_bars(f)
        circ = _is_circular(model, n)
        nb = r.bars_total if circ else r.bar_count()
        mm = L * 1000.0
        lay = (f"{nb} around" if circ else f"{nb} = {r.bars_2} on each local-2 face x {r.bars_3} on each local-3 face")
        legs = "" if circ else f" {r.tie_legs_2}x{r.tie_legs_3} legs (local 2 x 3)"
        from .seismic import column_end_ties
        se, lb, lt = column_end_ties(model, n, r)  # (the closer ties at the ends: seismic detailing)
        over = f"{lb * mm:.0f}" if abs(lb - lt) < 1e-9 else f"{lb * mm:.0f} bottom / {lt * mm:.0f} top"
        bars = (f"{nb}-{r.bar_size} ({lay}); ties {r.tie_size}{legs} @{r.tie_spacing * mm:.0f}" +
                (f", ends @{se * mm:.0f} over {over}" if se else "") +
                f"; cover {r.cover * mm:.0f}; {r.long_material or '-'} / {r.tie_material or '-'} [mm]")
        rows.append({"kind": "Column", "column": n, "frames": [n], "tag": r.label, "locked": bool(r.locked),
                     "story": str(f.story or ""), "sections": f.section, "bars": bars,
                     "lap": lengths_text(set_lengths(model, "Column", r, [f.section]), 1000.0, "mm", "Column")})
    return rows


# ---------------------------------------------------- the column rebar sets of earlier versions
def convert_column_sets(model) -> dict:
    """Column rebar sets (before 2026-12-09) become each column's own bars - the set's bars,
    ties, materials, cover, status and tag; no bar is changed.  The columns then carry no set and
    the column sets are removed.  {"columns": number, "sets": [names]}."""
    table = model.design.column_reinforcement
    out = {"columns": 0, "sets": sorted(table)}
    for n, f in model.frames.items():
        if f.type != "Column" or not f.reinforcement:
            continue
        sr = table.get(f.reinforcement)
        if sr is not None:
            r = ColumnRebar(**{k: copy.deepcopy(getattr(sr, k)) for k in sr.__dataclass_fields__
                               if k not in ("name", "auto_name", "notes")})
            f.rebar = r
            out["columns"] += 1
        f.reinforcement = None
    table.clear()
    from .rebar_defaults import mark_own_covers
    mark_own_covers(model, {n for n, f in model.frames.items() if isinstance(f.rebar, ColumnRebar)})
    return out
