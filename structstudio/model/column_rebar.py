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
import math
from dataclasses import dataclass, field

from .base import q, qlist
from typing import Dict, List, Optional, Sequence, Tuple

from .reinforcement import is_round  # noqa: E402  (2026-12-16)
from .reinforcement import (ColumnReinforcement, column_bars_text, column_layout_text, column_stacks,
                            column_bar_counts, column_clear_gaps, column_pattern_count, column_pattern_on,
                            column_steel_area, fit_problems, is_concrete_frame, lengths_text, missing_data,
                            set_lengths)

# the length of the closer ties at a column's ends: lo of ACI 318-19 18.7.5.1 (special moment
# frames) - the larger of the column's depth, 1/6 of its clear height and 450 mm
LO_MIN = 0.450  # m


@dataclass
class FreeBar:
    """(2026-12-13) A longitudinal bar placed by hand: its centre from the centre of the section,
    ``y2`` along local 2 and ``y3`` along local 3 (model length units), and its size ("" = the
    column's bar size)."""

    y2: float = q("length", 0.0)
    y3: float = q("length", 0.0)
    size: str = ""


@dataclass
class FreeTie:
    """(2026-12-13) A tie drawn by hand round bars of the column: the centres of the bars it holds
    (``y2``, ``y3`` from the centre of the section, model length units), in order; ``closed``: a
    hoop round them (3 or more), else a cross tie from the first bar to the second.  Its size is
    the column's tie size."""

    y2: List[float] = qlist("length", list)
    y3: List[float] = qlist("length", list)
    closed: bool = False


@dataclass
class ColumnRebar(ColumnReinforcement):
    """A column's own bars and ties (the fields of :class:`ColumnReinforcement`; no name).

    (2026-12-13) The bars on the faces / around (``bars_2``, ``bars_3`` / ``bars_total`` of
    ``bar_size``) are the *pattern*; ``free_bars`` are bars placed by hand, with it (the bars
    round the faces and some in the middle) or without it (``pattern`` off: only the bars placed
    by hand)."""

    name: str = ""
    cover_own: bool = False  # the cover overridden here (else the project's: rebar_defaults)
    # (2026-12-09) the closer ties' length at the top end (``end_length``: at the bottom); 0 at
    # either - lo, the standard (ACI 318-19 18.7.5.1 / 18.4.3.3)
    end_length_top: float = q("length", 0.0)
    pattern: bool = True
    free_bars: List[FreeBar] = field(default_factory=list)
    free_ties: List[FreeTie] = field(default_factory=list)

    def bar_count(self, circular: bool = False) -> int:
        """All the longitudinal bars: the pattern's (when on) and those placed by hand."""
        return (super().bar_count(circular) if self.pattern else 0) + len(self.free_bars)


COLUMN_REBAR_TYPES = (FreeBar, FreeTie, ColumnRebar)


def own_bars(frame) -> Optional[ColumnRebar]:
    r = getattr(frame, "rebar", None)
    return r if isinstance(r, ColumnReinforcement) else None


def _is_circular(model, frame: str) -> bool:
    return is_round(model.frame_sections.get(model.frames[frame].section))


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
        """(the side along local 2, the side along local 3): t3 is the depth - along local 2 -
        and t2 the width, along local 3 (DS07: they were given the other way round, and a
        column 600 -> 400 deep was said to step back along local 3)."""
        if is_round(s):
            return (s.t3 or 0.0) * L, (s.t3 or 0.0) * L
        return (s.t3 or 0.0) * L, (s.t2 or 0.0) * L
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
    fa = model.frames.get(above)
    if fa is not None and (own_bars(fa) is None or not is_concrete_frame(model, above)):
        # (a steel column or one without bars above: there are no bars to bend over to or to
        # give dowels for - the bars below end in the floor and the splice says so; RD04,
        # 2026-12-12: both lines were shown for a steel column above)
        return out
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


# ------------------------------------------------------------------- the splice at a floor
def _splice_data(model, frame: str, r):
    """Return the active sizes and development rows, or None if any end is unresolved."""
    circular = _is_circular(model, frame)
    if column_pattern_on(r) and not column_pattern_count(r, circular):
        return None
    counts = column_bar_counts(r, circular)
    if not counts or any(not size or size not in model.rebar_sizes or n < 1 for size, n in counts.items()):
        return None
    if column_pattern_on(r):
        # The tie diameter determines the pattern coordinates. A missing tie
        # size cannot be approximated by zero when locating a splice.
        tie = model.rebar_sizes.get(r.tie_size)
        if tie is None or not 0 < tie.diameter < math.inf:
            return None
    rows = {x["size"]: x["bottom"] for x in set_lengths(model, "Column", r, [model.frames[frame].section])}
    for name in counts:
        row = rows.get(name)
        if not row or not 0 < model.rebar_sizes[name].diameter < math.inf or not 0 < row["ld"] < math.inf:
            return None
        if row["lap"] is not None and not 0 < row["lap"] < math.inf:
            return None
    return counts, rows


def mechanical_needed(model, lower: str, upper: str, lo, up) -> bool:
    """Use the same no-lap decision in the joint geometry as in column_splice.

    This function never calls the pairing code. Missing data are reported by
    column_splice as unresolved, not an instruction to use a mechanical splice.
    """
    if lo is None or up is None or not is_concrete_frame(model, upper):
        return False
    a = _splice_data(model, lower, lo)
    b = _splice_data(model, upper, up)
    if a is None or b is None:
        return False
    return any(not rows[size]["lap"] for counts, rows in (a, b) for size in counts)


def _no_pairs(model, lower: str, upper: str, lo, up, out: dict) -> None:
    """End indices in pattern-then-hand order, even if a diameter is unknown."""
    nl, nu = (r.bar_count(_is_circular(model, n)) for n, r in ((lower, lo), (upper, up)))
    out.update(matched=0, paired_lower=[], paired_upper=[], lower_only=nl, upper_only=nu,
               unpaired_lower=list(range(nl)), unpaired_upper=list(range(nu)), size_conflicts=[])


def column_splice(model, lower: str, upper: Optional[str], r_lower=None, r_upper=None) -> dict:
    """How the bars of column ``lower`` go on into the column ``upper`` on it (ACI 318-19):

    {"kind": "lap" - a tension lap splice of ``length`` (m) starting ``start`` (m) above the
             floor; "mechanical" - no lap is permitted (a bar above No. 36, 25.5.1.1): the bars
             meet at the floor in mechanical or welded splices; "hook" - no bars to go on with
             (no column above, one that is not concrete, one without bars): the bars are
             turned into the floor; "none" - the lengths are not known (no f'c, fy or size),
     "length", "start", "sizes": (below, above), "rule": what gave the length,
     "notes": [..], "problems": [..]}.

    Bars of two sizes: the greater of ld of the larger bar and the lap of the smaller
    (25.5.2.2).  Special moment frames (seismic detailing on): the lap lies in the centre half
    of the clear height of the column above, about its middle (18.7.4.4) - a lap longer than
    that half is a problem.  The lengths are the project's (set_lengths: the standard, or by
    hand in Project Settings); a lap given by hand for a bar that may not be lapped is used and
    said.  ``r_lower`` / ``r_upper``: bars other than the columns' own (a window, before OK)."""
    from .seismic import frame_kind, seismic_on
    L = model.units.factor("length")
    out = {"kind": "hook", "length": 0.0, "start": 0.0, "sizes": ("", ""), "rule": "", "notes": [], "problems": []}
    lo = r_lower if r_lower is not None else own_bars(model.frames[lower])
    if lo is None:
        out["kind"] = "none"
        return out
    out["sizes"] = (lo.bar_size, "")
    if upper is None or upper not in model.frames:
        return out
    up = r_upper if r_upper is not None else own_bars(model.frames[upper])
    if not is_concrete_frame(model, upper):
        out["notes"].append(f"{upper} above is not concrete: bars end in the floor")
        return out
    if up is None:
        out["notes"].append(f"{upper} above has no bars: bars end in the floor")
        return out
    # A hand-only cage can have a saved pattern size which is not used by
    # any of its bars. Work from the sizes actually present at each end.
    sizes = model.rebar_sizes
    primary, extra, table = [], [], {}
    for r, frame in ((lo, lower), (up, upper)):
        data = _splice_data(model, frame, r)
        if data is None:
            out["kind"] = "none"
            _no_pairs(model, lower, upper, lo, up, out)
            out["problems"].append(f"Check bars, pattern, tie size and development data of {frame}. "
                                   "Splice unresolved. No sleeve shown.")
            return out
        names, rows = data
        table[frame] = rows
        # An inactive pattern is not a primary bar. An empty manual size
        # has already inherited r.bar_size in column_bar_counts. Otherwise
        # changing that hidden field must never change the joint length.
        pattern = column_pattern_on(r)
        name = r.bar_size if pattern else max(names, key=lambda s: (sizes[s].diameter, s))
        primary.append((name, rows[name]))
        # In a mixed hand-only cage, every size is hand-placed. Include
        # even the representative size in the common lap check below.
        mixed = not pattern and len(names) > 1
        extra.extend((s, frame, rows[s]) for s in sorted(names) if s != name or mixed)
    (s_lo, a), (s_up, b) = primary
    out["sizes"] = (s_lo, s_up)
    da = sizes[s_lo].diameter * L
    db = sizes[s_up].diameter * L
    all_sizes = primary + [(s, d) for s, _, d in extra]
    for size, d in dict(all_sizes).items():
        if d.get("lap_not_permitted") and d.get("lap_note"):
            out["problems"].append(f"{size}: lap by hand - {d['lap_note']}")
    barred = [(size, d) for size, d in all_sizes if not d["lap"]]
    if barred:
        size, d = barred[0]
        out["kind"] = "mechanical"
        out["rule"] = (f"mechanical or welded splice, no lap above No. 36 ({size}: ACI 318-19 25.5.1.1)"
                       if "25.5.1.1" in (d["lap_note"] or "") else f"{size}: {d['lap_note'] or 'no lap'}")
        out["notes"].append(out["rule"])
        out["notes"].append("Bar alignment only. Verify splice strength and location "
                            "(ACI 318-19 10.7.5.1, 25.5.7).")
        if seismic_on(model) and frame_kind(model) == "special":
            out["notes"].append("Special frame: check splice type, grade and joint exclusion zones "
                                "(ACI 318-19 18.7.4.4, 18.2.7, 18.2.8).")
        _match_bars(model, lower, upper, lo, up, out)
        return out
    out["kind"] = "lap"
    # Include all hand bars when displaying each column's own governing lap.
    out["own"] = tuple(max([data["lap"]] + [d["lap"] for _, n, d in extra if n == frame])
                       for frame, data in ((lower, a), (upper, b)))
    if abs(da - db) < 1e-9:
        out["length"] = max(a["lap"], b["lap"])
        if abs(a["lap"] - b["lap"]) > 1e-6:
            # (one size, two concretes or steels: the longer lap is the joint's - said, with
            # whose it is, where the shorter one could be read alone - RD03, 2026-12-12)
            out["governs"] = upper if b["lap"] > a["lap"] else lower
            out["rule"] = f"lap of {out['governs']} governs"
    else:
        (s_small, small), (s_large, large) = primary if da < db else reversed(primary)
        out["length"] = max(large["ld"], small["lap"])
        ctl = f"ld of {s_large}" if large["ld"] >= small["lap"] else f"lap of {s_small}"
        out["rule"] = f"{ctl} governs (ACI 318-19 25.5.2.2)"
    if extra:
        # Bars placed by hand (14 Dec 2026): each lap as ACI 318-19 25.5.2.2 asks of the two bars
        # that meet - one size: its lap; two sizes: the greater of ld of the larger and the lap of
        # the smaller.  A bar with no bar in line on the other side is taken with the longest of
        # the bars there.  (It was each hand bar's own lap: DB32 to DB16 1,849.8 mm for 1,422.9.)
        need = _hand_laps(model, lower, upper, lo, up, table)
        if need is not None:
            length, rule, governs = need
            out["length"], out["rule"] = length, rule
            if governs:
                out["governs"] = governs
            else:
                out.pop("governs", None)
    if seismic_on(model) and frame_kind(model) == "special":
        half = clear_height(model, upper) * L / 2.0
        out["start"] = max(0.0, half - out["length"] / 2.0)
        out["notes"].append("lap about the middle of the storey above (ACI 318-19 18.7.4.4)")
        if out["length"] > half + 1e-6:
            out["problems"].append(f"lap {out['length'] * 1000:.0f} > half the clear height {half * 1000:.0f} mm "
                                   "(ACI 318-19 18.7.4.4)")
    return out


def _pair_lap(model, a, b):
    """The lap of two bars that meet, ``a`` / ``b`` = (size, development row, frame): one size -
    the longer of their laps; two sizes - the greater of ld of the larger and the lap of the
    smaller (ACI 318-19 25.5.2.2).  (length, rule, frame whose length governs or None)."""
    D = model.rebar_sizes
    (s1, d1, f1), (s2, d2, f2) = a, b
    if abs(D[s1].diameter - D[s2].diameter) < 1e-12:
        (s, d, f) = a if d1["lap"] >= d2["lap"] else b
        if abs(d1["lap"] - d2["lap"]) > 1e-6:  # (one size, two concretes or steels: whose lap)
            return d["lap"], f"lap of {s} ({f}) governs", f
        return d["lap"], f"lap of {s}", None
    (sl, large, fl), (ss, small, fs) = (a, b) if D[s1].diameter > D[s2].diameter else (b, a)
    if large["ld"] >= small["lap"]:
        return large["ld"], f"ld of {sl} governs (ACI 318-19 25.5.2.2)", fl
    return small["lap"], f"lap of {ss} governs (ACI 318-19 25.5.2.2)", fs


def _hand_laps(model, lower: str, upper: str, lo, up, table: dict):
    """The joint's lap with bars placed by hand: the longest that a pair of bars meeting there
    asks (``_pair_lap``).  Pairs are the bars on one line (as the 3-D bars place them, sizes
    alike or not); a bar with no bar in line is taken with each size on the other side (the
    longest of those).  None when the bars' places are not known (the caller keeps its own)."""
    try:
        from ..app.rebar_3d import column_bars, column_joint
    except ImportError:
        return None
    secs = [model.frame_sections.get(model.frames[n].section) for n in (lower, upper)]
    if any(sec is None for sec in secs):
        return None
    bars = [[s for _, _, s in column_bars(model, r, sec)] for r, sec in ((lo, secs[0]), (up, secs[1]))]
    if not bars[0] or not bars[1] or any(s not in table[f] for f, b in zip((lower, upper), bars) for s in b):
        return None
    j = column_joint(model, lower, upper, r_lower=lo, r_upper=up, mechanical=False)
    met = []
    if j is not None:
        met = list(j["pairs"]) + list(j["size_conflicts"])
    seen_lo = {i for i, _ in met}
    seen_up = {k for _, k in met}
    combos = {(bars[0][i], bars[1][k]) for i, k in met}
    combos |= {(bars[0][i], t) for i in range(len(bars[0])) if i not in seen_lo for t in set(bars[1])}
    combos |= {(s, bars[1][k]) for k in range(len(bars[1])) if k not in seen_up for s in set(bars[0])}
    best = None
    for s, t in sorted(combos):
        got = _pair_lap(model, (s, table[lower][s], lower), (t, table[upper][t], upper))
        if best is None or got[0] > best[0] + 1e-12:
            best = got
    if best is None:
        return None
    return best


def _match_bars(model, lower: str, upper: str, lo, up, out: dict) -> None:
    """A mechanical splice: which bars below have a bar above on their line (where the bars
    really lie - the 3-D bars' own places).  The counts into ``out`` and, where a bar has no
    partner, a problem: its end is to be detailed (CD02, 2026-12-12)."""
    _no_pairs(model, lower, upper, lo, up, out)
    try:
        from ..app.rebar_3d import JOINT_TOL, column_bars, column_joint
    except ImportError:
        out["problems"].append("Cannot check bar axes. No sleeve shown.")
        return
    j = column_joint(model, lower, upper, r_lower=lo, r_upper=up, mechanical=True)
    if j is None:
        out["problems"].append("Missing joint geometry. No sleeve shown.")
        return
    n_lo, n_up = len(j["lower"]), len(j["upper"])
    out["matched"], out["lower_only"], out["upper_only"] = len(j["pairs"]), len(j["lower_only"]), len(j["upper_only"])
    out["paired_lower"] = [i for i, _ in j["pairs"]]
    out["paired_upper"] = [k for _, k in j["pairs"]]
    out["unpaired_lower"] = j["lower_only"]
    out["unpaired_upper"] = j["upper_only"]
    out["size_conflicts"] = j["size_conflicts"]
    out["notes"].append(f"{len(j['pairs'])} of {n_lo} bars in line with a bar of {upper}")
    problems = out["problems"]
    if not n_lo or not n_up:
        problems.append("Missing longitudinal bars at this joint. No sleeve shown.")
    if j["invalid_sizes"]:
        problems.append("Undefined bar diameter. No sleeve shown at affected ends.")
    if j["ambiguous"]:
        problems.append("Duplicate bar axes are ambiguous. No sleeve shown at affected ends.")
    if j["inclined"]:
        out["inclined"] = True
        out["notes"].append("Inclined bars. Verify splice orientation and clearance.")
    if not j["parallel"]:
        problems.append("Bar direction changes at this joint. No straight sleeve shown.")
    # A coincident axis can still need a separately specified transition.
    # Do not describe these ends as offset or as having no bar on that line.
    conflict_lo = {i for i, _ in j["size_conflicts"]}
    conflict_up = {k for _, k in j["size_conflicts"]}
    if conflict_lo:
        bars_lo, bars_up = [column_bars(model, cage, model.frame_sections[model.frames[n].section])
                            for n, cage in ((lower, lo), (upper, up))]
        by_size = {}
        for i, k in j["size_conflicts"]:
            pair = (bars_lo[i][2], bars_up[k][2])
            by_size.setdefault(pair, []).append(f"{i + 1}/{k + 1}")
        for (a, b), ends in by_size.items():
            problems.append(f"Different bar diameters {lower} {a} / {upper} {b} at ends {', '.join(ends)}. "
                            "No straight sleeve shown. Specify a transition detail.")
    offset = ""
    gaps = [g for g in j["unpaired_gaps"] if g > 0.]
    if gaps:
        lo_mm, hi_mm = min(gaps) * 1000., max(gaps) * 1000.
        values = f"{lo_mm:.6g}" if f"{lo_mm:.6g}" == f"{hi_mm:.6g}" else f"{lo_mm:.6g} to {hi_mm:.6g}"
        # A small but real offset used to draw a complete straight joint.
        what = "Bar end offset" if min(gaps) <= JOINT_TOL else "Nearest bar end gaps"
        offset = f". {what} {values} mm. No straight sleeve at unmatched ends."
    for ends, total, frame, side, action in (
            (set(j["lower_only"]) - conflict_lo, n_lo, lower, "above", "end"),
            (set(j["upper_only"]) - conflict_up, n_up, upper, "below", "start")):
        unmatched = len(ends)
        if unmatched:
            noun = "bar" if total == 1 else "bars"
            verb = "has" if unmatched == 1 else "have"
            where = f"it {action}s" if unmatched == 1 else f"they {action}"
            numbers = ", ".join(str(i + 1) for i in sorted(ends))
            problems.append(f"{unmatched} of {total} {noun} of {frame} {verb} no bar {side} in line: "
                            f"detail where {where}. Ends {frame} [{numbers}]" + offset)


def splice_details(model, lower: str, upper: str) -> Optional[dict]:
    """Everything about the joint of column ``lower`` with ``upper`` on it that a reader of
    the table or of the window would otherwise piece together from two rows (P-I,
    2026-12-12): the splice of :func:`column_splice` and with it

    "members": (lower, upper), "materials": for each the concrete of its section with f'c and
    the steel of its bars with fy (MPa), "exact": the length before any rounding (m), "own":
    each column's own lap, "room": the height the lap may take (m) with "room_rule" (special
    frames: half the clear height of the column above, ACI 318-19 18.7.4.4; else None: no
    limit of this kind; other frames: the clear height above - the storey itself, said as
    such), "in_line" / "lower_alone" / "upper_alone": the bars below with a bar
    above on their line and those without one, each as (y2, y3) in metres in its own
    column's section (where the bars really lie - the 3-D bars' places).  None: no joint."""
    if lower not in model.frames or upper not in model.frames:
        return None
    lo, up = own_bars(model.frames[lower]), own_bars(model.frames[upper])
    if lo is None:
        return None
    from .seismic import frame_kind, seismic_on
    L = model.units.factor("length")
    sp = column_splice(model, lower, upper)
    out = dict(sp)
    out["members"] = (lower, upper)
    out["exact"] = sp["length"]

    def mats(frame, r):
        # Nominal design area and spacing inside this one cage. Never sum a
        # known subset and present it as the area of a whole incomplete cage.
        circ = _is_circular(model, frame)
        counts = column_bar_counts(r, circ) if r is not None else {}
        sizes = model.rebar_sizes
        complete = bool(counts) and all(s in sizes and n > 0 and 0 < sizes[s].diameter < math.inf
                                        for s, n in counts.items())
        area, gap = None, None
        if complete:
            if all(0 < sizes[s].area < math.inf for s in counts):
                area = column_steel_area(r, sizes, circ) * L * L
            tie = sizes.get(r.tie_size)
            if not column_pattern_on(r) or (tie is not None and 0 < tie.diameter < math.inf):
                gaps = column_clear_gaps(model, r, model.frames[frame].section)
                if gaps and all(math.isfinite(g) for g in gaps):
                    gap = min(gaps)
        sec = model.frame_sections.get(model.frames[frame].section)
        cm = model.materials.get(sec.material) if sec is not None else None
        sm = model.materials.get(r.long_material) if r is not None else None
        to_mpa = model.units.factor("stress") / 1e6
        return {"concrete": getattr(cm, "name", ""), "fc": (cm.fc or 0.0) * to_mpa if cm is not None and cm.fc else 0.0,
                "steel": getattr(sm, "name", ""), "fy": (sm.fy or 0.0) * to_mpa if sm is not None and sm.fy else 0.0,
                "size": next(iter(counts), ""), "bar_count": sum(counts.values()), "size_counts": counts,
                "steel_area_m2": area, "min_clear_m": gap}
    out["materials"] = (mats(lower, lo), mats(upper, up))
    if sp["kind"] in ("mechanical", "lap"):
        for material, size in zip(out["materials"], sp["sizes"]):
            material["size"] = size
    out["room"], out["room_rule"] = None, ""
    if sp["kind"] == "lap" and seismic_on(model) and frame_kind(model) == "special":
        out["room"] = clear_height(model, upper) * L / 2.0
        out["room_rule"] = "half the clear height above (ACI 318-19 18.7.4.4)"
    elif sp["kind"] == "lap":
        # other frames: no rule of that kind - what there is, is the storey itself
        out["room"] = clear_height(model, upper) * L
        out["room_rule"] = "the clear height above (the storey itself; no code limit of this kind for this frame)"
    out["in_line"], out["lower_alone"], out["upper_alone"] = [], [], []
    if up is not None and is_concrete_frame(model, upper):
        try:
            from ..app.rebar_3d import column_bar_xy, column_joint
        except ImportError:
            return out
        j = column_joint(model, lower, upper, mechanical=sp["kind"] == "mechanical")
        if j is not None:
            xy_lo = column_bar_xy(model, lo, model.frame_sections[model.frames[lower].section])
            xy_up = column_bar_xy(model, up, model.frame_sections[model.frames[upper].section])
            if sp["kind"] == "none":
                out["lower_alone"], out["upper_alone"] = xy_lo, xy_up
            else:
                out["in_line"] = [(xy_lo[i], xy_up[k]) for i, k in j["pairs"]]
                out["lower_alone"] = [xy_lo[i] for i in j["lower_only"]]
                out["upper_alone"] = [xy_up[k] for k in j["upper_only"]]
    return out


def splice_detail_lines(d: dict, k: float = 1000.0, unit: str = "mm") -> List[str]:
    """:func:`splice_details` in short lines (a tooltip, a table's cell)."""
    lower, upper = d["members"]
    (a, b) = d["materials"]
    lines = [f"{lower}: {a['size']}, {a['steel'] or '-'} fy {a['fy']:.0f} MPa, {a['concrete'] or '-'} f'c {a['fc']:.0f} MPa"]
    if b["size"]:
        lines.append(f"{upper}: {b['size']}, {b['steel'] or '-'} fy {b['fy']:.0f} MPa, "
                     f"{b['concrete'] or '-'} f'c {b['fc']:.0f} MPa")
    for frame, props in zip((lower, upper), (a, b)):
        if not props.get("bar_count"):
            continue
        area, gap = props["steel_area_m2"], props["min_clear_m"]
        area_text = f"{area * 1e6:.8g} mm²" if area is not None else "unknown"
        gap_text = f"{gap * 1000:.8g} mm" if gap is not None else "n/a"
        sizes = " + ".join(f"{n}-{s or '?'}" for s, n in props["size_counts"].items())
        lines.append(f"{frame}: {sizes}, As {area_text}, min clear in this cage {gap_text}")
    if d["kind"] == "lap":
        exact = d["exact"] * 1000.0
        lines.append(f"lap {exact:.3f} mm before rounding" + (f" - {d['rule']}" if d["rule"] else ""))
        own = d.get("own")
        if own:
            lines.append(f"alone: {lower} {own[0] * 1000:.0f} mm, {upper} {own[1] * 1000:.0f} mm")
        if d["room"] is not None:
            lines.append(f"room {d['room'] * 1000:.0f} mm: {d['room_rule']}")
    elif d["kind"] == "mechanical":
        lines.append(d["rule"])
    lines += [n for n in d["notes"] if n not in lines and n != d["rule"]]
    lines += [n for n in d["problems"] if n not in lines]
    if d["kind"] == "lap":
        lines.append(f"Lap geometry is schematic. {len(d['in_line'])} nominal axes coincide at the floor. "
                     "Check bar offsets and clearance throughout the lap.")
    n_pairs = len(d["in_line"])
    if n_pairs or d["lower_alone"] or d["upper_alone"]:
        lines.append(f"bars in line {n_pairs}; alone below {len(d['lower_alone'])}, above {len(d['upper_alone'])}")
    return lines


def splice_length_text(v: float, k: float = 1000.0, unit: str = "mm") -> str:
    return (f"{v * k:.0f}" if k >= 100 else f"{v * k:.3g}") + f" {unit}"


def splice_text(sp: dict, k: float = 1000.0, unit: str = "mm") -> str:
    """A splice of :func:`column_splice` in a line ("" where there is nothing to say)."""
    if sp["kind"] == "lap":
        text = f"lap {splice_length_text(sp['length'], k, unit)}" + (f", {sp['rule']}" if sp["rule"] else "")
        own = sp.get("own")
        if sp.get("governs") and own:  # (the other column's own, shorter lap: whose it is)
            text += f" ({splice_length_text(min(own), k, unit)} in the other column alone)"
        return text
    if sp["kind"] == "mechanical":
        if "matched" in sp:
            n = sp["matched"]
            return f"{sp['rule']}; {n} {'bar' if n == 1 else 'bars'} in line"
        return sp["rule"]
    return "; ".join(sp["notes"])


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
        active = set(column_bar_counts(r, _is_circular(model, n))) | {r.tie_size}
        for sz in sorted(active - {""}):
            if sz not in model.rebar_sizes:
                out.append(("warning", "REBAR_MARK_SIZE", f"Column {n}: bar size {sz} is not defined (Define > "
                                                          "Reinforcing Bar Sizes)", [n]))
        for p in fit_problems(model, r, [f.section]):
            out.append(("warning", "REBAR_BARS_DONT_FIT", f"Column {n}: the bars do not fit - {p}", [n]))
        from .seismic import column_seismic_problems
        for p in column_seismic_problems(model, n, r):
            out.append(("warning", "REBAR_SEISMIC_SPACING", f"Column {n}: {p}", [n]))
        from .reinforcement import composite_column_problems  # (2026-12-16: encased composite, AISC 360)
        for p in composite_column_problems(model, r, f.section):
            out.append(("warning", "REBAR_COMPOSITE", f"Column {n}: {p}", [n]))
        from .reinforcement import column_spiral_problems  # (2026-12-16: a spiral, ACI 318-19 25.7.3)
        for p in column_spiral_problems(model, r, f.section):
            out.append(("warning", "REBAR_SPIRAL", f"Column {n}: {p}", [n]))
    above = {}
    for g in column_stacks(model):
        above.update(zip(g, g[1:]))
    for n, f in model.frames.items():
        if own_bars(f) is None or f.type != "Column" or n not in above or not is_concrete_frame(model, n):
            continue
        sp = column_splice(model, n, above[n])
        for p in sp["problems"]:
            out.append(("warning", "REBAR_COLUMN_SPLICE", f"Column {n} to {above[n]}: {p}", [n, above[n]]))
    return out


def _section_dims(model, frame: str) -> tuple:
    sec = model.frame_sections.get(model.frames[frame].section)
    return (getattr(sec, "shape", ""), round(getattr(sec, "t3", 0) or 0, 9), round(getattr(sec, "t2", 0) or 0, 9))


def column_tag_conflicts(model) -> List[Tuple[str, List[str]]]:
    """Tags given to column stacks whose details differ: [(tag, [columns])].  A tag names a
    column stack, base to top (as Auto Tag gives it): the storeys of one stack may differ, two
    stacks share a tag only with the same details storey by storey (section size, bars, ties)."""
    have = {n for n, f in model.frames.items() if f.type == "Column" and own_bars(f) is not None and own_bars(f).label}
    if not have:
        return []
    runs, seen = [], set()
    for g in column_stacks(model):
        for tag in dict.fromkeys(own_bars(model.frames[n]).label for n in g if n in have):
            run = [n for n in g if n in have and own_bars(model.frames[n]).label == tag]
            runs.append((tag, run))
            seen.update(run)
    runs += [(own_bars(model.frames[n]).label, [n]) for n in sorted(have - seen)]  # (off the stacks: alone)
    by: Dict[str, dict] = {}
    for tag, run in runs:
        key = tuple((_section_dims(model, n), _signature(own_bars(model.frames[n]), _is_circular(model, n)))
                    for n in run)
        by.setdefault(tag, {}).setdefault(key, []).extend(run)
    return [(t, [c for cs in d.values() for c in cs]) for t, d in sorted(by.items()) if len(d) > 1]


def _signature(r: ColumnReinforcement, circular: bool) -> tuple:
    bars = (r.bars_total,) if circular else (r.bars_2, r.bars_3)
    if not getattr(r, "pattern", True):
        bars = ("free",)
    free = getattr(r, "free_bars", None) or []
    if free:  # (2026-12-13: the bars placed by hand are details too - in any order)
        bars += tuple(sorted((round(b.y2, 9), round(b.y3, 9), b.size or r.bar_size) for b in free))
    ties = getattr(r, "free_ties", None) or []
    if ties:
        bars += tuple(sorted((t.closed,) + tuple(round(v, 9) for v in t.y2) + tuple(round(v, 9) for v in t.y3)
                             for t in ties))
    return (r.long_material, r.tie_material, round(r.cover, 9), round(r.aggregate, 9), r.bar_size) + bars + \
        (r.tie_size, r.tie_legs_2, r.tie_legs_3, round(r.tie_spacing, 9), round(r.tie_spacing_end, 9),
         round(r.end_length, 9) if r.tie_spacing_end else 0.0,
         round(getattr(r, "end_length_top", 0.0), 9) if r.tie_spacing_end else 0.0) + \
        ((r.ties_kind,) if getattr(r, "ties_kind", "") else ()) + \
        ((round(r.spiral_end_turns, 9), r.spiral_splice, round(r.spiral_lap, 9), r.spiral_lap_hooked,
          r.spiral_epoxy, r.spiral_wire) if getattr(r, "ties_kind", "") == "spiral" else ())


# ------------------------------------------------------------------------- copying the bars
def copy_to_columns(model, source: str, targets: Sequence[str]) -> dict:
    """The bars of column ``source`` given to each of ``targets`` of the same section size and
    of a concrete material; {"done": [columns], "skipped": [(column, why)]}."""
    from .beam_rebar import same_size
    from .reinforcement import not_concrete_reason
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
        why = not_concrete_reason(model, t)
        if why:  # (before anything is written: a steel or aluminium member never gets bars, CD07)
            out["skipped"].append((t, why))
            continue
        if not same_size(model, sec, f.section):
            out["skipped"].append((t, f"another size ({f.section}; the bars are of {sec})"))
            continue
        rr = copy.deepcopy(r)
        # the tag is the stack's name, not the bars': the column keeps its own (or takes the
        # one of its stack), so a stack is never left with two tags
        old = own_bars(f)
        if old is not None and old.label:
            rr.label, rr.tag_locked = old.label, old.tag_locked
        else:
            mates = [own_bars(model.frames[c]) for g in column_stacks(model, [t]) for c in g if c != t]
            mates = [x for x in mates if x is not None and x.label]
            mate = next((x for x in mates if x.tag_locked), mates[0] if mates else None)
            rr.label, rr.tag_locked = (mate.label, mate.tag_locked) if mate is not None else ("", False)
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
        circ = is_round(sec)
        dims = (getattr(sec, "shape", ""), round(getattr(sec, "t3", 0) or 0, 9), round(getattr(sec, "t2", 0) or 0, 9))
        area = (math.pi * (sec.t3 or 0) ** 2 / 4 if circ else (sec.t2 or 0) * (sec.t3 or 0)) if sec is not None else 0.0
        steel = column_steel_area(r, sizes, circ)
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
    above = {}
    for g in column_stacks(model, have):
        above.update(zip(g, g[1:]))
    for n in sorted(have, key=place):
        f = model.frames[n]
        r = own_bars(f)
        circ = _is_circular(model, n)
        mm = L * 1000.0
        lay = column_layout_text(r, circ, mm)
        legs = "" if circ else f" {r.tie_legs_2}x{r.tie_legs_3} legs (local 2 x 3)"
        from .seismic import column_end_ties
        se, lb, lt = column_end_ties(model, n, r)  # (the closer ties at the ends: seismic detailing)
        over = f"{lb * mm:.0f}" if abs(lb - lt) < 1e-9 else f"{lb * mm:.0f} bottom / {lt * mm:.0f} top"
        bars = (f"{column_bars_text(r, circ)} ({lay}); ties {r.tie_size}{legs} @{r.tie_spacing * mm:.0f}" +
                (f", ends @{se * mm:.0f} over {over}" if se else "") +
                f"; cover {r.cover * mm:.0f}; {r.long_material or '-'} / {r.tie_material or '-'} [mm]")
        lap = lengths_text(set_lengths(model, "Column", r, [f.section]), 1000.0, "mm", "Column")
        if n in above:  # (how the bars go on into the column above, where that is not their own lap)
            sp = column_splice(model, n, above[n])
            if sp["kind"] != "lap" or sp["sizes"][0] != sp["sizes"][1] or sp["problems"] or sp.get("governs"):
                info = [splice_text(sp)] + sp["problems"]
                if sp["kind"] == "mechanical":
                    info.append("Bar alignment only. Verify splice strength and location.")
                said = "; ".join(x for x in info if x)
                if said:
                    lap += f" | to {above[n]} above: {said}"
        rows.append({"kind": "Column", "column": n, "frames": [n], "tag": r.label, "locked": bool(r.locked),
                     "story": str(f.story or ""), "sections": f.section, "bars": bars, "lap": lap})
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
