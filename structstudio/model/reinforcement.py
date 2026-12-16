"""Reinforcement of concrete beams and columns (Design > Concrete Frame Design).

The reinforcement is not a property of the frame section: one section size serves beams with
different bars.  A *rebar set* (code: mark; BS1, BS2 ... / CS1 ...) holds the bars of one place -
a run of whole spans of one depth along a beam line, or a run of columns in a column stack - and
is assigned to its frames (``Frame.reinforcement``).  A frame with a locked set is *checked*
with those bars; a frame without one, or with an unlocked set, is *designed* (an unlocked set
keeps its bars for when it is locked again).  The *tag* of a set (``label``) is its name in the
drawings and reports, shared by the sets with the same details; it is not used by the analysis
or design.

Beam sets give the bars at up to five positions of their spans - which of them a place has
follows from its supports (:mod:`structstudio.model.beam_lines`):

    end         end support (no cantilever beyond it)
    mid         midspan
    interior    interior support
    cant_supp   the support next to a cantilever
    cantilever  the cantilever

Bars name the project's bar sizes (Define > Reinforcing Bar Sizes); materials name the
project's Rebar materials.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .base import q

# the sections of the typical beam details, in their numbering (1-5): the midspan of an end
# span (or of a simple beam), an interior support, the midspan of an interior span, a support
# next to a cantilever (its bars on over the cantilever) and an end support - only those a
# set's beams have; no more
BEAM_POSITIONS = ("mid", "interior", "mid_int", "cant_supp", "end")
POSITION_TITLES = {"mid": "Midspan, end span", "interior": "Interior support",
                   "mid_int": "Midspan, interior span", "cant_supp": "Cantilever + its support",
                   "end": "End support"}


@dataclass
class BarGroup:
    """``count`` bars of size ``size``: one group of a layer beyond the first two."""

    count: int = 0
    size: str = ""


@dataclass
class BarLayer:
    """One layer of bars in groups, each a count of one size (a name of Define > Reinforcing
    Bar Sizes): ``count`` x ``size`` first (in the 1st layer of a beam the 2 corner bars), then
    ``extra`` x ``extra_size``, then the groups of ``more`` - any mix, as 4-DB20 + 1-DB16 (2 DB20
    corners + 2 DB20 + 1 DB16).  Each group is laid half at each side, inward in turn; an odd one
    in the middle."""

    count: int = 0
    size: str = ""
    extra: int = 0
    extra_size: str = ""
    more: List[BarGroup] = field(default_factory=list)

    def groups(self) -> List[tuple]:
        """[(count, size)] of the groups with bars, in turn."""
        out = [(self.count, self.size), (self.extra, self.extra_size)] + [(g.count, g.size) for g in self.more]
        return [(n, sz) for n, sz in out if n and sz]

    def set_groups(self, groups) -> "BarLayer":
        gs = [(int(n), sz) for n, sz in groups if n and sz]
        first = gs[0] if gs else (0, "")
        second = gs[1] if len(gs) > 1 else (0, "")
        self.count, self.size = first
        self.extra, self.extra_size = second
        self.more = [BarGroup(n, sz) for n, sz in gs[2:]]
        return self

    @classmethod
    def of(cls, *groups) -> "BarLayer":
        """A layer of the groups (count, size) given."""
        return cls().set_groups(groups)

    def total(self) -> int:
        return sum(n for n, _ in self.groups())

    def text(self) -> str:
        """As in the drawings: the counts of each size summed, the sizes in turn (4-DB20 + 1-DB16)."""
        by: Dict[str, int] = {}
        for n, sz in self.groups():
            by[sz] = by.get(sz, 0) + n
        return " + ".join(f"{n}-{sz}" for sz, n in by.items())

    def area(self, sizes) -> float:
        total = 0.0
        for n, sz in self.groups():
            rs = sizes.get(sz)
            total += n * rs.area if rs is not None else 0.0
        return total

    def signature(self) -> tuple:
        """The bars side to side by size name: equal for layers with the same bars however
        their groups are split (2 + 2 DB20 = 4 DB20)."""
        return tuple(self.diameters(lambda sz: sz))

    def sizes(self) -> List[str]:
        return [sz for _n, sz in self.groups()]

    def diameters(self, dia) -> List[float]:
        """The diameters of the bars from one side to the other (``dia``: size -> diameter)."""
        left, right, mid = [], [], []
        for n, sz in self.groups():
            d = dia(sz)
            half = n // 2
            left += [d] * half
            right += [d] * half
            if n % 2:
                mid.append(d)
        return left + mid + right[::-1]


@dataclass
class BeamZone:
    """The bars at one position of a beam line: top and bottom, each in up to two layers,
    and the stirrups (size, legs, spacing)."""

    top: BarLayer = field(default_factory=BarLayer)
    top2: BarLayer = field(default_factory=BarLayer)
    bottom: BarLayer = field(default_factory=BarLayer)
    bottom2: BarLayer = field(default_factory=BarLayer)
    stirrup_size: str = ""
    stirrup_legs: int = 2
    stirrup_spacing: float = q("length", 0.0)
    # the 3rd and further layers (top: down from the top; bottom: up from the bottom)
    top_more: List[BarLayer] = field(default_factory=list)
    bottom_more: List[BarLayer] = field(default_factory=list)

    def top_layers(self) -> List[BarLayer]:
        """The top layers, the 1st (at the top) first, up to the last with bars."""
        return _trim([self.top, self.top2] + list(self.top_more))

    def bottom_layers(self) -> List[BarLayer]:
        """The bottom layers, the 1st (at the bottom) first, up to the last with bars."""
        return _trim([self.bottom, self.bottom2] + list(self.bottom_more))

    def set_layers(self, top: List[BarLayer], bottom: List[BarLayer]):
        top, bottom = list(top) + [BarLayer(), BarLayer()], list(bottom) + [BarLayer(), BarLayer()]
        self.top, self.top2, self.top_more = top[0], top[1], _trim(top[2:])
        self.bottom, self.bottom2, self.bottom_more = bottom[0], bottom[1], _trim(bottom[2:])

    def is_empty(self) -> bool:
        return not (any(b.total() for b in self.top_layers()) or any(b.total() for b in self.bottom_layers())
                    or self.stirrup_size)

    def signature(self) -> tuple:
        """What the bars are, however they are stored (for comparing details)."""
        return (tuple(b.signature() for b in self.top_layers()), tuple(b.signature() for b in self.bottom_layers()),
                self.stirrup_size, self.stirrup_legs if self.stirrup_size else 0,
                round(self.stirrup_spacing, 9) if self.stirrup_size else 0.0)

    def sizes(self) -> List[str]:
        """Every bar size named (all layers, all groups, the stirrups)."""
        out = [sz for b in self.top_layers() + self.bottom_layers() for sz in b.sizes()]
        return out + ([self.stirrup_size] if self.stirrup_size else [])

    def top_text(self) -> str:
        """The top layers as in the drawings: groups of a layer joined by +, layers by /
        (4-DB20 + 1-DB16 / 2-DB16: the 1st layer, then the 2nd)."""
        return " / ".join(t for t in (b.text() for b in self.top_layers()) if t)

    def bottom_text(self) -> str:
        return " / ".join(t for t in (b.text() for b in self.bottom_layers()) if t)


def _trim(layers: List[BarLayer]) -> List[BarLayer]:
    out = list(layers)
    while out and not out[-1].total():
        out.pop()
    return out


def layer_gap(db_a: float, db_b: float) -> float:
    """The least clear gap between two layers of bars (m): 25 mm, or the larger bar (ACI 318
    25.2.2)."""
    return max(MIN_CLEAR, db_a, db_b)


def stack_height(dbs: List[float]) -> float:
    """The height of layers of bars of diameters ``dbs`` (m), at their least clear gaps."""
    dbs = [d for d in dbs if d > 0]
    return sum(dbs) + sum(layer_gap(a, b) for a, b in zip(dbs, dbs[1:]))


def layers_room(h: float, cover: float, tie_d: float, top_dbs: List[float], bottom_dbs: List[float]):
    """(fits, room left) for top and bottom layers in a beam ``h`` deep (m): both stacks with a
    clear gap between them inside the stirrups."""
    inside = h - 2 * (cover + tie_d)
    t, b = stack_height(top_dbs), stack_height(bottom_dbs)
    gap = layer_gap(top_dbs[-1] if top_dbs else 0.0, bottom_dbs[-1] if bottom_dbs else 0.0) \
        if top_dbs and bottom_dbs else 0.0
    room = inside - t - b - gap
    return room >= -1e-9, room


def max_layers(h: float, cover: float, tie_d: float, db, other_dbs: List[float]) -> int:
    """How many layers fit on one side of a beam ``h`` deep with the other side's layers
    ``other_dbs`` (at least 1).  ``db``: one diameter - all the layers of it; or the side's
    layers as they are (a list, outer first) - those kept (each its own size), and as many
    more as fit of the smallest of them: a mix that fits is never barred (the same depth
    check as :func:`layers_room`)."""
    if isinstance(db, (list, tuple)):
        have = [d for d in db if d > 0] or [0.02]
        n = len(have)
        while n < 20 and layers_room(h, cover, tie_d, have + [min(have)] * (n + 1 - len(have)), other_dbs)[0]:
            n += 1
        return max(n, 1)
    n = 1
    while n < 20 and layers_room(h, cover, tie_d, [db] * (n + 1), other_dbs)[0]:
        n += 1
    return n


@dataclass
class BeamReinforcement:
    """A beam mark of the schedule.  ``zones``: position -> bars (positions of
    :data:`BEAM_POSITIONS`; a position the beam lines do not have is ignored).
    ``end_zone`` / ``support_zone``: how far the support bars reach into the span, as a
    fraction of the span (drawings: 0.25 L at an end support, L/3 at an interior support -
    the greater of the two spans)."""

    name: str
    long_material: str = ""  # Rebar material of the longitudinal bars ("" = not chosen)
    tie_material: str = ""  # Rebar material of the stirrups
    cover: float = q("length", 0.0)  # clear cover to the stirrups
    zones: Dict[str, BeamZone] = field(default_factory=dict)
    aggregate: float = q("length", 0.0)  # nominal maximum aggregate size (0: not given - 20 mm assumed)
    end_zone: float = 0.25
    support_zone: float = 1.0 / 3.0
    # the corner bars, the same along the whole set: 2 at the top, 2 at the bottom (they hold the
    # stirrups); the 1st layer of every section is these 2 and its extra bars ("" = not set)
    corner_top: str = ""
    corner_bottom: str = ""
    # locked: the frames of this rebar set are checked with its bars; unlocked: they are
    # designed anew - the bars are kept (for when it is locked again) but not used
    locked: bool = True
    notes: str = ""
    # the tag: the name of the beam in the drawings and reports (several sets share it when their
    # details are the same); not used by the analysis or design.  tag_locked: kept by Auto Tag
    label: str = ""
    tag_locked: bool = False
    auto_name: bool = True  # the set's own name was given by the program (Renumber may change it)

    def zone(self, position: str) -> BeamZone:
        z = self.zones.get(position)
        if z is None:
            z = self.zones[position] = BeamZone()
        return z


@dataclass
class ColumnReinforcement:
    """A column mark of the schedule.  Rectangular sections: ``bars_2`` bars along each face
    parallel to local axis 2 (corners included) and ``bars_3`` along each face parallel to
    local 3; circular sections: ``bars_total`` around.  Ties: size, legs in each direction,
    spacing (and a closer spacing ``tie_spacing_end`` over ``end_length`` at the ends,
    0 = the same everywhere)."""

    name: str
    long_material: str = ""
    tie_material: str = ""
    cover: float = q("length", 0.0)
    bar_size: str = ""
    bars_2: int = 0
    bars_3: int = 0
    bars_total: int = 0
    tie_size: str = ""
    tie_legs_2: int = 2
    tie_legs_3: int = 2
    tie_spacing: float = q("length", 0.0)
    tie_spacing_end: float = q("length", 0.0)
    end_length: float = q("length", 0.0)
    aggregate: float = q("length", 0.0)  # nominal maximum aggregate size (0: not given - 20 mm assumed)
    # locked: the frames of this rebar set are checked with its bars; unlocked: they are
    # designed anew - the bars are kept (for when it is locked again) but not used
    locked: bool = True
    notes: str = ""
    # the tag: the name of the column in the drawings and reports (several sets share it when their
    # details are the same); not used by the analysis or design.  tag_locked: kept by Auto Tag
    label: str = ""
    tag_locked: bool = False
    auto_name: bool = True  # the set's own name was given by the program (Renumber may change it)
    # (2026-12-16) the transverse bars: "" ties / hoops, "spiral" (round sections: one
    # continuous bar at the pitch ``tie_spacing``), "wire" deformed wire / welded wire
    ties_kind: str = ""
    # (2026-12-16) a spiral's details (ACI 318-19 25.7.3.4-6): extra turns at each end; its
    # splice - "" none (one length), "lap", "mechanical", "welded"; a lap's length, hooked ends,
    # epoxy-coated; of wire (not bar)
    spiral_end_turns: float = 1.5
    spiral_splice: str = ""
    spiral_lap: float = q("length", 0.0)
    spiral_lap_hooked: bool = False
    spiral_epoxy: bool = False
    spiral_wire: bool = False

    def bar_count(self, circular: bool = False) -> int:
        if circular:
            return self.bars_total
        if self.bars_2 < 2 or self.bars_3 < 2:
            return 0
        return 2 * self.bars_2 + 2 * self.bars_3 - 4


REINFORCEMENT_TYPES = (BarGroup, BarLayer, BeamZone, BeamReinforcement, ColumnReinforcement)


# ------------------------------------------------------- a column's bars, pattern and by hand
# (2026-12-13) A column's bars (ColumnRebar) are the pattern - on the faces / around, of
# ``bar_size`` - when ``pattern`` is on, and the bars placed by hand (``free_bars``, each its own
# size).  Old column sets (ColumnReinforcement) have the pattern only.
def column_free_bars(r) -> list:
    return list(getattr(r, "free_bars", None) or [])


def column_free_ties(r) -> list:
    return list(getattr(r, "free_ties", None) or [])


TIE_ON_BAR = 0.002  # m: a hand-drawn tie's corner this near a bar's centre holds it (a drawing tolerance)


def column_pattern_on(r) -> bool:
    return bool(getattr(r, "pattern", True))


def column_pattern_count(r, circular: bool) -> int:
    if not column_pattern_on(r):
        return 0
    return ColumnReinforcement.bar_count(r, circular)


def column_bar_counts(r, circular: bool) -> Dict[str, int]:
    """{size: number of bars}, the pattern's size first."""
    out: Dict[str, int] = {}
    n = column_pattern_count(r, circular)
    if n:
        out[r.bar_size] = n
    for b in column_free_bars(r):
        sz = b.size or r.bar_size
        out[sz] = out.get(sz, 0) + 1
    return out


def column_bars_text(r, circular: bool) -> str:
    """ "8-DB20", "8-DB20 + 2-DB16" - every longitudinal bar, by size."""
    return " + ".join(f"{n}-{sz}" for sz, n in column_bar_counts(r, circular).items() if n) or "no bars"


def column_steel_area(r, sizes, circular: bool) -> float:
    """The area of all the longitudinal bars of a column (model units)."""
    return sum(n * (sizes[sz].area if sz in sizes else 0.0) for sz, n in column_bar_counts(r, circular).items())


def _column_layout(model, r, section):
    """[(y2, y3, size, db)] of every bar of column bars ``r`` in ``section`` (m), and how many of
    them are the pattern's (the rest are placed by hand) - None without a section to place them in."""
    sec = model.frame_sections.get(section)
    if sec is None or not sec.t3:
        return None
    from ..app.rebar_3d import column_bars  # (one layout: the drawings', the 3-D bars', the checks')
    sizes, L = model.rebar_sizes, model.units.factor("length")
    bars = [(y2, y3, sz, sizes[sz].diameter * L if sz in sizes else 0.0) for y2, y3, sz in column_bars(model, r, sec)]
    return bars, len(bars) - len(column_free_bars(r))


def column_clear_gaps(model, r, section: str, size: str = None) -> List[float]:
    """The clear gap from each bar (of ``size``, or every bar) to its nearest neighbour (m)."""
    got = _column_layout(model, r, section)
    if got is None:
        return []
    bars, _k = got
    out = []
    for i, (y2, y3, sz, db) in enumerate(bars):
        if size is not None and sz != size:
            continue
        gaps = [math.hypot(y2 - b[0], y3 - b[1]) - (db + b[3]) / 2 for j, b in enumerate(bars) if j != i]
        if gaps:
            out.append(min(gaps))
    return out


def column_layout_problems(model, r, section: str) -> List[str]:
    """(2026-12-13) What is wrong with the bars placed by hand of column bars ``r`` in ``section``:
    no bars; fewer than 4 (ACI 318-19 10.7.3.1, bars within ties); a bar beyond the ties (its
    centre further out than cover + tie + db/2 from the face); two bars closer than the least
    clear gap of column bars (25.2.3).  Nothing when there are none and the pattern is on."""
    free = column_free_bars(r)
    ties = column_free_ties(r)
    steel_out = column_steel_problems(model, r, section)  # (2026-12-16: a composite section's steel)
    if not free and not ties and column_pattern_on(r):
        return steel_out
    shape = section_shape(model, section)
    got = _column_layout(model, r, section)
    if shape is None or got is None:
        return []
    bars, k = got
    L = model.units.factor("length")
    sizes = model.rebar_sizes
    td = sizes[r.tie_size].diameter * L if r.tie_size in sizes else 0.0
    c = (r.cover or 0.0) * L
    out = []
    if not bars:
        return [f"{section}: no longitudinal bars"]
    if len(bars) < 4:
        word = "bar" if len(bars) == 1 else "bars"
        out.append(f"{section}: {len(bars)} {word} - at least 4 within ties (ACI 318-19 10.7.3.1)")

    def name(i):
        y2, y3, sz, _db = bars[i]
        what = f"bar {i - k + 1}" if i >= k else "pattern bar"
        return f"{what} ({sz} at 3 = {y3 * 1000:.0f}, 2 = {y2 * 1000:.0f} mm)"
    for i in range(k, len(bars)):
        y2, y3, sz, db = bars[i]
        if not db:
            continue  # (a size not defined: said by the size check)
        if "outline" in shape:  # (2026-12-15: a Section Designer outline - from its nearest face)
            beyond = (c + td + db / 2) - outline_clearance(shape, y2, y3)
        elif "d" in shape:
            beyond = math.hypot(y2, y3) - (shape["d"] / 2 - c - td - db / 2)
        else:
            beyond = max(abs(y2) - (shape["h"] / 2 - c - td - db / 2), abs(y3) - (shape["b"] / 2 - c - td - db / 2))
        if beyond > 1e-4:
            out.append(f"{section}: {name(i)} is beyond the ties by {beyond * 1000:.0f} mm "
                       f"(cover {c * 1000:.0f} + tie {td * 1000:.0f} + db/2)")
    close = []
    for i in range(k, len(bars)):
        for j in range(len(bars)):
            if j == i or k <= j < i:  # (each pair once: a free bar with the pattern and the later free bars)
                continue
            a, b = bars[i], bars[j]
            if not a[3] or not b[3]:
                continue
            gap = math.hypot(a[0] - b[0], a[1] - b[1]) - (a[3] + b[3]) / 2
            need = clear_need(max(a[3], b[3]), "Column", r.aggregate * L)
            if gap < need - 1e-9:
                close.append((gap, need, i, j))
    close.sort()
    for gap, need, i, j in close[:3]:
        what = "overlap" if gap < 0 else f"clear gap {gap * 1000:.0f} mm < {need * 1000:.0f} mm"
        out.append(f"{section}: {name(i)} and {name(j)} - {what} ({clear_rule('Column', r.aggregate * L)})")
    if len(close) > 3:
        out.append(f"{section}: {len(close) - 3} more pairs of bars too close")
    for n_tie, t in enumerate(ties, 1):  # (ties drawn by hand: each corner on a bar)
        pts = list(zip(t.y2, t.y3))
        if len(pts) < (3 if t.closed else 2) or (not t.closed and len(pts) != 2):
            out.append(f"{section}: tie {n_tie} by hand - {len(pts)} bars ({'3 or more' if t.closed else '2'} needed)")
            continue
        off = [(a * L, b * L) for a, b in pts
               if not any(math.hypot(a * L - x[0], b * L - x[1]) <= TIE_ON_BAR for x in bars)]
        if off:
            a, b = off[0]
            out.append(f"{section}: tie {n_tie} by hand - a corner at 3 = {b * 1000:.0f}, 2 = {a * 1000:.0f} mm holds "
                       f"no bar")
    return out + steel_out


def column_tie_legs(model, r, section: str) -> List[tuple]:
    """(2026-12-16) The legs of a column's ties in its section, bar centre to bar centre:
    [(name, (y2, y3), (y2, y3))] m - the pattern's tie round the faces (a rectangle) and its
    cross ties (placed as in the 3D drawing), and the ties drawn by hand."""
    sec = model.frame_sections.get(section)
    if sec is None or not sec.t3:
        return []
    L = model.units.factor("length")
    sizes = model.rebar_sizes
    td = sizes[r.tie_size].diameter * L if r.tie_size in sizes else 0.0
    db = sizes[r.bar_size].diameter * L if r.bar_size in sizes else 0.0
    cover = (r.cover or 0.0) * L
    out = []
    if column_pattern_on(r) and not is_round(sec) and not hand_only_section(model, section):
        d2, d3 = sec.t3 * L, (sec.t2 or sec.t3) * L
        h2, h3 = d2 / 2 - cover - td / 2, d3 / 2 - cover - td / 2
        corners = [(h2, h3), (h2, -h3), (-h2, -h3), (-h2, h3)]
        for i in range(4):
            out.append(("the tie round the faces", corners[i], corners[(i + 1) % 4]))
        e2b, e3b = d2 / 2 - cover - td - db / 2, d3 / 2 - cover - td - db / 2
        for legs, n, across in ((r.tie_legs_2, max(r.bars_3, 2), True), (r.tie_legs_3, max(r.bars_2, 2), False)):
            inner = max(0, (legs or 2) - 2)
            if inner <= 0 or n < 3:
                continue
            e = e3b if across else e2b
            spots = [-e + 2 * e * j / (n - 1) for j in range(1, n - 1)]
            for j in range(1, inner + 1):
                want = -e + 2 * e * j / (inner + 1)
                x = min(spots, key=lambda s_: abs(s_ - want))
                if across:  # (a leg along local 2 at y3 = x)
                    out.append(("a cross tie (along 2)", (e2b, x), (-e2b, x)))
                else:
                    out.append(("a cross tie (along 3)", (x, e3b), (x, -e3b)))
    for n_tie, t in enumerate(column_free_ties(r), 1):
        pts = [(a * L, b * L) for a, b in zip(t.y2, t.y3)]
        if len(pts) < 2:
            continue
        pairs = list(zip(pts, pts[1:])) + ([(pts[-1], pts[0])] if t.closed and len(pts) >= 3 else [])
        for a, b in pairs:
            out.append((f"tie {n_tie} by hand", a, b))
    return out


# (2026-12-16) Encased composite (steel-reinforced concrete) columns: the limits of the AISC 360
# edition of Project Settings > Standards > Steel, read from the editions' own text (SI as
# printed there): I1.3 materials (for the available strength); I2.1a (a) steel core >= 1 % of the
# composite section, (b) ties: at least a No. 3 (10 mm) bar at most 300 mm apart or a No. 4
# (13 mm) bar or larger at most 400 mm apart, and at most 0.5 x the smaller column dimension, (c)
# rho_sr >= 0.004 of the gross area, (d - 360-22 only) rho_sr at most as ACI 318 (ACI 318-19
# 10.6.1.1: 0.08 Ag); I2.1e (a) clear spacing from the steel core to the bars >= 1.5 db and
# 38 mm, (b) two or more steel shapes interconnected.  360-10 numbers the items (1), (2)...
# and prints 305 / 406 mm, f'c up to 70 MPa, and 525 MPa for the bars too.  Lightweight concrete
# (f'c 21 to 41 / 42 MPa) is not told apart: the normal-weight limits are used.
# (No. 3 and No. 4 are designations: their nominal diameters 9.5 and 12.7 mm, areas 71 and
# 129 mm2 - ACI 318M-19 Appendix B.  Lightweight concrete: equilibrium density 1840 kg/m3 or
# less (the editions' Glossary) - f'c 21 to 41 MPa (360-10: 42).  Ties / hoops only: a spiral
# is not held to the tie limits; deformed wire / welded wire: of the area of a No. 3 at its
# spacing or more, per length.)
COMPOSITE_EDITIONS = {
    "AISC 360-22": {"items": "abcd", "tie_small": (0.0095, 0.300), "tie_big": (0.0127, 0.400), "rho_max_aci": True,
                    "fc": (21.0, 69.0), "fc_light": 41.0, "fy_steel": 525.0, "fy_bar": 550.0},
    "AISC 360-16": {"items": "abc", "tie_small": (0.0095, 0.300), "tie_big": (0.0127, 0.400), "rho_max_aci": False,
                    "fc": (21.0, 69.0), "fc_light": 41.0, "fy_steel": 525.0, "fy_bar": 550.0},
    "AISC 360-10": {"items": "123", "tie_small": (0.0095, 0.305), "tie_big": (0.0127, 0.406), "rho_max_aci": False,
                    "fc": (21.0, 70.0), "fc_light": 42.0, "fy_steel": 525.0, "fy_bar": 525.0},
}
NO3_AREA = 71e-6  # m2 (ACI 318M-19 Appendix B)
LIGHTWEIGHT_DENSITY = 1840.0  # kg/m3 (AISC 360 Glossary: lightweight concrete)
COMPOSITE_RHO_MIN = 0.004  # (I2-1, all three editions)
COMPOSITE_CORE_MIN = 0.01  # (I2.1a first item, all three editions)
ACI_RHO_MAX = 0.08  # (ACI 318-19 10.6.1.1)


def composite_code(model) -> str:
    """The AISC 360 edition of composite members: that of Project Settings > Standards > Steel
    (owner's choice, 2026-12-16: no setting of its own) - "AISC 360-22 / EIT 1020" is 360-22; a
    steel standard that is not one of them (EN 1993, GB 50017 ...): 360-22, the edition ACI 318-19
    R10.1.1 leads to with the concrete."""
    from .project_settings import settings
    c = getattr(settings(model), "steel_code", "") or ""
    return next((k for k in COMPOSITE_EDITIONS if k in c), "AISC 360-22")


def _item(code: str, k: int) -> str:
    return COMPOSITE_EDITIONS[code]["items"][k]


def _area(P) -> float:
    return abs(sum(P[i][0] * P[(i + 1) % len(P)][1] - P[(i + 1) % len(P)][0] * P[i][1] for i in range(len(P)))) / 2


def composite_steel_clear(model) -> tuple:
    """(times db, at least m) - the clear spacing from the steel core to the bars (I2.1e)."""
    return 1.5, 0.038


def composite_column_problems(model, r, section: str) -> List[str]:
    """(2026-12-16) The AISC 360 limits of an encased composite column (``section`` from the
    composite form) other than the places of its bars (those: :func:`column_steel_problems`):
    the steel core's share, the ties' size and spacing, rho_sr, the materials (for strength)."""
    sec = model.frame_sections.get(section)
    steel = composite_steel(model, section)
    if sec is None or not steel or not sec.t3:
        return []
    code = composite_code(model)
    ed = COMPOSITE_EDITIONS[code]
    L = model.units.factor("length")
    sizes = model.rebar_sizes
    shape = section_shape(model, section) or {}
    Ag = math.pi * shape["d"] ** 2 / 4 if "d" in shape else shape.get("b", 0.0) * shape.get("h", 0.0)
    if Ag <= 0:
        return []
    least = shape["d"] if "d" in shape else min(shape["b"], shape["h"])
    out = []
    a_core = sum(_area(P) for P in steel)
    if a_core < COMPOSITE_CORE_MIN * Ag - 1e-12:
        out.append(f"{section}: steel core {a_core / Ag * 100:.2f} % of the section < 1 % ({code} I2.1a({_item(code, 0)}))")
    # ties / hoops (a spiral: not held to these - ACI 318 25.7.3, column_spiral_problems)
    td = sizes[r.tie_size].diameter * L if r.tie_size in sizes else 0.0
    s_tie = (r.tie_spacing or 0.0) * L
    rule = f"{code} I2.1a({_item(code, 1)})"
    kind = getattr(r, "ties_kind", "") or ""
    (d_small, s_small), (d_big, s_big) = ed["tie_small"], ed["tie_big"]
    if kind == "wire" and td > 0 and s_tie > 0:
        # deformed wire / welded wire: of the area of a No. 3 at s_small or more, per length
        a_t = sizes[r.tie_size].area * model.units.factor("area") if getattr(sizes[r.tie_size], "area", 0) else math.pi * td * td / 4
        need = NO3_AREA / s_small
        if a_t / s_tie < need - 1e-12:
            out.append(f"{section}: wire {r.tie_size} @ {s_tie * 1000:.0f} mm - {a_t / s_tie * 1e6 / 1000:.3f} "
                       f"mm2/mm < No. 3 @ {s_small * 1000:.0f} = {need * 1e3:.3f} mm2/mm ({rule})")
    elif kind != "spiral" and td > 0:
        if td < d_small - 1e-6:
            out.append(f"{section}: ties {r.tie_size} smaller than No. 3 ({d_small * 1000:.1f} mm) ({rule})")
        elif s_tie > 0:
            limit = s_big if td >= d_big - 1e-6 else s_small
            if s_tie > limit + 1e-6:
                out.append(f"{section}: ties {r.tie_size} @ {s_tie * 1000:.0f} mm > {limit * 1000:.0f} mm "
                           f"(No. {'4 or larger' if td >= d_big - 1e-6 else '3'}, {rule})")
    if kind != "spiral" and s_tie > 0.5 * least + 1e-6:
        out.append(f"{section}: ties @ {s_tie * 1000:.0f} mm > 0.5 x {least * 1000:.0f} = {least * 500:.0f} mm ({rule})")
    # longitudinal bars
    got = _column_layout(model, r, section)
    if got is not None:
        bars, _k = got
        a_sr = sum(math.pi * db * db / 4 for _y2, _y3, _sz, db in bars)
        rho = a_sr / Ag
        if rho < COMPOSITE_RHO_MIN - 1e-12:
            out.append(f"{section}: rho_sr {rho * 100:.2f} % < 0.4 % ({code} I2.1a({_item(code, 2)}), Eq. I2-1)")
        if ed["rho_max_aci"] and rho > ACI_RHO_MAX + 1e-12:
            out.append(f"{section}: rho_sr {rho * 100:.2f} % > 8 % ({code} I2.1a(d) - ACI 318-19 10.6.1.1)")
    if len(steel) > 1:
        out.append(f"{section}: {len(steel)} steel shapes - interconnect them (lacing, tie plates) "
                   f"({code} I2.1e(b))")
    # materials (for the available strength, I1.3)
    S = model.units.factor("stress") / 1e6  # (-> MPa)
    mats = model.materials
    conc = mats.get(sec.material)
    fc = (getattr(conc, "fc", None) or 0.0) * S
    lo, hi = ed["fc"]
    light = concrete_density(model, conc) is not None and concrete_density(model, conc) <= LIGHTWEIGHT_DENSITY + 1e-6
    if light:
        hi = ed["fc_light"]
    if fc and not (lo - 1e-6 <= fc <= hi + 1e-6):
        out.append(f"{section}: f'c {fc:.0f} MPa outside {lo:.0f} to {hi:.0f} MPa "
                   f"{'(lightweight) ' if light else ''}for strength ({code} I1.3)")
    for g in sec.geometry or []:
        mt = mats.get(g.get("material") or "")
        fy = (getattr(mt, "fy", None) or 0.0) * S
        if mt is not None and fy > ed["fy_steel"] + 1e-6:
            out.append(f"{section}: steel {mt.name} Fy {fy:.0f} MPa > {ed['fy_steel']:.0f} MPa for strength ({code} I1.3)")
    bar_mat = mats.get(getattr(r, "long_material", "") or "")
    fyb = (getattr(bar_mat, "fy", None) or 0.0) * S
    if bar_mat is not None and fyb > ed["fy_bar"] + 1e-6:
        out.append(f"{section}: bars {bar_mat.name} fy {fyb:.0f} MPa > {ed['fy_bar']:.0f} MPa for strength ({code} I1.3)")
    return out


def concrete_density(model, mat) -> Optional[float]:
    """kg/m3 of a material (its mass / volume, else its unit weight / g); None: not given."""
    if mat is None:
        return None
    if getattr(mat, "mass_density", None):
        return mat.mass_density * model.units.factor("mass_per_volume")
    w = getattr(mat, "weight_density", 0.0) or 0.0
    return w * model.units.factor("weight_per_volume") / 9.80665 if w > 0 else None


def column_spiral_problems(model, r, section: str) -> List[str]:
    """(2026-12-16) A column's spiral (``ties_kind`` "spiral", @ = its pitch) against ACI 318-19
    25.7.3: a round section; 25.7.3.2 diameter >= 9.5 mm; 25.7.3.1 clear spacing (pitch - db) at
    least max(25 mm, 4/3 dagg) and at most 75 mm; 25.7.3.3 rho_s >= 0.45 (Ag / Ach - 1) f'c / fyt
    (fyt at most 690 MPa) - rho_s the spiral's volume over the core's, out to out of the spiral
    (one turn: Asp x pi (Dc - db) per pi Dc^2 / 4 x s).  Not checked: the 1-1/2 extra turns at
    the ends (25.7.3.4), its splices (25.7.3.5-6), seismic detailing's own (Chapter 18)."""
    if (getattr(r, "ties_kind", "") or "") != "spiral":
        return []
    sec = model.frame_sections.get(section)
    if sec is None or not sec.t3:
        return []
    if not is_round(sec):
        return [f"{section}: a spiral needs a round section"]
    L = model.units.factor("length")
    sizes = model.rebar_sizes
    out = []
    if r.tie_size not in sizes:
        return out
    db = sizes[r.tie_size].diameter * L
    s_p = (r.tie_spacing or 0.0) * L
    if db < 0.0095 - 1e-6:
        out.append(f"{section}: spiral {r.tie_size} under 9.5 mm (ACI 318-19 25.7.3.2)")
    if s_p > 0:
        agg = r.aggregate * L if r.aggregate and r.aggregate > 0 else AGGREGATE_ASSUMED
        clear = s_p - db
        lo = max(0.025, 4.0 / 3.0 * agg)
        if clear < lo - 1e-6:
            out.append(f"{section}: spiral clear spacing {clear * 1000:.0f} mm < {lo * 1000:.0f} mm "
                       f"(max 25 mm, 4/3 dagg; ACI 318-19 25.7.3.1)")
        if clear > 0.075 + 1e-6:
            out.append(f"{section}: spiral clear spacing {clear * 1000:.0f} mm > 75 mm (ACI 318-19 25.7.3.1)")
        D = sec.t3 * L
        Dc = D - 2 * (r.cover or 0.0) * L
        S = model.units.factor("stress") / 1e6
        conc = model.materials.get(sec.material)
        fc = (getattr(conc, "fc", None) or 0.0) * S
        tm = model.materials.get(r.tie_material or "")
        fyt = (getattr(tm, "fy", None) or 0.0) * S
        if Dc > db and fc > 0 and fyt > 0:
            asp = (sizes[r.tie_size].area * model.units.factor("area")) if getattr(sizes[r.tie_size], "area", 0) else math.pi * db * db / 4
            ach = math.pi * Dc * Dc / 4
            rho = asp * math.pi * (Dc - db) / (ach * s_p)
            need = 0.45 * ((math.pi * D * D / 4) / ach - 1) * fc / min(fyt, 690.0)
            if rho < need - 1e-9:
                out.append(f"{section}: spiral rho_s {rho * 100:.2f} % < {need * 100:.2f} % "
                           f"(0.45 (Ag/Ach - 1) f'c/fyt; ACI 318-19 25.7.3.3)")
        elif Dc > db:
            out.append(f"{section}: spiral rho_s not checked - f'c or the spiral's fy not given")
    # 25.7.3.4 anchorage: 1-1/2 extra turns at each end
    turns = getattr(r, "spiral_end_turns", 1.5)
    if turns < 1.5 - 1e-9:
        out.append(f"{section}: spiral {turns:g} extra turns at each end < 1-1/2 (ACI 318-19 25.7.3.4)")
    # 25.7.3.5-6 splices
    splice = getattr(r, "spiral_splice", "") or ""
    if splice == "lap":
        tm = model.materials.get(r.tie_material or "")
        fyt = (getattr(tm, "fy", None) or 0.0) * model.units.factor("stress") / 1e6
        if fyt > 420.0 + 1e-6:
            out.append(f"{section}: spiral lap splice with fyt {fyt:.0f} MPa > 420 MPa - mechanical or welded "
                       f"only (ACI 318-19 25.7.3.5)")
        need, why = spiral_lap_need(sizes[r.tie_size], db, r)
        lap = (getattr(r, "spiral_lap", 0.0) or 0.0) * L
        if lap < need - 1e-6:
            out.append(f"{section}: spiral lap {lap * 1000:.0f} mm < {need * 1000:.0f} mm ({why}; "
                       f"ACI 318-19 25.7.3.6)")
    return out


def spiral_rho(model, r, section: str, pitch: float) -> Optional[dict]:
    """(2026-12-16) A spiral's rho_s at ``pitch`` (m) - its volume over the core's, out to out of
    the spiral (one turn: Asp pi (Dc - db) per pi Dc^2 / 4 x s) - with Ag, Ach (m2), f'c, fyt
    (MPa); None: not a round section or a size / strength not given."""
    sec = model.frame_sections.get(section)
    sizes = model.rebar_sizes
    if sec is None or not sec.t3 or not is_round(sec) or r.tie_size not in sizes or pitch <= 0:
        return None
    L = model.units.factor("length")
    S = model.units.factor("stress") / 1e6
    db = sizes[r.tie_size].diameter * L
    D = sec.t3 * L
    Dc = D - 2 * (r.cover or 0.0) * L
    fc = (getattr(model.materials.get(sec.material), "fc", None) or 0.0) * S
    fyt = (getattr(model.materials.get(r.tie_material or ""), "fy", None) or 0.0) * S
    if Dc <= db or fc <= 0 or fyt <= 0:
        return None
    asp = sizes[r.tie_size].area * model.units.factor("area") if getattr(sizes[r.tie_size], "area", 0) \
        else math.pi * db * db / 4
    ach = math.pi * Dc * Dc / 4
    return {"rho": asp * math.pi * (Dc - db) / (ach * pitch), "Ag": math.pi * D * D / 4, "Ach": ach,
            "fc": fc, "fyt": fyt}


def spiral_lap_need(size, db: float, r) -> tuple:
    """(m, why) - a spiral's lap length, ACI 318-19 Table 25.7.3.6 and at least 300 mm: deformed
    bar uncoated 48 db; epoxy-coated 72 db, 48 db with standard hooks; deformed wire uncoated
    48 db, epoxy 72 / 48 hooked; plain bar and plain wire 72 db, 48 db with standard hooks."""
    plain = is_plain_bar(size)
    hooked = bool(getattr(r, "spiral_lap_hooked", False))
    epoxy = bool(getattr(r, "spiral_epoxy", False))
    what = ("plain " if plain else "deformed ") + ("wire" if getattr(r, "spiral_wire", False) else "bar")
    if plain:
        k = 48 if hooked else 72
    elif epoxy:
        k = 48 if hooked else 72
    else:
        k = 48
    need = max(0.300, k * db)
    return need, f"{what}{', epoxy' if epoxy and not plain else ''}{', hooked' if hooked and k == 48 and (plain or epoxy) else ''}: max({k} db, 300 mm)"


def column_steel_problems(model, r, section: str) -> List[str]:
    """(2026-12-16) The bars and ties of a column that run into the steel of its composite
    section (:func:`steel_problems`); each tie's legs said once."""
    shape = section_shape(model, section)
    steel = (shape or {}).get("steel")
    got = _column_layout(model, r, section) if steel else None
    if not steel or got is None:
        return []
    bars, k = got
    named = [(y2, y3, sz, db, f"bar {i - k + 1} by hand" if i >= k else f"pattern bar at 3 = {y3 * 1000:.0f}, "
              f"2 = {y2 * 1000:.0f} mm") for i, (y2, y3, sz, db) in enumerate(bars)]
    L = model.units.factor("length")
    sizes = model.rebar_sizes
    td = sizes[r.tie_size].diameter * L if r.tie_size in sizes else 0.0
    code = composite_code(model)
    msgs = steel_problems(steel, named, column_tie_legs(model, r, section), td,
                          clear=composite_steel_clear(model), rule=f"{code} I2.1e(a)")
    seen, out = set(), []
    for msg in msgs:
        if msg not in seen:
            seen.add(msg)
            out.append(f"{section}: {msg}")
    return out


def column_unheld_bars(model, r, section: str) -> List[int]:
    """(2026-12-13) The bars placed by hand (1, 2 ...) at no corner of a tie drawn by hand - their
    lateral support is for the engineer to check (ACI 318-19 25.7.2.3)."""
    L = model.units.factor("length")
    corners = [(a * L, b * L) for t in column_free_ties(r) for a, b in zip(t.y2, t.y3)]
    return [i for i, b in enumerate(column_free_bars(r), 1)
            if not any(math.hypot(b.y2 * L - c[0], b.y3 * L - c[1]) <= TIE_ON_BAR for c in corners)]


def column_layout_text(r, circular: bool, mm: float = 1000.0) -> str:
    """Where the bars are, for the schedules: "8 = 3 on each local-2 face x 3 on each local-3 face",
    and those placed by hand by their place (local 2, local 3) from the centre in mm (``mm``: mm
    per model length unit)."""
    parts = []
    n = column_pattern_count(r, circular)
    if n:
        parts.append(f"{n} around" if circular else
                     f"{n} = {r.bars_2} on each local-2 face x {r.bars_3} on each local-3 face")
    free = column_free_bars(r)
    if free:
        at = ", ".join(f"{b.size or r.bar_size} at 3 = {b.y3 * mm:.0f}, 2 = {b.y2 * mm:.0f}" for b in free[:12])
        parts.append(f"{len(free)} placed by hand (local 3, local 2 from the centre, mm): {at}" +
                     (" ..." if len(free) > 12 else ""))
    ties = column_free_ties(r)
    if ties:
        hoops = sum(1 for t in ties if t.closed)
        parts.append(", ".join(x for x in (f"{hoops} tie{'s' if hoops != 1 else ''} round bars by hand" if hoops else "",
                                           f"{len(ties) - hoops} cross tie{'s' if len(ties) - hoops != 1 else ''} by hand"
                                           if len(ties) - hoops else "") if x))
    return "; ".join(parts) or "no bars"


# A beam set over spans of one size keys its zones by position ("mid"); over spans of several
# sizes each size has its own sections, keyed "position|section" ("mid|B40x80").
def zone_key(position: str, section: str = None) -> str:
    return f"{position}|{section}" if section else position


def split_key(key: str):
    """(position, section or None) of a zone key."""
    pos, _, sec = key.partition("|")
    return pos, (sec or None)


def zone_for(r, position: str, section: str = None):
    """The bars of beam set ``r`` at ``position`` in a beam of ``section``: its own section of
    that size (an earlier version's), else the position's, else (kept by size only) the first
    size's; an interior span's midspan kept before it had a section of its own: the midspan's."""
    for pos in ((position, "mid") if position == "mid_int" else (position,)):
        if section:
            z = r.zones.get(zone_key(pos, section))
            if z is not None:
                return z
        z = r.zones.get(pos)
        if z is None:  # (kept by size only - the spans were of several sizes: the first size's)
            z = next((r.zones[k] for k in sorted(r.zones) if split_key(k)[0] == pos and "|" in k), None)
        if z is not None:
            return z
    return None


def section_at(model, line, station: float):
    """The section of the frame of ``line`` at ``station``."""
    for f in line.frames:
        a, b = line.frame_stations(f)
        if a - 1e-9 <= station <= b + 1e-9:
            return model.frames[f].section
    return None


def set_zone_keys(model, lines, tag: str) -> List[tuple]:
    """The sections a beam set's schedule has: [(key, position, None)] - one per position its
    beams have (of sections 1-5), whatever their sizes."""
    have = set()
    for ln in lines:
        st = segment_tags(model.frames, ln)
        for p, a, b, i in ln.zones_of(lambda _i: (0.25, 1 / 3)):
            if st[i] == tag:
                have.add(p)
    return [(p, p, None) for p in BEAM_POSITIONS if p in have]


def check_marks(design, rebar_sizes, materials, frames) -> List[tuple]:
    """Problems of the reinforcement marks: (code, message).  A mark naming a bar size or a
    material that is not defined; a frame naming a mark that is not defined, or the mark of
    the other kind (a beam mark on a column)."""
    out = []
    for kind, table in (("Beam", design.beam_reinforcement), ("Column", design.column_reinforcement)):
        for name, r in table.items():
            for mat_field in ("long_material", "tie_material"):
                m = getattr(r, mat_field)
                if m and m not in materials:
                    out.append(("REBAR_MARK_MATERIAL", f"{kind} rebar set {name}: material {m} is not defined "
                                                       f"(Define > Materials)"))
            sizes = []
            if isinstance(r, BeamReinforcement):  # (every layer, every group, the corner bars)
                for z in r.zones.values():
                    sizes += z.sizes()
                sizes += [r.corner_top, r.corner_bottom]
            else:
                sizes += [r.bar_size, r.tie_size] + [b.size for b in column_free_bars(r)]
            for s in sorted({s for s in sizes if s}):
                if s not in rebar_sizes:
                    out.append(("REBAR_MARK_SIZE", f"{kind} rebar set {name}: bar size {s} is not defined "
                                                   f"(Define > Reinforcing Bar Sizes)"))
    for fname, f in frames.items():
        mark = getattr(f, "reinforcement", None)
        if not mark:
            continue
        if f.type == "Column":
            if mark not in design.column_reinforcement:
                out.append(("UNKNOWN_REBAR_MARK", f"Column {fname}: {mark} is not a column rebar set"))
        elif mark not in design.beam_reinforcement:
            out.append(("UNKNOWN_REBAR_MARK", f"{f.type} {fname}: {mark} is not a beam rebar set"))
    return out


def missing_data(kind: str, r, materials=None) -> List[str]:
    """What a rebar set lacks to be complete: its bars' / ties' material (a Rebar material)
    and the sizes of the bars it has - [] when complete."""
    out = []
    for fld, what in (("long_material", "material of the longitudinal bars"),
                      ("tie_material", "material of the stirrups / ties")):
        m = getattr(r, fld, "")
        if not m:
            out.append(what)
        elif materials is not None and m in materials and \
                not (getattr(materials[m], "type", "") or "").startswith("Rebar"):
            out.append(f"{what} ({m} is not a Rebar material)")
    if kind == "Column":
        # A hand-only cage does not use its saved pattern size unless
        # a manually placed bar inherits that size.
        free = column_free_bars(r)
        if not r.bar_size and (column_pattern_on(r) or not free or any(not b.size for b in free)):
            out.append("size of the longitudinal bars")
        if not r.tie_size:
            out.append("size of the ties")
    else:
        lack = set()
        for z in r.zones.values():
            for layer in z.top_layers() + z.bottom_layers():
                raw = [(layer.count, layer.size), (layer.extra, layer.extra_size)] + \
                    [(g.count, g.size) for g in layer.more]
                if any(n and not sz for n, sz in raw):
                    lack.add("size of some bars")
            if z.stirrup_legs and z.stirrup_spacing and not z.stirrup_size:
                lack.add("size of the stirrups")
        if r.zones and getattr(r, "corners", True) and not all(corner_sizes(r)):  # (the corners: their own, else the 1st layers')
            lack.add("size of the corner bars")
        if any(not b.size for b in (getattr(r, "hand_bars", None) or [])):
            lack.add("size of some bars placed by hand")
        if any(not t.size for t in (getattr(r, "hand_ties", None) or [])):
            lack.add("size of some ties placed by hand")
        out += sorted(lack)
    return out


def mark_users(frames, mark: str, kind: str = None) -> List[str]:
    """The frames carrying rebar set ``mark`` (``kind`` Beam / Column: only those - a beam set
    and a column set may have one name)."""
    return [n for n, f in frames.items() if getattr(f, "reinforcement", None) == mark
            and (kind is None or (f.type == "Column") == (kind == "Column"))]


def free_mark(table: dict, prefix: str) -> str:
    i = 1
    while f"{prefix}{i}" in table:
        i += 1
    return f"{prefix}{i}"


def frame_mode(model, frame) -> str:
    """Check (with the bars of its tag) or Design, for a beam / column."""
    own = getattr(frame, "rebar", None)  # (a beam's own bars)
    if own is not None:
        return "Check" if own.locked else "Design"
    mark = getattr(frame, "reinforcement", None)
    if not mark:
        return "Design"
    table = model.design.column_reinforcement if frame.type == "Column" else model.design.beam_reinforcement
    r = table.get(mark)
    return "Check" if r is not None and r.locked else "Design"


def set_all_locked(design, locked: bool) -> int:
    """Lock (checked with their bars) or unlock (designed anew) every tag of both schedules;
    the number changed."""
    n = 0
    for table in (design.beam_reinforcement, design.column_reinforcement):
        for r in table.values():
            if r.locked != locked:
                r.locked = locked
                n += 1
    return n


# --------------------------------------------------------------------------- fit of the bars
MIN_CLEAR = 0.025  # m: least clear gap between bars of a beam layer (ACI 318-19 25.2.1)
COLUMN_MIN_CLEAR = 0.040  # m: of the longitudinal bars of a column (ACI 318-19 25.2.3)
AGGREGATE_ASSUMED = 0.020  # m: the nominal maximum aggregate size when a set gives none


def clear_need(db: float, kind: str = "Beam", aggregate: float = 0.0) -> float:
    """The least clear gap between parallel bars (m), ACI 318-19: a beam layer max(25 mm, db,
    4/3 dagg) (25.2.1); column longitudinal bars max(40 mm, 1.5 db, 4/3 dagg) (25.2.3).
    ``aggregate`` 0: 20 mm assumed."""
    agg = aggregate if aggregate and aggregate > 0 else AGGREGATE_ASSUMED
    if kind == "Column":
        return max(COLUMN_MIN_CLEAR, 1.5 * db, 4.0 / 3.0 * agg)
    return max(MIN_CLEAR, db, 4.0 / 3.0 * agg)


def clear_rule(kind: str = "Beam", aggregate: float = 0.0) -> str:
    """The rule of :func:`clear_need`, short (for the messages): its clause."""
    return "ACI 318-19 25.2.3" if kind == "Column" else "ACI 318-19 25.2.1"


def layer_xs(width: float, cover: float, tie_d: float, dbs: List[float]) -> List[float]:
    """The centres of a layer's bars across ``width`` from its centre line (m): the outer bars
    against the stirrup legs, the clear gaps between bars all the same - the one layout the
    drawing and the fit check use."""
    dbs = [d for d in dbs if d > 0]
    if not dbs:
        return []
    if len(dbs) == 1:
        return [0.0]
    x = -width / 2 + cover + tie_d
    gap = (width - 2 * (cover + tie_d) - sum(dbs)) / (len(dbs) - 1)
    out = []
    for d in dbs:
        out.append(x + d / 2)
        x += d + gap
    return out


LEG_TOL = 0.010  # m: how far off one above the other a top and a bottom bar may be for a leg


def leg_bars(width: float, cover: float, tie_d: float, top_dias: List[float], bottom_dias: List[float]):
    """(2026-12-09) Where a stirrup's inner legs can hang: [(x top bar, x bottom bar, db top, db
    bottom)] - the middle bars (not the corners) of the 1st top and 1st bottom layers one above
    the other (within half their diameters + 10 mm).  An inner leg is a single leg hooked around
    one of each, so a stirrup has at most 2 + len(...) legs."""
    if len(top_dias) < 3 or len(bottom_dias) < 3:
        return []
    xt = layer_xs(width, cover, tie_d, list(top_dias))[1:-1]
    xb = layer_xs(width, cover, tie_d, list(bottom_dias))[1:-1]
    dt, dbs = list(top_dias)[1:-1], list(bottom_dias)[1:-1]
    out, used = [], set()
    for x, d in zip(xt, dt):
        near = [(abs(x - x2), j) for j, (x2, d2) in enumerate(zip(xb, dbs))
                if j not in used and abs(x - x2) <= (d + d2) / 2 + LEG_TOL]
        if near:
            j = min(near)[1]
            used.add(j)
            out.append((x, xb[j], d, dbs[j]))
    return out


def spread_legs(cands: List[float], lo: float, hi: float, inner: int):
    """(indices of ``cands``, symmetric) - ``inner`` of the places ``cands`` (the middle bars, by
    their x) for the inner legs: each nearest to the legs spread evenly between the outer legs
    at ``lo`` and ``hi``; not symmetric when a leg falls half way between two bars (an odd
    number of inner legs with no middle bar)."""
    if inner <= 0 or not cands:
        return [], True
    used, sym = [], True
    for j in range(1, inner + 1):
        t = lo + (hi - lo) * j / (inner + 1)
        d = sorted((abs(x - t), i) for i, x in enumerate(cands) if i not in used)
        if not d:
            break
        if len(d) > 1 and abs(d[0][0] - d[1][0]) < 1e-9:
            sym = False
        used.append(d[0][1])
    mid = (lo + hi) / 2
    xs = sorted(round(cands[i] - mid, 6) for i in used)
    if xs != sorted(-x for x in xs):
        sym = False
    return sorted(used), sym


def pick_legs(pairs, inner: int, lo: float = None, hi: float = None):
    """``inner`` of the places :func:`leg_bars` gives, spread across symmetrically (``lo`` /
    ``hi``: the outer legs; by default the outermost places)."""
    if inner <= 0 or not pairs:
        return []
    xs = [(a + b) / 2 for a, b, *_r in pairs]
    lo = min(xs) if lo is None else lo
    hi = max(xs) if hi is None else hi
    idx, _sym = spread_legs(xs, lo, hi, inner)
    return [pairs[i] for i in idx]


def legs_problem(legs: int, pairs, lo: float = None, hi: float = None) -> str:
    """The stirrup's inner legs with no middle bars top and bottom to hang on, or not symmetric
    (`spread_legs`), said ('' none)."""
    inner = max(int(legs or 0) - 2, 0)
    if inner > len(pairs):
        return f"{legs} legs need {inner} middle bar{'s' if inner > 1 else ''} top and bottom, one above the other"
    if inner and lo is not None:
        if not spread_legs([(a + b) / 2 for a, b, *_r in pairs], lo, hi, inner)[1]:
            return f"{legs} legs not symmetric (no middle bar)"
    return ""


def bar_fit(width: float, cover: float, tie_d: float, n: int, db: float, kind: str = "Beam",
            aggregate: float = 0.0):
    """(fits, clear gap, least gap) of ``n`` bars of diameter ``db`` in one row across
    ``width`` (all in metres)."""
    need = clear_need(db, kind, aggregate)
    if n <= 1:
        return True, 0.0, need
    gap = (width - 2 * (cover + tie_d) - n * db) / (n - 1)
    return gap >= need - 1e-9, gap, need


def layer_fit(width: float, cover: float, tie_d: float, dbs: List[float], aggregate: float = 0.0):
    """(fits, clear gap, least gap) of one beam layer of bars of diameters ``dbs`` (side to side)
    across ``width`` (m), laid as :func:`layer_xs` (equal clear gaps); the least gap of the
    largest bar (ACI 318-19 25.2.1)."""
    dbs = [d for d in dbs if d > 0]
    need = clear_need(max(dbs) if dbs else 0.0, "Beam", aggregate)
    if len(dbs) <= 1:
        return True, 0.0, need
    gap = (width - 2 * (cover + tie_d) - sum(dbs)) / (len(dbs) - 1)
    return gap >= need - 1e-9, gap, need


def ring_fit(d: float, cover: float, tie_d: float, n: int, db: float, aggregate: float = 0.0):
    """(fits, clear gap, least gap) of ``n`` bars around a circular column of diameter ``d``
    (m): the gap is the straight one between the surfaces of neighbouring bars (the chord
    between centres less db), the least that of column bars (ACI 318-19 25.2.3)."""
    import math
    need = clear_need(db, "Column", aggregate)
    if n <= 1:
        return True, 0.0, need
    rc = (d - 2 * (cover + tie_d) - db) / 2.0
    gap = 2.0 * rc * math.sin(math.pi / n) - db
    return gap >= need - 1e-9, gap, need


# ------------------------------------------------------- Section Designer: bars placed by hand
# (2026-12-15) A Section Designer section with concrete in it takes reinforcing bars only when
# its "Rebar placed by hand" option is on (``params["rebar"]``) - and then only bars and ties
# placed by hand (no layers or pattern): its outline is drawn and the fit checked against it.
def _designer_has_concrete(model, s) -> bool:
    mats = model.materials

    def concrete(name):
        return (getattr(mats.get(name), "type", "") or "").startswith("Concrete")
    if concrete(s.material) and any(not g.get("hole") and not g.get("material") for g in s.geometry or []):
        return True
    return any(not g.get("hole") and g.get("material") and concrete(g["material"]) for g in s.geometry or [])


def designer_rebar_allowed(model, section: str) -> bool:
    """A Section Designer section with concrete in it and "Rebar placed by hand" on."""
    s = model.frame_sections.get(section)
    return (s is not None and s.shape == "Section Designer" and bool((s.params or {}).get("rebar"))
            and _designer_has_concrete(model, s))


def hand_only_section(model, section: str) -> bool:
    """Bars placed by hand only (no layers, pattern or stirrups / ties of the section's own):
    a Section Designer section that takes bars."""
    return designer_rebar_allowed(model, section)


def designer_outline(model, section: str) -> Optional[dict]:
    """{"b", "h", "c2", "c3", "outline": [[(y2, y3)] each solid], "holes": [[(y2, y3)]]} in m
    about the centroid (y2 up, y3 across - local 2 and 3) of a Section Designer section's
    concrete: its size (b across, h up) and the middle of that from the centroid (c2, c3); None
    when it has none.  Bars placed by hand in it are placed from the centroid."""
    s = model.frame_sections.get(section)
    if s is None or not s.geometry:
        return None
    from .section_shapes import designer_parts, designer_properties
    L = model.units.factor("length")
    try:
        p, _mesh = designer_properties(s.geometry, False)
        parts = designer_parts(s.geometry)
    except Exception:  # (a drawing that cannot be read: nothing to place bars in)
        return None
    mats = model.materials
    solids, holes = [], []
    for mat, (sol, hol) in parts.items():
        name = mat or s.material
        if not (getattr(mats.get(name), "type", "") or "").startswith("Concrete"):
            holes += [P for P in sol]  # (steel in the concrete: no bars there)
            continue
        solids += list(sol)
        holes += list(hol)
    if not solids:
        return None

    def loc(P):
        return [((float(y) - p.yc) * L, (float(x) - p.xc) * L) for x, y in P]
    out = {"outline": [loc(P) for P in solids], "holes": [loc(P) for P in holes]}
    ys = [q[0] for P in out["outline"] for q in P]
    xs = [q[1] for P in out["outline"] for q in P]
    # its size, and the middle of it from the centroid (the bars' places are from the centroid)
    out["h"], out["b"] = max(ys) - min(ys), max(xs) - min(xs)
    out["c2"], out["c3"] = (max(ys) + min(ys)) / 2, (max(xs) + min(xs)) / 2
    return out


def _seg_distance(py, px, ay, ax, by, bx) -> float:
    dy, dx = by - ay, bx - ax
    n2 = dy * dy + dx * dx
    t = 0.0 if n2 <= 0 else max(0.0, min(1.0, ((py - ay) * dy + (px - ax) * dx) / n2))
    return math.hypot(py - (ay + t * dy), px - (ax + t * dx))


def _inside(P, y2, y3) -> bool:
    inside = False
    n = len(P)
    for i in range(n):
        (ay, ax), (by, bx) = P[i], P[(i + 1) % n]
        if (ay > y2) != (by > y2):
            x = ax + (y2 - ay) * (bx - ax) / (by - ay)
            if y3 < x:
                inside = not inside
    return inside


def outline_clearance(shape: dict, y2: float, y3: float) -> float:
    """How far (m) a point (y2, y3) is inside the concrete of an outline (:func:`designer_outline`)
    from its nearest face (a hole's edge too); negative outside it."""
    loops = list(shape.get("outline") or []) + list(shape.get("holes") or [])
    d = min((_seg_distance(y2, y3, *P[i], *P[(i + 1) % len(P)]) for P in loops for i in range(len(P))),
            default=0.0)
    inside = any(_inside(P, y2, y3) for P in shape.get("outline") or []) and \
        not any(_inside(P, y2, y3) for P in shape.get("holes") or [])
    return d if inside else -d


def is_round(sec) -> bool:
    """(2026-12-16) A round concrete section: circular, or a composite one with a round outline
    (the composite form's "circle" - it was taken as a square)."""
    shape = getattr(sec, "shape", "") or ""
    return shape == "Circular" or (shape == "Composite" and (getattr(sec, "params", None) or {}).get("composite")
                                   == "circle")


def composite_steel(model, section: str) -> List[list]:
    """(2026-12-16) The steel shapes in a composite section (the composite form's: a steel I in the
    concrete): [[(y2, y3)] m] from the middle of the concrete (y2 up, y3 across); [] none."""
    return [P for P, _m in composite_steel_parts(model, section)]


def composite_steel_parts(model, section: str) -> List[tuple]:
    """(2026-12-16) :func:`composite_steel` with each shape's material: [([(y2, y3)] m, name)]."""
    s = model.frame_sections.get(section)
    if s is None or s.shape != "Composite" or not s.geometry:
        return []
    from .section_shapes import designer_parts
    L = model.units.factor("length")
    try:
        parts = designer_parts(s.geometry)
    except Exception:  # (a drawing that cannot be read: nothing known of its steel)
        return []
    mats = model.materials

    def concrete(name):
        return (getattr(mats.get(name), "type", "") or "").startswith("Concrete")
    conc = [P for k, (sol, _h) in parts.items() if concrete(k or s.material) for P in sol]
    if not conc:
        return []
    xs = [float(q[0]) for P in conc for q in P]
    ys = [float(q[1]) for P in conc for q in P]
    x0, y0 = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    return [([((float(y) - y0) * L, (float(x) - x0) * L) for x, y in P], k or s.material)
            for k, (sol, _h) in parts.items() if not concrete(k or s.material) for P in sol]


def steel_clearance(steel: List[list], y2: float, y3: float) -> float:
    """How far (m) a point is from the nearest steel shape's edge; negative inside one; inf none."""
    if not steel:
        return math.inf
    d = min(_seg_distance(y2, y3, *P[i], *P[(i + 1) % len(P)]) for P in steel for i in range(len(P)))
    return -d if any(_inside(P, y2, y3) for P in steel) else d


def segment_steel_gap(steel: List[list], a, b) -> float:
    """The least distance (m) from the segment a-b [(y2, y3)] to the steel shapes (0 when it runs
    into one); inf none."""
    if not steel:
        return math.inf
    best = math.inf
    for P in steel:
        if _inside(P, *a) or _inside(P, *b):
            return 0.0
        n = len(P)
        for i in range(n):
            c, d = P[i], P[(i + 1) % n]
            if _segments_cross(a, b, c, d):
                return 0.0
            best = min(best, _seg_distance(*a, *c, *d), _seg_distance(*b, *c, *d),
                       _seg_distance(*c, *a, *b), _seg_distance(*d, *a, *b))
    return best


def _segments_cross(a, b, c, d) -> bool:
    def side(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    d1, d2, d3, d4 = side(c, d, a), side(c, d, b), side(a, b, c), side(a, b, d)
    return (d1 > 0) != (d2 > 0) and (d3 > 0) != (d4 > 0) and d1 * d2 < 0 and d3 * d4 < 0


def steel_problems(steel: List[list], bars, ties, td: float, clear=None, rule: str = "") -> List[str]:
    """(2026-12-16) What runs into the steel of a composite section: a bar [(y2, y3, size, db, name)]
    in it, touching it, or nearer than ``clear`` = (times db, at least m) clear of it (``rule``);
    a tie's leg [(name, (y2, y3), (y2, y3))] (from bar centre to bar centre) through it or
    touching it (td the tie's diameter)."""
    out = []
    if not steel:
        return out
    for y2, y3, sz, db, name in bars:
        got = steel_clearance(steel, y2, y3)
        if got < 0:
            out.append(f"{name} ({sz}) is in the steel section")
        elif got < db / 2 - 1e-6:
            out.append(f"{name} ({sz}) runs into the steel section")
        elif clear is not None and db > 0:
            need = max(clear[0] * db, clear[1])
            if got - db / 2 < need - 1e-6:
                out.append(f"{name} ({sz}) {(got - db / 2) * 1000:.0f} mm clear of the steel < {need * 1000:.0f} mm "
                           f"(max {clear[0]:g} db, {clear[1] * 1000:.0f} mm; {rule})")
    for name, a, b in ties:
        if segment_steel_gap(steel, a, b) < td / 2 - 1e-6:
            out.append(f"{name} passes through the steel section (a tie cannot go through it)")
    return out


def section_shape(model, section: str):
    """The size of a concrete section in metres for the fit of the bars: {"b", "h"} (b the web
    width of a T) or {"d"} for a circle; a Section Designer section that takes bars (by hand):
    its outline too (:func:`designer_outline`), one that does not - None; None when it has no
    size."""
    s = model.frame_sections.get(section)
    if s is None or not s.t3:
        return None
    if s.shape == "Section Designer":
        return designer_outline(model, section) if designer_rebar_allowed(model, section) else None
    L = model.units.factor("length")
    out = {"d": s.t3 * L} if is_round(s) else \
        {"b": s.tw * L, "h": s.t3 * L} if s.shape == "Concrete Tee" and s.tw else {"b": (s.t2 or 0.0) * L, "h": s.t3 * L}
    steel = composite_steel(model, section)  # (2026-12-16: the steel in a composite section - no bars or ties in it)
    if steel:
        out["steel"] = steel
    return out


def cage_width(model, section: str, default: float = 0.3) -> float:
    """The width (m) of the concrete a beam's cage lies in: the web of a T, the width of a
    rectangle - one rule for the fit of the bars, the form's section, the 3D bars, the
    stirrups' length and the width a beam framing in sees (CD01, 2026-12-12: the 3D took the
    flange of a T 1200 / web 300 and drew the bottom bars 400 mm outside the web)."""
    shape = section_shape(model, section)
    b = (shape or {}).get("b") or 0.0
    return b if b > 0 else default


def _mm(v: float) -> str:
    return f"{float(f'{v * 1000:.3g}'):g}"


def fit_problems(model, r, sections, positions=None) -> List[str]:
    """Where the bars of tag ``r`` do not fit (clear gap < max(db, 25 mm)) in each of
    ``sections`` - the sizes of the frames that carry it; for a beam tag only at
    ``positions`` (all when None).  One line per section and place."""
    L = model.units.factor("length")
    sizes = model.rebar_sizes
    out: List[str] = []

    def d(size):
        return sizes[size].diameter * L if size in sizes else 0.0
    cover = r.cover * L
    if isinstance(r, BeamReinforcement):
        # a zone of one size is checked in that size; a position's zone in every size given
        keyed = {k for k in r.zones if "|" in k}
        for sec in list(sections) + sorted({split_key(k)[1] for k in keyed} - set(sections)):
            shape = section_shape(model, sec)
            if shape is None or "b" not in shape:
                continue
            for key in sorted(r.zones, key=lambda k_: (BEAM_POSITIONS.index(split_key(k_)[0])
                                                       if split_key(k_)[0] in BEAM_POSITIONS else 9, k_)):
                p, ksec = split_key(key)
                z = r.zones[key]
                if p not in BEAM_POSITIONS:  # (a section of an earlier version: not used)
                    continue
                if positions is not None and key not in positions and p not in positions:
                    continue
                if (ksec and ksec != sec) or (not ksec and zone_key(p, sec) in r.zones):
                    continue
                if ksec is None and sec not in sections:
                    continue
                title = POSITION_TITLES.get(p, p).lower()
                tl, bl = z.top_layers(), z.bottom_layers()
                rows = [(("top" if i == 0 else "top 2nd layer" if i == 1 else f"top layer {i + 1}"), b)
                        for i, b in enumerate(tl)] + \
                       [(("bottom" if i == 0 else "bottom 2nd layer" if i == 1 else f"bottom layer {i + 1}"), b)
                        for i, b in enumerate(bl)]
                ok_h, room = layers_room(shape["h"], cover, d(z.stirrup_size),
                                         [max(b.diameters(d)) for b in tl if b.total()],
                                         [max(b.diameters(d)) for b in bl if b.total()])
                if not ok_h:
                    out.append(f"{sec}: {title} - {len(tl)} top + {len(bl)} bottom layers do not fit in "
                               f"the depth - {_mm(-room)} mm too many (clear gaps of max(db, 25 mm))")
                for where, layer in rows:
                    if not layer.total():
                        continue
                    ok, gap, need = layer_fit(shape["b"], cover, d(z.stirrup_size), layer.diameters(d),
                                              r.aggregate * L)
                    if not ok:  # (by the position's name: the section numbers are the schedule's)
                        out.append(f"{sec}: {title} {where} "
                                   f"{layer.text()} - clear gap {_mm(max(gap, 0))} mm < {_mm(need)} mm "
                                   f"({clear_rule('Beam', r.aggregate * L)})")
        return out
    for sec in sections:
        out += column_layout_problems(model, r, sec)
        if not column_pattern_on(r):  # (no pattern: the bars placed by hand only)
            continue
        shape = section_shape(model, sec)
        if shape is None:
            continue
        db, td = d(r.bar_size), d(r.tie_size)
        if not db:
            continue
        rule = clear_rule("Column", r.aggregate * L)
        if "d" in shape:
            n = r.bars_total
            ok, gap, need = ring_fit(shape["d"], cover, td, n, db, r.aggregate * L)
            if not ok:
                out.append(f"{sec}: {n}-{r.bar_size} around - clear gap {_mm(max(gap, 0))} mm < {_mm(need)} mm "
                           f"({rule})")
            continue
        fits, need = True, 0.0
        for n, w, face in ((r.bars_2, shape["h"], "local 2 faces"), (r.bars_3, shape["b"], "local 3 faces")):
            ok, gap, need = bar_fit(w, cover, td, n, db, "Column", r.aggregate * L)
            if not ok:
                fits = False
                out.append(f"{sec}: {face} {n}-{r.bar_size} - clear gap {_mm(max(gap, 0))} mm < {_mm(need)} mm "
                           f"({rule})")
        if fits and need > 0:
            # the bars as they are placed (the drawings' and the 3-D bars' layout): a corner bar
            # rests in the tie's bend, a little in from where the even spacing along the face
            # has it, and is closer to the next bar than that spacing says (DS05: 37.1 mm where
            # the faces' check read 40)
            got = _column_layout(model, r, sec)
            pat = got[0][:got[1]] if got is not None else []
            real = min((math.hypot(a[0] - b[0], a[1] - b[1]) - (a[3] + b[3]) / 2
                        for i, a in enumerate(pat) for b in pat[i + 1:]), default=None)
            if real is not None and real < need - 1e-6:
                out.append(f"{sec}: clear gap {max(real, 0) * 1000:.1f} mm < {_mm(need)} mm between a corner bar "
                           f"and the next (the corner bars rest in the ties' bends) ({rule})")
        if r.tie_legs_2 > r.bars_3 or r.tie_legs_3 > r.bars_2:  # (a leg needs a bar to hold)
            out.append(f"{sec}: ties {r.tie_legs_2} x {r.tie_legs_3} legs - more legs than bars to hold "
                       f"({r.bars_3} x {r.bars_2} bars on the faces)")
        for n, legs, axis in ((r.bars_3, r.tie_legs_2, "local 2"), (r.bars_2, r.tie_legs_3, "local 3")):
            extra = max(0, min(legs, n) - 2)  # (2026-12-09: inner ties placed symmetrically)
            if extra and n > 2 and not spread_legs([float(i) for i in range(1, n - 1)], 0.0, float(n - 1),
                                                    extra)[1]:
                out.append(f"{sec}: {legs} tie legs along {axis} not symmetric (no middle bar)")
    return out


# ---------------------------------------------------------------- tags along the beam lines
def segment_tags(frames, line) -> List[object]:
    """The tag of each segment (span / cantilever) of a beam line: the tag of its frames, the
    most common when they differ (None: no tag, designed)."""
    out = []
    for i in range(len(line.segments)):
        tags = [getattr(frames[f], "reinforcement", None) for f in line.segment_frames(i) if f in frames]
        if not tags:
            out.append(None)
            continue
        out.append(max(dict.fromkeys(tags), key=tags.count))
    return out


def tag_positions(frames, lines, tag: str) -> List[str]:
    """The schedule positions the parts of the beam lines with ``tag`` have."""
    have = set()
    for ln in lines:
        st = segment_tags(frames, ln)
        for p, _a, _b, i in ln.zones_of(lambda _i: (0.25, 1 / 3)):
            if st[i] == tag:
                have.add(p)
    return [p for p in BEAM_POSITIONS if p in have]


def tag_spans(frames, lines, tag: str) -> List[float]:
    """The lengths of the spans (not cantilevers) carrying ``tag``."""
    out = []
    for ln in lines:
        st = segment_tags(frames, ln)
        out += [g.length for i, g in enumerate(ln.segments) if g.kind == "span" and st[i] == tag]
    return out


SPAN_RATIO_NOTE = 1.5  # longest / shortest span of one beam tag above which Check Model notes it


# ------------------------------------------------------------------- one rebar set, one place
# A rebar set (code: mark) is the bars of one place: a run of whole spans (and cantilevers)
# one after the other along one beam line, or a run of columns one above the other in one
# column stack.  Bars like those of another place are copied, not shared; the name in the
# drawings and reports - the tag, ``label`` - may be shared by sets with the same details.
BEAM_SET_PREFIX, COLUMN_SET_PREFIX = "BS", "CS"
_BAR_FIELDS_SKIP = ("name", "locked", "notes", "label", "tag_locked", "auto_name")


def same_bars(a, b, keys_a=None, keys_b=None) -> bool:
    """Whether two rebar sets of a kind have the same bars (materials, cover, reaches, corner
    bars, every position / face) - all but their name, lock, notes and tag; layers compare by
    their bars, however split in groups.  ``keys_a`` / ``keys_b``: the sections each set's
    place has (only those compare; the places must have the same ones) - without them every
    section with bars compares."""
    if type(a) is not type(b):
        return False
    import dataclasses
    for f in dataclasses.fields(a):
        if f.name in _BAR_FIELDS_SKIP:
            continue
        va, vb = getattr(a, f.name), getattr(b, f.name)
        if f.name == "zones":
            if keys_a is not None and keys_b is not None:
                if set(keys_a) != set(keys_b):
                    return False
                keys = set(keys_a)
            else:
                keys = {k for k, z in va.items() if not z.is_empty()} | {k for k, z in vb.items() if not z.is_empty()}
            empty = BeamZone().signature()
            for k in keys:
                za, zb = va.get(k), vb.get(k)
                if (za.signature() if za is not None else empty) != (zb.signature() if zb is not None else empty):
                    return False
        elif isinstance(va, float) or isinstance(vb, float):
            if abs((va or 0.0) - (vb or 0.0)) > 1e-9 * max(1.0, abs(va or 0.0), abs(vb or 0.0)):
                return False
        elif va != vb:
            return False
    return True


def rename_section_in_sets(design, old: str, new: str) -> int:
    """A frame section was renamed: the beam sets' sections of that size follow (zone keys
    position|section); the number of keys renamed."""
    n = 0
    for r in design.beam_reinforcement.values():
        for key in [k for k in r.zones if split_key(k)[1] == old]:
            r.zones[zone_key(split_key(key)[0], new)] = r.zones.pop(key)
            n += 1
    return n


def unused_sets(model) -> List[tuple]:
    """The rebar sets no frame carries: [(kind, name)]."""
    used = {(f.type == "Column", f.reinforcement) for f in model.frames.values() if f.reinforcement}
    out = []
    for kind, table in (("Beam", model.design.beam_reinforcement), ("Column", model.design.column_reinforcement)):
        out += [(kind, n) for n in table if ((kind == "Column"), n) not in used]
    return out


def column_stacks(model, frames=None) -> List[List[str]]:
    """The column stacks: Column frames one above the other (joined end to end, within 10
    degrees), each from the bottom up; ``frames`` - only the stacks through these."""
    import math
    from .beam_lines import COLLINEAR_DEG, _unit, _xyz
    cols = {n: f for n, f in model.frames.items()
            if f.type == "Column" and f.point_i in model.points and f.point_j in model.points}
    ends = {}
    unit = {}
    for n, f in cols.items():
        a, b = _xyz(model, f.point_i), _xyz(model, f.point_j)
        if a[2] > b[2]:
            a, b = b, a
        u, L = _unit(a, b)
        if u is None:
            continue
        unit[n] = u
        ends[n] = (a, b)
    at = {}
    for n, f in cols.items():
        if n in unit:
            at.setdefault(f.point_i, []).append(n)
            at.setdefault(f.point_j, []).append(n)
    cos_tol = math.cos(math.radians(COLLINEAR_DEG))
    parent = {n: n for n in unit}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    # a stack is a chain: at a joint a column joins the one going on from it (within 10
    # degrees) - at a fork (a Y: two going on) only the clearly straightest, none when the
    # branches are as straight as each other; columns side by side are never one stack
    def dot(a, b):
        return abs(sum(x * y for x, y in zip(unit[a], unit[b])))

    def at_top(n, p):  # (p is the upper end of column n)
        f = model.frames[n]
        za, zb = _xyz(model, f.point_i)[2], _xyz(model, f.point_j)[2]
        return p == (f.point_j if zb >= za else f.point_i)
    for p, lst in at.items():
        lows = [n for n in lst if at_top(n, p)]
        highs = [n for n in lst if not at_top(n, p)]
        for lo in lows:
            cands = sorted(((dot(lo, hi), hi) for hi in highs if dot(lo, hi) >= cos_tol), reverse=True)
            if not cands or (len(cands) > 1 and cands[0][0] - cands[1][0] < 1e-6):
                continue
            hi = cands[0][1]
            back = sorted(((dot(o, hi), o) for o in lows if dot(o, hi) >= cos_tol), reverse=True)
            if back[0][1] != lo or (len(back) > 1 and back[0][0] - back[1][0] < 1e-6):
                continue
            parent[find(lo)] = find(hi)
    groups = {}
    for n in unit:
        groups.setdefault(find(n), []).append(n)
    out = [sorted(g, key=lambda n: (ends[n][0][2], n)) for g in groups.values()]
    if frames is not None:
        want = set(frames)
        out = [g for g in out if want & set(g)]
    return sorted(out, key=lambda g: g[0])


def _depth(model, frames):
    """The depth of the sections of ``frames`` (the deepest; None: none known)."""
    ds = [model.frame_sections[model.frames[n].section].t3 for n in frames
          if model.frames[n].section in model.frame_sections and model.frame_sections[model.frames[n].section].t3]
    return max(ds) if ds else None


def set_places(model, kind: str, name: str, lines=None, stacks=None) -> List[List[str]]:
    """The places of rebar set ``name`` (``kind`` Beam / Column): runs of its frames - whole
    spans one after the other along a beam line, all of one depth (a span of another depth
    starts another place; frames in a line without supports: the line), or columns one above
    the other in a stack.  One place is right; more mean the set was given to separate places
    (or over different depths)."""
    users = mark_users(model.frames, name)
    users = [n for n in users if (model.frames[n].type == "Column") == (kind == "Column")]
    if not users:
        return []
    mine = set(users)
    out: List[List[str]] = []
    if kind == "Column":
        stacks = column_stacks(model, users) if stacks is None else stacks
        seen = set()
        for g in stacks:
            run: List[str] = []
            for n in g:
                if n in mine:
                    run.append(n)
                elif run:
                    out.append(run)
                    run = []
            if run:
                out.append(run)
            seen |= set(g)
        out += [[n] for n in users if n not in seen]
        return out
    from .beam_lines import beam_lines
    lines = beam_lines(model, users) if lines is None else lines
    seen = set()
    for ln in lines:
        if not mine & set(ln.frames):
            continue
        seen |= set(ln.frames)
        if not ln.segments:
            out.append([n for n in ln.frames if n in mine])
            continue
        run, run_depth = [], None
        for i in range(len(ln.segments)):
            here = [n for n in ln.segment_frames(i) if n in mine]
            if here:
                dep = _depth(model, here)
                if run and dep is not None and run_depth is not None and abs(dep - run_depth) > 1e-9:
                    out.append(run)  # (a set is of one depth: a deeper / shallower span starts another)
                    run = []
                run += here
                run_depth = dep if dep is not None else run_depth
            elif run:
                out.append(run)
                run, run_depth = [], None
        if run:
            out.append(run)
    out += [[n] for n in users if n not in seen]
    return out


def split_shared_sets(model, names=None, keep=None, label_old: bool = True) -> List[tuple]:
    """Give each place of a rebar set used at more than one place a set of its own: one place
    keeps the set (the one with most of ``keep`` [name] - the frames it had -, else the first),
    the others get copies (the same bars, lock and drawing name - with ``label_old`` the old
    name when it had none) under new names.  ``names``: (kind, name) to look at (all when
    None).  [(kind, old name, new name, frames)]."""
    import copy as _copy
    design = model.design
    out = []
    lines = None
    for kind, table, prefix in (("Beam", design.beam_reinforcement, BEAM_SET_PREFIX),
                                ("Column", design.column_reinforcement, COLUMN_SET_PREFIX)):
        for name in sorted(table):
            if names is not None and (kind, name) not in names:
                continue
            if kind == "Beam" and lines is None:
                from .beam_lines import beam_lines
                marked = [n for n, f in model.frames.items() if f.type == "Beam" and f.reinforcement]
                lines = beam_lines(model, marked) if marked else []
            places = set_places(model, kind, name, lines=lines if kind == "Beam" else None)
            if len(places) <= 1:
                continue
            r = table[name]
            if label_old and not r.label:
                r.label = name
            had = set((keep or {}).get(name, ()))
            if had:
                best = max(range(len(places)), key=lambda i: (len(had & set(places[i])), -i))
                places = [places[best]] + places[:best] + places[best + 1:]
            for place in places[1:]:
                new = free_mark(table, prefix)
                c = _copy.deepcopy(r)
                c.name = new
                table[new] = c
                for n in place:
                    model.frames[n].reinforcement = new
                out.append((kind, name, new, list(place)))
    return out


def used_zone_keys(model, kind: str = "Beam") -> Dict[str, List[str]]:
    """{beam set: the zone keys its place has} (the sections its schedule shows) - for the
    sets with a place."""
    if kind != "Beam":
        return {}
    from .beam_lines import beam_lines
    marked = [n for n, f in model.frames.items() if f.type == "Beam" and f.reinforcement]
    lines = beam_lines(model, marked) if marked else []
    by: Dict[str, list] = {}
    for ln in lines:
        for t in {model.frames[n].reinforcement for n in ln.frames if model.frames[n].reinforcement}:
            by.setdefault(t, []).append(ln)
    return {t: [k for k, _p, _s in set_zone_keys(model, lns, t)] for t, lns in by.items()
            if t in model.design.beam_reinforcement}


def label_conflicts(design, model=None) -> List[tuple]:
    """Tags (names in the drawings) shared by rebar sets whose bars differ: [(kind, tag, [set
    names])] - told when the drawings and reports are made, not by Check Model.  With
    ``model`` only the sections each set's place has compare."""
    out = []
    keys = used_zone_keys(model) if model is not None else {}
    for kind, table in (("Beam", design.beam_reinforcement), ("Column", design.column_reinforcement)):
        by = {}
        for n, r in table.items():
            if r.label:
                by.setdefault(r.label, []).append(n)

        def same(a, b):
            ka, kb = (keys.get(a), keys.get(b)) if kind == "Beam" else (None, None)
            return same_bars(table[a], table[b], ka, kb)
        for lab, ns in sorted(by.items()):
            ns = sorted(ns)
            if len(ns) > 1 and not all(same(ns[0], x) for x in ns[1:]):
                out.append((kind, lab, ns))
    return out


# ------------------------------------------------------------- names: renumber, auto tags
def _place_key(model, frames):
    """Where a place is, for ordering: (elevation, y, x) of its lowest / first joint."""
    pts = []
    for n in frames:
        f = model.frames.get(n)
        if f is None:
            continue
        for p in (f.point_i, f.point_j):
            pt = model.points.get(p)
            if pt is not None:
                pts.append((pt.z, pt.y, pt.x))
    return min(pts) if pts else (0.0, 0.0, 0.0)


def _set_frames(model, kind, name):
    return mark_users(model.frames, name, kind)


def renumber_sets(model) -> List[tuple]:
    """Give the rebar sets named by the program (``auto_name``) the names BS1, BS2 ... / CS1 ...
    in turn by place - story by story from the bottom, then along y, then x (sets without a
    place last); the names the user gave are kept and skipped.  [(kind, old, new)]."""
    design = model.design
    out = []
    for kind, attr, prefix in (("Beam", "beam_reinforcement", BEAM_SET_PREFIX),
                               ("Column", "column_reinforcement", COLUMN_SET_PREFIX)):
        table = getattr(design, attr)
        fixed = {n for n, r in table.items() if not r.auto_name}
        movers = [n for n in table if n not in fixed]
        placed = {n: _set_frames(model, kind, n) for n in movers}
        movers.sort(key=lambda n: (0, _place_key(model, placed[n])) if placed[n] else (1, (0, 0, 0)))
        new_names, i = {}, 1
        for n in movers:
            while f"{prefix}{i}" in fixed:
                i += 1
            new_names[n] = f"{prefix}{i}"
            i += 1
        if all(new_names[n] == n for n in movers):
            continue
        rs = {n: table.pop(n) for n in movers}
        for old, new in new_names.items():
            rs[old].name = new
            table[new] = rs[old]
            for f in placed[old]:
                model.frames[f].reinforcement = new
            if old != new:
                out.append((kind, old, new))
    return out


def _steel_area(r, sizes, keys=None, circular: bool = None) -> float:
    """The steel of a set: a beam set's bars; a column set's - the bars around for a circular
    column (``circular``), else the bars on the faces (the count the members use)."""
    if isinstance(r, BeamReinforcement):
        return sum(b.area(sizes) for k, z in r.zones.items() if keys is None or k in keys
                   for b in z.top_layers() + z.bottom_layers())
    if circular is None:
        circular = not (r.bars_2 and r.bars_3)
    return column_steel_area(r, sizes, circular)


def other_table(design, kind: str) -> dict:
    return design.column_reinforcement if kind == "Beam" else design.beam_reinforcement


def auto_tags(model, kinds=("Beam", "Column"), prefixes=None, by_floor: bool = False,
              first_floor: int = 1) -> int:
    """Name the rebar sets for the drawings and reports (their tags): the sets with the same
    details - the same section sizes and the same bars - share a tag; the tags run B1, B2 ... /
    C1, C2 ... from the smallest section to the largest (then the least steel, then the place);
    ``by_floor``: one run per floor, with the floor number in front (2B1: floor 2 - the levels
    numbered from ``first_floor`` at the lowest, the base: the beams at the top of the 1st story
    are floor 2, as the drawings name them).  Locked tags (``tag_locked``) are kept, the
    sets with the same details take them, and their names are not given to others.  The number
    of sets whose tag changed."""
    prefixes = dict({"Beam": "B", "Column": "C"}, **(prefixes or {}))
    design = model.design
    stories = sorted(model.stories.values(), key=lambda st: st.elevation)
    floor_of = {st.name: first_floor + i for i, st in enumerate(stories)}
    sizes = model.rebar_sizes
    changed = 0
    for kind in kinds:
        table = design.beam_reinforcement if kind == "Beam" else design.column_reinforcement
        pre = prefixes[kind]
        info = {}
        zkeys = used_zone_keys(model, kind)
        placed = {n: _set_frames(model, kind, n) for n in table}
        for n, r in table.items():
            if not placed[n]:  # (a set without a place is not in the drawings: no tag, unless locked)
                if r.label and not r.tag_locked:
                    r.label = ""
                    changed += 1
                continue
            fr = placed[n]
            secs = tuple(sorted({model.frames[f].section for f in fr}))
            area = min([(model.frame_sections[s_].t2 or 0) * (model.frame_sections[s_].t3 or 0)
                        for s_ in secs if s_ in model.frame_sections] or [0.0])
            depth = min([model.frame_sections[s_].t3 or 0 for s_ in secs if s_ in model.frame_sections] or [0.0])
            st = next((model.frames[f].story for f in fr if model.frames[f].story), None)
            floor = floor_of.get(st) if by_floor else None
            circ = kind == "Column" and any(is_round(model.frame_sections.get(s_))
                                            for s_ in secs)
            if kind == "Column" and circ:  # (a circle's area, for the order by size)
                area = min([math.pi * (model.frame_sections[s_].t3 or 0) ** 2 / 4 for s_ in secs
                            if s_ in model.frame_sections] or [0.0])
            info[n] = (secs, area, depth, _steel_area(r, sizes, zkeys.get(n), circ if kind == "Column" else None),
                       _place_key(model, fr), floor)
        # groups of the same details (per floor when by floor)
        groups: List[List[str]] = []
        for n in sorted(info, key=lambda n: (info[n][5] or 0, info[n][1], info[n][2], info[n][3], info[n][4], n)):
            for g in groups:
                h = g[0]
                if info[h][0] == info[n][0] and info[h][5] == info[n][5] and \
                        same_bars(table[h], table[n], zkeys.get(h), zkeys.get(n)):
                    g.append(n)
                    break
            else:
                groups.append([n])
        used = {table[n].label for n in table if table[n].tag_locked and table[n].label}
        used |= {r.label for r in other_table(design, kind).values() if r.label}  # (not a column's tag)
        counters = {}
        for g in groups:
            locked = [table[n].label for n in g if table[n].tag_locked and table[n].label]
            if locked:
                tag = locked[0]
            else:
                floor = info[g[0]][5]
                head = f"{floor}{pre}" if floor is not None else pre
                i = counters.get(head, 1)
                while f"{head}{i}" in used:
                    i += 1
                tag = f"{head}{i}"
                counters[head] = i + 1
                used.add(tag)
            for n in g:
                r = table[n]
                if r.tag_locked:
                    continue
                if r.label != tag:
                    r.label = tag
                    changed += 1
    return changed


# ------------------------------------------------------------------------ corner bars
def corner_sizes(r) -> tuple:
    """(top, bottom) corner bar sizes of beam set ``r``: its own, else the most common size of
    the 1st layers."""
    def common(attr):
        sizes = [getattr(z, attr).size for z in r.zones.values() if getattr(z, attr).size]
        return max(dict.fromkeys(sizes), key=sizes.count) if sizes else ""
    return (r.corner_top or common("top"), r.corner_bottom or common("bottom"))


def with_corners(layer: BarLayer, corner: str) -> BarLayer:
    """A 1st layer as the 2 corner bars ``corner`` and its other groups: the outer 2 of its
    first group become the corners (the count kept: 4-DB20 -> 2 DB20 corners + 2 DB20)."""
    if not corner:
        return layer
    gs = layer.groups()
    rest = []
    if gs:
        n, sz = gs[0]
        if n > 2:
            rest.append((n - 2, sz))
        rest += gs[1:]
    return BarLayer.of((2, corner), *rest)


def apply_corners(r) -> bool:
    """Make the 1st layers of every section of beam set ``r`` its corner bars (set from the most
    common 1st-layer sizes when not set); whether anything changed."""
    if not getattr(r, "corners", True):  # (2026-12-15: the corner bars off - none to make)
        return False
    top, bottom = corner_sizes(r)
    changed = (top, bottom) != (r.corner_top, r.corner_bottom)
    r.corner_top, r.corner_bottom = top, bottom
    for z in r.zones.values():
        if z.is_empty():
            continue
        for attr, c in (("top", top), ("bottom", bottom)):
            new = with_corners(getattr(z, attr), c)
            if new != getattr(z, attr):
                setattr(z, attr, new)
                changed = True
    return changed


def corner_problems(r) -> List[str]:
    """The sections of beam set ``r`` whose 1st layer is not its 2 corner bars."""
    out = []
    if not getattr(r, "corners", True):
        return out
    top, bottom = r.corner_top, r.corner_bottom
    for key, z in sorted(r.zones.items()):
        if z.is_empty():
            continue
        for side, layer, c in (("top", z.top, top), ("bottom", z.bottom, bottom)):
            if c and (layer.count != 2 or layer.size != c):
                out.append(f"{key} {side}: {layer.text() or 'none'} (corner bars 2-{c})")
    return out


# ------------------------------------------------- the sets kept one place each through edits
def tagged_state(model) -> dict:
    """{frame: (set, section, joints)} of the frames with a rebar set (to see what an edit did)."""
    return {n: (f.reinforcement, f.section, f.point_i, f.point_j)
            for n, f in model.frames.items() if f.reinforcement}


def keep_sets_apart(model, before: dict) -> List[tuple]:
    """After an edit of the model (``before``: :func:`tagged_state` taken before it): the sets
    the edit put at more than one place - frames copied, pasted or replicated with their set, a
    span between deleted, a beam given another depth - get a set for each place (copies of the
    bars; the place the set had keeps it).  [(kind, old, new, frames)]."""
    design = model.design
    if not (design.beam_reinforcement or design.column_reinforcement):
        return []
    after = tagged_state(model)
    if after == before:
        return []
    touched, keep = set(), {}
    for n, st in after.items():
        if before.get(n) == st:
            keep.setdefault(st[0], []).append(n)
        else:
            kind = "Column" if model.frames[n].type == "Column" else "Beam"
            touched.add((kind, st[0]))
    for n, st in before.items():
        if after.get(n) != st:
            touched |= {("Beam", st[0]), ("Column", st[0])}
    return split_shared_sets(model, touched, keep=keep, label_old=False)


# ------------------------------------------------------------- development and lap lengths
LAP_MAX_DB = 0.0362  # m: tension lap splices are not permitted for bars larger than No. 36 (#11) (ACI 318-19 25.5.1.1)


def development(db: float, fy: float, fc: float, top: bool = False, cover_clear: float = None,
                spacing_clear: float = None, lam: float = 1.0, code: str = "ACI 318-19") -> dict:
    """The development length of a straight bar in tension, ACI 318-19 25.4.2 (SI; ``db``,
    covers and gaps in m, ``fy`` / ``fc`` in MPa), uncoated bars (psi_e = 1), normal-weight
    concrete (lambda 1), psi_t 1.3 for top bars, psi_g by the grade, sqrt(f'c) <= 8.3 MPa
    (25.4.1.4):

    - the simplified expressions of 25.4.2.3 when the clear cover and the clear gap are both at
      least db (the code also asks for at least the minimum stirrups / ties along ld - taken
      as met, and said so); not known: the simplified expressions, their conditions said;
    - else the general equation 25.4.2.4 with Ktr = 0 (permitted, conservative) and cb the
      lesser of the cover to the bar's centre and half the centre spacing, (cb + Ktr)/db <= 2.5.

    {"ld": the length (>= 300 mm, 25.4.2.1(b)), "ld_calc": before the 300 mm, "method":
    "25.4.2.3" | "25.4.2.4", "notes": [..], "lap": class B tension lap = max(1.3 ld_calc,
    300 mm) (25.5.2.1) or None where not permitted, "lap_note": why}; all 0 when fy or f'c is
    not known.

    ``code`` "ACI 318-14" (Define > Project Settings, 2026-12-10): the same expressions without
    psi_g (added in 318-19) - simplified 25.4.2.2, general 25.4.2.3."""
    import math
    out = {"ld": 0.0, "ld_calc": 0.0, "method": "", "notes": [], "lap": None, "lap_note": ""}
    if not (db > 0 and fy > 0 and fc > 0) or not all(math.isfinite(v) for v in (db, fy, fc)):
        out["notes"].append("fy of the bars' material or f'c of the concrete is not given")
        return out
    psi_t = 1.3 if top else 1.0
    old = code == "ACI 318-14"
    simple, general = ("25.4.2.2", "25.4.2.3") if old else ("25.4.2.3", "25.4.2.4")
    psi_g = 1.0 if old or fy <= 420 + 1e-9 else 1.15 if fy <= 550 + 1e-9 else 1.3
    sq = min(math.sqrt(fc), 8.3)
    small = db <= 0.0195  # (No. 19 / #6 and smaller)
    known = cover_clear is not None and spacing_clear is not None
    if known and (cover_clear < db - 1e-9 or spacing_clear < db - 1e-9):
        cb = min(cover_clear + db / 2, (spacing_clear + db) / 2)
        ratio = min(max(cb, 1e-6) / db, 2.5)
        psi_s = 0.8 if small else 1.0
        ld = fy / (1.1 * lam * sq) * (psi_t * 1.0 * psi_s * psi_g / ratio) * db
        out["method"] = general
        why = []
        if cover_clear < db - 1e-9:
            why.append(f"clear cover {cover_clear * 1000:.0f} mm < db {db * 1000:.0f} mm")
        if spacing_clear < db - 1e-9:
            why.append(f"clear gap {spacing_clear * 1000:.0f} mm < db {db * 1000:.0f} mm")
        out["notes"].append(", ".join(why) + f": {general} (Ktr = 0, cb = {cb * 1000:.0f} mm)")
    else:
        ld = fy * psi_t * psi_g / ((2.1 if small else 1.7) * lam * sq) * db
        out["method"] = simple
        if not known:  # (the bars' cover and gaps not known here: the simplified rule taken)
            out["notes"].append(f"{simple} (cover, gap >= db assumed)")
    out["ld_calc"] = ld
    out["ld"] = max(ld, 0.300)
    if db > LAP_MAX_DB:
        out["lap_note"] = f"no lap above No. 36 (25.5.1.1): mechanical or welded splice"
    else:
        out["lap"] = max(1.3 * ld, 0.300)  # (1.3 x ld as computed, then the 300 mm - 25.5.2.1)
    return out


def development_length(db: float, fy: float, fc: float, top: bool = False, lam: float = 1.0) -> float:
    """The development length in tension (m) by :func:`development` with its conditions met."""
    return development(db, fy, fc, top, lam=lam)["ld"]


def lap_length(db: float, fy: float, fc: float, top: bool = False) -> float:
    """A class B tension lap splice (m): max(1.3 ld - ld before its 300 mm -, 300 mm) (ACI
    318-19 25.5.2.1); 0 where not known or not permitted (bars larger than No. 36)."""
    return development(db, fy, fc, top).get("lap") or 0.0


def _mpa(model, value) -> float:
    return (value or 0.0) * model.units.factor("stress") / 1e6


def _clear_geometry(model, kind: str, r, section: str, size: str):
    """(clear cover, least clear gap) in m of bar ``size`` of set ``r`` in ``section`` - from
    the layouts the fit check uses; None where not known."""
    L = model.units.factor("length")
    sizes = model.rebar_sizes
    shape = section_shape(model, section) if section else None

    def d(sz):
        return sizes[sz].diameter * L if sz in sizes else 0.0
    if kind == "Column":
        td = d(r.tie_size)
        cover = r.cover * L + td
        if shape is None:
            return cover, None
        if column_free_bars(r) or not column_pattern_on(r):  # (bars placed by hand: from their places)
            gaps = column_clear_gaps(model, r, section, size)
            return cover, (min(gaps) if gaps else None)
        db = d(r.bar_size)
        if "d" in shape:
            return cover, ring_fit(shape["d"], r.cover * L, td, r.bars_total, db)[1]
        gaps = [bar_fit(w, r.cover * L, td, n, db)[1] for n, w in ((r.bars_2, shape["h"]), (r.bars_3, shape["b"]))
                if n > 1]
        return cover, (min(gaps) if gaps else None)
    covers, gaps = [], []
    for z in r.zones.values():
        for layer in z.top_layers() + z.bottom_layers():
            if size not in layer.sizes():
                continue
            td = d(z.stirrup_size)
            covers.append(r.cover * L + td)
            if shape is not None and "b" in shape and layer.total() > 1:
                gaps.append(layer_fit(shape["b"], r.cover * L, td, layer.diameters(d))[1])
    return (min(covers) if covers else None), (min(gaps) if gaps else None)


def longitudinal_sizes(kind: str, r) -> List[str]:
    """The sizes of a set's longitudinal bars (not its stirrups / ties)."""
    if kind == "Column":
        out = [r.bar_size] if r.bar_size and column_pattern_on(r) else []
        return out + sorted({b.size or r.bar_size for b in column_free_bars(r)} - set(out) - {""})
    out = {sz for z in r.zones.values() for layer in z.top_layers() + z.bottom_layers() for sz in layer.sizes()}
    out |= {s_ for s_ in (r.corner_top, r.corner_bottom) if s_}
    out |= {b.size for b in (getattr(r, "hand_bars", None) or []) if b.size}  # (placed by hand, 2026-12-15)
    return sorted(out)


def set_lengths(model, kind: str, r, sections: Sequence[str] = ()) -> List[dict]:
    """The development and lap lengths of a set's longitudinal bars in each concrete of its
    members: [{"size", "section", "fc" MPa, "fy" MPa, "bottom": development(...), "top":
    development(... top bars)}] - one row per bar size and section (a set over concretes of
    several strengths: a row for each); fy of the longitudinal bars' material; by the project's
    standard and with the lengths given by hand in Define > Project Settings > Rebar (each bar
    size's, whatever the concrete: method "by hand")."""
    from .project_settings import apply_own_lengths, detailing_code
    code = detailing_code(model)
    L = model.units.factor("length")
    sizes = model.rebar_sizes
    mat = model.materials.get(r.long_material)
    fy = _mpa(model, mat.fy) if mat is not None else 0.0
    rows = []
    secs = list(dict.fromkeys(sections)) or [None]
    for size in longitudinal_sizes(kind, r):
        if size not in sizes:
            continue
        db = sizes[size].diameter * L
        for sec in secs:
            fs = model.frame_sections.get(sec) if sec else None
            cm = model.materials.get(fs.material) if fs is not None else None
            fc = _mpa(model, cm.fc) if cm is not None else 0.0
            cover, gap = _clear_geometry(model, kind, r, sec, size)
            row = {"size": size, "section": sec or "", "fc": fc, "fy": fy,
                   "bottom": development(db, fy, fc, False, cover, gap, code=code),
                   "top": development(db, fy, fc, kind != "Column", cover, gap, code=code)}
            if is_plain_bar(sizes[size]):
                # (25.4.2 is for deformed bars: a plain round bar's lengths are not worked out -
                # said, never passed off as its own)
                for side in ("bottom", "top"):
                    if row[side]["ld"]:
                        row[side]["notes"].append(PLAIN_NOTE)
            rows.append(apply_own_lengths(model, row))
    return rows


PLAIN_NOTE = "plain bar: ld, lap are a deformed bar's - check"


def is_plain_bar(size) -> bool:
    """A plain round bar (the catalog's "round" bars, or one named as TIS 20 names them: RB9),
    not a deformed one."""
    import re
    return "round" in (getattr(size, "standard", "") or "").lower() or \
        bool(re.fullmatch(r"RB\d+(\.\d+)?", (getattr(size, "name", "") or "").strip(), re.I))


def controlling_lengths(rows: List[dict]) -> Dict[str, dict]:
    """{bar size: the row of :func:`set_lengths` with the longest top lap (the controlling
    concrete), with "n_sections"} - for a one-line summary."""
    out = {}
    for row in rows:
        key = row["size"]
        lap = (row["top"]["lap"] or 0.0, row["top"]["ld"])
        if key not in out or lap > out[key][0]:
            out[key] = (lap, row)
    res = {}
    for k, (_lap, row) in out.items():
        res[k] = dict(row, n_sections=len({r_["section"] for r_ in rows if r_["size"] == k}))
    return res


def lengths_text(rows: List[dict], k: float = 1000.0, unit: str = "mm", kind: str = "Beam") -> str:
    """The lengths of :func:`set_lengths` in one line: each bar size's controlling values
    (the concrete that gives the longest), its section when the set is over several
    concretes, and the method / conditions."""
    parts, notes = [], []
    for size, row in controlling_lengths(rows).items():
        b, t = row["bottom"], row["top"]
        if not b["ld"]:
            notes.append(f"{size}: " + "; ".join(b["notes"]))
            continue
        f = (lambda v: f"{v * k:.0f}" if k >= 100 else f"{v * k:.3f}" if k >= 0.5 else f"{v * k:.4g}")
        where = (f" [controls: {row['section']}, f'c {row['fc']:.0f} MPa]" if row["n_sections"] > 1 else "")
        if kind == "Column":
            lap = f"lap {f(b['lap'])}" if b["lap"] else "lap: not permitted"
            parts.append(f"{size}: ld {f(b['ld'])}, {lap}{where}")
        else:
            lap = (f"lap {f(b['lap'])} (top {f(t['lap'])})" if b["lap"] else "lap: not permitted")
            parts.append(f"{size}: ld {f(b['ld'])} (top {f(t['ld'])}), {lap}{where}")
        for n in b["notes"] + ([b["lap_note"]] if b["lap_note"] else []):
            if n not in notes:
                notes.append(f"{size}: {n}")
    txt = (f"[{unit}] " + "; ".join(parts)) if parts else ""
    return txt + ((" - " if txt else "") + " | ".join(notes) if notes else "")


# ------------------------------------------------------------------- the rebar sets table
def rebar_set_rows(model) -> List[dict]:
    """A row for each rebar set, beams then columns, by name: kind, set, tag, locked, place
    (stories and members), sections (frame sizes) and the bars - for a beam set its sections
    1-5 (top / bottom, stirrups), for a column set its bars and ties; the lap length of the
    largest bar (class B, ACI 318-19) when fy and f'c are known.  Lengths in model units."""
    import re as _re

    def nat(x):
        return [int(t) if t.isdigit() else t.lower() for t in _re.split(r"(\d+)", x or "")]
    design = model.design
    L = model.units.factor("length")
    rows = []
    # (the beam lines and the users once for the whole table - not for every row)
    users_of: Dict[tuple, List[str]] = {}
    for n, f in model.frames.items():
        if f.reinforcement:
            users_of.setdefault(("Column" if f.type == "Column" else "Beam", f.reinforcement), []).append(n)
    lines = None
    for kind, table in (("Beam", design.beam_reinforcement), ("Column", design.column_reinforcement)):
        for name in sorted(table, key=nat):
            r = table[name]
            users = users_of.get((kind, name), [])
            stories = sorted({str(model.frames[n].story) for n in users if model.frames[n].story}, key=nat)
            secs = sorted({model.frames[n].section for n in users}, key=nat)
            row = {"kind": kind, "set": name, "tag": r.label, "locked": bool(r.locked),
                   "stories": (stories[0] if len(stories) == 1 else f"{stories[0]} - {stories[-1]}") if stories else "",
                   "members": len(users), "frames": users, "sections": ", ".join(secs)}
            if kind == "Beam":
                if lines is None:
                    from .beam_lines import beam_lines
                    marked = [n for (k_, _s), ns in users_of.items() if k_ == "Beam" for n in ns]
                    lines = beam_lines(model, marked) if marked else []
                mine = set(users)
                have = tag_positions(model.frames, [ln for ln in lines if mine & set(ln.frames)], name) \
                    if users else list(BEAM_POSITIONS)
                for i, p in enumerate(BEAM_POSITIONS):
                    z = zone_for(r, p) if p in have else None
                    if z is None:
                        row[f"s{i + 1}"] = ""
                        continue
                    sp = z.stirrup_spacing * L * 1000.0
                    row[f"s{i + 1}"] = (f"T {z.top_text() or '-'}; B {z.bottom_text() or '-'}; "
                                        f"{z.stirrup_legs}L-{z.stirrup_size}@{sp:.0f}")
                row["bars"] = ""
            else:
                circ = any(is_round(model.frame_sections.get(s)) for s in secs)
                mm = L * 1000.0
                lay = column_layout_text(r, circ, mm)
                legs = "" if circ else f" {r.tie_legs_2}x{r.tie_legs_3} legs (local 2 x 3)"
                row["bars"] = (f"{column_bars_text(r, circ)} ({lay}); ties {r.tie_size}{legs} @{r.tie_spacing * mm:.0f}" +
                               (f", ends @{r.tie_spacing_end * mm:.0f} over {r.end_length * mm:.0f}"
                                if r.tie_spacing_end else "") +
                               f"; cover {r.cover * mm:.0f}; {r.long_material or '-'} / {r.tie_material or '-'} [mm]")
                for i in range(len(BEAM_POSITIONS)):
                    row[f"s{i + 1}"] = ""
            row["lap"] = lengths_text(set_lengths(model, kind, r, secs), 1000.0, "mm", kind)
            rows.append(row)
    return rows


# ------------------------------------------------------------------ renaming a bar size
_SIZE_FIELDS = ("size", "extra_size", "stirrup_size", "corner_top", "corner_bottom", "bar_size", "tie_size")


def rename_rebar_size(design, old: str, new: str, frames=None) -> int:
    """Every reference of the rebar sets (and of the beams' own bars, ``frames`` given) to bar
    size ``old`` renamed ``new`` (Define > Reinforcing Bar Sizes renames a size: the sets and
    beams keep their bars); the references changed."""
    return rename_rebar_sizes(design, {old: new}, frames)


def _bar_size_fields(design, frames=None):
    """Yield references with owner names. Renaming and deletion must see the same fields."""
    import dataclasses

    def walk(owner, obj):
        if isinstance(obj, (tuple, list, dict)):
            for item in obj.values() if isinstance(obj, dict) else obj:
                yield from walk(owner, item)
        elif dataclasses.is_dataclass(obj):
            for field in dataclasses.fields(obj):
                value = getattr(obj, field.name)
                if field.name in _SIZE_FIELDS and isinstance(value, str):
                    yield owner, obj, field.name, value
                elif isinstance(value, (tuple, list, dict)) or dataclasses.is_dataclass(value):
                    yield from walk(owner, value)

    for table in (design.beam_reinforcement, design.column_reinforcement):
        for key, obj in table.items():
            yield from walk(f"set {key}", obj)
    for key, frame in (frames or {}).items():
        if getattr(frame, "rebar", None) is not None:
            yield from walk(key, frame.rebar)


def rebar_size_users(design, frames=None):
    """Which sizes are in use in member data, sets or project-specific lengths?"""
    users = {}
    for owner, _, _, name in _bar_size_fields(design, frames):
        users.setdefault(name, set()).add(owner)
    for name in getattr(getattr(design, "project", None), "detailing_own", {}) or {}:
        users.setdefault(name, set()).add("Project Settings")
    return users


def rename_rebar_sizes(design, names: dict, frames=None) -> int:
    """Several bar sizes renamed at once (``names``: the name before -> the name now): every
    reference is looked up by the name it has BEFORE any of the renames, so names that are
    exchanged (A -> B and B -> A, as a rename through a temporary name leaves them) keep each
    member on its own bar.  Applied one after the other the second rename also took what the
    first had just renamed (CD03, 2026-12-12: column bars went from 20 mm to 16 mm, 36 % of
    their area).  Returns the references changed."""
    names = {o: n for o, n in names.items() if o != n}
    if not names:
        return 0
    # Capture the original spellings before writing (some members can share objects).
    changes = [(obj, field, names[value]) for _, obj, field, value in _bar_size_fields(design, frames)
               if value in names]
    for obj, field, new in changes:
        setattr(obj, field, new)
    n = len(changes)
    own = getattr(getattr(design, "project", None), "detailing_own", None)
    if own and any(o in own for o in names):  # (the lengths given by hand go with their sizes)
        moved = {names.get(k, k): v for k, v in own.items()}
        if len(moved) == len(own):
            n += sum(1 for k in own if k in names)
            own.clear()
            own.update(moved)
    return n


# ------------------------------------------- earlier versions' sections (per size, cantilever)
def migrate_beam_sections(model) -> List[tuple]:
    """Beam sets of an earlier version kept bars by size (zone keys ``position|section``) and
    the cantilever apart (``cantilever``); a set has sections 1-5 only now.  No bars are lost:
    the sizes with the same bars stay one set (their bars its sections); each size with other
    bars gets a set of its own with them, and a cantilever whose bars differ from its support's
    (section 4) a set of its own, with them as its section 4.  [(old set, new set, frames,
    why)] for the sets made; places cut in two get a set each."""
    import copy as _copy
    import re as _re

    def nat(x):
        return [int(t) if t.isdigit() else t.lower() for t in _re.split(r"(\d+)", x or "")]
    table = model.design.beam_reinforcement
    out = []
    touched = set()
    lines = None
    for name in sorted(table, key=nat):
        r = table[name]
        if not any("|" in k or k == "cantilever" for k in r.zones):
            continue
        touched.add(("Beam", name))
        users = [n for n, f in model.frames.items() if f.type == "Beam" and f.reinforcement == name]
        plain = {k: z for k, z in r.zones.items() if "|" not in k and k != "cantilever"}
        cant = r.zones.get("cantilever")
        secs = sorted({model.frames[n].section for n in users}, key=nat) or \
            sorted({split_key(k)[1] for k in r.zones if "|" in k}, key=nat)

        def zones_of(sec):
            zs = dict(plain)
            for k, z in r.zones.items():
                p, s = split_key(k)
                if s == sec:
                    zs[p] = z
            for p in {split_key(k)[0] for k in r.zones if "|" in k}:  # (a size without its own: the first size's)
                if p not in zs:
                    zs[p] = zone_for(r, p)
            return zs
        groups: List[tuple] = []  # [(zones, [sections])]
        for sec in secs:
            zs = zones_of(sec)
            g = next((g for g in groups if g[0] == zs), None)
            if g is None:
                groups.append((zs, [sec]))
            else:
                g[1].append(sec)
        r.zones = _copy.deepcopy(groups[0][0]) if groups else plain
        for zs, gsecs in groups[1:]:
            new = free_mark(table, BEAM_SET_PREFIX)
            c = _copy.deepcopy(r)
            c.name, c.zones, c.label, c.tag_locked, c.auto_name = new, _copy.deepcopy(zs), "", False, True
            table[new] = c
            moved = [n for n in users if model.frames[n].section in gsecs]
            for n in moved:
                model.frames[n].reinforcement = new
            touched.add(("Beam", new))
            out.append((name, new, moved, f"other bars in {', '.join(gsecs)}"))
        # the cantilever: its bars are section 4 with its support's; other bars - a set of its own
        for nm in [name] + [o[1] for o in out if o[0] == name]:
            rr = table[nm]
            if cant is None:
                continue
            if "cant_supp" not in rr.zones:
                rr.zones["cant_supp"] = _copy.deepcopy(cant)
                continue
            if rr.zones["cant_supp"] == cant:
                continue
            if lines is None:
                from .beam_lines import beam_lines
                marked = [n for n, f in model.frames.items() if f.type == "Beam" and f.reinforcement]
                lines = beam_lines(model, marked) if marked else []
            cf = [f for ln in lines for k, g in enumerate(ln.segments) if g.kind == "cantilever"
                  for f in ln.segment_frames(k) if model.frames[f].reinforcement == nm]
            if not cf:
                continue
            new = free_mark(table, BEAM_SET_PREFIX)
            c = _copy.deepcopy(rr)
            c.name, c.label, c.tag_locked, c.auto_name = new, "", False, True
            c.zones["cant_supp"] = _copy.deepcopy(cant)
            table[new] = c
            for n in cf:
                model.frames[n].reinforcement = new
            touched.add(("Beam", new))
            out.append((nm, new, cf, "the cantilever's own bars"))
    if touched:
        for _k, o, n, f in split_shared_sets(model, names=touched, label_old=False):
            out.append((o, n, f, "a place cut in two"))
    return out


def is_concrete_frame(model, name: str) -> bool:
    """A beam / column of a section of a Concrete material - the members a rebar set is for
    (a steel or other member never gets one)."""
    f = model.frames.get(name)
    if f is None:
        return False
    sec = model.frame_sections.get(f.section)
    if sec is not None and sec.shape == "Section Designer":  # (2026-12-15: with "Rebar placed by hand" on)
        return designer_rebar_allowed(model, f.section)
    mat = model.materials.get(sec.material) if sec is not None else None
    return (getattr(mat, "type", "") or "").startswith("Concrete")


def not_concrete_reason(model, name: str) -> str:
    """Why a member takes no reinforcing bars ("" when it does): the type and name of the
    material of its section - what Copy Beam / Column Rebar tells for a member it skips
    (CD07, 2026-12-12: the bars of a concrete column were copied onto a steel one)."""
    if is_concrete_frame(model, name):
        return ""
    f = model.frames.get(name)
    sec = model.frame_sections.get(f.section) if f is not None else None
    if sec is not None and sec.shape == "Section Designer":
        if not _designer_has_concrete(model, sec):
            return f"no concrete in Section Designer section {sec.name}"
        return f"Section Designer section {sec.name}: rebar not allowed (Rebar placed by hand off)"
    mat = model.materials.get(sec.material) if sec is not None else None
    if mat is None:
        return "not concrete (no material)"
    return f"not concrete ({mat.type or 'Other'} {mat.name})"


TAG_RULE = "letters of any script (Thai too), digits and . _ - (no spaces)"


def clean_tag(text: str) -> str:
    """A tag (or a tag's prefix) as kept: letters of any script with their marks (Thai vowels
    and tone marks), digits and . _ - ; anything else (spaces, other signs) dropped."""
    import unicodedata
    return "".join(c for c in (text or "") if c in "._-" or unicodedata.category(c)[0] in "LMN")
