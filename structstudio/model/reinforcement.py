"""Reinforcement of concrete beams and columns (Design > Concrete Frame Design).

The reinforcement is not a property of the frame section: one section size serves beams with
different bars.  A *mark* (B1, B2 ... / C1, C2 ...) holds the bars of a beam line or a column,
as in the beam and column schedules of the drawings, and is assigned to the frames
(``Frame.reinforcement``).  A frame with a mark is *checked* with those bars; a frame without
one, or with an unlocked mark, is *designed* (the program chooses the bars - an unlocked mark
keeps its bars for when it is locked again).  In the program a mark is called a *tag*.

Beam marks give the bars at up to five positions of a beam line - which of them a line has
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

from dataclasses import dataclass, field
from typing import Dict, List

from .base import q

BEAM_POSITIONS = ("end", "mid", "interior", "cant_supp", "cantilever")
POSITION_TITLES = {"end": "End support", "mid": "Midspan", "interior": "Interior support",
                   "cant_supp": "Support next to cantilever", "cantilever": "Cantilever"}


@dataclass
class BarLayer:
    """``count`` bars of size ``size`` (a name of Define > Reinforcing Bar Sizes)."""

    count: int = 0
    size: str = ""

    def text(self) -> str:
        return f"{self.count}-{self.size}" if self.count and self.size else ""

    def area(self, sizes) -> float:
        rs = sizes.get(self.size) if self.size else None
        return self.count * rs.area if (rs is not None and self.count) else 0.0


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

    def is_empty(self) -> bool:
        return not (self.top.count or self.top2.count or self.bottom.count or self.bottom2.count
                    or self.stirrup_size)

    def top_text(self) -> str:
        return " + ".join(t for t in (self.top.text(), self.top2.text()) if t)

    def bottom_text(self) -> str:
        return " + ".join(t for t in (self.bottom.text(), self.bottom2.text()) if t)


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
    end_zone: float = 0.25
    support_zone: float = 1.0 / 3.0
    # locked: the frames of this rebar set are checked with its bars; unlocked: they are
    # designed anew - the bars are kept (for when it is locked again) but not used
    locked: bool = True
    notes: str = ""
    # the tag: the name of the beam in the drawings and reports (several sets share it when their
    # details are the same); not used by the analysis or design
    label: str = ""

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
    # locked: the frames of this rebar set are checked with its bars; unlocked: they are
    # designed anew - the bars are kept (for when it is locked again) but not used
    locked: bool = True
    notes: str = ""
    # the tag: the name of the column in the drawings and reports (several sets share it when their
    # details are the same); not used by the analysis or design
    label: str = ""

    def bar_count(self, circular: bool = False) -> int:
        if circular:
            return self.bars_total
        if self.bars_2 < 2 or self.bars_3 < 2:
            return 0
        return 2 * self.bars_2 + 2 * self.bars_3 - 4


REINFORCEMENT_TYPES = (BarLayer, BeamZone, BeamReinforcement, ColumnReinforcement)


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
                    out.append(("REBAR_MARK_MATERIAL", f"{kind} reinforcement {name}: material {m} is not defined"))
            sizes = []
            if isinstance(r, BeamReinforcement):
                for z in r.zones.values():
                    sizes += [b.size for b in (z.top, z.top2, z.bottom, z.bottom2) if b.count] + [z.stirrup_size]
            else:
                sizes += [r.bar_size, r.tie_size]
            for s in sorted({s for s in sizes if s}):
                if s not in rebar_sizes:
                    out.append(("REBAR_MARK_SIZE", f"{kind} reinforcement {name}: bar size {s} is not defined "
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


def mark_users(frames, mark: str) -> List[str]:
    return [n for n, f in frames.items() if getattr(f, "reinforcement", None) == mark]


def free_mark(table: dict, prefix: str) -> str:
    i = 1
    while f"{prefix}{i}" in table:
        i += 1
    return f"{prefix}{i}"


def frame_mode(model, frame) -> str:
    """Check (with the bars of its tag) or Design, for a beam / column."""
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
MIN_CLEAR = 0.025  # m: least clear gap between bars (ACI 318 25.2.1: max(db, 25 mm))


def bar_fit(width: float, cover: float, tie_d: float, n: int, db: float):
    """(fits, clear gap, least gap) of ``n`` bars of diameter ``db`` in one layer across
    ``width`` (all in metres)."""
    if n <= 1:
        return True, 0.0, max(db, MIN_CLEAR)
    gap = (width - 2 * (cover + tie_d) - n * db) / (n - 1)
    need = max(db, MIN_CLEAR)
    return gap >= need - 1e-9, gap, need


def ring_fit(d: float, cover: float, tie_d: float, n: int, db: float):
    """(fits, clear gap, least gap) of ``n`` bars around a circular section of diameter ``d`` (m)."""
    import math
    ring = math.pi * (d - 2 * (cover + tie_d) - db)
    gap = ring / max(n, 1) - db
    need = max(db, MIN_CLEAR)
    return gap >= need - 1e-9, gap, need


def section_shape(model, section: str):
    """The size of a concrete section in metres for the fit of the bars: {"b", "h"} (b the web
    width of a T) or {"d"} for a circle; None when it has no size."""
    s = model.frame_sections.get(section)
    if s is None or not s.t3:
        return None
    L = model.units.factor("length")
    if s.shape == "Circular":
        return {"d": s.t3 * L}
    if s.shape == "Concrete Tee" and s.tw:
        return {"b": s.tw * L, "h": s.t3 * L}
    return {"b": (s.t2 or 0.0) * L, "h": s.t3 * L}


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
    for sec in sections:
        shape = section_shape(model, sec)
        if shape is None:
            continue
        if isinstance(r, BeamReinforcement):
            if "b" not in shape:
                continue
            for k, p in enumerate(BEAM_POSITIONS):
                z = r.zones.get(p)
                if z is None or (positions is not None and p not in positions):
                    continue
                for where, layer in (("top", z.top), ("top 2nd layer", z.top2), ("bottom", z.bottom),
                                     ("bottom 2nd layer", z.bottom2)):
                    if not layer.count or not d(layer.size):
                        continue
                    ok, gap, need = bar_fit(shape["b"], cover, d(z.stirrup_size), layer.count, d(layer.size))
                    if not ok:
                        out.append(f"{sec}: section {k + 1} ({POSITION_TITLES[p].lower()}) {where} "
                                   f"{layer.text()} - clear gap {_mm(max(gap, 0))} mm < {_mm(need)} mm")
        else:
            db, td = d(r.bar_size), d(r.tie_size)
            if not db:
                continue
            if "d" in shape:
                n = r.bars_total
                ok, gap, need = ring_fit(shape["d"], cover, td, n, db)
                if not ok:
                    out.append(f"{sec}: {n}-{r.bar_size} around - clear gap {_mm(max(gap, 0))} mm < {_mm(need)} mm")
                continue
            for n, w, face in ((r.bars_2, shape["h"], "local 2 faces"), (r.bars_3, shape["b"], "local 3 faces")):
                ok, gap, need = bar_fit(w, cover, td, n, db)
                if not ok:
                    out.append(f"{sec}: {face} {n}-{r.bar_size} - clear gap {_mm(max(gap, 0))} mm < {_mm(need)} mm")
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
_BAR_FIELDS_SKIP = ("name", "locked", "notes", "label")


def same_bars(a, b) -> bool:
    """Whether two rebar sets of a kind have the same bars (materials, cover, reaches, every
    position / face) - all but their name, lock, notes and drawing name."""
    if type(a) is not type(b):
        return False
    import dataclasses
    for f in dataclasses.fields(a):
        if f.name in _BAR_FIELDS_SKIP:
            continue
        va, vb = getattr(a, f.name), getattr(b, f.name)
        if f.name == "zones":
            keys = {k for k, z in va.items() if not z.is_empty()} | {k for k, z in vb.items() if not z.is_empty()}
            if any(va.get(k) != vb.get(k) for k in keys):
                return False
        elif isinstance(va, float) or isinstance(vb, float):
            if abs((va or 0.0) - (vb or 0.0)) > 1e-9 * max(1.0, abs(va or 0.0), abs(vb or 0.0)):
                return False
        elif va != vb:
            return False
    return True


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
    for p, lst in at.items():
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                a, b = lst[i], lst[j]
                if abs(sum(x * y for x, y in zip(unit[a], unit[b]))) >= cos_tol:
                    parent[find(a)] = find(b)
    groups = {}
    for n in unit:
        groups.setdefault(find(n), []).append(n)
    out = [sorted(g, key=lambda n: (ends[n][0][2], n)) for g in groups.values()]
    if frames is not None:
        want = set(frames)
        out = [g for g in out if want & set(g)]
    return sorted(out, key=lambda g: g[0])


def set_places(model, kind: str, name: str, lines=None, stacks=None) -> List[List[str]]:
    """The places of rebar set ``name`` (``kind`` Beam / Column): runs of its frames - whole
    spans one after the other along a beam line (frames in a line without supports: the
    line), or columns one above the other in a stack.  One place is right; more mean the
    set was given to separate places."""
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
        run = []
        for i in range(len(ln.segments)):
            here = [n for n in ln.segment_frames(i) if n in mine]
            if here:
                run += here
            elif run:
                out.append(run)
                run = []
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


def label_conflicts(design) -> List[tuple]:
    """Tags (names in the drawings) shared by rebar sets whose bars differ: [(kind, tag, [set
    names])] - told when the drawings and reports are made, not by Check Model."""
    out = []
    for kind, table in (("Beam", design.beam_reinforcement), ("Column", design.column_reinforcement)):
        by = {}
        for n, r in table.items():
            if r.label:
                by.setdefault(r.label, []).append(n)
        for lab, ns in sorted(by.items()):
            ns = sorted(ns)
            if len(ns) > 1 and not all(same_bars(table[ns[0]], table[x]) for x in ns[1:]):
                out.append((kind, lab, ns))
    return out
