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
    # locked: the frames with this tag are checked with its bars; unlocked: they are designed
    # anew - the bars are kept (for when it is locked again) but not used
    locked: bool = True
    notes: str = ""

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
    # locked: the frames with this tag are checked with its bars; unlocked: they are designed
    # anew - the bars are kept (for when it is locked again) but not used
    locked: bool = True
    notes: str = ""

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
                out.append(("UNKNOWN_REBAR_MARK", f"Column {fname}: reinforcement {mark} is not a column tag"))
        elif mark not in design.beam_reinforcement:
            out.append(("UNKNOWN_REBAR_MARK", f"{f.type} {fname}: reinforcement {mark} is not a beam tag"))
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
